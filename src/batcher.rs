//! Dynamic batching.
//!
//! HTTP handlers never touch the model. They push a job onto a bounded queue and await a
//! oneshot reply. A single dedicated OS thread owns the model, drains the queue for up to
//! `max_wait` (or until `max_batch_size` inputs are waiting), sorts inputs by length so
//! padding is minimal, runs the forward passes and fans the results back out.
//!
//! Why a dedicated thread instead of `spawn_blocking`: the model is CPU/GPU-bound and
//! already multithreaded internally (gemm / CUDA). Running one batch at a time on one owner
//! thread gives the best throughput and keeps the tokio runtime free for I/O.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::time::{Duration, Instant};

use tokio::sync::oneshot;

use crate::model::Embedder;

#[derive(Debug, Clone)]
pub struct BatchConfig {
    /// Max inputs in one forward pass. Larger requests are split across passes.
    pub max_batch_size: usize,
    /// How long the first job in a batch waits for company.
    pub max_wait: Duration,
    /// Queued jobs before new requests are rejected with 503.
    pub queue_capacity: usize,
}

pub struct EmbedOutput {
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
}

#[derive(Debug)]
pub enum SubmitError {
    QueueFull,
    WorkerGone,
    Inference(String),
}

struct Job {
    inputs: Vec<String>,
    reply: oneshot::Sender<Result<EmbedOutput, String>>,
    enqueued: Instant,
}

#[derive(Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub rejected: AtomicU64,
    pub inputs: AtomicU64,
    pub tokens: AtomicU64,
    pub batches: AtomicU64,
    pub forward_passes: AtomicU64,
    pub inference_us: AtomicU64,
    pub queue_wait_us: AtomicU64,
}

impl Metrics {
    /// Prometheus text exposition format.
    pub fn render(&self) -> String {
        let mut s = String::new();
        let mut put = |name: &str, kind: &str, help: &str, v: f64| {
            s.push_str(&format!(
                "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}\n"
            ));
        };
        let g = |a: &AtomicU64| a.load(Relaxed) as f64;
        put(
            "embed_requests_total",
            "counter",
            "Embedding requests accepted.",
            g(&self.requests),
        );
        put(
            "embed_rejected_total",
            "counter",
            "Requests rejected because the queue was full.",
            g(&self.rejected),
        );
        put(
            "embed_inputs_total",
            "counter",
            "Input texts embedded.",
            g(&self.inputs),
        );
        put(
            "embed_tokens_total",
            "counter",
            "Tokens processed.",
            g(&self.tokens),
        );
        put(
            "embed_batches_total",
            "counter",
            "Batches formed from queued requests.",
            g(&self.batches),
        );
        put(
            "embed_forward_passes_total",
            "counter",
            "Model forward passes.",
            g(&self.forward_passes),
        );
        put(
            "embed_inference_seconds_total",
            "counter",
            "Time spent tokenizing and running the model.",
            g(&self.inference_us) / 1e6,
        );
        put(
            "embed_queue_wait_seconds_total",
            "counter",
            "Summed time requests spent queued.",
            g(&self.queue_wait_us) / 1e6,
        );
        s
    }
}

#[derive(Clone)]
pub struct Batcher {
    tx: SyncSender<Job>,
    pub metrics: Arc<Metrics>,
}

impl Batcher {
    /// Move the embedder onto its own thread and start serving jobs.
    pub fn spawn(embedder: Embedder, cfg: BatchConfig) -> Self {
        let (tx, rx) = mpsc::sync_channel::<Job>(cfg.queue_capacity);
        let metrics = Arc::new(Metrics::default());
        let m = metrics.clone();
        std::thread::Builder::new()
            .name("inference".into())
            .spawn(move || worker(embedder, cfg, rx, m))
            .expect("spawning inference thread");
        Self { tx, metrics }
    }

    pub async fn embed(&self, inputs: Vec<String>) -> Result<EmbedOutput, SubmitError> {
        let (reply, rx) = oneshot::channel();
        let job = Job {
            inputs,
            reply,
            enqueued: Instant::now(),
        };
        match self.tx.try_send(job) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                self.metrics.rejected.fetch_add(1, Relaxed);
                return Err(SubmitError::QueueFull);
            }
            Err(TrySendError::Disconnected(_)) => return Err(SubmitError::WorkerGone),
        }
        self.metrics.requests.fetch_add(1, Relaxed);
        match rx.await {
            Ok(Ok(out)) => Ok(out),
            Ok(Err(e)) => Err(SubmitError::Inference(e)),
            Err(_) => Err(SubmitError::WorkerGone),
        }
    }
}

fn worker(embedder: Embedder, cfg: BatchConfig, rx: mpsc::Receiver<Job>, m: Arc<Metrics>) {
    // Blocks until the first job arrives; exits when every sender is dropped.
    while let Ok(first) = rx.recv() {
        let mut queued = first.inputs.len();
        let mut jobs = vec![first];
        let deadline = Instant::now() + cfg.max_wait;
        while queued < cfg.max_batch_size {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            match rx.recv_timeout(left) {
                Ok(job) => {
                    queued += job.inputs.len();
                    jobs.push(job);
                }
                Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => break,
            }
        }
        // Skip work for clients that already hung up (timeout, cancelled request).
        jobs.retain(|j| !j.reply.is_closed());
        if jobs.is_empty() {
            continue;
        }
        let now = Instant::now();
        for j in &jobs {
            m.queue_wait_us
                .fetch_add(now.duration_since(j.enqueued).as_micros() as u64, Relaxed);
        }
        m.batches.fetch_add(1, Relaxed);
        run_batch(&embedder, &cfg, jobs, &m);
        m.inference_us
            .fetch_add(now.elapsed().as_micros() as u64, Relaxed);
    }
    tracing::info!("inference thread stopping");
}

fn run_batch(embedder: &Embedder, cfg: &BatchConfig, jobs: Vec<Job>, m: &Metrics) {
    let mut texts = Vec::new();
    let mut replies = Vec::with_capacity(jobs.len());
    for job in jobs {
        replies.push((job.inputs.len(), job.reply));
        texts.extend(job.inputs);
    }

    let result = (|| -> anyhow::Result<(Vec<Vec<f32>>, Vec<usize>)> {
        let encs = embedder.tokenize(texts)?;
        let token_counts: Vec<usize> = encs.iter().map(|e| e.len()).collect();

        // Sort by length so each forward pass pads as little as possible.
        let mut order: Vec<usize> = (0..encs.len()).collect();
        order.sort_by_key(|&i| encs[i].len());

        let mut out = vec![Vec::new(); encs.len()];
        for chunk in order.chunks(cfg.max_batch_size.max(1)) {
            let batch: Vec<_> = chunk.iter().map(|&i| &encs[i]).collect();
            let vecs = embedder.embed(&batch)?;
            m.forward_passes.fetch_add(1, Relaxed);
            for (&i, v) in chunk.iter().zip(vecs) {
                out[i] = v;
            }
        }
        Ok((out, token_counts))
    })();

    match result {
        Ok((embeddings, token_counts)) => {
            m.inputs.fetch_add(embeddings.len() as u64, Relaxed);
            m.tokens
                .fetch_add(token_counts.iter().sum::<usize>() as u64, Relaxed);
            let mut embeddings = embeddings.into_iter();
            let mut token_counts = token_counts.into_iter();
            for (n, reply) in replies {
                let out = EmbedOutput {
                    embeddings: embeddings.by_ref().take(n).collect(),
                    prompt_tokens: token_counts.by_ref().take(n).sum(),
                };
                let _ = reply.send(Ok(out));
            }
        }
        Err(e) => {
            tracing::error!("inference failed: {e:#}");
            let msg = format!("{e:#}");
            for (_, reply) in replies {
                let _ = reply.send(Err(msg.clone()));
            }
        }
    }
}
