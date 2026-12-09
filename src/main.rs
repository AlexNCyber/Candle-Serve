use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use candle_core::DType;
use clap::Parser;
use tracing_subscriber::EnvFilter;

use candle_serve::batcher::{BatchConfig, Batcher};
use candle_serve::model::{Embedder, EmbedderOptions, ModelFiles, Pooling, pick_device};
use candle_serve::server::{AppState, ServerLimits, router};

#[derive(Parser, Debug)]
#[command(version, about = "Fast embedding inference server (Candle + axum)")]
struct Args {
    /// Hugging Face model id (BERT-family encoder with tokenizer.json).
    #[arg(
        long,
        env = "MODEL_ID",
        default_value = "sentence-transformers/all-MiniLM-L6-v2"
    )]
    model_id: String,
    /// Git revision on the Hub (branch, tag or commit). Pin this in production.
    #[arg(long, env = "MODEL_REVISION")]
    revision: Option<String>,
    /// Load from a local directory instead of the Hub (e.g. weights baked into an image).
    #[arg(long, env = "MODEL_DIR")]
    model_dir: Option<PathBuf>,

    #[arg(long, env = "HOST", default_value = "0.0.0.0")]
    host: String,
    #[arg(long, env = "PORT", default_value_t = 8080)]
    port: u16,

    /// Force CPU even if the binary was built with CUDA/Metal.
    #[arg(long, env = "CPU")]
    cpu: bool,
    /// Weight dtype. f16/bf16 are for GPU; stay on f32 for CPU.
    #[arg(long, env = "DTYPE", default_value = "f32", value_parser = ["f32", "f16", "bf16"])]
    dtype: String,
    /// Override the pooling declared by the model repo.
    #[arg(long, env = "POOLING", value_enum)]
    pooling: Option<Pooling>,
    /// Return raw (un-normalised) vectors.
    #[arg(long, env = "NO_NORMALIZE")]
    no_normalize: bool,
    /// Max tokens per input; longer inputs are truncated.
    #[arg(long, env = "MAX_LENGTH", default_value_t = 512)]
    max_length: usize,

    /// Max inputs per forward pass.
    #[arg(long, env = "MAX_BATCH_SIZE", default_value_t = 32)]
    max_batch_size: usize,
    /// How long to wait for more requests before running a batch.
    #[arg(long, env = "MAX_WAIT_MS", default_value_t = 2)]
    max_wait_ms: u64,
    /// Queued requests before returning 503.
    #[arg(long, env = "QUEUE_CAPACITY", default_value_t = 1024)]
    queue_capacity: usize,
    #[arg(long, env = "MAX_INPUTS_PER_REQUEST", default_value_t = 512)]
    max_inputs_per_request: usize,
    #[arg(long, env = "BODY_LIMIT_BYTES", default_value_t = 8 * 1024 * 1024)]
    body_limit_bytes: usize,
    #[arg(long, env = "REQUEST_TIMEOUT_SECS", default_value_t = 30)]
    request_timeout_secs: u64,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,tower_http=info".into()),
        )
        .init();
    let args = Args::parse();
    let t0 = Instant::now();

    let files = match &args.model_dir {
        Some(dir) => ModelFiles::from_dir(dir)?,
        None => ModelFiles::from_hub(&args.model_id, args.revision.as_deref()).await?,
    };
    let t_files = t0.elapsed();

    let device = pick_device(args.cpu)?;
    let dtype = match args.dtype.as_str() {
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        _ => DType::F32,
    };
    let embedder = Embedder::load(
        &files,
        device,
        EmbedderOptions {
            dtype,
            pooling: args.pooling,
            normalize: !args.no_normalize,
            max_length: args.max_length,
        },
    )?;
    let t_load = t0.elapsed() - t_files;

    // One throwaway pass so the first real request doesn't pay for lazy init / kernel compile.
    let t_warm = Instant::now();
    let warm = embedder.tokenize(vec!["warmup".into()])?;
    embedder
        .embed(&warm.iter().collect::<Vec<_>>())
        .context("warmup forward pass")?;
    let t_warm = t_warm.elapsed();

    let dim = embedder.dim;
    tracing::info!(
        model = %args.model_id,
        device = ?embedder.device(),
        ?dtype,
        pooling = ?embedder.pooling(),
        dim,
        max_length = embedder.max_length,
        "model ready: files {:?}, load {:?}, warmup {:?}",
        t_files, t_load, t_warm
    );

    let batcher = Batcher::spawn(
        embedder,
        BatchConfig {
            max_batch_size: args.max_batch_size,
            max_wait: Duration::from_millis(args.max_wait_ms),
            queue_capacity: args.queue_capacity,
        },
    );
    let model_id = match &args.model_dir {
        Some(d) if std::env::var_os("MODEL_ID").is_none() => d.display().to_string(),
        _ => args.model_id.clone(),
    };
    let state = Arc::new(AppState {
        batcher,
        model_id,
        dim,
        max_inputs_per_request: args.max_inputs_per_request,
    });
    let app = router(
        state,
        ServerLimits {
            body_limit_bytes: args.body_limit_bytes,
            request_timeout: Duration::from_secs(args.request_timeout_secs),
        },
    );

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    tracing::info!("listening on http://{addr} (startup {:?})", t0.elapsed());
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async { tokio::signal::ctrl_c().await.ok() };
    #[cfg(unix)]
    let term = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("installing SIGTERM handler")
            .recv()
            .await
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<Option<()>>();
    tokio::select! { _ = ctrl_c => {}, _ = term => {} }
    tracing::info!("shutting down");
}
