//! Model loading (local dir or Hugging Face Hub) and the embedding forward pass.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};
use tokenizers::{Encoding, Tokenizer, TruncationParams};

/// How token vectors are reduced to one sentence vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Pooling {
    /// Average over non-padding tokens (all-MiniLM, e5, most sentence-transformers).
    Mean,
    /// Take the [CLS] token (BGE family).
    Cls,
}

/// Paths to everything needed to build an [`Embedder`].
#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub config: PathBuf,
    pub tokenizer: PathBuf,
    pub weights: PathBuf,
    /// sentence-transformers `1_Pooling/config.json`, if the repo has one.
    pub pooling_config: Option<PathBuf>,
}

impl ModelFiles {
    /// Use files already on disk (e.g. baked into a container image).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let need = |name: &str| -> Result<PathBuf> {
            let p = dir.join(name);
            if p.is_file() {
                Ok(p)
            } else {
                bail!("missing {} in {}", name, dir.display())
            }
        };
        let weights = ["model.safetensors", "pytorch_model.bin"]
            .iter()
            .map(|n| dir.join(n))
            .find(|p| p.is_file())
            .with_context(|| {
                format!(
                    "no model.safetensors or pytorch_model.bin in {}",
                    dir.display()
                )
            })?;
        let pooling = dir.join("1_Pooling/config.json");
        Ok(Self {
            config: need("config.json")?,
            tokenizer: need("tokenizer.json")?,
            weights,
            pooling_config: pooling.is_file().then_some(pooling),
        })
    }

    /// Download (or reuse from the local HF cache) the files for `model_id`.
    pub async fn from_hub(model_id: &str, revision: Option<&str>) -> Result<Self> {
        let (owner, name) = model_id
            .split_once('/')
            .with_context(|| format!("model id must look like owner/name, got {model_id:?}"))?;
        let client = hf_hub::HFClient::new().context("creating Hugging Face client")?;
        let repo = client.model(owner, name);
        let get = |file: &'static str| {
            let repo = repo.clone();
            let revision = revision.map(str::to_owned);
            async move {
                repo.download_file()
                    .filename(file)
                    .maybe_revision(revision)
                    .send()
                    .await
                    .with_context(|| format!("downloading {file} from {model_id}"))
            }
        };

        let config = get("config.json").await?;
        let tokenizer = get("tokenizer.json").await?;
        let weights = match get("model.safetensors").await {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!("no safetensors ({e:#}); falling back to pytorch_model.bin");
                get("pytorch_model.bin").await?
            }
        };
        let pooling_config = get("1_Pooling/config.json").await.ok();
        Ok(Self {
            config,
            tokenizer,
            weights,
            pooling_config,
        })
    }

    /// Pooling declared by the sentence-transformers config, if any.
    pub fn declared_pooling(&self) -> Option<Pooling> {
        let raw = std::fs::read_to_string(self.pooling_config.as_ref()?).ok()?;
        let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
        let flag = |k: &str| v.get(k).and_then(|x| x.as_bool()).unwrap_or(false);
        if flag("pooling_mode_cls_token") {
            Some(Pooling::Cls)
        } else if flag("pooling_mode_mean_tokens") {
            Some(Pooling::Mean)
        } else {
            None
        }
    }
}

/// Use CUDA or Metal if this binary was built with them and a device exists; else CPU.
pub fn pick_device(force_cpu: bool) -> Result<Device> {
    if force_cpu {
        return Ok(Device::Cpu);
    }
    if candle_core::utils::cuda_is_available() {
        return Ok(Device::new_cuda(0)?);
    }
    if candle_core::utils::metal_is_available() {
        return Ok(Device::new_metal(0)?);
    }
    Ok(Device::Cpu)
}

pub struct EmbedderOptions {
    pub dtype: DType,
    /// Overrides what the model repo declares.
    pub pooling: Option<Pooling>,
    pub normalize: bool,
    /// Max tokens per input (including special tokens); longer inputs are truncated.
    pub max_length: usize,
}

/// A loaded BERT-family encoder plus its tokenizer. Not `Sync`-shared: it lives on the
/// inference thread owned by the batcher.
pub struct Embedder {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
    dtype: DType,
    pooling: Pooling,
    normalize: bool,
    pad_id: u32,
    pub dim: usize,
    pub max_length: usize,
}

impl Embedder {
    pub fn load(files: &ModelFiles, device: Device, opts: EmbedderOptions) -> Result<Self> {
        let config: Config = serde_json::from_str(
            &std::fs::read_to_string(&files.config).context("reading config.json")?,
        )
        .context("parsing config.json (only BERT-family encoders are supported)")?;

        let max_length = opts.max_length.min(config.max_position_embeddings);
        let mut tokenizer = Tokenizer::from_file(&files.tokenizer)
            .map_err(anyhow::Error::msg)
            .context("loading tokenizer.json")?;
        // We pad ourselves per batch, so turn off any padding baked into tokenizer.json.
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length,
                ..Default::default()
            }))
            .map_err(anyhow::Error::msg)?;

        let is_safetensors = files
            .weights
            .extension()
            .is_some_and(|e| e == "safetensors");
        let vb = if is_safetensors {
            // Memory-mapped: this is what makes cold start fast.
            unsafe { VarBuilder::from_mmaped_safetensors(&[&files.weights], opts.dtype, &device)? }
        } else {
            VarBuilder::from_pth(&files.weights, opts.dtype, &device)?
        };
        let model = BertModel::load(vb, &config).context("building BERT model from weights")?;

        let pooling = opts
            .pooling
            .or_else(|| files.declared_pooling())
            .unwrap_or(Pooling::Mean);
        Ok(Self {
            model,
            tokenizer,
            device,
            dtype: opts.dtype,
            pooling,
            normalize: opts.normalize,
            pad_id: config.pad_token_id as u32,
            dim: config.hidden_size,
            max_length,
        })
    }

    pub fn pooling(&self) -> Pooling {
        self.pooling
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Tokenize (truncated, unpadded). Runs in parallel across inputs via rayon.
    pub fn tokenize(&self, texts: Vec<String>) -> Result<Vec<Encoding>> {
        self.tokenizer
            .encode_batch(texts, true)
            .map_err(anyhow::Error::msg)
    }

    /// One forward pass over a batch. Pads to the longest sequence in the batch only.
    pub fn embed(&self, encs: &[&Encoding]) -> Result<Vec<Vec<f32>>> {
        if encs.is_empty() {
            return Ok(Vec::new());
        }
        let b = encs.len();
        let seq = encs.iter().map(|e| e.len()).max().unwrap_or(0).max(1);

        let mut ids = Vec::with_capacity(b * seq);
        let mut types = Vec::with_capacity(b * seq);
        let mut mask = Vec::with_capacity(b * seq);
        for e in encs {
            let n = e.len();
            ids.extend_from_slice(e.get_ids());
            types.extend_from_slice(e.get_type_ids());
            mask.extend(std::iter::repeat_n(1u32, n));
            ids.extend(std::iter::repeat_n(self.pad_id, seq - n));
            types.extend(std::iter::repeat_n(0u32, seq - n));
            mask.extend(std::iter::repeat_n(0u32, seq - n));
        }
        let ids = Tensor::from_vec(ids, (b, seq), &self.device)?;
        let types = Tensor::from_vec(types, (b, seq), &self.device)?;
        let mask = Tensor::from_vec(mask, (b, seq), &self.device)?;

        let hidden = self.model.forward(&ids, &types, Some(&mask))?; // (b, seq, dim)

        let pooled = match self.pooling {
            Pooling::Cls => hidden.narrow(1, 0, 1)?.squeeze(1)?,
            Pooling::Mean => {
                let m = mask.to_dtype(self.dtype)?.unsqueeze(2)?; // (b, seq, 1)
                let summed = hidden.broadcast_mul(&m)?.sum(1)?; // (b, dim)
                let counts = m.sum(1)?.clamp(1e-9, f64::MAX)?; // (b, 1)
                summed.broadcast_div(&counts)?
            }
        };
        // Do the norm in f32 even when the model runs in f16/bf16.
        let mut out = pooled.to_dtype(DType::F32)?;
        if self.normalize {
            let norm = out.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12, f64::MAX)?;
            out = out.broadcast_div(&norm)?;
        }
        Ok(out.to_vec2::<f32>()?)
    }
}
