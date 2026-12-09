//! Writes a tiny, randomly initialised BERT model to a directory in the same layout as a
//! Hugging Face repo. Used by the tests and the `make-tiny-model` example so the whole
//! server can be exercised without network access. Its embeddings are meaningless.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use candle_transformers::models::bert::{BertModel, Config};
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::processors::template::TemplateProcessing;

pub const TINY_DIM: usize = 32;

/// Shape of the random model to write.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub vocab_size: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub max_positions: usize,
}

impl Shape {
    pub const TINY: Shape = Shape {
        vocab_size: 0,
        hidden: TINY_DIM,
        layers: 2,
        heads: 4,
        intermediate: 64,
        max_positions: 64,
    };
    /// Same dimensions as sentence-transformers/all-MiniLM-L6-v2, for realistic benchmarks.
    pub const MINILM_L6: Shape = Shape {
        vocab_size: 30522,
        hidden: 384,
        layers: 6,
        heads: 12,
        intermediate: 1536,
        max_positions: 512,
    };
}

pub fn write_tiny_model(dir: &Path) -> Result<()> {
    write_random_model(dir, Shape::TINY)
}

pub fn write_random_model(dir: &Path, shape: Shape) -> Result<()> {
    std::fs::create_dir_all(dir)?;

    let words = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "a", "cat", "dog", "sat", "on", "mat", "hello",
        "world", "rust", "is", "fast", "candle", "axum", "server", "model",
    ];
    let vocab: HashMap<String, u32> = words
        .iter()
        .enumerate()
        .map(|(i, w)| (w.to_string(), i as u32))
        .collect();

    let config = Config {
        vocab_size: shape.vocab_size.max(words.len()),
        hidden_size: shape.hidden,
        num_hidden_layers: shape.layers,
        num_attention_heads: shape.heads,
        intermediate_size: shape.intermediate,
        max_position_embeddings: shape.max_positions,
        ..Default::default()
    };
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "intermediate_size": config.intermediate_size,
            "hidden_act": "gelu",
            "hidden_dropout_prob": 0.1,
            "max_position_embeddings": config.max_position_embeddings,
            "type_vocab_size": 2,
            "initializer_range": 0.02,
            "layer_norm_eps": 1e-12,
            "pad_token_id": 0,
            "model_type": "bert"
        }))?,
    )?;

    let wl = WordLevel::builder()
        .vocab(vocab.into_iter().collect())
        .unk_token("[UNK]".into())
        .build()
        .map_err(anyhow::Error::msg)?;
    let mut tok = Tokenizer::new(wl);
    tok.with_pre_tokenizer(Some(Whitespace {}));
    tok.with_post_processor(Some(
        TemplateProcessing::builder()
            .try_single("[CLS] $A [SEP]")
            .map_err(anyhow::Error::msg)?
            .special_tokens(vec![("[CLS]", 2), ("[SEP]", 3)])
            .build()?,
    ));
    tok.save(dir.join("tokenizer.json"), false)
        .map_err(anyhow::Error::msg)?;

    // Let BertModel::load create every tensor it expects, then randomise them.
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    BertModel::load(vb, &config)?;
    for var in varmap.all_vars() {
        var.set(&Tensor::randn(0f32, 0.05, var.shape(), &Device::Cpu)?)?;
    }
    varmap.save(dir.join("model.safetensors"))?;
    Ok(())
}
