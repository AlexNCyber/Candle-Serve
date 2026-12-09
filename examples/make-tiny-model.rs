//! cargo run --example make-tiny-model -- ./tiny-model            (2-layer, 32-dim toy)
//! cargo run --example make-tiny-model -- ./minilm-shaped --minilm  (all-MiniLM-L6-v2 dimensions)
//! then: cargo run --release -- --model-dir ./tiny-model
use candle_serve::tiny::{Shape, write_random_model};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "tiny-model".into());
    let shape = if args.iter().any(|a| a == "--minilm") {
        Shape::MINILM_L6
    } else {
        Shape::TINY
    };
    write_random_model(std::path::Path::new(&dir), shape)?;
    println!("wrote random BERT {shape:?} to {dir}");
    Ok(())
}
