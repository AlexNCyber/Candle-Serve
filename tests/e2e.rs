//! End-to-end tests against a tiny randomly initialised BERT (no network needed).

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine as _;
use candle_core::{DType, Device};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use candle_serve::batcher::{BatchConfig, Batcher};
use candle_serve::model::{Embedder, EmbedderOptions, ModelFiles, Pooling};
use candle_serve::server::{AppState, ServerLimits, router};
use candle_serve::tiny::{TINY_DIM, write_tiny_model};

fn embedder(dir: &std::path::Path, pooling: Pooling) -> Embedder {
    let files = ModelFiles::from_dir(dir).unwrap();
    Embedder::load(
        &files,
        Device::Cpu,
        EmbedderOptions {
            dtype: DType::F32,
            pooling: Some(pooling),
            normalize: true,
            max_length: 512,
        },
    )
    .unwrap()
}

fn app(dir: &std::path::Path, max_wait: Duration, queue: usize) -> (Router, Batcher) {
    let batcher = Batcher::spawn(
        embedder(dir, Pooling::Mean),
        BatchConfig {
            max_batch_size: 16,
            max_wait,
            queue_capacity: queue,
        },
    );
    let state = Arc::new(AppState {
        batcher: batcher.clone(),
        model_id: "tiny".into(),
        dim: TINY_DIM,
        max_inputs_per_request: 64,
    });
    let limits = ServerLimits {
        body_limit_bytes: 1 << 20,
        request_timeout: Duration::from_secs(10),
    };
    (router(state, limits), batcher)
}

async fn post(app: &Router, path: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

#[test]
fn padding_does_not_change_embeddings() {
    // The same sentence must embed identically alone and next to a much longer one.
    let dir = tempfile::tempdir().unwrap();
    write_tiny_model(dir.path()).unwrap();
    for pooling in [Pooling::Mean, Pooling::Cls] {
        let e = embedder(dir.path(), pooling);
        let short = e.tokenize(vec!["cat sat".into()]).unwrap();
        let mixed = e
            .tokenize(vec![
                "cat sat".into(),
                "the dog sat on the mat hello world rust is fast".into(),
            ])
            .unwrap();
        let alone = e.embed(&[&short[0]]).unwrap();
        let padded = e.embed(&mixed.iter().collect::<Vec<_>>()).unwrap();
        let diff: f32 = alone[0]
            .iter()
            .zip(&padded[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            diff < 1e-5,
            "{pooling:?}: padding changed embedding by {diff}"
        );
        assert_ne!(padded[0], padded[1]);
    }
}

#[tokio::test]
async fn openai_endpoint_float_and_base64() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_model(dir.path()).unwrap();
    let (app, _) = app(dir.path(), Duration::from_millis(1), 64);

    let (s, body) = post(
        &app,
        "/v1/embeddings",
        json!({"input": ["hello world", "the cat sat"]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_eq!(body["object"], "list");
    assert_eq!(body["model"], "tiny");
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[1]["index"], 1);
    let v0: Vec<f32> = serde_json::from_value(data[0]["embedding"].clone()).unwrap();
    assert_eq!(v0.len(), TINY_DIM);
    assert!((norm(&v0) - 1.0).abs() < 1e-4);
    // [CLS] hello world [SEP] + [CLS] the cat sat [SEP]
    assert_eq!(body["usage"]["prompt_tokens"], 9);

    let (s, b64) = post(
        &app,
        "/v1/embeddings",
        json!({"input": "hello world", "encoding_format": "base64", "model": "my-alias"}),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(b64["model"], "my-alias");
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64["data"][0]["embedding"].as_str().unwrap())
        .unwrap();
    let decoded: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let max_diff = decoded
        .iter()
        .zip(&v0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(max_diff < 1e-6, "base64 and float disagree by {max_diff}");
}

#[tokio::test]
async fn tei_endpoint_health_and_validation() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_model(dir.path()).unwrap();
    let (app, _) = app(dir.path(), Duration::from_millis(1), 64);

    let (s, body) = post(&app, "/embed", json!({"inputs": "rust is fast"})).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(body.as_array().unwrap().len(), 1);
    assert_eq!(body[0].as_array().unwrap().len(), TINY_DIM);

    let (s, body) = post(&app, "/v1/embeddings", json!({"input": []})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");

    let too_many: Vec<&str> = vec!["cat"; 65];
    let (s, _) = post(&app, "/v1/embeddings", json!({ "input": too_many })).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    let (s, _) = post(
        &app,
        "/v1/embeddings",
        json!({"input": "x", "encoding_format": "int8"}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    let res = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let h: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(h["dimensions"], TINY_DIM);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_requests_are_batched_and_correct() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_model(dir.path()).unwrap();
    // Generous wait window so concurrent requests reliably land in the same batch.
    let (app, batcher) = app(dir.path(), Duration::from_millis(50), 256);

    let sentences = [
        "hello world",
        "the cat sat on the mat",
        "rust",
        "candle axum server model",
    ];
    let (_, reference) = post(&app, "/embed", json!({"inputs": sentences})).await;
    let batches_before = batcher
        .metrics
        .batches
        .load(std::sync::atomic::Ordering::Relaxed);

    let n = 64;
    let tasks: Vec<_> = (0..n)
        .map(|i| {
            let app = app.clone();
            let s = sentences[i % sentences.len()];
            tokio::spawn(async move { (i, post(&app, "/embed", json!({ "inputs": s })).await) })
        })
        .collect();
    for t in tasks {
        let (i, (status, body)) = t.await.unwrap();
        assert_eq!(status, StatusCode::OK);
        let got: Vec<f32> = serde_json::from_value(body[0].clone()).unwrap();
        let want: Vec<f32> =
            serde_json::from_value(reference[i % sentences.len()].clone()).unwrap();
        let diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            diff < 1e-5,
            "request {i} got the wrong embedding (diff {diff})"
        );
    }
    let batches = batcher
        .metrics
        .batches
        .load(std::sync::atomic::Ordering::Relaxed)
        - batches_before;
    assert!(
        batches < n as u64 / 2,
        "expected batching, but {n} requests took {batches} batches"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn overload_sheds_with_503_and_never_corrupts() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_model(dir.path()).unwrap();
    // Queue of 1 and no wait window: while the worker is busy in a forward pass,
    // any second queued request must be rejected immediately instead of piling up.
    let (app, batcher) = app(dir.path(), Duration::ZERO, 1);
    let inputs: Vec<&str> = vec!["the dog sat on the mat hello world rust is fast"; 64];
    let tasks: Vec<_> = (0..256)
        .map(|_| {
            let app = app.clone();
            let inputs = inputs.clone();
            tokio::spawn(async move { post(&app, "/embed", json!({ "inputs": inputs })).await })
        })
        .collect();
    let (mut ok, mut shed) = (0, 0);
    for t in tasks {
        let (s, body) = t.await.unwrap();
        match s {
            StatusCode::OK => {
                assert_eq!(body.as_array().unwrap().len(), 64);
                ok += 1;
            }
            StatusCode::SERVICE_UNAVAILABLE => {
                assert_eq!(body["error"]["type"], "overloaded");
                shed += 1;
            }
            other => panic!("unexpected status {other}: {body}"),
        }
    }
    assert!(ok > 0 && shed > 0, "ok={ok} shed={shed}");
    let rejected = batcher
        .metrics
        .rejected
        .load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(rejected, shed);
}
