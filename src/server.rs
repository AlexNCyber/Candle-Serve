//! HTTP layer: OpenAI-compatible `/v1/embeddings`, TEI-style `/embed`, health and metrics.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tower_http::timeout::TimeoutLayer;
use tower_http::trace::TraceLayer;

use crate::batcher::{Batcher, SubmitError};

pub struct AppState {
    pub batcher: Batcher,
    pub model_id: String,
    pub dim: usize,
    pub max_inputs_per_request: usize,
}

pub struct ServerLimits {
    pub body_limit_bytes: usize,
    pub request_timeout: Duration,
}

pub fn router(state: Arc<AppState>, limits: ServerLimits) -> Router {
    Router::new()
        .route("/v1/embeddings", post(openai_embeddings))
        .route("/embed", post(tei_embed))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .layer(DefaultBodyLimit::max(limits.body_limit_bytes))
        .layer(TimeoutLayer::with_status_code(
            StatusCode::GATEWAY_TIMEOUT,
            limits.request_timeout,
        ))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

/// A single string or a list of strings.
#[derive(Deserialize)]
#[serde(untagged)]
pub enum Input {
    One(String),
    Many(Vec<String>),
}

impl Input {
    fn into_vec(self) -> Vec<String> {
        match self {
            Input::One(s) => vec![s],
            Input::Many(v) => v,
        }
    }
}

#[derive(Deserialize)]
pub struct OpenAiRequest {
    pub input: Input,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub encoding_format: Option<String>,
}

#[derive(Serialize)]
struct OpenAiResponse {
    object: &'static str,
    data: Vec<OpenAiEmbedding>,
    model: String,
    usage: Usage,
}

#[derive(Serialize)]
struct OpenAiEmbedding {
    object: &'static str,
    index: usize,
    embedding: EmbeddingValue,
}

#[derive(Serialize)]
#[serde(untagged)]
enum EmbeddingValue {
    Float(Vec<f32>),
    /// Little-endian f32 bytes, base64. The official OpenAI Python client asks for this by default.
    Base64(String),
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    total_tokens: usize,
}

async fn openai_embeddings(
    State(st): State<Arc<AppState>>,
    Json(req): Json<OpenAiRequest>,
) -> Result<Json<OpenAiResponse>, ApiError> {
    let base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return Err(ApiError::bad_request(format!(
                "unsupported encoding_format {other:?}"
            )));
        }
    };
    let inputs = validate(&st, req.input.into_vec())?;
    let out = st.batcher.embed(inputs).await?;

    let data = out
        .embeddings
        .into_iter()
        .enumerate()
        .map(|(index, v)| OpenAiEmbedding {
            object: "embedding",
            index,
            embedding: if base64 {
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                EmbeddingValue::Base64(base64::engine::general_purpose::STANDARD.encode(bytes))
            } else {
                EmbeddingValue::Float(v)
            },
        })
        .collect();
    Ok(Json(OpenAiResponse {
        object: "list",
        data,
        model: req.model.unwrap_or_else(|| st.model_id.clone()),
        usage: Usage {
            prompt_tokens: out.prompt_tokens,
            total_tokens: out.prompt_tokens,
        },
    }))
}

#[derive(Deserialize)]
pub struct TeiRequest {
    pub inputs: Input,
}

/// Same shape as Hugging Face text-embeddings-inference: returns `[[f32; dim]; n]`.
async fn tei_embed(
    State(st): State<Arc<AppState>>,
    Json(req): Json<TeiRequest>,
) -> Result<Json<Vec<Vec<f32>>>, ApiError> {
    let inputs = validate(&st, req.inputs.into_vec())?;
    Ok(Json(st.batcher.embed(inputs).await?.embeddings))
}

async fn health(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(json!({ "status": "ok", "model": st.model_id, "dimensions": st.dim }))
}

async fn metrics(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        st.batcher.metrics.render(),
    )
}

fn validate(st: &AppState, inputs: Vec<String>) -> Result<Vec<String>, ApiError> {
    if inputs.is_empty() {
        return Err(ApiError::bad_request("input must not be empty".into()));
    }
    if inputs.len() > st.max_inputs_per_request {
        return Err(ApiError::bad_request(format!(
            "too many inputs: {} (max {})",
            inputs.len(),
            st.max_inputs_per_request
        )));
    }
    Ok(inputs)
}

/// Errors rendered in the OpenAI error shape.
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl ApiError {
    fn bad_request(message: String) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message,
        }
    }
}

impl From<SubmitError> for ApiError {
    fn from(e: SubmitError) -> Self {
        match e {
            SubmitError::QueueFull => Self {
                status: StatusCode::SERVICE_UNAVAILABLE,
                kind: "overloaded",
                message: "server is at capacity, retry shortly".into(),
            },
            SubmitError::WorkerGone => Self {
                status: StatusCode::SERVICE_UNAVAILABLE,
                kind: "unavailable",
                message: "inference worker is not running".into(),
            },
            SubmitError::Inference(m) => Self {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                kind: "inference_error",
                message: m,
            },
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = Json(json!({ "error": { "message": self.message, "type": self.kind } }));
        let mut res = (self.status, body).into_response();
        if self.status == StatusCode::SERVICE_UNAVAILABLE {
            res.headers_mut()
                .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
        }
        res
    }
}
