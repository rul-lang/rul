#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::io::{self, Write as _};
use std::process;
use std::sync::{Arc, Mutex, RwLock};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

const MAX_KEY_LEN: usize = 256;
const MAX_BODY_LEN: usize = 65_536;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn valid_key(k: &str) -> bool {
    !k.is_empty()
        && k.len() <= MAX_KEY_LEN
        && k.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'~' | b'-'))
}

struct AppState {
    shards: Vec<RwLock<HashMap<Vec<u8>, Bytes>>>,
    shutdown_tx: Mutex<Option<oneshot::Sender<()>>>,
}

impl AppState {
    fn new(workers: usize, shutdown_tx: oneshot::Sender<()>) -> Self {
        let mut shards = Vec::with_capacity(workers);
        for _ in 0..workers {
            shards.push(RwLock::new(HashMap::with_capacity(2048)));
        }
        Self {
            shards,
            shutdown_tx: Mutex::new(Some(shutdown_tx)),
        }
    }

    fn shard_idx(&self, key: &[u8]) -> usize {
        let w = self.shards.len().max(1) as u64;
        usize::try_from(fnv1a_64(key) % w).unwrap_or(0)
    }
}

fn plain_resp(status: StatusCode, body: Bytes, close: bool) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain"),
    );
    if close {
        headers.insert(header::CONNECTION, HeaderValue::from_static("close"));
    }
    (status, headers, body).into_response()
}

async fn health() -> Response {
    plain_resp(StatusCode::OK, Bytes::from_static(b"ok"), false)
}

async fn shutdown(State(state): State<Arc<AppState>>) -> Response {
    if let Ok(mut guard) = state.shutdown_tx.lock() {
        if let Some(tx) = guard.take() {
            let _ = tx.send(());
        }
    }
    plain_resp(StatusCode::OK, Bytes::from_static(b"shutting down"), true)
}

async fn kv_get(State(state): State<Arc<AppState>>, Path(key): Path<String>) -> Response {
    if !valid_key(&key) {
        return plain_resp(
            StatusCode::BAD_REQUEST,
            Bytes::from_static(b"bad request"),
            true,
        );
    }
    let idx = state.shard_idx(key.as_bytes());
    if let Some(shard) = state.shards.get(idx) {
        let guard = shard
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(val) = guard.get(key.as_bytes()) {
            return plain_resp(StatusCode::OK, val.clone(), false);
        }
    }
    plain_resp(
        StatusCode::NOT_FOUND,
        Bytes::from_static(b"not found"),
        false,
    )
}

async fn kv_put(
    State(state): State<Arc<AppState>>,
    Path(key): Path<String>,
    body: Bytes,
) -> Response {
    if !valid_key(&key) {
        return plain_resp(
            StatusCode::BAD_REQUEST,
            Bytes::from_static(b"bad request"),
            true,
        );
    }
    if body.len() > MAX_BODY_LEN {
        return plain_resp(
            StatusCode::PAYLOAD_TOO_LARGE,
            Bytes::from_static(b"payload too large"),
            true,
        );
    }
    let idx = state.shard_idx(key.as_bytes());
    if let Some(shard) = state.shards.get(idx) {
        let mut guard = shard
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key.into_bytes(), body);
    }
    plain_resp(StatusCode::OK, Bytes::from_static(b"ok"), false)
}

async fn kv_del(State(state): State<Arc<AppState>>, Path(key): Path<String>) -> Response {
    if !valid_key(&key) {
        return plain_resp(
            StatusCode::BAD_REQUEST,
            Bytes::from_static(b"bad request"),
            true,
        );
    }
    let idx = state.shard_idx(key.as_bytes());
    if let Some(shard) = state.shards.get(idx) {
        let mut guard = shard
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.remove(key.as_bytes()).is_some() {
            return plain_resp(StatusCode::OK, Bytes::from_static(b"deleted"), false);
        }
    }
    plain_resp(
        StatusCode::NOT_FOUND,
        Bytes::from_static(b"not found"),
        false,
    )
}

async fn fallback_404() -> Response {
    plain_resp(
        StatusCode::NOT_FOUND,
        Bytes::from_static(b"not found"),
        false,
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let port: u16 = match args.get(1) {
        Some(s) => match s.parse::<u16>() {
            Ok(p) => p,
            Err(_) => process::exit(1),
        },
        None => 0,
    };
    let workers: usize = match args.get(2) {
        Some(s) => match s.parse::<usize>() {
            Ok(w) if (1..=8).contains(&w) => w,
            _ => process::exit(1),
        },
        None => 4,
    };

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(_) => process::exit(1),
    };

    rt.block_on(async move {
        let listener = match TcpListener::bind(("127.0.0.1", port)).await {
            Ok(l) => l,
            Err(_) => process::exit(1),
        };
        let local_addr = match listener.local_addr() {
            Ok(a) => a,
            Err(_) => process::exit(1),
        };

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let state = Arc::new(AppState::new(workers, shutdown_tx));

        let app = Router::new()
            .route("/health", get(health))
            .route("/shutdown", post(shutdown))
            .route("/kv/{key}", get(kv_get).put(kv_put).delete(kv_del))
            .fallback(fallback_404)
            .layer(DefaultBodyLimit::max(MAX_BODY_LEN))
            .with_state(state);

        let mut stdout = io::stdout();
        let _ = writeln!(stdout, "READY {}", local_addr.port());
        let _ = stdout.flush();

        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await;
    });
}
