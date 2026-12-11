use axum::{
    body::{Body, HttpBody},
    extract::Request,
    extract::State,
    http::StatusCode,
    http::{header, HeaderValue},
    middleware::Next,
    response::IntoResponse,
    response::Response,
};
use http_body::{Frame, SizeHint};
use rand::Rng;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, OwnedSemaphorePermit, Semaphore, TryAcquireError};
use tower::{Layer, Service};
use tower_http::classify::ServerErrorsFailureClass;
use tower_http::trace::{MakeSpan, OnFailure, OnRequest, OnResponse, TraceLayer};
use tracing::{debug, error, field::Empty, info, info_span, warn, Span};
use tracing_opentelemetry::OpenTelemetrySpanExt;

pub use crate::core::token_bucket::TokenBucket;

use crate::metrics::RouterMetrics;
use crate::server::AppState;

static EMBEDDINGS_QUEUE_SIZE: AtomicU64 = AtomicU64::new(0);

/// Generate OpenAI-compatible request ID based on endpoint
fn generate_request_id(path: &str) -> String {
    let prefix = if path.contains("/chat/completions") {
        "chatcmpl-"
    } else if path.contains("/completions") {
        "cmpl-"
    } else if path.contains("/generate") {
        "gnt-"
    } else {
        "req-"
    };

    // Generate a random string similar to OpenAI's format
    let chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let mut rng = rand::rng();
    let random_part: String = (0..24)
        .map(|_| {
            let idx = rng.random_range(0..chars.len());
            chars.chars().nth(idx).unwrap()
        })
        .collect();

    format!("{}{}", prefix, random_part)
}

/// Extension type for storing request ID
#[derive(Clone, Debug)]
pub struct RequestId(pub String);

/// Tower Layer for request ID middleware
#[derive(Clone)]
pub struct RequestIdLayer {
    headers: Arc<Vec<String>>,
}

impl RequestIdLayer {
    pub fn new(headers: Vec<String>) -> Self {
        Self {
            headers: Arc::new(headers),
        }
    }
}

impl<S> Layer<S> for RequestIdLayer {
    type Service = RequestIdMiddleware<S>;

    fn layer(&self, inner: S) -> Self::Service {
        RequestIdMiddleware {
            inner,
            headers: self.headers.clone(),
        }
    }
}

/// Tower Service for request ID middleware
#[derive(Clone)]
pub struct RequestIdMiddleware<S> {
    inner: S,
    headers: Arc<Vec<String>>,
}

impl<S> Service<Request> for RequestIdMiddleware<S>
where
    S: Service<Request, Response = Response> + Send + 'static,
    S::Future: Send + 'static,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<Self::Response, Self::Error>> + Send>,
    >;

    fn poll_ready(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut req: Request) -> Self::Future {
        let headers = self.headers.clone();

        // Extract request ID from headers or generate new one
        let mut request_id = None;

        for header_name in headers.iter() {
            if let Some(header_value) = req.headers().get(header_name) {
                if let Ok(value) = header_value.to_str() {
                    request_id = Some(value.to_string());
                    break;
                }
            }
        }

        let request_id = request_id.unwrap_or_else(|| generate_request_id(req.uri().path()));

        // Insert request ID into request extensions for other middleware/handlers to use
        req.extensions_mut().insert(RequestId(request_id.clone()));

        // Call the inner service
        let future = self.inner.call(req);

        Box::pin(async move {
            let mut response = future.await?;

            // Add request ID to response headers
            response.headers_mut().insert(
                "x-request-id",
                HeaderValue::from_str(&request_id)
                    .unwrap_or_else(|_| HeaderValue::from_static("invalid-request-id")),
            );

            Ok(response)
        })
    }
}

// ============= Logging Middleware =============

/// Custom span maker that includes request ID
#[derive(Clone, Debug)]
pub struct RequestSpan;

impl<B> MakeSpan<B> for RequestSpan {
    fn make_span(&mut self, request: &Request<B>) -> Span {
        let request_path = request.uri().path();
        if !crate::otel_trace::is_otel_enabled()
            || crate::otel_trace::is_excluded_http_path(request_path)
        {
            return Span::none();
        }

        // Don't try to extract request ID here - it won't be available yet
        // The RequestIdLayer runs after TraceLayer creates the span

        // Use MatchedPath (route template) when available for low-cardinality
        // span names, falling back to the raw URI path otherwise.
        let route = request
            .extensions()
            .get::<axum::extract::MatchedPath>()
            .map(axum::extract::MatchedPath::as_str);
        let path_for_name = route.unwrap_or(request_path);

        let span = info_span!(
            target: "otel_trace",
            "http_request",
            otel.kind = "server",
            otel.name = %format_args!("{} {}", request.method(), path_for_name),
            http.request.method = %request.method(),
            http.route = Empty,
            url.path = %request_path,
            http.response.status_code = Empty,
            request_id = Empty,  // Will be set later
            latency_ms = Empty,
            error = Empty,
        );

        if let Some(route) = route {
            span.record("http.route", route);
        }

        // Extract W3C TraceContext (traceparent/tracestate) from incoming request
        // headers and set it as the parent context on this span. This links the
        // router's span as a child of the upstream caller's trace.
        if !span.is_disabled() {
            let parent_cx = crate::otel_trace::extract_trace_context_http(request.headers());
            span.set_parent(parent_cx);
        }

        span
    }
}

/// Custom on_request handler
#[derive(Clone, Debug)]
pub struct RequestLogger;

impl<B> OnRequest<B> for RequestLogger {
    fn on_request(&mut self, request: &Request<B>, span: &Span) {
        let _enter = span.enter();

        // Try to get the request ID from extensions
        // This will work if RequestIdLayer has already run
        if let Some(request_id) = request.extensions().get::<RequestId>() {
            span.record("request_id", request_id.0.as_str());
        }

        // Log the request start
        debug!(
            target: "vllm_router_rs::request",
            "started processing request"
        );
    }
}

/// Custom on_response handler
#[derive(Clone, Debug)]
pub struct ResponseLogger {
    _start_time: Instant,
}

impl Default for ResponseLogger {
    fn default() -> Self {
        Self {
            _start_time: Instant::now(),
        }
    }
}

impl<B> OnResponse<B> for ResponseLogger {
    fn on_response(self, response: &Response<B>, latency: std::time::Duration, span: &Span) {
        let status = response.status();

        if !span.is_disabled() {
            // Record OTel semantic convention attributes only when a real span exists.
            span.record("http.response.status_code", status.as_u16());
            span.record("latency_ms", latency.as_secs_f64() * 1000.0);

            if status.is_server_error() {
                span.set_status(opentelemetry::trace::Status::error(format!(
                    "HTTP {}",
                    status.as_u16()
                )));
            }
        }

        // Log the response completion
        let _enter = span.enter();
        if status.is_server_error() {
            error!(
                target: "vllm_router_rs::response",
                "request failed with server error"
            );
        } else if status.is_client_error() {
            warn!(
                target: "vllm_router_rs::response",
                "request failed with client error"
            );
        } else {
            debug!(
                target: "vllm_router_rs::response",
                "finished processing request"
            );
        }
    }
}

/// Custom on_failure handler for pre-response errors (e.g. connection drops).
#[derive(Clone, Debug, Default)]
pub struct FailureLogger;

impl OnFailure<ServerErrorsFailureClass> for FailureLogger {
    fn on_failure(
        &mut self,
        failure: ServerErrorsFailureClass,
        latency: std::time::Duration,
        span: &Span,
    ) {
        let message = match &failure {
            ServerErrorsFailureClass::StatusCode(code) => {
                format!("response failed with status {code}")
            }
            ServerErrorsFailureClass::Error(err) => {
                format!("request failed: {err}")
            }
        };

        let _enter = span.enter();
        error!(
            target: "vllm_router_rs::response",
            "{message}"
        );

        if !span.is_disabled() {
            span.record("latency_ms", latency.as_secs_f64() * 1000.0);
            span.record("error", message.as_str());
            span.set_status(opentelemetry::trace::Status::error(message));
        }
    }
}

/// Create a configured TraceLayer for HTTP logging
/// Note: Actual request/response logging with request IDs is done in RequestIdService
pub fn create_logging_layer() -> TraceLayer<
    tower_http::classify::SharedClassifier<tower_http::classify::ServerErrorsAsFailures>,
    RequestSpan,
    RequestLogger,
    ResponseLogger,
    (),
    (),
    FailureLogger,
> {
    TraceLayer::new_for_http()
        .make_span_with(RequestSpan)
        .on_request(RequestLogger)
        .on_response(ResponseLogger::default())
        .on_body_chunk(())
        .on_eos(())
        .on_failure(FailureLogger)
}

/// Structured logging data for requests
#[derive(Debug, serde::Serialize)]
pub struct RequestLogEntry {
    pub timestamp: String,
    pub request_id: String,
    pub method: String,
    pub uri: String,
    pub status: u16,
    pub latency_ms: u64,
    pub user_agent: Option<String>,
    pub remote_addr: Option<String>,
    pub error: Option<String>,
}

/// Log a request with structured data
pub fn log_request(entry: RequestLogEntry) {
    if entry.status >= 500 {
        tracing::error!(
            target: "vllm_router_rs::http",
            request_id = %entry.request_id,
            method = %entry.method,
            uri = %entry.uri,
            status = entry.status,
            latency_ms = entry.latency_ms,
            user_agent = ?entry.user_agent,
            remote_addr = ?entry.remote_addr,
            error = ?entry.error,
            "HTTP request failed"
        );
    } else if entry.status >= 400 {
        tracing::warn!(
            target: "vllm_router_rs::http",
            request_id = %entry.request_id,
            method = %entry.method,
            uri = %entry.uri,
            status = entry.status,
            latency_ms = entry.latency_ms,
            user_agent = ?entry.user_agent,
            remote_addr = ?entry.remote_addr,
            "HTTP request client error"
        );
    } else {
        tracing::info!(
            target: "vllm_router_rs::http",
            request_id = %entry.request_id,
            method = %entry.method,
            uri = %entry.uri,
            status = entry.status,
            latency_ms = entry.latency_ms,
            user_agent = ?entry.user_agent,
            remote_addr = ?entry.remote_addr,
            "HTTP request completed"
        );
    }
}

// ============ Concurrency Limiting with Queue Support ============

/// Request waiting for admission. The queue-budget permit is owned by
/// `QueueMembership` on the request task, so a client cancel frees the slot
/// even while an earlier waiter is blocked in the processor.
struct QueuedRequest {
    id: u64,
    /// Time when the request was queued
    queued_at: tokio::time::Instant,
    /// Channel to send the permit back when acquired
    permit_tx: oneshot::Sender<Result<QueueGrant, QueueRejection>>,
}

struct QueueInner {
    slots: Arc<Semaphore>,
    entries: Mutex<VecDeque<QueuedRequest>>,
    notify: tokio::sync::Notify,
    senders: AtomicUsize,
    closed: AtomicBool,
    next_id: AtomicU64,
}

impl QueueInner {
    fn lock_entries(&self) -> std::sync::MutexGuard<'_, VecDeque<QueuedRequest>> {
        self.entries.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn pop(&self) -> Option<QueuedRequest> {
        self.lock_entries().pop_front()
    }

    async fn recv(&self) -> Option<QueuedRequest> {
        loop {
            // Register before reading the queue so an enqueue cannot land in
            // the gap between an empty check and `notified()`.
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(request) = self.pop() {
                return Some(request);
            }
            if self.closed.load(Ordering::Acquire) {
                return None;
            }
            notified.await;
        }
    }
}

/// Holds one queue-budget permit until the request leaves the queue or is canceled.
struct QueueMembership {
    inner: Arc<QueueInner>,
    id: u64,
    permit: Option<OwnedSemaphorePermit>,
}

impl Drop for QueueMembership {
    fn drop(&mut self) {
        let mut entries = self.inner.lock_entries();
        if let Some(pos) = entries.iter().position(|entry| entry.id == self.id) {
            // Still buffered behind the processor. Dropping the sender cancels
            // admission without waiting for that head to advance.
            entries.remove(pos);
        }
        drop(entries);
        self.permit.take();
    }
}

pub struct ConcurrencyQueueSender {
    inner: Arc<QueueInner>,
}

impl Clone for ConcurrencyQueueSender {
    fn clone(&self) -> Self {
        self.inner.senders.fetch_add(1, Ordering::Relaxed);
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Drop for ConcurrencyQueueSender {
    fn drop(&mut self) {
        if self.inner.senders.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.inner.closed.store(true, Ordering::Release);
            self.inner.notify.notify_waiters();
        }
    }
}

impl ConcurrencyQueueSender {
    fn try_enqueue(
        &self,
    ) -> Option<(
        QueueMembership,
        oneshot::Receiver<Result<QueueGrant, QueueRejection>>,
    )> {
        let permit = Arc::clone(&self.inner.slots).try_acquire_owned().ok()?;
        let (permit_tx, permit_rx) = oneshot::channel();
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let mut entries = self.inner.lock_entries();
        if self.inner.closed.load(Ordering::Acquire) {
            return None;
        }
        entries.push_back(QueuedRequest {
            id,
            queued_at: tokio::time::Instant::now(),
            permit_tx,
        });
        drop(entries);
        self.inner.notify.notify_one();
        Some((
            QueueMembership {
                inner: Arc::clone(&self.inner),
                id,
                permit: Some(permit),
            },
            permit_rx,
        ))
    }
}

#[derive(Debug)]
enum QueueRejection {
    DeadlineExpired,
    SemaphoreClosed,
}

/// Own both reservations across the oneshot handoff until dispatch starts.
struct QueueGrant {
    permit: OwnedSemaphorePermit,
    rate: Option<crate::core::token_bucket::TokenReservation>,
}

impl QueueGrant {
    fn dispatch(self) -> OwnedSemaphorePermit {
        if let Some(rate) = self.rate {
            rate.commit();
        }
        self.permit
    }
}

/// Queue metrics for monitoring
#[derive(Debug, Default)]
pub struct QueueMetrics {
    pub total_queued: std::sync::atomic::AtomicU64,
    pub current_queued: std::sync::atomic::AtomicU64,
    pub total_timeout: std::sync::atomic::AtomicU64,
    pub total_rejected: std::sync::atomic::AtomicU64,
}

/// Queue processor that handles queued requests
pub struct QueueProcessor {
    token_bucket: Option<Arc<TokenBucket>>,
    concurrency_semaphore: Arc<Semaphore>,
    queue: Arc<QueueInner>,
    queue_timeout: Duration,
}

impl QueueProcessor {
    fn new(
        token_bucket: Option<Arc<TokenBucket>>,
        concurrency_semaphore: Arc<Semaphore>,
        queue: Arc<QueueInner>,
        queue_timeout: Duration,
    ) -> Self {
        Self {
            token_bucket,
            concurrency_semaphore,
            queue,
            queue_timeout,
        }
    }

    pub async fn run(self) {
        let Self {
            token_bucket,
            concurrency_semaphore,
            queue,
            queue_timeout,
        } = self;
        info!("Starting concurrency queue processor");

        // Process queued requests in order. Each request keeps its queue-budget
        // permit on the waiter until that waiter completes or is canceled.
        while let Some(mut queued) = queue.recv().await {
            let deadline = queued.queued_at + queue_timeout;
            let acquisition = tokio::time::timeout_at(
                deadline,
                admit_queued(&mut queued, deadline, &token_bucket, &concurrency_semaphore),
            )
            .await;

            match acquisition {
                Ok(Some(Ok(grant))) => {
                    if queued.permit_tx.send(Ok(grant)).is_err() {
                        debug!("Queued request was cancelled before permit delivery");
                    }
                }
                Ok(Some(Err(reason))) => {
                    debug!(?reason, "Queue: request rejected");
                    let _ = queued.permit_tx.send(Err(reason));
                }
                Ok(None) => {
                    debug!("Queued request was cancelled while waiting for a permit or rate token");
                }
                Err(_) => {
                    warn!("Queue: request timed out waiting for a permit or rate token");
                    let _ = queued.permit_tx.send(Err(QueueRejection::DeadlineExpired));
                }
            }
        }

        warn!("Concurrency queue processor shutting down");
    }
}

/// Admit one dequeued request. `timeout_at` polls this future before its timer,
/// so a permit that becomes ready on the same poll as an already-expired
/// deadline would otherwise be granted. Recheck the deadline after each wait.
async fn admit_queued(
    queued: &mut QueuedRequest,
    deadline: tokio::time::Instant,
    token_bucket: &Option<Arc<TokenBucket>>,
    concurrency_semaphore: &Arc<Semaphore>,
) -> Option<Result<QueueGrant, QueueRejection>> {
    if tokio::time::Instant::now() >= deadline {
        return Some(Err(QueueRejection::DeadlineExpired));
    }

    let permit = tokio::select! {
        biased;
        _ = queued.permit_tx.closed() => return None,
        result = Arc::clone(concurrency_semaphore).acquire_owned() => match result {
            Ok(permit) => permit,
            Err(_) => return Some(Err(QueueRejection::SemaphoreClosed)),
        },
    };

    if queued.permit_tx.is_closed() {
        return None;
    }
    if tokio::time::Instant::now() >= deadline {
        return Some(Err(QueueRejection::DeadlineExpired));
    }

    let Some(token_bucket) = token_bucket.as_ref() else {
        return Some(Ok(QueueGrant { permit, rate: None }));
    };

    loop {
        if queued.permit_tx.is_closed() {
            return None;
        }

        tokio::select! {
            biased;
            _ = queued.permit_tx.closed() => return None,
            _ = token_bucket.wait_until_available(1.0) => {}
        }

        if queued.permit_tx.is_closed() {
            return None;
        }
        if tokio::time::Instant::now() >= deadline {
            return Some(Err(QueueRejection::DeadlineExpired));
        }

        if let Ok(rate) = token_bucket.try_reserve(1.0).await {
            if tokio::time::Instant::now() >= deadline {
                return Some(Err(QueueRejection::DeadlineExpired));
            }
            return Some(Ok(QueueGrant {
                permit,
                rate: Some(rate),
            }));
        }
    }
}

/// State for the concurrency limiter
pub struct ConcurrencyLimiter {
    pub queue_tx: Option<ConcurrencyQueueSender>,
}

impl ConcurrencyLimiter {
    /// Create new concurrency limiter with optional queue
    pub fn new(
        token_bucket: Option<Arc<TokenBucket>>,
        concurrency_semaphore: Arc<Semaphore>,
        queue_size: usize,
        queue_timeout: Duration,
    ) -> (Self, Option<QueueProcessor>) {
        if queue_size > 0 {
            let queue = Arc::new(QueueInner {
                slots: Arc::new(Semaphore::new(queue_size)),
                entries: Mutex::new(VecDeque::new()),
                notify: tokio::sync::Notify::new(),
                senders: AtomicUsize::new(1),
                closed: AtomicBool::new(false),
                next_id: AtomicU64::new(1),
            });
            let processor = QueueProcessor::new(
                token_bucket,
                concurrency_semaphore,
                Arc::clone(&queue),
                queue_timeout,
            );

            (
                Self {
                    queue_tx: Some(ConcurrencyQueueSender { inner: queue }),
                },
                Some(processor),
            )
        } else {
            (Self { queue_tx: None }, None)
        }
    }
}

/// Hold the concurrency slot until the response body has been fully sent.
///
/// `next.run()` returns as soon as the upstream response head is ready. On a streaming
/// endpoint the body is still being forwarded at that point, so releasing the permit
/// there frees the slot at the first token instead of at the end of generation, and
/// `--max-concurrent-requests` ends up bounding time-to-first-token rather than
/// concurrent generations. Moving the permit into the body ties the slot to the whole
/// response, including a client disconnect, which drops the body.
fn hold_permit_for_body(response: Response, permit: OwnedSemaphorePermit) -> Response {
    let (parts, body) = response.into_parts();
    if body.is_end_stream() {
        drop(permit);
        Response::from_parts(parts, body)
    } else {
        Response::from_parts(
            parts,
            Body::new(ConcurrencyBody {
                body,
                permit: Some(permit),
            }),
        )
    }
}

struct ConcurrencyBody {
    body: Body,
    permit: Option<OwnedSemaphorePermit>,
}

impl HttpBody for ConcurrencyBody {
    type Data = bytes::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let frame = std::pin::Pin::new(&mut self.body).poll_frame(cx);
        if matches!(frame, std::task::Poll::Ready(None | Some(Err(_)))) || self.body.is_end_stream()
        {
            self.permit.take();
        }
        frame
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

struct EmbeddingsQueueMetricGuard(bool);

impl EmbeddingsQueueMetricGuard {
    fn new(is_embeddings: bool) -> Self {
        if is_embeddings {
            let new_val = EMBEDDINGS_QUEUE_SIZE.fetch_add(1, Ordering::Relaxed) + 1;
            RouterMetrics::set_embeddings_queue_size(new_val as usize);
        }
        Self(is_embeddings)
    }
}

impl Drop for EmbeddingsQueueMetricGuard {
    fn drop(&mut self) {
        if self.0 {
            let new_val = EMBEDDINGS_QUEUE_SIZE.fetch_sub(1, Ordering::Relaxed) - 1;
            RouterMetrics::set_embeddings_queue_size(new_val as usize);
        }
    }
}

/// Why admission failed before the request could run.
enum RejectionCause {
    /// A concurrency permit was available, but the rate bucket was empty.
    Rate,
    /// No concurrency permit, or the queue could not take another waiter.
    Concurrency,
}

/// A 429 carrying a `Retry-After` hint.
///
/// Without the header OpenAI-compatible SDKs treat the 429 as non-retryable and
/// surface it to the caller instead of backing off, so a bare 429 turns a transient
/// queue-full into a hard failure. A rate rejection reports the bucket refill time.
/// A concurrency rejection uses a one-second floor: streaming responses hold their
/// permits until the body ends, and the bucket cannot predict that. Using the
/// bucket there advertises `Retry-After: 1` whenever it happens to be full.
async fn too_many_requests(token_bucket: Option<&TokenBucket>, cause: RejectionCause) -> Response {
    let seconds = match cause {
        RejectionCause::Rate => {
            let bucket = token_bucket.expect("rate rejection requires a token bucket");
            bucket.seconds_until_available(1.0).await.ceil() as u64
        }
        RejectionCause::Concurrency => 1,
    };
    let mut response = StatusCode::TOO_MANY_REQUESTS.into_response();
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from(seconds.max(1)));
    response
}

/// Middleware function for concurrency limiting with optional queuing
pub async fn concurrency_limit_middleware(
    State(app_state): State<Arc<AppState>>,
    request: Request<axum::body::Body>,
    next: Next,
) -> Response {
    // Identify if this is an embeddings request based on path
    let is_embeddings = request.uri().path().contains("/v1/embeddings");
    let token_bucket = app_state.context.rate_limiter.clone();
    let concurrency_semaphore = app_state.context.concurrency_semaphore.clone();
    let mut rejection = RejectionCause::Concurrency;

    // Acquire concurrency before consuming a rate token. An unset rate limit
    // skips the bucket entirely.
    match concurrency_semaphore.clone().try_acquire_owned() {
        Ok(permit) => {
            let rate_denied = match token_bucket.as_ref() {
                Some(bucket) => bucket.try_acquire(1.0).await.is_err(),
                None => false,
            };
            if rate_denied {
                drop(permit);
                rejection = RejectionCause::Rate;
                warn!("Rate limit exhausted, attempting to queue request");
            } else {
                debug!("Acquired concurrency permit");
                let response = next.run(request).await;
                return hold_permit_for_body(response, permit);
            }
        }
        Err(TryAcquireError::Closed) => {
            warn!("Concurrency limiter closed; returning 503");
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
        Err(TryAcquireError::NoPermits) => {
            debug!("Concurrency permits exhausted");
        }
    }

    // No concurrency permit or rate token is available. Queue if enabled.
    if let Some(queue_tx) = &app_state.concurrency_queue_tx {
        debug!("No immediate admission available, attempting to queue request");

        match queue_tx.try_enqueue() {
            Some((membership, permit_rx)) => {
                let queue_metric = EmbeddingsQueueMetricGuard::new(is_embeddings);
                let permit_result = permit_rx.await;
                drop(queue_metric);
                drop(membership);

                match permit_result {
                    Ok(Ok(grant)) => {
                        debug!("Acquired concurrency permit from queue");
                        let permit = grant.dispatch();
                        let response = next.run(request).await;
                        hold_permit_for_body(response, permit)
                    }
                    Ok(Err(reason)) => {
                        let status = match reason {
                            QueueRejection::DeadlineExpired => StatusCode::REQUEST_TIMEOUT,
                            QueueRejection::SemaphoreClosed => StatusCode::SERVICE_UNAVAILABLE,
                        };
                        warn!("Queue returned error status: {}", status);
                        status.into_response()
                    }
                    Err(_) => {
                        error!("Queue response channel closed");
                        StatusCode::INTERNAL_SERVER_ERROR.into_response()
                    }
                }
            }
            None => {
                warn!("Request queue is full, returning 429");
                too_many_requests(token_bucket.as_deref(), rejection).await
            }
        }
    } else {
        warn!("No admission capacity available and queuing is disabled, returning 429");
        too_many_requests(token_bucket.as_deref(), rejection).await
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod queue_grant_tests {
    use super::*;

    async fn delivered_grant() -> (
        Arc<TokenBucket>,
        Arc<Semaphore>,
        oneshot::Receiver<Result<QueueGrant, QueueRejection>>,
    ) {
        let bucket = Arc::new(TokenBucket::new(1, 1));
        let semaphore = Arc::new(Semaphore::new(1));
        let (limiter, processor) = ConcurrencyLimiter::new(
            Some(bucket.clone()),
            semaphore.clone(),
            1,
            Duration::from_secs(5),
        );
        let queue_tx = limiter.queue_tx.unwrap();
        let (membership, permit_rx) = queue_tx.try_enqueue().unwrap();
        // Drive the real processor to completion without polling the receiver.
        // The membership must stay alive until the processor has taken the entry.
        drop(queue_tx);
        processor.unwrap().run().await;
        drop(membership);
        (bucket, semaphore, permit_rx)
    }

    #[tokio::test]
    async fn failed_send_refunds_both_reservations() {
        let bucket = Arc::new(TokenBucket::new(1, 1));
        let semaphore = Arc::new(Semaphore::new(1));
        let grant = QueueGrant {
            permit: semaphore.clone().acquire_owned().await.unwrap(),
            rate: Some(bucket.try_reserve(1.0).await.unwrap()),
        };
        let (tx, rx) = oneshot::channel();
        drop(rx);
        let delivery = tx.send(grant);
        assert!(delivery.is_err());
        drop(delivery);
        assert_eq!(semaphore.available_permits(), 1);
        assert!(bucket.try_acquire(1.0).await.is_ok());
        assert!(bucket.try_acquire(1.0).await.is_err());
    }

    #[tokio::test]
    async fn unread_successful_handoff_reserves_then_refunds_rate_token() {
        let (bucket, semaphore, rx) = delivered_grant().await;
        assert_eq!(semaphore.available_permits(), 0);
        // The queued grant must prevent a competing admission spending its token.
        assert!(bucket.try_acquire(1.0).await.is_err());
        drop(rx);
        assert_eq!(semaphore.available_permits(), 1);
        assert!(bucket.try_acquire(1.0).await.is_ok());
        assert!(bucket.try_acquire(1.0).await.is_err());
    }

    #[tokio::test]
    async fn received_grant_cancelled_before_dispatch_refunds_rate_token() {
        let (bucket, semaphore, rx) = delivered_grant().await;
        let grant = rx.await.unwrap().unwrap();
        drop(grant);
        assert_eq!(semaphore.available_permits(), 1);
        assert!(bucket.try_acquire(1.0).await.is_ok());
    }

    #[tokio::test]
    async fn dispatched_grant_charges_once_and_completion_does_not_refund() {
        let (bucket, semaphore, rx) = delivered_grant().await;
        let permit = rx.await.unwrap().unwrap().dispatch();
        assert_eq!(semaphore.available_permits(), 0);
        assert!(bucket.try_acquire(1.0).await.is_err());
        drop(permit);
        assert_eq!(semaphore.available_permits(), 1);
        assert!(bucket.try_acquire(1.0).await.is_err());
    }

    #[tokio::test]
    async fn dequeued_waiter_stays_inside_queue_budget() {
        let semaphore = Arc::new(Semaphore::new(0));
        let (limiter, processor) = ConcurrencyLimiter::new(
            Some(Arc::new(TokenBucket::new(4, 100))),
            semaphore,
            1,
            Duration::from_secs(5),
        );
        let queue = limiter.queue_tx.unwrap();
        let processor = tokio::spawn(processor.unwrap().run());
        let (waiter, rx) = queue.try_enqueue().unwrap();
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        assert!(
            queue.try_enqueue().is_none(),
            "popping the waiter must not free a queue slot"
        );
        drop(waiter);
        drop(rx);
        drop(queue);
        processor.await.unwrap();
    }

    #[tokio::test]
    async fn canceled_tail_frees_queue_budget_while_head_is_blocked() {
        let semaphore = Arc::new(Semaphore::new(0));
        let (limiter, processor) = ConcurrencyLimiter::new(
            Some(Arc::new(TokenBucket::new(8, 100))),
            semaphore.clone(),
            2,
            Duration::from_secs(5),
        );
        let queue = limiter.queue_tx.unwrap();
        let processor = tokio::spawn(processor.unwrap().run());
        let (head, head_rx) = queue.try_enqueue().unwrap();
        let (tail, _tail_rx) = queue.try_enqueue().unwrap();
        assert!(queue.try_enqueue().is_none());
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        drop(tail);
        let (replacement, replacement_rx) = queue
            .try_enqueue()
            .expect("canceled tail must free its queue slot while the head is still blocked");
        assert!(queue.try_enqueue().is_none());

        semaphore.add_permits(2);
        let head_grant = tokio::time::timeout(Duration::from_secs(1), head_rx)
            .await
            .expect("head should be admitted once a permit exists")
            .unwrap();
        assert!(head_grant.is_ok());
        let replacement_grant = tokio::time::timeout(Duration::from_secs(1), replacement_rx)
            .await
            .expect("replacement should be admitted after the head")
            .unwrap();
        assert!(replacement_grant.is_ok());
        drop(head_grant);
        drop(replacement_grant);
        drop(head);
        drop(replacement);
        drop(queue);
        processor.await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn ready_permit_after_deadline_is_not_granted() {
        let semaphore = Arc::new(Semaphore::new(0));
        let bucket = Some(Arc::new(TokenBucket::new(4, 1_000)));
        let (tx, _rx) = oneshot::channel();
        let queued_at = tokio::time::Instant::now();
        let mut queued = QueuedRequest {
            id: 1,
            queued_at,
            permit_tx: tx,
        };
        let deadline = queued_at + Duration::from_millis(25);
        let sem = semaphore.clone();
        let admit =
            tokio::spawn(async move { admit_queued(&mut queued, deadline, &bucket, &sem).await });
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        // The waiter is parked on the semaphore. Move the clock past the
        // deadline without polling it, then release the permit so the next
        // poll observes a ready permit and an expired deadline together.
        tokio::time::advance(Duration::from_millis(25)).await;
        semaphore.add_permits(1);
        let result = admit.await.unwrap();
        assert!(
            matches!(result, Some(Err(QueueRejection::DeadlineExpired))),
            "an expired waiter must not be admitted when the permit is ready"
        );
    }
}
