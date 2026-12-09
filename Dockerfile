# syntax=docker/dockerfile:1
# CPU image. For CUDA, build FROM nvidia/cuda:*-devel with `--features cuda`
# and run on nvidia/cuda:*-runtime.

FROM rust:1-slim-bookworm AS build
WORKDIR /src
# Cache dependencies separately from source.
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src examples && echo 'fn main(){}' > src/main.rs && touch src/lib.rs \
    && echo 'fn main(){}' > examples/make-tiny-model.rs \
    && cargo build --release && rm -rf src examples
COPY src ./src
COPY examples ./examples
RUN touch src/main.rs src/lib.rs && cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* && useradd -u 10001 -m app
COPY --from=build /src/target/release/candle-serve /usr/local/bin/candle-serve
USER app
ENV HF_HOME=/home/app/.cache/huggingface PORT=8080
EXPOSE 8080
# Default: download from the Hub on first start (mount a volume at $HF_HOME to cache it).
# For the fastest cold start, bake the weights in instead:
#   COPY model/ /model
#   ENV MODEL_DIR=/model
ENTRYPOINT ["candle-serve"]
