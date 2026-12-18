# Multi-stage Dockerfile for HaroMemory MCP stdio server (`haro-mcp`) & CLI (`haro`).
# Runs as a non-root user with a single SQLite database mounted at /data/memory.db.

FROM rust:1-slim-bookworm AS builder

WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release --locked -p haro-mem-mcp --bin haro-mcp -p haro-mem-cli --bin haro

FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin haro \
    && mkdir -p /data \
    && chown -R haro:haro /data

COPY --from=builder /src/target/release/haro-mcp /usr/local/bin/haro-mcp
COPY --from=builder /src/target/release/haro /usr/local/bin/haro

USER haro
WORKDIR /data

ENV HARO_DB=/data/memory.db
VOLUME ["/data"]

ENTRYPOINT ["/usr/local/bin/haro-mcp"]
