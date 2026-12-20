# Multi-stage Dockerfile for HaroMemory MCP stdio server (`haro-mcp`) & CLI (`haro`).
# Runs as a non-root user with a single SQLite database mounted at /data/memory.db.

FROM rust:1-slim-bookworm AS builder

WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release --locked -p haro-mem-mcp --bin haro-mcp -p haro-mem-cli --bin haro

FROM debian:bookworm-slim

LABEL org.opencontainers.image.title="HaroMemory" \
      org.opencontainers.image.description="Vectorless long-term memory MCP server for AI agents in Rust with single-file SQLite storage." \
      org.opencontainers.image.source="https://github.com/harlliu/HaroMemory" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.modelcontextprotocol.server.name="io.github.harlliu/haromemory"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin haro \
    && mkdir -p /data \
    && chown -R haro:haro /data

COPY --from=builder --chmod=0555 /src/target/release/haro-mcp /usr/local/bin/haro-mcp
COPY --from=builder --chmod=0555 /src/target/release/haro /usr/local/bin/haro

USER haro
WORKDIR /data

ENV HARO_DB=/data/memory.db
VOLUME ["/data"]

CMD ["/usr/local/bin/haro-mcp"]
