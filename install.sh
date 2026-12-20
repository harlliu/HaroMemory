#!/bin/sh
# One-line installer for HaroMemory (`haro-mcp` MCP server + `haro` CLI).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/harlliu/HaroMemory/main/install.sh | sh
# Optional env vars:
#   HARO_VERSION=v0.3.1        Pin a specific release tag (default: latest)
#   HARO_INSTALL_DIR=/dir      Override install directory
#   HARO_LIBC=musl|gnu         Linux libc variant (default: musl static binary)

set -eu

REPO="harlliu/HaroMemory"

die() {
  printf 'error: %s\n' "$1" >&2
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"
}

need_cmd curl
need_cmd tar
need_cmd mktemp
need_cmd tr

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Darwin)
    case "$ARCH" in
      arm64|aarch64) TARGET="aarch64-apple-darwin" ;;
      x86_64)        TARGET="x86_64-apple-darwin" ;;
      *)             die "unsupported macOS architecture: $ARCH" ;;
    esac
    ;;
  Linux)
    LIBC="${HARO_LIBC:-musl}"
    case "$LIBC" in
      musl|gnu) ;;
      *) die "invalid HARO_LIBC='$LIBC' (expected 'musl' or 'gnu')" ;;
    esac
    case "$ARCH" in
      x86_64|amd64)  TARGET="x86_64-unknown-linux-${LIBC}" ;;
      aarch64|arm64) TARGET="aarch64-unknown-linux-${LIBC}" ;;
      *)             die "unsupported Linux architecture: $ARCH" ;;
    esac
    ;;
  *)
    die "unsupported OS '$OS' — download prebuilt Windows/other binaries from https://github.com/${REPO}/releases"
    ;;
esac

if [ -n "${HARO_VERSION:-}" ]; then
  VERSION="$HARO_VERSION"
  case "$VERSION" in
    v*) ;;
    *)  VERSION="v${VERSION}" ;;
  esac
else
  LATEST_URL="$(curl --proto '=https' --tlsv1.2 -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest")"
  LATEST_URL="${LATEST_URL%%\#*}"
  LATEST_URL="${LATEST_URL%%\?*}"
  LATEST_URL="${LATEST_URL%/}"
  case "$LATEST_URL" in
    "https://github.com/${REPO}/releases/tag/"*)
      VERSION="${LATEST_URL##*/}"
      ;;
    *)
      die "could not resolve latest release tag from $LATEST_URL (set HARO_VERSION=vX.Y.Z manually)"
      ;;
  esac
fi

case "$VERSION" in
  v[0-9]*)
    case "$VERSION" in
      *[!0-9A-Za-z._-]*|*..*) die "invalid release version: '$VERSION'" ;;
    esac
    ;;
  *)
    die "invalid release version: '$VERSION' (expected e.g. v0.3.1)"
    ;;
esac

ARCHIVE="haro-mcp-${VERSION}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"

TMP_BASE="${TMPDIR:-/tmp}"
WORK_DIR="$(mktemp -d "${TMP_BASE%/}/haro-install.XXXXXX")"
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf 'Installing HaroMemory %s (%s)...\n' "$VERSION" "$TARGET"
curl --proto '=https' --tlsv1.2 -fsSL "${BASE_URL}/${ARCHIVE}" -o "${WORK_DIR}/${ARCHIVE}"
curl --proto '=https' --tlsv1.2 -fsSL "${BASE_URL}/${ARCHIVE}.sha256" -o "${WORK_DIR}/${ARCHIVE}.sha256"

verify_sha256() {
  CR="$(printf '\r')"
  expected=""
  IFS=' 	' read -r expected _ < "${WORK_DIR}/${ARCHIVE}.sha256" || true
  expected="${expected%"$CR"}"
  [ -n "$expected" ] || die "empty sha256 checksum file"
  [ "${#expected}" -eq 64 ] || die "invalid sha256 checksum length: '$expected'"
  case "$expected" in
    *[!0-9a-fA-F]*) die "invalid sha256 checksum format: '$expected'" ;;
  esac
  if command -v sha256sum >/dev/null 2>&1; then
    actual_line="$(sha256sum "${WORK_DIR}/${ARCHIVE}")"
  elif command -v shasum >/dev/null 2>&1; then
    actual_line="$(shasum -a 256 "${WORK_DIR}/${ARCHIVE}")"
  else
    die "neither sha256sum nor shasum found; cannot verify download integrity"
  fi
  actual="$(printf '%s\n' "$actual_line" | { h=""; IFS=' 	' read -r h _ || true; printf '%s' "$h"; })"
  expected="$(printf '%s' "$expected" | tr 'A-F' 'a-f')"
  actual="$(printf '%s' "$actual" | tr 'A-F' 'a-f')"
  [ "$expected" = "$actual" ] || die "sha256 mismatch (expected ${expected}, got ${actual})"
}

verify_sha256
tar -xzf "${WORK_DIR}/${ARCHIVE}" -C "$WORK_DIR"

EXTRACT_DIR="${WORK_DIR}/haro-mcp-${VERSION}-${TARGET}"
[ -f "${EXTRACT_DIR}/haro-mcp" ] || die "haro-mcp binary missing in archive"
[ -f "${EXTRACT_DIR}/haro" ] || die "haro binary missing in archive"

if [ -n "${HARO_INSTALL_DIR:-}" ]; then
  INSTALL_DIR="$HARO_INSTALL_DIR"
elif [ "$OS" = "Darwin" ] && [ -d "/opt/homebrew/bin" ] && [ -w "/opt/homebrew/bin" ]; then
  INSTALL_DIR="/opt/homebrew/bin"
elif [ -d "/usr/local/bin" ] && [ -w "/usr/local/bin" ]; then
  INSTALL_DIR="/usr/local/bin"
else
  [ -n "${HOME:-}" ] || die "HOME is not set; specify HARO_INSTALL_DIR"
  INSTALL_DIR="${HOME%/}/.local/bin"
fi

if [ "$INSTALL_DIR" != "/" ]; then
  INSTALL_DIR="${INSTALL_DIR%/}"
fi
[ -n "$INSTALL_DIR" ] || die "invalid empty install directory"

mkdir -p "$INSTALL_DIR"

# Remove target before installing to avoid Apple Silicon AMFI in-place overwrite SIGKILL.
for bin in haro-mcp haro; do
  rm -f "${INSTALL_DIR}/${bin}"
  if command -v install >/dev/null 2>&1; then
    install -m 755 "${EXTRACT_DIR}/${bin}" "${INSTALL_DIR}/${bin}"
  else
    cp "${EXTRACT_DIR}/${bin}" "${INSTALL_DIR}/${bin}"
    chmod 755 "${INSTALL_DIR}/${bin}"
  fi
done

printf 'Installed haro-mcp and haro (%s) to %s\n' "$VERSION" "$INSTALL_DIR"
case ":${PATH:-}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    printf '\nNote: %s is not in your PATH. Add it with:\n  export PATH="%s:$PATH"\n' "$INSTALL_DIR" "$INSTALL_DIR"
    ;;
esac

printf '\nNext step: create ~/.haro/config.json (see https://github.com/%s#mcp-quick-start-under-1-minute)\n' "$REPO"
