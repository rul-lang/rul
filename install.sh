#!/usr/bin/env sh
# Official One-Line Installer for Rul (.rl) Toolchain (`rul`, `rul-mcp`, `rul-bench`)
# Usage: curl -fsSL https://raw.githubusercontent.com/rul-lang/rul/main/install.sh | sh
# Optional overrides:
#   RUL_VERSION=v1.2.0           Install a specific GitHub Release tag (defaults to latest)
#   RUL_INSTALL_DIR=$HOME/.local/bin
#   RUL_RELEASE_BASE_URL=<url>   Override release download base URL (mirrors / offline testing)
set -eu

REPO="rul-lang/rul"
REPO_URL="https://github.com/${REPO}.git"
INSTALL_DIR="${RUL_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${RUL_VERSION:-latest}"

echo "==> Installing Rul (.rl) 128-Bit Binary Language Toolchain..."

OS="$(uname -s)"
ARCH="$(uname -m)"

TARBALL=""
ARCH_LABEL=""
if [ "$OS" = "Linux" ]; then
    case "$ARCH" in
        x86_64|amd64)
            TARBALL="rul-linux-x86_64.tar.gz"
            ARCH_LABEL="Linux x86_64"
            ;;
        aarch64|arm64)
            TARBALL="rul-linux-aarch64.tar.gz"
            ARCH_LABEL="Linux AArch64"
            ;;
    esac
elif [ "$OS" = "Darwin" ]; then
    case "$ARCH" in
        arm64|aarch64)
            TARBALL="rul-macos-aarch64.tar.gz"
            ARCH_LABEL="macOS AArch64"
            ;;
    esac
fi

if [ -n "$TARBALL" ] && command -v curl >/dev/null 2>&1 && command -v tar >/dev/null 2>&1; then
    if [ -n "${RUL_RELEASE_BASE_URL:-}" ]; then
        BASE_URL="${RUL_RELEASE_BASE_URL%/}"
    elif [ "$VERSION" = "latest" ]; then
        BASE_URL="https://github.com/${REPO}/releases/latest/download"
    else
        BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
    fi

    TARBALL_URL="${BASE_URL}/${TARBALL}"
    SHA256_URL="${TARBALL_URL}.sha256"

    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "$TMP_DIR" "$INSTALL_DIR/.rul.tmp.$$" "$INSTALL_DIR/.rul-mcp.tmp.$$" "$INSTALL_DIR/.rul-bench.tmp.$$"' EXIT

    if curl -fsSL "$TARBALL_URL" -o "$TMP_DIR/$TARBALL" 2>/dev/null; then
        if curl -fsSL "$SHA256_URL" -o "$TMP_DIR/${TARBALL}.sha256" 2>/dev/null; then
            if command -v sha256sum >/dev/null 2>&1; then
                (cd "$TMP_DIR" && sha256sum -c "${TARBALL}.sha256" >/dev/null) || {
                    echo "Error: SHA-256 checksum verification failed for ${TARBALL}." >&2
                    exit 1
                }
            elif command -v shasum >/dev/null 2>&1; then
                (cd "$TMP_DIR" && shasum -a 256 -c "${TARBALL}.sha256" >/dev/null) || {
                    echo "Error: SHA-256 checksum verification failed for ${TARBALL}." >&2
                    exit 1
                }
            fi
        fi

        mkdir -p "$TMP_DIR/extract" "$INSTALL_DIR"
        tar -xzf "$TMP_DIR/$TARBALL" -C "$TMP_DIR/extract"

        for bin_name in rul rul-mcp rul-bench; do
            if [ ! -f "$TMP_DIR/extract/$bin_name" ]; then
                echo "Error: Release archive ${TARBALL} is missing executable '${bin_name}'." >&2
                exit 1
            fi
            tmp_bin="$INSTALL_DIR/.${bin_name}.tmp.$$"
            cp "$TMP_DIR/extract/$bin_name" "$tmp_bin"
            chmod 0755 "$tmp_bin"
            mv -f "$tmp_bin" "$INSTALL_DIR/$bin_name"
        done

        echo "==> Installed prebuilt ${ARCH_LABEL} binaries to $INSTALL_DIR (Zero Rust/Cargo required):"
        echo "      $INSTALL_DIR/rul"
        echo "      $INSTALL_DIR/rul-mcp"
        echo "      $INSTALL_DIR/rul-bench"
        echo "==> Try creating a pure Rul project anywhere:"
        echo "      rul new hello_rul && cd hello_rul && rul run"
        exit 0
    fi
fi

if command -v cargo >/dev/null 2>&1; then
    cargo install --git "$REPO_URL" --bins --force
    echo "==> Installed from source via cargo: rul, rul-mcp, rul-bench"
    echo "==> Try creating a pure Rul project anywhere:"
    echo "      rul new hello_rul && cd hello_rul && rul run"
else
    echo "Error: Could not download prebuilt binary for ${OS}/${ARCH} and cargo was not found." >&2
    exit 1
fi
