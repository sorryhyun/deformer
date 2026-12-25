#!/usr/bin/env sh
# DeFormer web UI bootstrap installer (Linux / macOS).
#
#   curl -LsSf https://github.com/sorryhyun/deformer/releases/latest/download/install.sh | sh
#
# Installs uv if missing, downloads the latest release tarball (no git or make
# needed), then runs `python tasks.py download`: upstream DeFormer at the
# pinned commit, .venv (torch, FastAPI, yt-dlp + deno, PyAV, the
# FlashAttention and int8 kernels), the checksum-verified DeFormer-M checkpoint (~1 GB, no Hugging Face
# login) and its int8 GPTQ weights (DEFORMER_INT8=0 skips the int8 parts).
# Run again (next to the deformer folder, or in it) it updates: the release's files are replaced, the old ones
# kept in .previous/, and jobs/, checkpoints/, hf_token, cookies.txt and .venv stay.
# Mirrors install.ps1, except for its shortcuts: keep the two in sync.
#
# Options (env vars, since args are awkward through a pipe):
#   DEFORMER_VERSION=v0.1.0    release tag, or a branch   (default: latest release, else main)
#   DEFORMER_DIR=./somewhere   target directory           (default: ./deformer)
# Or with explicit args:  sh -s -- [version] [dir]
set -eu

REPO="sorryhyun/deformer"
VERSION="${DEFORMER_VERSION:-${1:-}}"
DIR="${DEFORMER_DIR:-${2:-}}"

say()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }
installed() { [ -f "$1/tasks.py" ] && [ -f "$1/app/server.py" ]; }

if [ -z "$DIR" ]; then
  if installed .; then DIR=.; else DIR=deformer; fi
fi

# An existing folder is updated only if it is an install that nothing else manages or runs.
UPDATE=
if [ -e "$DIR" ] && [ -n "$(ls -A "$DIR" 2>/dev/null)" ]; then
  installed "$DIR" || die "$DIR/ already exists and is not a DeFormer install — pass a different DEFORMER_DIR"
  [ ! -e "$DIR/.git" ] || die "$DIR/ is a git clone — update it with: git pull && make download"
  SERVER="$(cd "$DIR" && pwd -P)/app/server.py"
  if ps ax -o args= 2>/dev/null | grep -v grep | grep -Fq -- "$SERVER"; then
    die "DeFormer is running from $DIR/ — stop it, then run this again"
  fi
  UPDATE=1
fi

# 0. tools uv cannot provide --------------------------------------------------
for t in curl tar; do
  command -v "$t" >/dev/null 2>&1 || die "$t is required (e.g. sudo apt install $t)"
done
command -v nvidia-smi >/dev/null 2>&1 || \
  warn "nvidia-smi not found: DeFormer-M needs a CUDA GPU with 16 GB (it would run on CPU, very slowly)"

# 1. uv ----------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  say "installing uv (https://astral.sh/uv)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # Make uv visible to this shell without a re-login.
  # shellcheck disable=SC1090
  [ -f "$HOME/.local/bin/env" ] && . "$HOME/.local/bin/env"
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || die "uv install failed; open a new shell and re-run"

# 2. resolve the release tag -------------------------------------------------
if [ -z "$VERSION" ]; then
  say "resolving latest release of $REPO"
  VERSION=$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" 2>/dev/null \
    | grep -m1 '"tag_name"' \
    | sed -E 's/.*"tag_name"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/') || true
  [ -n "$VERSION" ] || { warn "no release found, installing main"; VERSION=main; }
fi
if [ -n "$UPDATE" ]; then say "updating $DIR/ to $REPO @ $VERSION"; else say "installing $REPO @ $VERSION → $DIR/"; fi

# 3. download + extract ------------------------------------------------------
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
TARBALL="https://github.com/$REPO/archive/$VERSION.tar.gz"
say "downloading $TARBALL"
curl -LsSf "$TARBALL" -o "$TMP/src.tar.gz" || die "download failed"
tar -xzf "$TMP/src.tar.gz" -C "$TMP"
# GitHub source tarballs contain a single top-level dir (deformer-<version>).
TOP=$(find "$TMP" -mindepth 1 -maxdepth 1 -type d ! -name '.*' | head -n1)
[ -n "$TOP" ] || die "unexpected tarball layout"
mkdir -p "$DIR"
[ -z "$UPDATE" ] || { rm -rf "$DIR/.previous"; mkdir "$DIR/.previous"; }
# each top-level entry of the release (including dotfiles), after moving the one it replaces away
for src in "$TOP"/* "$TOP"/.[!.]*; do
  [ -e "$src" ] || continue
  name=${src##*/}
  if [ -n "$UPDATE" ] && [ -e "$DIR/$name" ]; then mv "$DIR/$name" "$DIR/.previous/$name"; fi
  cp -Rp "$src" "$DIR/$name"
done

cd "$DIR"

# 4. upstream code + .venv + checkpoint ----------------------------------------
say "running tasks.py download (torch + DeFormer-M checkpoint; may take a while)"
uv run --no-project --python 3.12 python tasks.py download

cat <<EOF

$(printf '\033[1;32m✓ %s %s/ (%s)\033[0m' "$([ -n "$UPDATE" ] && echo updated || echo installed to)" "$DIR" "$VERSION")

Next steps:
  cd $DIR
  make start               # or: .venv/bin/python tasks.py start
                           #   http://127.0.0.1:8417 (next free port if busy), opens in the browser
                           #   first start compiles the model (~1 min)

Drop an audio file or paste a YouTube link in the page.
Model weights are CC-BY-NC 4.0 (non-commercial).
EOF
