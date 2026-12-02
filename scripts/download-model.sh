#!/usr/bin/env bash
# Download a Hugging Face model repository into the models folder, ready to serve.
#
#   scripts/download-model.sh <huggingface-repo> [local-name]
#
# Writes the whole repository into $MODELS_DIR/<local-name> (default ~/models/<local-name>; the
# repo's own name when the second argument is omitted). Uses `hf` (huggingface_hub) when it is on
# PATH, then `huggingface-cli`, then a shallow `git clone`. A gated repo needs HF_TOKEN set first.
#
# What the folder must contain to be a usable checkpoint is documented in docs/models.md; the
# Hugging Face repository for every checkpoint and drafter Xenithium is tested with is in the
# README's "Supported models" table. Point the server (or a per-model settings file) at the
# folder it creates:  XEN_MODEL=~/models/<local-name>.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  echo "usage: $(basename "$0") <huggingface-repo> [local-name]" >&2
  echo "       e.g. $(basename "$0") Intel/Qwen3.8-Flash-Next-W4A16-AutoRound qwen38-w4a16" >&2
  exit 1
}
[[ $# -ge 1 ]] || usage
repo=$1
# a bare name, or org/name
name=${repo##*/}
local_name=${2:-$name}

# Both come from the command line. An HF repo id is `org/name` of alphanumerics and `. _ -`;
# a local name is a single folder (no path separators, so it cannot escape the models dir).
# Reject anything else before it reaches a path or a URL.
if [[ ! $repo =~ ^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)?$ ]]; then
  echo "download-model: not a Hugging Face repo id (org/name): $repo" >&2
  exit 1
fi
if [[ ! $local_name =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "download-model: local-name must be a single folder name (no / or ..): $local_name" >&2
  exit 1
fi

models_dir=${MODELS_DIR:-$HOME/models}
dest=$models_dir/$local_name
if [[ -e $dest && -n "$(ls -A "$dest" 2>/dev/null)" ]]; then
  echo "download-model: $dest already has files; not re-downloading (remove it first to replace)" >&2
  exit 1
fi
mkdir -p "$dest"

echo "download-model: $repo -> $dest"
if command -v hf >/dev/null 2>&1; then
  hf download "$repo" --local-dir "$dest"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$repo" --local-dir "$dest"
else
  echo "download-model: neither `hf` nor `huggingface-cli` found; using git clone"
  # a public repo; a gated one will refuse without a token in the URL / a credential helper
  git clone --depth 1 "https://huggingface.co/$repo" "$dest"
  # git clone leaves a .git; the checkpoint is the working tree, drop it
  rm -rf "$dest/.git"
fi

# what a checkpoint needs (docs/models.md); warn if the essentials are missing
for f in config.json tokenizer.json; do
  [[ -f $dest/$f ]] || echo "download-model: warning: $dest/$f not found (a checkpoint needs config.json and tokenizer.json)" >&2
done
shards=$(find "$dest" -maxdepth 1 -name '*.safetensors' 2>/dev/null | wc -l | tr -d ' ')
[[ $shards -gt 0 ]] || echo "download-model: warning: no .safetensors files in $dest" >&2

echo "download-model: done. Serve it with:  XEN_MODEL=$dest   (or --model $dest)"
