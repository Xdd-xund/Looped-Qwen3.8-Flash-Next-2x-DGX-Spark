#!/usr/bin/env bash
# ==============================================================================
# Download & Sync `Qwen/Qwen3.8-Flash-Next-FP8` (131 shards, ~173 GiB) +
# `alesha-pro/Looped-Qwen3.8-Flash-Next` (`ckpt_final.safetensors`, ~268 MiB)
# onto Node 0 and mirror across the 200GbE ConnectX-7 fabric to Node 1.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${REPO_ROOT}/.env" ]]; then
  # shellcheck disable=SC1091
  set -a && source "${REPO_ROOT}/.env" && set +a
fi

MODEL_REPO="${MODEL_REPO:-Qwen/Qwen3.8-Flash-Next-FP8}"
MODEL_REVISION="${MODEL_REVISION:-bcd9f01ddc9cff2316eb84281bebcd5b058bddce}"
MODELSCOPE_REVISION="${MODELSCOPE_REVISION:-}"
ADAPTER_REPO="${ADAPTER_REPO:-alesha-pro/Looped-Qwen3.8-Flash-Next}"
ADAPTER_REVISION="${ADAPTER_REVISION:-6dd1db3e9e66ae80e29cfc816f604cc0960e0cec}"
ADAPTER_PINNED_SHA256="021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602"

MODEL_DIR="${MODEL_DIR:-/data/models/Qwen3.8-Flash-Next-FP8}"
NODE1_MODEL_DIR_ENV="${NODE1_MODEL_DIR:-}"
ADAPTER_DIR="${ADAPTER_DIR:-/data/models/Looped-Qwen3.8-Flash-Next}"
NODE1_ADAPTER_DIR_ENV="${NODE1_ADAPTER_DIR:-}"
NODE1_SSH="${NODE1_SSH:-ubuntu@10.42.0.2}"

SOURCE_KIND="hf"
SYNC_NODE1=1
SYNC_ONLY=0
CLI_NODE1_MODEL_DIR=""
CLI_NODE1_ADAPTER_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modelscope) SOURCE_KIND="modelscope"; shift ;;
    --no-sync) SYNC_NODE1=0; shift ;;
    --sync-only) SYNC_ONLY=1; shift ;;
    --model-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --model-dir requires a path" >&2; exit 1; }
      MODEL_DIR="$2"; shift 2 ;;
    --adapter-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --adapter-dir requires a path" >&2; exit 1; }
      ADAPTER_DIR="$2"; shift 2 ;;
    --node1-model-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --node1-model-dir requires a path" >&2; exit 1; }
      CLI_NODE1_MODEL_DIR="$2"; shift 2 ;;
    --node1-adapter-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --node1-adapter-dir requires a path" >&2; exit 1; }
      CLI_NODE1_ADAPTER_DIR="$2"; shift 2 ;;
    -h|--help)
      cat <<EOF
Usage: $0 [--modelscope] [--no-sync] [--sync-only]
          [--model-dir PATH] [--adapter-dir PATH]
          [--node1-model-dir PATH] [--node1-adapter-dir PATH]

Options:
  --modelscope            Download base model from ModelScope (adapter still fetched from HF)
  --no-sync               Only download onto Node 0 (skip rsync to Node 1)
  --sync-only             Skip download; only rsync existing MODEL_DIR & ADAPTER_DIR to Node 1
  --model-dir PATH        Override Node 0 base model path (default: ${MODEL_DIR})
  --adapter-dir PATH      Override Node 0 Looped adapter path (default: ${ADAPTER_DIR})
  --node1-model-dir PATH  Override Node 1 base model path
  --node1-adapter-dir P   Override Node 1 Looped adapter path
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

NODE1_MODEL_DIR="${CLI_NODE1_MODEL_DIR:-${NODE1_MODEL_DIR_ENV:-${MODEL_DIR}}}"
NODE1_ADAPTER_DIR="${CLI_NODE1_ADAPTER_DIR:-${NODE1_ADAPTER_DIR_ENV:-${ADAPTER_DIR}}}"

export PATH="${HOME}/.local/bin:${PATH}"

install_user_cli() {
  if command -v uv >/dev/null 2>&1; then
    uv tool install --upgrade "$1"
  else
    python3 -m pip install --user --break-system-packages -U "$1" \
      || python3 -m pip install --user -U "$1"
  fi
  export PATH="${HOME}/.local/bin:${PATH}"
}

hf_download_repo() {
  local repo="$1"
  local rev="$2"
  local dst="$3"
  shift 3
  local rev_args=()
  [[ -n "${rev}" ]] && rev_args=(--revision "${rev}")
  if command -v hf >/dev/null 2>&1; then
    HF_XET_HIGH_PERFORMANCE=1 hf download "${repo}" ${rev_args[@]+"${rev_args[@]}"} --local-dir "${dst}" "$@"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download "${repo}" ${rev_args[@]+"${rev_args[@]}"} --local-dir "${dst}" "$@"
  else
    echo "Installing huggingface_hub[cli,hf_xet] in user environment..."
    install_user_cli "huggingface_hub[cli,hf_xet]"
    HF_XET_HIGH_PERFORMANCE=1 hf download "${repo}" ${rev_args[@]+"${rev_args[@]}"} --local-dir "${dst}" "$@"
  fi
}

mkdir -p "${MODEL_DIR}" "${ADAPTER_DIR}"

if [[ "${SYNC_ONLY}" -eq 0 ]]; then
  if [[ "${SOURCE_KIND}" == "modelscope" ]]; then
    echo "[1/4] Downloading ${MODEL_REPO} from ModelScope -> ${MODEL_DIR}"
    if ! command -v modelscope >/dev/null 2>&1; then
      echo "Installing modelscope CLI in user environment..."
      install_user_cli "modelscope"
    fi
    MS_ARGS=(download --model "${MODEL_REPO}" --local_dir "${MODEL_DIR}")
    [[ -n "${MODELSCOPE_REVISION}" ]] && MS_ARGS+=(--revision "${MODELSCOPE_REVISION}")
    modelscope "${MS_ARGS[@]}"
  else
    echo "[1/4] Downloading ${MODEL_REPO} (HF revision: ${MODEL_REVISION}) -> ${MODEL_DIR}"
    hf_download_repo "${MODEL_REPO}" "${MODEL_REVISION}" "${MODEL_DIR}"
  fi

  echo "[2/4] Downloading Looped adapter ${ADAPTER_REPO} -> ${ADAPTER_DIR}"
  hf_download_repo "${ADAPTER_REPO}" "${ADAPTER_REVISION}" "${ADAPTER_DIR}" ckpt_final.safetensors ckpt_final.json
fi

echo "[3/4] Verifying Node 0 base model & Looped adapter completeness..."
SHARD_COUNT="$(find "${MODEL_DIR}" -maxdepth 1 -type f -name 'model-*-of-00131.safetensors' 2>/dev/null | wc -l | tr -d ' ')"
if [[ "${SHARD_COUNT}" -ne 131 || ! -f "${MODEL_DIR}/config.json" ]]; then
  echo "ERROR: Expected 131 safetensors shards + config.json in ${MODEL_DIR}, found shards=${SHARD_COUNT}" >&2
  exit 1
fi
if [[ ! -f "${ADAPTER_DIR}/ckpt_final.safetensors" || ! -f "${ADAPTER_DIR}/ckpt_final.json" ]]; then
  echo "ERROR: Missing ckpt_final.safetensors or ckpt_final.json in ${ADAPTER_DIR}" >&2
  exit 1
fi
ADAPTER_BYTES="$(wc -c < "${ADAPTER_DIR}/ckpt_final.safetensors" | tr -d ' ')"
if [[ "${ADAPTER_BYTES}" -lt 200000000 ]]; then
  echo "ERROR: ${ADAPTER_DIR}/ckpt_final.safetensors appears truncated (${ADAPTER_BYTES} bytes)" >&2
  exit 1
fi
if [[ "${ADAPTER_REVISION}" == "6dd1db3e9e66ae80e29cfc816f604cc0960e0cec" ]] && command -v sha256sum >/dev/null 2>&1; then
  GOT_ADAPTER_SHA="$(sha256sum "${ADAPTER_DIR}/ckpt_final.safetensors" | awk '{print $1}')"
  if [[ "${GOT_ADAPTER_SHA}" != "${ADAPTER_PINNED_SHA256}" ]]; then
    echo "ERROR: ckpt_final.safetensors SHA-256 mismatch (${GOT_ADAPTER_SHA} != ${ADAPTER_PINNED_SHA256})" >&2
    exit 1
  fi
fi
echo "  Verified 131/131 base shards (${MODEL_DIR}) + Looped adapter (${ADAPTER_DIR}, ${ADAPTER_BYTES} bytes)"

if [[ "${SYNC_NODE1}" -eq 1 ]]; then
  echo "[4/4] Syncing base model & adapter over 200GbE fabric to ${NODE1_SSH} ..."
  q_n1_m="$(printf '%q' "${NODE1_MODEL_DIR}")"
  q_n1_a="$(printf '%q' "${NODE1_ADAPTER_DIR}")"
  ssh -n -o BatchMode=yes -o ControlPath=none -o ConnectTimeout=8 "${NODE1_SSH}" "mkdir -p -- ${q_n1_m} ${q_n1_a}"
  rsync -ahs --info=progress2 --partial \
    --exclude=".cache/" \
    --exclude="._____temp/" \
    -e "ssh -T -o BatchMode=yes -o ControlPath=none -o ConnectTimeout=8 -c aes128-gcm@openssh.com -o Compression=no" \
    "${MODEL_DIR}/" "${NODE1_SSH}:${NODE1_MODEL_DIR}/"
  rsync -ahs --info=progress2 --partial \
    --exclude=".cache/" \
    --exclude="._____temp/" \
    -e "ssh -T -o BatchMode=yes -o ControlPath=none -o ConnectTimeout=8 -c aes128-gcm@openssh.com -o Compression=no" \
    "${ADAPTER_DIR}/" "${NODE1_SSH}:${NODE1_ADAPTER_DIR}/"
  echo "  Sync complete on ${NODE1_SSH} (${NODE1_MODEL_DIR} & ${NODE1_ADAPTER_DIR})"
else
  echo "[4/4] Skipped Node 1 sync (--no-sync)."
fi
