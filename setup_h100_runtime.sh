#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-ds-streamasic-h100}"
CONDA_ROOT="${CONDA_ROOT:-${MINIFORGE_ROOT:-$HOME/miniconda3}}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${ENV_FILE:-$SCRIPT_DIR/h100_runtime_env.yml}"
CONDARC_FILE="${CONDARC_FILE:-$SCRIPT_DIR/h100_condarc.tuna.yml}"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing env file: $ENV_FILE" >&2
  exit 1
fi

if [[ ! -f "$CONDARC_FILE" ]]; then
  echo "Missing domestic Conda mirror config: $CONDARC_FILE" >&2
  exit 1
fi

run_network_auth_if_requested() {
  local auth_cmd="${NETWORK_AUTH_COMMAND:-}"
  if [[ -z "$auth_cmd" ]]; then
    return 0
  fi
  echo "Running requested network auth command before remote package download..."
  bash -lc "$auth_cmd"
}

detect_installer_url() {
  local arch
  arch="$(uname -m)"
  case "$arch" in
    x86_64|amd64)
      echo "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh"
      ;;
    aarch64|arm64)
      echo "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-aarch64.sh"
      ;;
    *)
      echo "Unsupported architecture for Miniconda bootstrap: $arch" >&2
      return 1
      ;;
  esac
}

download_installer() {
  local url="$1"
  local target="$2"
  if command -v curl >/dev/null 2>&1; then
    curl --fail --location "$url" -o "$target"
    return
  fi
  if command -v wget >/dev/null 2>&1; then
    wget -O "$target" "$url"
    return
  fi
  echo "Neither curl nor wget is available to download Miniconda." >&2
  exit 1
}

run_network_auth_if_requested

export CONDARC="$CONDARC_FILE"

if [[ ! -x "$CONDA_ROOT/bin/conda" ]]; then
  installer_url="$(detect_installer_url)"
  installer_path="$(mktemp "${TMPDIR:-/tmp}/miniconda-installer.XXXXXX.sh")"
  trap 'rm -f "$installer_path"' EXIT
  download_installer "$installer_url" "$installer_path"
  bash "$installer_path" -b -p "$CONDA_ROOT"
fi

# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda config --set always_yes yes --set changeps1 no >/dev/null

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env update -n "$ENV_NAME" -f "$ENV_FILE" --prune
else
  conda env create -f "$ENV_FILE"
fi

conda run -n "$ENV_NAME" python - <<'PY'
import shutil

mods = {}
for name in ["numpy", "imageio", "PIL"]:
    try:
        __import__(name)
        mods[name] = "ok"
    except Exception as exc:  # pragma: no cover - bootstrap verification
        mods[name] = f"missing: {exc}"

print({"modules": mods, "ffmpeg": shutil.which("ffmpeg")})
PY

echo "H100 runtime is ready."
echo "Activate with: source \"$CONDA_ROOT/etc/profile.d/conda.sh\" && conda activate \"$ENV_NAME\""
