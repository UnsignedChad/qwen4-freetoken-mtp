#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 llama INSTALL_DIR"
  echo "       $0 freetoken INSTALL_DIR QWEN4_PATCH [DFLASH2_PATCH]"
}

if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 2 )); then usage >&2; exit 2; fi
engine=$1
mkdir -p -- "$2"
install_dir=$(realpath -- "$2")
cache_dir="$install_dir/downloads"
mkdir -p -- "$cache_dir" "$install_dir/tmp"
export TMPDIR="$install_dir/tmp"
exec 9>"$install_dir/.install.lock"
flock 9

download() {
  local filename=$1 expected=$2 url=$3 destination="$cache_dir/$1"
  if [[ ! -f $destination ]]; then
    if [[ -n ${ASSET_DIR:-} && -f "$ASSET_DIR/$filename" ]]; then
      cp -- "$ASSET_DIR/$filename" "$destination.part"
    else
      curl --fail --location --retry 3 --connect-timeout 15 --output "$destination.part" "$url"
    fi
    printf '%s  %s\n' "$expected" "$destination.part" | sha256sum --check --status
    mv -- "$destination.part" "$destination"
  fi
  printf '%s  %s\n' "$expected" "$destination" | sha256sum --check
}

case "$engine" in
  llama)
    (( $# == 2 )) || { usage >&2; exit 2; }
    base=https://github.com/ggml-org/llama.cpp/releases/download/b12973
    runtime=llama-b12973-bin-ubuntu-cuda-12.8-x64.tar.gz
    cuda=cudart-llama-b12973-bin-ubuntu-cuda-12.8-x64.tar.gz
    download "$runtime" 82b3f9079add7d141315bb194bd8b2e875b8c00f1960f9e16227be2a38733f36 "$base/$runtime"
    download "$cuda" 3e17b4e70e317ae2074fa100e1483526e9666b557eea2b7ec156a0f5d231738b "$base/$cuda"
    for archive in "$runtime" "$cuda"; do
      directory=${archive%.tar.gz}
      if [[ $archive == "$runtime" ]]; then directory=llama-b12973; fi
      if [[ ! -d "$install_dir/$directory" ]]; then
        staging=$(mktemp -d "$TMPDIR/extract.XXXXXXXX")
        tar --no-same-owner -xzf "$cache_dir/$archive" -C "$staging"
        mv -- "$staging/$directory" "$install_dir/"
        rmdir -- "$staging"
      fi
    done
    export LD_LIBRARY_PATH="$install_dir/llama-b12973:$install_dir/${cuda%.tar.gz}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "$install_dir/llama-b12973/llama-server" --version
    ;;
  freetoken)
    (( $# == 3 || $# == 4 )) || { usage >&2; exit 2; }
    patches=("$(realpath -e -- "$3")")
    if (( $# == 4 )); then patches+=("$(realpath -e -- "$4")"); fi
    for patch in "${patches[@]}"; do
      [[ -f $patch && -r $patch ]] || { echo "Expected readable patch files." >&2; exit 1; }
    done
    commit=bd210ed115744c02e7d4f96d61b1e4b8b34278c1
    src="$install_dir/freetoken-src"
    runtime='freetoken-0.2.3+gbd210ed11-cp312-cp312-linux_x86_64.whl'
    kernels='freetoken_kernel_cache-0.2.3+cu130.gbd210ed11-py3-none-linux_x86_64.whl'
    base=https://github.com/FlashML-org/FreeToken/releases/download/nightly
    python_bin=${PYTHON_312:-python3.12}
    "$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), "CPython 3.12 is required"'
    command -v uv >/dev/null || { echo "Install uv and run again." >&2; exit 1; }
    download "$runtime" 8a983f4c8addb456d8f1b31fecb5bebff2acf7d66e5f6c7261f0a3d2b7fda5a0 "$base/$runtime"
    download "$kernels" dfea4b1aca0fa5f2fc5ba51ed13bcbff3bc2c1b6074a2a23c01020239022af87 "$base/$kernels"
    if [[ ! -d "$src/.git" ]]; then
      git init -q "$src"
    fi
    if ! git -C "$src" rev-parse --verify HEAD >/dev/null 2>&1; then
      git -C "$src" fetch -q --depth 1 https://github.com/FlashML-org/FreeToken.git "$commit"
      git -C "$src" checkout -q --detach FETCH_HEAD
    fi
    [[ $(git -C "$src" rev-parse HEAD) == "$commit" ]] || { echo "Unexpected FreeToken revision in the install directory." >&2; exit 1; }
    for patch in "${patches[@]}"; do
      if git -C "$src" apply --check "$patch" 2>/dev/null; then
        git -C "$src" apply "$patch"
      else
        git -C "$src" apply --reverse --check "$patch" || { echo "Patch does not match the checkout: $patch" >&2; exit 1; }
      fi
    done
    export UV_CACHE_DIR="$install_dir/cache/uv"
    if [[ ! -x "$install_dir/venv/bin/python" ]]; then uv venv --python "$python_bin" "$install_dir/venv"; fi
    uv pip install --python "$install_dir/venv/bin/python" --default-index https://pypi.org/simple \
      "$cache_dir/$runtime" "$cache_dir/$kernels" 'freetoken[accel]'
    "$install_dir/venv/bin/python" - "$src" <<'PY'
from pathlib import Path
import sys, sysconfig
wheel = Path(sysconfig.get_path("platlib")) / "freetoken"
overlay = Path(sys.argv[1]) / "python" / "freetoken"
for native in wheel.rglob("*.so"):
    dest = overlay / native.relative_to(wheel)
    if dest.parent.is_dir() and not dest.exists():
        dest.symlink_to(native)
PY
    CUDA_VISIBLE_DEVICES='' PYTHONPATH="$src/python" "$install_dir/venv/bin/ft" --version
    ;;
  *) usage >&2; exit 2 ;;
esac
