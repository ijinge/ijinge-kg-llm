#!/usr/bin/env bash
# Run once before starting the two independent view workers.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${KGQA_PYTHON:-.venv/bin/python}
mkdir -p logs models
if [[ -n "${LLAMA_SERVER:-}" ]]; then
  if [[ ! -x "$LLAMA_SERVER" || -d "$LLAMA_SERVER" ]]; then
    echo "LLAMA_SERVER must point to the executable: $LLAMA_SERVER" >&2
    exit 2
  fi
  "$LLAMA_SERVER" --version
  exit 0
fi
if command -v llama-server >/dev/null; then llama-server --version; exit 0; fi
if [[ -x models/llama/llama-server ]]; then models/llama/llama-server --version; exit 0; fi
if [[ -x models/llama.cpp/build/bin/llama-server ]]; then
  mkdir -p models/llama
  ln -sfn ../llama.cpp/build/bin/llama-server models/llama/llama-server
  models/llama/llama-server --version
  exit 0
fi
if [[ "${KGQA_OFFLINE:-0}" == 1 ]]; then
  echo "View cache incomplete. In online mode run bash scripts/ensure_llama.sh or set LLAMA_SERVER." >&2
  exit 2
fi
export PATH="$PWD/.venv/bin:$PATH"
nvcc=${CUDACXX:-$(command -v nvcc || true)}
if [[ -z "$nvcc" && -x /usr/local/cuda/bin/nvcc ]]; then nvcc=/usr/local/cuda/bin/nvcc; fi
if [[ ! -x "$nvcc" ]]; then echo "Set CUDACXX to nvcc or LLAMA_SERVER to a working binary." >&2; exit 2; fi
command -v c++ >/dev/null || { echo "C++ compiler required"; exit 2; }
packages=()
if ! command -v cmake >/dev/null; then packages+=(cmake==3.31.6); fi
if ! command -v ninja >/dev/null && ! command -v make >/dev/null; then packages+=(ninja); fi
if (( ${#packages[@]} )); then
  echo "[llama] Installing missing build tools into project environment: ${packages[*]}"
  "$py" -m pip install --disable-pip-version-check --timeout 60 --retries 3 --index-url "${KGQA_PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}" "${packages[@]}"
  hash -r
fi
commit=9045c9afe57513eef8d16e329042ea2d7afd9a95
src="models/llama.cpp-$commit"
build="models/build-llama-b7550"
echo "[llama] Preparing pinned b7550 source"
"$py" tools/download.py llama-source
if [[ ! -f "$src/.kgqa-extracted" ]]; then
  tar -xzf models/llama-b7550.tar.gz -C models
  touch "$src/.kgqa-extracted"
fi
args=()
if [[ ! -f "$build/CMakeCache.txt" ]] && command -v ninja >/dev/null; then args+=(-G Ninja); fi
if [[ -z "${CUDAHOSTCXX:-}" ]] && "$nvcc" --version | grep -q 'release 11\.' && command -v g++-11 >/dev/null; then
  export CUDAHOSTCXX="$(command -v g++-11)"
fi
echo "[llama] Building CUDA server with $nvcc, architecture ${CUDA_ARCH:-86}"
cmake -S "$src" -B "$build" "${args[@]}" -DCMAKE_CUDA_COMPILER="$nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-86}" -DGGML_CUDA=ON -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --config Release --target llama-server -j "${BUILD_JOBS:-4}"
"$build/bin/llama-server" --version
mkdir -p models/llama
ln -sfn ../build-llama-b7550/bin/llama-server models/llama/llama-server
echo "[llama] Ready: models/llama/llama-server"
