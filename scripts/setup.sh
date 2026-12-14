#!/usr/bin/env bash
# From a fresh checkout on a Linux host. No sudo, no system Python changes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data logs models runs
if [[ ! -x .venv/bin/python ]]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.12 --seed .venv
  else
    "${PYTHON:-python3.12}" -m venv .venv
  fi
fi
py=.venv/bin/python
"$py" -c 'import sys; assert sys.version_info[:2]==(3,12), "Use Python 3.12"'
"$py" -m pip install -r requirements.txt
"$py" -m pip install torch==2.8.0 --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
"$py" tools/check.py
"$py" tools/download.py schema
"$py" tools/ontology.py data/schema
"$py" -m unittest discover -s tests -v
"$py" evaluation/selftest.py
if [[ "${1:-}" == "--check-only" ]]; then exit 0; fi
if [[ -z "${LLAMA_SERVER:-}" ]] && ! command -v llama-server >/dev/null && [[ ! -x models/llama/llama-server ]]; then
  for item in git cmake c++ nvcc; do
    command -v "$item" >/dev/null || { echo "Missing $item. Set LLAMA_SERVER to a working CUDA llama-server binary or install the build toolchain." >&2; exit 2; }
  done
  src=models/llama.cpp
  if [[ ! -d "$src/.git" ]]; then
    git clone --depth 1 --branch b7550 https://github.com/ggml-org/llama.cpp.git "$src"
  fi
  [[ "$(git -C "$src" rev-parse HEAD)" == "9045c9afe57513eef8d16e329042ea2d7afd9a95" ]] || { echo "Unexpected llama.cpp revision"; exit 2; }
  cmake -S "$src" -B "$src/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-86}" -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$src/build" --config Release --target llama-server -j "${BUILD_JOBS:-4}"
  mkdir -p models/llama
  ln -sfn ../llama.cpp/build/bin/llama-server models/llama/llama-server
fi
"$py" tools/download.py train validation e5 qwen
echo "Setup complete. Run bash scripts/lab.sh smoke"

