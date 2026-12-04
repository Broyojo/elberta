#!/bin/bash
# LLM decode benchmarks on this Mac mini (M4, 16 GB): mlx-lm and llama.cpp (Metal), Qwen3.5-9B at 4 bits
set -e
cd ~/llm-bench
export HF_HOME=$HOME/llm-bench/hf UV_CACHE_DIR=$HOME/llm-bench/uvcache
[ -x bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$PWD/bin UV_NO_MODIFY_PATH=1 sh
[ -d venv ] || bin/uv venv -q venv --python 3.12
. venv/bin/activate
bin/uv pip install -q mlx-lm cmake "huggingface_hub[cli]"
python -c "import mlx_lm, mlx.core as mx; print(\"mlx-lm\", mlx_lm.__version__, \"mlx\", mx.__version__)"
[ -d llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_METAL=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > build.log 2>&1
cmake --build llama.cpp/build -j 6 --target llama-bench llama-batched-bench >> build.log 2>&1
echo BUILT; (cd llama.cpp && git log -1 --format="llama.cpp %h %cd")
hf download unsloth/Qwen3.5-9B-GGUF --include "*Q4_K_M*" --local-dir models/gguf > dl1.log 2>&1
hf download mlx-community/Qwen3.5-9B-4bit --local-dir models/mlx4 > dl2.log 2>&1
ls -la models/gguf models/mlx4 | head -20
echo SETUP_DONE
