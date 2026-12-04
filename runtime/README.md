# Qwen4 with multi-token prediction on Linux

These scripts install and launch Qwen4-35B-A3B with native multi-token prediction (MTP). Choose llama.cpp for the embedded MTP block, or the patched FreeToken runtime for an external Q8_0 MTP head and its expert cache. Both expose an authenticated OpenAI-compatible API on the local loopback interface.

## Requirements

Use x86-64 Linux and an NVIDIA GPU. The tested host had an RTX 3090 with 24 GiB VRAM, an AVX2 Haswell CPU, 31 GiB of RAM and an NVIDIA driver from the 615 series. FreeToken requires a CUDA 13-capable driver, a CUDA 13 toolkit with `nvcc` on the executable search path, CPython 3.12, a C++ compiler and `uv`. The pinned llama.cpp build includes a CUDA 12.8 runtime. Both installers use Bash, curl, GNU coreutils and flock. FreeToken also needs git.

For the tested FreeToken offload profile, the routed expert bank uses 16.25 GiB of host RAM before Python workers, file mappings and compiler memory. Keep the n-gram table on SSD for random reads. The model's first GGUF holds the decoder and the second GGUF holds the 10.73 GiB table. Both shard names must remain intact in the same directory.

## Model files

Download the quantization, draft head and optional vision tower at the pinned revision. This example uses the public Hugging Face CLI.

```bash
MODEL_DIR="$PWD/models/qwen4"
REV=baa46a43ed24a6d0a8f058087cab2cae7f4e84cd
hf download unsloth/Qwen4-35B-A3B-GGUF \
  'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf' \
  'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf' \
  'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf' 'mmproj-F16.gguf' \
  --revision "$REV" --local-dir "$MODEL_DIR"
MODEL="$MODEL_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MTP="$MODEL_DIR/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
MMPROJ="$MODEL_DIR/mmproj-F16.gguf"
```

From this directory, verify the downloaded files before starting either engine.

```bash
SUMS="$PWD/model-files.sha256"
(cd "$MODEL_DIR" && sha256sum --check "$SUMS")
```

The main shards include a 40-layer target and an embedded Q5_K MTP block. The separate Q8_0 file is the higher-precision MTP block used in the FreeToken example. [Pinned model files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd)

## Install

Run these commands from the directory containing `install-linux.sh` and `serve-linux.sh`. Use separate install directories per engine. Supply the Qwen4 patch included with this project to the FreeToken installer.

```bash
LLAMA_INSTALL="$PWD/runtimes/llama"
FT_INSTALL="$PWD/runtimes/freetoken"
bash install-linux.sh llama "$LLAMA_INSTALL"
bash install-linux.sh freetoken "$FT_INSTALL" ../port/freetoken-qwen4-public.patch
```

The llama.cpp installer verifies both official b12973 archives by SHA-256. The FreeToken installer checks out commit `bd210ed115744c02e7d4f96d61b1e4b8b34278c1`, applies the supplied patch and verifies the two matching nightly-wheel hashes. The runtime wheel provides native extensions for CPython 3.12 and Haswell, and the prebuilt GGML CUDA wheel contains SM86 kernels. These exact wheel filenames belong to a rolling release. Set `ASSET_DIR` to a directory containing previously archived official assets if their original URLs have expired. The installer verifies cached and downloaded assets against the same hashes. Set `PYTHON_312` when CPython 3.12 is installed outside the executable search path. [llama.cpp b12973 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12973) · [Pinned FreeToken source](https://github.com/FlashML-org/FreeToken/tree/bd210ed115744c02e7d4f96d61b1e4b8b34278c1) · [FreeToken nightly wheels](https://github.com/FlashML-org/FreeToken/releases/tag/nightly)

## Launch

Create a private one-line API key file once. Set `KEY_FILE` to an existing key file if you already have one.

```bash
KEY_FILE="$PWD/qwen4-api.key"
(umask 077; set -C; openssl rand -hex 32 > "$KEY_FILE")
```

Run one engine at a time on a single 3090. The measured 57,344-token FreeToken profile with GPU-resident experts uses the `freetoken-fused` command. The default port is 8080. Set `PORT` to choose another.

```bash
# FreeToken fused, 57,344-token context, external Q8_0 draft and F16 vision tower
bash serve-linux.sh freetoken-fused "$FT_INSTALL" "$MODEL" "$KEY_FILE" "$MTP" "$MMPROJ"

# llama.cpp, embedded MTP, 57,344-token context, optional vision tower
bash serve-linux.sh llama "$LLAMA_INSTALL" "$MODEL" "$KEY_FILE" "$MMPROJ"

# llama.cpp baseline, same settings with speculation disabled
bash serve-linux.sh llama-baseline "$LLAMA_INSTALL" "$MODEL" "$KEY_FILE" "$MMPROJ"

# FreeToken, 8,192-token text profile, Q8_0 draft and three MTP steps
bash serve-linux.sh freetoken "$FT_INSTALL" "$MODEL" "$KEY_FILE" "$MTP"
```

The fused profile keeps 40 target expert banks on the GPU and streams the vision encoder weights from host RAM. It uses a 1,024-token prefill batch and `--memory-ratio 0.91`. In the test environment, graph warmup left approximately 1.6 GiB of GPU memory free.

### Replaying a tuning candidate

In the following example, the speculative draft proposes two tokens per step group, and the target processes at most 1,024 prompt tokens per prefill chunk. Set `MTP_STEPS=0` to run the same fused target without the draft. For that control the launcher accepts `-` in the draft file position. Set `PREFILL_CHUNK=2048` to test a larger chunk. Stop the previous instance before launching another geometry.

```bash
MTP_STEPS=2 PREFILL_CHUNK=1024 bash serve-linux.sh freetoken-fused \
  "$FT_INSTALL" "$MODEL" "$KEY_FILE" "$MTP" "$MMPROJ"

# In a second shell, from the repository root
python3 benchmarks/tune.py --port 8080 --key-file ./runtime/qwen4-api.key \
  --draft-steps 2 --prefill-chunk 1024 --round 1 --output replay-tuning.json
```

The 8K FreeToken profile runs the expert cache in `offload` mode, reads the n-gram table from disk and uses the Qwen4 global hidden-state RMS setting for the draft. A first run can spend several minutes loading expert banks and compiling CUDA kernels. The launcher preserves compilation caches under the install directory. `CTX_SIZE` overrides context and FreeToken KV capacity together. Additional context or vision changes the memory budget. The commands select the runtime and context settings in the benchmark table.

## Check a real completion

Set `KEY_FILE` and `PORT` in the shell running this check. It prints the generated text and the engine's timing counters. For FreeToken, `draft_n` counts proposed tokens and `draft_n_accepted` counts tokens accepted by the target on this request.

```bash
KEY_FILE="$KEY_FILE" PORT="${PORT:-8080}" python3 - <<'PY'
import json, os
from pathlib import Path
from urllib.request import Request, urlopen
key = Path(os.environ["KEY_FILE"]).read_text().splitlines()[0]
body = {"model": "qwen4-35b-a3b", "prompt": "The capital of France is",
        "max_tokens": 16, "temperature": 0, "stream": False}
request = Request(f"http://127.0.0.1:{os.environ['PORT']}/v1/completions",
                  data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
with urlopen(request, timeout=180) as response:
    result = json.load(response)
print(result["choices"][0]["text"])
print(result.get("timings", {}))
PY
```

The paired trial verified real FreeToken MTP acceptance with the external Q8_0 head on the 3090. It returned Paris on the example above, and its structured tool request and subsequent answer also passed. Acceptance and latency depend on the prompt, cache state and compilation warmup. The llama.cpp server also supports its native embedded MTP with `--spec-type draft-mtp`. [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/b12973/docs/speculative.md)
