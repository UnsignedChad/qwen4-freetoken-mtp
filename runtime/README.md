# Qwen4 speculative decoding on Linux

These scripts serve Qwen4-35B-A3B through an authenticated OpenAI-compatible API on loopback. The llama.cpp profile uses the model's embedded multi-token prediction (MTP) block. FreeToken can use either the external Q8_0 MTP head or a separate DFlash2 draft model. The tested DFlash2 and large-context MTP profiles each use one generation slot on a 24 GiB RTX 3090.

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

### DFlash2 checkpoint

For DFlash2, download the two files below into the same directory. The launcher takes the directory as its draft argument. The BF16 weights file is 790,326,352 bytes. [Pinned RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)

```bash
DFLASH_DIR="$MODEL_DIR/dflash2"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir "$DFLASH_DIR"
(cd "$DFLASH_DIR" && sha256sum --check <<'SUMS'
62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f  config.json
50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  model.safetensors
SUMS
)
```

## Install

Run these commands from the directory containing `install-linux.sh` and `serve-linux.sh`. Use separate install directories per engine. Supply the Qwen4 patch included with this project to the FreeToken installer.

```bash
LLAMA_INSTALL="$PWD/runtimes/llama"
FT_INSTALL="$PWD/runtimes/freetoken"
bash install-linux.sh llama "$LLAMA_INSTALL"
bash install-linux.sh freetoken "$FT_INSTALL" ../port/freetoken-qwen4-public.patch
```

For DFlash2, supply the incremental patch after the base Qwen4 patch. This command also installs the MTP path and can be used for both FreeToken profiles.

```bash
bash install-linux.sh freetoken "$FT_INSTALL" \
  ../port/freetoken-qwen4-public.patch ../port/freetoken-qwen4-dflash2.patch
```

The measured FreeToken environment used CPython 3.12.14, FreeToken `0.2.3+gbd210ed11`, kernel package `0.2.3+cu130.gbd210ed11`, PyTorch 2.14.1 with CUDA 13 and Triton 3.8.0. The installer pins the FreeToken source and both wheel artifacts. PyTorch and Triton versions are reported here to reproduce the measurement environment.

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

### DFlash2 with learned attention features

```bash
bash serve-linux.sh freetoken-dflash2 "$FT_INSTALL" "$MODEL" "$KEY_FILE" "$DFLASH_DIR" "$MMPROJ"
```

This starts the fused 57,344-token profile with a 1,024-token prefill chunk and host-resident vision encoder weights. The launcher passes `--speculative-algorithm dflash` and the checkpoint directory. The checkpoint's eight-position block produces seven proposals per verification. For each requested feature layer, the learned tap uses the next layer's attention input, where the model combines the residual streams before normalization. To reproduce the comparison with a simple mean of the streams, stop the server and rerun the same launcher with the override below.

```bash
FREETOKEN_QWEN4_DFLASH_FEATURES=mean bash serve-linux.sh freetoken-dflash2 \
  "$FT_INSTALL" "$MODEL" "$KEY_FILE" "$DFLASH_DIR" "$MMPROJ"
```

Both feature modes passed the image, structured tool, 51K recall and cached follow-up checks. The learned-feature run decoded the matched 160-token coding completion at a median 251.3 tokens/s. The three warmed streaming code requests had a median 0.155 seconds to first visible text and 0.782 seconds to completion. The first run may take several minutes to compile CUDA kernels.

### Replaying a tuning candidate

In the following example, the speculative draft proposes two tokens per step group, and the target processes at most 1,024 prompt tokens per prefill chunk. Set `MTP_STEPS=0` to run the same fused target without the draft. For that control the launcher accepts `-` in the draft file position. Set `PREFILL_CHUNK=2048` to test a larger chunk. Stop the previous instance before launching another geometry.

```bash
MTP_STEPS=2 PREFILL_CHUNK=1024 bash serve-linux.sh freetoken-fused \
  "$FT_INSTALL" "$MODEL" "$KEY_FILE" "$MTP" "$MMPROJ"

# In a second shell, from the repository root
python3 benchmarks/tune.py --port 8080 --key-file ./runtime/qwen4-api.key \
  --draft-steps 2 --prefill-chunk 1024 --round 1 --output replay-tuning.json
```

The 8K FreeToken profile runs the expert cache in `offload` mode, reads the n-gram table from disk and uses the Qwen4 global hidden-state RMS setting for the draft. A first run can spend several minutes loading expert banks and compiling CUDA kernels. The launcher preserves compilation caches under the install directory. By default, `CTX_SIZE` sets both the advertised context ceiling and the allocated FreeToken KV capacity. The fused MTP profile also accepts a separate `KV_TOKENS` allocation.

### Long conversations with INT8 KV and two-step MTP

For the measured 131,072-token profile, use the GGUF MTP head, a 2,048-token prefill chunk and per-token, per-head INT8 KV storage. The target still computes in BF16. Selecting this KV format sets `--memory-ratio 0.98` for the fused MTP profile. The server advertises the configured model ceiling of 1,048,576 tokens. Its initial KV allocation here is 131,072 tokens.

```bash
MTP_STEPS=2 PREFILL_CHUNK=2048 CTX_SIZE=1048576 KV_TOKENS=131072 \
  KV_CACHE_DTYPE=int8_per_token_head bash serve-linux.sh freetoken-fused \
  "$FT_INSTALL" "$MODEL" "$KEY_FILE" "$MTP" "$MMPROJ"
```

The larger measured allocation was 188,416 tokens. The benchmark grew the running 131,072-token server between requests. To reproduce that transition, run the following in a second shell. The server checks that it is idle before rebuilding its 2,944 pages of 64 tokens.

```bash
KEY_FILE="$KEY_FILE" PORT="${PORT:-8080}" python3 - <<'PY'
import json, os
from pathlib import Path
from urllib.request import Request, urlopen

base = f"http://127.0.0.1:{os.environ['PORT']}"
key = Path(os.environ["KEY_FILE"]).read_text().splitlines()[0]
headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
body = json.dumps({"mode": "if_idle", "num_pages": 2944, "timeout": 110}).encode()
with urlopen(Request(base + "/v1/cache/rebuild", data=body, headers=headers), timeout=150) as response:
    assert json.load(response)["status"] == "ok"
with urlopen(Request(base + "/v1/cache/status", headers=headers), timeout=10) as response:
    geometry = json.load(response)["geometry"]
allocated = geometry["num_pages"] * geometry["page_size"]
assert allocated == 188416
print(f"Verified KV allocation: {allocated:,} tokens")
PY
```

To request 188,416 directly at startup, set `KV_TOKENS=188416` in the same launch command. The reported 188,416-token timings come from the idle resize above. Both trials used a three-turn synthetic ledger. Each turn included the preceding conversation, allowed up to 320 output tokens and ended naturally.

| Allocated KV | Largest actual input | Fresh first turn, first text / full | Follow-up 1, first text / full | Follow-up 2, first text / full |
|---:|---:|---:|---:|---:|
| 131,072 | 130,168 tokens | 32.50 s / 32.87 s | 0.74 s / 0.77 s | 0.73 s / 1.51 s |
| 188,416 | 187,504 tokens | 47.56 s / 47.76 s | 2.47 s / 2.52 s | 3.02 s / 3.70 s |

131,072 was the faster measured choice for long chat follow-ups. At 204,800, the server allocated KV successfully, then exhausted VRAM during prefill when a 128 MiB allocation had only 107.88 MiB available. The allocator rejected 221,184 and 253,952 before generation. These limits apply to the tested target, draft, vision configuration and GPU.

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
