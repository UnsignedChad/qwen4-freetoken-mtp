# Qwen4-35B-A3B on one RTX 3090

This repository packages a Qwen4 port of FreeToken, Linux launch profiles for DFlash2 and multi-token prediction (MTP), and benchmarks on one RTX 3090. All profiles use the Unsloth UD-IQ4_XS GGUF target. FreeToken can verify predictions from the Q8_0 MTP head or the separately trained RadixArk DFlash2 draft. The llama.cpp profiles use the same weights and can use the embedded MTP head.

![RTX 3090 benchmark comparing llama.cpp, FreeToken MTP and DFlash2 with long-context MTP results](benchmarks/qwen4-methods-comparison.png)

- **DFlash2 at a 57,344-token context.** Capturing the target's learned attention inputs raised median replay decode from 203.2 to **251.3 tokens/s**. In a separate streaming test, a warmed 160-token reply took **0.78 s** with learned inputs, versus **1.05 s** with two-step MTP. All image, streamed tool, and 51K recall checks passed.
- **MTP with an INT8 KV cache.** The 131,072-token profile finished two follow-ups in **0.77 s** and **1.51 s**. The highest passing profile reserved **188,416 tokens** and answered correctly with **187,504 actual input tokens** on the third turn. Prefill ran out of VRAM in the separate 204,800-token trial.

[Setup instructions](runtime/README.md) · [DFlash2 and context benchmark methods](benchmarks/DFLASH2.md) · [DFlash2 detail graphic](benchmarks/dflash2-rtx3090.png) · [Original four-profile graphic](benchmarks/qwen4-rtx3090.png)

## Choose a launch profile

| Method | Launcher | What the comparison measures |
| --- | --- | --- |
| llama.cpp without speculation | `llama-baseline` | 57,344-token baseline |
| llama.cpp with embedded MTP | `llama` | 57,344 tokens with three draft steps |
| FreeToken with expert offload and MTP | `freetoken` | 8,192 tokens with three draft steps |
| FreeToken with fused experts | `freetoken-fused` | 57,344 tokens with `MTP_STEPS=0`, `2`, `3`, or `4`. Use `-` in the draft path position for step 0. |
| FreeToken DFlash2, mean or learned features | `freetoken-dflash2` | 57,344 tokens and seven draft proposals, with `FREETOKEN_QWEN4_DFLASH_FEATURES=mean` or `attention` |
| FreeToken MTP with INT8 KV | `freetoken-fused` | Two-step MTP with 131,072- and 188,416-token KV allocations |

The setup guide includes the model downloads and launch commands for every profile. The graphics use the [original replay records](benchmarks/observations.json) and the [matched tuning and context records](benchmarks/dflash2-results.json). Run `python3 benchmarks/generate_all_methods_figure.py` to rebuild the comparison.

## The test computer

| Component | Measured setup |
| --- | --- |
| GPU | One NVIDIA GeForce RTX 3090, 24 GiB VRAM, SM 8.6, PCIe 3.0 ×16 |
| CPU | Intel Core i7-4790K (Haswell), 4 cores / 8 threads, 4.0 GHz base, AVX2 |
| System memory | 32 GiB installed as 4 × 8 GiB DDR3, firmware-configured at 1867 MT/s. Linux reported 31.3 GiB usable. |
| Motherboard | MSI Z97-GD65 GAMING |
| N-gram table | The 10.73 GiB second shard was served from a 2 TB WD Blue SA510 SATA SSD on ext4. |
| Other weights | The 8 TB WD Red Plus SATA hard drive on ext4 held the first shard, external draft head and optional F16 vision projector. |
| Software | Debian 13, Linux 6.12.115+deb13.1-amd64, NVIDIA driver 615.71.09. The FreeToken run used CPython 3.12.14 and PyTorch 2.14.1+cu130. The llama.cpp b12973 binary used its CUDA 12.8 distribution. |

Storage placement is part of the method. In the 8K FreeToken offload profile, the engine reads the table on demand and initializes a routed expert bank of about 16.25 GiB in host RAM. The 57K fused profile places the target's 16.2 GiB expert bank on the GPU, places the vision projector weights in host memory, and reserves approximately 1.13 GiB for its KV cache. The input prompt, the OS file cache, and which weights are resident when a request starts can all affect wall time.

## Reproduce the initial MTP comparison

1. Follow the [Linux install and launch instructions](runtime/README.md) to fetch pinned model and runtime artifacts. Check the model files against the [SHA-256 list](runtime/model-files.sha256).
2. Choose one profile per server run. `llama-baseline` and `llama` differ only in the native draft settings. The two FreeToken profiles in this comparison use the external Q8_0 head, three MTP steps and one request slot. The offload profile uses a 256-token prefill chunk and an 8,192-token context. The fused profile uses a 1,024-token prefill chunk and a 57,344-token context. The two llama.cpp profiles also use a 57,344-token context.
3. With the server running, use the following command at the repository root. Keep other clients disconnected for an isolated repetition. The two warmups check arithmetic and a tool call. The timed inputs are a short coding request repeated three times, then a synthetic long request.

```bash
python3 benchmarks/replay.py --port 8080 --model qwen4-35b-a3b \
  --key-file ./runtime/qwen4-api.key --output replay.json
```

For the chart alone, install Matplotlib and run `python3 benchmarks/generate_figure.py`. This reads the [public measurements and conditions](benchmarks/public-benchmark.json) and regenerates the PNG without a GPU.

## Initial MTP measurements

[Figure comparing llama.cpp and FreeToken MTP](benchmarks/qwen4-rtx3090.png)

Requests used greedy decoding, thinking disabled and a 160-token output cap. “Decode” is the engine's generation-phase counter. “Wall time” is client elapsed time through receipt of the entire reply, including prompt processing and any waiting.

| Configuration | Short decode, median of 3 (tok/s) | Short wall time, median of 3 (s) | Long prefill (tok/s) | Long decode (tok/s) | Long wall time, one run (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama.cpp baseline | 109.6 | 1.60 | 2,371 | 99.8 | 3.90 |
| llama.cpp + native MTP | 147.6 | 1.19 | 2,179 | 123.4 | 3.80 |
| FreeToken + Q8_0 MTP, offload | 177.0 | 2.59 | 148 | 149.2 | 37.95 |
| FreeToken + Q8_0 MTP, fused | 198.0 | 1.05 | 3,678 | 174.7 | 2.42 |

On the short workload (60 input, 160 output), both FreeToken profiles accepted 103 of 168 proposed tokens per run. On the long workload (5,464 input, 160 output), all four configurations returned the requested revision and threshold. The fused profile produced a different reply hash from the earlier three. The [per-request records](benchmarks/observations.json) include token counts, output hashes and timing counters.

**Traffic and interpretation.** Both FreeToken rows above used sequential requests and an isolated inference endpoint. An earlier offload run took 39.77 s and overlapped a separate validation request. Repeating that profile with a single client still took 37.95 s. The fused run finished in 2.42 s, with prompt processing at 3,678 tokens/s versus 148 for offload. Expert placement, prefill chunk size, memory allocation and context all changed together. The timing difference applies to those complete configurations. Each long figure is a single observation and the servers had different cache histories. The earlier mixed-traffic results remain in the per-request records.

**Large context and time to first text.** In a separate synthetic recall check, the fused profile returned the correct identifier on a 51,506-token input. Its first text arrived in 18.03 s. A follow-up with 51,513 input tokens reused 51,456 cached tokens, delivered first text in 0.33 s, and returned the same identifier. On three short warmed streaming requests the median time to first text was 0.17 s. These streaming tests answer a different question from the full-reply times in the chart. [Per-request streaming measurements](benchmarks/fused-validation.json)

## Sources and attribution

The [publication patch](port/freetoken-qwen4-public.patch) applies to FreeToken commit `bd210ed115744c02e7d4f96d61b1e4b8b34278c1`. The [attribution file](port/ATTRIBUTION.md) and [provenance manifest](port/PATCH-PROVENANCE.json) identify the upstream files and licenses. The original offload observations used the earlier serving build of the port. The fused run used the updated port, including the parser fix tested with a streaming tool call containing literal closing-tag text.

- [Qwen4 model and tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb) · [Pinned Unsloth GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd)
- [FreeToken implementation](https://github.com/FlashML-org/FreeToken/tree/bd210ed115744c02e7d4f96d61b1e4b8b34278c1) · [FreeToken paper](https://arxiv.org/abs/2608.16157)
- [llama.cpp b12973](https://github.com/ggml-org/llama.cpp/releases/tag/b12973)
