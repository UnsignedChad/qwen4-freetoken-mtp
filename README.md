# Qwen4-35B-A3B on one RTX 3090

This repository packages a Qwen4 port of FreeToken, a Linux setup for multi-token prediction (MTP), and a small inference benchmark. The port loads the released Qwen4 tokenizer, both Unsloth UD-IQ4_XS GGUF shards, and the separate Q8_0 MTP head. The draft proposes tokens and the target model verifies them. A second launcher uses llama.cpp with the same target weights and its embedded draft head.

![Benchmark of short-prompt decode speed and long-prompt wall time on an RTX 3090](benchmarks/qwen4-rtx3090.png)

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

Storage placement is part of the method. In the 8K FreeToken profile, the engine reads the table on demand and initializes a routed expert bank of about 16.25 GiB in host RAM. The input prompt, the OS file cache, and which weights are resident when a request starts can all affect wall time.

## Reproduce the setup

1. Follow the [Linux install and launch instructions](runtime/README.md) to fetch pinned model and runtime artifacts. Check the model files against the [SHA-256 list](runtime/model-files.sha256).
2. Choose one profile per server run. `llama-baseline` and `llama` differ only in the native draft settings. The measured `freetoken` profile uses three MTP steps, the external Q8_0 head, disk-backed n-gram lookup, a 256-token prefill chunk and one request slot. The llama.cpp profiles had a 57,344-token context. The FreeToken offload profile had an 8,192-token context.
3. With the server running, use the following command at the repository root. Keep other clients disconnected for an isolated repetition. The two warmups check arithmetic and a tool call. The timed inputs are a short coding request repeated three times, then a synthetic long request.

```bash
python3 benchmarks/replay.py --port 8080 --model qwen4-35b-a3b \
  --key-file ./runtime/qwen4-api.key --output replay.json
```

For the chart alone, install Matplotlib and run `python3 benchmarks/generate_figure.py`. This reads the [public measurements and conditions](benchmarks/public-benchmark.json) and regenerates the PNG without a GPU.

## What we measured

Requests used greedy decoding, thinking disabled and a 160-token output cap. “Decode” is the engine's generation-phase counter. “Wall time” is client elapsed time through receipt of the entire reply, including prompt processing and any waiting.

| Configuration | Short decode, median of 3 (tok/s) | Short wall time, median of 3 (s) | Long prefill (tok/s) | Long decode (tok/s) | Long wall time, one run (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama.cpp baseline | 109.6 | 1.60 | 2,371 | 99.8 | 3.90 |
| llama.cpp + native MTP | 147.6 | 1.19 | 2,179 | 123.4 | 3.80 |
| FreeToken + Q8_0 MTP, offload | 173.7 | 2.60 | 141 | 159.6 | 39.77 |

On the short workload (60 input, 160 output), FreeToken accepted 103 of 168 proposed tokens per run. On the long workload (5,464 input, 160 output), all three configurations returned the requested revision and threshold, and their reply hashes matched. The [per-request records](benchmarks/observations.json) include token counts, output hashes and timing counters.

**Traffic during the original measurements.** A separate validation request overlapped the FreeToken long request for about 16.6 seconds. The short requests also ran in a validation window. Subtracting the overlap would not recover an isolated latency. Different runtime settings, draft formats and context allocations also affect the comparison. These two prompts measure the specified deployments and give limited evidence about other workloads or model quality.

## Sources and attribution

The [publication patch](port/freetoken-qwen4-public.patch) applies to FreeToken commit `bd210ed115744c02e7d4f96d61b1e4b8b34278c1`. The [attribution file](port/ATTRIBUTION.md) and [provenance manifest](port/PATCH-PROVENANCE.json) identify the upstream files and licenses. The latest published port adds tool-protocol fixes covered by CPU/API regression tests. The timed GPU observations used the earlier serving build of the port.

- [Qwen4 model and tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb) · [Pinned Unsloth GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd)
- [FreeToken implementation](https://github.com/FlashML-org/FreeToken/tree/bd210ed115744c02e7d4f96d61b1e4b8b34278c1) · [FreeToken paper](https://arxiv.org/abs/2608.16157)
- [llama.cpp b12973](https://github.com/ggml-org/llama.cpp/releases/tag/b12973)
