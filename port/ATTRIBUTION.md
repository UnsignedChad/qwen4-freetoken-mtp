# Qwen4 support for FreeToken

The source patch applies to FreeToken commit `bd210ed115744c02e7d4f96d61b1e4b8b34278c1`. It adds Qwen4 tokenizer and chat handling, GGUF and native MTP weight loading, tool-call parsing and regression tests. Each of the twelve modified upstream files carries a dated modification notice. Apply the patch from the root of a checkout of that commit.

```sh
git apply --check freetoken-qwen4-public.patch
git apply freetoken-qwen4-public.patch
```

Apply [the DFlash2 extension](freetoken-qwen4-dflash2.patch) after the base Qwen4 patch. It adds causal sliding-window attention for the released draft, recognizes its explicit tap list when target depth is unset, adds optional capture of the learned attention inputs, and tests both attention modes against a gathered reference on CUDA. The six modified Python files carry dated modification notices. The extension uses the same Apache 2.0 terms as the base.

```sh
git apply --check freetoken-qwen4-dflash2.patch
git apply freetoken-qwen4-dflash2.patch
```

SHA-256 of the extension patch is `76935036a5b1034642f64e2472199f8a02a04ad93ade571a693f4e28608bbf45`. Its six executable modules and tests are AST-equivalent to the tested source, with the publication notices added.

## Copyright and source

- **FreeToken.** Copyright 2026 FreeToken Authors. The inherited source and documentation in this patch come from FlashML-org/FreeToken and are distributed under Apache License 2.0. The publication patch identifies the files changed for this port. [Pinned FreeToken source](https://github.com/FlashML-org/FreeToken/tree/bd210ed115744c02e7d4f96d61b1e4b8b34278c1) · [FreeToken license and copyright](https://github.com/FlashML-org/FreeToken/blob/bd210ed115744c02e7d4f96d61b1e4b8b34278c1/LICENSE)
- **Qwen4.** Copyright 2026 Alibaba Cloud. The chat encoding implementation in `python/freetoken/third_party/qwen4/encoding_qwen4.py` comes from Qwen/Qwen4-35B-A3B revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`. The Qwen4 pre-tokenizer expression in `python/freetoken/models/gguf/tokenizer.py` comes from the same release. Both use Apache License 2.0. Git normalizes the vendored encoder's CRLF line endings to LF. [Chat encoder](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/encoding_qwen4.py) · [Publisher tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/tokenization_qwen4.py) · [Qwen4 license and copyright](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/LICENSE)
- **Inherited parser attribution.** FreeToken's `python/freetoken/server/function_call_parser.py` credits its adaptation from LightLLM. The inherited source header reads “Copyright 2025 ModelTC Team” and “Copyright 2023-2024 SGLang Team” and specifies Apache License 2.0. The publication patch retains that header. The pinned FreeToken source is the version used here. [Pinned parser source and notices](https://github.com/FlashML-org/FreeToken/blob/bd210ed115744c02e7d4f96d61b1e4b8b34278c1/python/freetoken/server/function_call_parser.py)

The GGUF format and MTP normalization references in the port's documentation link to upstream implementations. The corresponding GGUF weights, executable binaries and upstream inference engines are separate downloads. [Unsloth GGUF release](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd) · [SGLang MTP](https://github.com/sgl-project/sglang/blob/b69214f35e86050e9e7663fefb0836c2b630b323/python/sglang/srt/models/qwen4_exp_mtp.py) · [vLLM MTP](https://github.com/vllm-project/vllm/blob/dae9b505a388eb8ba63e7304ce0dc82ba9e1ed14/vllm/models/qwen4_exp/nvidia/mtp.py) · [llama.cpp b12973](https://github.com/ggml-org/llama.cpp/blob/b12973/src/models/qwen4exp.cpp)

RadixArk released the matching BF16 DFlash2 draft. The SGLang Qwen4 implementation describes the attention capture point, and the SpecForge training documentation defines the draft's causal window. The extension modifies FreeToken's existing attention and capture paths. The draft download remains separate. [Pinned RadixArk draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) · [SGLang attention capture](https://github.com/sgl-project/sglang/blob/b69214f35e86050e9e7663fefb0836c2b630b323/python/sglang/srt/models/qwen4_exp.py#L1968-L1984) · [SpecForge attention semantics](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/training.md)

## License files and verification

Keep `FreeToken-LICENSE.txt`, `Qwen4-LICENSE.txt` and this attribution with the source patch when redistributing the bundle. Each license file is a byte-for-byte copy from the named release, including its copyright statement. Apache License 2.0, section 4, sets out the conditions for redistribution. [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0#redistribution)

`PATCH-PROVENANCE.json` records both the tested runtime patch and the publication patch, SHA-256 hashes for all nineteen patched files, the license hashes and normalized line endings. The publication copy adds modification notices to eleven Python files and one Markdown file. Both patches apply cleanly to the pinned FreeToken source.
