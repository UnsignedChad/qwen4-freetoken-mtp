# Qwen4-35B-A3B with DFlash2 on a single RTX 3090

FreeToken with learned-feature DFlash2 reached **254.9 decode tok/s** and finished the streamed 160-token code reply in **0.78 s** on this test machine. The two-step MTP run on the same prompt reached **192.6 decode tok/s** and completed in **1.05 s**. A separate two-step MTP run with an INT8 KV cache verified a three-turn conversation with up to **187,504 input tokens**. [Per-request measurements](dflash2-results.json)

## Matched speculative decoding tests

All six configurations below served the same Unsloth UD-IQ4_XS target on one 24 GiB GeForce RTX 3090 with PCIe 3.0 ×16, an Intel Core i7-4790K, 32 GiB DDR3 and a SATA SSD backing the n-gram table. The profiles used GPU-resident routed experts, a host-resident F16 vision encoder, BF16 KV, 57,344 allocated tokens, a 1,024-token prefill chunk and one active request slot. Each trial used a separate server start and warmed the server before the measured requests. Thinking was off and temperature was zero in the measured text and coding workloads. The results characterize these runtime configurations on the specified prompts. [Linux setup](../runtime/README.md)

MTP uses the Q8_0 sidecar. DFlash2 uses RadixArk’s BF16 draft in either of two modes. The mean mode averages the completed layer’s four residual streams. The learned mode reduces those streams with the following attention layer’s learned mixer. Both DFlash2 modes verify eight positions per group, including the anchor and up to seven proposals. MTP proposes two, three or four tokens per group in the control runs. The baseline disables speculative decoding. The intervals in this table are medians. [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Weights](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

| Configuration | Streamed code decode (tok/s) | Streamed code first text (s) | Streamed code full reply (s) | Cold 5,471-token full reply (s) | Prose full reply (s) | Functional code full reply (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No speculation | 137.9 | 0.212 | 1.367 | 2.431 | 0.756 | 0.293 |
| MTP, two proposals | 192.6 | 0.217 | 1.047 | 2.323 | 0.586 | 0.314 |
| MTP, three proposals | 169.8 | 0.244 | 1.191 | 2.810 | 0.719 | 0.404 |
| MTP, four proposals | 181.1 | 0.202 | 1.085 | 2.758 | 0.616 | 0.356 |
| DFlash2, mean features | 199.5 | 0.215 | 1.015 | 2.451 | 0.785 | 0.278 |
| DFlash2, learned features | **254.9** | **0.155** | **0.782** | **2.250** | 0.604 | 0.313 |

The streaming code test repeats one 60-input, 160-output prompt three times. The cold fixtures contain two different 5,471-token prompts with zero cached input and 160 output tokens each. They check recall of a revision and numeric threshold. The prose tests repeat two factual prompts twice with differing output lengths. Two functional tests execute five interpreted test cases each against the generated clamp function. The replay uses a separate non-streaming series of three 60-input, 160-output coding requests and one 5,464-input, 160-output recall request. In that series the learned draft measured **251.3 tok/s median decode** and **0.83 s median wall time** on the short prompt. Decode throughput uses the engine generation timer. Wall time includes prompt processing and request overhead. [Streaming tuning client](tune.py) · [Non-streaming replay](replay.py)

Across all 15 scored requests per configuration, the learned draft accepted **1,298 of 2,828** proposals (**3.21 accepted draft tokens per verification**), versus **1,182 of 3,668** (**2.26**) for mean features and **1,005 of 1,400** (**1.44**) for two-step MTP. Three-step and four-step MTP accepted 1,057 of 1,917 (1.65 per verification) and 1,085 of 2,460 (1.76 per verification), respectively. Acceptance per verification excludes the target token. The response SHA-256 hashes agreed across the two DFlash2 modes on every scored request. The MTP and DFlash2 hashes differed on the longer code prompt and several other prompts. The configurations passed the factual, functional code, authentication, vision, streamed tool, model catalog and model alias checks. The sample sizes and checks in this experiment support a workload-specific speed comparison.

## Cached recall and context capacity

Both DFlash2 modes also passed a separate 51K-token recall and prefix reuse check. The learned mode needed **13.80 s** to first text for the fresh 51,506-token input. The 51,513-token follow-up reused 51,456 tokens, reached first text in **0.364 s**, and finished the full 10-token reply in **0.465 s**. Mean features reached first text in **0.399 s** and finished in **0.499 s** on the same cached follow-up. These are single observations per case.

The larger-capacity profile used **two-step MTP**, 2,048-token prefills and INT8-per-token-head KV. The test placed facts at the beginning, middle and end of a synthetic inspection ledger. Two follow-ups incorporated the model’s actual prior replies and checked a separate fact and a longer handoff. Each run recorded actual input, cached prefix size, first visible text and full completion. Thinking was disabled, and the INT8 trials allowed up to 320 output tokens per turn. [Context replay](context_probe.py)

| Allocated KV | Turn | Actual input | Cached input | Output | First text (s) | Full reply (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 131,072 | Fresh | 130,002 | 0 | 66 | 32.50 | 32.87 |
| 131,072 | Follow-up 1 | 130,098 | 129,984 | 6 | 0.74 | 0.77 |
| 131,072 | Follow-up 2 | 130,168 | 130,048 | 135 | 0.73 | 1.51 |
| 188,416 | Fresh | 187,373 | 0 | 31 | 47.56 | 47.76 |
| 188,416 | Follow-up 1 | 187,434 | 187,328 | 6 | 2.47 | 2.52 |
| 188,416 | Follow-up 2 | **187,504** | 187,392 | 109 | 3.02 | 3.70 |

All six turns above passed. The 204,800-token allocation succeeded, but its near-ceiling prompt failed with CUDA out of memory during prefill. The 221,184- and 253,952-token allocations exceeded the measured cache budget. The interval from **188,416 passing to 204,800 failing** brackets this particular configuration and workload. The larger contexts were verified with MTP. DFlash2 here was tested with 57,344 allocated tokens.

The BF16 KV trial fully passed at 73,728 allocated tokens and 73,325 actual input. The 81,920- and 98,304-token configurations recalled the requested facts and reused both prefixes, but the final handoff ran into the experiment’s 128-token output cap. Those BF16 trials leave the hardware capacity at those sizes unresolved. The model’s one-million-token architectural ceiling appears in the catalog and is distinct from a locally verified allocation and conversation. [Qwen4 model context](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Per-rung records](dflash2-results.json)

## Replaying the measurements

Use one running server at a time and select the profile in the [Linux setup](../runtime/README.md). For the matched 57,344-token tests, use `benchmarks/tune.py` with round 1, a 1,024 prefill chunk and the server's draft depth. Select depth 0 for no speculation, 2, 3 or 4 for MTP, or 7 for DFlash2. The public JSON contains the complete numeric samples and the prompt and reply digests. Repeat tests on an idle system and report the prompt size, streamed versus non-streamed path, and prior cache state alongside any new measurements. The [all-methods comparison](qwen4-methods-comparison.png) uses non-streaming measurements for both panels so the llama.cpp and FreeToken runs use the same prompts.
