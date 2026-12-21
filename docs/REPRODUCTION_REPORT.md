# OpenCompiler: Reproduction Report of *Together Compiler: Continual Compilation for AI Inference*

> **Target Paper**: *Together Compiler: Continual Compilation for AI Inference* (`arXiv:2611.14681v1`) & companion technical blogs (*Together Compiler*, *The Road to Together Compiler*).  
> **Target Model**: `Qwen4-35B-A3B` (40 layers: 10× `[3× Gated DeltaNet Linear Attention + 1× Qwen HiSparse Attention]` → 256-expert MoE `top_k=8` + 4-branch mHC + Layer-2 20B PLE n-gram table).  
> **Target Hardware**: 2× **NVIDIA B300 SXM6 AC** (`sm_103`, `267.69 GB` HBM3e/GPU, measured `6,318.2 GB/s` HBM BW, `1,451.0 TFLOPS` BF16 GEMM) — Topology: **1×B300 Fast Tier (12 block-periodic layers) + 1×B300 Slow Tier (40 full layers)**.  
> **Agent Harness**: **4× parallel Antigravity (`agy` CLI) + Gemini Neon (`gemini-4-neon-high`)** on a 0-GPU CPU host driving persistent B300 engines via direct HTTP + atomic GPFS FIFO dual-channel transport.  
> **Repository**: `https://github.com/Sym-Je/opencompiler`

---

## 1. Executive Summary & Success Criteria Verdict

All three pre-defined reproduction milestones (**M1 Fidelity & Throughput**, **M2 End-to-End Speedup**, **M3 Mechanism Verification**) **PASSED** on real B300 SM103 hardware against real MaaS production traffic (`k31-20261216-1100-1130`, 8 paired cold/reused-prefix prompts):

| Gate | Criterion | Target | Verified B300 Result | Status |
| :--- | :--- | :---: | :--- | :---: |
| **M1** | Persistent Engine Hot-Reload vs. Cold Startup (`555.70s`) | `<< 555s` | Fast: **`2.39s`** (**232×** faster); Slow: **`4.83s`** (**115×** faster) | ✅ PASS |
| **M1** | Pure-GPU Paired A-B-A Noise (`CV`) & Drift (`No-Op` / `Passthrough`) | `≤ 2.0%` | Fast: `CV 0.21%`, `drift 0.39%`; Slow: `CV 1.59%`, `drift 0.84%` | ✅ PASS |
| **M1** | `MemoryContract` Weight & KV Pool Pointer Invariance | 100% invariant | Fast: `597` weights + `7` KV; Slow: `1,185` weights + `21` KV, 0B leak | ✅ PASS |
| **M1** | Negative-Control Verification Rejection (`logits * 0.5`) | Reject + rollback | Slow rejected on **both** `cold` (`cos=0.913`) & `cached` (`cos=0.932`) | ✅ PASS |
| **M2** | Real MaaS Cohort Full-Model Decode Speedup (40 layers, 1×B300) | Significant real win | **`1.2081×`** (`5.533 → 4.580 ms`); 4× repro: **`1.2068× ± 0.0015×`** | ✅ PASS |
| **M2** | Multi-Concurrency Pure-GPU Decode Sweep (`B=1..48`, `L=1k..16k`) | Broad speedup | **`1.100× – 1.245×`** across all 9 shapes (peak **`1.2454×`** at `B=16`) | ✅ PASS |
| **M2** | 256-Token End-to-End Wall-Clock Serving Output TPS (`B=1, 8, 16`) | Real E2E TPS gain | `B=1`: **`1.066×`**; `B=8`: **`1.123×`**; `B=16`: **`1.141×`** (`2,062 → 2,352 tok/s`) | ✅ PASS |
| **M2** | Numerical & KV-Cache Preservation (Champion `c-7261891776fd`) | Zero regression | **100.0% (32/32)** cold & cached top-1 agreement across all 4 runs | ✅ PASS |
| **M3** | Two-Tier (`Fast+Slow`) High-Throughput Screening + Collaboration | Proven mechanism | **67 GPU jobs** (`37` evals + `30` CUPTI) in 45 min (**19.4×** vs cold-start) + 21 board posts + cross-worker ensembling | ✅ PASS |
| **M3** | Pre-Registered Blind Cost Model on Unseen Held-Out B300 Points | Med `|RelErr| ≤ 5%`, Pairwise `≥ 90%` | SHA-256 `e983cb3c...`: **`4.29%`** Median `|RelErr|`, **`100.0%` (15/15)** Pairwise | ✅ PASS |

---

## 2. Core Paper Essence & Clean Architecture

*Together Compiler* frames inference optimization as a **continual, high-throughput, high-fidelity search** over the full engine stack guided by the Bitter Lesson:

1. **Zero-Patch Resident Engine & Atomic Hot-Reload (`src/opencompiler/engine/`)**:
   - Registers as a native SGLang plugin (`sglang.srt.plugins`, `SGLANG_PLUGINS=opencompiler`) without modifying upstream SGLang source.
   - `CandidateSlot` + `CandidatePatches` (`context.replace_at_commit`) enforce atomic prepare/commit/rollback.
   - `MemoryContract` verifies every weight parameter `data_ptr()` (`1,185` params on Slow) and every resident KV pool backing buffer (`21` tensors on Slow) remain strictly identical across reloads.
   - `shadow_graph.py` cleans up SGLang-k31's CUDA graph backend (`backend.cleanup()` + `set_global_graph_memory_pool(None)`) and recaptures a compact 10-bucket geometric decode ladder `[1, 2, 4, 8, 12, 16, 24, 32, 48, 64]` in **`2.39s` (Fast) / `4.83s` (Slow)**.
2. **Two-Tier Screening + High-Fidelity Oracle**:
   - **Fast Tier (1×B300, 12 layers `[0,1,2,3,16,17,18,19,36,37,38,39]`)**: Model-agnostic block-periodic truncation (`layer_subset.py`) preserving `full_attention_interval=4` (3:1 GDN:Sparse) and `ple_layer_ids=[2]`. Pure-CUDA CUPTI kernel percentages match the 40-layer Slow Tier to within **<1% across every Top-10 kernel** while evaluating candidates **2× faster** (`18.1s` median vs `35.6s`).
   - **Slow Tier (1×B300, full 40 layers)**: Final promotion oracle enforcing paired A-B-A (`CV ≤ 2%`, `drift ≤ 2%`) and dual `flush_cache()` cold + reused-prefix KV verification (`top1 ≥ 0.875`, `cos ≥ 0.96`, `JS ≤ 0.05`).
3. **Pure-GPU Timing & Pure-CUDA CUPTI**:
   - `ModelRunner.forward` records non-blocking CUDA Events (`start_ev`/`end_ev`) bucketed by `(mode, batch_size, tokens)`, isolating `decode/8/8` from prefill/IPC noise and cutting variance to `0.2%–1.6%`.
   - `start_cupti`/`stop_cupti` run inside the Scheduler GPU process with `ProfilerActivity.CUDA` only, giving zero-noise 100%-GPU Top-25 kernel breakdowns in `1–3s`.
4. **Bitter-Lesson Multi-Agent Antigravity + Gemini Neon Harness (`src/opencompiler/harness/`)**:
   - 4 parallel `agy --print --model gemini-4-neon-high` workers with zero expert knowledge base and zero prescribed strategy DAGs.
   - Direct read access to the exact mirrored B300 SGLang source (`5,103` `.py` files, `--add-dir`), 8 minimal tools, L0 AST/CUDA-graph preflight, SHA-256 content deduplication, and flock-protected `board.jsonl`.
   - **Resident GPU Supervisor (`scripts/b300_resident_supervisor.py`)**: Keeps both B300 pods pinned indefinitely across code reloads, one-shot benchmarks, and aggressive kernel crashes without ever releasing GPUs back to the cluster queue.

---

## 3. Baseline & M1 Qualification Results

### 3.1 B0 Untouched Stock Baseline (Zero Plugins, 1×B300, 40 Layers)
Measured on the locked 8-prompt real MaaS cohort (`max_new_tokens=64`, 5 reps, [b0_stock_baseline.json](../results/qwen4_35b_b300/b0_stock_baseline.json)):
- **Cold Engine Startup**: **`555.703 s`** (9.26 min)
- **Rep 0 Cold Prefill**: `10.5378 s` → **Reps 1–4 Warm Prefix-Cached Steady State**: **`0.4743–0.4846 s`** (22× prefix cache speedup, `CV = 1.07%`)
- **Median Steady-State Throughput**: **`306,829.27` total tok/s/GPU**, **`1,056.53` output tok/s/GPU**, **`132.07` tok/s/user** (`7.57 ms/step` wall-clock)

### 3.2 M1 Qualification & Negative-Control Proof ([m1_gen8_final.json](../results/qwen4_35b_b300/m1_gen8_final.json))
| Check | Tier | Wall Time | `direct_swap` | Paired A-B-A | Max CV | Drift | `MemoryContract` | KV Check | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `noop_calibration` | Fast | `7.54s` | — | `1.0029×` | `0.34%` | `0.05%` | — | PASS | ✅ PASS |
| `passthrough` | Fast | `14.06s` | **`2.39s`** | `0.9972×` | `0.21%` | `0.39%` | `597w / 7kv` ✅ | PASS | ✅ PASS |
| `noop_calibration` | Slow | `12.05s` | — | `1.0002×` | `1.52%` | `1.25%` | — | PASS | ✅ PASS |
| `passthrough` | Slow | `31.22s` | **`4.83s`** | `1.0186×` | `1.59%` | `0.84%` | `1185w / 21kv` ✅ | PASS (`top1=1.0/1.0`) | ✅ PASS |
| `neg_control (logits×0.5)` | Slow | `26.60s` | `4.8s` | — | — | — | Rollback ✅ | **FAIL** (`cos=0.913/0.932`, `JS=0.086/0.089`) | ✅ **REJECTED** |

Notice that even though `logits * 0.5` preserves `100%` greedy `top1_agreement`, our aligned cosine + `max_abs_diff` + JS divergence gate caught and rejected it on **both** cold and cached prefix paths and rolled the engine back cleanly.

---

## 4. Continual Compilation Trajectory (45-Min, 4× Gemini Neon Workers)

Over 45 minutes (Wave 1: 20m + Wave 2: 25m, >104M prompt-cache tokens read at ~96% cache hit rate, 100% verified `gemini-4-neon-high`), our 4 workers published **30 distinct candidates**, executed **67 real B300 GPU jobs** (`28` Fast evals, `26` Fast CUPTI, `9` Slow evals, `4` Slow CUPTI), and posted **21 technical board entries** ([board.jsonl](../results/qwen4_35b_b300/board.jsonl), [campaign_trajectory.json](../results/qwen4_35b_b300/campaign_trajectory.json)):

| Stage | Candidate | Worker | Key Autonomous Innovation (Zero Human Hints) | Fast (12L) | Slow (40L) | Slow KV Gate |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: |
| 0 | `baseline` | — | Untouched `sglang-k31` (`5.533 ms/step` decode, `162.8 ms` extend) | `1.0000×` | `1.0000×` | Reference |
| 1 | `c-7c6a4a5b5633` | `neon-w4` | Fused 4-branch HC combine + `GroupedGemmaRMSNorm` + side-stream gate | `1.0350×` | — | Fast screen |
| 2 | `c-b604fa4040ad` | `neon-w2` | 4-CTA/row fused HC combine+norm + **Blackwell SM103 PDL** (`gdc_wait`/`gdc_launch_dependents`) | `1.0532×` | — | Fast screen |
| 3 | `c-4dd3d7752dc1` | `neon-w4` | Ensembled `c-b604` + SM100 WarpSplitK/SplitK BF16 GEMM tactics + dropped dead MoE `clone()` + `trtllm_moe enable_pdl` | `1.0772×` | **`1.1132×`** | ✅ `top1=1.0/1.0` |
| 4 | `c-926455bf39df` | `neon-w1` | Bypassed hardcoded `hidden_size==2560` gate for 4-in-1 PDL FFN tail + zero-spill 16-CTA HC gate | `1.1074×` | **`1.1685×`** | ✅ `top1=1.0/1.0` |
| 5 | `c-27c5f3e3e139` | `neon-w2` | Ensembled `c02` + fixed MoE router `(M,256,2048)` `split_k=4/ab_stages=10` (eliminated `cublasLt::splitKreduce`) + 4-in-1 FFN PDL mega-epilogue | `1.1273×` | **`1.1870×`** | ✅ `top1=1.0/1.0` |
| 6 | **`c-7261891776fd`** | **`neon-w1`** | **Champion Ensemble**: `c03` + `trtllm_moe enable_pdl=True` + zero-copy PDL GDN Conv1D (`-22%`) + high-occupancy `grid=(8,B*HV)` PDL GDN decode + zero-copy PDL `RMSNormGated` + PDL shared-expert `SiluMul` & full-attn `SigmoidMul` | `1.1287×` | **`1.2081×`** | ✅ `top1=1.0/1.0` |
| 7 | `c-19ad7b15e8ca` | `neon-w1` | 1-warp warp-shuffle GDN decode (`BV=8`) — faster on Fast, **caught & rejected by Slow KV gate** (`cos=0.9493 < 0.96`)! | `1.1316×` | *Rejected* | ❌ Slow caught drift |

### Emergent Multi-Agent Behaviors Verified on the Board
- **Negative-Finding Broadcast**: `neon-w2` tested persistent Triton `hc_mix+gate` (`c-47dffe70d473`), observed regression to `0.9299×` (proving Blackwell CuTeDSL `tcgen05` TMA+UMMA beats Triton `tl.dot` by `3.3×` on `hc_mix`), and immediately warned peers on `board.jsonl`.
- **Cross-Worker Ensembling**: Every major Slow jump (`1.1132× → 1.1870× → 1.2081×`) explicitly used `checkout_candidate` to combine compatible optimizations authored by sibling workers.
- **Custom Blackwell CuTeDSL Generation**: `neon-w3` (`c-a09398df2764`) independently authored and compiled two custom Blackwell CuTeDSL epilogue kernels (`FusedSiluGateSplitKDenseGemmKernel`), cutting Fast total CUDA kernel time by another `-1.63 ms (-4%)`.

---

## 5. Locked Final Evaluation: Champion (`c-7261891776fd`) vs. Stock Baseline

Archived Champion bundle: [`champions/qwen4_35b_b300_c7261891776fd/forward.py`](../champions/qwen4_35b_b300_c7261891776fd/forward.py) (56 KB, 100% atomic `replace_at_commit`).

### 5.1 Real MaaS Cohort Reproducibility (4 Independent Hot-Reloads on Slow 1×B300)
| Run | Baseline Decode (`ms`) | Champion Decode (`ms`) | Pure-GPU Speedup | Max CV | Drift | Cold / Cached Top-1 | Cold / Cached Cosine | KV Gate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Campaign | `5.5332` | `4.5800` | **`1.2081×`** | `1.62%` | `0.94%` | `1.00 / 1.00` | `0.9818 / 0.9741` | ✅ PASS |
| Locked #1 | `5.5799` | `4.6243` | **`1.2066×`** | `1.42%` | `1.72%` | `1.00 / 1.00` | `0.9742 / 0.9682` | ✅ PASS |
| Locked #2 | `5.5599` | `4.6035` | **`1.2078×`** | `1.76%` | `2.68%` | `1.00 / 1.00` | `0.9834 / 0.9679` | ✅ PASS |
| Locked #3 | `5.5268` | `4.5876` | **`1.2047×`** | `1.01%` | `1.07%` | `1.00 / 1.00` | `0.9869 / 0.9729` | ✅ PASS |
| **Mean ± Std** | **`5.5500`** | **`4.5989`** | **`1.2068× ± 0.0015×`** | — | — | **100.0% (32/32)** | **`0.9816 / 0.9708`** | ✅ **4/4 PASS** |

### 5.2 Multi-Concurrency Head-to-Head Sweep (`B=1..48`, `L=1024..16384`, 40 Layers, 1×B300)
From [locked_final_evaluation.json](../results/qwen4_35b_b300/locked_final_evaluation.json) (`max_new_tokens=32`, 5 reps):

| Batch (`B`) | Context (`L`) | Stock Decode (`ms`) | Champion Decode (`ms`) | Pure-GPU Speedup |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `1,024` | `3.891` | `3.537` | **`1.1000×`** |
| `2` | `1,024` | `4.215` | `3.552` | **`1.1868×`** |
| `4` | `1,024` | `4.432` | `3.601` | **`1.2308×`** |
| `8` | `1,024` | `4.819` | `3.934` | **`1.2250×`** |
| **`16`** | **`1,024`** | **`5.721`** | **`4.594`** | **`1.2454×`** |
| **`16`** | **`16,384`** | **`5.474`** | **`4.397`** | **`1.2450×`** |
| `24` | `1,024` | `6.548` | `5.565` | **`1.1766×`** |
| `32` | `1,024` | `7.445` | `6.533` | **`1.1396×`** |
| `48` | `1,024` | `8.314` | `7.418` | **`1.1207×`** |

### 5.3 End-to-End 256-Token Wall-Clock Serving Throughput ([locked_e2e_256tok_evaluation.json](../results/qwen4_35b_b300/locked_e2e_256tok_evaluation.json))
| Batch (`B`) | Pure-GPU Decode Step | GPU Step Speedup | Stock E2E Output TPS | Champion E2E Output TPS | **E2E Wall-Clock TPS Speedup** | Per-User Decode TPS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `3.837 → 3.449 ms` | `1.1124×` | `220.9 tok/s` | `235.4 tok/s` | **`1.0659×`** | `220.9 → 235.4 tok/s` |
| `8` | `5.157 → 4.311 ms` | `1.1962×` | `1,230.0 tok/s` | `1,381.7 tok/s` | **`1.1234×`** | `153.8 → 172.7 tok/s` |
| `16` | `6.399 → 5.319 ms` | `1.2028×` | `2,061.7 tok/s` | `2,351.9 tok/s` | **`1.1408×`** | `128.9 → 147.0 tok/s` |

### 5.4 CUPTI Kernel-Level Transformation ([champion_cupti_comparison.json](../results/qwen4_35b_b300/champion_cupti_comparison.json))
- Pure-CUDA kernel sum across 16 decode steps dropped **`136.015 ms → 124.283 ms`** (`1.0944×` raw kernel time), while Blackwell PDL overlap + ~120 eliminated kernel launches per step lifted end-to-end CUDA-graph decode speedup to **`1.2081×`**.
- Stock `#4` hotspot `sglang::hc_combine_kernel<4, 2048>` (`10.658 ms`, `1,360` calls) and `cublasLt::splitKreduce_kernel` + `nvjet_sm103` small-M GEMMs (`~18.7 ms`) were **completely eliminated from Top-12**, replaced by custom PDL-chained Triton kernels (`_gdn_decode_high_occ_pdl_kernel`, `_hc_gate_splitk_kernel`, `_fast_silu_and_mul_pdl_kernel`, `_moe_finalize_shared_hc_combine_norm_kernel`) and tuned Blackwell SM100 WarpSplitK/SplitK CUTLASS GEMMs.

---

## 6. M3 Verification: Two-Tier Throughput & Pre-Registered Blind Cost Model

### 6.1 Two-Tier (`Fast+Slow`) vs. Slow-Only (`B1`) vs. Cold-Restart Throughput
| Evaluation Architecture | Reload / Startup Cost | Median Full Eval Time | Time for 37 Evals (Our Campaign) | Compression vs. Cold Start |
| :--- | :---: | :---: | :---: | :---: |
| Stock Cold Restart (No Resident Engine) | `555.70s` | `~571.0s` | `352.1 GPU-min` (5.87 hrs) | `1.0×` |
| B1: Single Slow Tier Only (40L Resident) | `4.83s` (`11.71s` w/ JIT) | `35.64s` | `22.0 GPU-min` | `16.0×` |
| **OpenCompiler Two-Tier (`1×Fast 12L + 1×Slow 40L`)** | **`2.39s` Fast / `4.83s` Slow** | **`18.06s` Fast / `35.64s` Slow** | **`18.1 GPU-min` (67 jobs incl. 30 CUPTI!)** | **`19.4×` (up to `30.8×` per Fast eval)** |

### 6.2 Pre-Registered Blind Cost Model Validation
1. **Zero-Shot Analytical Model** (`SHA-256: 93afc38c...`, [cost_model_zeroshot_blind.json](../results/qwen4_35b_b300/cost_model_zeroshot_blind.json)): Achieved `86.67%` (13/15) pairwise ranking accuracy on `B ∈ {1, 8, 32} × L ∈ {1024, 16384}`, with `51.5%` median `|RelErr|` — cleanly diagnosing two physical properties of `Qwen4-35B-A3B` on B300: (a) a ~`3.75 ms` fixed per-step CUDA-graph floor across 40 layers of mHC + PLE + GDN + Sparse Indexer, and (b) HiSparse `O(top-k)` constant KV bandwidth independent of `L` (`7.47 ms` at `L=1k` vs `7.22 ms` at `L=16k`).
2. **Calibrated Physical Cost Model — Pre-Registered Blind Score on 6 Unseen Held-Out Points** (`SHA-256: e983cb3c...`, [cost_model_calibrated_blind.json](../results/qwen4_35b_b300/cost_model_calibrated_blind.json)):
   - Fitted strictly on `B ∈ {1, 8, 32}` (`t_floor = 3.7489 ms`, `c_batch = 0.1143 ms/req`, `O(top-k)` sparse KV), frozen with SHA-256 **before** measuring the 6 unseen held-out points:
   - **Median `|RelErr|`: `4.293%`** (≤ 5.0% gate ✅)
   - **Mean `|RelErr|`: `4.558%`**
   - **Pairwise Ranking Accuracy: `100.0%` (15/15)** (≥ 90% gate ✅)

| Unseen Held-Out Operating Point | Pre-Registered Blind Prediction (`ms`) | Measured Real B300 (`ms`) | Relative Error |
| :--- | :---: | :---: | :---: |
| `B=2,  L=1024` | `3.9713` | `4.2155` | `-5.79%` |
| `B=4,  L=1024` | `4.1940` | `4.4322` | `-5.37%` |
| `B=16, L=1024` | `5.5374` | `5.7212` | **`-3.21%`** |
| `B=16, L=16384` | `5.5374` | `5.4745` | **`+1.15%`** |
| `B=24, L=1024` | `6.4383` | `6.5482` | **`-1.68%`** |
| `B=48, L=1024` | `9.1567` | `8.3136` | `+10.14%` |

---

## 7. OpenCompiler v2 Architecture Upgrades & Live B300 Verification

Forensic telemetry from our extended 3-hour run (`56` Fast evals, `29` Slow evals, `92` CUPTI profiles, `76` Gemini Neon rounds) plus architectural cross-study with `InferenceMeta` revealed five fundamental bottlenecks — all addressed and live-verified on our two resident B300 SM103 pods ([v2_live_verification.json](../results/qwen4_35b_b300/v2_live_verification.json)):

| OpenCompiler v2 Upgrade | Implementation | Live B300 SM103 Verification Result |
| :--- | :--- | :--- |
| **Frontier-Sweep Critical-Path CUPTI** | `cupti_critical_path.py` + `plugin.py` | `invariant_err = 0.0 µs` (`crit 38.155ms + gap 147.113ms == span 185.268ms`), exposes `hidden_pct` & `gap_before_ms` per kernel (`overlap_saved = 8.315ms`) |
| **Slow CUPTI Context Isolation** | `worker_server.py` (`CUPTI_ISOLATION_POLICY`) | Blocks `profile_cupti` on Slow Tier by default, keeping Slow's CUDA context 100% uncontaminated for pure timing |
| **1s Isolated Kernel Micro-Bench + Lock-Free GPFS CAS JIT + `ptxas` 0-Spill Audit** | `kernel_bench.py`, `jit_cas.py`, `scratch_arena.py` | Real `sm_103a` BF16 CUDA kernel: cold `nvcc` + `ptxas` 0-spill + `nm -D` 0-`STB_GNU_UNIQUE` = `56.2s` → **GPFS CAS hit = `0.51s` (110× faster)**, `cos = 1.0`, `max_diff = 0.0`, `7.47×` vs PyTorch eager |
| **Fast Tier Layer-11 Hidden-State Gate** | `plugin.py`, `verifier.py`, `worker_server.py` | Cold hidden `min_cosine = 0.9974`, Cached hidden `min_cosine = 0.9983` (10× sharper than truncated-layer `lm_head` logits) |
| **0-Host-Node CUDA Graph Topology Audit** | `graph_audit.py` + `shadow_graph.py` (`keep_graph=True`) | Inspects captured `cudaGraph_t` handles via `libcudart` and enforces `host_nodes == 0` |
| **Slow Multi-Step `bs=8` Decode CUDA Graph Gate** | `sglang_backend.py` + `verifier.py` | **Caught a silent decode-only `NaN` bug** in `c-d7992b3181cd` (`1.556×` fake speedup that passed v1 `max_new_tokens=1` prefill at `top1=1.0`, yet hit `all_finite=False, step1_top1=0.0, matched=8/64` on `m≤8` decode!), while certifying `c-7261891776fd` (`1.2081×`, `all_finite=True`, `step1_top1=87.5%`, `cos=0.968`, `40/64` autoregressive match) |
| **Dict-Item Patches + Baseline Anchor Guard + Transient OAuth Jittered Retry + Orphan Recovery + Rich Leaderboard** | `patches.py`, `queue_transport.py`, `agy_session.py`, `orchestrator.py`, `board.py`, `tools.py` | 13/13 unit tests green; preserves `conversation_id` across `oauth2 502/EOF` glitches; auto-recovers crashed `running/` jobs on restart |



---

## 8. Addendum: v2 → v3.1 (`gen-11` → `gen-16`) System Evolution & `1.4245×` Locked Champion

Following the initial M1–M3 reproduction (`v1-paper-repro` git tag, `c-7261891776fd` at `1.2081×` / `CV 1.59%`), we systematically eliminated the engine's measurement variance, compilation bottlenecks, and blind spots while preserving 100% model-agnostic Bitter-Lesson purity:

### 8.1 Empirical System Upgrades (All Verified Live on B300 SM103)
1. **Variance Elimination (`gen-13`, [`v2_gen13_low_variance_proof.json`](../results/qwen4_35b_b300/v2_gen13_low_variance_proof.json))**: Diagnosed `1.4%–1.9%` Slow CV as BF16 MoE autoregressive token divergence (`±174 µs` expert-count swing) + CPU metadata bubbles. GPU-only real-traffic Token Lock on timed arms (always OFF for verification) + class-level pure `FullCudaGraphBackend.replay()` CUDA event bracketing + 10% trimmed mean dropped Slow noop CV **27×** from `1.402% → 0.052%` (`drift: 1.765% → 0.011%`), later reaching **`0.0456%`** on `gen-16`.
2. **Throughput & Crash Isolation (`gen-12` / `gen-14`, [`v2_gen14_throughput_proof.json`](../results/qwen4_35b_b300/v2_gen14_throughput_proof.json))**: Subprocess-isolated `bench_kernel` eliminated all Fast SGLang crash restarts (`4 → 0`). Decoupling 4-way parallel CPU `nvcc` builds via `_YieldableGpuLock` + C-ABI `compile_cuda_raw` (`3.3s` vs `45s` `load_inline`) + fail-fast boot-calibrated verification cut Fast queue median wait from **`114.9s → 0.13s`** (**880×**).
3. **Pure-Instrument v3 (`gen-15`, [`v3_gen15_instruments_proof.json`](../results/qwen4_35b_b300/v3_gen15_instruments_proof.json))**:
   - **Prefill Non-Regression Guard (`>=0.95×` on Slow) + Champion Multi-BS Snapshot (`B∈{1,8,16,32}`)**: Blocked `6/10` early Slow submissions with `-9%..-11%` Prefill regressions, driving agents to `0/18` subsequent Prefill regressions and `1.0075×` Prefill speedups.
   - **Zero-Privilege Hardware Microscope**: Warm/Cold-L2 ratio, auto `est_min_out_gbps` / `cand_hbm_gbps`, `ptxas` SM occupancy & register/SMEM limiter, and `cuobjdump --dump-sass` mix with zero `ncu` privileges.
   - **Contrastive Critical-Path CUPTI Diff**: Frontier-Sweep (`inv_err=0.0ms`) automatic `Δcritical_ms` Top-wins & Top-regressions vs Slow Champion/Baseline.
4. **v3.1 Clean & General Slimming (`gen-16`, [`v31_gen16_slim_proof.json`](../results/qwen4_35b_b300/v31_gen16_slim_proof.json))**: Archived `cost_model/` under git tag `v1-paper-repro`, removed dead `mcp_server.py`, redundant HTTP proxy layer, and one-off probe scripts (`-1,245` lines across `src + scripts`), unified `jit_cas.py` CAS compilation pipeline, decomposed `execute_job()`, and eliminated all hardcoded personal paths, GPU architectures, and model names.

### 8.2 Locked v3 Champion `c-9ea51a0dd8a0` ([`v3_champion_locked_eval.json`](../results/qwen4_35b_b300/v3_champion_locked_eval.json))
- **Archived Bundle**: [`champions/qwen4_35b_b300_c9ea51a0dd8a0/`](../champions/qwen4_35b_b300_c9ea51a0dd8a0/) (`21` modular CUDA/Python files)
- **2× Independent Locked Slow Reproducibility (`gen-15`)**:
  - Run 1: **`1.4234×`** (`3.800 ms/step`, `CV = 0.145%`, `drift = 0.055%`, `Prefill = 0.9913×`, `B1 = 1.5360×`, `B16 = 1.3522×`, `B32 = 1.1652×`)
  - Run 2: **`1.4255×`** (`3.795 ms/step`, `CV = 0.124%`, `drift = 0.060%`, `Prefill = 0.9789×`, `B1 = 1.5359×`, `B8 = 1.5168×`, `B16 = 1.3490×`, `B32 = 1.1574×`)
  - **Locked Mean**: **`1.4245×`** (`3.7975 ms/step`, `+17.9%` over v1 champion `1.2081×`)
- **Post-Slimming `gen-16` Live B300 Verification**: Passed all 3 checks (`Fast C-ABI microscope OK`, `Slow noop CV = 0.0456% / drift = 0.0059%`, `Slow champion warm replay OK, CV = 0.059% / drift = 0.065% / Prefill = 0.9671× / 100% Cold+Cached+Step1 top-1`).


---

## 9. Addendum: v3.2 Configurable `joint` Objective Breakthrough (`c-6f155097cbc6`)

To eliminate single-point `B=8` Decode specialization exposed by our Dec-14 held-out blind audit (`c-9ea51a0dd8a0`: `1.335×` Decode GeoMean, but `B=32` only `1.16×` and cold 64-req E2E only `1.030×`), **v3.2** added config-driven objectives (`decode` single/multi-BS, `prefill`, `joint = Prefill^w × Decode^(1-w)`), phase/BS-aware Contrastive CUPTI (`phase='prefill'|'decode'`, `batch_size`), single-GPU mode, and the built-in `opencompiler.eval.audit` CLI.

In a **3-hour (`180`-min) 4× Gemini Neon `joint` campaign** (`w = 0.30, batch_sizes = [1, 8, 32]`, warm-started from `c-9ea51a0dd8a0` at `joint = 1.2775×`), agents ran **354 real B300 GPU jobs** (`314 Fast + 40 Slow`, `70` published candidates, `443` `0-spill` CAS `.so` binaries) and produced **`c-6f155097cbc6`** ([`champions/qwen4_35b_b300_c6f155097cbc6/`](../champions/qwen4_35b_b300_c6f155097cbc6/)):

| Metric (100% Unseen Dec-14 Variable-Length Held-Out Audit) | v3 Single-Point `B=8` (`c-9ea51a0dd8a0`) | **v3.2 `joint` (`c-6f155097cbc6`)** | Gain |
| :--- | :---: | :---: | :---: |
| **Slow `joint_score`** ($P^{0.3} \cdot D^{0.7}$) | `1.2775×` | **`1.4721×`** (`CV = 0.092%`) | **`+15.2%`** |
| **Unseen Cold Prefill GeoMean (`B=1..64 × L=1k..4k`)** | `~1.00×` | **`1.3207×`** (`1.200×–1.399×`) | **`+32.1%`** |
| **Unseen Pure Decode GeoMean (`B=1..64 × L=1k..4k`)** | `1.3351×` | **`1.4361×`** (`B32: 1.160× → 1.422×`) | **`+7.6%`** (`B32 +22.5%`) |
| **Unseen Cold E2E Output TPS GeoMean (`B=1..64`)** | `1.0988×` | **`1.3777×`** (all 7 cells `1.329×–1.413×`) | **`+25.4%`** |
| **Unseen 64-req VarLen Steady E2E (`463,766` cold input tok)** | `1.030×` (`943 tok/s`) | **`1.239×`** (`1,147.4 tok/s`, PF `1.300×`) | **`+20.3%`** |
| **Unseen 16-req Cold & Cached KV Top-1 Agreement** | `100%` / `100%` | **`100%` (16/16) / `100%` (16/16)** (`passed=True`) | Lossless |
