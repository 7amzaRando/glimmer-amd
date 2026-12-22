# glimmer-amd performance roadmap (rounds 3-6)

Target: Muse Glimmer 1.5 30B IQ3_M, RX 7600 XT 16GB, Vulkan, 128K, zero offload.
Measured: tg128 19.38, pp512 ~388, depth32k tg64 17.97 combo, tg@131072
16.05, server 256K fits (13,248MB server, ~15.1GB total), decode 17.36. Plain-decode ceiling ~24 tok/s
(288 GB/s / 11.93 GiB). Rounds 2/3 benched: all knobs dead (KQ/STDQ rows neutral-worse, FA block
cols identical, matmul tiles pp 292/160, MMVQ large WG tg 17.13, FA scalar/
wg256/shmem dead) except FA_WG_SIZE=64 depth 15.88 vs 15.76 (+0.8% single
run, unconfirmed, NOT flipped - needs clean confirm, browser closed). Rule: env-gated A/B first, flip default only on a
repeat win beyond noise (tg ±0.1, pp ±1%); kill = revert knob, note result here.

Bench shorthand: `B` = `.\llama-bench.exe -m <IQ3_M.gguf> -ngl 99 -fa 1 -p 512 -n 128`;
depth: `B -p 0 -d 131072 -r 1 --progress -ctk q4_1 -ctv q4_1` (slow, ~6min prefill).

## Round 3 - benched, all dead except FA_WG_SIZE=64 unconfirmed (see header)

| Knob | Hypothesis | Where | Bench | Keep if |
|---|---|---|---|---|
| `GGML_VK_MMVQ_LARGE_WG=1` | AMD always uses subgroup-sized (64) mat-vec workgroups; NVIDIA/Intel use large (subgroup*4, hybrid reduction) for m<=8192. Most Glimmer mat-vecs qualify; output (202K) does not. | ggml-vulkan.cpp dmmv heuristic x2 (~7286, ~7386) | `B` | tg +>0.1 repeat |
| `GGML_VK_FA_WG_SIZE=64\|128\|256` | Scalar FA decode wg = subgroup32*4=128 fixed; occupancy/latency tradeoff at depth unknown. Guarded: subgroup multiple, <= block_cols*d_split*row_split. | get_fa_tuning_params_scalar ~1438 | depth | tg@depth +>0.1 |
| `GGML_VK_FA_SHMEM_STAGING=1` | K/V shmem staging is NVIDIA-only by default; RDNA3 LDS may hide q4_1 KV dequant latency at depth. Shmem-support guarded. | same ~1448 | depth | tg@depth +>0.1, no pp loss |
| `GGML_VK_FA_FORCE_SCALAR=1` | Prefill FA uses coopmat1; with q4_1 KV the dequant staging may make scalar (wave32/row_split path) faster on RDNA3 proprietary driver. | get_fa_tuning_params ~1595 | `B` (pp) + pp@depth | pp +>1% |

## Round 4 - benched, TPB16 + D_SPLIT4 + FA WG64 flipped RDNA defaults

Results: TPB16 tg 19.38 vs 18.87 (TPB4 13.28, TPB32 18.86 dead);
D_SPLIT4 depth32k 17.69/17.70 vs 17.63, combo 17.97; FA WG64 depth131072
16.05 vs 15.88 confirmed. All flipped. Browser-off baseline depth32k
17.63 vs 16.74 browser-on: close browser for confirms.

1. **IQ3_S TPB variant**: `mul_mat_vec_iq3_s.comp:12` TPB=8 (NUM_COLS<=4).
   Add TPB as specialization constant or second shader build (TPB=4/16),
   pipeline selection like DMMV_WG_SIZE variants. Hypothesis: rows=1 win says
   less work per workgroup helps; TPB=16 halves blocks/wg, TPB=4 doubles
   invocations per block. Effort: medium (vulkan-shaders-gen + pipeline array).
   Bench `B`; keep tg +>0.15. Risk: shader compile time, register spills.
   DONE via specialization constant_id 4 (GGML_VK_IQ3_TPB=4|8|16|32), no
   second shader build needed; unit loop = upstream assignment at TPB 8/16.
2. **FA decode d_split / row_split knobs**: scalar tuning ~1345-1370 fixed
   d_split=min(subgroup,8,D_lsb/4), row_split=1 for n_rows<4. Env knobs with
   shmem guard, same pattern as FA_WG_SIZE. Bench depth. Effort: low.
   Depends on round 2/3 FA results to know if FA is even the bottleneck.
   DONE: GGML_VK_FA_D_SPLIT / GGML_VK_FA_ROW_SPLIT, guarded; row_split>1
   prefill-only (decode block_rows=1).
3. **Prefill dequant path**: check whether pp512 matmuls dequantize IQ3 to
   f16 tiles per ubatch (coopmat) or use dequant-matmul; profile first
   (GGML_VK_PERF_LOGGER on card). Only then tile/dequant fusion work.
   Effort: high, evidence-gated.

## Round 5 - K-quant rows / q6 MMVQ knobs implemented, awaiting bench

Q4_K/Q6_K shaders hardcode 16 threads/superblock; TPB variant not clean.
Knobs: GGML_VK_Q6K_ROWS / GGML_VK_Q4K_ROWS=1|2|4 (default rm_kq=2),
GGML_VK_MMVQ_Q6=1 (int8 q6_k head, small numeric change - sanity check).
Prefill: no code; bench upstream GGML_VK_FORCE_STREAM_K=1 (MMQ tile dead
round 2, GLU ~24ms/1.3s negligible). Bench commands in README-FORK.md
round 5 section. Fast protocol: pp512/tg128, depth32k tg64 --no-warmup.

## Round 5b - system / latency (opencode feel, not bench tok/s)

1. **KV precision sweep** (no code): `-ctk/-ctv q4_0` vs q4_1 vs q8_0 global,
   SWA q8_0 vs q4_1. Speed: depth bench each; quality: perplexity or fixed
   prompt set. q4_0 KV = less bandwidth at depth, more quant error.
   Keep only if tg@depth +>2% and quality check clean.
2. **Prompt-cache / prefix latency**: server defaults already cache_prompt on,
   cache-ram 8192, checkpoints 32. A/B `--cache-reuse 256`, `-b/-ub` for
   8-32K opencode prefixes; measure time-to-first-token on repeated prefix,
   not pp512. Effort: low (flags + measurement script).
3. **Sampler/logits**: top-k pipelines upstream; verify no full-logits D2H in
   server path at temp 1.0/top-k 64 (profile). Only act on evidence.

## Round 6 - speculation (the >24 tok/s jump)

1. **Draft-tree server wiring**: plumbing done (tree_parent/mask/KV prune,
   host greedy-match test). Remaining: candidate rows in speculative loop
   (docs/spec-tree-design.md:25,79), acceptance accounting vs prompt.tokens/
   rollback/checkpoints, on-model greedy token-match gate. Needs a candidate
   source: draft-simple with a small same-vocab model, or DFlash2 rows.
   Effort: high. Expected: only pays with a drafter.
2. **IQ2_M + DFlash drafter scenario** (deferred by user, VRAM): IQ2_M 9.17GiB
   + drafter Q4_0 1.46GiB + hybrid KV fits with browser; plain ceiling rises
   to ~31, speculation on top. Cost: quant quality cliff + 1.57GB download +
   IQ2_M download 9.85GB. Revisit only if rounds 3-5 plateau <21 tok/s.
3. **IQ3_M + drafter, browser closed**: ~14.7GiB estimated; same download,
   no quality loss. Gate: measured linear acceptance first.

## Upstreaming candidates (in order)

1. Hybrid SWA KV types - general, safe, defaults unchanged.
2. RDNA3/4 IQ rows=1 - needs second AMD card data point before proposing.
3. FA/MMVQ knobs that win - propose as tuning-table entries, not env vars.
4. Draft-tree - only after server wiring + on-model correctness gate.
No upstream PRs without user go-ahead (fork AGENTS.md rules).
