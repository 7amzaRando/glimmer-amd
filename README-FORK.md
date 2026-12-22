# glimmer-amd-fork (phase 2b core)

Cherry-pick fork of upstream `ggml-org/llama.cpp` for Muse Glimmer 1.5 30B on
RX 7600 XT 16GB (RDNA3, Windows, Vulkan), 128K context, zero RAM offload.
Base commit: `5e6424ef90123734b8e31f952c86c5ff0b709900` (2026-12-21).
Ideas adapted from ApatheticMioz/glimmer-turbo-win (MIT). CUDA kernels NOT ported:
their Q4_U path only accelerates Meta's INT4 checkpoint (~18.6 GiB total at 128K),
which does not fit 16GB. This fork targets IQ3_M / IQ2_M+drafter instead.

## Gap analysis (grep evidence at base commit)

Already upstream, no work needed:
- Muse Glimmer architecture (`src/models/muse-glimmer.cpp`, parser `common/parsers/muse.cpp`)
- DFlash + DFlash2 speculative (`COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2`, `--spec-type draft-dflash2`)
- SWA KV cache, window-sized allocation (`src/llama-kv-cache-iswa.cpp`, `--swa-full` to disable)
- Vulkan top-k pipelines (`pipeline_top_k_mask_*`, `pipeline_top_k_rows` in ggml-vulkan.cpp)
- enable_thinking plumbing in chat templates

Missing upstream, implemented in this fork:
1. **Hybrid KV precision** — `--cache-type-k-swa TYPE` / `--cache-type-v-swa TYPE`
   (short: `-ctkswa` / `-ctvswa`, env `LLAMA_ARG_CACHE_TYPE_K_SWA/V_SWA`).
   SWA layers (39/52, window 2048) can use a different KV type than global layers
   (13/52). Default inherits `--cache-type-k/-v`, so stock behavior is unchanged.
   Recommended: global q4_1 + SWA q8_0 (glimmer-turbo's validated combo; their KLD
   data showed dropping SWA precision is the one consistent quality hit).
2. **No-think parser fix** — when the template ends the prompt with
   `<|start|>assistant to=user<|message|>` (enable_thinking=false), that header is
   reported as the generation prompt instead of re-adding a thinking channel.

3. **Draft-tree (phase 2a+2b core)** — `common/spec-tree.{h,cpp}` builder /
   ancestor mask / acceptance walks, plus plumbing: `tree_parent` through
   batch_ext -> allocr (validated: one root, parent<child, same seq,
   pos=parent+1) -> ubatch (remapped, tree must fit one ubatch) -> KV cells
   (`ext.tree_node`) -> ancestor visibility in `set_input_attn_mask` (SWA by
   position difference; pre-root cells use normal causal rules) and in the
   no-cache graph mask. KV commit: `llama_memory_seq_tree_prune()` removes
   non-accepted-path tree cells (delegated through iswa). Transport through
   common_batch and server_batch is in place. Flag `--spec-draft-tree-n`
   (default 0 = off).
   **Not yet enabled in server**: construction/acceptance wiring in the
   speculative loop is still pending (draft candidate rows + prompt/rollback
   accounting); server warns and uses linear drafts if the flag is set.
   Correctness gate: greedy tree == greedy linear. Host-side simulation test
   passes (`tests/test-spec-tree.cpp`); on-model gate still required before
   enabling. Design: `docs/spec-tree-design.md`.

Deferred, with reasons:
- **Server tree wiring**: see above. Also DFlash deferred by user until more
  optimization (VRAM 14,412MB used, ~1.6GB headroom, browser open).
- **Spec-busy gating / concurrency plumbing**: multi-stream only; irrelevant single-stream.
- **In-graph top-k gating**: upstream Vulkan already has top-k pipelines; the fork's
  gain was avoiding logits D2H at N>=64 streams. Minor single-stream.
- **Sparse S1 / mask-free attention**: CUDA kernels; benefits >=262K/concurrency.

## VRAM budgets (128K, incl. ~2GB desktop/browser)

Muse Glimmer KV: 13 global layers grow with context; 39 SWA layers capped at
2048+ubatch cells. Global KV at 131072: f16 1.63 GiB, q8_0 0.86, q4_1 0.61.
SWA KV: ~0.10 GiB f16, ~0.05 q8_0.

Option A — IQ3_M, no drafter, hybrid KV:
  weights 11.94 + KV (q4_1 global 0.61 + q8_0 SWA 0.05) + buffers ~0.6 + desktop 2.0
  = ~15.2 GiB. Fits with browser open.
  MEASURED (build 4ff7d9c, RX 7600 XT): tg128 17.57 tok/s, pp512 384.40;
  depth 131072 q4_1 KV tg 15.04, pp 132.72; server 128K hybrid KV chat
  decode 16.8, prefill 149; VRAM 14,412MB with browser open.
  LM Studio baseline ~7 tok/s (its config was the bottleneck).

Option B — IQ2_M + DFlash drafter (Q4_0, 1.46 GiB):
  weights 9.17 + drafter 1.46 + KV q8_0 ~0.91 + buffers ~0.6 + desktop 2.0
  = ~14.1 GiB. Fits comfortably. Quality cliff vs IQ3_M; speculation speed TBD on card.

Option C — IQ3_M + drafter: ~16.7 GiB with browser. Only with browser closed
  and hybrid KV (~14.7 GiB). Try after A/B measured.

## Windows build (VS2022 + Vulkan SDK)

Prereqs: Visual Studio 2022 Build Tools (C++ workload), Vulkan SDK, CMake, Git.
In "x64 Native Tools Command Prompt" or PowerShell with VS env:

```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release `
  -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF
cmake --build build --config Release -j --target llama-server llama-bench
```

Binaries: `build\bin\Release\llama-server.exe`, `llama-bench.exe`.

## Launch commands

Option A (IQ3_M, hybrid KV, 128K):
```powershell
.\build\bin\Release\llama-server.exe -m Muse-Glimmer-1.5-30B-Unbound-IQ3_M.gguf `
  --alias muse-glimmer --jinja -ngl 99 -fa on -c 131072 -np 1 `
  -ctk q4_1 -ctv q4_1 -ctkswa q8_0 -ctvswa q8_0 `
  --temp 1.0 --top-p 0.95 --top-k 64 --host 127.0.0.1 --port 8080
```

Option B (IQ2_M + DFlash drafter; adjust drafter filename to what you download):
```powershell
.\build\bin\Release\llama-server.exe -m Muse-Glimmer-1.5-30B-Unbound-IQ2_M.gguf `
  -md dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf --spec-type draft-dflash2 `
  --alias muse-glimmer --jinja -ngl 99 -fa on -c 131072 -np 1 `
  -ctk q8_0 -ctv q8_0 `
  --temp 1.0 --top-p 0.95 --top-k 64 --host 127.0.0.1 --port 8080
```
Note: verify `--spec-type` value against `llama-server --help` on the built binary;
upstream names may differ from glimmer-turbo's.

## opencode config (opencode.json)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "llamacpp": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "llama.cpp (glimmer-amd-fork)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "muse-glimmer": {
          "name": "Muse Glimmer 1.5 30B (local fork)",
          "tool_call": true,
          "limit": { "context": 131072, "output": 16384 }
        }
      }
    }
  }
}
```

## Verification on your PC (before downloading Muse weights)

Smoke-test the build with a model you already have (e.g. groot Q4_K_M):
```powershell
.\build\bin\Release\llama-bench.exe -m <groot.gguf> -ngl 99 -fa 1 -p 512 -n 128
.\build\bin\Release\llama-server.exe -m <groot.gguf> -ngl 99 -fa on -c 131072 -np 1 -ctk q4_1 -ctv q4_1 -ctkswa q8_0 -ctvswa q8_0 --port 8080
```
Check: backend column says Vulkan; server log shows "SWA KV cache types: K=q8_0 V=q8_0";
Task Manager dedicated GPU ~expected, shared near zero. Send back pp/tg numbers.

## Verification status

CPU-only compile-check in Linux VM: see build log summary in handoff report.
NOT verified: Vulkan backend, RDNA3 kernels, Windows/MSVC build, q4_1 KV flash-attention
path on Vulkan, DFlash acceptance, actual tok/s. All require Zed's machine.


## Vulkan decode gap audit (17.57 vs ~24 tok/s bandwidth ceiling)

Ceiling: 288 GB/s / 11.93 GiB weights = ~24 tok/s if purely bandwidth-bound
and every weight byte read once per token. Measured 17.57 = 73% of ceiling.
Code-level findings (no speculative kernel rewrites without A/B evidence):
- IQ3_S mat-vec pipeline: `mul_mat_vec_iq3_s.comp`, TPB=8 invocations per
  superblock, grid LUT via shared memory (`init_iq_shmem`), 8 branchy sign
  ternaries per 8 weights, B vec4 loads repeated per row (NUM_ROWS=4 on
  RDNA3: rm_iq = 2*rm_kq = 4, ggml-vulkan.cpp pipeline creation; only GCN
  gets rm_kq=4). Subgroup forced to reported size 64
  (subgroup_size16 = max(subgroup_size,16)); RDNA3 native wave32 not tried.
- Non-matvec overhead per token: 52 layers of norms/attention/softmax,
  KV reads at depth, logits (202K vocab) + sampler, graph submit. At 17.57
  tok/s the token budget is 57ms; weights alone at full BW = 42ms.
- Env-gated A/B experiments added (defaults unchanged):
  `GGML_VK_IQ_ROWS=1|2|4|8` rows per IQ mat-vec workgroup;
  `GGML_VK_FORCE_SUBGROUP16=16|32|64` subgroup size for IQ/K-quant mat-vec
  (only if device subgroup_size_control allows). Bench each vs baseline.
- Next evidence needed: per-op timing (GGML_VK_PERF_LOGGER / profiler) on
  the 7600 XT before touching shader math.

## Prefill / agentic (opencode) settings audit

Defaults already good: prompt caching on (`cache_prompt=true`), RAM prompt
cache 8192 MiB (`--cache-ram`), 32 ctx checkpoints/slot, checkpoint spacing
8192. Repeated opencode prefixes should hit slot prompt cache; idle-slot
caching on by default. Recommendations:
- Keep `-np 1` (single slot = full 128K for one session, no KV split).
- Try `-b 4096 -ub 1024` (default 2048/512) for prefill; watch VRAM
  (compute buffers grow) and pp512/pp at depth. Revert if shared GPU > 0.
- `--cache-reuse 256` may help when opencode edits mid-prompt (KV shifting);
  off by default (n_cache_reuse=0). A/B with a real session.
- Do NOT use --swa-full (allocates full SWA KV, wastes ~1.5 GiB).
- Recommended launch = Option A command + `-b 4096 -ub 1024` after A/B.

## Verification status (updated)

Measured on Zed's PC: see Option A numbers above (build 4ff7d9c).
Phase 2b core + Vulkan env knobs: CPU compile-check + unit tests in VM only;
NOT verified on Vulkan/RDNA3/Windows until CI artifact + bench on card.

## Round 2 A/B knobs (unmeasured, defaults unchanged)

Measured round 1: GGML_VK_IQ_ROWS=1 tg128 18.88 vs 17.57 upstream default
(+7.5%, pp unchanged) - now RDNA3/4 default. rows=2 17.88, rows=8 13.80,
subgroup32 16.34, -b4096 -ub1024 no change.

New env knobs (ggml-vulkan.cpp), bench each vs 18.88/388 baseline:
- `GGML_VK_KQ_ROWS=1|2|4` (default 2): K-quant mat-vec rows/workgroup.
  IQ3_M mix decode path includes Q4_K attn_v + early ffn_down, Q5_K/Q6_K
  output (src/llama-quant.cpp attn_v/ffn_down/output rules), so rows=1 may
  repeat the IQ win on that slice. Expected: small decode gain or neutral.
- `GGML_VK_STDQ_ROWS=1|2` (default 1): std-quant rows multiplier
  (pipelines use 2*rm_stdq, Q8_0 1*rm_stdq). Only relevant if embed/output
  tensors are Q8_0-class; expected neutral-to-small.
- `GGML_VK_FA_BLOCK_COLS=32|64|128` (decode default 64): scalar flash-attn
  KV block columns, shmem-guarded. Test at depth (-d 131072, tg was 15.04
  with rows=4; re-baseline first). 32 = more parallelism, 128 = fewer,
  larger blocks. Expected: depth decode change, short-context neutral.
- `GGML_VK_MATMUL_TILE=0|1|2` (s/m/l coopmat tile, clamped): prefill tile
  force, non-coopmat2 selector. Test pp512 (388) and pp at depth (132.72).
  AMD proprietary driver large-tile caveat exists upstream
  (ggml_vulkan_coopmat_large_tile_ok); medium may win on RDNA3.

Rejected/dead ends round 2:
- IQ3_S shader TPB variant: TPB=8 compile-time in mul_mat_vec_iq3_s.comp,
  SPIR-V precompiled via vulkan-shaders-gen; variant needs new pipeline
  plumbing, defer until knobs above measured.
- Logits/sampler D2H: 202K vocab output is Q5_K/Q6_K mat-vec (covered by
  KQ_ROWS); top-k pipelines already upstream.
- Graph submit overhead: no evidence it dominates at 53ms/token; needs
  GGML_VK_PERF_LOGGER profile on card before touching.
- Draft-tree server wiring: still blocked on candidate rows (no drafter,
  user deferred DFlash) + linear acceptance accounting. Unchanged.

Round 3 knobs (env-gated, defaults unchanged; roadmap docs/perf-roadmap.md):
- `GGML_VK_MMVQ_LARGE_WG=1`: large mat-vec workgroup (subgroup*4, hybrid
  reduction) for m<=8192 on AMD; upstream AMD always subgroup-sized.
- `GGML_VK_FA_WG_SIZE=64|128|256`: scalar FA workgroup size, guarded.
- `GGML_VK_FA_SHMEM_STAGING=1`: scalar FA K/V shmem staging (was NVIDIA-only).
- `GGML_VK_FA_FORCE_SCALAR=1`: prefill FA scalar instead of coopmat1.

Round 2/3 results (RX 7600 XT, IQ3_M; kill criteria met, knobs stay env-only):
- KQ_ROWS=1: tg 18.94 neutral. STDQ_ROWS=2: tg 18.76 slightly worse.
- FA_BLOCK_COLS=32: depth tg 15.76 identical to baseline. Dead.
- MATMUL_TILE=1/0: pp512 292/160 vs ~388 default. Dead, selector was right.
- MMVQ_LARGE_WG=1: tg 17.13 vs 18.74 baseline. Dead on RDNA3.
- FA_FORCE_SCALAR=1: pp 374.60, tg 18.73. Dead.
- FA_WG_SIZE=256: depth 15.56; FA_SHMEM_STAGING=1: depth 15.60. Dead.
- FA_WG_SIZE=64: depth 15.88 vs 15.76 baseline (+0.8%, single run,
  unconfirmed; browser/YT pollution is same order). NOT flipped: needs a
  clean confirm (close browser, depth 131072, baseline vs 64 back-to-back).
  If confirmed, flip = RDNA3 scalar-FA decode default wg 64 in
  get_fa_tuning_params_scalar. Prepared, pending that run.
- Depth baseline with rows=1: 15.76 (was 15.04 rows=4 era).

Round 4 knobs (env-gated, defaults unchanged):
- `GGML_VK_IQ3_TPB=4|8|16|32`: IQ3_S mat-vec invocations/superblock via
  specialization constant_id 4 in mul_mat_vec_iq3_s.comp (0/unset = upstream
  8/16). Work-unit loop reproduces upstream assignment for TPB 8/16 exactly.
  Bench tg128; keep if +>0.15 repeat.
- `GGML_VK_FA_D_SPLIT=1|2|4|8|16`, `GGML_VK_FA_ROW_SPLIT=1|2|4|8`: scalar FA
  splits, guarded (wg divisibility, block_rows % row_split, shmem support,
  revert on failure). row_split>1 only affects prefill shapes (decode
  block_rows=1). Bench depth screening + pp512 for row_split.
- Prefill dequant audit (profile-first, no code): pp512 matmuls go through
  MMQ int path (matmul_iq3_s_q8_1, activations quantized to q8_1) when
  ggml_vk_can_use_mmq, else coopmat dequant tiles. Which dominates pp time
  is unknown; measure before fusion work:
  `$env:GGML_VK_PERF_LOGGER=1; .\llama-bench.exe -m <IQ3_M> -ngl 99 -fa 1 -p 512 -n 1 -r 1`
  and report top ops. Matmul tile forcing already proved selector-optimal.

Round 4 results (RX 7600 XT, IQ3_M, browser closed):
- IQ3_TPB=16: tg128 19.38 vs 18.87 baseline, pp512 388.85. FLIPPED RDNA
  default. TPB=4 tg 13.28 dead, TPB=32 tg 18.86 dead (16 is peak).
- FA_D_SPLIT=4: depth32k tg64 17.69/17.70 vs 17.63 baseline, combo with
  TPB16 17.97. FLIPPED RDNA default. D_SPLIT=8/16 worse.
- FA_WG_SIZE=64 confirmed depth131072 16.05 vs 15.88. FLIPPED RDNA default.
- Server 256K context fits: 13,248MB server, ~15.1GB total. Decode 17.36.
- Perf logger decode ~57ms/token: iq3_s mat-vec ~38.6ms, q6_K head
  3.95ms, q4_K ~5ms, FA 0.79ms. Prefill MMQ iq3_s ~1.0s of 1.3s.

Round 5 knobs (env-gated, defaults unchanged):
- `GGML_VK_Q6K_ROWS=1|2|4`, `GGML_VK_Q4K_ROWS=1|2|4`: per-quant K-quant
  mat-vec rows/workgroup (default = rm_kq = 2). Q4_K/Q6_K shaders hardcode
  16 threads/superblock decomposition, so a TPB variant is not clean;
  rows isolates the q6_K output head from other K-quants (KQ_ROWS moved
  all together and was neutral).
- `GGML_VK_MMVQ_Q6=1`: allow q6_k int8 MMVQ path on AMD (upstream
  Intel-only, alignment concern). NOTE: q8_1 activation quantization is a
  small numeric change, unlike scheduling knobs; check output sanity.
- Prefill: no new code. MMQ tile forcing already dead (round 2), GLU is
  ~24ms of 1.3s prefill (negligible). Bench upstream
  `GGML_VK_FORCE_STREAM_K=1` / `GGML_VK_DISABLE_STREAM_K=1` for pp512.

Round 5 bench (fast protocol, browser closed; B = llama-bench IQ3_M
-ngl 99 -fa 1):
  B -p 512 -n 128                                  # baseline tg ~19.38
  $env:GGML_VK_Q6K_ROWS=1; B -p 512 -n 128; Remove-Item Env:GGML_VK_Q6K_ROWS
  $env:GGML_VK_Q6K_ROWS=4; B -p 512 -n 128; Remove-Item Env:GGML_VK_Q6K_ROWS
  $env:GGML_VK_Q4K_ROWS=1; B -p 512 -n 128; Remove-Item Env:GGML_VK_Q4K_ROWS
  $env:GGML_VK_MMVQ_Q6=1;  B -p 512 -n 128; Remove-Item Env:GGML_VK_MMVQ_Q6
  $env:GGML_VK_FORCE_STREAM_K=1; B -p 512 -n 128; Remove-Item Env:GGML_VK_FORCE_STREAM_K
  B -p 0 -n 64 -d 32768 -r 1 --no-warmup -ctk q4_1 -ctv q4_1  # depth ~17.97
Keep: tg +>0.15 repeatable, pp +>1%. MMVQ_Q6 also needs output sanity.
