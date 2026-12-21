# glimmer-amd-fork (phase 2a)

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

3. **Draft-tree foundation (phase 2a)** — `common/spec-tree.{h,cpp}`: tree
   structure, best-first builder from DFlash2 candidate rows, ancestor
   visibility mask, greedy + rejection acceptance walks (unit-tested,
   `tests/test-spec-tree.cpp`). Flag `--spec-draft-tree-n` (default 0 = off).
   **Not yet wired into verification**: no tree batch reaches the target model;
   server warns and uses linear drafts if the flag is set. Design + remaining
   plumbing (tree_parent through batch/ubatch/mask/KV commit):
   `docs/spec-tree-design.md`.

Deferred, with reasons:
- **Draft-tree verification plumbing (phase 2b)**: upstream batch/KV/graph have
  no tree-mask support; needs tree_parent field, ancestor mask in
  set_input_attn_mask, and KV commit of the accepted path only. Biggest
  remaining decode lever; correctness gate is greedy tree output token-matching
  greedy linear output.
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
  = ~15.2 GiB. Fits with browser open. Est. decode 14-17 tok/s plain.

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
