# glimmer-amd

A cherry-pick fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) tuned for one job: running **Muse Glimmer 1.5 30B** locally for agentic coding on an **AMD RX 7600 XT 16GB** (RDNA3, Windows, Vulkan) at **128K context with zero RAM offloading**.

Base commit: `5e6424ef` (2026-12-21). Ideas adapted from [ApatheticMioz/glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win) (MIT); its CUDA Q4_U path only accelerates Meta's INT4 checkpoint (~18.6 GiB at 128K), which does not fit 16GB, so this fork targets the IQ3_M GGUF instead.

## Measured on the target card

Muse Glimmer 1.5 30B Unbound IQ3_M (11.93 GiB, 3.66 bpw), `-ngl 99 -fa 1`:

| Test | Result |
| --- | ---: |
| Decode tg128 (short context) | **18.88 tok/s** (IQ rows=1; upstream default 17.57) |
| Prefill pp512 | **384.40 tok/s** |
| Decode tg128 @ depth 131072 (q4_1 KV) | **15.04 tok/s** |
| Prefill pp512 @ depth 131072 | **132.72 tok/s** |
| Server chat, 128K hybrid KV | **16.8 tok/s decode, 149 tok/s prefill** |
| VRAM, 128K server + browser open | **14,412 MB** |

LM Studio baseline on the same machine/model: ~7 tok/s. Deep context costs little because 39 of 52 layers are sliding-window (2048) and only 13 grow with context.

## What this fork adds

Upstream already had the Muse architecture/parser, DFlash2 speculative decoding, window-sized SWA KV cache, and Vulkan top-k. This fork adds:

1. **Hybrid KV precision** — `--cache-type-k-swa` / `--cache-type-v-swa` (`-ctkswa` / `-ctvswa`). Global layers q4_1 + sliding-window layers q8_0 is what makes 128K + browser fit in 16GB. Defaults inherit the global types, so stock behavior is unchanged.
2. **No-think parser fix** — `enable_thinking=false` generation prompt is reported correctly instead of re-adding a thinking channel.
3. **Draft-tree speculation (phase 2a+2b core)** — tree builder, ancestor attention mask, acceptance walks, `tree_parent` plumbing through batch/ubatch/KV, and KV prune of non-accepted branches, behind `--spec-draft-tree-n` (default off). Host-side greedy token-match simulation passes; server wiring is pending candidate-row sources and the on-model correctness gate. Design: `docs/spec-tree-design.md`.
4. **Vulkan A/B knobs** (defaults unchanged) — RDNA3/4 IQ mat-vec defaults to 1 row/workgroup (measured +7.5% decode on RX 7600 XT: 18.88 vs 17.57 tok/s; rows=8 was 13.80, subgroup32 also worse). Overrides: `GGML_VK_IQ_ROWS=1|2|4|8`, `GGML_VK_FORCE_SUBGROUP16=16|32|64`.
5. **Self-contained Windows Vulkan CI** — GitHub Actions builds `llama-server` + `llama-bench` (no OpenSSL dependency); download the `glimmer-amd-windows-vulkan-x64` artifact from the latest successful run, extract twice.

Deferred: DFlash drafter (VRAM headroom), server tree wiring, multi-stream/concurrency work, sparse-attention CUDA kernels. Details and audit notes: `README-FORK.md`.

## Run it

```powershell
.\llama-server.exe -m Muse-Glimmer-1.5-30B-Unbound-IQ3_M.gguf `
  --alias muse-glimmer --jinja -ngl 99 -fa on -c 131072 -np 1 `
  -ctk q4_1 -ctv q4_1 -ctkswa q8_0 -ctvswa q8_0 `
  --temp 1.0 --top-p 0.95 --top-k 64 --host 127.0.0.1 --port 8080
```

opencode provider (`opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "llamacpp": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "llama.cpp (glimmer-amd)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "muse-glimmer": {
          "name": "Muse Glimmer 1.5 30B IQ3_M",
          "tool_call": true,
          "limit": { "context": 131072, "output": 16384 }
        }
      }
    }
  }
}
```

## Build it yourself (Windows)

```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release `
  -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build --config Release -j --target llama-server llama-bench
```

Requires VS2022 C++ Build Tools and the Vulkan SDK. Or just grab the CI artifact.

## Notes

- Download model files individually (`hf download ... --include "*IQ3_M.gguf"`); LM Studio bundles a 3.85GB vision projector into every option.
- Never use `--swa-full` here; it wastes ~1.5 GiB of KV.
- Upstream llama.cpp documentation, other backends, and the full feature set live at [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). This fork is MIT-licensed like upstream.
