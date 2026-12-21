# Draft-tree speculative decoding for DFlash2 (glimmer-amd fork)

Status: phase 2b core plumbing implemented (batch/ubatch/mask/KV prune +
common/server transport), behind `--spec-draft-tree-n` (default 0 = off).
Server construction/acceptance wiring is NOT enabled yet: no tree batch is
submitted by the server. Nothing changes the linear path when the flag is off.

Implemented 2b core:
- `llama_batch_ext_set_tree_parent()`; allocr validation (one root,
  parent<child, same seq set, pos=parent+1); ubatch remap (asserts tree not
  split across ubatches).
- KV cells record `ext.tree_node` (ubatch node index) in apply_ubatch.
  Duplicate (seq,pos) cells are allowed (seq_pos is a set of (pos,cell)).
- Mask: tree cells at pos >= root pos visible iff ancestor-or-self of query
  (parent walk), SWA by position difference; pre-root cells use normal
  causal/SWA rules. Row-reuse shortcut disabled for tree queries. Same
  ancestor rule in no-cache graph mask. Guards: no block_uniform, no alibi.
- Commit: `llama_memory_seq_tree_prune(mem, seq, p0, keep_nodes, n)` removes
  seq cells pos>=p0 whose tree_node not kept; iswa delegates to both caches.
  Other memory types return false (default virtual).
- Tests: test-batch-alloc tree_parent (remap/validation), test-spec-tree
  greedy token-match simulation vs linear greedy (deterministic target).

Remaining blocker for server enablement:
- Draft candidate rows: spec_draft_q only filled by draft-simple/mtp today;
  DFlash rows + user deferring DFlash download. Tree builder needs rows.
- Acceptance accounting in server speculative loop (prompt.tokens insert /
  keep_first / seq_rm rollback assume linear draft length; tree needs
  prune-then-rollback and depth-based accounting), sampler/grammar state
  along accepted path, checkpoint/replay interplay, sub-batch splitting
  guarantee (tree in one ubatch/sub-batch).
- On-model correctness gate: greedy tree output token-matches greedy linear
  on same prompt (needs weights + GPU; host simulation is not a substitute).

## How upstream verification works today

1. Drafting: DFlash/DFlash2 impl `draft()` at `common/speculative.cpp:1331`
   builds one noise block `[id_last, mask * n_max]`, decodes it on the draft
   context, and greedily reads the argmax at each mask position into a flat
   `llama_tokens result` (top-10 candidates are sampled but only rank 0 kept,
   except probabilistic mode which stores candidate distributions `result_q`).
2. Verify batch: `server_slot::handle_last_sampled_token`
   (`tools/server/server-context.cpp:668`) appends `[sampled, draft...]` to the
   target batch at consecutive positions `pos0, pos0+1, ...`, all one seq_id.
3. Acceptance: `common_sampler_sample_and_accept_n`
   (`common/sampling.cpp:698`) walks the chain: sample target at row i, accept
   while it equals `draft[i]`, stop at first mismatch (that sampled token is the
   bonus/correction). Rejection variant at `common/sampling.cpp:744` accepts a
   probabilistically drawn draft token with prob `min(1, p/q)`, else draws from
   `norm(max(0, p-q))` — distribution-exact.
4. KV rollback: rejected tail is removed by position range
   (`tools/server/server-context.cpp:5377` computes `n_rollback`, then
   `seq_rm`/checkpoint restore). This works because the draft is a linear chain
   occupying a contiguous position suffix.

## Why a tree does not fit today

- Batch has no parent/branch field: `llama_batch` (`include/llama.h:276`) is
  token/pos/seq_id/logits only; `llama_ubatch` (`src/llama-batch.h:18`) likewise.
- Attention mask is derived solely from seq_id + position
  (`set_input_attn_mask_impl`, `src/llama-kv-cache.cpp:1852`): a cell is visible
  iff same sequence and `pos_cell <= pos_query` (plus SWA window). Sibling tree
  branches share depth/position, so siblings would attend to each other and to
  non-ancestor nodes — wrong logits, silently.
- KV cells are keyed by (seq, pos): two branch nodes at the same depth collide.
  Rollback by position range cannot keep one branch and drop another at the
  same positions.
- Acceptance assumes a chain (`idxs.size() == draft.size() + 1`).

The reference CUDA project (glimmer-turbo-win, MIT) solves this by plumbing a
`tree_parent` index through batch -> ubatch -> mask generation -> KV commit.
That is the correct shape; its CUDA kernels are not portable, the host logic is.

## Smallest viable design (single stream, Vulkan)

Phase 2a (this commit): pure host-side tree logic, unit-tested, flag-gated.
- `common_draft_tree`: BFS nodes, node 0 = last sampled token, parent/depth,
  optional drawn child + q distribution per node.
- Builder from per-depth candidate rows (what DFlash2 already produces:
  top-k ids+probs per mask position). Greedy best-first expansion by path
  probability, capped at N nodes. Note: DFlash rows are conditioned on the
  mask block, not on the specific parent token, so sibling subtrees reuse the
  same row — an approximation the reference project also makes (its lattice).
- Ancestor visibility matrix generation (node i may attend to node j iff j is
  i or an ancestor of i) — the exact mask the graph will need.
- Acceptance walk as a pure function over per-node target distributions:
  greedy match or rejection sampling along the drawn child, continuing into a
  fixed child when the sampled token matches one. Lossless under the same
  conditions as linear rejection sampling, provided the drawn child is chosen
  before seeing target logits and never dropped.

Phase 2b (next): plumbing.
- `tree_parent` field in batch_ext/ubatch, threaded like the reference.
- Mask: in `set_input_attn_mask_impl`, when tree_parent present, visibility =
  ancestor relation instead of position comparison for batch-internal cells;
  pre-batch KV (prompt) stays position-based. SWA: window by depth difference.
- KV commit: after acceptance, keep only accepted-path cells. Options:
  (a) write all tree cells to scratch seq, copy accepted path into main seq
  (seq_cp per cell range — cells are scattered, needs new API);
  (b) verify with tree cells in main seq at unique positions via position
  remapping per node, then seq_rm non-path cells (needs per-cell rm).
  (a) is cleaner; both need kv-cache API work. This is the hard part.
- Server: build tree instead of flat draft when flag > 0, single slot only,
  fall back to linear on any precondition failure.

## Risks

- Mask/KV bugs produce silently wrong logits, not crashes. Mitigation: greedy
  tree output must token-match greedy linear output on the same prompt; that
  is the acceptance test before any speed claim.
- Vulkan flash-attention with custom mask at 128K: mask is [n_kv, n_batch]
  f16; tree batch ~16-32 rows is small vs 128K columns, cost is in mask
  upload/fill per step, not attention FLOPs. Unverified on RDNA3.
- DFlash2 rows not parent-conditioned caps tree quality vs autoregressive
  drafters; expected gain is recovering tokens after a first-token mismatch,
  not deeper chains. Measure acceptance before growing N.
- Grammar/JSON mode, checkpoints, prompt-cache sharing all assume linear
  drafts; tree mode must disable or bypass them initially.
