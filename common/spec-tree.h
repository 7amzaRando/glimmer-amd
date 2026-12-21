#pragma once

// Draft tree for speculative verification (glimmer-amd fork, phase 2a).
//
// Pure host-side logic: tree structure, construction from per-depth candidate
// rows (as produced by DFlash2 mask positions), ancestor visibility mask, and
// the acceptance walk. NOT yet wired into batch/KV/graph: submitting a tree
// batch to the target model needs tree_parent plumbing through batch, ubatch,
// attention mask and KV commit (see docs/spec-tree-design.md).
//
// Losslessness conditions for the rejection walk (same as linear rejection
// sampling): the drawn child of a node is sampled from q before target logits
// are seen and is never dropped; it is accepted with prob min(1, p/q),
// otherwise the token is drawn from norm(max(0, p - q)). The resulting token
// only continues the step when it equals one of the fixed (non-drawn) children.

#include "llama.h"

#include <cstdint>
#include <random>
#include <vector>

struct common_draft_tree {
    struct node {
        llama_token id     = LLAMA_TOKEN_NULL;
        int32_t     parent = -1; // index into nodes, -1 for root; always < own index
        int32_t     depth  = 0;  // root = 0 (last sampled token)
        int32_t     drawn  = -1; // child index drawn from q, -1: none
        std::vector<llama_token_data> q; // draft distribution, only if drawn >= 0
    };

    std::vector<node> nodes; // breadth-first-ish: parent index < child index

    bool empty() const { return nodes.empty(); }
    void clear() { nodes.clear(); }

    // child of v holding token id, -1 if none
    int32_t find_child(int32_t v, llama_token id) const;

    // structural sanity: root, parent ordering, depths, drawn child validity
    bool validate() const;

    // row-major [n_nodes * n_nodes] visibility: entry [i*n + j] = 1 iff query
    // node i may attend to key node j (j == i or j is an ancestor of i)
    std::vector<uint8_t> ancestor_mask() const;
};

struct common_draft_tree_builder {
    struct options {
        int32_t n_nodes_max = 16;   // total nodes including root; <= 1 disables
        int32_t depth_max   = 15;   // max draft depth below root
        float   p_min       = 0.0f; // drop candidates below this row probability
        bool    probabilistic = false; // draw one child per node from q (rejection mode)
    };

    // rows[d] = candidate distribution for draft depth d+1 (children of a node
    // at depth d). Rows are not parent-conditioned (DFlash2 mask positions), so
    // all nodes at the same depth share a row.
    // Best-first expansion by path probability until n_nodes_max is reached.
    // rng is used only in probabilistic mode to draw children from q.
    static common_draft_tree build(llama_token id_last,
                                   const std::vector<std::vector<llama_token_data>> & rows,
                                   const options & opt,
                                   std::mt19937 & rng);
};

// Greedy acceptance walk. target_argmax[v] = target model's argmax token at
// node v (the distribution after consuming node v's token).
// Returns accepted tokens (excluding root, including final bonus/correction)
// and, if path != nullptr, the node indices of accepted draft nodes.
std::vector<llama_token> common_draft_tree_accept_greedy(
        const common_draft_tree & tree,
        const std::vector<llama_token> & target_argmax,
        std::vector<int32_t> * path = nullptr);

// Rejection acceptance walk. target_p[v] = target distribution at node v.
// Nodes with a drawn child use rejection sampling against q; nodes without
// draw directly from p. Grammar/sampler-chain state is the caller's problem.
std::vector<llama_token> common_draft_tree_accept_rejection(
        const common_draft_tree & tree,
        const std::vector<std::vector<llama_token_data>> & target_p,
        std::mt19937 & rng,
        std::vector<int32_t> * path = nullptr);
