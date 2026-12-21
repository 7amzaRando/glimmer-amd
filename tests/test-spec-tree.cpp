// Unit tests for common/spec-tree (glimmer-amd fork phase 2a).
// Pure host logic: builder, ancestor mask, greedy + rejection acceptance.

#include "spec-tree.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int n_fail = 0;
#define CHECK(cond) do { if (!(cond)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++n_fail; } } while (0)

static std::vector<llama_token_data> row(std::initializer_list<std::pair<llama_token, float>> xs) {
    std::vector<llama_token_data> r;
    for (auto & x : xs) {
        r.push_back({x.first, 0.0f, x.second});
    }
    return r;
}

int main() {
    std::mt19937 rng(1234);

    // depth1: 10 (0.6), 11 (0.4); depth2: 20 (0.7), 21 (0.3); depth3: 30 (1.0)
    std::vector<std::vector<llama_token_data>> rows = {
        row({{10, 0.6f}, {11, 0.4f}}),
        row({{20, 0.7f}, {21, 0.3f}}),
        row({{30, 1.0f}}),
    };

    common_draft_tree_builder::options opt;
    opt.n_nodes_max = 8;
    auto tree = common_draft_tree_builder::build(99, rows, opt, rng);

    CHECK(tree.validate());
    CHECK(tree.nodes.size() == 8);
    CHECK(tree.nodes[0].id == 99 && tree.nodes[0].depth == 0);
    // best-first by path prob: 10 (.6), 10->20 (.42), 11 (.4), ...
    CHECK(tree.nodes[1].id == 10);
    CHECK(tree.nodes[2].id == 20 && tree.nodes[2].parent == 1);
    CHECK(tree.nodes[3].id == 30 && tree.nodes[3].parent == 2); // .42 path beats 11 (.4)

    // ancestor mask: siblings must not see each other; node sees ancestors+self
    {
        auto mask = tree.ancestor_mask();
        const int32_t n = (int32_t) tree.nodes.size();
        auto vis = [&](int32_t i, int32_t j) { return mask[(size_t) i * n + j] != 0; };
        CHECK(vis(0, 0) && !vis(0, 1));
        CHECK(vis(1, 0) && vis(1, 1) && !vis(1, 2)); // 10 does not see sibling 11
        CHECK(vis(2, 0) && vis(2, 1) && vis(2, 2) && !vis(2, 3)); // 20 sees root+10, not its child 30
        // every node sees exactly depth+1 keys
        for (int32_t i = 0; i < n; ++i) {
            int cnt = 0;
            for (int32_t j = 0; j < n; ++j) cnt += vis(i, j) ? 1 : 0;
            CHECK(cnt == tree.nodes[i].depth + 1);
        }
    }

    // greedy walk: target picks 11 at root (not argmax draft), then 20, then 77 (not in tree)
    {
        std::vector<llama_token> argmax(tree.nodes.size(), 77);
        argmax[0] = 11;
        const int32_t n11 = tree.find_child(0, 11);
        CHECK(n11 >= 0);
        argmax[n11] = 20;
        std::vector<int32_t> path;
        auto accepted = common_draft_tree_accept_greedy(tree, argmax, &path);
        CHECK((accepted == std::vector<llama_token>{11, 20, 77}));
        CHECK(path.size() == 2 && path[0] == n11);
    }

    // greedy walk: immediate mismatch -> single correction token
    {
        std::vector<llama_token> argmax(tree.nodes.size(), 55);
        auto accepted = common_draft_tree_accept_greedy(tree, argmax);
        CHECK((accepted == std::vector<llama_token>{55}));
    }

    // disabled / degenerate inputs
    {
        common_draft_tree_builder::options off;
        off.n_nodes_max = 1;
        CHECK(common_draft_tree_builder::build(99, rows, off, rng).empty());
        CHECK(common_draft_tree_builder::build(99, {}, opt, rng).empty());
    }

    // probabilistic build: drawn child present and valid
    {
        common_draft_tree_builder::options popt = opt;
        popt.probabilistic = true;
        popt.n_nodes_max = 16;
        auto ptree = common_draft_tree_builder::build(99, rows, popt, rng);
        CHECK(ptree.validate());
        CHECK(ptree.nodes[0].drawn >= 0);
        CHECK(!ptree.nodes[0].q.empty());
    }

    // rejection walk is distribution-exact at the root:
    // q = {10:0.6, 11:0.4}, p = {10:0.2, 11:0.8} -> output must follow p.
    // Single-depth tree (no continuation) isolates the first token.
    {
        std::vector<std::vector<llama_token_data>> r1 = { row({{10, 0.6f}, {11, 0.4f}}) };
        common_draft_tree_builder::options popt;
        popt.n_nodes_max = 3;
        popt.probabilistic = true;
        std::mt19937 rng2(42);
        // the drawn child is sampled fresh per step, so rebuild the tree each
        // iteration exactly as the server would
        int cnt10 = 0;
        const int N = 20000;
        for (int i = 0; i < N; ++i) {
            auto t1 = common_draft_tree_builder::build(99, r1, popt, rng2);
            std::vector<std::vector<llama_token_data>> p(t1.nodes.size());
            for (auto & v : p) {
                v = row({{10, 0.2f}, {11, 0.8f}});
            }
            auto acc = common_draft_tree_accept_rejection(t1, p, rng2);
            CHECK(!acc.empty());
            if (!acc.empty() && acc[0] == 10) {
                ++cnt10;
            }
        }
        const double frac = (double) cnt10 / N;
        printf("rejection root P(10) = %.3f (expect 0.200)\n", frac);
        CHECK(std::fabs(frac - 0.2) < 0.02);
    }

    // greedy token-match gate (simulated target, no weights): the target
    // argmax is a deterministic function of the accepted prefix. Concatenated
    // tree-step acceptances must exactly match plain linear greedy decoding,
    // whatever candidates the tree contains. This is the host-side analogue
    // of the on-model gate: greedy tree output == greedy linear output.
    {
        auto target_next = [](const std::vector<llama_token> & prefix) {
            uint32_t h = 2166136261u;
            for (llama_token tok : prefix) {
                h = (h ^ (uint32_t) tok) * 16777619u;
            }
            return (llama_token) (h % 50);
        };
        // linear greedy reference
        std::vector<llama_token> linear = { 99 };
        for (int i = 0; i < 64; ++i) {
            linear.push_back(target_next(linear));
        }
        // tree steps with arbitrary candidate rows (vocab 0..49)
        std::vector<llama_token> via_tree = { 99 };
        std::mt19937 rng3(7);
        while (via_tree.size() < linear.size()) {
            std::vector<std::vector<llama_token_data>> crows;
            for (int d = 0; d < 6; ++d) {
                std::vector<llama_token_data> r;
                for (int k = 0; k < 4; ++k) {
                    r.push_back({ (llama_token) (rng3() % 50), 0.0f, 0.25f });
                }
                crows.push_back(r);
            }
            common_draft_tree_builder::options topt;
            topt.n_nodes_max = 24;
            auto ttree = common_draft_tree_builder::build(via_tree.back(), crows, topt, rng3);
            CHECK(ttree.validate());
            // per-node target argmax from the node's ancestor prefix
            std::vector<llama_token> argmax(ttree.nodes.size());
            for (size_t v = 0; v < ttree.nodes.size(); ++v) {
                std::vector<llama_token> prefix = via_tree;
                std::vector<llama_token> path;
                for (int32_t u = (int32_t) v; u > 0; u = ttree.nodes[u].parent) {
                    path.push_back(ttree.nodes[u].id);
                }
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    prefix.push_back(*it);
                }
                argmax[v] = target_next(prefix);
            }
            auto accepted = common_draft_tree_accept_greedy(ttree, argmax);
            CHECK(!accepted.empty());
            for (llama_token tok : accepted) {
                if (via_tree.size() < linear.size()) {
                    via_tree.push_back(tok);
                }
            }
        }
        CHECK(via_tree == linear);
    }

    if (n_fail == 0) {
        printf("test-spec-tree: all checks passed\n");
        return 0;
    }
    printf("test-spec-tree: %d failures\n", n_fail);
    return 1;
}
