#include "spec-tree.h"

#include <algorithm>
#include <cmath>
#include <queue>

int32_t common_draft_tree::find_child(int32_t v, llama_token id) const {
    for (int32_t i = 0; i < (int32_t) nodes.size(); ++i) {
        if (nodes[i].parent == v && nodes[i].id == id) {
            return i;
        }
    }
    return -1;
}

bool common_draft_tree::validate() const {
    if (nodes.empty()) {
        return false;
    }
    if (nodes[0].parent != -1 || nodes[0].depth != 0) {
        return false;
    }
    for (int32_t i = 1; i < (int32_t) nodes.size(); ++i) {
        const node & n = nodes[i];
        if (n.parent < 0 || n.parent >= i) {
            return false;
        }
        if (n.depth != nodes[n.parent].depth + 1) {
            return false;
        }
        // no duplicate token among siblings
        for (int32_t j = 1; j < i; ++j) {
            if (nodes[j].parent == n.parent && nodes[j].id == n.id) {
                return false;
            }
        }
    }
    for (int32_t i = 0; i < (int32_t) nodes.size(); ++i) {
        const node & n = nodes[i];
        if (n.drawn >= 0) {
            if (n.drawn >= (int32_t) nodes.size() || nodes[n.drawn].parent != i || n.q.empty()) {
                return false;
            }
        }
    }
    return true;
}

std::vector<uint8_t> common_draft_tree::ancestor_mask() const {
    const int32_t n = (int32_t) nodes.size();
    std::vector<uint8_t> mask((size_t) n * n, 0);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t v = i; v >= 0; v = nodes[v].parent) {
            mask[(size_t) i * n + v] = 1;
        }
    }
    return mask;
}

common_draft_tree common_draft_tree_builder::build(
        llama_token id_last,
        const std::vector<std::vector<llama_token_data>> & rows,
        const options & opt,
        std::mt19937 & rng) {
    common_draft_tree tree;
    if (opt.n_nodes_max <= 1 || rows.empty()) {
        return tree;
    }

    tree.nodes.push_back({id_last, -1, 0, -1, {}});
    std::vector<float> path_p = {1.0f};

    // candidate expansion: (path probability, parent node, candidate in row)
    struct cand {
        float   p;
        int32_t parent;
        int32_t row_idx;
        bool operator<(const cand & o) const { return p < o.p; } // max-heap
    };
    std::priority_queue<cand> pq;

    auto push_children = [&](int32_t v) {
        const int32_t d = tree.nodes[v].depth;
        if (d >= opt.depth_max || d >= (int32_t) rows.size()) {
            return;
        }
        const auto & row = rows[d];
        for (int32_t k = 0; k < (int32_t) row.size(); ++k) {
            if (row[k].p < opt.p_min || row[k].p <= 0.0f) {
                continue;
            }
            pq.push({path_p[v] * row[k].p, v, k});
        }
    };
    push_children(0);

    while (!pq.empty() && (int32_t) tree.nodes.size() < opt.n_nodes_max) {
        const cand c = pq.top();
        pq.pop();
        const int32_t d = tree.nodes[c.parent].depth;
        const llama_token id = rows[d][c.row_idx].id;
        if (tree.find_child(c.parent, id) >= 0) {
            continue;
        }
        const int32_t idx = (int32_t) tree.nodes.size();
        tree.nodes.push_back({id, c.parent, d + 1, -1, {}});
        path_p.push_back(c.p);
        push_children(idx);
    }

    if (opt.probabilistic) {
        // draw one child per node from its row distribution q; the drawn token
        // must be present as a child (added if expansion missed it and room
        // remains, otherwise the node stays draw-less and samples from p)
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        const int32_t n0 = (int32_t) tree.nodes.size();
        for (int32_t v = 0; v < n0; ++v) {
            const int32_t d = tree.nodes[v].depth;
            if (d >= opt.depth_max || d >= (int32_t) rows.size() || rows[d].empty()) {
                continue;
            }
            const auto & row = rows[d];
            float total = 0.0f;
            for (const auto & td : row) {
                total += std::max(0.0f, td.p);
            }
            if (total <= 0.0f) {
                continue;
            }
            float u = uni(rng) * total;
            llama_token drawn_id = row.back().id;
            for (const auto & td : row) {
                u -= std::max(0.0f, td.p);
                if (u <= 0.0f) {
                    drawn_id = td.id;
                    break;
                }
            }
            int32_t child = tree.find_child(v, drawn_id);
            if (child < 0) {
                if ((int32_t) tree.nodes.size() >= opt.n_nodes_max) {
                    continue;
                }
                child = (int32_t) tree.nodes.size();
                tree.nodes.push_back({drawn_id, v, d + 1, -1, {}});
            }
            tree.nodes[v].drawn = child;
            tree.nodes[v].q = row;
        }
    }

    return tree;
}

std::vector<llama_token> common_draft_tree_accept_greedy(
        const common_draft_tree & tree,
        const std::vector<llama_token> & target_argmax,
        std::vector<int32_t> * path) {
    std::vector<llama_token> result;
    if (tree.empty() || target_argmax.size() != tree.nodes.size()) {
        return result;
    }
    int32_t v = 0;
    while (true) {
        const llama_token id = target_argmax[v];
        const int32_t child = tree.find_child(v, id);
        result.push_back(id);
        if (child < 0) {
            break; // correction/bonus token, not in tree
        }
        if (path) {
            path->push_back(child);
        }
        v = child;
    }
    return result;
}

static float prob_of(const std::vector<llama_token_data> & dist, llama_token id) {
    for (const auto & td : dist) {
        if (td.id == id) {
            return td.p;
        }
    }
    return 0.0f;
}

static llama_token draw_from(const std::vector<llama_token_data> & dist, std::mt19937 & rng) {
    float total = 0.0f;
    for (const auto & td : dist) {
        total += std::max(0.0f, td.p);
    }
    if (dist.empty() || total <= 0.0f) {
        return LLAMA_TOKEN_NULL;
    }
    std::uniform_real_distribution<float> uni(0.0f, total);
    float u = uni(rng);
    for (const auto & td : dist) {
        u -= std::max(0.0f, td.p);
        if (u <= 0.0f) {
            return td.id;
        }
    }
    return dist.back().id;
}

std::vector<llama_token> common_draft_tree_accept_rejection(
        const common_draft_tree & tree,
        const std::vector<std::vector<llama_token_data>> & target_p,
        std::mt19937 & rng,
        std::vector<int32_t> * path) {
    std::vector<llama_token> result;
    if (tree.empty() || target_p.size() != tree.nodes.size()) {
        return result;
    }
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    int32_t v = 0;
    while (true) {
        const auto & node = tree.nodes[v];
        const auto & p = target_p[v];
        llama_token id = LLAMA_TOKEN_NULL;

        if (node.drawn >= 0) {
            const llama_token drawn_id = tree.nodes[node.drawn].id;
            const float q = prob_of(node.q, drawn_id);
            const float pp = prob_of(p, drawn_id);
            const float accept_p = q > 0.0f ? std::min(1.0f, pp / q) : 0.0f;
            if (uni(rng) < accept_p) {
                id = drawn_id;
            } else {
                // residual: norm(max(0, p - q))
                std::vector<llama_token_data> residual;
                residual.reserve(p.size());
                for (const auto & td : p) {
                    const float r = td.p - prob_of(node.q, td.id);
                    if (r > 0.0f) {
                        residual.push_back({td.id, 0.0f, r});
                    }
                }
                id = residual.empty() ? draw_from(p, rng) : draw_from(residual, rng);
            }
        } else {
            id = draw_from(p, rng);
        }

        result.push_back(id);
        const int32_t child = tree.find_child(v, id);
        if (child < 0) {
            break;
        }
        if (path) {
            path->push_back(child);
        }
        v = child;
    }
    return result;
}
