#pragma once
#include <hy41_config.h>
#include <array>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace hy41 {

inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

struct PackLayout {
    int rank = 0;
    int world = 1;
    std::vector<PackTensorDesc> descs;
    std::unordered_map<std::string, size_t> by_name;
    uint64_t cur_off = 0;

    void add(const std::string& name, TensorDtype dt,
             std::initializer_list<uint32_t> shape, uint64_t align = 256)
    {
        PackTensorDesc d{};
        std::snprintf(d.name, sizeof(d.name), "%s", name.c_str());
        d.dtype = dt;
        d.ndim = static_cast<uint32_t>(shape.size());
        uint64_t elems = 1;
        uint32_t i = 0;
        for (uint32_t s : shape) {
            d.shape[i++] = s;
            elems *= s;
        }
        uint64_t esz = (dt == kDtypeF32 || dt == kDtypeI32 || dt == kDtypeU32) ? 4
                     : ((dt == kDtypeBF16 || dt == kDtypeF16) ? 2 : 1);
        d.nbytes = elems * esz;
        cur_off = align_up(cur_off, align);
        d.offset = cur_off;
        cur_off += d.nbytes;
        by_name[name] = descs.size();
        descs.push_back(d);
    }

    uint64_t off_of(const std::string& name) const {
        return descs.at(by_name.at(name)).offset;
    }
};

using LayerQuantTable = std::array<std::array<ExpertQuantKind, 2>, kNumLayers>;

inline PackLayout build_layout(int rank, int world, bool has_dfly2, bool is_jang, const LayerQuantTable& qkinds) {
    PackLayout L;
    L.rank = rank;
    L.world = world;
    // Leave room for 4096B PackHeader + max tensor descriptor table, aligned to 4096B
    const uint64_t desc_bytes = static_cast<uint64_t>(kPackMaxTensors) * sizeof(PackTensorDesc);
    const uint64_t payload_start = align_up(sizeof(PackHeader) + desc_bytes, kPackAlign);
    L.cur_off = payload_start;

    const uint32_t vocab_loc = static_cast<uint32_t>(kVocab / world);

    // Global trunk
    L.add("embed_tokens", kDtypeBF16, {kVocab, kHidden}, 4096);
    L.add("lm_head", kDtypeBF16, {vocab_loc, kHidden}, 4096);
    L.add("final_norm", kDtypeBF16, {kHidden});
    L.add("hc_head.fn", kDtypeF32, {kHcMult, kHcMult * kHidden});
    L.add("hc_head.base", kDtypeF32, {kHcMult});
    L.add("hc_head.scale", kDtypeF32, {1});

    // Engram metadata (stored inside pack so loader doesn't need extra files)
    L.add("engram.lookup_table", kDtypeI32, {kVocab});
    L.add("engram.head_primes", kDtypeI32, {kNumEngramLayers, kEngramHeads});
    if (is_jang) {
        L.add("moe.quant_kinds", kDtypeU8, {kNumLayers, 2});
    }

    for (int i = 0; i < kNumLayers; ++i) {
        const std::string p = "L" + std::to_string(i) + ".";
        const bool dsa = is_dsa_layer(i);
        const uint32_t h_loc = static_cast<uint32_t>(num_heads_for_layer(i) / world);

        // iHC + norms
        L.add(p + "hc_attn.fn", kDtypeF32, {2 * kHcMult, kHcMult * kHidden});
        L.add(p + "hc_attn.base", kDtypeF32, {2 * kHcMult});
        L.add(p + "hc_attn.scale", kDtypeF32, {2});
        L.add(p + "hc_mlp.fn", kDtypeF32, {2 * kHcMult, kHcMult * kHidden});
        L.add(p + "hc_mlp.base", kDtypeF32, {2 * kHcMult});
        L.add(p + "hc_mlp.scale", kDtypeF32, {2});
        L.add(p + "input_norm", kDtypeBF16, {kHidden});
        L.add(p + "post_attn_norm", kDtypeBF16, {kHidden});

        // Engram projections (layers 1, 11, 21, 31)
        if (engram_index_of_layer(i) >= 0) {
            L.add(p + "eng.head_norms", kDtypeBF16, {kEngramHeads, kEngramHeadDim});
            L.add(p + "eng.val_w", kDtypeBF16, {kHidden, kEngramDim}, 4096);
            L.add(p + "eng.val_b", kDtypeBF16, {kHidden});
            L.add(p + "eng.key_w", kDtypeBF16, {kHcMult, kHidden, kEngramDim}, 4096);
            L.add(p + "eng.key_b", kDtypeBF16, {kHcMult, kHidden});
            L.add(p + "eng.norm_key", kDtypeBF16, {kHcMult, kHidden});
            L.add(p + "eng.norm_query", kDtypeBF16, {kHcMult, kHidden});
            L.add(p + "eng.pre_gamma", kDtypeBF16, {kHidden});
            L.add(p + "eng.per_hc_scales", kDtypeBF16, {kHcMult, kHidden});
        }

        // Attention
        const uint32_t qkvl_rows = kQLoraRank + (kKvLoraRank + kQkRopeDim) + h_loc * kVHeadDim;
        L.add(p + "attn.qkvl_w", kDtypeBF16, {qkvl_rows, kHidden}, 4096);
        L.add(p + "attn.q_a_norm", kDtypeBF16, {kQLoraRank});
        L.add(p + "attn.q_b_w", kDtypeBF16, {h_loc * kQkHeadDim, kQLoraRank}, 4096);
        L.add(p + "attn.kv_a_norm", kDtypeBF16, {kKvLoraRank});
        L.add(p + "attn.w_uk", kDtypeBF16, {h_loc, kKvLoraRank, kQkNopeDim}, 4096);
        L.add(p + "attn.w_uv", kDtypeBF16, {h_loc, kVHeadDim, kKvLoraRank}, 4096);
        L.add(p + "attn.sinks", kDtypeBF16, {h_loc});
        L.add(p + "attn.o_proj_w", kDtypeBF16, {kHidden, h_loc * kVHeadDim}, 4096);
        L.add(p + "attn.post_proj_norm", kDtypeBF16, {kHidden});

        if (dsa) {
            L.add(p + "idx.q_proj", kDtypeBF16, {kIdxNumHeads * kIdxHeadDim, kQLoraRank}, 4096);
            L.add(p + "idx.head_w_proj", kDtypeBF16, {kIdxNumHeads, kHidden});
            L.add(p + "idx.tok_k_proj", kDtypeBF16, {kIdxHeadDim, kHidden});
            L.add(p + "idx.tok_k_norm", kDtypeBF16, {kIdxHeadDim});
            L.add(p + "idx.key_val_w", kDtypeF32, {kIdxHeadDim, kIdxHeadDim});
            L.add(p + "idx.key_gate_w", kDtypeF32, {kIdxHeadDim, kIdxHeadDim});
            L.add(p + "idx.key_norm_w", kDtypeF32, {kIdxHeadDim});
            L.add(p + "idx.intra_ape", kDtypeF32, {kIdxCompressRatio, kIdxHeadDim});
        }

        // MLP
        if (i == 0) {
            const uint32_t inter_loc = static_cast<uint32_t>(kDenseInter / world);
            L.add(p + "dense.gu_w", kDtypeBF16, {2 * inter_loc, kHidden}, 4096);
            L.add(p + "dense.dn_w", kDtypeBF16, {kHidden, inter_loc}, 4096);
            L.add(p + "dense.post_fc2_norm", kDtypeBF16, {kHidden});
        } else {
            const uint32_t inter_loc = static_cast<uint32_t>(kMoeInter / world);
            L.add(p + "moe.router_w", kDtypeBF16, {kNumRoutedExperts, kHidden}, 4096);
            L.add(p + "moe.router_bias", kDtypeF32, {kNumRoutedExperts});
            L.add(p + "moe.lat_dn_w", kDtypeBF16, {kLatentDim, kHidden}, 4096);
            L.add(p + "moe.lat_up_w", kDtypeBF16, {kHidden, kLatentDim}, 4096);
            L.add(p + "moe.sh_gu_w", kDtypeBF16, {2 * inter_loc, kHidden}, 4096);
            L.add(p + "moe.sh_dn_w", kDtypeBF16, {kHidden, inter_loc}, 4096);
            L.add(p + "moe.combine_norm", kDtypeBF16, {kHidden});

            const ExpertQuantKind gu_k = qkinds[i][0];
            const ExpertQuantKind dn_k = qkinds[i][1];
            if (gu_k == kExpNvfp4) {
                L.add(p + "moe.exp_gu_w", kDtypeU8, {kNumRoutedExperts, 2 * inter_loc, kLatentDim / 2}, 4096);
                L.add(p + "moe.exp_gu_s", kDtypeFP8, {kNumRoutedExperts, 2 * inter_loc, kLatentDim / 16}, 4096);
                L.add(p + "moe.exp_g_s2", kDtypeF32, {kNumRoutedExperts});
                L.add(p + "moe.exp_u_s2", kDtypeF32, {kNumRoutedExperts});
                L.add(p + "moe.exp_gu_in_gs", kDtypeF32, {kNumRoutedExperts});
            } else if (is_affine_exp_kind(gu_k)) {
                L.add(p + "moe.exp_gu_u32",  kDtypeU32,  {kNumRoutedExperts, 2 * inter_loc, exp_word_cols(gu_k, kLatentDim)}, 4096);
                L.add(p + "moe.exp_gu_sb",   kDtypeBF16, {kNumRoutedExperts, 2 * inter_loc, exp_group_cols(gu_k, kLatentDim)}, 4096);
                L.add(p + "moe.exp_gu_bias", kDtypeBF16, {kNumRoutedExperts, 2 * inter_loc, exp_group_cols(gu_k, kLatentDim)}, 4096);
            } else {
                L.add(p + "moe.exp_gu_u32",  kDtypeU32,  {kNumRoutedExperts, 2 * inter_loc, exp_word_cols(gu_k, kLatentDim)}, 4096);
                L.add(p + "moe.exp_gu_sb",   kDtypeF16,  {kNumRoutedExperts, 2 * inter_loc}, 4096);
            }

            if (dn_k == kExpNvfp4) {
                L.add(p + "moe.exp_dn_w", kDtypeU8, {kNumRoutedExperts, kLatentDim, inter_loc / 2}, 4096);
                L.add(p + "moe.exp_dn_s", kDtypeFP8, {kNumRoutedExperts, kLatentDim, inter_loc / 16}, 4096);
                L.add(p + "moe.exp_dn_s2", kDtypeF32, {kNumRoutedExperts});
                L.add(p + "moe.exp_dn_in_gs", kDtypeF32, {kNumRoutedExperts});
            } else if (is_affine_exp_kind(dn_k)) {
                L.add(p + "moe.exp_dn_u32",  kDtypeU32,  {kNumRoutedExperts, kLatentDim, exp_word_cols(dn_k, inter_loc)}, 4096);
                L.add(p + "moe.exp_dn_sb",   kDtypeBF16, {kNumRoutedExperts, kLatentDim, exp_group_cols(dn_k, inter_loc)}, 4096);
                L.add(p + "moe.exp_dn_bias", kDtypeBF16, {kNumRoutedExperts, kLatentDim, exp_group_cols(dn_k, inter_loc)}, 4096);
            } else {
                L.add(p + "moe.exp_dn_u32",  kDtypeU32,  {kNumRoutedExperts, kLatentDim, exp_word_cols(dn_k, inter_loc)}, 4096);
                L.add(p + "moe.exp_dn_sb",   kDtypeF16,  {kNumRoutedExperts, kLatentDim}, 4096);
            }
        }
    }

    if (has_dfly2) {
        L.add("dfly.enorm", kDtypeBF16, {kHidden});
        L.add("dfly.hnorm", kDtypeBF16, {kHidden});
        L.add("dfly.eh_proj", kDtypeBF16, {kHidden, 2 * kHidden}, 4096);
        L.add("dfly.gate", kDtypeBF16, {kHidden});
        L.add("dfly.gate1", kDtypeBF16, {kHidden});
        L.add("dfly.gate2", kDtypeBF16, {kHidden});
        L.add("dfly.final_norm", kDtypeBF16, {kHidden});

        const uint32_t h_loc = static_cast<uint32_t>(kDflyHeads / world);
        const uint32_t inter_loc = static_cast<uint32_t>(kDflyInter / world);
        const uint32_t qkvl_rows = kQLoraRank + (kKvLoraRank + kQkRopeDim) + h_loc * kVHeadDim;
        for (int i = 0; i < kDflyNumLayers; ++i) {
            const std::string p = "dfly.L" + std::to_string(i) + ".";
            L.add(p + "input_norm", kDtypeBF16, {kHidden});
            L.add(p + "post_attn_norm", kDtypeBF16, {kHidden});
            L.add(p + "qkvl_w", kDtypeBF16, {qkvl_rows, kHidden}, 4096);
            L.add(p + "q_a_norm", kDtypeBF16, {kQLoraRank});
            L.add(p + "q_b_w", kDtypeBF16, {h_loc * kQkHeadDim, kQLoraRank}, 4096);
            L.add(p + "kv_a_norm", kDtypeBF16, {kKvLoraRank});
            L.add(p + "w_uk", kDtypeBF16, {h_loc, kKvLoraRank, kQkNopeDim}, 4096);
            L.add(p + "w_uv", kDtypeBF16, {h_loc, kVHeadDim, kKvLoraRank}, 4096);
            L.add(p + "sinks", kDtypeBF16, {h_loc});
            L.add(p + "o_proj_w", kDtypeBF16, {kHidden, h_loc * kVHeadDim}, 4096);
            L.add(p + "post_proj_norm", kDtypeBF16, {kHidden});
            L.add(p + "mlp_gu_w", kDtypeBF16, {2 * inter_loc, kHidden}, 4096);
            L.add(p + "mlp_dn_w", kDtypeBF16, {kHidden, inter_loc}, 4096);
        }

        // DFly2.1 logit_correction + confidence_head
        L.add("dfly.lc.hidden_norm", kDtypeBF16, {kHidden});
        L.add("dfly.lc.embed_norm", kDtypeBF16, {kHidden});
        L.add("dfly.lc.gu_w", kDtypeBF16, {2 * kDflyLcInter, 2 * kHidden}, 4096);
        L.add("dfly.lc.dn_w", kDtypeBF16, {kDflyLcRank, kDflyLcInter}, 4096);
        L.add("dfly.lc.out_w", kDtypeBF16, {vocab_loc, kDflyLcRank}, 4096);
        L.add("dfly.lc.slot_scale", kDtypeBF16, {kDflyMaxDraft});
        L.add("dfly.conf.w", kDtypeBF16, {kHidden + kDflyLcRank});
        L.add("dfly.conf.b", kDtypeBF16, {1});
    }

    L.cur_off = align_up(L.cur_off, kPackAlign);
    return L;
}

} // namespace hy41
