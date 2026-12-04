// Metadata and tensor contract for the pinned ggml-org Q4_K_M export.
#pragma once

#include <initializer_list>
#include <stdexcept>
#include <utility>

#include "gguf.hpp"
#include "q35_shape.hpp"

namespace fnx::q35 {

enum class Model { other, trunk, mtp, projector };

// The qwen4exp tag is shared with Flash-Next. File names and display labels are not discriminators.
inline Model select(const Gguf& g) {
    if (!g.has_key("general.architecture")) return Model::other;
    const std::string& arch = g.s("general.architecture");
    if (arch == "clip" && g.has("clip.vision.projection_dim") && g.i("clip.vision.projection_dim") == width &&
        g.has("clip.vision.block_count") && g.i("clip.vision.block_count") == 27 &&
        g.has("clip.vision.patch_size") && g.i("clip.vision.patch_size") == 16 &&
        g.has_key("clip.projector_type") && g.s("clip.projector_type") == "qwen3vl_merger")
        return Model::projector;
    if (arch != "qwen4exp") return Model::other;
    for (const auto& field : {std::pair{"embedding_length", width}, {"expert_count", experts},
                             {"attention.head_count", query_heads}, {"ssm.time_step_rank", value_heads}}) {
        const std::string key = std::string("qwen4exp.") + field.first;
        if (!g.has(key) || g.i(key) != field.second) return Model::other;
    }
    const int64_t n = g.i("qwen4exp.block_count");
    const int64_t draft = g.has("qwen4exp.nextn_predict_layers") ? g.i("qwen4exp.nextn_predict_layers") : 0;
    if (n == layers && draft == 0) return Model::trunk;
    // A monolithic 41-layer export can have the same metadata as a sidecar; the sidecar lacks trunk layers.
    if (n == layers + 1 && draft == 1 && !g.find("blk.0.hc_attn_norm.weight")) return Model::mtp;
    return Model::other;
}

inline void check_q4(const Gguf& g, Model role) {
    if ((role != Model::trunk && role != Model::mtp) || select(g) != role)
        throw std::runtime_error("35b: expected the selected 35B trunk or standalone MTP sidecar");
    const auto need = [](bool ok, const std::string& key) {
        if (!ok) throw std::runtime_error("35b: unexpected " + key);
    };
    const std::string p = "qwen4exp.";
    const auto scalar = [&](const char* key, int v) { need(g.i(p + key) == v, p + key); };
    for (const auto& kv : {
             std::pair{"context_length", context}, {"expert_used_count", top_experts}, {"attention.head_count_kv", kv_heads},
             {"attention.key_length", att_dim}, {"attention.value_length", att_dim},
             {"expert_feed_forward_length", ff}, {"expert_shared_feed_forward_length", shared_ff},
             {"ssm.conv_kernel", conv_kernel}, {"ssm.state_size", rec_dim}, {"ssm.group_count", key_heads},
             {"ssm.inner_size", value_heads * rec_dim}, {"full_attention_interval", 4}, {"rope.dimension_count", rope_dim},
             {"hyper_connection.count", streams}, {"hyper_connection.low_rank", hc_rank},
             {"attention.indexer.head_count", idx_heads}, {"attention.indexer.key_length", idx_dim},
             {"attention.indexer.top_k", idx_top}})
        scalar(kv.first, kv.second);
    need(g.f(p + "rope.freq_base") == 10000000.0, p + "rope.freq_base");
    need(g.ia(p + "rope.dimension_sections") == std::vector<int64_t>{11, 11, 10, 0}, p + "rope.dimension_sections");
    need(g.s("tokenizer.ggml.model") == "gpt2" && g.s("tokenizer.ggml.pre") == "qwen4", "tokenizer");
    need(g.i("tokenizer.ggml.eos_token_id") == tokenizer_eos, "tokenizer EOS");
    need(g.tokens().size() == vocab, "tokenizer vocabulary size");
    need(g.i("general.file_type") == 15, "general.file_type (expected Q4_K_M)");
    const int n = layers + (role == Model::mtp);
    const auto recurrent = g.ia(p + "attention.recurrent_layers"), ratios = g.ia(p + "attention.compress_ratios");
    need((int) recurrent.size() == n && (int) ratios.size() == n, "attention layer arrays");
    for (int l = 0; l < n; ++l) {
        const bool att = l == layers || attention(l);
        need(recurrent[l] == !att && ratios[l] == (att ? idx_pool : 0), "attention schedule at layer " + std::to_string(l));
    }
    const auto tensor = [&](const std::string& name, std::initializer_list<int> dims, unsigned type, unsigned alt = -1u) {
        const Tensor& t = g.t(name);
        need(t.n_dims == (int) dims.size(), name + " rank");
        int i = 0;
        for (int d : dims) need(t.ne[i++] == d, name + " extent");
        need(t.type == type || t.type == alt, name + " quant");
    };
    tensor("token_embd.weight", {width, vocab}, T_Q4_K);
    tensor("output.weight", {width, vocab}, T_Q6_K);
    if (role == Model::trunk) {
        need(!g.find("blk.40.nextn.eh_proj.weight"), "MTP tensors in trunk");
        scalar("ple.ngram_size", ple_orders);
        scalar("ple.heads_per_ngram", ple_heads_per_order);
        scalar("ple.conv_kernel", conv_kernel);
        scalar("ple.eos_token_id", ple_eos);
        scalar("ple.image_token_id", image_pad);
        scalar("embedding_length_per_layer_input", ple_dim);
        need(g.ia(p + "ple.layers") == std::vector<int64_t>{ple_layer}, p + "ple.layers");
        const auto mul = g.ia(p + "ple.layer_multipliers"), off = g.ia(p + "ple.head_offsets");
        const auto sizes = g.ia(p + "ple.head_vocab_sizes");
        need(mul.size() == ple_orders && off.size() == ple_heads && sizes.size() == ple_heads, "PLE hash array sizes");
        for (int64_t m : mul) need(m != 0, "PLE zero multiplier");
        for (int h = 0; h < ple_heads; ++h)
            need(off[h] >= 0 && off[h] < ple_rows && sizes[h] > 0 && sizes[h] <= ple_rows - off[h], "PLE head range");
        tensor("per_layer_token_embd.weight", {ple_dim, ple_rows}, T_Q5_0);
        tensor("output_hc_norm.weight", {hc_width}, T_F32);
        tensor("output_hc_down.weight", {hc_width, hc_rank}, T_BF16);
        tensor("output_hc_up.weight", {hc_rank, hc_width}, T_BF16);
    } else {
        const std::string b = "blk." + std::to_string(layers) + ".nextn.";
        tensor(b + "eh_proj.weight", {2 * width, width}, T_Q4_K);
        tensor(b + "enorm.weight", {width}, T_F32);
        tensor(b + "hnorm.weight", {hc_width}, T_F32);
        tensor(b + "hc_head_norm.weight", {hc_width}, T_F32);
        tensor(b + "hc_head_down.weight", {hc_width, hc_rank}, T_BF16);
        tensor(b + "hc_head_up.weight", {hc_rank, hc_width}, T_BF16);
    }
    for (int l = role == Model::trunk ? 0 : layers; l < n; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const char* kind : {"hc_attn_", "hc_ffn_"}) {
            tensor(b + kind + "norm.weight", {hc_width}, T_F32);
            tensor(b + kind + "down_inject.weight", {hc_width, hc_rank + streams}, T_BF16);
            tensor(b + kind + "up.weight", {hc_rank, hc_width}, T_BF16);
        }
        tensor(b + "ffn_gate_inp.weight", {width, experts}, T_F32);
        tensor(b + "ffn_gate_inp_shexp.weight", {width}, T_F32);
        for (const char* part : {"gate", "up"}) {
            tensor(b + "ffn_" + part + "_exps.weight", {width, ff, experts}, T_Q4_K);
            tensor(b + "ffn_" + part + "_shexp.weight", {width, shared_ff}, T_Q4_K);
        }
        tensor(b + "ffn_down_exps.weight", {ff, width, experts}, T_Q4_K, T_Q6_K);
        tensor(b + "ffn_down_shexp.weight", {shared_ff, width}, T_Q4_K, T_Q6_K);
        if (l == layers || attention(l)) {
            tensor(b + "attn_q.weight", {width, 2 * query_heads * att_dim}, T_Q4_K);
            tensor(b + "attn_k.weight", {width, kv_heads * att_dim}, T_Q4_K);
            tensor(b + "attn_v.weight", {width, kv_heads * att_dim}, T_Q4_K, T_Q6_K);
            tensor(b + "attn_output.weight", {query_heads * att_dim, width}, T_Q4_K);
            tensor(b + "attn_q_norm.weight", {att_dim}, T_F32);
            tensor(b + "attn_k_norm.weight", {att_dim}, T_F32);
            tensor(b + "indexer.q_proj.weight", {width, idx_heads * idx_dim}, T_BF16);
            tensor(b + "indexer.k_proj.weight", {width, idx_dim}, T_BF16);
            tensor(b + "indexer.q_norm.weight", {idx_dim}, T_F32);
            tensor(b + "indexer.k_norm.weight", {idx_dim}, T_F32);
        } else {
            tensor(b + "attn_qkv_gate.weight", {width, (2 * key_heads + 2 * value_heads) * rec_dim}, T_Q4_K, T_Q6_K);
            tensor(b + "ssm_beta_alpha.weight", {width, 2 * value_heads}, T_BF16);
            tensor(b + "ssm_conv1d.weight", {conv_kernel, (2 * key_heads + value_heads) * rec_dim}, T_F32);
            tensor(b + "ssm_dt.bias", {value_heads}, T_F32);
            tensor(b + "ssm_a", {value_heads}, T_F32);
            tensor(b + "ssm_norm.weight", {rec_dim}, T_F32);
            tensor(b + "ssm_out.weight", {value_heads * rec_dim, width}, T_Q4_K);
        }
        if (l == ple_layer) {
            tensor(b + "ple_key.weight", {width, hc_width}, T_Q4_K);
            tensor(b + "ple_value.weight", {width, width}, T_Q4_K);
            tensor(b + "ple_conv1d.weight", {conv_kernel, hc_width}, T_BF16);
            for (const char* norm : {"key", "query", "conv"})
                tensor(b + "ple_norm_" + norm + ".weight", {hc_width}, T_F32);
        }
    }
}

}  // namespace fnx::q35
