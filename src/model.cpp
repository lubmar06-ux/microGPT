
// ============================================================================
// MICRO GPT GENERATION FLOW
// ============================================================================
//
// User prompt
//   ↓
// Tokenizer converts text into integer token IDs
//   ↓
// Token embeddings convert token IDs into vectors
//   ↓
// Position embeddings encode token order
//   ↓
// Transformer blocks process relationships between tokens
//   ↓
// Final hidden vector becomes vocabulary logits
//   ↓
// Sampler chooses next token
//   ↓
// Token appended to sequence
//   ↓
// Repeat autoregressively
//
// GPT models predict ONE NEXT TOKEN AT A TIME.
//
// ============================================================================

#include "microgpt/model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace microgpt {

MicroGPT::MicroGPT(const ModelConfig& cfg, std::mt19937& rng) {
    init(cfg, rng);
}

void MicroGPT::init(const ModelConfig& cfg, std::mt19937& rng) {
    cfg.validate();
    config = cfg;

    token_embedding.resize(config.vocab_size, config.embedding_size);
    position_embedding.resize(config.context_length, config.embedding_size);

    const float emb_std = 0.02f;
    token_embedding.random_normal(rng, emb_std);
    position_embedding.random_normal(rng, emb_std);

    blocks.clear();
    blocks.resize(config.num_layers);
    for (auto& block : blocks) {
        block.init(config.embedding_size, config.num_heads, config.feedforward_size, rng);
    }

    final_norm.init(config.embedding_size);
    lm_head.init(config.embedding_size, config.vocab_size, rng, 0.02f);
}

ForwardResult MicroGPT::forward(const std::vector<int>& tokens) {
    // Inference path: run the full sequence forward pass, then expose only the
    // final row. The final row predicts the next token after the whole prompt.
    ForwardSequenceResult seq = forward_sequence(tokens);

    ForwardResult result;
    result.logits.resize(config.vocab_size);
    const int last_pos = config.context_length - 1;
    for (int v = 0; v < config.vocab_size; ++v) {
        result.logits[v] = seq.logits(last_pos, v);
    }
    return result;
}

ForwardSequenceResult MicroGPT::forward_sequence(const std::vector<int>& tokens) {
    if (static_cast<int>(tokens.size()) != config.context_length) {
        throw std::runtime_error("MicroGPT::forward_sequence expects exactly context_length tokens");
    }

    last_tokens_ = tokens;
    embedded_.resize(config.context_length, config.embedding_size, 0.0f);

    // Token embedding + position embedding.
    //
    // Row t receives:
    //   learned vector for token[t] + learned vector for position t
    for (int t = 0; t < config.context_length; ++t) {
        int token = tokens[t];
        if (token < 0 || token >= config.vocab_size) token = 0;
        for (int c = 0; c < config.embedding_size; ++c) {
            embedded_(t, c) = token_embedding(token, c) + position_embedding(t, c);
        }
    }

    Tensor2D x = embedded_;
    for (auto& block : blocks) {
        x = block.forward(x);
    }

    last_final_norm_ = final_norm.forward(x);
    last_hidden_ = last_final_norm_;

    // Training path: produce vocabulary logits for every row, not only the last
    // row. Row t predicts the token that follows input row t.
    ForwardSequenceResult result;
    result.logits = lm_head.forward(last_hidden_);
    return result;
}

float MicroGPT::backward_from_logits(const std::vector<float>& grad_logits) {
    if (static_cast<int>(grad_logits.size()) != config.vocab_size) {
        throw std::runtime_error("MicroGPT::backward_from_logits vocab mismatch");
    }

    Tensor2D grad_logits2d(config.context_length, config.vocab_size, 0.0f);
    const int last_pos = config.context_length - 1;
    for (int v = 0; v < config.vocab_size; ++v) grad_logits2d(last_pos, v) = grad_logits[v];

    return backward_from_sequence_logits(grad_logits2d);
}

float MicroGPT::backward_from_sequence_logits(const Tensor2D& grad_logits) {
    if (grad_logits.rows != config.context_length || grad_logits.cols != config.vocab_size) {
        throw std::runtime_error("MicroGPT::backward_from_sequence_logits shape mismatch");
    }

    Tensor2D d_final_norm = lm_head.backward(grad_logits);

    Tensor2D dx = final_norm.backward(d_final_norm);
    for (int i = static_cast<int>(blocks.size()) - 1; i >= 0; --i) {
        dx = blocks[static_cast<std::size_t>(i)].backward(dx);
    }

    // Embedding backward: x = token_embedding[token] + position_embedding[position]
    for (int t = 0; t < config.context_length; ++t) {
        int token = last_tokens_[t];
        if (token < 0 || token >= config.vocab_size) token = 0;
        for (int c = 0; c < config.embedding_size; ++c) {
            token_embedding.grad[static_cast<std::size_t>(token) * config.embedding_size + c] += dx(t, c);
            position_embedding.grad[static_cast<std::size_t>(t) * config.embedding_size + c] += dx(t, c);
        }
    }

    return 0.0f;
}

std::vector<Parameter*> MicroGPT::parameters() {
    std::vector<Parameter*> p;
    p.push_back(&token_embedding);
    p.push_back(&position_embedding);
    for (auto& block : blocks) {
        auto bp = block.parameters();
        p.insert(p.end(), bp.begin(), bp.end());
    }
    for (auto* x : final_norm.parameters()) p.push_back(x);
    for (auto* x : lm_head.parameters()) p.push_back(x);
    return p;
}

void MicroGPT::zero_grad() {
    zero_all_gradients(parameters());
}

std::vector<float> softmax_logits(const std::vector<float>& logits) {
    return softmax(logits);
}

float cross_entropy_loss_and_grad(
    const std::vector<float>& logits,
    int target,
    std::vector<float>& grad_logits
) {
    if (target < 0 || target >= static_cast<int>(logits.size())) {
        throw std::runtime_error("cross_entropy_loss_and_grad target out of range");
    }

    std::vector<float> probs = softmax_logits(logits);
    grad_logits = probs;
    grad_logits[target] -= 1.0f;

    const float p = std::max(probs[target], 1.0e-12f);
    return -std::log(p);
}

} // namespace microgpt
