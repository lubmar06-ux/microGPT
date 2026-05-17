#pragma once

#include "microgpt/config.hpp"
#include "microgpt/layers.hpp"

#include <random>
#include <vector>

namespace microgpt {

struct ForwardResult {
    // One score per vocabulary item. These are raw logits, not probabilities.
    std::vector<float> logits;
};

struct ForwardSequenceResult {
    // Logits for every position in the context window.
    // Shape: [context_length, vocab_size].
    // Row t predicts the token immediately after input position t.
    Tensor2D logits;
};

/**
 * Tiny GPT-style language model.
 *
 * Forward data flow:
 *   token ids
 *     -> token_embedding + position_embedding
 *     -> TransformerBlock(s)
 *     -> final LayerNorm
 *     -> last row only
 *     -> LM head
 *     -> next-token logits
 *
 * The model predicts exactly one next token per forward() call. Generation is
 * autoregressive: call forward(), sample one token, append it, repeat.
 */
class MicroGPT {
public:
    ModelConfig config;
    Parameter token_embedding;
    Parameter position_embedding;
    std::vector<TransformerBlock> blocks;
    LayerNorm final_norm;
    Linear lm_head;

    MicroGPT() = default;
    MicroGPT(const ModelConfig& cfg, std::mt19937& rng);

    void init(const ModelConfig& cfg, std::mt19937& rng);

    ForwardResult forward(const std::vector<int>& tokens);

    // Training-oriented forward pass. Unlike forward(), this returns logits for
    // every position in the context window, not just the final row.
    //
    // Why it matters:
    // The old trainer used one full Transformer pass to train one target token.
    // This method lets one pass train many next-token targets from the same
    // window, which is closer to how real GPT training is organized.
    ForwardSequenceResult forward_sequence(const std::vector<int>& tokens);

    float backward_from_logits(const std::vector<float>& grad_logits);

    // Backpropagates gradients from all context rows. The gradient tensor shape
    // must be [context_length, vocab_size]. Rows with no supervised target can
    // be left as zeros.
    float backward_from_sequence_logits(const Tensor2D& grad_logits);

    std::vector<Parameter*> parameters();
    void zero_grad();

private:
    std::vector<int> last_tokens_;
    Tensor2D embedded_;
    Tensor2D last_hidden_;
    Tensor2D last_final_norm_;
};

std::vector<float> softmax_logits(const std::vector<float>& logits);

/**
 * Cross-entropy for one next-token prediction.
 *
 * loss = -log(softmax(logits)[target])
 * gradient wrt logits = softmax(logits) - one_hot(target)
 */
float cross_entropy_loss_and_grad(
    const std::vector<float>& logits,
    int target,
    std::vector<float>& grad_logits
);

} // namespace microgpt
