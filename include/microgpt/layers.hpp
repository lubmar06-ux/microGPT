#pragma once

#include "microgpt/parameter.hpp"
#include "microgpt/tensor.hpp"

#include <random>
#include <vector>

namespace microgpt {

/**
 * Dense affine projection.
 *
 * Math:
 *   y = xW + b
 *
 * Shapes:
 *   x      : [rows, in_features]
 *   weight : [in_features, out_features]
 *   bias   : [1, out_features]
 *   y      : [rows, out_features]
 *
 * In this project the same layer type is used for Q/K/V projections,
 * attention output projection, feed-forward projections, and the LM head.
 */
class Linear {
public:
    Parameter weight;
    Parameter bias;

    Linear() = default;
    Linear(int in_features, int out_features);

    void init(int in_features, int out_features, std::mt19937& rng, float stddev);
    Tensor2D forward(const Tensor2D& x);
    Tensor2D backward(const Tensor2D& grad_output);
    std::vector<Parameter*> parameters();

private:
    Tensor2D last_input_;
};

/**
 * Per-token layer normalization.
 *
 * For each row independently:
 *   mean = average(x)
 *   var  = average((x - mean)^2)
 *   y    = ((x - mean) / sqrt(var + eps)) * gamma + beta
 *
 * Transformer blocks use pre-norm layout:
 *   x = x + sublayer(layer_norm(x))
 */
class LayerNorm {
public:
    Parameter gamma;
    Parameter beta;

    LayerNorm() = default;
    explicit LayerNorm(int features);

    void init(int features);
    Tensor2D forward(const Tensor2D& x);
    Tensor2D backward(const Tensor2D& grad_output);
    std::vector<Parameter*> parameters();

private:
    Tensor2D last_input_;
    Tensor2D normalized_;
    std::vector<float> inv_std_;
};

/**
 * Transformer feed-forward network applied independently to each token row.
 *
 * Math:
 *   y = GELU(xW1 + b1)W2 + b2
 *
 * Attention mixes information between positions. FeedForward then performs
 * nonlinear feature transformation inside each position.
 */
class FeedForward {
public:
    Linear fc1;
    Linear fc2;

    FeedForward() = default;
    FeedForward(int embedding_size, int hidden_size, std::mt19937& rng);

    void init(int embedding_size, int hidden_size, std::mt19937& rng);
    Tensor2D forward(const Tensor2D& x);
    Tensor2D backward(const Tensor2D& grad_output);
    std::vector<Parameter*> parameters();

private:
    Tensor2D pre_activation_;
    Tensor2D activated_;
};

/**
 * GPT-style causal multi-head self-attention.
 *
 * For each token position t:
 *   Q = xWq, K = xWk, V = xWv
 *   score[t, s] = dot(Q[t], K[s]) / sqrt(head_size), only for s <= t
 *   prob[t] = softmax(score[t])
 *   out[t] = sum_s prob[t, s] * V[s]
 *
 * The causal mask is the important GPT rule: a token can use the past and
 * itself, but never future tokens.
 */
class CausalSelfAttention {
public:
    int embedding_size = 0;
    int num_heads = 0;
    int head_size = 0;

    Linear q_proj;
    Linear k_proj;
    Linear v_proj;
    Linear out_proj;

    CausalSelfAttention() = default;
    CausalSelfAttention(int embedding, int heads, std::mt19937& rng);

    void init(int embedding, int heads, std::mt19937& rng);
    Tensor2D forward(const Tensor2D& x);
    Tensor2D backward(const Tensor2D& grad_output);
    std::vector<Parameter*> parameters();

private:
    int last_t_ = 0;
    Tensor2D q_;
    Tensor2D k_;
    Tensor2D v_;
    Tensor2D concat_;

    // Shape: [num_heads * T * T]. Only entries s <= t are meaningful.
    std::vector<float> attention_probs_;

    int prob_index(int h, int t, int s) const;
};

/**
 * One pre-norm Transformer block:
 *
 *   x1 = x  + attention(layer_norm_1(x))
 *   y  = x1 + feed_forward(layer_norm_2(x1))
 *
 * Residual additions preserve the old signal and add learned corrections.
 */
class TransformerBlock {
public:
    LayerNorm ln1;
    CausalSelfAttention attention;
    LayerNorm ln2;
    FeedForward feedforward;

    TransformerBlock() = default;
    TransformerBlock(int embedding, int heads, int ff_size, std::mt19937& rng);

    void init(int embedding, int heads, int ff_size, std::mt19937& rng);
    Tensor2D forward(const Tensor2D& x);
    Tensor2D backward(const Tensor2D& grad_output);
    std::vector<Parameter*> parameters();

private:
    Tensor2D input_;
    Tensor2D after_attention_;
};

} // namespace microgpt
