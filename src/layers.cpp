
// ============================================================================
// TRANSFORMER FLOW OVERVIEW
// ============================================================================
//
// Each transformer block performs:
//
// Input Tensor
//   ↓
// LayerNorm
//   ↓
// Causal Self Attention
//   ↓
// Residual Add (input + attention_output)
//   ↓
// LayerNorm
//   ↓
// FeedForward MLP
//   ↓
// Residual Add
//   ↓
// Output Tensor
//
// Attention allows tokens to exchange information with previous tokens.
//
// Residual connections help gradients flow through deep networks.
//
// LayerNorm stabilizes activations during training.
//
// ============================================================================

#include "microgpt/layers.hpp"
#include "microgpt/opencl_backend.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace microgpt {

Linear::Linear(int in_features, int out_features) {
    weight.resize(in_features, out_features);
    bias.resize(1, out_features);
}

void Linear::init(int in_features, int out_features, std::mt19937& rng, float stddev) {
    weight.resize(in_features, out_features);
    bias.resize(1, out_features);
    weight.random_normal(rng, stddev);
    bias.fill(0.0f);
}

Tensor2D Linear::forward(const Tensor2D& x) {
    if (x.cols != weight.rows) throw std::runtime_error("Linear::forward shape mismatch");

    // Save the input for backpropagation. Even when the forward multiply runs on
    // OpenCL, the educational backward pass still uses the CPU-side cached input.
    last_input_ = x;

    Tensor2D y;
    if (try_linear_forward_opencl(x, weight, bias, y)) {
        return y;
    }

    // CPU reference formula:
    //   y[r, o] = bias[o] + sum_i x[r, i] * weight[i, o]
    // This is the same dense projection used for Q/K/V, attention output,
    // feed-forward layers, and final vocabulary logits.
    y.resize(x.rows, weight.cols, 0.0f);
    for (int r = 0; r < x.rows; ++r) {
        for (int o = 0; o < weight.cols; ++o) {
            float sum = bias(0, o);
            for (int i = 0; i < x.cols; ++i) {
                sum += x(r, i) * weight(i, o);
            }
            y(r, o) = sum;
        }
    }
    return y;
}

Tensor2D Linear::backward(const Tensor2D& grad_output) {
    if (grad_output.rows != last_input_.rows || grad_output.cols != weight.cols) {
        throw std::runtime_error("Linear::backward shape mismatch");
    }

    // OpenCL acceleration path.
    //
    // Forward-only OpenCL was not enough for training speed because backpropagation
    // still spent most of its time in dense-layer gradient math. This path moves
    // the three Linear::backward matrix operations to the selected OpenCL device:
    //   grad_input  = grad_output * W^T
    //   grad_weight = input^T * grad_output
    //   grad_bias   = sum_rows(grad_output)
    //
    // The resulting gradient vectors are copied back and accumulated into the
    // normal Parameter::grad buffers so the rest of the educational optimizer
    // code stays unchanged and readable.
    Tensor2D grad_input;
    std::vector<float> grad_weight_delta;
    std::vector<float> grad_bias_delta;
    if (try_linear_backward_opencl(last_input_, grad_output, weight, grad_input, grad_weight_delta, grad_bias_delta)) {
        for (std::size_t i = 0; i < weight.grad.size(); ++i) {
            weight.grad[i] += grad_weight_delta[i];
        }
        for (std::size_t i = 0; i < bias.grad.size(); ++i) {
            bias.grad[i] += grad_bias_delta[i];
        }
        return grad_input;
    }

    // CPU reference implementation. This is deliberately straightforward:
    // every upstream gradient value contributes to:
    //   1) the bias gradient for its output column,
    //   2) the weight gradient for every input feature,
    //   3) the gradient flowing back into the previous layer.
    grad_input.resize(last_input_.rows, last_input_.cols, 0.0f);

    for (int r = 0; r < last_input_.rows; ++r) {
        for (int o = 0; o < weight.cols; ++o) {
            const float go = grad_output(r, o);
            bias.grad[static_cast<std::size_t>(o)] += go;
            for (int i = 0; i < last_input_.cols; ++i) {
                weight.grad[static_cast<std::size_t>(i) * weight.cols + o] += last_input_(r, i) * go;
                grad_input(r, i) += weight(i, o) * go;
            }
        }
    }

    return grad_input;
}

std::vector<Parameter*> Linear::parameters() {
    return {&weight, &bias};
}

LayerNorm::LayerNorm(int features) {
    init(features);
}

void LayerNorm::init(int features) {
    gamma.resize(1, features);
    beta.resize(1, features);
    gamma.fill(1.0f);
    beta.fill(0.0f);
}

Tensor2D LayerNorm::forward(const Tensor2D& x) {
    if (x.cols != gamma.cols) throw std::runtime_error("LayerNorm::forward shape mismatch");

    last_input_ = x;
    normalized_.resize(x.rows, x.cols, 0.0f);
    inv_std_.assign(x.rows, 0.0f);
    Tensor2D y(x.rows, x.cols, 0.0f);

    constexpr float eps = 1.0e-5f;
    for (int r = 0; r < x.rows; ++r) {
        float mean = 0.0f;
        for (int c = 0; c < x.cols; ++c) mean += x(r, c);
        mean /= static_cast<float>(x.cols);

        float var = 0.0f;
        for (int c = 0; c < x.cols; ++c) {
            const float d = x(r, c) - mean;
            var += d * d;
        }
        var /= static_cast<float>(x.cols);

        const float inv = 1.0f / std::sqrt(var + eps);
        inv_std_[r] = inv;

        for (int c = 0; c < x.cols; ++c) {
            const float n = (x(r, c) - mean) * inv;
            normalized_(r, c) = n;
            y(r, c) = n * gamma(0, c) + beta(0, c);
        }
    }

    return y;
}

Tensor2D LayerNorm::backward(const Tensor2D& grad_output) {
    if (grad_output.rows != last_input_.rows || grad_output.cols != last_input_.cols) {
        throw std::runtime_error("LayerNorm::backward shape mismatch");
    }

    Tensor2D grad_input(last_input_.rows, last_input_.cols, 0.0f);
    const float inv_n = 1.0f / static_cast<float>(last_input_.cols);

    for (int r = 0; r < last_input_.rows; ++r) {
        float sum_dxhat = 0.0f;
        float sum_dxhat_xhat = 0.0f;

        for (int c = 0; c < last_input_.cols; ++c) {
            gamma.grad[static_cast<std::size_t>(c)] += grad_output(r, c) * normalized_(r, c);
            beta.grad[static_cast<std::size_t>(c)] += grad_output(r, c);

            const float dxhat = grad_output(r, c) * gamma(0, c);
            sum_dxhat += dxhat;
            sum_dxhat_xhat += dxhat * normalized_(r, c);
        }

        for (int c = 0; c < last_input_.cols; ++c) {
            const float dxhat = grad_output(r, c) * gamma(0, c);
            grad_input(r, c) = inv_n * inv_std_[r] *
                (static_cast<float>(last_input_.cols) * dxhat - sum_dxhat - normalized_(r, c) * sum_dxhat_xhat);
        }
    }

    return grad_input;
}

std::vector<Parameter*> LayerNorm::parameters() {
    return {&gamma, &beta};
}

FeedForward::FeedForward(int embedding_size, int hidden_size, std::mt19937& rng) {
    init(embedding_size, hidden_size, rng);
}

void FeedForward::init(int embedding_size, int hidden_size, std::mt19937& rng) {
    fc1.init(embedding_size, hidden_size, rng, std::sqrt(2.0f / static_cast<float>(embedding_size)));
    fc2.init(hidden_size, embedding_size, rng, std::sqrt(2.0f / static_cast<float>(hidden_size)));
}

Tensor2D FeedForward::forward(const Tensor2D& x) {
    pre_activation_ = fc1.forward(x);
    activated_.resize(pre_activation_.rows, pre_activation_.cols, 0.0f);
    for (int r = 0; r < pre_activation_.rows; ++r) {
        for (int c = 0; c < pre_activation_.cols; ++c) {
            activated_(r, c) = gelu(pre_activation_(r, c));
        }
    }
    return fc2.forward(activated_);
}

Tensor2D FeedForward::backward(const Tensor2D& grad_output) {
    Tensor2D d_activated = fc2.backward(grad_output);
    Tensor2D d_pre(pre_activation_.rows, pre_activation_.cols, 0.0f);
    for (int r = 0; r < pre_activation_.rows; ++r) {
        for (int c = 0; c < pre_activation_.cols; ++c) {
            d_pre(r, c) = d_activated(r, c) * gelu_derivative(pre_activation_(r, c));
        }
    }
    return fc1.backward(d_pre);
}

std::vector<Parameter*> FeedForward::parameters() {
    auto a = fc1.parameters();
    auto b = fc2.parameters();
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

CausalSelfAttention::CausalSelfAttention(int embedding, int heads, std::mt19937& rng) {
    init(embedding, heads, rng);
}

void CausalSelfAttention::init(int embedding, int heads, std::mt19937& rng) {
    if (heads <= 0 || embedding % heads != 0) {
        throw std::runtime_error("CausalSelfAttention requires embedding_size divisible by num_heads");
    }
    embedding_size = embedding;
    num_heads = heads;
    head_size = embedding / heads;
    const float stddev = 1.0f / std::sqrt(static_cast<float>(embedding));
    q_proj.init(embedding, embedding, rng, stddev);
    k_proj.init(embedding, embedding, rng, stddev);
    v_proj.init(embedding, embedding, rng, stddev);
    out_proj.init(embedding, embedding, rng, stddev);
}

int CausalSelfAttention::prob_index(int h, int t, int s) const {
    return (h * last_t_ + t) * last_t_ + s;
}

Tensor2D CausalSelfAttention::forward(const Tensor2D& x) {
    if (x.cols != embedding_size) throw std::runtime_error("CausalSelfAttention::forward shape mismatch");
    last_t_ = x.rows;

    q_ = q_proj.forward(x);
    k_ = k_proj.forward(x);
    v_ = v_proj.forward(x);
    concat_.resize(x.rows, embedding_size, 0.0f);
    attention_probs_.assign(static_cast<std::size_t>(num_heads) * x.rows * x.rows, 0.0f);

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_size));

    for (int h = 0; h < num_heads; ++h) {
        const int offset = h * head_size;
        for (int t = 0; t < x.rows; ++t) {
            std::vector<float> scores(t + 1, 0.0f);
            for (int s = 0; s <= t; ++s) {
                scores[s] = dot_row_slice(q_, t, k_, s, offset, head_size) * scale;
            }
            std::vector<float> probs = softmax(scores);
            for (int s = 0; s <= t; ++s) {
                attention_probs_[prob_index(h, t, s)] = probs[s];
            }

            for (int d = 0; d < head_size; ++d) {
                float sum = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    sum += attention_probs_[prob_index(h, t, s)] * v_(s, offset + d);
                }
                concat_(t, offset + d) = sum;
            }
        }
    }

    return out_proj.forward(concat_);
}

Tensor2D CausalSelfAttention::backward(const Tensor2D& grad_output) {
    Tensor2D d_concat = out_proj.backward(grad_output);
    Tensor2D d_q(last_t_, embedding_size, 0.0f);
    Tensor2D d_k(last_t_, embedding_size, 0.0f);
    Tensor2D d_v(last_t_, embedding_size, 0.0f);

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_size));

    for (int h = 0; h < num_heads; ++h) {
        const int offset = h * head_size;
        for (int t = 0; t < last_t_; ++t) {
            std::vector<float> d_probs(t + 1, 0.0f);

            for (int s = 0; s <= t; ++s) {
                for (int d = 0; d < head_size; ++d) {
                    d_v(s, offset + d) += attention_probs_[prob_index(h, t, s)] * d_concat(t, offset + d);
                    d_probs[s] += d_concat(t, offset + d) * v_(s, offset + d);
                }
            }

            float dot_dp_p = 0.0f;
            for (int s = 0; s <= t; ++s) {
                dot_dp_p += d_probs[s] * attention_probs_[prob_index(h, t, s)];
            }

            for (int s = 0; s <= t; ++s) {
                const float p = attention_probs_[prob_index(h, t, s)];
                const float d_score = p * (d_probs[s] - dot_dp_p);

                for (int d = 0; d < head_size; ++d) {
                    d_q(t, offset + d) += d_score * k_(s, offset + d) * scale;
                    d_k(s, offset + d) += d_score * q_(t, offset + d) * scale;
                }
            }
        }
    }

    Tensor2D dx_q = q_proj.backward(d_q);
    Tensor2D dx_k = k_proj.backward(d_k);
    Tensor2D dx_v = v_proj.backward(d_v);

    Tensor2D dx(last_t_, embedding_size, 0.0f);
    for (int r = 0; r < dx.rows; ++r) {
        for (int c = 0; c < dx.cols; ++c) {
            dx(r, c) = dx_q(r, c) + dx_k(r, c) + dx_v(r, c);
        }
    }
    return dx;
}

std::vector<Parameter*> CausalSelfAttention::parameters() {
    std::vector<Parameter*> p;
    for (auto* x : q_proj.parameters()) p.push_back(x);
    for (auto* x : k_proj.parameters()) p.push_back(x);
    for (auto* x : v_proj.parameters()) p.push_back(x);
    for (auto* x : out_proj.parameters()) p.push_back(x);
    return p;
}

TransformerBlock::TransformerBlock(int embedding, int heads, int ff_size, std::mt19937& rng) {
    init(embedding, heads, ff_size, rng);
}

void TransformerBlock::init(int embedding, int heads, int ff_size, std::mt19937& rng) {
    ln1.init(embedding);
    attention.init(embedding, heads, rng);
    ln2.init(embedding);
    feedforward.init(embedding, ff_size, rng);
}

Tensor2D TransformerBlock::forward(const Tensor2D& x) {
    input_ = x;
    Tensor2D norm1 = ln1.forward(x);
    Tensor2D attn = attention.forward(norm1);

    after_attention_.resize(x.rows, x.cols, 0.0f);
    for (int r = 0; r < x.rows; ++r) {
        for (int c = 0; c < x.cols; ++c) {
            after_attention_(r, c) = x(r, c) + attn(r, c);
        }
    }

    Tensor2D norm2 = ln2.forward(after_attention_);
    Tensor2D ff = feedforward.forward(norm2);

    Tensor2D out(x.rows, x.cols, 0.0f);
    for (int r = 0; r < x.rows; ++r) {
        for (int c = 0; c < x.cols; ++c) {
            out(r, c) = after_attention_(r, c) + ff(r, c);
        }
    }
    return out;
}

Tensor2D TransformerBlock::backward(const Tensor2D& grad_output) {
    // out = after_attention + feedforward(ln2(after_attention))
    Tensor2D d_after = grad_output;
    Tensor2D d_ff = feedforward.backward(grad_output);
    Tensor2D d_ln2 = ln2.backward(d_ff);
    for (int r = 0; r < d_after.rows; ++r) {
        for (int c = 0; c < d_after.cols; ++c) {
            d_after(r, c) += d_ln2(r, c);
        }
    }

    // after_attention = input + attention(ln1(input))
    Tensor2D d_input = d_after;
    Tensor2D d_attn = attention.backward(d_after);
    Tensor2D d_ln1 = ln1.backward(d_attn);
    for (int r = 0; r < d_input.rows; ++r) {
        for (int c = 0; c < d_input.cols; ++c) {
            d_input(r, c) += d_ln1(r, c);
        }
    }

    return d_input;
}

std::vector<Parameter*> TransformerBlock::parameters() {
    std::vector<Parameter*> p;
    for (auto* x : ln1.parameters()) p.push_back(x);
    for (auto* x : attention.parameters()) p.push_back(x);
    for (auto* x : ln2.parameters()) p.push_back(x);
    for (auto* x : feedforward.parameters()) p.push_back(x);
    return p;
}

} // namespace microgpt
