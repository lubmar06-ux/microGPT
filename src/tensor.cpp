#include "microgpt/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace microgpt {

Tensor2D::Tensor2D(int r, int c, float fill_value) {
    resize(r, c, fill_value);
}

void Tensor2D::resize(int r, int c, float fill_value) {
    if (r < 0 || c < 0) {
        throw std::runtime_error("Tensor2D cannot have negative shape");
    }
    rows = r;
    cols = c;
    data.assign(static_cast<std::size_t>(r) * c, fill_value);
}

void Tensor2D::fill(float value) {
    std::fill(data.begin(), data.end(), value);
}

float& Tensor2D::operator()(int r, int c) {
    return data[static_cast<std::size_t>(r) * cols + c];
}

float Tensor2D::operator()(int r, int c) const {
    return data[static_cast<std::size_t>(r) * cols + c];
}

std::size_t Tensor2D::size() const {
    return data.size();
}

float gelu(float x) {
    constexpr float k = 0.7978845608028654f; // sqrt(2/pi)
    constexpr float c = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(k * (x + c * x * x * x)));
}

float gelu_derivative(float x) {
    constexpr float k = 0.7978845608028654f;
    constexpr float c = 0.044715f;
    const float x3 = x * x * x;
    const float inner = k * (x + c * x3);
    const float t = std::tanh(inner);
    const float sech2 = 1.0f - t * t;
    const float inner_derivative = k * (1.0f + 3.0f * c * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * sech2 * inner_derivative;
}

float dot_row_slice(const Tensor2D& a, int row_a, const Tensor2D& b, int row_b, int start, int count) {
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        sum += a(row_a, start + i) * b(row_b, start + i);
    }
    return sum;
}

std::vector<float> softmax(const std::vector<float>& logits) {
    if (logits.empty()) return {};

    float max_logit = -std::numeric_limits<float>::infinity();
    for (float v : logits) max_logit = std::max(max_logit, v);

    std::vector<float> probs(logits.size(), 0.0f);
    float sum = 0.0f;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - max_logit);
        sum += probs[i];
    }

    if (sum <= 0.0f || !std::isfinite(sum)) {
        const float uniform = 1.0f / static_cast<float>(logits.size());
        std::fill(probs.begin(), probs.end(), uniform);
        return probs;
    }

    for (float& p : probs) p /= sum;
    return probs;
}

} // namespace microgpt
