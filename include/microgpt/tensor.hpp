#pragma once

#include <cstddef>
#include <vector>

namespace microgpt {

/**
 * Minimal row-major 2D tensor.
 *
 * This project avoids a full tensor library so the math stays visible.
 * Element access uses:
 *   data[row * cols + col]
 */
struct Tensor2D {
    int rows = 0;
    int cols = 0;
    std::vector<float> data;

    Tensor2D() = default;
    Tensor2D(int r, int c, float fill = 0.0f);

    void resize(int r, int c, float fill = 0.0f);
    void fill(float value);

    float& operator()(int r, int c);
    float operator()(int r, int c) const;

    std::size_t size() const;
};

float gelu(float x);
float gelu_derivative(float x);
float dot_row_slice(const Tensor2D& a, int row_a, const Tensor2D& b, int row_b, int start, int count);
std::vector<float> softmax(const std::vector<float>& logits);

} // namespace microgpt
