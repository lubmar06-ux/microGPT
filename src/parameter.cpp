#include "microgpt/parameter.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace microgpt {

Parameter::Parameter(int r, int c) {
    resize(r, c);
}

void Parameter::resize(int r, int c) {
    if (r < 0 || c < 0) throw std::runtime_error("Parameter cannot have negative shape");
    rows = r;
    cols = c;
    const std::size_t n = static_cast<std::size_t>(r) * c;
    value.assign(n, 0.0f);
    grad.assign(n, 0.0f);
    adam_m.assign(n, 0.0f);
    adam_v.assign(n, 0.0f);
}

void Parameter::zero_grad() {
    std::fill(grad.begin(), grad.end(), 0.0f);
}

void Parameter::fill(float v) {
    std::fill(value.begin(), value.end(), v);
}

void Parameter::random_normal(std::mt19937& rng, float stddev) {
    std::normal_distribution<float> dist(0.0f, stddev);
    for (float& x : value) x = dist(rng);
}

void Parameter::random_uniform(std::mt19937& rng, float low, float high) {
    std::uniform_real_distribution<float> dist(low, high);
    for (float& x : value) x = dist(rng);
}

float& Parameter::operator()(int r, int c) {
    return value[static_cast<std::size_t>(r) * cols + c];
}

float Parameter::operator()(int r, int c) const {
    return value[static_cast<std::size_t>(r) * cols + c];
}

void adamw_update(Parameter& p, const AdamWOptions& opt, int step) {
    const float one_minus_b1_power = 1.0f - std::pow(opt.beta1, static_cast<float>(step));
    const float one_minus_b2_power = 1.0f - std::pow(opt.beta2, static_cast<float>(step));

    for (std::size_t i = 0; i < p.value.size(); ++i) {
        const float g = p.grad[i];
        p.adam_m[i] = opt.beta1 * p.adam_m[i] + (1.0f - opt.beta1) * g;
        p.adam_v[i] = opt.beta2 * p.adam_v[i] + (1.0f - opt.beta2) * g * g;

        const float m_hat = p.adam_m[i] / one_minus_b1_power;
        const float v_hat = p.adam_v[i] / one_minus_b2_power;

        p.value[i] -= opt.learning_rate * (m_hat / (std::sqrt(v_hat) + opt.epsilon));
        if (opt.weight_decay > 0.0f) {
            p.value[i] -= opt.learning_rate * opt.weight_decay * p.value[i];
        }
    }
}

float global_grad_norm(const std::vector<Parameter*>& params) {
    double sum_sq = 0.0;
    for (const Parameter* p : params) {
        for (float g : p->grad) {
            sum_sq += static_cast<double>(g) * g;
        }
    }
    return static_cast<float>(std::sqrt(sum_sq));
}

void clip_global_grad_norm(const std::vector<Parameter*>& params, float max_norm) {
    if (max_norm <= 0.0f) return;
    const float norm = global_grad_norm(params);
    if (norm <= max_norm || norm <= 1.0e-12f) return;

    const float scale = max_norm / norm;
    for (Parameter* p : params) {
        for (float& g : p->grad) g *= scale;
    }
}

void zero_all_gradients(const std::vector<Parameter*>& params) {
    for (Parameter* p : params) p->zero_grad();
}

} // namespace microgpt
