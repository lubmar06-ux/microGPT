#pragma once

#include <random>
#include <vector>

namespace microgpt {

struct Parameter {
    int rows = 0;
    int cols = 0;
    std::vector<float> value;
    std::vector<float> grad;
    std::vector<float> adam_m;
    std::vector<float> adam_v;

    Parameter() = default;
    Parameter(int r, int c);

    void resize(int r, int c);
    void zero_grad();
    void fill(float v);
    void random_normal(std::mt19937& rng, float stddev);
    void random_uniform(std::mt19937& rng, float low, float high);

    float& operator()(int r, int c);
    float operator()(int r, int c) const;
};

struct AdamWOptions {
    float learning_rate = 0.0015f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float epsilon = 1.0e-8f;
    float weight_decay = 0.01f;
};

void adamw_update(Parameter& p, const AdamWOptions& opt, int step);
float global_grad_norm(const std::vector<Parameter*>& params);
void clip_global_grad_norm(const std::vector<Parameter*>& params, float max_norm);
void zero_all_gradients(const std::vector<Parameter*>& params);

} // namespace microgpt
