#pragma once

#include <cstdint>
#include <string>

namespace microgpt {

struct ModelConfig {
    int context_length = 64;
    int vocab_size = 0;
    int embedding_size = 32;
    int num_heads = 2;
    int num_layers = 1;
    int feedforward_size = 128;

    void validate() const;
};

struct TrainConfig {
    int epochs = 25;
    int steps_per_epoch = 800;
    float learning_rate = 0.0015f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float epsilon = 1.0e-8f;
    float weight_decay = 0.01f;
    float grad_clip_norm = 1.0f;
    std::uint32_t seed = 1337;

    // Response-start weighting solves a real toy-training problem:
    // most response tokens teach "continue answer text", while only a few
    // tokens teach "start an answer from a prompt". Boosting the first N
    // response tokens makes prompt -> response behavior easier to learn.
    float response_start_boost = 5.0f;
    int response_start_boost_tokens = 48;

    // 0 means automatic compact logging. 1 means print every epoch.
    int log_every_epochs = 0;
};

struct GenerateConfig {
    int max_new_tokens = 300;
    int min_new_tokens = 24;
    float temperature = 0.8f;
    int top_k = 20;
    int max_repeat_run = 3;
    bool ban_unknown_token = true;
    std::uint32_t seed = 7331;
};

} // namespace microgpt
