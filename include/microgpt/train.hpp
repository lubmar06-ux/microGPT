#pragma once

#include "microgpt/config.hpp"
#include "microgpt/model.hpp"
#include "microgpt/tokenizer.hpp"

#include <random>
#include <string>
#include <vector>

namespace microgpt {

std::string read_file(const std::string& path);

// Converts human-readable dataset tags such as <PROMPT> and <RESPONSE>
// into invisible single-byte control tokens.
//
// Why this matters:
// With a char-level tokenizer, literal XML-like tags are just normal text.
// If the model is trained on visible tags, it learns that tags are valid output
// and may generate <RESPONSE> or <PROMPT> inside the answer.
std::string normalize_prompt_response_corpus(const std::string& corpus);

std::vector<int> make_context_window(
    const std::vector<int>& tokens,
    int target_position,
    int context_length,
    int pad_id
);

void train_from_tokens(
    MicroGPT& model,
    const std::vector<int>& tokens,
    const CharTokenizer& tokenizer,
    const TrainConfig& train_cfg
);

int sample_next_token(
    const std::vector<float>& logits,
    float temperature,
    int top_k,
    int pad_id,
    std::mt19937& rng
);

std::string generate_response(
    MicroGPT& model,
    const CharTokenizer& tokenizer,
    const std::string& prompt,
    const GenerateConfig& gen_cfg
);

} // namespace microgpt
