#pragma once

#include "microgpt/model.hpp"
#include "microgpt/tokenizer.hpp"

#include <string>

namespace microgpt {

void save_bundle(const std::string& path, const CharTokenizer& tokenizer, MicroGPT& model);
void load_bundle(const std::string& path, CharTokenizer& tokenizer, MicroGPT& model);

} // namespace microgpt
