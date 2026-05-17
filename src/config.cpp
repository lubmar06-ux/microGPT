#include "microgpt/config.hpp"

#include <stdexcept>

namespace microgpt {

void ModelConfig::validate() const {
    if (context_length <= 0) throw std::runtime_error("context_length must be positive");
    if (vocab_size <= 1) throw std::runtime_error("vocab_size must be greater than 1");
    if (embedding_size <= 0) throw std::runtime_error("embedding_size must be positive");
    if (num_heads <= 0) throw std::runtime_error("num_heads must be positive");
    if (embedding_size % num_heads != 0) throw std::runtime_error("embedding_size must be divisible by num_heads");
    if (num_layers <= 0) throw std::runtime_error("num_layers must be positive");
    if (feedforward_size <= 0) throw std::runtime_error("feedforward_size must be positive");
}

} // namespace microgpt
