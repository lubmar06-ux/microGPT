#include "microgpt/serialization.hpp"

#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

namespace microgpt {

static void write_exact(std::ofstream& out, const void* data, std::size_t bytes) {
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!out) throw std::runtime_error("Failed while writing model bundle");
}

template <typename T>
static void write_value(std::ofstream& out, const T& value) {
    write_exact(out, &value, sizeof(T));
}

static void read_exact(std::ifstream& in, void* data, std::size_t bytes) {
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(bytes));
    if (!in) throw std::runtime_error("Failed while reading model bundle");
}

template <typename T>
static T read_value(std::ifstream& in) {
    T value{};
    read_exact(in, &value, sizeof(T));
    return value;
}

static void write_parameter(std::ofstream& out, const Parameter& p) {
    write_value(out, static_cast<std::int32_t>(p.rows));
    write_value(out, static_cast<std::int32_t>(p.cols));
    const std::uint64_t n = static_cast<std::uint64_t>(p.value.size());
    write_value(out, n);
    if (!p.value.empty()) write_exact(out, p.value.data(), sizeof(float) * p.value.size());
}

static void read_parameter(std::ifstream& in, Parameter& p) {
    const int rows = read_value<std::int32_t>(in);
    const int cols = read_value<std::int32_t>(in);
    const std::uint64_t n = read_value<std::uint64_t>(in);

    if (rows != p.rows || cols != p.cols || n != p.value.size()) {
        throw std::runtime_error("Model bundle parameter shape does not match initialized model");
    }
    if (!p.value.empty()) read_exact(in, p.value.data(), sizeof(float) * p.value.size());
    p.zero_grad();
    std::fill(p.adam_m.begin(), p.adam_m.end(), 0.0f);
    std::fill(p.adam_v.begin(), p.adam_v.end(), 0.0f);
}

void save_bundle(const std::string& path, const CharTokenizer& tokenizer, MicroGPT& model) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Could not create model bundle: " + path);

    char magic[16] = {};
    std::memcpy(magic, "MICROGPT_TRF_V1", 15);
    write_exact(out, magic, sizeof(magic));

    write_value(out, static_cast<std::int32_t>(model.config.context_length));
    write_value(out, static_cast<std::int32_t>(model.config.vocab_size));
    write_value(out, static_cast<std::int32_t>(model.config.embedding_size));
    write_value(out, static_cast<std::int32_t>(model.config.num_heads));
    write_value(out, static_cast<std::int32_t>(model.config.num_layers));
    write_value(out, static_cast<std::int32_t>(model.config.feedforward_size));

    const auto& vocab = tokenizer.vocabulary();
    const std::uint64_t vocab_n = static_cast<std::uint64_t>(vocab.size());
    write_value(out, vocab_n);
    if (!vocab.empty()) write_exact(out, vocab.data(), vocab.size());

    std::vector<Parameter*> params = model.parameters();
    write_value(out, static_cast<std::uint64_t>(params.size()));
    for (const Parameter* p : params) write_parameter(out, *p);
}

void load_bundle(const std::string& path, CharTokenizer& tokenizer, MicroGPT& model) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Could not open model bundle: " + path);

    char magic[16] = {};
    read_exact(in, magic, sizeof(magic));
    if (std::strncmp(magic, "MICROGPT_TRF_V1", 15) != 0) {
        throw std::runtime_error("Bad model bundle magic: " + path);
    }

    ModelConfig cfg;
    cfg.context_length = read_value<std::int32_t>(in);
    cfg.vocab_size = read_value<std::int32_t>(in);
    cfg.embedding_size = read_value<std::int32_t>(in);
    cfg.num_heads = read_value<std::int32_t>(in);
    cfg.num_layers = read_value<std::int32_t>(in);
    cfg.feedforward_size = read_value<std::int32_t>(in);
    cfg.validate();

    const std::uint64_t vocab_n = read_value<std::uint64_t>(in);
    std::vector<unsigned char> vocab(static_cast<std::size_t>(vocab_n));
    if (!vocab.empty()) read_exact(in, vocab.data(), vocab.size());
    tokenizer.set_vocabulary(std::move(vocab));

    if (tokenizer.vocab_size() != cfg.vocab_size) {
        throw std::runtime_error("Tokenizer vocabulary size does not match model config");
    }

    std::mt19937 rng(1);
    model.init(cfg, rng);

    std::vector<Parameter*> params = model.parameters();
    const std::uint64_t stored_count = read_value<std::uint64_t>(in);
    if (stored_count != params.size()) {
        throw std::runtime_error("Model bundle parameter count does not match model architecture");
    }

    for (Parameter* p : params) read_parameter(in, *p);
}

} // namespace microgpt
