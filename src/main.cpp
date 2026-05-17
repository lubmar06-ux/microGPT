// ============================================================================
// CLI ENTRY POINT
// ============================================================================
//
// This file handles:
//
// - parsing command-line arguments
// - loading optional experiment configuration files
// - selecting CPU/OpenCL backend
// - loading datasets
// - creating/loading model
// - training loop startup
// - generation requests
//
// Configuration precedence:
//
//   built-in defaults
//     -> --config experiment.cfg
//     -> explicit CLI flags
//
// This means a user can keep a reusable experiment file, then override one or
// two values from the terminal while testing hypotheses.
//
// The heavy neural-network math lives in:
//   layers.cpp
//   model.cpp
//   train.cpp
//
// ============================================================================

#include "microgpt/config.hpp"
#include "microgpt/model.hpp"
#include "microgpt/opencl_backend.hpp"
#include "microgpt/serialization.hpp"
#include "microgpt/tokenizer.hpp"
#include "microgpt/train.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

using microgpt::CharTokenizer;
using microgpt::GenerateConfig;
using microgpt::MicroGPT;
using microgpt::ModelConfig;
using microgpt::TrainConfig;

struct CliArgs {
    bool train = false;
    bool list_opencl = false;
    bool use_opencl = false;
    bool print_config = false;
    int opencl_platform = 0;
    int opencl_device = 0;

    std::string config_path;
    std::string train_path;
    std::string save_path;
    std::string load_path;
    std::string prompt = "moon";

    ModelConfig model;
    TrainConfig train_cfg;
    GenerateConfig gen_cfg;
};

static std::string trim(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

static std::string lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

static std::string unquote(std::string s) {
    s = trim(std::move(s));
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

static void print_help() {
    std::cout <<
R"HELP(MicroGPT Transformer Gremlin

Usage:
  microgpt --config configs/default_experiment.cfg --train data/tiny_poems.txt --save gremlin.mgpt --prompt moon
  microgpt --load gremlin.mgpt --prompt "rust station"

Main options:
  --config PATH      Load experiment config file. CLI flags override config values.
  --print-config     Print effective config after applying --config and CLI overrides.
  --train PATH       Train from a raw text corpus.
  --save PATH        Save model bundle after training.
  --load PATH        Load model bundle.
  --prompt TEXT      Prompt used for generation.

Compute backend options:
  --backend cpu      Use CPU reference backend. Default.
  --backend opencl   Use optional OpenCL backend for dense Linear::forward math.
  --list-opencl      Print discovered OpenCL platforms/devices and exit.
  --opencl-platform N Select OpenCL platform index. Default: 0
  --opencl-device N   Select OpenCL device index inside platform. Default: 0

Model options used when training from scratch:
  --context N        Context length. Default: 64
  --embed N          Embedding size. Default: 32
  --heads N          Attention heads. Default: 2
  --layers N         Transformer blocks. Default: 1
  --ff N             Feed-forward hidden size. Default: 128

Training options:
  --epochs N         Default: 25
  --steps N          Sequence windows per epoch. Default: 80 in default config
  --lr X             AdamW learning rate. Default: 0.0015
  --weight-decay X   AdamW weight decay. Default: 0.01
  --grad-clip X      Global gradient clipping norm. Default: 1.0
  --log-every N      Print every N epochs. Default: automatic compact logging.
  --response-boost X Weight multiplier for first answer tokens. Default: 5.0
  --response-boost-tokens N Number of answer-start tokens to boost. Default: 48
  --seed N           Training seed. Default: 1337

Generation options:
  --max-new N        Max generated characters. Default: 300
  --min-new N        Do not allow response-end before N generated chars. Default: 24
  --temperature X    Sampling temperature. Default: 0.8
  --top-k N          Top-k sampling. Default: 20
  --max-repeat-run N Ban a char after N exact repeats. Default: 3
  --gen-seed N       Generation seed. Default: 7331

Notes:
  Training corpora may use visible <PROMPT>/<RESPONSE> tags. New models convert
  those tags into invisible control tokens before training so generated responses
  do not contain dataset markup.

  If --load and --train are both used, the loaded tokenizer/model are continued on the new corpus.
  New characters absent from the loaded tokenizer become '?'.
  Training uses bounded sequence-window multi-target learning: one step trains
  many next-token rows, but windows are clipped to a single prompt/response
  example and may be left-padded to match generation. This prevents training
  from leaking context across examples and fixes the old train/generate mismatch.

  OpenCL acceleration is partial but stronger than the first backend: dense Linear
  forward/backward math runs on OpenCL with reusable buffers. Attention internals,
  LayerNorm, sampling, gradient clipping, and AdamW remain CPU-side for readability.
)HELP";
}

static std::string require_value(int& i, int argc, char** argv, const std::string& flag) {
    if (i + 1 >= argc) throw std::runtime_error("Missing value after " + flag);
    return argv[++i];
}

static std::string find_config_path(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--config") {
            if (i + 1 >= argc) throw std::runtime_error("Missing value after --config");
            return argv[i + 1];
        }
    }
    return {};
}

static void apply_config_value(CliArgs& args, const std::string& section_raw, const std::string& key_raw, const std::string& value_raw) {
    const std::string section = lower_copy(trim(section_raw));
    const std::string key = lower_copy(trim(key_raw));
    const std::string value = unquote(value_raw);

    const auto as_int = [&]() { return std::stoi(value); };
    const auto as_uint = [&]() { return static_cast<std::uint32_t>(std::stoul(value)); };
    const auto as_float = [&]() { return std::stof(value); };
    const auto as_bool = [&]() {
        const std::string v = lower_copy(value);
        if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
        if (v == "0" || v == "false" || v == "no" || v == "off") return false;
        throw std::runtime_error("Expected boolean value, got: " + value);
    };

    if (section == "model") {
        if (key == "context" || key == "context_length") args.model.context_length = as_int();
        else if (key == "embed" || key == "embedding" || key == "embedding_size") args.model.embedding_size = as_int();
        else if (key == "heads" || key == "num_heads") args.model.num_heads = as_int();
        else if (key == "layers" || key == "num_layers") args.model.num_layers = as_int();
        else if (key == "ff" || key == "feedforward" || key == "feedforward_size") args.model.feedforward_size = as_int();
        else throw std::runtime_error("Unknown [model] config key: " + key_raw);
    } else if (section == "training" || section == "train") {
        if (key == "epochs") args.train_cfg.epochs = as_int();
        else if (key == "steps" || key == "steps_per_epoch") args.train_cfg.steps_per_epoch = as_int();
        else if (key == "lr" || key == "learning_rate") args.train_cfg.learning_rate = as_float();
        else if (key == "beta1") args.train_cfg.beta1 = as_float();
        else if (key == "beta2") args.train_cfg.beta2 = as_float();
        else if (key == "epsilon" || key == "eps") args.train_cfg.epsilon = as_float();
        else if (key == "weight_decay") args.train_cfg.weight_decay = as_float();
        else if (key == "gradient_clip" || key == "grad_clip" || key == "grad_clip_norm") args.train_cfg.grad_clip_norm = as_float();
        else if (key == "response_boost" || key == "response_start_boost") args.train_cfg.response_start_boost = as_float();
        else if (key == "response_boost_tokens" || key == "response_start_boost_tokens") args.train_cfg.response_start_boost_tokens = as_int();
        else if (key == "seed") args.train_cfg.seed = as_uint();
        else if (key == "log_every" || key == "log_every_epochs") args.train_cfg.log_every_epochs = as_int();
        else if (key == "batch_size") {
            const int batch = as_int();
            if (batch != 1) throw std::runtime_error("batch_size is currently fixed to 1 in this educational implementation");
        } else throw std::runtime_error("Unknown [training] config key: " + key_raw);
    } else if (section == "generation" || section == "generate") {
        if (key == "max_new" || key == "max_new_tokens") args.gen_cfg.max_new_tokens = as_int();
        else if (key == "min_new" || key == "min_new_tokens") args.gen_cfg.min_new_tokens = as_int();
        else if (key == "temperature") args.gen_cfg.temperature = as_float();
        else if (key == "top_k" || key == "top-k") args.gen_cfg.top_k = as_int();
        else if (key == "max_repeat_run") args.gen_cfg.max_repeat_run = as_int();
        else if (key == "ban_unknown" || key == "ban_unknown_token") args.gen_cfg.ban_unknown_token = as_bool();
        else if (key == "seed" || key == "gen_seed") args.gen_cfg.seed = as_uint();
        else throw std::runtime_error("Unknown [generation] config key: " + key_raw);
    } else if (section == "backend" || section == "compute") {
        if (key == "backend") {
            const std::string backend = lower_copy(value);
            if (backend == "cpu") args.use_opencl = false;
            else if (backend == "opencl") args.use_opencl = true;
            else throw std::runtime_error("Unknown backend in config: " + value + " (expected cpu or opencl)");
        } else if (key == "platform_index" || key == "opencl_platform") args.opencl_platform = as_int();
        else if (key == "device_index" || key == "opencl_device") args.opencl_device = as_int();
        else throw std::runtime_error("Unknown [backend] config key: " + key_raw);
    } else if (!section.empty()) {
        throw std::runtime_error("Unknown config section: [" + section_raw + "]");
    }
}

static void load_experiment_config(CliArgs& args, const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Could not open config file: " + path);

    std::string section;
    std::string line;
    int line_no = 0;

    while (std::getline(in, line)) {
        ++line_no;

        // Remove comments. This simple parser treats # and ; as comment starts.
        const std::size_t hash = line.find('#');
        const std::size_t semicolon = line.find(';');
        std::size_t comment_pos = std::string::npos;
        if (hash != std::string::npos) comment_pos = hash;
        if (semicolon != std::string::npos) comment_pos = std::min(comment_pos, semicolon);
        if (comment_pos != std::string::npos) line = line.substr(0, comment_pos);

        line = trim(line);
        if (line.empty()) continue;

        if (line.front() == '[' && line.back() == ']') {
            section = trim(line.substr(1, line.size() - 2));
            continue;
        }

        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) {
            std::ostringstream ss;
            ss << "Invalid config line " << line_no << " in " << path << ": expected key = value";
            throw std::runtime_error(ss.str());
        }

        const std::string key = trim(line.substr(0, eq));
        const std::string value = trim(line.substr(eq + 1));

        try {
            apply_config_value(args, section, key, value);
        } catch (const std::exception& e) {
            std::ostringstream ss;
            ss << "Config error at " << path << ":" << line_no << ": " << e.what();
            throw std::runtime_error(ss.str());
        }
    }

    args.config_path = path;
}

static void print_effective_config(const CliArgs& args) {
    std::cout << "Effective experiment config:\n"
              << "[model]\n"
              << "context_length = " << args.model.context_length << "\n"
              << "embedding_size = " << args.model.embedding_size << "\n"
              << "num_heads = " << args.model.num_heads << "\n"
              << "num_layers = " << args.model.num_layers << "\n"
              << "feedforward_size = " << args.model.feedforward_size << "\n\n"
              << "[training]\n"
              << "epochs = " << args.train_cfg.epochs << "\n"
              << "steps_per_epoch = " << args.train_cfg.steps_per_epoch << "\n"
              << "learning_rate = " << args.train_cfg.learning_rate << "\n"
              << "beta1 = " << args.train_cfg.beta1 << "\n"
              << "beta2 = " << args.train_cfg.beta2 << "\n"
              << "epsilon = " << args.train_cfg.epsilon << "\n"
              << "weight_decay = " << args.train_cfg.weight_decay << "\n"
              << "gradient_clip = " << args.train_cfg.grad_clip_norm << "\n"
              << "response_start_boost = " << args.train_cfg.response_start_boost << "\n"
              << "response_start_boost_tokens = " << args.train_cfg.response_start_boost_tokens << "\n"
              << "seed = " << args.train_cfg.seed << "\n"
              << "log_every = " << args.train_cfg.log_every_epochs << "\n\n"
              << "[generation]\n"
              << "max_new_tokens = " << args.gen_cfg.max_new_tokens << "\n"
              << "min_new_tokens = " << args.gen_cfg.min_new_tokens << "\n"
              << "temperature = " << args.gen_cfg.temperature << "\n"
              << "top_k = " << args.gen_cfg.top_k << "\n"
              << "max_repeat_run = " << args.gen_cfg.max_repeat_run << "\n"
              << "ban_unknown_token = " << (args.gen_cfg.ban_unknown_token ? "true" : "false") << "\n"
              << "seed = " << args.gen_cfg.seed << "\n\n"
              << "[backend]\n"
              << "backend = " << (args.use_opencl ? "opencl" : "cpu") << "\n"
              << "platform_index = " << args.opencl_platform << "\n"
              << "device_index = " << args.opencl_device << "\n";
}

static CliArgs parse_args(int argc, char** argv) {
    CliArgs args;

    const std::string config_path = find_config_path(argc, argv);
    if (!config_path.empty()) {
        load_experiment_config(args, config_path);
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_help();
            std::exit(0);
        } else if (a == "--config") {
            args.config_path = require_value(i, argc, argv, a);
            // Already loaded before the second parsing pass. CLI flags after or before
            // --config still override the file because this pass runs after loading.
        } else if (a == "--print-config") {
            args.print_config = true;
        } else if (a == "--train") {
            args.train = true;
            args.train_path = require_value(i, argc, argv, a);
        } else if (a == "--save") {
            args.save_path = require_value(i, argc, argv, a);
        } else if (a == "--load") {
            args.load_path = require_value(i, argc, argv, a);
        } else if (a == "--prompt") {
            args.prompt = require_value(i, argc, argv, a);
        } else if (a == "--backend") {
            const std::string backend = lower_copy(require_value(i, argc, argv, a));
            if (backend == "cpu") {
                args.use_opencl = false;
            } else if (backend == "opencl") {
                args.use_opencl = true;
            } else {
                throw std::runtime_error("Unknown backend: " + backend + " (expected cpu or opencl)");
            }
        } else if (a == "--list-opencl") {
            args.list_opencl = true;
        } else if (a == "--opencl-platform") {
            args.opencl_platform = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--opencl-device") {
            args.opencl_device = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--context") {
            args.model.context_length = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--embed") {
            args.model.embedding_size = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--heads") {
            args.model.num_heads = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--layers") {
            args.model.num_layers = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--ff") {
            args.model.feedforward_size = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--epochs") {
            args.train_cfg.epochs = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--steps") {
            args.train_cfg.steps_per_epoch = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--lr") {
            args.train_cfg.learning_rate = std::stof(require_value(i, argc, argv, a));
        } else if (a == "--weight-decay") {
            args.train_cfg.weight_decay = std::stof(require_value(i, argc, argv, a));
        } else if (a == "--grad-clip") {
            args.train_cfg.grad_clip_norm = std::stof(require_value(i, argc, argv, a));
        } else if (a == "--response-boost") {
            args.train_cfg.response_start_boost = std::stof(require_value(i, argc, argv, a));
        } else if (a == "--response-boost-tokens") {
            args.train_cfg.response_start_boost_tokens = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--log-every") {
            args.train_cfg.log_every_epochs = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--seed") {
            args.train_cfg.seed = static_cast<std::uint32_t>(std::stoul(require_value(i, argc, argv, a)));
        } else if (a == "--max-new") {
            args.gen_cfg.max_new_tokens = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--min-new") {
            args.gen_cfg.min_new_tokens = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--temperature") {
            args.gen_cfg.temperature = std::stof(require_value(i, argc, argv, a));
        } else if (a == "--top-k") {
            args.gen_cfg.top_k = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--max-repeat-run") {
            args.gen_cfg.max_repeat_run = std::stoi(require_value(i, argc, argv, a));
        } else if (a == "--gen-seed") {
            args.gen_cfg.seed = static_cast<std::uint32_t>(std::stoul(require_value(i, argc, argv, a)));
        } else {
            throw std::runtime_error("Unknown argument: " + a);
        }
    }

    return args;
}

int main(int argc, char** argv) {
    try {
        CliArgs args = parse_args(argc, argv);

        if (args.print_config) {
            print_effective_config(args);
            if (!args.train && args.load_path.empty() && !args.list_opencl) return 0;
        }

        if (args.list_opencl) {
            microgpt::print_opencl_devices();
            return 0;
        }

        if (!args.train && args.load_path.empty()) {
            print_help();
            return 0;
        }

        if (args.use_opencl) {
            microgpt::OpenCLDeviceSelection selection;
            selection.platform_index = args.opencl_platform;
            selection.device_index = args.opencl_device;
            microgpt::initialize_opencl(selection);
        }
        std::cout << "Compute backend: " << microgpt::active_compute_backend_name() << "\n";

        CharTokenizer tokenizer;
        MicroGPT model;

        if (!args.load_path.empty()) {
            microgpt::load_bundle(args.load_path, tokenizer, model);
            std::cout << "Loaded model: " << args.load_path << "\n";
        }

        if (args.train) {
            std::string corpus = microgpt::read_file(args.train_path);

            // Convert visible dataset tags into invisible control tokens for new
            // training runs. This preserves the prompt/response boundary for the
            // model while preventing user-visible markup from becoming common
            // generated text.
            std::string normalized_corpus = microgpt::normalize_prompt_response_corpus(corpus);
            std::vector<int> corpus_tokens;

            if (args.load_path.empty()) {
                tokenizer.build_from_text(normalized_corpus);
                args.model.vocab_size = tokenizer.vocab_size();
                std::mt19937 rng(args.train_cfg.seed);
                model.init(args.model, rng);
            }

            corpus_tokens = tokenizer.encode(normalized_corpus);
            microgpt::train_from_tokens(model, corpus_tokens, tokenizer, args.train_cfg);

            if (!args.save_path.empty()) {
                microgpt::save_bundle(args.save_path, tokenizer, model);
                std::cout << "Saved model: " << args.save_path << "\n";
            }
        }

        std::cout << "\nPrompt: " << args.prompt << "\n";
        std::cout << "Generated response:\n";
        std::cout << "-------------------\n";
        std::cout << microgpt::generate_response(model, tokenizer, args.prompt, args.gen_cfg) << "\n";
        std::cout << "-------------------\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
