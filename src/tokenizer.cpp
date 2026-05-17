#include "microgpt/tokenizer.hpp"

#include <stdexcept>

namespace microgpt {

void CharTokenizer::add_char(unsigned char c) {
    if (char_to_id_.find(c) != char_to_id_.end()) return;
    const int id = static_cast<int>(id_to_char_.size());
    id_to_char_.push_back(c);
    char_to_id_[c] = id;
}

void CharTokenizer::build_from_text(const std::string& text) {
    id_to_char_.clear();
    char_to_id_.clear();

    add_char(0);   // PAD, not decoded.
    add_char('?'); // unknown fallback.

    const std::string common =
        "abcdefghijklmnopqrstuvwxyz"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "0123456789"
        " .,;:!?'-_<>/\\\n\r\t()[]{}\"";
    for (unsigned char c : common) add_char(c);
    for (unsigned char c : text) add_char(c);

    unknown_id_ = char_to_id_[static_cast<unsigned char>('?')];
}

std::vector<int> CharTokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) ids.push_back(encode_char(c));
    return ids;
}

bool CharTokenizer::contains_byte(unsigned char c) const {
    return char_to_id_.find(c) != char_to_id_.end();
}

int CharTokenizer::encode_byte(unsigned char c) const {
    return encode_char(c);
}

std::string CharTokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) {
        if (id <= 0 || id >= static_cast<int>(id_to_char_.size())) continue;
        out.push_back(static_cast<char>(id_to_char_[id]));
    }
    return out;
}

void CharTokenizer::set_vocabulary(std::vector<unsigned char> vocab) {
    if (vocab.size() < 2) throw std::runtime_error("Tokenizer vocabulary is too small");
    id_to_char_ = std::move(vocab);
    rebuild_lookup();
}

int CharTokenizer::encode_char(unsigned char c) const {
    const auto it = char_to_id_.find(c);
    if (it == char_to_id_.end()) return unknown_id_;
    return it->second;
}

void CharTokenizer::rebuild_lookup() {
    char_to_id_.clear();
    for (int i = 0; i < static_cast<int>(id_to_char_.size()); ++i) {
        char_to_id_[id_to_char_[i]] = i;
    }
    const auto it = char_to_id_.find(static_cast<unsigned char>('?'));
    unknown_id_ = (it == char_to_id_.end()) ? 0 : it->second;
}

} // namespace microgpt
