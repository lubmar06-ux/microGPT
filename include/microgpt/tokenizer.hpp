#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace microgpt {

class CharTokenizer {
public:
    int pad_id() const { return 0; }
    int unknown_id() const { return unknown_id_; }
    int vocab_size() const { return static_cast<int>(id_to_char_.size()); }

    void build_from_text(const std::string& text);
    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids) const;

    bool contains_byte(unsigned char c) const;
    int encode_byte(unsigned char c) const;

    const std::vector<unsigned char>& vocabulary() const { return id_to_char_; }
    void set_vocabulary(std::vector<unsigned char> vocab);

private:
    int unknown_id_ = 1;
    std::vector<unsigned char> id_to_char_;
    std::unordered_map<unsigned char, int> char_to_id_;

    void add_char(unsigned char c);
    int encode_char(unsigned char c) const;
    void rebuild_lookup();
};

} // namespace microgpt
