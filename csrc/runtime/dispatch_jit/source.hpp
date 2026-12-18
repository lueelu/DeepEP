#pragma once

#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/parser.hpp>

namespace deepep::jit {
namespace source_detail {
// DeepJIT tracks angle includes by prefix. Quoted operator headers also
// search beside the including file, then under the installed source root.
inline std::filesystem::path header(const deep_jit::Parser& parser, std::string_view line,
                                    const std::filesystem::path& parent)
{
    auto text = parser.trim_left(line);
    if (!text.starts_with('#')) return {};
    text = parser.trim_left(text.substr(1));
    constexpr std::string_view directive = "include";
    if (!text.starts_with(directive)) return {};
    text = parser.trim_left(text.substr(directive.size()));
    if (!text.starts_with('"')) return parser.parse_include(line);
    const auto end = text.find('"', 1);
    if (end == text.npos || parser.include_dirs.empty()) return {};
    for (const auto& base : {parent, std::filesystem::path{}}) {
        const auto relative = (base / text.substr(1, end - 1)).lexically_normal();
        if (std::filesystem::is_regular_file(parser.include_dirs.front() / relative)) return relative;
    }
    return {};  // The SDK signature covers external headers.
}

inline std::string hash(deep_jit::Parser& parser, std::string_view code, const std::filesystem::path& parent)
{
    deep_jit::hash::FNV1a digest;
    digest.update(code);
    while (!code.empty()) {
        const auto newline = code.find('\n');
        const auto relative = header(parser, code.substr(0, newline), parent);
        code.remove_prefix(newline == code.npos ? code.size() : newline + 1);
        if (relative.empty()) continue;
        const auto name = relative.generic_string();
        if (!parser.cache.contains(name)) {
            if (!parser.visiting.insert(name).second) DJ_PANIC("circular include: {}", name);
            try {
                const auto root = std::ranges::find_if(parser.include_dirs, [&](const auto& dir) {
                    return std::filesystem::is_regular_file(dir / relative);
                });
                DJ_HOST_ASSERT(root != parser.include_dirs.end(), "missing JIT header: {}", name);
                parser.cache.emplace(name, hash(parser, deep_jit::read(*root / relative), relative.parent_path()));
            } catch (...) {
                parser.visiting.erase(name);
                throw;
            }
            parser.visiting.erase(name);
        }
        digest.update(parser.cache.at(name));
    }
    return digest.get_hex_digest();
}
}  // namespace source_detail

inline std::string source_hash(deep_jit::Parser& parser, const std::string& source)
{
    return source_detail::hash(parser, source, {});
}
}  // namespace deepep::jit
