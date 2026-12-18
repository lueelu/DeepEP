#pragma once

#include <cerrno>
#include <chrono>
#include <filesystem>
#include <string>
#include <system_error>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#include <deep_jit/cache/disk.hpp>
#include "source.hpp"

namespace deepep::jit {
namespace cache_detail {
namespace fs = std::filesystem;

inline bool has_binary(const fs::path& dir)
{
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    const auto path = dir / "kernel.so";
#else
    const auto path = dir / "kernel.o";
#endif
    return fs::is_regular_file(path) && fs::file_size(path) > 0;
}

inline bool published(const fs::path& dir)
{
    return fs::is_regular_file(dir / deep_jit::kCommitFileName) && has_binary(dir);
}

// Shared cache roots opt in via SGID. Preserve inherited SGID despite umask.
inline void share_directory(const fs::path& dir)
{
    fs::permissions(dir, fs::perms{0775} | (fs::status(dir).permissions() & fs::perms::set_gid));
}

inline void sync_tree(const fs::path& dir, bool shared)
{
    if (shared) share_directory(dir);
    for (const auto& entry : fs::directory_iterator(dir)) {
        const auto status = entry.symlink_status();
        if (fs::is_directory(status)) {
            sync_tree(entry.path(), shared);
        } else if (fs::is_regular_file(status)) {
            if (shared) fs::permissions(entry.path(), fs::perms{0664});
            deep_jit::fsync_file(entry.path());
        }
    }
    deep_jit::fsync_file(dir);
}

class Lock {
    const int fd;

public:
    explicit Lock(const fs::path& file) : fd(::open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600))
    {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), file.string());
        while (::flock(fd, LOCK_EX) < 0) {
            const int error = errno;
            if (error == EINTR) continue;
            // Filesystems without flock still support atomic directory publication.
            if (error == EOPNOTSUPP || error == ENOSYS || error == ENOLCK) return;
            ::close(fd);
            throw std::system_error(error, std::generic_category(), file.string());
        }
    }
    Lock(const Lock&) = delete;
    ~Lock()
    {
        ::close(fd);
    }
};
}  // namespace cache_detail

template <typename Compile>
std::filesystem::path cached_compile(const deep_jit::DiskCache& cache, const std::string& name, const std::string& key,
                                     double* compile_ms, Compile&& compile)
{
    namespace fs = std::filesystem;
    if (compile_ms) *compile_ms = 0;
    const auto valid = [](const std::string& s) {
        constexpr auto allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
        return !s.empty() && s.find_first_not_of(allowed) == std::string::npos;
    };
    DJ_HOST_ASSERT(valid(name) && valid(key), "invalid JIT cache entry: {}.{}", name, key);
    const auto slot = name + "." + key;
    for (const auto& root : cache.paths) {
        const auto path = root / "cache" / slot;
        if (cache_detail::published(path)) {
            deep_jit::try_update_mtime(path / deep_jit::kCommitFileName);
            return path;
        }
    }

    // Only misses touch the writable root. Keep the lock inode stable across waiters.
    const auto& root = cache.paths.front();
    deep_jit::make_dirs(root);
    const bool shared = (fs::status(root).permissions() & fs::perms::set_gid) != fs::perms::none;
    const auto make_dir = [shared](const fs::path& dir) {
        if (fs::create_directory(dir) && shared) cache_detail::share_directory(dir);
    };
    make_dir(root / "locks");
    cache_detail::Lock lock(root / "locks" / (slot + "." + std::to_string(::geteuid())));
    const auto target = root / "cache" / slot;
    if (cache_detail::published(target)) return target;

    make_dir(root / "tmp");
    const auto tmp = root / "tmp" / deep_jit::get_uuid();
    if (!fs::create_directory(tmp)) DJ_PANIC("JIT temporary directory already exists: {}", tmp.string());
    deep_jit::DiskCacheEntry entry(false, tmp, target);
    const auto start = std::chrono::steady_clock::now();
    compile(entry.path);
    if (compile_ms)
        *compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    DJ_HOST_ASSERT(cache_detail::has_binary(tmp), "missing or empty JIT binary in {}", tmp.string());

    // DiskCacheEntry cleans up unpublished temporaries. Only accept a rename
    // collision if another process published a complete binary for this mode.
    deep_jit::write_file_sync(tmp / deep_jit::kCommitFileName, "");
    cache_detail::sync_tree(tmp, shared);
    make_dir(target.parent_path());
    std::error_code error;
    fs::rename(tmp, target, error);
    entry.committed = !error;
    if (error && ((error != std::errc::file_exists && error != std::errc::directory_not_empty) ||
                  !cache_detail::published(target)))
        throw fs::filesystem_error("failed to publish JIT cache", tmp, target, error);
    return target;
}
}  // namespace deepep::jit
