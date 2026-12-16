#pragma once

#include <dlfcn.h>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace deepep::jit {

// Acquire the callable before SHMEM init. The production DSO is linked with
// -z nodelete so its SDK-registered symbol remains resident until process exit.
class SharedModule {
    using Launch = void (*)(uint32_t, void*, void* const*);
    void* handle_{};
    Launch launch_{};
    std::string name_;

    void* symbol(const std::string& name) const
    {
        dlerror();
        void* value = dlsym(handle_, name.c_str());
        if (const auto* error = dlerror()) throw std::runtime_error(error);
        if (!value) throw std::runtime_error("Missing Dispatch module symbol: " + name);
        return value;
    }

public:
    explicit SharedModule(const std::filesystem::path& path)
    {
        handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle_) throw std::runtime_error(dlerror());
        try {
            const auto get_name = reinterpret_cast<const char* (*)()>(symbol("deepep_jit_entry_name"));
            const char* entry = get_name();
            if (!entry || !*entry) throw std::runtime_error("Empty Dispatch module entry");
            name_ = entry;
            launch_ = reinterpret_cast<Launch>(symbol("deepep_jit_launch_" + name_));
        } catch (...) {
            dlclose(handle_);
            throw;
        }
    }
    SharedModule(const SharedModule&) = delete;
    SharedModule& operator=(const SharedModule&) = delete;
    ~SharedModule()
    {
        dlclose(handle_);
    }

    const std::string& entry() const
    {
        return name_;
    }
    void launch(uint32_t blocks, void* stream, void* const* args) const
    {
        launch_(blocks, stream, args);
    }
};
}  // namespace deepep::jit
