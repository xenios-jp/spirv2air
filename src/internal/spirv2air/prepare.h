#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace spirv2air {

struct Options;

namespace detail {

struct PreparedFunctionConstant {
  uint32_t specId;
  uint32_t bits;
};

struct PreparedSpirv {
  std::vector<uint32_t> words;  // Empty on success when the original module can be reused.
  std::string error;
  // Map SPIR-V result IDs to the constants that Metal can specialize.
  std::map<uint32_t, PreparedFunctionConstant> functionConstants = {};

  bool ok() const { return error.empty(); }
};

// Mark IDs referenced by reachable function bodies or variable initializers in a normalized module.
bool collectUsedInterfaceIds(const uint32_t* words, size_t count, std::vector<bool>& used);

// Normalize a validated module while preserving the IDs of its remaining interface variables.
PreparedSpirv prepareSpirv(const uint32_t* words, size_t count, const Options& options);

}  // namespace detail
}  // namespace spirv2air
