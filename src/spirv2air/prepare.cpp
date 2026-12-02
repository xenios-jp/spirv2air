#include "internal/spirv2air/prepare.h"
#include "spirv2air.h"

#include <cstring>
#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>
#include <spirv/unified1/spirv.hpp>
#include <string_view>
#include <unordered_set>

namespace spirv2air::detail {

namespace {

constexpr size_t headerWords = 5;

bool isSubgroupCapability(uint32_t capability) {
  return (capability >= spv::CapabilityGroupNonUniform && capability <= spv::CapabilityGroupNonUniformQuad) ||
         capability == spv::CapabilitySubgroupVoteKHR || capability == spv::CapabilitySubgroupBallotKHR;
}

std::vector<uint32_t> trimUnusedSubgroupCapabilities(const uint32_t* words, size_t count) {
  std::vector<uint32_t> trimmed(words, words + headerWords);
  trimmed.reserve(count);
  for (size_t i = headerWords; i < count;) {
    const unsigned size = words[i] >> 16;
    const unsigned op = words[i] & 0xffffu;
    if (op != spv::OpCapability || size != 2 || !isSubgroupCapability(words[i + 1]))
      trimmed.insert(trimmed.end(), words + i, words + i + size);
    i += size;
  }
  // Keep the declarations when a surviving instruction or builtin requires them.
  if (trimmed.size() == count || !spvtools::SpirvTools(SPV_ENV_UNIVERSAL_1_6).Validate(trimmed)) return {};
  return trimmed;
}

bool isExtension(const uint32_t* instruction, unsigned size, std::string_view name) {
  if (size < 2 || (size - 1) * sizeof(uint32_t) <= name.size()) return false;
  const char* text = reinterpret_cast<const char*>(instruction + 1);
  return text[name.size()] == '\0' && std::string_view(text, name.size()) == name;
}

std::string selectFunctionConstants(const uint32_t* words, size_t count,
                                    std::map<uint32_t, PreparedFunctionConstant>& constants) {
  std::map<uint32_t, uint32_t> decorations;
  std::vector<std::pair<uint32_t, uint32_t>> groupTargets;
  std::unordered_set<uint32_t> groups;
  for (size_t i = headerWords; i < count; i += words[i] >> 16) {
    const unsigned size = words[i] >> 16;
    const unsigned op = words[i] & 0xffffu;
    if (op == spv::OpDecorate && size == 4 && words[i + 2] == spv::DecorationSpecId) {
      decorations.emplace(words[i + 1], words[i + 3]);
    } else if (op == spv::OpDecorationGroup && size == 2) {
      groups.insert(words[i + 1]);
    } else if (op == spv::OpGroupDecorate && size >= 3) {
      for (size_t w = i + 2; w < i + size; ++w) groupTargets.emplace_back(words[i + 1], words[w]);
    }
  }
  for (const auto& [group, target] : groupTargets) {
    const auto spec = decorations.find(group);
    if (spec != decorations.end()) decorations.emplace(target, spec->second);
  }

  // Duplicate or out-of-range indices cannot name distinct Metal function constants.
  std::map<uint32_t, unsigned> specIdCounts;
  for (uint32_t group : groups) decorations.erase(group);
  for (const auto& [id, specId] : decorations) ++specIdCounts[specId];
  for (auto it = decorations.begin(); it != decorations.end();) {
    if (it->second > UINT16_MAX || specIdCounts[it->second] > 1) it = decorations.erase(it);
    else ++it;
  }
  if (decorations.empty()) return {};

  struct ParseState {
    std::map<uint32_t, uint32_t>& candidates;
    std::map<uint32_t, PreparedFunctionConstant>& constants;
    std::unordered_set<uint32_t> scalarTypes;
  } state{decorations, constants, {}};
  const auto inspect = +[](void* user, const spv_parsed_instruction_t* instruction) {
    auto& state = *static_cast<ParseState*>(user);
    const auto opcode = instruction->opcode;
    if (opcode == spv::OpTypeBool ||
        ((opcode == spv::OpTypeInt || opcode == spv::OpTypeFloat) &&
         instruction->num_words >= 3 && instruction->words[2] == 32))
      state.scalarTypes.insert(instruction->result_id);

    if (const auto candidate = state.candidates.find(instruction->result_id);
        candidate != state.candidates.end() && state.scalarTypes.count(instruction->type_id)) {
      if (opcode == spv::OpSpecConstantTrue || opcode == spv::OpSpecConstantFalse ||
          (opcode == spv::OpSpecConstant && instruction->num_words == 4)) {
        const uint32_t bits = opcode == spv::OpSpecConstant ? instruction->words[3] : opcode == spv::OpSpecConstantTrue;
        state.constants.emplace(instruction->result_id, PreparedFunctionConstant{candidate->second, bits});
      }
    }
    bool requiresConstant = false;
    switch (opcode) {
      case spv::OpExecutionModeId:
      case spv::OpDecorateId:
      case spv::OpTypeArray:
      case spv::OpVariable:
      case spv::OpConstantComposite:
      case spv::OpConstantCompositeReplicateEXT:
      case spv::OpSpecConstantOp:
      case spv::OpSpecConstantComposite:
      case spv::OpSpecConstantCompositeReplicateEXT:
        requiresConstant = true;
        break;
    }
    for (unsigned i = 0; i < instruction->num_operands; ++i) {
      const auto& operand = instruction->operands[i];
      if ((requiresConstant && operand.type == SPV_OPERAND_TYPE_ID) ||
          operand.type == SPV_OPERAND_TYPE_SCOPE_ID || operand.type == SPV_OPERAND_TYPE_MEMORY_SEMANTICS_ID ||
          (opcode == spv::OpImageGather && operand.offset == 5)) {
        const uint32_t id = instruction->words[operand.offset];
        state.candidates.erase(id);
        state.constants.erase(id);
      }
    }
    return SPV_SUCCESS;
  };
  spvtools::Context context(SPV_ENV_UNIVERSAL_1_6);
  if (spvBinaryParse(context.CContext(), &state, words, count, nullptr, inspect, nullptr) != SPV_SUCCESS)
    return "could not inspect Metal function constant uses";
  return {};
}

std::vector<uint32_t> maskFunctionConstants(const uint32_t* words, size_t count,
    const std::map<uint32_t, PreparedFunctionConstant>& constants) {
  std::unordered_set<uint32_t> specIds;
  for (const auto& entry : constants) specIds.insert(entry.second.specId);
  std::vector<uint32_t> masked(words, words + headerWords);
  masked.reserve(count);
  // Use OpUndef to isolate these IDs so constant folding does not merge other expressions into IDs with the same default value.
  for (size_t i = headerWords; i < count; i += words[i] >> 16) {
    const unsigned size = words[i] >> 16;
    const unsigned op = words[i] & 0xffffu;
    if (op == spv::OpDecorate && size == 4 && words[i + 2] == spv::DecorationSpecId && specIds.count(words[i + 3]))
      continue;
    if ((op == spv::OpSpecConstant || op == spv::OpSpecConstantTrue || op == spv::OpSpecConstantFalse) &&
        size >= 3 && constants.count(words[i + 2])) {
      masked.insert(masked.end(), {uint32_t(3u << 16 | spv::OpUndef), words[i + 1], words[i + 2]});
    } else {
      masked.insert(masked.end(), words + i, words + i + size);
    }
  }
  return masked;
}

// Expand replicated composites into core instructions so SPIRV-Tools can eliminate
// dead code in these modules. Its DCE pass skips modules declaring this extension.
std::vector<uint32_t> eliminateDeadCooperativeMatrices(const std::vector<uint32_t>& input) {
  std::map<uint32_t, uint32_t> counts, lengths;
  std::unordered_set<uint32_t> integerTypes;
  std::vector<uint32_t> core(input.begin(), input.begin() + headerWords);
  core.reserve(input.size());

  for (size_t i = headerWords; i < input.size();) {
    const uint32_t* instruction = input.data() + i;
    const unsigned size = instruction[0] >> 16;
    const unsigned op = instruction[0] & 0xffffu;
    i += size;
    spv::Op composite = spv::OpNop;
    switch (op) {
      case spv::OpTypeInt:
        if (size == 4 && instruction[2] <= 32) integerTypes.insert(instruction[1]);
        break;
      case spv::OpConstant:
        if (size == 4 && integerTypes.count(instruction[1])) lengths.emplace(instruction[2], instruction[3]);
        break;
      case spv::OpTypeVector: case spv::OpTypeMatrix:
        if (size == 4) counts.emplace(instruction[1], instruction[3]);
        break;
      case spv::OpTypeArray:
        if (size == 4) {
          if (auto length = lengths.find(instruction[3]); length != lengths.end())
            counts.emplace(instruction[1], length->second);
        }
        break;
      case spv::OpTypeStruct:
        if (size >= 2) counts.emplace(instruction[1], size - 2);
        break;
      case spv::OpTypeCooperativeMatrixKHR:
        if (size == 7) counts.emplace(instruction[1], 1);
        break;
      case spv::OpCapability:
        if (size == 2 && instruction[1] == spv::CapabilityReplicatedCompositesEXT) continue;
        break;
      case spv::OpExtension:
        if (isExtension(instruction, size, "SPV_EXT_replicated_composites")) continue;
        break;
      case spv::OpConstantCompositeReplicateEXT: composite = spv::OpConstantComposite; break;
      case spv::OpSpecConstantCompositeReplicateEXT: composite = spv::OpSpecConstantComposite; break;
      case spv::OpCompositeConstructReplicateEXT: composite = spv::OpCompositeConstruct; break;
    }

    if (composite == spv::OpNop) {
      core.insert(core.end(), instruction, instruction + size);
    } else {
      if (size != 4) return {};
      const auto count = counts.find(instruction[1]);
      if (count == counts.end() || count->second > UINT16_MAX - 3u) return {};
      core.push_back(uint32_t((3 + count->second) << 16) | composite);
      core.insert(core.end(), instruction + 1, instruction + 3);
      core.insert(core.end(), count->second, instruction[3]);
    }
  }

  spvtools::Optimizer optimizer(SPV_ENV_UNIVERSAL_1_6);
  optimizer.RegisterPass(spvtools::CreateAggressiveDCEPass());
  optimizer.RegisterPass(spvtools::CreateEliminateDeadConstantPass());
  std::vector<uint32_t> optimized;
  if (!optimizer.Run(core.data(), core.size(), &optimized)) return {};

  // A surviving matrix type can still affect the entry point. Let translation
  // report the unsupported capability in that case.
  std::vector<uint32_t> result(optimized.begin(), optimized.begin() + headerWords);
  for (size_t i = headerWords; i < optimized.size();) {
    const uint32_t* instruction = optimized.data() + i;
    const unsigned size = instruction[0] >> 16;
    const unsigned op = instruction[0] & 0xffffu;
    i += size;
    if (op == spv::OpTypeCooperativeMatrixKHR) return {};
    if (op == spv::OpCapability && instruction[1] == spv::CapabilityCooperativeMatrixKHR) continue;
    if (op == spv::OpExtension && isExtension(instruction, size, "SPV_KHR_cooperative_matrix")) continue;
    result.insert(result.end(), instruction, instruction + size);
  }
  if (!spvtools::SpirvTools(SPV_ENV_UNIVERSAL_1_6).Validate(result)) return {};
  return result;
}

std::vector<uint32_t> eliminateUnusedPhysicalStorage(const std::vector<uint32_t>& input) {
  spvtools::Optimizer optimizer(SPV_ENV_UNIVERSAL_1_6);
  optimizer.RegisterPass(spvtools::CreateAggressiveDCEPass());
  std::vector<uint32_t> optimized;
  if (!optimizer.Run(input.data(), input.size(), &optimized)) return {};

  // PhysicalStorageBuffer64 already uses logical addressing for all other storage classes.
  // Switch the addressing model only after every physical pointer type has been eliminated.
  std::vector<uint32_t> logical(optimized.begin(), optimized.begin() + headerWords);
  logical.reserve(optimized.size());
  for (size_t i = headerWords; i < optimized.size();) {
    const uint32_t* instruction = optimized.data() + i;
    const unsigned size = instruction[0] >> 16;
    const unsigned op = instruction[0] & 0xffffu;
    i += size;
    if ((op == spv::OpTypePointer || op == spv::OpTypeForwardPointer || op == spv::OpTypeUntypedPointerKHR) &&
        instruction[2] == spv::StorageClassPhysicalStorageBuffer) return {};
    if (op == spv::OpCapability && instruction[1] == spv::CapabilityPhysicalStorageBufferAddresses) continue;
    if (op == spv::OpExtension &&
        (isExtension(instruction, size, "SPV_KHR_physical_storage_buffer") ||
         isExtension(instruction, size, "SPV_EXT_physical_storage_buffer"))) continue;
    const size_t start = logical.size();
    logical.insert(logical.end(), instruction, instruction + size);
    if (op == spv::OpMemoryModel) logical[start + 1] = spv::AddressingModelLogical;
  }
  if (!spvtools::SpirvTools(SPV_ENV_UNIVERSAL_1_6).Validate(logical)) return {};
  return logical;
}

}  // namespace

bool collectUsedInterfaceIds(const uint32_t* words, size_t count, std::vector<bool>& used) {
  struct ParseState {
    std::vector<bool>& used;
    bool inFunction = false;
  } state{used};
  const auto inspect = +[](void* user, const spv_parsed_instruction_t* instruction) {
    auto& state = *static_cast<ParseState*>(user);
    if (instruction->opcode == spv::OpFunction) state.inFunction = true;
    if (instruction->opcode == spv::OpFunctionEnd) state.inFunction = false;
    if (state.inFunction || instruction->opcode == spv::OpVariable) {
      for (unsigned i = 0; i < instruction->num_operands; ++i) {
        const auto& operand = instruction->operands[i];
        const uint32_t id = instruction->words[operand.offset];
        if (operand.type == SPV_OPERAND_TYPE_ID && id < state.used.size()) state.used[id] = true;
      }
    }
    return SPV_SUCCESS;
  };
  spvtools::Context context(SPV_ENV_UNIVERSAL_1_6);
  return spvBinaryParse(context.CContext(), &state, words, count, nullptr, inspect, nullptr) == SPV_SUCCESS;
}

PreparedSpirv prepareSpirv(const uint32_t* words, size_t count, const Options& options) {
  if (!words || count < headerWords || words[0] != spv::MagicNumber) return {{}, "invalid SPIR-V header"};

  unsigned entries = 0, functions = 0, matches = 0;
  size_t entryOffset = count;
  bool groupedDecorations = false, specialization = false, workgroupSize = false;
  bool orderedPixelInterlock = false, simplifyInterlockBlocks = false;
  bool cooperativeMatrix = false, physicalAddressing = false, subgroupCapabilities = false;
  for (size_t i = headerWords; i < count;) {
    const unsigned size = words[i] >> 16;
    if (!size || size > count - i) return {{}, "truncated SPIR-V instruction"};
    switch (words[i] & 0xffffu) {
      case spv::OpCapability:
        cooperativeMatrix |= size == 2 && words[i + 1] == spv::CapabilityCooperativeMatrixKHR;
        subgroupCapabilities |= size == 2 && isSubgroupCapability(words[i + 1]);
        break;
      case spv::OpMemoryModel:
        physicalAddressing = size == 3 && words[i + 1] == spv::AddressingModelPhysicalStorageBuffer64;
        break;
      case spv::OpEntryPoint: {
        if (size < 4) return {{}, "truncated SPIR-V entry point"};
        ++entries;
        if (options.executionModel && words[i + 1] != static_cast<uint32_t>(*options.executionModel)) break;
        const auto* name = reinterpret_cast<const char*>(words + i + 3);
        const auto* end = static_cast<const char*>(std::memchr(name, 0, (size - 3) * sizeof(uint32_t)));
        if (!end) return {{}, "unterminated SPIR-V entry point name"};
        if (!options.entryPoint || std::string_view(name, size_t(end - name)) == *options.entryPoint) {
          ++matches;
          entryOffset = i;
        }
        break;
      }
      case spv::OpExecutionMode:
        if (options.graphicsBindingMode == GraphicsBindingMode::Direct && size >= 3 && entryOffset != count &&
            words[i + 1] == words[entryOffset + 2] && words[i + 2] == spv::ExecutionModePixelInterlockOrderedEXT)
          orderedPixelInterlock = true;
        break;
      case spv::OpBranch:
      case spv::OpBranchConditional:
      case spv::OpSwitch:
        simplifyInterlockBlocks |= orderedPixelInterlock;
        break;
      case spv::OpFunction:
        ++functions;
        break;
      case spv::OpDecorationGroup:
        groupedDecorations = true;
        break;
      case spv::OpDecorate:
        if (size >= 4 && words[i + 2] == spv::DecorationBuiltIn && words[i + 3] == spv::BuiltInWorkgroupSize)
          workgroupSize = true;
        break;
      case spv::OpSpecConstantTrue:
      case spv::OpSpecConstantFalse:
      case spv::OpSpecConstant:
      case spv::OpSpecConstantComposite:
      case spv::OpSpecConstantCompositeReplicateEXT:
      case spv::OpSpecConstantOp:
        specialization = true;
        break;
    }
    i += size;
  }
  if (!matches) return {{}, "SPIR-V entry point not found"};
  if (matches > 1) return {{}, "ambiguous SPIR-V entry point; specify its name and execution model"};

  PreparedSpirv selected;
  if (entries > 1) {
    const uint32_t entryPointId = words[entryOffset + 2];
    selected.words.reserve(count);
    selected.words.insert(selected.words.end(), words, words + headerWords);
    for (size_t i = headerWords; i < count;) {
      const unsigned size = words[i] >> 16;
      bool keep = true;
      switch (words[i] & 0xffffu) {
        case spv::OpEntryPoint:
          keep = i == entryOffset;
          break;
        case spv::OpExecutionMode:
        case spv::OpExecutionModeId:
          if (size < 2) return {{}, "truncated SPIR-V execution mode"};
          keep = words[i + 1] == entryPointId;
          break;
      }
      if (keep) selected.words.insert(selected.words.end(), words + i, words + i + size);
      i += size;
    }
    words = selected.words.data();
    count = selected.words.size();
  }

  PreparedSpirv result;
  if (specialization && options.useMetalFunctionConstants) {
    result.error = selectFunctionConstants(words, count, result.functionConstants);
    if (!result.error.empty()) return result;
  }
  if (entries <= 1 && functions <= 1 && !groupedDecorations && !specialization &&
      !simplifyInterlockBlocks && !cooperativeMatrix && !physicalAddressing) {
    if (subgroupCapabilities) selected.words = trimUnusedSubgroupCapabilities(words, count);
    return selected;
  }
  // Pick a defined value for undefined numeric constants before folding specialization expressions.
  // SPIRV-Tools only folds VectorShuffle when all components name a defined lane.
  std::vector<uint32_t> defined;
  if (specialization) {
    std::unordered_set<uint32_t> nullableTypes;
    for (size_t i = headerWords; i < count;) {
      const unsigned size = words[i] >> 16;
      const unsigned op = words[i] & 0xffffu;
      if (op == spv::OpFunction) break;
      if (size >= 2 && (op == spv::OpTypeBool || op == spv::OpTypeInt || op == spv::OpTypeFloat ||
                        op == spv::OpTypeVector))
        nullableTypes.insert(words[i + 1]);
      if (size == 3 && op == spv::OpUndef && nullableTypes.count(words[i + 1])) {
        if (defined.empty()) defined.assign(words, words + count);
        defined[i] = (size << 16) | spv::OpConstantNull;
      }
      if (size >= 7 && op == spv::OpSpecConstantOp && words[i + 3] == spv::OpVectorShuffle) {
        for (size_t w = i + 6; w < i + size; ++w) {
          if (words[w] != 0xffffffffu) continue;
          if (defined.empty()) defined.assign(words, words + count);
          defined[w] = 0;
        }
      }
      i += size;
    }
    if (!defined.empty()) words = defined.data();
  }
  std::vector<uint32_t> masked;
  if (!result.functionConstants.empty()) {
    masked = maskFunctionConstants(words, count, result.functionConstants);
    words = masked.data();
    count = masked.size();
  }
  spvtools::Optimizer optimizer(SPV_ENV_UNIVERSAL_1_6);
  optimizer.SetMessageConsumer([&](spv_message_level_t level, const char*, const spv_position_t&, const char* message) {
    if (level <= SPV_MSG_ERROR && result.error.empty()) result.error = message;
  });
  if (groupedDecorations) optimizer.RegisterPass(spvtools::CreateFlattenDecorationPass());
  if (functions > 1) {
    optimizer.RegisterPass(spvtools::CreateEliminateDeadFunctionsPass());
    if (options.inlineFunctions) {
      optimizer.RegisterPass(spvtools::CreateMergeReturnPass());
      optimizer.RegisterPass(spvtools::CreateInlineExhaustivePass());
      optimizer.RegisterPass(spvtools::CreateEliminateDeadFunctionsPass());
    }
  }
  if (entries > 1) {
    // Producers can list another entry point's unused built-ins in the selected entry's interface.
    optimizer.RegisterPass(spvtools::CreateRemoveUnusedInterfaceVariablesPass());
    optimizer.RegisterPass(spvtools::CreateDeadVariableEliminationPass());
  }
  if (specialization) {
    optimizer.RegisterPass(spvtools::CreateFreezeSpecConstantValuePass());
    optimizer.RegisterPass(spvtools::CreateFoldSpecConstantOpAndCompositePass());
    // An unused WorkgroupSize constant still sets the compute workgroup dimensions.
    if (!workgroupSize) optimizer.RegisterPass(spvtools::CreateEliminateDeadConstantPass());
  }
  if (simplifyInterlockBlocks) {
    optimizer.RegisterPass(spvtools::CreateDeadBranchElimPass());
    optimizer.RegisterPass(spvtools::CreateBlockMergePass());
  }
  spvtools::OptimizerOptions runOptions;
  runOptions.set_run_validator(false);  // The caller has already validated the input module.
  if (!optimizer.Run(words, count, &result.words, runOptions)) {
    result.words.clear();
    if (result.error.empty()) result.error = "could not normalize SPIR-V";
    return result;
  }
  if (cooperativeMatrix && result.functionConstants.empty()) {
    auto cleaned = eliminateDeadCooperativeMatrices(result.words);
    if (!cleaned.empty()) result.words = std::move(cleaned);
  }
  // Preserve the WorkgroupSize override and any runtime specialization constants.
  if (physicalAddressing && !workgroupSize && result.functionConstants.empty()) {
    auto cleaned = eliminateUnusedPhysicalStorage(result.words);
    if (!cleaned.empty()) result.words = std::move(cleaned);
  }
  if (subgroupCapabilities) {
    auto cleaned = trimUnusedSubgroupCapabilities(result.words.data(), result.words.size());
    if (!cleaned.empty()) result.words = std::move(cleaned);
  }
  return result;
}

}  // namespace spirv2air::detail
