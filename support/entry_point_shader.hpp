#pragma once

#include "gtest/gtest.h"

#include <filesystem>
#include <fstream>

#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKShaderModule.hpp"

namespace MayaFlux::Test::EntryPoints {

/**
 * Two compute functions. eleven, of 8 invocations, writes 11 to the first word of binding 0. pushed, of
 * 16 by 2, writes the second word of its push constants to the first word of binding 1.
 */
inline constexpr const char* k_two_kernels = R"(OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %eleven "eleven" %one
OpEntryPoint GLCompute %pushed "pushed" %other %push
OpExecutionMode %eleven LocalSize 8 1 1
OpExecutionMode %pushed LocalSize 16 2 1
OpDecorate %words ArrayStride 4
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %constants Block
OpMemberDecorate %constants 0 Offset 0
OpMemberDecorate %constants 1 Offset 4
OpDecorate %one DescriptorSet 0
OpDecorate %one Binding 0
OpDecorate %other DescriptorSet 0
OpDecorate %other Binding 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c11 = OpConstant %uint 11
%words = OpTypeRuntimeArray %uint
%block = OpTypeStruct %words
%constants = OpTypeStruct %uint %uint
%block_ptr = OpTypePointer StorageBuffer %block
%word_ptr = OpTypePointer StorageBuffer %uint
%constants_ptr = OpTypePointer PushConstant %constants
%constant_ptr = OpTypePointer PushConstant %uint
%one = OpVariable %block_ptr StorageBuffer
%other = OpVariable %block_ptr StorageBuffer
%push = OpVariable %constants_ptr PushConstant
%eleven = OpFunction %void None %fn
%a = OpLabel
%a_at = OpAccessChain %word_ptr %one %c0 %c0
OpStore %a_at %c11
OpReturn
OpFunctionEnd
%pushed = OpFunction %void None %fn
%b = OpLabel
%b_from = OpAccessChain %constant_ptr %push %c1
%b_value = OpLoad %uint %b_from
%b_at = OpAccessChain %word_ptr %other %c0 %c0
OpStore %b_at %b_value
OpReturn
OpFunctionEnd
)";

/** A vertex and a fragment shader, both called main. */
inline constexpr const char* k_two_stages = R"(OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %vertex "main" %position
OpEntryPoint Fragment %fragment "main" %color
OpExecutionMode %fragment OriginUpperLeft
OpDecorate %position BuiltIn Position
OpDecorate %color Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%vec4 = OpTypeVector %float 4
%f1 = OpConstant %float 1
%ones = OpConstantComposite %vec4 %f1 %f1 %f1 %f1
%out_ptr = OpTypePointer Output %vec4
%position = OpVariable %out_ptr Output
%color = OpVariable %out_ptr Output
%vertex = OpFunction %void None %fn
%a = OpLabel
OpStore %position %ones
OpReturn
OpFunctionEnd
%fragment = OpFunction %void None %fn
%b = OpLabel
OpStore %color %ones
OpReturn
OpFunctionEnd
)";

/** Two functions of a GLSL source that has no main. */
inline constexpr const char* k_two_functions = R"(#version 460
layout(local_size_x = 4) in;
layout(set = 0, binding = 0, std430) buffer Words { uint words[]; };
void doubled() { words[gl_GlobalInvocationID.x] *= 2u; }
void raised() { words[gl_GlobalInvocationID.x] += 100u; }
)";

/** Assemble a module and write it to a file in the working directory. stage and entry_point are one of its functions. */
inline void write_spirv(vk::Device device, const std::filesystem::path& file, const char* text, vk::ShaderStageFlagBits stage, const char* entry_point)
{
    Core::VKShaderModule module;
    module.set_preserve_spirv(true);
    ASSERT_TRUE(module.create_from_spirv_asm(device, text, stage, entry_point));
    const auto& words = module.get_spirv();
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
    module.cleanup(device);
}

}
