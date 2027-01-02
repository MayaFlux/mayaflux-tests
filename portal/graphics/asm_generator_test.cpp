#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <initializer_list>
#include <string_view>

#include "MayaFlux/Portal/Graphics/ShaderFoundry.hpp"
#include "MayaFlux/Portal/Graphics/ShaderSpec.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::GpuDataFormat;
    using Portal::Graphics::BindingDirection;
    using Portal::Graphics::KernelOp;
    using Portal::Graphics::KernelTemplate;
    using Portal::Graphics::ShaderSpec;
    using Portal::Graphics::detail::emit_glsl_kernel;
    using Portal::Graphics::detail::emit_spirv_asm;

    struct Expectation {
        std::string_view needle;
        std::string_view reason;
    };

    ::testing::AssertionResult contains_all(const std::string& text, std::initializer_list<Expectation> expected)
    {
        std::string missing;
        for (const auto& e : expected) {
            if (text.find(e.needle) == std::string::npos) {
                missing += "  missing: " + std::string(e.needle) + "   (" + std::string(e.reason) + ")\n";
            }
        }
        if (missing.empty()) {
            return ::testing::AssertionSuccess();
        }
        return ::testing::AssertionFailure() << "\n"
                                             << missing << "---- emitted ----\n"
                                             << text << "-----------------\n";
    }

    ::testing::AssertionResult contains_none(const std::string& text, std::initializer_list<Expectation> forbidden)
    {
        std::string present;
        for (const auto& e : forbidden) {
            if (text.find(e.needle) != std::string::npos) {
                present += "  unexpected: " + std::string(e.needle) + "   (" + std::string(e.reason) + ")\n";
            }
        }
        if (present.empty()) {
            return ::testing::AssertionSuccess();
        }
        return ::testing::AssertionFailure() << "\n"
                                             << present << "---- emitted ----\n"
                                             << text << "-----------------\n";
    }

    ShaderSpec ssbo_spec(KernelOp op, std::size_t pc_count, GpuDataFormat format = GpuDataFormat::FLOAT32)
    {
        ShaderSpec::Assemble assemble;
        assemble.ssbo("sig", BindingDirection::InOut, format);
        if (pc_count > 0) {
            assemble.pc("a");
        }
        if (pc_count > 1) {
            assemble.pc("b");
        }
        return assemble.op(op).build();
    }

    ShaderSpec two_input_ssbo_spec(KernelOp op, std::size_t pc_count)
    {
        ShaderSpec::Assemble assemble;
        assemble.ssbo("a", BindingDirection::Input, GpuDataFormat::FLOAT32)
            .ssbo("b", BindingDirection::Input, GpuDataFormat::FLOAT32)
            .ssbo("out", BindingDirection::Output, GpuDataFormat::FLOAT32);
        if (pc_count > 0) {
            assemble.pc("p");
        }
        return assemble.op(op).build();
    }

    // ------------------------------------------------------------------
    // Module header and layout
    // ------------------------------------------------------------------

    TEST(AsmGeneratorTest, EntryPointListsTheInterfaceAndTheWorkgroupSizeIsEmitted)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .ssbo("sig", BindingDirection::InOut, GpuDataFormat::FLOAT32)
                                    .pc("gain")
                                    .op(KernelOp::Scale)
                                    .workgroup(64, 2, 1)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(spec),
            { { "OpCapability Shader", "base capability" },
                { "OpMemoryModel Logical GLSL450", "memory model" },
                { "OpEntryPoint GLCompute %main \"main\" %gid_var %buf_sig %pc", "interface names the buffer and the push constants" },
                { "OpExecutionMode %main LocalSize 64 2 1", "workgroup size from the spec" } }));
    }

    TEST(AsmGeneratorTest, PushConstantMembersAreDecoratedWithStd430Offsets)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .ssbo("sig", BindingDirection::InOut, GpuDataFormat::FLOAT32)
                                    .pc("a")
                                    .pc("b", GpuDataFormat::UINT32)
                                    .pc("tint", GpuDataFormat::VEC4_F32)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(spec),
            { { "OpMemberDecorate %pc_blk 0 Offset 0", "first member at the start" },
                { "OpMemberDecorate %pc_blk 1 Offset 4", "scalar follows scalar" },
                { "OpMemberDecorate %pc_blk 2 Offset 16", "vec4 aligns to sixteen" } }));
    }

    TEST(AsmGeneratorTest, FloatOnlyPushConstantsKeepPackedOffsets)
    {
        const std::string text = emit_spirv_asm(ssbo_spec(KernelOp::Scale, 2));

        EXPECT_TRUE(contains_all(text,
            { { "OpMemberDecorate %pc_blk 0 Offset 0", "first" },
                { "OpMemberDecorate %pc_blk 1 Offset 4", "second" } }));
    }

    TEST(AsmGeneratorTest, InterfaceOmitsPushConstantsWhenNoneAreDeclared)
    {
        const std::string text = emit_spirv_asm(ssbo_spec(KernelOp::Abs, 0));

        EXPECT_TRUE(contains_all(text, { { "OpEntryPoint GLCompute %main \"main\" %gid_var %buf_sig\n", "interface ends at the buffer" } }));
        EXPECT_TRUE(contains_none(text, { { "%pc ", "no push constant variable referenced" } }));
    }

    TEST(AsmGeneratorTest, ReductionAndScanAddTheLocalInvocationIdToTheInterface)
    {
        const ShaderSpec reduction = ShaderSpec::Assemble {}
                                         .ssbo("data", BindingDirection::InOut, GpuDataFormat::FLOAT32)
                                         .tmpl(KernelTemplate::Reduction)
                                         .op(KernelOp::Sum)
                                         .workgroup(256, 1, 1)
                                         .build();
        const ShaderSpec scan = ShaderSpec::Assemble {}
                                    .ssbo("data", BindingDirection::InOut, GpuDataFormat::FLOAT32)
                                    .tmpl(KernelTemplate::Scan)
                                    .op(KernelOp::ScanSum)
                                    .workgroup(256, 1, 1)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(reduction), { { "%buf_data %lid_var", "local id in the interface" } }));
        EXPECT_TRUE(contains_all(emit_spirv_asm(scan), { { "%buf_data %lid_var", "local id in the interface" } }));
    }

    TEST(AsmGeneratorTest, ImageDirectionsDecoratePerAccessAndKeepTheirBindingIndices)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .storage_image("src", BindingDirection::Input)
                                    .storage_image("dst", BindingDirection::Output)
                                    .op(KernelOp::Abs)
                                    .workgroup(8, 8, 1)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(spec),
            { { "OpDecorate %img_src Binding 0", "first binding" },
                { "OpDecorate %img_dst Binding 1", "second binding" },
                { "OpDecorate %img_src NonWritable", "input image is read only" },
                { "OpDecorate %img_dst NonReadable", "output image is write only" } }));
    }

    TEST(AsmGeneratorTest, SameSpecEmitsIdenticalTextAndDifferentOpsDoNot)
    {
        const std::string first = emit_spirv_asm(ssbo_spec(KernelOp::Scale, 1));
        const std::string second = emit_spirv_asm(ssbo_spec(KernelOp::Scale, 1));
        const std::string other = emit_spirv_asm(ssbo_spec(KernelOp::Offset, 1));

        EXPECT_EQ(first, second);
        EXPECT_NE(first, other);
    }

    // ------------------------------------------------------------------
    // SSBO element types
    // ------------------------------------------------------------------

    TEST(AsmGeneratorTest, ScalarSsboUsesFloatElementsOfStrideFour)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .ssbo("sig", BindingDirection::InOut, GpuDataFormat::FLOAT32)
                                    .pc("gain")
                                    .op(KernelOp::Scale)
                                    .build();

        const std::string text = emit_spirv_asm(spec);

        EXPECT_TRUE(contains_all(text,
            { { "OpDecorate %rta_sig ArrayStride 4", "scalar stride" },
                { "%rta_sig = OpTypeRuntimeArray %f32", "scalar element type" },
                { "%pelem_sig = OpTypePointer StorageBuffer %f32", "element pointer" },
                { "OpFMul %f32", "scalar multiply" } }));
        EXPECT_TRUE(contains_none(text,
            { { "OpVectorTimesScalar", "vector op in a scalar shader" },
                { "%v4f32 = OpTypeVector", "vector type in a scalar shader" } }));
    }

    TEST(AsmGeneratorTest, Vec4SsboUsesVectorElementsOfStrideSixteen)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .ssbo("sig", BindingDirection::InOut, GpuDataFormat::VEC4_F32)
                                    .pc("gain")
                                    .op(KernelOp::Scale)
                                    .build();

        const std::string text = emit_spirv_asm(spec);

        EXPECT_TRUE(contains_all(text,
            { { "OpDecorate %rta_sig ArrayStride 16", "vec4 stride" },
                { "%v4f32 = OpTypeVector", "vector type declared" },
                { "%rta_sig = OpTypeRuntimeArray %v4f32", "vector element type" },
                { "%pelem_sig = OpTypePointer StorageBuffer %v4f32", "vector element pointer" },
                { "OpVectorTimesScalar %v4f32", "scale of a vector by a scalar" } }));
        EXPECT_TRUE(contains_none(text, { { "%pf32_sig", "pointer name of the old scalar-only layout" } }));
    }

    TEST(AsmGeneratorTest, EachSsboGetsItsOwnBlockAndBinding)
    {
        const std::string text = emit_spirv_asm(two_input_ssbo_spec(KernelOp::Add, 0));

        EXPECT_TRUE(contains_all(text,
            { { "OpDecorate %buf_a Binding 0", "first binding" },
                { "OpDecorate %buf_b Binding 1", "second binding" },
                { "OpDecorate %buf_out Binding 2", "third binding" },
                { "OpDecorate %buf_a DescriptorSet 0", "set of the first binding" } }));
    }

    // ------------------------------------------------------------------
    // Elementwise lowering
    // ------------------------------------------------------------------

    struct OpCase {
        std::string_view name;
        KernelOp op;
        std::size_t pc_count;
        std::string_view expected;
    };

    std::string case_name(const ::testing::TestParamInfo<OpCase>& info)
    {
        return std::string(info.param.name);
    }

    class AsmUnaryOpTest : public ::testing::TestWithParam<OpCase> { };

    TEST_P(AsmUnaryOpTest, LowersToItsInstructionOverTheLoadedElement)
    {
        const auto& param = GetParam();

        const std::string text = emit_spirv_asm(ssbo_spec(param.op, param.pc_count));

        EXPECT_TRUE(contains_all(text,
            { { param.expected, "instruction for the op" },
                { "OpFunctionEnd", "module is complete" } }));
    }

    INSTANTIATE_TEST_SUITE_P(Arithmetic, AsmUnaryOpTest,
        ::testing::Values(
            OpCase { "Scale", KernelOp::Scale, 1, "%res = OpFMul %f32 %val_sig %pc_a" },
            OpCase { "ScaleOffset", KernelOp::ScaleOffset, 2, "%res = OpFAdd %f32 %mul %pc_b" },
            OpCase { "Offset", KernelOp::Offset, 1, "%res = OpFAdd %f32 %val_sig %pc_a" },
            OpCase { "Clip", KernelOp::Clip, 2, "OpExtInst %f32 %glsl FClamp %val_sig %pc_a %pc_b" },
            OpCase { "Abs", KernelOp::Abs, 0, "OpExtInst %f32 %glsl FAbs %val_sig" },
            OpCase { "Negate", KernelOp::Negate, 0, "%res = OpFNegate %f32 %val_sig" },
            OpCase { "Fma", KernelOp::Fma, 2, "OpExtInst %f32 %glsl Fma %val_sig %pc_a %pc_b" },
            OpCase { "Floor", KernelOp::Floor, 0, "OpExtInst %f32 %glsl Floor %val_sig" },
            OpCase { "Ceil", KernelOp::Ceil, 0, "OpExtInst %f32 %glsl Ceil %val_sig" },
            OpCase { "Round", KernelOp::Round, 0, "OpExtInst %f32 %glsl Round %val_sig" },
            OpCase { "Trunc", KernelOp::Trunc, 0, "OpExtInst %f32 %glsl Trunc %val_sig" },
            OpCase { "Fract", KernelOp::Fract, 0, "OpExtInst %f32 %glsl Fract %val_sig" },
            OpCase { "Sqrt", KernelOp::Sqrt, 0, "OpExtInst %f32 %glsl Sqrt %val_sig" },
            OpCase { "InverseSqrt", KernelOp::InverseSqrt, 0, "OpExtInst %f32 %glsl InverseSqrt %val_sig" },
            OpCase { "IndexScale", KernelOp::IndexScale, 0, "%res = OpFMul %f32 %val_sig %i_f32" }),
        case_name);

    INSTANTIATE_TEST_SUITE_P(Transcendental, AsmUnaryOpTest,
        ::testing::Values(
            OpCase { "Sin", KernelOp::Sin, 0, "OpExtInst %f32 %glsl Sin %val_sig" },
            OpCase { "Cos", KernelOp::Cos, 0, "OpExtInst %f32 %glsl Cos %val_sig" },
            OpCase { "Tan", KernelOp::Tan, 0, "OpExtInst %f32 %glsl Tan %val_sig" },
            OpCase { "Asin", KernelOp::Asin, 0, "OpExtInst %f32 %glsl Asin %val_sig" },
            OpCase { "Acos", KernelOp::Acos, 0, "OpExtInst %f32 %glsl Acos %val_sig" },
            OpCase { "Atan", KernelOp::Atan, 0, "OpExtInst %f32 %glsl Atan %val_sig" },
            OpCase { "Sinh", KernelOp::Sinh, 0, "OpExtInst %f32 %glsl Sinh %val_sig" },
            OpCase { "Cosh", KernelOp::Cosh, 0, "OpExtInst %f32 %glsl Cosh %val_sig" },
            OpCase { "Tanh", KernelOp::Tanh, 0, "OpExtInst %f32 %glsl Tanh %val_sig" },
            OpCase { "Exp", KernelOp::Exp, 0, "OpExtInst %f32 %glsl Exp %val_sig" },
            OpCase { "Exp2", KernelOp::Exp2, 0, "OpExtInst %f32 %glsl Exp2 %val_sig" },
            OpCase { "Log", KernelOp::Log, 0, "OpExtInst %f32 %glsl Log %val_sig" },
            OpCase { "Log2", KernelOp::Log2, 0, "OpExtInst %f32 %glsl Log2 %val_sig" }),
        case_name);

    class AsmBinaryOpTest : public ::testing::TestWithParam<OpCase> { };

    TEST_P(AsmBinaryOpTest, LowersToItsInstructionOverBothLoadedElements)
    {
        const auto& param = GetParam();

        const std::string text = emit_spirv_asm(two_input_ssbo_spec(param.op, param.pc_count));

        EXPECT_TRUE(contains_all(text,
            { { param.expected, "instruction for the op" },
                { "%gep_out = OpAccessChain %pelem_out %buf_out %c0u %i", "output element addressed" },
                { "OpFunctionEnd", "module is complete" } }));
    }

    INSTANTIATE_TEST_SUITE_P(TwoSsbo, AsmBinaryOpTest,
        ::testing::Values(
            OpCase { "Add", KernelOp::Add, 0, "%res = OpFAdd %f32 %val_a %val_b" },
            OpCase { "Multiply", KernelOp::Multiply, 0, "%res = OpFMul %f32 %val_a %val_b" },
            OpCase { "Sub", KernelOp::Sub, 0, "%res = OpFSub %f32 %val_a %val_b" },
            OpCase { "Mix", KernelOp::Mix, 1, "%scl = OpFMul %f32 %dlt %pc_p" },
            OpCase { "Pow", KernelOp::Pow, 0, "OpExtInst %f32 %glsl Pow %val_a %val_b" },
            OpCase { "Atan2", KernelOp::Atan2, 0, "OpExtInst %f32 %glsl Atan2 %val_a %val_b" },
            OpCase { "Min", KernelOp::Min, 0, "OpExtInst %f32 %glsl FMin %val_a %val_b" },
            OpCase { "MaxTwo", KernelOp::MaxTwo, 0, "OpExtInst %f32 %glsl FMax %val_a %val_b" },
            OpCase { "Step", KernelOp::Step, 0, "OpExtInst %f32 %glsl Step %val_a %val_b" },
            OpCase { "SmoothStep", KernelOp::SmoothStep, 1, "OpExtInst %f32 %glsl SmoothStep %val_a %val_b %pc_p" }),
        case_name);

    class AsmVectorOpTest : public ::testing::TestWithParam<OpCase> { };

    TEST_P(AsmVectorOpTest, KeepsTheVectorElementTypeOnTheResult)
    {
        const auto& param = GetParam();

        const std::string text = emit_spirv_asm(ssbo_spec(param.op, param.pc_count, GpuDataFormat::VEC4_F32));

        EXPECT_TRUE(contains_all(text, { { param.expected, "result typed as the vec4 element" } }));
    }

    INSTANTIATE_TEST_SUITE_P(Vec4, AsmVectorOpTest,
        ::testing::Values(
            OpCase { "Scale", KernelOp::Scale, 1, "%res = OpVectorTimesScalar %v4f32 %val_sig %pc_a" },
            OpCase { "Offset", KernelOp::Offset, 1, "%res = OpFAdd %v4f32 %val_sig %spc_a" },
            OpCase { "Abs", KernelOp::Abs, 0, "OpExtInst %v4f32 %glsl FAbs %val_sig" },
            OpCase { "Negate", KernelOp::Negate, 0, "%res = OpFNegate %v4f32 %val_sig" },
            OpCase { "Floor", KernelOp::Floor, 0, "OpExtInst %v4f32 %glsl Floor %val_sig" },
            OpCase { "Sqrt", KernelOp::Sqrt, 0, "OpExtInst %v4f32 %glsl Sqrt %val_sig" },
            OpCase { "Sin", KernelOp::Sin, 0, "OpExtInst %v4f32 %glsl Sin %val_sig" },
            OpCase { "Ceil", KernelOp::Ceil, 0, "OpExtInst %v4f32 %glsl Ceil %val_sig" },
            OpCase { "InverseSqrt", KernelOp::InverseSqrt, 0, "OpExtInst %v4f32 %glsl InverseSqrt %val_sig" },
            OpCase { "Exp", KernelOp::Exp, 0, "OpExtInst %v4f32 %glsl Exp %val_sig" },
            OpCase { "Fma", KernelOp::Fma, 2, "OpExtInst %v4f32 %glsl Fma %val_sig %spc_a %spc_b" }),
        case_name);

    // ------------------------------------------------------------------
    // Image templates
    // ------------------------------------------------------------------

    TEST(AsmGeneratorTest, SingleInputImageReadsOnceScalesPerChannelAndWrites)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .storage_image("src", BindingDirection::Input)
                                    .storage_image("dst", BindingDirection::Output)
                                    .pc("gain")
                                    .op(KernelOp::Scale)
                                    .workgroup(8, 8, 1)
                                    .build();

        const std::string text = emit_spirv_asm(spec);

        EXPECT_TRUE(contains_all(text,
            { { "StorageImageWriteWithoutFormat", "output image capability" },
                { "StorageImageReadWithoutFormat", "input image capability" },
                { "%raw_in0", "first image read result" },
                { "OpImageRead %v4f32 %img_in_val0", "input read" },
                { "OpFMul %f32", "scale applied per channel" },
                { "OpImageWrite %img_out_val", "output write" } }));
        EXPECT_TRUE(contains_none(text, { { "%raw_in1", "no second input was declared" } }));
    }

    TEST(AsmGeneratorTest, TwoInputImageReadsBothAndSubtractsPerChannel)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .storage_image("a", BindingDirection::Input)
                                    .storage_image("b", BindingDirection::Input)
                                    .storage_image("out", BindingDirection::Output)
                                    .op(KernelOp::Sub)
                                    .workgroup(8, 8, 1)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(spec),
            { { "StorageImageReadWithoutFormat", "input image capability" },
                { "StorageImageWriteWithoutFormat", "output image capability" },
                { "%raw_in0", "first image read result" },
                { "%raw_in1", "second image read result" },
                { "OpImageRead %v4f32 %img_in_val0", "first input read" },
                { "OpImageRead %v4f32 %img_in_val1", "second input read" },
                { "OpFSub %f32", "subtraction per channel" },
                { "OpImageWrite %img_out_val", "output write" } }));
    }

    TEST(AsmGeneratorTest, SampledTextureIsSampledAtExplicitLodZero)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .texture("src")
                                    .storage_image("dst", BindingDirection::Output)
                                    .pc("width")
                                    .pc("height")
                                    .op(KernelOp::Scale)
                                    .pc("gain")
                                    .workgroup(8, 8, 1)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(spec),
            { { "OpTypeSampler", "sampler type" },
                { "OpTypeImage %f32 2D 0 0 0 1", "sampled, not storage, image type" },
                { "OpTypeSampledImage", "combined type" },
                { "%tex_src", "texture variable" },
                { "OpDecorate %tex_src DescriptorSet", "texture decoration" },
                { "\"main\" %gid_var %tex_src", "texture in the entry point interface" },
                { "OpCompositeConstruct %v2f32", "uv coordinate" },
                { "OpImageSampleExplicitLod", "sample instruction" },
                { "Lod %lod_zero", "level of detail zero" },
                { "OpImageWrite %img_out_val", "output write" } }));
    }

    TEST(AsmGeneratorTest, CompareGeOnAnImageSelectsOneOrZeroAgainstTheThreshold)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .storage_image("src", BindingDirection::Input)
                                    .storage_image("out", BindingDirection::Output)
                                    .pc("threshold")
                                    .op(KernelOp::CompareGE)
                                    .workgroup(8, 8, 1)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(spec),
            { { "%pc_threshold", "threshold loaded" },
                { "OpImageRead %v4f32 %img_in_val0", "input read" },
                { "%bool", "boolean type" },
                { "OpFOrdGreaterThanEqual %bool", "comparison" },
                { "OpSelect %f32", "one or zero selected" },
                { "OpImageWrite %img_out", "output write" } }));
    }

    TEST(AsmGeneratorTest, ChannelDotOnAnImageWeightsEveryChannelAndBroadcastsTheSum)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .storage_image("src", BindingDirection::Input)
                                    .storage_image("out", BindingDirection::Output)
                                    .pc("wr")
                                    .pc("wg")
                                    .pc("wb")
                                    .pc("wa")
                                    .op(KernelOp::ChannelDot)
                                    .workgroup(8, 8, 1)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(spec),
            { { "OpImageRead %v4f32 %img_in_val0", "input read" },
                { "%pc_wr", "red weight" },
                { "%pc_wg", "green weight" },
                { "%pc_wb", "blue weight" },
                { "%pc_wa", "alpha weight" },
                { "%dot_r", "partial product" },
                { "%dot_val", "accumulated dot" },
                { "OpCompositeConstruct %v4f32 %dot_val %dot_val %dot_val %dot_val", "broadcast to all channels" },
                { "OpImageWrite %img_out", "output write" } }));
    }

    TEST(AsmGeneratorTest, ChannelReplicateOnAnImageCopiesTheFirstChannelAndSetsOpaqueAlpha)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .storage_image("src", BindingDirection::Input)
                                    .storage_image("out", BindingDirection::Output)
                                    .op(KernelOp::ChannelReplicate)
                                    .workgroup(8, 8, 1)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(spec),
            { { "OpImageRead %v4f32 %img_in_val0", "input read" },
                { "OpCompositeExtract %f32", "channel extracted" },
                { "OpConstant %f32 1.0", "alpha constant" },
                { "OpCompositeConstruct %v4f32", "broadcast" },
                { "OpImageWrite %img_out", "output write" } }));
    }

    // ------------------------------------------------------------------
    // Structured templates
    // ------------------------------------------------------------------

    TEST(AsmGeneratorTest, ReductionUsesLocalInvocationsAndASharedMemoryTree)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .ssbo("data", BindingDirection::InOut, GpuDataFormat::FLOAT32)
                                    .tmpl(KernelTemplate::Reduction)
                                    .op(KernelOp::Sum)
                                    .workgroup(256, 1, 1)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(spec),
            { { "%lid_var", "local invocation variable" },
                { "BuiltIn LocalInvocationId", "local invocation builtin" },
                { "%arr_sh_t", "workgroup array type" },
                { "%shared", "shared variable" },
                { "OpLoopMerge", "structured loop" },
                { "OpPhi %u32", "stride loop variable" },
                { "OpControlBarrier", "barrier between steps" },
                { "OpFAdd %f32", "sum combine" },
                { "OpULessThan", "active-lane guard" },
                { "loop_hdr", "back edge target" } }));
    }

    ShaderSpec segmented_spec(KernelOp op, Portal::Graphics::ReductionMap map, uint32_t workgroup = 64)
    {
        return ShaderSpec::Assemble {}
            .tmpl(KernelTemplate::SegmentedReduction)
            .op(op)
            .map(map)
            .ssbo("values", BindingDirection::Input, GpuDataFormat::VEC2_U32)
            .ssbo("result", BindingDirection::Output, GpuDataFormat::VEC2_U32)
            .pc("length", GpuDataFormat::UINT32)
            .pc("stride", GpuDataFormat::UINT32)
            .pc("offset", GpuDataFormat::UINT32)
            .workgroup(workgroup)
            .build();
    }

    TEST(SegmentedReductionAsmTest, DeclaresWorkgroupAndLocalInvocationBuiltinsAndTheSharedTree)
    {
        const std::string text = emit_spirv_asm(segmented_spec(KernelOp::Sum, Portal::Graphics::ReductionMap::Identity));

        EXPECT_TRUE(contains_all(text,
            { { "%wgid_var %sr_shared", "SPIR-V 1.4 and later lists every global the entry point uses" },
                { "BuiltIn WorkgroupId", "the workgroup is the segment" },
                { "BuiltIn LocalInvocationId", "invocations stride across the segment" },
                { "OpTypeArray %v2u32 %sr_local", "shared memory holds one word pair per invocation" },
                { "OpControlBarrier", "the tree synchronises between levels" },
                { "OpLoopMerge", "the stride loop and the tree loop are structured" },
                { "%sr_op = OpAccessChain %pelem_result %buf_result %c0u %sr_seg", "the result lands at the workgroup index" } }));
    }

    TEST(SegmentedReductionAsmTest, SumEmitsOnlyTheSoftDoubleAddition)
    {
        const std::string text = emit_spirv_asm(segmented_spec(KernelOp::Sum, Portal::Graphics::ReductionMap::Identity));

        EXPECT_TRUE(contains_all(text,
            { { "%sd_f64_add = OpFunction %v2u32", "addition is defined" },
                { "OpFunctionCall %v2u32 %sd_f64_add", "the combine calls it" },
                { "OpUGreaterThanEqual", "alignment shifts are guarded" } }));
        EXPECT_TRUE(contains_none(text,
            { { "%sd_f64_mul = OpFunction", "no square map, no multiply" },
                { "%sd_f64_less = OpFunction", "no ordering combine, no comparison" },
                { "OpFAdd", "arithmetic is integer only" },
                { "OpCapability Float64", "no device float64" },
                { "OpCapability Int64", "no device int64" } }));
    }

    TEST(SegmentedReductionAsmTest, SquareMapAddsTheMultiplyAndUsesTheExtendedProduct)
    {
        const std::string text = emit_spirv_asm(segmented_spec(KernelOp::Sum, Portal::Graphics::ReductionMap::Square));

        EXPECT_TRUE(contains_all(text,
            { { "%sd_f64_mul = OpFunction %v2u32", "multiply is defined" },
                { "OpUMulExtended", "32 by 32 products keep their high word" },
                { "OpFunctionCall %v2u32 %sd_f64_mul %sr_x0 %sr_x0", "the element is squared" } }));
    }

    TEST(SegmentedReductionAsmTest, AbsMapClearsTheSignBitWithoutCallingSoftDouble)
    {
        const std::string text = emit_spirv_asm(segmented_spec(KernelOp::Max, Portal::Graphics::ReductionMap::Abs));

        EXPECT_TRUE(contains_all(text,
            { { "OpBitwiseAnd %u32 %sr_x0hi %sr_abs", "abs is a mask on the high word" },
                { "%sd_f64_less = OpFunction %bool", "max compares by order key" } }));
        EXPECT_TRUE(contains_none(text,
            { { "%sd_f64_add = OpFunction", "max does not add" },
                { "%sd_f64_mul = OpFunction", "abs does not multiply" } }));
    }

    TEST(SegmentedReductionAsmTest, MaxStartsFromTheSmallestKeyAndMinFromTheLargest)
    {
        const std::string max_text = emit_spirv_asm(segmented_spec(KernelOp::Max, Portal::Graphics::ReductionMap::Identity));
        const std::string min_text = emit_spirv_asm(segmented_spec(KernelOp::Min, Portal::Graphics::ReductionMap::Identity));

        EXPECT_TRUE(contains_all(max_text, { { "%sr_id_hi = OpConstant %u32 4293918720", "-inf high word" } }));
        EXPECT_TRUE(contains_all(min_text, { { "%sr_id_hi = OpConstant %u32 2146959360", "NaN high word, the largest key" } }));
    }

    TEST(SegmentedReductionAsmTest, SoftDoubleFunctionsFollowEveryGlobalDeclaration)
    {
        const std::string text = emit_spirv_asm(segmented_spec(KernelOp::Sum, Portal::Graphics::ReductionMap::Square));

        const auto last_global = text.find("%sr_pf_u32 = OpTypePointer Function %u32");
        const auto last_constant = text.rfind(" = OpConstant %u32 ", text.find("OpFunction"));
        const auto first_function = text.find("OpFunction");

        ASSERT_NE(last_global, std::string::npos);
        ASSERT_NE(first_function, std::string::npos);
        EXPECT_LT(last_global, first_function);
        EXPECT_LT(last_constant, first_function);
    }

    TEST(SegmentedReductionAsmTest, WorkgroupSizeIsTheSharedArrayLength)
    {
        const std::string text = emit_spirv_asm(segmented_spec(KernelOp::Sum, Portal::Graphics::ReductionMap::Identity, 128));

        EXPECT_TRUE(contains_all(text,
            { { "%sr_local = OpConstant %u32 128", "array length follows the workgroup" },
                { "LocalSize 128 1 1", "execution mode matches" } }));
    }

    TEST(SegmentedReductionAsmTest, AMalformedSpecEmitsNoEntryPoint)
    {
        auto not_power_of_two = segmented_spec(KernelOp::Sum, Portal::Graphics::ReductionMap::Identity, 96);
        auto wrong_combine = segmented_spec(KernelOp::Scale, Portal::Graphics::ReductionMap::Identity);

        const ShaderSpec missing_output = ShaderSpec::Assemble {}
                                              .tmpl(KernelTemplate::SegmentedReduction)
                                              .op(KernelOp::Sum)
                                              .ssbo("values", BindingDirection::Input, GpuDataFormat::VEC2_U32)
                                              .pc("length", GpuDataFormat::UINT32)
                                              .pc("stride", GpuDataFormat::UINT32)
                                              .pc("offset", GpuDataFormat::UINT32)
                                              .build();

        EXPECT_TRUE(contains_none(emit_spirv_asm(not_power_of_two), { { "%main = OpFunction", "96 is not a power of two" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(wrong_combine), { { "%main = OpFunction", "Scale is not a combine" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(missing_output), { { "%main = OpFunction", "one binding is not enough" } }));
    }

    ShaderSpec fft_spec(uint32_t points, Portal::Graphics::SpectrumOutput output, uint32_t workgroup)
    {
        return ShaderSpec::Assemble {}
            .tmpl(KernelTemplate::FFT)
            .points(points)
            .spectrum(output)
            .ssbo("values", BindingDirection::Input, GpuDataFormat::VEC2_U32)
            .ssbo("twiddle", BindingDirection::Input, GpuDataFormat::VEC2_U32)
            .ssbo("window", BindingDirection::Input, GpuDataFormat::VEC2_U32)
            .ssbo("result", BindingDirection::Output, GpuDataFormat::VEC2_U32)
            .pc("length", GpuDataFormat::UINT32)
            .pc("stride", GpuDataFormat::UINT32)
            .pc("offset", GpuDataFormat::UINT32)
            .pc("scale_lo", GpuDataFormat::UINT32)
            .pc("scale_hi", GpuDataFormat::UINT32)
            .workgroup(workgroup)
            .build();
    }

    size_t occurrences(const std::string& text, std::string_view needle)
    {
        size_t count = 0;
        for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) {
            ++count;
        }
        return count;
    }

    std::string loop_bound(const std::string& text, std::string_view tag)
    {
        const auto test = text.find("%fft_" + std::string(tag) + "t = OpLabel");
        if (test == std::string::npos) {
            return {};
        }
        const auto branch = text.find("OpBranchConditional", test);
        const auto compare = text.rfind("OpULessThan", branch);
        const auto start = text.rfind(' ', text.find('\n', compare)) + 1;
        return text.substr(start, text.find('\n', compare) - start);
    }

    TEST(FftAsmTest, ListsTheWorkgroupBuiltinsAndSharedArraysInTheInterface)
    {
        const std::string text = emit_spirv_asm(fft_spec(64, Portal::Graphics::SpectrumOutput::Complex, 32));

        EXPECT_TRUE(contains_all(text,
            { { "%wgid_var %fft_re %fft_im", "SPIR-V 1.4 and later lists every global the entry point uses" },
                { "BuiltIn WorkgroupId", "the workgroup is the window" },
                { "BuiltIn LocalInvocationId", "invocations share the butterflies" },
                { "OpTypeArray %v2u32 %sd_k64", "one word pair per point, real and imaginary" },
                { "%sd_f64_add = OpFunction %v2u32", "butterflies add" },
                { "%sd_f64_mul = OpFunction %v2u32", "butterflies and the window multiply" },
                { "LocalSize 32 1 1", "execution mode matches the workgroup" } }));
        EXPECT_TRUE(contains_none(text,
            { { "OpFAdd", "arithmetic is integer only" },
                { "OpCapability Float64", "no device float64" },
                { "OpCapability Int64", "no device int64" },
                { "%sd_f64_less = OpFunction", "no ordering in an FFT" } }));
    }

    TEST(FftAsmTest, TheStagesLoopWithOneBarrierAfterTheLoadAndOneInTheStage)
    {
        struct Size {
            uint32_t points;
            uint32_t local;
            std::string_view stages;
        };
        for (const auto& [points, local, stages] : { Size { 2, 1, "%sd_k1" }, Size { 16, 8, "%sd_k4" }, Size { 256, 128, "%sd_k8" } }) {
            const std::string text = emit_spirv_asm(fft_spec(points, Portal::Graphics::SpectrumOutput::Complex, local));
            EXPECT_EQ(occurrences(text, "OpControlBarrier"), 2U) << points;
            EXPECT_EQ(occurrences(text, "OpLoopMerge %fft_sgm %fft_sgc None"), 1U) << points;
            EXPECT_EQ(loop_bound(text, "sg"), stages) << points;
        }
    }

    TEST(FftAsmTest, TheShaderCallsTheSameNumberOfOperationsAtEverySize)
    {
        for (const auto output : { Portal::Graphics::SpectrumOutput::Complex, Portal::Graphics::SpectrumOutput::Power }) {
            const size_t small = occurrences(emit_spirv_asm(fft_spec(16, output, 8)), "OpFunctionCall");
            EXPECT_GT(small, 0U);
            EXPECT_EQ(occurrences(emit_spirv_asm(fft_spec(1024, output, 256)), "OpFunctionCall"), small);
            EXPECT_EQ(occurrences(emit_spirv_asm(fft_spec(2048, output, 4)), "OpFunctionCall"), small);
        }
    }

    TEST(FftAsmTest, PowerOutputGuardsEachRoundOfBinsAndComplexOutputDoesNot)
    {
        const std::string power = emit_spirv_asm(fft_spec(8, Portal::Graphics::SpectrumOutput::Power, 2));
        const std::string complex = emit_spirv_asm(fft_spec(8, Portal::Graphics::SpectrumOutput::Complex, 2));

        EXPECT_EQ(loop_bound(power, "po"), "%sd_k3") << "five bins over two invocations take three rounds";
        EXPECT_EQ(occurrences(power, "OpSelectionMerge %fft_pm None"), 1U) << "one structured guard, in the loop";
        EXPECT_EQ(occurrences(power, "%fft_pw = OpLabel"), 1U);
        EXPECT_EQ(loop_bound(complex, "co"), "%sd_k4") << "eight points over two invocations take four rounds";
        EXPECT_TRUE(contains_none(complex, { { "%fft_pw", "every bin of a complex output is in range" } }));
    }

    ShaderSpec fft_projection_spec(uint32_t points, uint32_t descriptors, uint32_t workgroup, bool with_weights = true)
    {
        auto assemble = ShaderSpec::Assemble {};
        assemble.tmpl(KernelTemplate::FFT)
            .points(points)
            .spectrum(Portal::Graphics::SpectrumOutput::Projection)
            .descriptors(descriptors)
            .ssbo("values", BindingDirection::Input, GpuDataFormat::VEC2_U32)
            .ssbo("twiddle", BindingDirection::Input, GpuDataFormat::VEC2_U32)
            .ssbo("window", BindingDirection::Input, GpuDataFormat::VEC2_U32)
            .ssbo("result", BindingDirection::Output, GpuDataFormat::VEC2_U32);
        if (with_weights) {
            assemble.ssbo("weights", BindingDirection::Input, GpuDataFormat::VEC2_U32);
        }
        return assemble
            .pc("length", GpuDataFormat::UINT32)
            .pc("stride", GpuDataFormat::UINT32)
            .pc("offset", GpuDataFormat::UINT32)
            .pc("scale_lo", GpuDataFormat::UINT32)
            .pc("scale_hi", GpuDataFormat::UINT32)
            .workgroup(workgroup)
            .build();
    }

    TEST(FftAsmTest, AProjectionWritesPowerBackToSharedMemoryAndLoopsOverTheWeights)
    {
        const std::string text = emit_spirv_asm(fft_projection_spec(64, 5, 16));

        EXPECT_TRUE(contains_all(text,
            { { "%fft_acc = OpVariable %fft_pf_v2 Function", "the running sum of a row lives in a function variable" },
                { "OpLoopMerge %fft_lm %fft_lc None", "each row loops over the bins" },
                { "OpControlBarrier", "the power spectrum is complete before any row reads it" },
                { "%buf_weights", "the weights are a fifth binding" },
                { "%fft_dw = OpLabel", "a row is guarded against the descriptor count" } }));
        EXPECT_TRUE(contains_none(text, { { "OpFAdd", "arithmetic is integer only" } }));
    }

    TEST(FftAsmTest, ARowCountBeyondTheWorkgroupTakesMoreRounds)
    {
        const std::string text = emit_spirv_asm(fft_projection_spec(64, 70, 16));

        EXPECT_EQ(loop_bound(text, "ro"), "%sd_k5") << "70 rows over 16 invocations take five rounds";
        EXPECT_EQ(loop_bound(emit_spirv_asm(fft_projection_spec(64, 5, 16)), "ro"), "%sd_k1") << "five rows take one";
    }

    TEST(FftAsmTest, AProjectionWithoutWeightsOrRowsEmitsNoEntryPoint)
    {
        EXPECT_TRUE(contains_none(emit_spirv_asm(fft_projection_spec(64, 5, 16, false)), { { "%main = OpFunction", "no weights binding" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(fft_projection_spec(64, 0, 16)), { { "%main = OpFunction", "no rows" } }));
    }

    TEST(FftAsmTest, AMalformedSpecEmitsNoEntryPoint)
    {
        const ShaderSpec not_power_of_two = fft_spec(24, Portal::Graphics::SpectrumOutput::Complex, 4);
        const ShaderSpec too_large = fft_spec(4096, Portal::Graphics::SpectrumOutput::Complex, 256);
        const ShaderSpec too_wide = fft_spec(16, Portal::Graphics::SpectrumOutput::Complex, 16);
        const ShaderSpec odd_workgroup = fft_spec(16, Portal::Graphics::SpectrumOutput::Complex, 3);
        const ShaderSpec one_point = fft_spec(1, Portal::Graphics::SpectrumOutput::Complex, 1);

        const ShaderSpec two_bindings = ShaderSpec::Assemble {}
                                            .tmpl(KernelTemplate::FFT)
                                            .points(16)
                                            .ssbo("values", BindingDirection::Input, GpuDataFormat::VEC2_U32)
                                            .ssbo("result", BindingDirection::Output, GpuDataFormat::VEC2_U32)
                                            .workgroup(8)
                                            .build();

        for (const auto* spec : { &not_power_of_two, &too_large, &too_wide, &odd_workgroup, &one_point, &two_bindings }) {
            EXPECT_TRUE(contains_none(emit_spirv_asm(*spec), { { "%main = OpFunction", "the spec has no valid FFT shape" } }));
        }
    }

    TEST(AsmGeneratorTest, Convolve2dLoopsOverTheKernelWithClampedCoordinatesAndAccumulates)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .tmpl(KernelTemplate::Convolve2D)
                                    .storage_image("out", BindingDirection::Output)
                                    .storage_image("src", BindingDirection::Input)
                                    .ssbo("kernel", BindingDirection::Input, GpuDataFormat::FLOAT32)
                                    .pc("radius", GpuDataFormat::UINT32)
                                    .pc("width", GpuDataFormat::UINT32)
                                    .pc("height", GpuDataFormat::UINT32)
                                    .workgroup(8, 8, 1)
                                    .build();

        EXPECT_TRUE(contains_all(emit_spirv_asm(spec),
            { { "StorageImageReadWithoutFormat", "input image capability" },
                { "StorageImageWriteWithoutFormat", "output image capability" },
                { "%pc_radius", "radius loaded" },
                { "%pc_width", "width loaded" },
                { "%pc_height", "height loaded" },
                { "OpUGreaterThanEqual %bool", "out of bounds guard" },
                { "%ky_hdr", "outer loop" },
                { "%kx_hdr", "inner loop" },
                { "OpPhi %u32", "loop counter" },
                { "OpPhi %v4f32", "accumulator" },
                { "OpLoopMerge", "structured loops" },
                { "OpExtInst %i32 %glsl SMax", "clamp low" },
                { "OpExtInst %i32 %glsl SMin", "clamp high" },
                { "OpImageRead %v4f32 %img_src", "tap read" },
                { "%buf_kernel", "weight buffer" },
                { "OpFAdd %v4f32", "accumulate" },
                { "OpImageWrite %img_out", "output write" } }));
    }

    TEST(AsmGeneratorTest, StencilInvocationsOutsideTheGridReadAndWriteNothing)
    {
        for (const auto op : { KernelOp::Add, KernelOp::WeightedBlend }) {
            const std::string text = emit_spirv_asm(ShaderSpec::Assemble {}
                    .tmpl(KernelTemplate::Stencil)
                    .ssbo("state_in", BindingDirection::Input, GpuDataFormat::FLOAT32)
                    .ssbo("state_out", BindingDirection::Output, GpuDataFormat::FLOAT32)
                    .pc("width", GpuDataFormat::UINT32)
                    .pc("height", GpuDataFormat::UINT32)
                    .pc("rate", GpuDataFormat::FLOAT32)
                    .pc("neighbor_scale", GpuDataFormat::FLOAT32)
                    .op(op)
                    .workgroup(16, 16)
                    .build());

            EXPECT_TRUE(contains_all(text,
                { { "OpUGreaterThanEqual %bool %ix %pc_width", "columns past the width are skipped" },
                    { "OpUGreaterThanEqual %bool %iy %pc_height", "rows past the height are skipped" } }));
            EXPECT_EQ(occurrences(text, "OpStore "), 1U);

            const auto guard = text.find("OpBranchConditional %oob");
            const auto first_read = text.find("%buf_state_in %c0u", text.find("%main  = OpFunction"));
            const auto store = text.find("OpStore ");
            const auto merge = text.find("%main_merge = OpLabel");
            ASSERT_NE(guard, std::string::npos);
            ASSERT_NE(first_read, std::string::npos);
            ASSERT_NE(merge, std::string::npos);
            EXPECT_LT(guard, first_read);
            EXPECT_LT(guard, store);
            EXPECT_LT(store, merge);
        }
    }

    // ------------------------------------------------------------------
    // GLSL kernel path
    // ------------------------------------------------------------------

    ShaderSpec scale_kernel_spec()
    {
        return ShaderSpec::Assemble {}
            .ssbo("sig", BindingDirection::InOut, GpuDataFormat::FLOAT32)
            .pc("gain")
            .pc("count", GpuDataFormat::UINT32)
            .workgroup(64, 2, 1)
            .kernel(MF_KERNEL([](float* sig, float gain, uint32_t count, uint32_t i) {
                sig[i] = sig[i] * gain;
            }))
            .build();
    }

    TEST(GlslKernelTest, HeaderDeclaresTheVersionAndWorkgroupSize)
    {
        const std::string text = emit_glsl_kernel(scale_kernel_spec());

        EXPECT_EQ(text.rfind("#version 460\n", 0), 0U);
        EXPECT_TRUE(contains_all(text,
            { { "layout(local_size_x = 64, local_size_y = 2, local_size_z = 1) in;", "workgroup size from the spec" } }));
    }

    TEST(GlslKernelTest, SsbosBecomeStd430BlocksNamedAfterTheirBinding)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .ssbo("sig", BindingDirection::InOut, GpuDataFormat::FLOAT32)
                                    .ssbo("pos", BindingDirection::InOut, GpuDataFormat::VEC4_F32)
                                    .ssbo("ids", BindingDirection::Input, GpuDataFormat::UINT32)
                                    .kernel(MF_KERNEL([](float* sig, vec4* pos, uint* ids, uint32_t i) { }))
                                    .build();

        EXPECT_TRUE(contains_all(emit_glsl_kernel(spec),
            { { "layout(set = 0, binding = 0, std430) buffer Block_sig { float sig[]; };", "float block" },
                { "layout(set = 0, binding = 1, std430) buffer Block_pos { vec4 pos[]; };", "vec4 block" },
                { "layout(set = 0, binding = 2, std430) buffer Block_ids { uint ids[]; };", "uint block" } }));
    }

    TEST(GlslKernelTest, ImagesAndTexturesUseTheirOwnDeclarations)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .storage_image("src", BindingDirection::Input)
                                    .storage_image("dst", BindingDirection::Output)
                                    .texture("tex")
                                    .kernel(MF_KERNEL([](uint32_t i) { }))
                                    .build();

        EXPECT_TRUE(contains_all(emit_glsl_kernel(spec),
            { { "layout(set = 0, binding = 0, rgba32f) readonly uniform image2D src;", "input images are read only" },
                { "layout(set = 0, binding = 1, rgba32f) writeonly uniform image2D dst;", "output images are write only" },
                { "layout(set = 0, binding = 2) uniform sampler2D tex;", "sampled texture" } }));
    }

    TEST(GlslKernelTest, PushConstantsBecomeABlockAndLocalCopiesOfEachField)
    {
        const std::string text = emit_glsl_kernel(scale_kernel_spec());

        EXPECT_TRUE(contains_all(text,
            { { "layout(push_constant) uniform PC {\n    float gain;\n    uint count;\n} pc;", "block in declaration order" },
                { "    float gain = pc.gain;", "float field copied" },
                { "    uint count = pc.count;", "uint field copied" } }));
    }

    TEST(GlslKernelTest, NoPushConstantBlockIsEmittedWhenNoFieldIsDeclared)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .ssbo("sig", BindingDirection::InOut, GpuDataFormat::FLOAT32)
                                    .kernel(MF_KERNEL([](float* sig, uint32_t i) { sig[i] = 0.0f; }))
                                    .build();

        EXPECT_TRUE(contains_none(emit_glsl_kernel(spec), { { "push_constant", "no fields declared" } }));
    }

    TEST(GlslKernelTest, IndexIsDeclaredAndCoordOnlyWhenAnImageIsBound)
    {
        const ShaderSpec buffer_only = scale_kernel_spec();
        const ShaderSpec with_image = ShaderSpec::Assemble {}
                                          .storage_image("dst", BindingDirection::Output)
                                          .kernel(MF_KERNEL([](uint32_t i) { }))
                                          .build();

        const std::string buffer_text = emit_glsl_kernel(buffer_only);
        const std::string image_text = emit_glsl_kernel(with_image);

        EXPECT_TRUE(contains_all(buffer_text, { { "    uint i = gl_GlobalInvocationID.x;", "linear index" } }));
        EXPECT_TRUE(contains_none(buffer_text, { { "ivec2 coord", "no image bound" } }));
        EXPECT_TRUE(contains_all(image_text,
            { { "    uint i = gl_GlobalInvocationID.x;", "linear index" },
                { "    ivec2 coord = ivec2(gl_GlobalInvocationID.xy);", "pixel coordinate" } }));
    }

    TEST(GlslKernelTest, KernelBodyFollowsThePushConstantLocalsAndClosesMain)
    {
        const std::string text = emit_glsl_kernel(scale_kernel_spec());

        const auto locals = text.find("    uint count = pc.count;");
        const auto body = text.find("sig[i] = sig[i] * gain;");

        ASSERT_NE(locals, std::string::npos);
        ASSERT_NE(body, std::string::npos);
        EXPECT_LT(locals, body);
        EXPECT_EQ(text.substr(text.size() - 3), "\n}\n");
    }

    TEST(GlslKernelTest, FunctionsKeepFullSignaturesAndComeAfterPushConstantsBeforeMain)
    {
        const ShaderSpec spec = ShaderSpec::Assemble {}
                                    .ssbo("pos", BindingDirection::InOut, GpuDataFormat::VEC4_F32)
                                    .pc("dt")
                                    .function("vec3", "swirl", "vec3 p",
                                        "    vec3 axis = vec3(0.0f, 1.0f, 0.0f);\n"
                                        "    return cross(axis, p) * 2.0f;")
                                    .function("float", "falloff", "vec3 p",
                                        "    float d = length(p) / 3.0f;\n"
                                        "    return 1.0f - smoothstep(0.2f, 0.9f, clamp(d, 0.0f, 1.0f));")
                                    .kernel(MF_KERNEL([](vec4* pos, float dt, uint32_t i) {
                                        vec3 p = pos[i].xyz;
                                        pos[i] = vec4(p + swirl(p) * falloff(p) * dt, 1.0f);
                                    }))
                                    .build();

        const std::string text = emit_glsl_kernel(spec);

        const auto push = text.find("layout(push_constant)");
        const auto swirl = text.find("vec3 swirl(vec3 p) {");
        const auto falloff = text.find("float falloff(vec3 p) {");
        const auto main = text.find("void main() {");

        EXPECT_TRUE(contains_all(text,
            { { "return cross(axis, p) * 2.0f;", "first body injected verbatim" },
                { "swirl(p) * falloff(p)", "kernel calls both by name" } }));
        EXPECT_TRUE(contains_none(text, { { "vec3 swirl(p)", "parameter types must be kept" } }));
        ASSERT_NE(swirl, std::string::npos);
        ASSERT_NE(falloff, std::string::npos);
        ASSERT_NE(push, std::string::npos);
        ASSERT_NE(main, std::string::npos);
        EXPECT_GT(swirl, push);
        EXPECT_LT(swirl, falloff);
        EXPECT_LT(falloff, main);
    }

    ShaderSpec lagged_pair_spec(Portal::Graphics::PairMap map, bool centred, uint32_t workgroup, size_t pc_count = 7)
    {
        auto assemble = ShaderSpec::Assemble {};
        assemble.tmpl(KernelTemplate::LaggedPair)
            .pair_map(map)
            .centred(centred)
            .ssbo("values", BindingDirection::Input, GpuDataFormat::VEC2_U32)
            .ssbo("result", BindingDirection::Output, GpuDataFormat::VEC2_U32);
        const char* names[] = { "length", "stride", "offset", "first_lag", "lag_count", "length_lo", "length_hi" };
        for (size_t i = 0; i < pc_count && i < 7; ++i) {
            assemble.pc(names[i], GpuDataFormat::UINT32);
        }
        return assemble.workgroup(workgroup).build();
    }

    TEST(LaggedPairAsmTest, ListsTheWorkgroupBuiltinsAndTheSharedArrayInTheInterface)
    {
        const std::string text = emit_spirv_asm(lagged_pair_spec(Portal::Graphics::PairMap::Product, false, 32));

        EXPECT_TRUE(contains_all(text,
            { { "%wgid_var %lp_shared", "SPIR-V 1.4 and later lists every global the entry point uses" },
                { "BuiltIn WorkgroupId", "group x is the lag and group y the window" },
                { "BuiltIn LocalInvocationId", "invocations share the sum" },
                { "OpTypeArray %v2u32 %sd_k32", "one word pair per invocation" },
                { "%sd_f64_add = OpFunction %v2u32", "partial sums add" },
                { "%sd_f64_mul = OpFunction %v2u32", "a product map multiplies" },
                { "LocalSize 32 1 1", "execution mode matches the workgroup" } }));
        EXPECT_TRUE(contains_none(text,
            { { "OpFAdd", "arithmetic is integer only" },
                { "OpCapability Float64", "no device float64" },
                { "OpCapability Int64", "no device int64" },
                { "%sd_f64_less = OpFunction", "no ordering in a lagged sum" } }));
    }

    TEST(LaggedPairAsmTest, EverySumIsFollowedByOneBarrierPerTreeStageAndCentringRepeatsIt)
    {
        EXPECT_EQ(occurrences(emit_spirv_asm(lagged_pair_spec(Portal::Graphics::PairMap::Product, false, 4)), "OpControlBarrier"), 3U);
        EXPECT_EQ(occurrences(emit_spirv_asm(lagged_pair_spec(Portal::Graphics::PairMap::Product, true, 4)), "OpControlBarrier"), 7U);
        EXPECT_EQ(occurrences(emit_spirv_asm(lagged_pair_spec(Portal::Graphics::PairMap::Product, false, 2)), "OpControlBarrier"), 2U);
    }

    TEST(LaggedPairAsmTest, OnlyTheProductMapCallsTheSoftDoubleMultiplyAndOnlyCentringCallsTheDivide)
    {
        const std::string product = emit_spirv_asm(lagged_pair_spec(Portal::Graphics::PairMap::Product, false, 8));
        const std::string crossings = emit_spirv_asm(lagged_pair_spec(Portal::Graphics::PairMap::SignChange, false, 8));
        const std::string distance = emit_spirv_asm(lagged_pair_spec(Portal::Graphics::PairMap::AbsDifference, false, 8));
        const std::string centred = emit_spirv_asm(lagged_pair_spec(Portal::Graphics::PairMap::SignChange, true, 8));
        const std::string centred_product = emit_spirv_asm(lagged_pair_spec(Portal::Graphics::PairMap::Product, true, 8));

        EXPECT_TRUE(contains_all(product, { { "%sd_f64_mul = OpFunction", "a product multiplies" } }));
        EXPECT_TRUE(contains_none(product, { { "%sd_f64_div = OpFunction", "no mean without centring" } }));
        EXPECT_TRUE(contains_all(crossings, { { "OpLogicalNotEqual", "a crossing is a difference of signs" } }));
        EXPECT_TRUE(contains_none(crossings, { { "%sd_f64_mul = OpFunction", "no product" }, { "%sd_f64_div = OpFunction", "no mean without centring" } }));
        EXPECT_TRUE(contains_none(distance, { { "%sd_f64_mul = OpFunction", "no product" }, { "%sd_f64_div = OpFunction", "no mean without centring" } }));
        EXPECT_TRUE(contains_all(centred, { { "%sd_f64_div = OpFunction", "the mean is the sum divided by the length" } }));
        EXPECT_TRUE(contains_none(centred, { { "%sd_f64_mul = OpFunction", "centring no longer multiplies by one over the length" } }));
        EXPECT_TRUE(contains_all(centred_product, { { "%sd_f64_mul = OpFunction", "the map multiplies" }, { "%sd_f64_div = OpFunction", "the mean divides" } }));
    }

    TEST(LaggedPairAsmTest, AMalformedSpecEmitsNoEntryPoint)
    {
        const ShaderSpec not_power_of_two = lagged_pair_spec(Portal::Graphics::PairMap::Product, false, 96);
        const ShaderSpec too_few_constants = lagged_pair_spec(Portal::Graphics::PairMap::Product, false, 32, 6);
        const ShaderSpec too_wide = lagged_pair_spec(Portal::Graphics::PairMap::Product, false, 2048);

        EXPECT_TRUE(contains_none(emit_spirv_asm(not_power_of_two), { { "%main = OpFunction", "96 is not a power of two" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(too_few_constants), { { "%main = OpFunction", "seven push constants are needed" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(too_wide), { { "%main = OpFunction", "1024 is the widest group" } }));
    }

    ShaderSpec word_pair_map_spec(Portal::Graphics::WordPairOp op, uint32_t workgroup, size_t binding_count,
        std::optional<size_t> constants = std::nullopt)
    {
        const bool unary = op == Portal::Graphics::WordPairOp::Sqrt || op == Portal::Graphics::WordPairOp::ToFloat32
            || op == Portal::Graphics::WordPairOp::PairPower;
        const size_t pc_count = constants.value_or(unary ? 1 : 3);
        auto assemble = ShaderSpec::Assemble {};
        assemble.tmpl(KernelTemplate::WordPairMap).word_op(op);
        const char* names[] = { "a", "b", "c", "d" };
        for (size_t i = 0; i < binding_count && i < 4; ++i) {
            const bool last = i + 1 == binding_count;
            assemble.ssbo(last ? "result" : names[i], last ? BindingDirection::Output : BindingDirection::Input, GpuDataFormat::VEC2_U32);
        }
        for (size_t i = 0; i < pc_count; ++i) {
            assemble.pc("count", GpuDataFormat::UINT32);
        }
        return assemble.workgroup(workgroup).build();
    }

    TEST(WordPairMapAsmTest, DivisionEmitsOnlyTheSoftDoubleDivision)
    {
        const std::string text = emit_spirv_asm(word_pair_map_spec(Portal::Graphics::WordPairOp::Div, 64, 3));

        EXPECT_TRUE(contains_all(text,
            { { "%sd_f64_div = OpFunction %v2u32", "the operation is the division" },
                { "%wgid_var", "the group and local ids give the element" },
                { "BuiltIn WorkgroupId", "the group id is decorated" },
                { "BuiltIn LocalInvocationId", "the local id is decorated" },
                { "LocalSize 64 1 1", "execution mode matches the workgroup" },
                { "%main = OpFunction", "the entry point is emitted" } }));
        EXPECT_TRUE(contains_none(text,
            { { "%sd_f64_add = OpFunction", "division needs no addition" },
                { "%sd_f64_mul = OpFunction", "division needs no multiplication" },
                { "%sd_f64_sqrt = OpFunction", "no root in a division" },
                { "%sd_f64_less = OpFunction", "no ordering in a division" },
                { "OpFDiv", "arithmetic is integer only" },
                { "OpCapability Float64", "no device float64" },
                { "OpCapability Int64", "no device int64" },
                { "OpLoopMerge", "the division steps are unrolled" } }));
    }

    TEST(WordPairMapAsmTest, SquareRootEmitsOnlyTheSoftDoubleRootAndTakesOneInput)
    {
        const std::string text = emit_spirv_asm(word_pair_map_spec(Portal::Graphics::WordPairOp::Sqrt, 64, 2));

        EXPECT_TRUE(contains_all(text,
            { { "%sd_f64_sqrt = OpFunction %v2u32", "the operation is the root" },
                { "%buf_a", "the operand binding" },
                { "%buf_result", "the result binding" },
                { "%main = OpFunction", "the entry point is emitted" } }));
        EXPECT_TRUE(contains_none(text,
            { { "%sd_f64_div = OpFunction", "no division in a root" },
                { "%buf_b", "a root has no second operand" },
                { "OpExtInst %v2u32 %glsl Sqrt", "arithmetic is integer only" },
                { "OpCapability Float64", "no device float64" },
                { "OpLoopMerge", "the root steps are unrolled" } }));
    }

    TEST(WordPairMapAsmTest, AdditionAndMultiplicationEmitOnlyTheirOwnFunction)
    {
        const std::string sum = emit_spirv_asm(word_pair_map_spec(Portal::Graphics::WordPairOp::Add, 32, 3));
        const std::string product = emit_spirv_asm(word_pair_map_spec(Portal::Graphics::WordPairOp::Mul, 32, 3));

        EXPECT_TRUE(contains_all(sum, { { "%sd_f64_add = OpFunction", "a sum adds" } }));
        EXPECT_TRUE(contains_none(sum, { { "%sd_f64_mul = OpFunction", "no product" }, { "%sd_f64_div = OpFunction", "no quotient" } }));
        EXPECT_TRUE(contains_all(product, { { "%sd_f64_mul = OpFunction", "a product multiplies" } }));
        EXPECT_TRUE(contains_none(product, { { "%sd_f64_add = OpFunction", "no sum" }, { "%sd_f64_div = OpFunction", "no quotient" } }));
    }

    TEST(WordPairMapAsmTest, AFloatConversionEmitsOnlyItsFunctionAndStoresAFloat)
    {
        auto assemble = ShaderSpec::Assemble {};
        assemble.tmpl(KernelTemplate::WordPairMap)
            .word_op(Portal::Graphics::WordPairOp::ToFloat32)
            .ssbo("a", BindingDirection::Input, GpuDataFormat::VEC2_U32)
            .ssbo("result", BindingDirection::Output, GpuDataFormat::FLOAT32)
            .pc("count", GpuDataFormat::UINT32);
        const std::string text = emit_spirv_asm(assemble.workgroup(64).build());

        EXPECT_TRUE(contains_all(text,
            { { "%sd_f64_to_f32 = OpFunction %u32", "the operation is the conversion" },
                { "OpBitcast %f32", "the bits are stored as a float" },
                { "%main = OpFunction", "the entry point is emitted" } }));
        EXPECT_TRUE(contains_none(text,
            { { "%sd_f64_add = OpFunction", "no addition" },
                { "%sd_f64_div = OpFunction", "no division" },
                { "OpFConvert", "the conversion is integer only" },
                { "OpCapability Float64", "no device float64" } }));
    }

    TEST(WordPairMapAsmTest, AFloatConversionNeedsAFloatResultBinding)
    {
        auto assemble = ShaderSpec::Assemble {};
        assemble.tmpl(KernelTemplate::WordPairMap)
            .word_op(Portal::Graphics::WordPairOp::ToFloat32)
            .ssbo("a", BindingDirection::Input, GpuDataFormat::VEC2_U32)
            .ssbo("result", BindingDirection::Output, GpuDataFormat::VEC2_U32)
            .pc("count", GpuDataFormat::UINT32);

        EXPECT_TRUE(contains_none(emit_spirv_asm(assemble.workgroup(64).build()), { { "%main = OpFunction", "the result of a conversion is float32" } }));
    }

    TEST(WordPairMapAsmTest, ElementsPastTheCountAreGuardedByOneComparison)
    {
        const std::string text = emit_spirv_asm(word_pair_map_spec(Portal::Graphics::WordPairOp::Div, 128, 3));

        EXPECT_EQ(occurrences(text, "OpSelectionMerge %wm_end"), 1U);
        EXPECT_EQ(occurrences(text, "OpStore "), 1U);
    }

    TEST(WordPairMapAsmTest, AMalformedSpecEmitsNoEntryPoint)
    {
        using Portal::Graphics::WordPairOp;
        const ShaderSpec divide_without_second = word_pair_map_spec(WordPairOp::Div, 64, 2);
        const ShaderSpec root_with_second = word_pair_map_spec(WordPairOp::Sqrt, 64, 3);
        const ShaderSpec no_count = word_pair_map_spec(WordPairOp::Div, 64, 3, 0);
        const ShaderSpec two_counts = word_pair_map_spec(WordPairOp::Div, 64, 3, 2);
        const ShaderSpec too_wide = word_pair_map_spec(WordPairOp::Div, 2048, 3);

        EXPECT_TRUE(contains_none(emit_spirv_asm(divide_without_second), { { "%main = OpFunction", "a division needs two operands" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(root_with_second), { { "%main = OpFunction", "a root takes one operand" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(no_count), { { "%main = OpFunction", "the count is a push constant" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(two_counts), { { "%main = OpFunction", "a binary operation takes three push constants" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(word_pair_map_spec(WordPairOp::Div, 64, 3, 1)),
            { { "%main = OpFunction", "a binary operation needs repeat and period" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(word_pair_map_spec(WordPairOp::Sqrt, 64, 2, 3)),
            { { "%main = OpFunction", "a unary operation takes the count alone" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(too_wide), { { "%main = OpFunction", "1024 is the widest group" } }));
    }

    TEST(WordPairMapAsmTest, OnlyABinaryOperationIndexesItsSecondOperandByRepeatAndPeriod)
    {
        using Portal::Graphics::WordPairOp;
        const std::string binary = emit_spirv_asm(word_pair_map_spec(WordPairOp::Mul, 64, 3));
        const std::string unary = emit_spirv_asm(word_pair_map_spec(WordPairOp::Sqrt, 64, 2));

        EXPECT_EQ(occurrences(binary, "= OpUMod "), 1U);
        EXPECT_TRUE(contains_none(unary, { { "= OpUMod ", "a unary operation has no second operand to wrap" } }));
    }

    TEST(WordPairMapAsmTest, APairPowerSquaresBothWordsOfAPairAndAnAtLeastOnlyOrders)
    {
        using Portal::Graphics::WordPairOp;
        const std::string power = emit_spirv_asm(word_pair_map_spec(WordPairOp::PairPower, 64, 2));
        const std::string order = emit_spirv_asm(word_pair_map_spec(WordPairOp::AtLeast, 64, 3));

        EXPECT_TRUE(contains_all(power, { { "%sd_f64_mul = OpFunction", "both parts are squared" }, { "%sd_f64_add = OpFunction", "and summed" }, { "%main = OpFunction", "the entry point is emitted" } }));
        EXPECT_TRUE(contains_none(power, { { "%buf_b", "the partner is the neighbouring element of a" } }));
        EXPECT_TRUE(contains_all(order, { { "%sd_f64_less = OpFunction", "the result is an ordering" }, { "%main = OpFunction", "the entry point is emitted" } }));
        EXPECT_TRUE(contains_none(order, { { "%sd_f64_add = OpFunction", "no arithmetic" }, { "%sd_f64_mul = OpFunction", "no arithmetic" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(word_pair_map_spec(WordPairOp::PairPower, 64, 3)), { { "%main = OpFunction", "a pair power takes one operand" } }));
    }

    ShaderSpec overlap_add_asm_spec(uint32_t workgroup, size_t binding_count = 3, size_t pc_count = 6)
    {
        auto assemble = ShaderSpec::Assemble {};
        assemble.tmpl(KernelTemplate::OverlapAdd);
        const char* names[] = { "frames", "taper", "result", "extra" };
        for (size_t i = 0; i < binding_count && i < 4; ++i) {
            assemble.ssbo(names[i], i + 1 == binding_count ? BindingDirection::Output : BindingDirection::Input, GpuDataFormat::VEC2_U32);
        }
        for (size_t i = 0; i < pc_count; ++i) {
            assemble.pc("field" + std::to_string(i), GpuDataFormat::UINT32);
        }
        return assemble.workgroup(workgroup).build();
    }

    TEST(OverlapAddAsmTest, EmitsTheFourSoftDoubleFunctionsItNeedsAndNoDeviceDouble)
    {
        const std::string text = emit_spirv_asm(overlap_add_asm_spec(64));

        EXPECT_TRUE(contains_all(text,
            { { "%sd_f64_add = OpFunction", "the frames are summed" },
                { "%sd_f64_mul = OpFunction", "each part is tapered" },
                { "%sd_f64_div = OpFunction", "the sum is divided by the squared tapers" },
                { "%sd_f64_less = OpFunction", "only where they exceed the floor" },
                { "BuiltIn WorkgroupId", "the group id is decorated" },
                { "OpLoopMerge", "the covering frames are looped over" },
                { "%main = OpFunction", "the entry point is emitted" } }));
        EXPECT_TRUE(contains_none(text,
            { { "OpCapability Float64", "no device float64" },
                { "OpCapability Int64", "no device int64" },
                { "OpFDiv", "arithmetic is integer only" } }));
    }

    TEST(OverlapAddAsmTest, AMalformedSpecEmitsNoEntryPoint)
    {
        EXPECT_TRUE(contains_none(emit_spirv_asm(overlap_add_asm_spec(64, 2)), { { "%main = OpFunction", "three bindings are needed" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(overlap_add_asm_spec(64, 3, 5)), { { "%main = OpFunction", "six push constants are needed" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(overlap_add_asm_spec(2048)), { { "%main = OpFunction", "1024 is the widest group" } }));
    }

    ShaderSpec addressed_asm_spec(KernelTemplate tmpl)
    {
        auto assemble = ShaderSpec::Assemble {};
        assemble.tmpl(tmpl).addressed();
        const bool transform = tmpl == KernelTemplate::FFT;
        const std::vector<std::string> names = transform
            ? std::vector<std::string> { "values", "twiddle", "window", "result" }
            : std::vector<std::string> { "first", "second", "result" };
        if (transform) {
            assemble.points(16).spectrum(Portal::Graphics::SpectrumOutput::Complex);
        }
        if (tmpl == KernelTemplate::WordPairMap) {
            assemble.word_op(Portal::Graphics::WordPairOp::Mul);
        }
        for (const auto& name : names) {
            assemble.ssbo(name, name == "result" ? BindingDirection::Output : BindingDirection::Input, GpuDataFormat::VEC2_U32);
        }
        const size_t constants = transform ? 5 : (tmpl == KernelTemplate::OverlapAdd ? 6 : 3);
        for (size_t i = 0; i < constants; ++i) {
            assemble.pc("field" + std::to_string(i), GpuDataFormat::UINT32);
        }
        return assemble.workgroup(8).build();
    }

    TEST(AddressedKernelAsmTest, TheBuffersAreReachedByAddressWithNoDescriptor)
    {
        for (const auto tmpl : { KernelTemplate::WordPairMap, KernelTemplate::FFT, KernelTemplate::OverlapAdd }) {
            SCOPED_TRACE(static_cast<int>(tmpl));
            const std::string text = emit_spirv_asm(addressed_asm_spec(tmpl));

            EXPECT_TRUE(contains_all(text,
                { { "OpCapability PhysicalStorageBufferAddresses", "physical pointers are declared" },
                    { "OpMemoryModel PhysicalStorageBuffer64 GLSL450", "with their addressing model" },
                    { "OpBitcast %pa_v2u32", "an address becomes a pointer" },
                    { "Aligned 8", "a physical access states its alignment" },
                    { "%main = OpFunction", "the entry point is emitted" } }));
            EXPECT_TRUE(contains_none(text,
                { { "DescriptorSet", "there is no descriptor" },
                    { "StorageBuffer %blk_", "and no storage block" },
                    { "OpCapability Int64", "addresses are two words" } }));
        }
    }

    TEST(AddressedKernelAsmTest, TheBlockLeadsWithOneAddressForEachBinding)
    {
        EXPECT_EQ(addressed_asm_spec(KernelTemplate::WordPairMap).push_constant_bytes, 40U);
        EXPECT_EQ(addressed_asm_spec(KernelTemplate::FFT).push_constant_bytes, 56U);
        EXPECT_EQ(addressed_asm_spec(KernelTemplate::OverlapAdd).push_constant_bytes, 48U);
    }

    TEST(AddressedKernelAsmTest, ATemplateWithoutAnAddressedFormEmitsNothing)
    {
        EXPECT_TRUE(emit_spirv_asm(addressed_asm_spec(KernelTemplate::Reduction)).empty());
    }

    ShaderSpec plain_asm_spec(KernelTemplate tmpl, std::initializer_list<const char*> names, size_t constants, bool addressed)
    {
        auto assemble = ShaderSpec::Assemble {};
        assemble.tmpl(tmpl).addressed(addressed).op(KernelOp::Sum).pair_map(Portal::Graphics::PairMap::RectifiedDifference);
        for (const auto* name : names) {
            assemble.ssbo(name, std::string_view(name) == "result" ? BindingDirection::Output : BindingDirection::Input, GpuDataFormat::VEC2_U32);
        }
        for (size_t i = 0; i < constants; ++i) {
            assemble.pc("field" + std::to_string(i), GpuDataFormat::UINT32);
        }
        return assemble.workgroup(8).build();
    }

    TEST(AddressedKernelAsmTest, TheSegmentAndLagTemplatesHaveBothForms)
    {
        const std::array<std::pair<KernelTemplate, size_t>, 3> templates { {
            { KernelTemplate::SegmentedReduction, 3 },
            { KernelTemplate::LaggedPair, 7 },
            { KernelTemplate::SegmentedArgMax, 3 },
        } };
        for (const auto& [tmpl, constants] : templates) {
            SCOPED_TRACE(static_cast<int>(tmpl));
            const std::string addressed = emit_spirv_asm(plain_asm_spec(tmpl, { "values", "result" }, constants, true));
            const std::string bound = emit_spirv_asm(plain_asm_spec(tmpl, { "values", "result" }, constants, false));

            EXPECT_TRUE(contains_all(addressed, { { "OpMemoryModel PhysicalStorageBuffer64", "physical addressing" }, { "Aligned 8", "aligned access" }, { "%main = OpFunction", "an entry point" } }));
            EXPECT_TRUE(contains_none(addressed, { { "DescriptorSet", "no descriptor" } }));
            EXPECT_TRUE(contains_all(bound, { { "OpMemoryModel Logical", "the bound form is unchanged" }, { "DescriptorSet", "it binds" } }));
            EXPECT_TRUE(contains_none(bound, { { "PhysicalStorageBuffer", "and takes no addresses" } }));
        }
    }

    TEST(ComplexMultiplyAccumulateAsmTest, EmitsAddAndMultiplyInBothFormsAndRefusesAnotherShape)
    {
        for (const bool addressed : { false, true }) {
            SCOPED_TRACE(addressed);
            const std::string text = emit_spirv_asm(plain_asm_spec(KernelTemplate::ComplexMultiplyAccumulate, { "a", "b", "result" }, 10, addressed));
            EXPECT_TRUE(contains_all(text, { { "%sd_f64_add = OpFunction", "terms are summed" }, { "%sd_f64_mul = OpFunction", "parts are multiplied" }, { "OpLoopMerge", "over the terms" }, { "%main = OpFunction", "an entry point" } }));
            EXPECT_TRUE(contains_none(text, { { "OpCapability Float64", "no device float64" } }));
        }
        EXPECT_TRUE(emit_spirv_asm(plain_asm_spec(KernelTemplate::ComplexMultiplyAccumulate, { "a", "result" }, 10, false)).find("%main = OpFunction") == std::string::npos);
        EXPECT_TRUE(emit_spirv_asm(plain_asm_spec(KernelTemplate::ComplexMultiplyAccumulate, { "a", "b", "result" }, 9, false)).find("%main = OpFunction") == std::string::npos);
    }

    ShaderSpec argmax_spec(uint32_t workgroup, size_t binding_count = 2, size_t pc_count = 3)
    {
        auto assemble = ShaderSpec::Assemble {};
        assemble.tmpl(KernelTemplate::SegmentedArgMax);
        const char* names[] = { "values", "result", "extra" };
        for (size_t i = 0; i < binding_count && i < 3; ++i) {
            assemble.ssbo(names[i], i + 1 == binding_count ? BindingDirection::Output : BindingDirection::Input, GpuDataFormat::VEC2_U32);
        }
        const char* constants[] = { "length", "stride", "offset", "extra" };
        for (size_t i = 0; i < pc_count && i < 4; ++i) {
            assemble.pc(constants[i], GpuDataFormat::UINT32);
        }
        return assemble.workgroup(workgroup).build();
    }

    TEST(SegmentedArgMaxAsmTest, ListsTheWorkgroupBuiltinsAndBothSharedArraysInTheInterface)
    {
        const std::string text = emit_spirv_asm(argmax_spec(8));

        EXPECT_TRUE(contains_all(text,
            { { "%wgid_var %am_shared_v %am_shared_i", "SPIR-V 1.4 and later lists every global the entry point uses" },
                { "BuiltIn WorkgroupId", "the group id is the segment" },
                { "BuiltIn LocalInvocationId", "invocations share the selection" },
                { "OpTypeArray %v2u32 %sd_k8", "one candidate value per invocation" },
                { "OpTypeArray %u32 %sd_k8", "one candidate index per invocation" },
                { "LocalSize 8 1 1", "execution mode matches the workgroup" } }));
        EXPECT_TRUE(contains_none(text,
            { { "%sd_f64_add = OpFunction", "a selection never adds" },
                { "%sd_f64_mul = OpFunction", "a selection never multiplies" },
                { "%sd_f64_div = OpFunction", "a selection never divides" },
                { "OpFAdd", "arithmetic is integer only" },
                { "OpCapability Float64", "no device float64" },
                { "OpCapability Int64", "no device int64" } }));
    }

    TEST(SegmentedArgMaxAsmTest, OneBarrierFollowsTheStoreAndEachTreeStage)
    {
        EXPECT_EQ(occurrences(emit_spirv_asm(argmax_spec(8)), "OpControlBarrier"), 4U);
        EXPECT_EQ(occurrences(emit_spirv_asm(argmax_spec(2)), "OpControlBarrier"), 2U);
        EXPECT_EQ(occurrences(emit_spirv_asm(argmax_spec(256)), "OpControlBarrier"), 9U);
    }

    TEST(SegmentedArgMaxAsmTest, AMalformedSpecEmitsNoEntryPoint)
    {
        EXPECT_TRUE(contains_none(emit_spirv_asm(argmax_spec(96)), { { "%main = OpFunction", "96 is not a power of two" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(argmax_spec(1)), { { "%main = OpFunction", "a tree needs at least two invocations" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(argmax_spec(2048)), { { "%main = OpFunction", "1024 is the widest group" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(argmax_spec(64, 1)), { { "%main = OpFunction", "two bindings are needed" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(argmax_spec(64, 2, 2)), { { "%main = OpFunction", "three push constants are needed" } }));
    }

    std::size_t skin_count(const std::string& text, std::string_view needle)
    {
        std::size_t count = 0;
        for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) {
            ++count;
        }
        return count;
    }

    ShaderSpec skin_asm_spec(uint32_t workgroup = 256, std::size_t push_constants = 7,
        GpuDataFormat joints = GpuDataFormat::UINT32, GpuDataFormat push_format = GpuDataFormat::UINT32,
        bool with_vertices = true)
    {
        ShaderSpec::Assemble assemble;
        assemble.tmpl(KernelTemplate::Skin)
            .ssbo("rest", BindingDirection::Input, GpuDataFormat::FLOAT32)
            .ssbo("joints", BindingDirection::Input, joints)
            .ssbo("weights", BindingDirection::Input, GpuDataFormat::FLOAT32)
            .ssbo("palette", BindingDirection::Input, GpuDataFormat::FLOAT32);
        if (with_vertices) {
            assemble.ssbo("vertices", BindingDirection::InOut, GpuDataFormat::FLOAT32);
        }
        assemble.ssbo("deltas", BindingDirection::Input, GpuDataFormat::FLOAT32)
            .ssbo("morph_weights", BindingDirection::Input, GpuDataFormat::FLOAT32)
            .ssbo("ranges", BindingDirection::Input, GpuDataFormat::UINT32)
            .ssbo("shares", BindingDirection::Input, GpuDataFormat::FLOAT32);
        constexpr std::array<std::string_view, 8> names { "first_vertex", "vertex_count", "stride_words", "palette_base", "target_count", "dual_quaternion", "dual_base", "extra" };
        for (std::size_t i = 0; i < push_constants; ++i) {
            assemble.pc(std::string(names[i]), push_format);
        }
        return assemble.workgroup(workgroup).build();
    }

    TEST(SkinAsmTest, TheEntryPointListsEveryBindingAndThePushConstantsInTheInterface)
    {
        EXPECT_TRUE(contains_all(emit_spirv_asm(skin_asm_spec()),
            { { "OpEntryPoint GLCompute %main \"main\" %gid_var %buf_rest %buf_joints %buf_weights %buf_palette %buf_vertices %buf_deltas %buf_morph_weights %buf_ranges %buf_shares %pc", "all nine bindings and the block" },
                { "OpExecutionMode %main LocalSize 256 1 1", "the workgroup size of the spec" },
                { "%main = OpFunction", "an entry point" } }));
    }

    TEST(SkinAsmTest, ThreadsPastTheVertexCountAreGuardedAndMorphTargetsAndInfluencesAreLooped)
    {
        const std::string text = emit_spirv_asm(skin_asm_spec());

        EXPECT_EQ(skin_count(text, "OpULessThan"), 6U);
        EXPECT_EQ(skin_count(text, "OpLoopMerge"), 5U);
        EXPECT_TRUE(contains_all(text,
            { { "OpSelectionMerge %sk_end None", "a structured guard" },
                { "OpBranchConditional", "the guard branches" },
                { "%sk_end = OpLabel", "every thread rejoins" } }));
    }

    TEST(SkinAsmTest, EachBlendReadsAJointAndWeightPerInfluenceAndItsWordsOfThePalette)
    {
        const std::string text = emit_spirv_asm(skin_asm_spec());

        EXPECT_EQ(skin_count(text, "OpAccessChain %pelem_rest"), 10U);
        EXPECT_EQ(skin_count(text, "OpAccessChain %pelem_ranges"), 2U);
        EXPECT_EQ(skin_count(text, "OpAccessChain %pelem_joints"), 4U);
        EXPECT_EQ(skin_count(text, "OpAccessChain %pelem_weights"), 4U);
        EXPECT_EQ(skin_count(text, "OpAccessChain %pelem_palette"), 2U * (12U + 16U));
        EXPECT_EQ(skin_count(text, "OpAccessChain %pelem_shares"), 1U);
    }

    TEST(SkinAsmTest, ItWritesPositionNormalAndTangentAndNothingElse)
    {
        const std::string text = emit_spirv_asm(skin_asm_spec());

        EXPECT_EQ(skin_count(text, "OpStore"), 10U);
        EXPECT_EQ(skin_count(text, "OpAccessChain %pelem_vertices"), 10U);
        for (const uint32_t word : { 0U, 1U, 2U, 10U, 11U, 12U, 13U, 14U, 15U, 16U }) {
            const std::string declared = "%sk_u" + std::to_string(word) + " = OpConstant %u32 " + std::to_string(word);
            EXPECT_NE(text.find(declared), std::string::npos) << "word " << word;
        }
    }

    TEST(SkinAsmTest, WhateverWeightIsLeftOverBelongsToTheIdentity)
    {
        EXPECT_TRUE(contains_all(emit_spirv_asm(skin_asm_spec()),
            { { "OpFSub %f32 %sk_f1", "one minus the weights is what the identity keeps" },
                { "%sk_f1 = OpConstant %f32 1.0", "the constant it subtracts from" } }));
    }

    TEST(SkinAsmTest, NormalsAndTangentsAreNormalisedWithoutDividingByZero)
    {
        const std::string text = emit_spirv_asm(skin_asm_spec());

        EXPECT_EQ(skin_count(text, "InverseSqrt"), 4U);
        EXPECT_EQ(skin_count(text, "OpFOrdGreaterThan"), 4U);
        EXPECT_EQ(skin_count(text, "OpSelect %f32"), 9U);
    }

    TEST(SkinAsmTest, TheHandednessFlipsWithTheSignOfTheDeterminant)
    {
        const std::string text = emit_spirv_asm(skin_asm_spec());

        EXPECT_EQ(skin_count(text, "OpFOrdLessThan"), 5U);
        EXPECT_TRUE(contains_all(text, { { "%sk_fn1 = OpConstant %f32 -1.0", "the mirrored sign" } }));
    }

    TEST(SkinAsmTest, ItUsesNoSoftDoubleFunctionNoBarrierAndNoElementwiseBody)
    {
        EXPECT_TRUE(contains_none(emit_spirv_asm(skin_asm_spec()),
            { { "OpFunctionCall", "no emulated double arithmetic" },
                { "OpControlBarrier", "threads never cooperate" },
                { "%gep_", "not the elementwise body" },
                { "%lid_var", "no local id is needed" } }));
    }

    TEST(SkinAsmTest, TheTextIsTheSameForTheSameSpecAndFollowsTheWorkgroup)
    {
        const std::string first = emit_spirv_asm(skin_asm_spec());
        const std::string second = emit_spirv_asm(skin_asm_spec());
        const std::string wider = emit_spirv_asm(skin_asm_spec(64));

        EXPECT_EQ(first, second);
        EXPECT_NE(first, wider);
        EXPECT_TRUE(contains_all(wider, { { "LocalSize 64 1 1", "the narrower group" } }));
    }

    TEST(SkinAsmTest, AMalformedSpecEmitsNoEntryPoint)
    {
        EXPECT_TRUE(contains_none(emit_spirv_asm(skin_asm_spec(256, 7, GpuDataFormat::UINT32, GpuDataFormat::UINT32, false)),
            { { "%main = OpFunction", "nine bindings are needed" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(skin_asm_spec(256, 7, GpuDataFormat::FLOAT32)),
            { { "%main = OpFunction", "the joints are words" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(skin_asm_spec(256, 6)),
            { { "%main = OpFunction", "seven push constants are needed" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(skin_asm_spec(256, 8)),
            { { "%main = OpFunction", "seven push constants and no more" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(skin_asm_spec(256, 7, GpuDataFormat::UINT32, GpuDataFormat::FLOAT32)),
            { { "%main = OpFunction", "the push constants are words" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(skin_asm_spec(0)),
            { { "%main = OpFunction", "a group has at least one invocation" } }));
        EXPECT_TRUE(contains_none(emit_spirv_asm(skin_asm_spec(2048)),
            { { "%main = OpFunction", "1024 is the widest group" } }));
    }

    /** An addressed kernel over floats with this many operands beside its result, words and then numbers. */
    ShaderSpec strided_asm_spec(KernelTemplate tmpl, KernelOp op, size_t operands, size_t words, size_t numbers, bool addressed = true, uint32_t workgroup = 64)
    {
        ShaderSpec::Assemble assemble;
        assemble.tmpl(tmpl).op(op).addressed(addressed).workgroup(workgroup);
        for (size_t i = 0; i < operands; ++i) {
            assemble.ssbo("in" + std::to_string(i), BindingDirection::Input, GpuDataFormat::FLOAT32);
        }
        assemble.ssbo("out", BindingDirection::Output, GpuDataFormat::FLOAT32);
        for (size_t i = 0; i < words; ++i) {
            assemble.pc("word" + std::to_string(i), GpuDataFormat::UINT32);
        }
        for (size_t i = 0; i < numbers; ++i) {
            assemble.pc("number" + std::to_string(i));
        }
        return assemble.build();
    }

    TEST(AsmGeneratorTest, StridedKernelsAreEmittedOnlyInTheirOwnShapeAndWithAnOperationTheyHave)
    {
        EXPECT_FALSE(emit_spirv_asm(strided_asm_spec(KernelTemplate::StridedMap, KernelOp::Gelu, 1, 4, 4)).empty());
        for (const auto op : { KernelOp::Sin, KernelOp::Cos, KernelOp::Erf, KernelOp::Floor, KernelOp::Ceil, KernelOp::Round, KernelOp::Trunc, KernelOp::Sign, KernelOp::Tan,
                 KernelOp::Asin, KernelOp::Acos, KernelOp::Atan, KernelOp::Sinh, KernelOp::Cosh, KernelOp::Expm1, KernelOp::IsNan, KernelOp::IsInf }) {
            EXPECT_FALSE(emit_spirv_asm(strided_asm_spec(KernelTemplate::StridedMap, op, 1, 4, 4)).empty());
        }
        EXPECT_FALSE(emit_spirv_asm(strided_asm_spec(KernelTemplate::StridedPair, KernelOp::Fill, 2, 13, 1)).empty());
        EXPECT_FALSE(emit_spirv_asm(strided_asm_spec(KernelTemplate::Elementwise, KernelOp::Add, 2, 1, 0)).empty());

        EXPECT_TRUE(emit_spirv_asm(strided_asm_spec(KernelTemplate::StridedMap, KernelOp::Add, 1, 4, 4)).empty()) << "two operands for a map";
        EXPECT_TRUE(emit_spirv_asm(strided_asm_spec(KernelTemplate::StridedPair, KernelOp::Gelu, 2, 13, 1)).empty()) << "a function for a pair";
        EXPECT_TRUE(emit_spirv_asm(strided_asm_spec(KernelTemplate::Elementwise, KernelOp::Fill, 2, 1, 0)).empty()) << "a number it has no field for";
        EXPECT_TRUE(emit_spirv_asm(strided_asm_spec(KernelTemplate::StridedMap, KernelOp::Gelu, 1, 4, 3)).empty());
        EXPECT_TRUE(emit_spirv_asm(strided_asm_spec(KernelTemplate::StridedPair, KernelOp::Add, 1, 13, 1)).empty());
        EXPECT_TRUE(emit_spirv_asm(strided_asm_spec(KernelTemplate::Elementwise, KernelOp::Add, 2, 2, 0)).empty());
        EXPECT_TRUE(emit_spirv_asm(strided_asm_spec(KernelTemplate::StridedMap, KernelOp::Gelu, 1, 4, 4, false)).empty()) << "it reaches memory by address alone";
        EXPECT_TRUE(emit_spirv_asm(strided_asm_spec(KernelTemplate::StridedMap, KernelOp::Gelu, 1, 4, 4, true, 2048)).empty());
    }

    TEST(AsmGeneratorTest, AnOperationOfTheStridedKernelsIsNotTakenForACopyElsewhere)
    {
        for (const auto op : { KernelOp::Divide, KernelOp::Relu, KernelOp::Softplus }) {
            EXPECT_TRUE(emit_spirv_asm(strided_asm_spec(KernelTemplate::Elementwise, op, 2, 1, 0, false)).empty());
        }
        EXPECT_FALSE(emit_spirv_asm(strided_asm_spec(KernelTemplate::Elementwise, KernelOp::Add, 2, 1, 0, false)).empty());
    }

} // namespace
} // namespace MayaFlux::Test
