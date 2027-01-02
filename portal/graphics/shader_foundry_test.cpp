#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <string_view>

#include "../../support/concurrent_support.hpp"
#include "../../support/entry_point_shader.hpp"
#include "../../support/log_capture.hpp"
#include "../../support/scoped_working_dir.hpp"
#include "../../support/vulkan_test_support.hpp"

#include "MayaFlux/Portal/Graphics/ShaderFoundry.hpp"
#include "MayaFlux/Portal/Graphics/ShaderSpec.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Portal::Graphics::BindingDirection;
    using Portal::Graphics::INVALID_SHADER;
    using Portal::Graphics::KernelOp;
    using Portal::Graphics::ShaderCompilerConfig;
    using Portal::Graphics::ShaderFoundry;
    using Portal::Graphics::ShaderID;
    using Portal::Graphics::ShaderSpec;
    using Portal::Graphics::ShaderStage;

    ShaderFoundry& shader_foundry()
    {
        return Portal::Graphics::get_shader_foundry();
    }

    constexpr std::string_view k_shader_foundry_compute_source = R"(#version 460
layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) buffer Data { float values[]; };
layout(push_constant) uniform PC { float gain; } pc;
void main() {
    values[gl_GlobalInvocationID.x] *= pc.gain;
}
)";

    class ShaderFoundryTest : public ::testing::Test {
    protected:
        static void SetUpTestSuite()
        {
            if (!vulkan_unavailable_reason().empty()) {
                return;
            }
            auto backend = std::make_shared<Core::VulkanBackend>();
            if (backend->initialize(headless_graphics_config())) {
                s_backend = std::move(backend);
            }
        }

        static void TearDownTestSuite()
        {
            s_backend.reset();
        }

        void SetUp() override
        {
            if (!s_backend) {
                GTEST_SKIP() << "No usable Vulkan device: " << vulkan_unavailable_reason();
            }
            shader_foundry().shutdown();
        }

        void TearDown() override
        {
            shader_foundry().shutdown();
        }

        static const std::shared_ptr<Core::VulkanBackend>& backend() { return s_backend; }

    private:
        static inline std::shared_ptr<Core::VulkanBackend> s_backend;
    };

    // ------------------------------------------------------------------
    // Stage helpers, no device
    // ------------------------------------------------------------------

    struct StageCase {
        std::string_view name;
        ShaderStage stage;
        vk::ShaderStageFlagBits vulkan;
        std::string_view file;
    };

    class ShaderStageTableTest : public ::testing::TestWithParam<StageCase> { };

    MAYAFLUX_TEST_WITH(TEST_P, ShaderStageTableTest, MapsToItsVulkanStage, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        EXPECT_EQ(ShaderFoundry::to_vulkan_stage(GetParam().stage), GetParam().vulkan);
    }

    MAYAFLUX_TEST_WITH(TEST_P, ShaderStageTableTest, IsDetectedFromItsFileExtension, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        EXPECT_EQ(ShaderFoundry::detect_stage_from_extension(std::string(GetParam().file)), GetParam().stage);
    }

    INSTANTIATE_TEST_SUITE_P(Stages, ShaderStageTableTest,
        ::testing::Values(
            StageCase { "Compute", ShaderStage::COMPUTE, vk::ShaderStageFlagBits::eCompute, "a.comp" },
            StageCase { "Vertex", ShaderStage::VERTEX, vk::ShaderStageFlagBits::eVertex, "a.vert" },
            StageCase { "Fragment", ShaderStage::FRAGMENT, vk::ShaderStageFlagBits::eFragment, "a.frag" },
            StageCase { "Geometry", ShaderStage::GEOMETRY, vk::ShaderStageFlagBits::eGeometry, "a.geom" },
            StageCase { "TessControl", ShaderStage::TESS_CONTROL, vk::ShaderStageFlagBits::eTessellationControl, "a.tesc" },
            StageCase { "TessEvaluation", ShaderStage::TESS_EVALUATION, vk::ShaderStageFlagBits::eTessellationEvaluation, "a.tese" },
            StageCase { "Mesh", ShaderStage::MESH, vk::ShaderStageFlagBits::eMeshEXT, "a.mesh" },
            StageCase { "Task", ShaderStage::TASK, vk::ShaderStageFlagBits::eTaskEXT, "a.task" }),
        [](const ::testing::TestParamInfo<StageCase>& info) { return std::string(info.param.name); });

    MAYAFLUX_TEST_WITH(TEST, ShaderStageTest, UnknownExtensionHasNoStage, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        EXPECT_FALSE(ShaderFoundry::detect_stage_from_extension("notes.txt").has_value());
        EXPECT_FALSE(ShaderFoundry::detect_stage_from_extension("noextension").has_value());
    }

    // ------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------

    TEST_F(ShaderFoundryTest, UninitializedFoundryLoadsNothing)
    {
        EXPECT_FALSE(shader_foundry().is_initialized());
        EXPECT_EQ(shader_foundry().load_shader(std::string(k_shader_foundry_compute_source), ShaderStage::COMPUTE), INVALID_SHADER);
    }

    TEST_F(ShaderFoundryTest, InitializeRejectsANullBackend)
    {
        EXPECT_FALSE(shader_foundry().initialize(nullptr));
        EXPECT_FALSE(shader_foundry().is_initialized());
    }

    TEST_F(ShaderFoundryTest, InitializingAgainReportsSuccess)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        EXPECT_TRUE(shader_foundry().initialize(backend()));
        EXPECT_TRUE(shader_foundry().is_initialized());
    }

    TEST_F(ShaderFoundryTest, ShutdownIsRepeatableAndTheFoundryLoadsAgainAfterReinitialize)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        ASSERT_NE(shader_foundry().load_shader(std::string(k_shader_foundry_compute_source), ShaderStage::COMPUTE), INVALID_SHADER);

        shader_foundry().shutdown();
        EXPECT_NO_THROW(shader_foundry().shutdown());
        EXPECT_FALSE(shader_foundry().is_initialized());

        ASSERT_TRUE(shader_foundry().initialize(backend()));
        EXPECT_NE(shader_foundry().load_shader(std::string(k_shader_foundry_compute_source), ShaderStage::COMPUTE), INVALID_SHADER);
    }

    // ------------------------------------------------------------------
    // Compiling and loading
    // ------------------------------------------------------------------

    TEST_F(ShaderFoundryTest, GlslSourceCompilesToAShaderIdAndTheSameSourceReturnsTheSameId)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        const ShaderID first = shader_foundry().load_shader(std::string(k_shader_foundry_compute_source), ShaderStage::COMPUTE);
        const ShaderID again = shader_foundry().load_shader(std::string(k_shader_foundry_compute_source), ShaderStage::COMPUTE);

        ASSERT_NE(first, INVALID_SHADER);
        EXPECT_EQ(again, first);
    }

    TEST_F(ShaderFoundryTest, SourceWithoutAStageIsRefused)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        EXPECT_EQ(shader_foundry().load_shader(std::string(k_shader_foundry_compute_source)), INVALID_SHADER);
    }

    TEST_F(ShaderFoundryTest, BrokenGlslIsRefused)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        EXPECT_EQ(shader_foundry().load_shader("#version 460\nvoid main() { not valid }\n", ShaderStage::COMPUTE), INVALID_SHADER);
    }

    TEST_F(ShaderFoundryTest, SuppliedShaderFileLoadsWithItsStageDetectedAndIsCachedByName)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        const ShaderID id = shader_foundry().load_shader("dilate.comp");

        ASSERT_NE(id, INVALID_SHADER);
        EXPECT_EQ(shader_foundry().get_shader_stage(id), ShaderStage::COMPUTE);
        EXPECT_EQ(shader_foundry().load_shader("dilate.comp"), id);
        EXPECT_TRUE(shader_foundry().is_cached("dilate.comp"));
    }

    TEST_F(ShaderFoundryTest, AMissingFileNameIsReportedAsMissingWithTheDirectoriesSearched)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        LogCapture::install();

        for (const std::string name : { "no_such_shader_file.comp", "no_such_shader_file.spv", "NO_SUCH_SHADER_FILE.FRAG" }) {
            LogCapture::clear();

            EXPECT_EQ(shader_foundry().load_shader(name), INVALID_SHADER) << name;
            EXPECT_TRUE(LogCapture::contains("Shader file not found: '" + name + "'")) << name;
            EXPECT_TRUE(LogCapture::contains("searched: data/shaders")) << name;
        }

        EXPECT_EQ(shader_foundry().load_shader("no_such_shader_file.comp", ShaderStage::COMPUTE), INVALID_SHADER);
    }

    TEST_F(ShaderFoundryTest, MultiLineSourceEndingLikeAFileNameIsStillCompiled)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        const std::string source = std::string(k_shader_foundry_compute_source) + "// replaces dilate.comp";

        EXPECT_NE(shader_foundry().load_shader(source, ShaderStage::COMPUTE), INVALID_SHADER);
    }

    TEST_F(ShaderFoundryTest, GeneratedAssemblyShaderReturnsTheSameIdForTheSameSpec)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const auto spec = ShaderSpec::Assemble {}
                              .ssbo("sig", BindingDirection::InOut, Kakshya::GpuDataFormat::FLOAT32)
                              .pc("gain")
                              .op(KernelOp::Scale)
                              .build();

        const ShaderID first = shader_foundry().load_shader(spec);
        const ShaderID again = shader_foundry().load_shader(spec);

        ASSERT_NE(first, INVALID_SHADER);
        EXPECT_EQ(again, first);
    }

    TEST_F(ShaderFoundryTest, GeneratedSpecWithADoubleBindingIsRejected)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const auto spec = ShaderSpec::Assemble {}
                              .ssbo("sig", BindingDirection::InOut, Kakshya::GpuDataFormat::FLOAT64)
                              .pc("gain")
                              .op(KernelOp::Scale)
                              .build();

        EXPECT_EQ(shader_foundry().load_shader(spec), INVALID_SHADER);
    }

    TEST_F(ShaderFoundryTest, GeneratedSpecWithADoublePushConstantIsRejected)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const auto spec = ShaderSpec::Assemble {}
                              .ssbo("sig", BindingDirection::InOut, Kakshya::GpuDataFormat::FLOAT32)
                              .pc("gain", Kakshya::GpuDataFormat::FLOAT64)
                              .op(KernelOp::Scale)
                              .build();

        EXPECT_EQ(shader_foundry().load_shader(spec), INVALID_SHADER);
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryTest, UserKernelWithADoubleBindingLoadsWhenTheDeviceSupportsIt, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::shader_float64, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        if (!backend()->get_context().get_physical_device().getFeatures().shaderFloat64) {
            GTEST_SKIP() << "Selected device does not report shaderFloat64";
        }
        const auto spec = ShaderSpec::Assemble {}
                              .ssbo("sig", BindingDirection::InOut, Kakshya::GpuDataFormat::FLOAT64)
                              .pc("gain", Kakshya::GpuDataFormat::FLOAT64)
                              .kernel(MF_KERNEL([](double* sig, double gain, uint32_t i) { sig[i] = sig[i] * gain; }))
                              .build();

        EXPECT_NE(shader_foundry().load_shader(spec), INVALID_SHADER);
    }

    TEST_F(ShaderFoundryTest, GeneratedKernelShaderReturnsTheSameIdForTheSameSpec)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const auto spec = ShaderSpec::Assemble {}
                              .ssbo("sig", BindingDirection::InOut, Kakshya::GpuDataFormat::FLOAT32)
                              .pc("gain")
                              .kernel(MF_KERNEL([](float* sig, float gain, uint32_t i) { sig[i] = sig[i] * gain; }))
                              .build();

        const ShaderID first = shader_foundry().load_shader(spec);
        const ShaderID again = shader_foundry().load_shader(spec);

        ASSERT_NE(first, INVALID_SHADER);
        EXPECT_EQ(again, first);
    }

    // ------------------------------------------------------------------
    // Registry, reflection and cache control
    // ------------------------------------------------------------------

    TEST_F(ShaderFoundryTest, ReflectionDescribesWorkgroupBindingsAndPushConstants)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const ShaderID id = shader_foundry().load_shader(std::string(k_shader_foundry_compute_source), ShaderStage::COMPUTE);
        ASSERT_NE(id, INVALID_SHADER);

        const auto info = shader_foundry().get_shader_reflection(id);

        EXPECT_EQ(info.stage, ShaderStage::COMPUTE);
        EXPECT_EQ(info.entry_point, "main");
        ASSERT_TRUE(info.workgroup_size.has_value());
        EXPECT_EQ(*info.workgroup_size, (std::array<uint32_t, 3> { 8, 4, 1 }));
        ASSERT_EQ(info.descriptor_bindings.size(), 1U);
        EXPECT_EQ(info.descriptor_bindings[0].set, 0U);
        EXPECT_EQ(info.descriptor_bindings[0].binding, 0U);
        EXPECT_EQ(info.descriptor_bindings[0].type, vk::DescriptorType::eStorageBuffer);
        ASSERT_EQ(info.push_constant_ranges.size(), 1U);
        EXPECT_EQ(info.push_constant_ranges[0].size, 4U);
    }

    TEST_F(ShaderFoundryTest, UnknownShaderIdHasDefaultStageEntryPointAndEmptyReflection)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        EXPECT_EQ(shader_foundry().get_shader_stage(9999), ShaderStage::COMPUTE);
        EXPECT_EQ(shader_foundry().get_shader_entry_point(9999), "main");
        EXPECT_TRUE(shader_foundry().get_shader_reflection(9999).descriptor_bindings.empty());
    }

    TEST_F(ShaderFoundryTest, DestroyShaderDropsItsCacheEntryAndTheShaderLoadsAgain)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const ShaderID id = shader_foundry().load_shader("dilate.comp");
        ASSERT_NE(id, INVALID_SHADER);

        shader_foundry().destroy_shader(id);

        EXPECT_FALSE(shader_foundry().is_cached("dilate.comp"));
        EXPECT_NE(shader_foundry().load_shader("dilate.comp"), INVALID_SHADER);
    }

    TEST_F(ShaderFoundryTest, AShaderTwoLoadersHoldSurvivesOneReleasingIt)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const ShaderID first = shader_foundry().load_shader("dilate.comp");
        const ShaderID second = shader_foundry().load_shader("dilate.comp");
        ASSERT_EQ(first, second);

        shader_foundry().destroy_shader(first);

        EXPECT_TRUE(shader_foundry().is_cached("dilate.comp"));
        EXPECT_EQ(shader_foundry().load_shader("dilate.comp"), second);

        shader_foundry().destroy_shader(second);
        shader_foundry().destroy_shader(second);

        EXPECT_FALSE(shader_foundry().is_cached("dilate.comp"));
    }

    TEST_F(ShaderFoundryTest, ReleasingAReloadedShaderLeavesTheNewOneCached)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const ShaderID original = shader_foundry().load_shader("dilate.comp");
        const ShaderID reloaded = shader_foundry().reload_shader("dilate.comp");
        ASSERT_NE(reloaded, original);

        shader_foundry().destroy_shader(original);

        EXPECT_EQ(shader_foundry().load_shader("dilate.comp"), reloaded);
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryTest, EachEntryPointOfAFileIsAShaderOfItsOwn, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const ScopedWorkingDir cwd;
        EntryPoints::write_spirv(backend()->get_context().get_device(), "kernels.spv", EntryPoints::k_two_kernels, vk::ShaderStageFlagBits::eCompute, "eleven");

        const ShaderID eleven = shader_foundry().load_shader("kernels.spv", ShaderStage::COMPUTE, "eleven");
        const ShaderID pushed = shader_foundry().load_shader("kernels.spv", ShaderStage::COMPUTE, "pushed");

        ASSERT_NE(eleven, INVALID_SHADER);
        ASSERT_NE(pushed, INVALID_SHADER);
        EXPECT_NE(eleven, pushed);
        EXPECT_EQ(shader_foundry().load_shader("kernels.spv", ShaderStage::COMPUTE, "pushed"), pushed);
        EXPECT_EQ(shader_foundry().get_shader_entry_point(pushed), "pushed");
        EXPECT_EQ(shader_foundry().get_shader_reflection(eleven).workgroup_size, (std::array<uint32_t, 3> { 8, 1, 1 }));
        EXPECT_EQ(shader_foundry().get_shader_reflection(pushed).workgroup_size, (std::array<uint32_t, 3> { 16, 2, 1 }));
        EXPECT_EQ(shader_foundry().load_shader("kernels.spv", ShaderStage::COMPUTE), INVALID_SHADER);
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryTest, StagesOfOneFileThatShareANameAreApart, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const ScopedWorkingDir cwd;
        EntryPoints::write_spirv(backend()->get_context().get_device(), "stages.spv", EntryPoints::k_two_stages, vk::ShaderStageFlagBits::eVertex, "main");

        const ShaderID vertex = shader_foundry().load_shader("stages.spv", ShaderStage::VERTEX);
        const ShaderID fragment = shader_foundry().load_shader("stages.spv", ShaderStage::FRAGMENT);

        ASSERT_NE(vertex, INVALID_SHADER);
        ASSERT_NE(fragment, INVALID_SHADER);
        EXPECT_NE(vertex, fragment);
        EXPECT_EQ(shader_foundry().get_shader_stage(vertex), ShaderStage::VERTEX);
        EXPECT_EQ(shader_foundry().get_shader_stage(fragment), ShaderStage::FRAGMENT);
        EXPECT_NE(shader_foundry().load_fragment_pass(fragment, Portal::Graphics::FragmentPass::Solid, 0), INVALID_SHADER);
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryTest, ReloadingOneEntryPointReadsTheWholeFileAgain, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const ScopedWorkingDir cwd;
        cwd.write("pair.comp", EntryPoints::k_two_functions);
        const ShaderID doubled = shader_foundry().load_shader("pair.comp", std::nullopt, "doubled");
        const ShaderID raised = shader_foundry().load_shader("pair.comp", std::nullopt, "raised");
        ASSERT_NE(doubled, INVALID_SHADER);
        ASSERT_NE(raised, INVALID_SHADER);
        EXPECT_NE(doubled, raised);

        std::string wider = EntryPoints::k_two_functions;
        wider.replace(wider.find("local_size_x = 4"), 16, "local_size_x = 9");
        cwd.write("pair.comp", wider);
        const ShaderID again = shader_foundry().reload_shader("pair.comp", std::nullopt, "doubled");

        EXPECT_NE(again, doubled);
        EXPECT_EQ(shader_foundry().get_shader_entry_point(again), "doubled");
        EXPECT_EQ(shader_foundry().get_shader_reflection(again).workgroup_size, (std::array<uint32_t, 3> { 9, 1, 1 }));
        EXPECT_EQ(shader_foundry().get_shader_reflection(shader_foundry().load_shader("pair.comp", std::nullopt, "raised")).workgroup_size,
            (std::array<uint32_t, 3> { 9, 1, 1 }));

        EXPECT_TRUE(shader_foundry().is_cached("pair.comp"));
        shader_foundry().invalidate_cache("pair.comp");
        EXPECT_FALSE(shader_foundry().is_cached("pair.comp"));
    }

    TEST_F(ShaderFoundryTest, AnEmptyNameAndAFolderLoadNothingWhateverTheStage)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        EXPECT_EQ(shader_foundry().load_shader(std::string {}, ShaderStage::COMPUTE), INVALID_SHADER);
        EXPECT_EQ(shader_foundry().load_shader(".", ShaderStage::COMPUTE), INVALID_SHADER);
    }

    TEST_F(ShaderFoundryTest, EntryPointsOfOneSourceAreApart)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        const ShaderID doubled = shader_foundry().load_shader(EntryPoints::k_two_functions, ShaderStage::COMPUTE, "doubled");
        const ShaderID raised = shader_foundry().load_shader(EntryPoints::k_two_functions, ShaderStage::COMPUTE, "raised");

        ASSERT_NE(doubled, INVALID_SHADER);
        ASSERT_NE(raised, INVALID_SHADER);
        EXPECT_NE(doubled, raised);
    }

    TEST_F(ShaderFoundryTest, DestroyingAnUnknownShaderIsIgnored)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        EXPECT_NO_THROW(shader_foundry().destroy_shader(9999));
    }

    TEST_F(ShaderFoundryTest, ReloadShaderReturnsAFreshId)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const ShaderID original = shader_foundry().load_shader("dilate.comp");
        ASSERT_NE(original, INVALID_SHADER);

        const ShaderID reloaded = shader_foundry().reload_shader("dilate.comp");

        EXPECT_NE(reloaded, INVALID_SHADER);
        EXPECT_NE(reloaded, original);
    }

    TEST_F(ShaderFoundryTest, CacheKeysAreListedAndCanBeInvalidatedOrCleared)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        ASSERT_NE(shader_foundry().load_shader("dilate.comp"), INVALID_SHADER);
        ASSERT_NE(shader_foundry().load_shader("erode.comp"), INVALID_SHADER);

        const auto keys = shader_foundry().get_cached_keys();
        EXPECT_NE(std::ranges::find(keys, "dilate.comp"), keys.end());
        EXPECT_NE(std::ranges::find(keys, "erode.comp"), keys.end());

        shader_foundry().invalidate_cache("dilate.comp");
        EXPECT_FALSE(shader_foundry().is_cached("dilate.comp"));
        EXPECT_TRUE(shader_foundry().is_cached("erode.comp"));

        shader_foundry().clear_cache();
        EXPECT_TRUE(shader_foundry().get_cached_keys().empty());
    }

    TEST_F(ShaderFoundryTest, HotReloadCompilesTheFileAgainAndKeepsItCached)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        ASSERT_NE(shader_foundry().load_shader("dilate.comp"), INVALID_SHADER);

        const auto reloaded = shader_foundry().hot_reload("dilate.comp");

        EXPECT_NE(reloaded, nullptr);
        EXPECT_TRUE(shader_foundry().is_cached("dilate.comp"));
    }

    // ------------------------------------------------------------------
    // Threads
    // ------------------------------------------------------------------

    constexpr size_t k_loader_threads = 8;

    bool shader_is_loaded(ShaderID id)
    {
        return !shader_foundry().get_shader_reflection(id).descriptor_bindings.empty();
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryTest, ThreadsLoadingOneSourceAtOnceShareOneShaderAndEachHoldsIt, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        LogCapture::install();
        LogCapture::clear();

        std::array<ShaderID, k_loader_threads> ids {};
        run_threads_together(k_loader_threads, [&ids](size_t thread) {
            ids[thread] = shader_foundry().load_shader(std::string(k_shader_foundry_compute_source), ShaderStage::COMPUTE);
        });

        ASSERT_NE(ids[0], INVALID_SHADER);
        for (const ShaderID id : ids) {
            EXPECT_EQ(id, ids[0]);
        }

        for (size_t i = 1; i < k_loader_threads; ++i) {
            shader_foundry().destroy_shader(ids[0]);
            ASSERT_TRUE(shader_is_loaded(ids[0])) << "released early, after " << i << " of " << k_loader_threads;
        }
        shader_foundry().destroy_shader(ids[0]);
        EXPECT_FALSE(shader_is_loaded(ids[0]));
        expect_no_validation_messages();
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryTest, ThreadsLoadingOneFileAtOnceShareOneCachedModule, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        LogCapture::install();
        LogCapture::clear();

        std::array<ShaderID, k_loader_threads> ids {};
        run_threads_together(k_loader_threads, [&ids](size_t thread) {
            ids[thread] = shader_foundry().load_shader("dilate.comp");
        });

        ASSERT_NE(ids[0], INVALID_SHADER);
        for (const ShaderID id : ids) {
            EXPECT_EQ(id, ids[0]);
        }
        const auto keys = shader_foundry().get_cached_keys();
        EXPECT_EQ(std::ranges::count(keys, "dilate.comp"), 1);

        for (size_t i = 0; i < k_loader_threads; ++i) {
            EXPECT_TRUE(shader_foundry().is_cached("dilate.comp"));
            shader_foundry().destroy_shader(ids[0]);
        }
        EXPECT_FALSE(shader_foundry().is_cached("dilate.comp"));
        expect_no_validation_messages();
    }

    TEST_F(ShaderFoundryTest, RacingRetainsAndReleasesLeaveTheHolderCountExact)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const ShaderID id = shader_foundry().load_shader(std::string(k_shader_foundry_compute_source), ShaderStage::COMPUTE);
        ASSERT_NE(id, INVALID_SHADER);

        run_threads_together(k_loader_threads, [id](size_t) {
            for (int i = 0; i < 200; ++i) {
                shader_foundry().retain_shader(id);
                shader_foundry().destroy_shader(id);
            }
        });

        ASSERT_TRUE(shader_is_loaded(id)) << "a release was counted twice";
        shader_foundry().destroy_shader(id);
        EXPECT_FALSE(shader_is_loaded(id)) << "a retain was lost or counted twice";
    }

    TEST_F(ShaderFoundryTest, ThreadsLoadingDifferentSourcesGetDifferentShaders)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        std::array<ShaderID, k_loader_threads> ids {};
        run_threads_together(k_loader_threads, [&ids](size_t thread) {
            ids[thread] = shader_foundry().load_shader(
                std::string(k_shader_foundry_compute_source) + "// variant " + std::to_string(thread) + "\n",
                ShaderStage::COMPUTE);
        });

        for (const ShaderID id : ids) {
            EXPECT_NE(id, INVALID_SHADER);
            EXPECT_TRUE(shader_is_loaded(id));
        }
        auto sorted = ids;
        std::ranges::sort(sorted);
        EXPECT_EQ(std::ranges::adjacent_find(sorted), sorted.end());
    }

    TEST_F(ShaderFoundryTest, AShaderDestroyedWhileOthersLoadItIsEitherSharedOrLoadedAfresh)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));

        for (int round = 0; round < 20; ++round) {
            const ShaderID first = shader_foundry().load_shader("dilate.comp");
            ASSERT_NE(first, INVALID_SHADER);
            std::array<ShaderID, k_loader_threads> ids {};
            run_threads_together(k_loader_threads, [&ids, first](size_t thread) {
                if (thread == 0) {
                    shader_foundry().destroy_shader(first);
                } else {
                    ids[thread] = shader_foundry().load_shader("dilate.comp");
                }
            });

            for (size_t thread = 1; thread < k_loader_threads; ++thread) {
                ASSERT_NE(ids[thread], INVALID_SHADER);
                EXPECT_TRUE(shader_is_loaded(ids[thread])) << "round " << round << " thread " << thread;
            }
            for (size_t thread = 1; thread < k_loader_threads; ++thread) {
                shader_foundry().destroy_shader(ids[thread]);
            }
            EXPECT_FALSE(shader_foundry().is_cached("dilate.comp")) << "round " << round;
        }
    }

    // ------------------------------------------------------------------
    // Search order
    // ------------------------------------------------------------------

    constexpr std::string_view k_user_dilate_source = R"(#version 460
layout(local_size_x = 4, local_size_y = 2, local_size_z = 1) in;
void main() { }
)";

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryTest, UserShaderDirectoryWinsOverALibraryShaderOfTheSameName, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        ScopedWorkingDir cwd;
        cwd.write("shaders/dilate.comp", std::string(k_user_dilate_source));

        const ShaderID id = shader_foundry().load_shader("dilate.comp");

        ASSERT_NE(id, INVALID_SHADER);
        const auto workgroup = shader_foundry().get_shader_reflection(id).workgroup_size;
        ASSERT_TRUE(workgroup.has_value());
        EXPECT_EQ(*workgroup, (std::array<uint32_t, 3> { 4, 2, 1 }));
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryTest, DataShadersDirectoryAlsoWinsOverALibraryShaderOfTheSameName, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        ScopedWorkingDir cwd;
        cwd.write("data/shaders/dilate.comp", std::string(k_user_dilate_source));

        const ShaderID id = shader_foundry().load_shader("dilate.comp");

        ASSERT_NE(id, INVALID_SHADER);
        const auto workgroup = shader_foundry().get_shader_reflection(id).workgroup_size;
        ASSERT_TRUE(workgroup.has_value());
        EXPECT_EQ(*workgroup, (std::array<uint32_t, 3> { 4, 2, 1 }));
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryTest, LibraryShaderIsUsedWhenNoUserCopyExists, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        ScopedWorkingDir cwd;

        const ShaderID id = shader_foundry().load_shader("dilate.comp");

        ASSERT_NE(id, INVALID_SHADER);
        const auto workgroup = shader_foundry().get_shader_reflection(id).workgroup_size;
        ASSERT_TRUE(workgroup.has_value());
        EXPECT_EQ(*workgroup, (std::array<uint32_t, 3> { 8, 8, 1 }));
    }

    // ------------------------------------------------------------------
    // Configuration
    // ------------------------------------------------------------------

    TEST_F(ShaderFoundryTest, DefinesReachTheCompiler)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        const std::string source = "#version 460\n#ifndef MF_TEST_FLAG\n#error flag missing\n#endif\n"
                                   "layout(local_size_x = 1) in;\nvoid main() { }\n";
        ASSERT_EQ(shader_foundry().load_shader(source, ShaderStage::COMPUTE), INVALID_SHADER);

        shader_foundry().add_define("MF_TEST_FLAG", "1");

        EXPECT_NE(shader_foundry().load_shader(source, ShaderStage::COMPUTE), INVALID_SHADER);
    }

    TEST_F(ShaderFoundryTest, DefaultIncludeDirectoriesSurviveSetConfig)
    {
        ASSERT_TRUE(shader_foundry().initialize(backend()));
        ASSERT_NE(shader_foundry().load_shader("dilate.comp"), INVALID_SHADER);

        shader_foundry().set_config(ShaderCompilerConfig {});

        EXPECT_NE(shader_foundry().hot_reload("dilate.comp"), nullptr);
    }

} // namespace
} // namespace MayaFlux::Test
