#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/vulkan_test_support.hpp"

#include "../../support/portal_device.hpp"

#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKGraphicsPipeline.hpp"
#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/Portal/Graphics/PassMontage.hpp"
#include "MayaFlux/Portal/Graphics/SamplerForge.hpp"
#include "MayaFlux/Portal/Graphics/CommandRelay.hpp"
#include "MayaFlux/Portal/Graphics/ShaderFoundry.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Portal::Graphics::BlendAttachmentConfig;
    using Portal::Graphics::CommandBufferID;
    using Portal::Graphics::FragmentPass;
    using Portal::Graphics::ImageTarget;
    using Portal::Graphics::INVALID_COMMAND_BUFFER;
    using Portal::Graphics::INVALID_SHADER;
    using Portal::Graphics::PassMontage;
    using Portal::Graphics::RenderPipelineConfig;
    using Portal::Graphics::RenderPipelineID;
    using Portal::Graphics::ShaderID;
    using Portal::Graphics::ShaderStage;
    using Portal::Graphics::TechniqueID;

    constexpr uint32_t k_montage_extent = 16;
    constexpr uint32_t k_color_constant = 3;
    constexpr uint32_t k_red = 0;
    constexpr uint32_t k_green = 1;

    constexpr std::string_view k_montage_vertex_source = R"(#version 450
void main()
{
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.5, 1.0);
}
)";

    constexpr std::string_view k_montage_fragment_source = R"(#version 450
layout(constant_id = 3) const uint selected = 2u;
layout(location = 0) out vec4 color;
void main() { color = vec4(float(selected == 0u), float(selected == 1u), float(selected == 2u), 1.0); }
)";

    constexpr std::string_view k_unsplittable_fragment_source = R"(#version 450
layout(location = 0) out uint value;
void main() { value = 1u; }
)";

    PassMontage& montage() { return Portal::Graphics::get_pass_montage(); }

    /** One call of a placed draw's record function. */
    struct Recorded {
        size_t draw;
        std::vector<RenderPipelineID> pipelines;
        std::vector<vk::Format> colors;
        vk::Format depth;
        PassMontage::Reads reads;
        CommandBufferID command;
    };

    class PassMontageTest : public ::testing::Test {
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
            teardown_portal();
            ASSERT_TRUE(start_portal_device(s_backend));
            ASSERT_TRUE(Portal::Graphics::get_texture_manager().initialize(s_backend));
            ASSERT_TRUE(Portal::Graphics::SamplerForge::instance().initialize(s_backend));
            ASSERT_TRUE(Portal::Graphics::get_render_flow().initialize());
            ASSERT_TRUE(montage().initialize());
        }

        void TearDown() override
        {
            teardown_portal();
        }

        static void teardown_portal()
        {
            montage().shutdown();
            Portal::Graphics::get_render_flow().shutdown();
            Portal::Graphics::SamplerForge::instance().shutdown();
            Portal::Graphics::get_texture_manager().shutdown();
            end_portal_device();
        }

        static ShaderID shader(std::string_view source, ShaderStage stage)
        {
            return Portal::Graphics::get_shader_foundry().load_shader(std::string(source), stage);
        }

        /** A draw of the whole destination in blue, without depth or blending. */
        static std::shared_ptr<PassMontage::Draw> make_draw(
            std::vector<TechniqueID> techniques = {}, bool depth = false, bool blending = false)
        {
            RenderPipelineConfig config;
            config.vertex_shader = shader(k_montage_vertex_source, ShaderStage::VERTEX);
            config.fragment_shader = shader(k_montage_fragment_source, ShaderStage::FRAGMENT);
            config.rasterization.cull_mode = Portal::Graphics::CullMode::NONE;
            config.depth_stencil.depth_test_enable = depth;
            config.depth_stencil.depth_write_enable = depth;
            config.blend_attachments.emplace_back();
            config.blend_attachments.back().blend_enable = blending;

            auto draw = std::make_shared<PassMontage::Draw>();
            draw->config = std::make_shared<const RenderPipelineConfig>(config);
            draw->techniques = std::move(techniques);
            draw->depth = depth;
            draw->retire = [](RenderPipelineID pipeline) {
                Portal::Graphics::get_render_flow().destroy_pipeline(pipeline);
            };
            return draw;
        }

        /** A draw as it arrives, whose recordings are noted and answered with stand-in commands. */
        PassMontage::Placed place(const std::shared_ptr<PassMontage::Draw>& draw, CommandBufferID command,
            bool depth = false, bool above = false)
        {
            const size_t index = placed_count++;
            PassMontage::Placed placed;
            placed.draw = draw;
            placed.command = command;
            placed.depth = depth;
            placed.above = above;
            placed.record = [this, index](std::span<const RenderPipelineID> pipelines,
                                std::span<const vk::Format> colors, vk::Format scope_depth,
                                const PassMontage::Reads& reads) -> CommandBufferID {
                if (refuse && refuse(index, calls.size())) {
                    return INVALID_COMMAND_BUFFER;
                }
                const CommandBufferID made = 1000000 + calls.size();
                calls.push_back({ index, { pipelines.begin(), pipelines.end() },
                    { colors.begin(), colors.end() }, scope_depth, reads, made });
                return made;
            };
            return placed;
        }

        static PassMontage::Destination destination(
            const std::shared_ptr<void>& identity, uint32_t extent = k_montage_extent)
        {
            return { .identity = identity,
                .width = extent,
                .height = extent,
                .colors = { vk::Format::eR8G8B8A8Unorm },
                .depth = vk::Format::eUndefined,
                .depth_view = {},
                .clear = { 0.0F, 0.0F, 0.0F, 1.0F } };
        }

        static PassMontage::Image image(const std::string& name)
        {
            ImageTarget::Config config;
            config.format = Portal::Graphics::ImageFormat::RGBA16F;
            return { .name = name, .config = config, .clear = {} };
        }

        /** A step recording the enlisted draws into an image, or the destination for an empty name. */
        static PassMontage::DrawStep step(TechniqueID own, uint32_t rank, const std::string& output = {})
        {
            PassMontage::DrawStep made;
            made.rank = rank;
            made.select = [own](const PassMontage::Draw& draw, bool) { return draw.enlisted(own); };
            made.output = output;
            return made;
        }

        static PassMontage::DrawStep claim(TechniqueID own, uint32_t rank)
        {
            auto made = step(own, rank);
            made.claim = true;
            return made;
        }

        /** A resolve of one image over the destination, by the transparency composite. */
        static PassMontage::ResolveStep resolve(const std::string& from, uint32_t rank = 150)
        {
            return { .rank = rank,
                .vertex = "transparency.vert.spv",
                .fragment = "transparency.frag.spv",
                .reads = { { .image = from, .binding = 1 }, { .image = from, .binding = 2 } },
                .blend = BlendAttachmentConfig::alpha_blend(),
                .output = {} };
        }

        /** Image names are shared by every technique ever added, so each test takes its own. */
        static std::string named(std::string_view stem, TechniqueID own)
        {
            return std::string(stem) + std::to_string(own);
        }

        static std::vector<CommandBufferID> commands(const PassMontage::Arrangement& arranged)
        {
            std::vector<CommandBufferID> ids;
            for (const auto& [id, depth] : arranged.draws) {
                ids.push_back(id);
            }
            return ids;
        }

        PassMontage::Arrangement arrange(const PassMontage::Destination& into,
            const std::vector<PassMontage::Placed>& placed)
        {
            return montage().arrange(into, placed);
        }

        std::vector<Recorded> calls;
        std::function<bool(size_t draw, size_t made)> refuse;
        size_t placed_count {};
        std::shared_ptr<int> identity { std::make_shared<int>() };

    private:
        static inline std::shared_ptr<Core::VulkanBackend> s_backend;
    };

    // ------------------------------------------------------------------
    // Draws left alone
    // ------------------------------------------------------------------

    TEST_F(PassMontageTest, ArrangingNothingRecordsNothing)
    {
        const auto arranged = arrange(destination(identity), {});

        EXPECT_TRUE(arranged.draws.empty());
        EXPECT_TRUE(arranged.breaks.empty());
        EXPECT_TRUE(arranged.recorded.empty());
        EXPECT_FALSE(arranged.before);
    }

    TEST_F(PassMontageTest, CommandsWithoutADrawKeepTheirOrderWithThoseAboveLast)
    {
        const auto arranged = arrange(destination(identity),
            { place(nullptr, 11, false, true), place(nullptr, 12, true), place(nullptr, 13) });

        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 12, 13, 11 }));
        EXPECT_TRUE(arranged.draws[0].second);
        EXPECT_FALSE(arranged.draws[1].second);
        EXPECT_TRUE(arranged.recorded.empty());
        EXPECT_TRUE(calls.empty());
    }

    TEST_F(PassMontageTest, PlainDrawsAreNotRecordedAgainByAnyBuiltInTechnique)
    {
        const auto arranged = arrange(destination(identity),
            { place(make_draw(), 11), place(make_draw({}, true), 12, true) });

        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 11, 12 }));
        EXPECT_TRUE(calls.empty());
        EXPECT_FALSE(arranged.before);
        EXPECT_TRUE(arranged.breaks.empty());
    }

    // ------------------------------------------------------------------
    // Claims
    // ------------------------------------------------------------------

    TEST_F(PassMontageTest, AClaimStandsInForTheDraw)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "stand in" };
            technique.draws = { claim(id, 100) };
            return technique;
        });

        const auto arranged = arrange(destination(identity), { place(make_draw({ own }), 11) });

        ASSERT_EQ(calls.size(), 1U);
        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { calls[0].command }));
        EXPECT_EQ(arranged.recorded, (std::vector<CommandBufferID> { calls[0].command }));
    }

    TEST_F(PassMontageTest, AClaimWithOneStepRefusedLeavesTheDrawWholeAndHandsBackWhatItRecorded)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "two parts" };
            technique.draws = { claim(id, 100), claim(id, 110) };
            return technique;
        });
        refuse = [](size_t, size_t made) { return made == 1; };

        const auto arranged = arrange(destination(identity), { place(make_draw({ own }), 11) });

        ASSERT_EQ(calls.size(), 1U);
        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 11 }));
        EXPECT_EQ(arranged.recorded, (std::vector<CommandBufferID> { calls[0].command }));
    }

    TEST_F(PassMontageTest, TheLowerPriorityClaimsAndTheOtherNeverRecords)
    {
        const auto later = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "later", .priority = 902 };
            technique.draws = { claim(id, 140) };
            return technique;
        });
        const auto sooner = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "sooner", .priority = 901 };
            technique.draws = { claim(id, 120) };
            return technique;
        });

        const auto arranged = arrange(destination(identity), { place(make_draw({ later, sooner }), 11) });

        ASSERT_EQ(calls.size(), 1U);
        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { calls[0].command }));
    }

    TEST_F(PassMontageTest, AFailedClaimPassesTheDrawToTheNextPriority)
    {
        const auto first = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "fails", .priority = 911 };
            auto broken = claim(id, 100);
            broken.shader = [](ShaderID) { return INVALID_SHADER; };
            technique.draws = { broken };
            return technique;
        });
        const auto second = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "takes over", .priority = 912 };
            technique.draws = { claim(id, 130) };
            return technique;
        });

        const auto arranged = arrange(destination(identity), { place(make_draw({ first, second }), 11) });

        ASSERT_EQ(calls.size(), 1U);
        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { calls[0].command }));
    }

    TEST_F(PassMontageTest, AClaimReadingAnImageNothingFillsIsNotMade)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "unfed" };
            technique.images = { image(named("unfed", id)) };
            auto waiting = claim(id, 100);
            waiting.reads = { { .image = named("unfed", id), .binding = 1 } };
            technique.draws = { waiting };
            return technique;
        });

        const auto arranged = arrange(destination(identity), { place(make_draw({ own }), 11) });

        EXPECT_TRUE(calls.empty());
        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 11 }));
    }

    TEST_F(PassMontageTest, AnImageThatCannotBeMadeLeavesTheDrawWholeAndRecordsNothing)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "impossible" };
            auto held = image(named("impossible", id));
            held.config.extra_formats = { Portal::Graphics::ImageFormat::R16F };
            held.config.mip_levels = 0;
            technique.images = { held };
            auto reading = claim(id, 100);
            reading.reads = { { .image = held.name, .binding = 1 } };
            technique.draws = { step(id, 20, held.name), reading };
            return technique;
        });

        const auto arranged = arrange(destination(identity), { place(make_draw({ own }), 11) });

        EXPECT_TRUE(calls.empty());
        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 11 }));
        EXPECT_FALSE(arranged.before);
    }

    // ------------------------------------------------------------------
    // What runs
    // ------------------------------------------------------------------

    TEST_F(PassMontageTest, AStepFillingAnImageNothingReadsIsNotRecorded)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "unread" };
            technique.images = { image(named("unread", id)) };
            technique.draws = { step(id, 20, named("unread", id)) };
            return technique;
        });

        const auto arranged = arrange(destination(identity), { place(make_draw({ own }), 11) });

        EXPECT_TRUE(calls.empty());
        EXPECT_FALSE(arranged.before);
        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 11 }));
    }

    TEST_F(PassMontageTest, AReadImageIsFilledAheadAndResolvedAfterTheDraws)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "read back" };
            technique.images = { image(named("readback", id)) };
            technique.draws = { step(id, 20, named("readback", id)) };
            technique.resolves = { resolve(named("readback", id)) };
            return technique;
        });

        const auto arranged = arrange(destination(identity), { place(make_draw({ own }), 11) });

        ASSERT_EQ(calls.size(), 1U);
        EXPECT_EQ(calls[0].colors, (std::vector<vk::Format> { vk::Format::eR16G16B16A16Sfloat }));
        EXPECT_TRUE(arranged.before);
        ASSERT_EQ(arranged.draws.size(), 2U);
        EXPECT_EQ(arranged.draws[0].first, 11U);
        EXPECT_NE(arranged.draws[1].first, calls[0].command);
        EXPECT_FALSE(arranged.draws[1].second);
        EXPECT_EQ(arranged.recorded.size(), 2U);
    }

    TEST_F(PassMontageTest, AResolveOfAnImageNoStepFillsIsDropped)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "empty resolve" };
            technique.images = { image(named("hollow", id)) };
            technique.resolves = { resolve(named("hollow", id)) };
            return technique;
        });

        const auto arranged = arrange(destination(identity), { place(make_draw({ own }), 11) });

        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 11 }));
        EXPECT_TRUE(arranged.recorded.empty());
    }

    TEST_F(PassMontageTest, AResolveWhoseOnlyWriterWasRefusedIsDropped)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "starved" };
            technique.images = { image(named("starved", id)) };
            technique.draws = { step(id, 20, named("starved", id)) };
            technique.resolves = { resolve(named("starved", id)) };
            return technique;
        });
        refuse = [](size_t, size_t) { return true; };

        const auto arranged = arrange(destination(identity), { place(make_draw({ own }), 11) });

        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 11 }));
        EXPECT_FALSE(arranged.before);
    }

    TEST_F(PassMontageTest, ACopyAndWhatFeedsItRunOnlyWhenTheCopyIsRead)
    {
        const auto chain = [](bool read) {
            return [read](TechniqueID id) {
                PassMontage::Technique technique { .name = "copied" };
                technique.images = { image(named("source", id)), image(named("copy", id)) };
                technique.draws = { step(id, 20, named("source", id)) };
                technique.copies = { { .rank = 30, .from = named("source", id), .to = named("copy", id) } };
                if (read) {
                    technique.resolves = { resolve(named("copy", id)) };
                }
                return technique;
            };
        };
        const auto unread = montage().add_technique(chain(false));
        const auto read = montage().add_technique(chain(true));

        const auto idle = arrange(destination(identity), { place(make_draw({ unread }), 11) });
        EXPECT_TRUE(calls.empty());
        EXPECT_FALSE(idle.before);

        const auto fed = arrange(destination(identity), { place(make_draw({ read }), 12) });
        EXPECT_EQ(calls.size(), 1U);
        EXPECT_TRUE(fed.before);
        EXPECT_EQ(fed.draws.size(), 2U);
    }

    TEST_F(PassMontageTest, ACopyOverwritesSoOnlyTheStepsFeedingTheLastOneRead)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "overwritten" };
            technique.images = { image(named("early", id)), image(named("late", id)), image(named("held", id)) };
            technique.draws = { step(id, 10, named("early", id)), step(id, 30, named("late", id)) };
            technique.copies = { { .rank = 20, .from = named("early", id), .to = named("held", id) },
                { .rank = 40, .from = named("late", id), .to = named("held", id) } };
            technique.resolves = { resolve(named("held", id)) };
            return technique;
        });

        std::ignore = arrange(destination(identity), { place(make_draw({ own }), 11) });

        EXPECT_EQ(calls.size(), 1U);
    }

    TEST_F(PassMontageTest, SelectorsAreToldWhetherADrawIsAbove)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "above only" };
            auto high = claim(id, 100);
            high.select = [id](const PassMontage::Draw& draw, bool above) { return above && draw.enlisted(id); };
            technique.draws = { high };
            return technique;
        });
        const auto draw = make_draw({ own });

        std::ignore = arrange(destination(identity), { place(draw, 11), place(draw, 12, false, true) });

        ASSERT_EQ(calls.size(), 1U);
        EXPECT_EQ(calls[0].draw, 1U);
    }

    // ------------------------------------------------------------------
    // Order
    // ------------------------------------------------------------------

    TEST_F(PassMontageTest, DestinationDrawsFollowRankThenTheOrderTheyArrivedIn)
    {
        const auto early = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "early" };
            technique.draws = { claim(id, 90) };
            return technique;
        });
        const auto late = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "late" };
            technique.draws = { claim(id, 150) };
            return technique;
        });

        const auto arranged = arrange(destination(identity),
            { place(make_draw({ late }), 11), place(nullptr, 12, false, true), place(nullptr, 13),
                place(make_draw({ early }), 14), place(nullptr, 15) });

        ASSERT_EQ(calls.size(), 2U);
        const auto command_of = [this](size_t draw) {
            return std::ranges::find(calls, draw, &Recorded::draw)->command;
        };
        EXPECT_EQ(commands(arranged),
            (std::vector<CommandBufferID> { command_of(3), 13, 15, command_of(0), 12 }));
    }

    // ------------------------------------------------------------------
    // Images
    // ------------------------------------------------------------------

    class PassMontageImageTest : public PassMontageTest {
    protected:
        /** A technique whose claim reads an image the same draw fills. */
        static TechniqueID reading_technique()
        {
            return montage().add_technique([](TechniqueID id) {
                PassMontage::Technique technique { .name = "reading" };
                technique.images = { image(named("reading", id)) };
                auto reading = claim(id, 100);
                reading.reads = { { .image = named("reading", id), .binding = 5 } };
                technique.draws = { step(id, 20, named("reading", id)), reading };
                return technique;
            });
        }

        /** The image the claim of the last arrangement read. */
        std::shared_ptr<Core::VKImage> read_image(const PassMontage::Destination& into,
            const std::shared_ptr<PassMontage::Draw>& draw)
        {
            calls.clear();
            std::ignore = arrange(into, { place(draw, 11) });
            for (const auto& call : calls) {
                if (!call.reads.empty()) {
                    EXPECT_EQ(call.reads.front().first, 5U);
                    return call.reads.front().second;
                }
            }
            return nullptr;
        }
    };

    TEST_F(PassMontageImageTest, ImagesAreTheDestinationsSizeAndFollowIt)
    {
        const auto draw = make_draw({ reading_technique() });

        const auto small = read_image(destination(identity, 16), draw);
        ASSERT_NE(small, nullptr);
        EXPECT_EQ(small->get_width(), 16U);

        const auto large = read_image(destination(identity, 48), draw);
        ASSERT_NE(large, nullptr);
        EXPECT_EQ(large->get_width(), 48U);
        EXPECT_EQ(large->get_height(), 48U);
    }

    TEST_F(PassMontageImageTest, ADestinationKeepsItsImagesAndSharesThemWithNoOther)
    {
        const auto draw = make_draw({ reading_technique() });
        const auto other = std::make_shared<int>();

        const auto first = read_image(destination(identity), draw);
        const auto elsewhere = read_image(destination(other), draw);
        const auto again = read_image(destination(identity), draw);

        ASSERT_NE(first, nullptr);
        EXPECT_NE(first, elsewhere);
        EXPECT_EQ(first, again);
    }

    TEST_F(PassMontageImageTest, ShutdownGivesUpTheImagesAndTechniquesStay)
    {
        const auto draw = make_draw({ reading_technique() });
        const auto before = read_image(destination(identity), draw);
        ASSERT_NE(before, nullptr);

        montage().shutdown();
        const auto after = read_image(destination(identity), draw);

        EXPECT_NE(after, nullptr);
    }

    // ------------------------------------------------------------------
    // Variant pipelines
    // ------------------------------------------------------------------

    TEST_F(PassMontageTest, AVariantIsMadeOnceForEachColorFormat)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "cached" };
            technique.draws = { claim(id, 100) };
            return technique;
        });
        const auto draw = make_draw({ own });
        auto other = destination(identity);
        other.colors = { vk::Format::eB8G8R8A8Unorm };

        std::ignore = arrange(destination(identity), { place(draw, 11) });
        std::ignore = arrange(destination(identity), { place(draw, 11) });
        std::ignore = arrange(other, { place(draw, 11) });

        ASSERT_EQ(calls.size(), 3U);
        EXPECT_EQ(calls[0].pipelines, calls[1].pipelines);
        EXPECT_NE(calls[0].pipelines, calls[2].pipelines);
    }

    TEST_F(PassMontageTest, ReleaseRetiresEveryVariantOnce)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "retired" };
            technique.draws = { claim(id, 100), claim(id, 110) };
            return technique;
        });
        const auto draw = make_draw({ own });
        std::vector<RenderPipelineID> retired;
        draw->retire = [&retired](RenderPipelineID pipeline) { retired.push_back(pipeline); };
        std::ignore = arrange(destination(identity), { place(draw, 11) });
        std::ignore = arrange(destination(identity), { place(draw, 11) });
        ASSERT_EQ(calls.size(), 4U);

        montage().release(draw);
        montage().release(draw);

        std::vector<RenderPipelineID> made { calls[0].pipelines.front(), calls[1].pipelines.front() };
        std::ranges::sort(made);
        std::ranges::sort(retired);
        EXPECT_EQ(retired, made);
        EXPECT_NO_THROW(montage().release(nullptr));
    }

    TEST_F(PassMontageTest, AVariantThatCannotBeBuiltIsNeverRecorded)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "unbuildable" };
            auto broken = claim(id, 100);
            broken.shader = [](ShaderID) { return INVALID_SHADER; };
            technique.draws = { broken };
            return technique;
        });
        const auto draw = make_draw({ own });

        for (int cycle = 0; cycle < 2; ++cycle) {
            const auto arranged = arrange(destination(identity), { place(draw, 11) });
            EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 11 }));
        }
        EXPECT_TRUE(calls.empty());
    }

    TEST_F(PassMontageTest, FollowUpsAreDrawnOnlyAfterStepsThatTakeThem)
    {
        const auto taking = [](bool followed) {
            return [followed](TechniqueID id) {
                PassMontage::Technique technique { .name = "followed" };
                auto part = claim(id, 100);
                part.followed = followed;
                technique.draws = { part };
                return technique;
            };
        };
        const auto with = montage().add_technique(taking(true));
        const auto without = montage().add_technique(taking(false));
        auto into = destination(identity);
        into.depth = vk::Format::eD32Sfloat;

        std::ignore = arrange(into,
            { place(make_draw({ with, PassMontage::k_depth_stamp }, true), 11, true),
                place(make_draw({ without, PassMontage::k_depth_stamp }, true), 12, true) });

        ASSERT_EQ(calls.size(), 2U);
        for (const auto& call : calls) {
            EXPECT_EQ(call.pipelines.size(), call.draw == 0 ? 2U : 1U);
            EXPECT_EQ(call.depth, vk::Format::eD32Sfloat);
        }
    }

    // ------------------------------------------------------------------
    // Alterations
    // ------------------------------------------------------------------

    TEST_F(PassMontageTest, AlterationsReachOnlyEnlistedDrawsAndTheLaterPriorityWins)
    {
        const auto setting = [](int priority, uint32_t value) {
            return [priority, value](TechniqueID) {
                PassMontage::Technique technique { .name = "setting", .priority = priority };
                technique.alteration = PassMontage::Alteration {
                    .shader = {}, .constants = { { 40U, value } }, .follow_up = {} };
                return technique;
            };
        };
        const auto second = montage().add_technique(setting(932, 2));
        const auto first = montage().add_technique(setting(931, 1));
        const auto plain = make_draw();
        const auto both = make_draw({ second, first });

        RenderPipelineConfig config = *plain->config;
        PassMontage::Constants constants;
        EXPECT_TRUE(montage().alter(*plain, config, constants).empty());
        EXPECT_TRUE(constants.empty());
        EXPECT_EQ(config.fragment_shader, plain->config->fragment_shader);

        std::ignore = montage().alter(*both, config, constants);
        EXPECT_EQ(constants.at(40U), 2U);
    }

    TEST_F(PassMontageTest, TheDepthStampFollowsOnlyADrawThatTestsDepth)
    {
        const auto followed = [](bool depth) {
            const auto draw = make_draw({ PassMontage::k_depth_stamp }, depth);
            RenderPipelineConfig config = *draw->config;
            PassMontage::Constants constants;
            return montage().alter(*draw, config, constants);
        };

        EXPECT_TRUE(followed(false).empty());

        const auto after = followed(true);
        ASSERT_EQ(after.size(), 1U);
        EXPECT_TRUE(after[0].first.depth_stencil.depth_write_enable);
        EXPECT_TRUE(after[0].first.blend_attachments.front().blend_enable);
        EXPECT_TRUE(after[0].second.contains(6U));
        EXPECT_TRUE(after[0].second.contains(7U));
    }

    TEST_F(PassMontageTest, TransparencyKeepsAShaderThatCannotBeSplit)
    {
        const auto draw = make_draw({ PassMontage::k_transparency });
        RenderPipelineConfig config = *draw->config;
        config.fragment_shader = shader(k_unsplittable_fragment_source, ShaderStage::FRAGMENT);
        const ShaderID base = config.fragment_shader;
        ASSERT_NE(base, INVALID_SHADER);
        PassMontage::Constants constants;

        std::ignore = montage().alter(*draw, config, constants);

        EXPECT_EQ(config.fragment_shader, base);
    }

    TEST_F(PassMontageTest, RewritingAppliesPassesInTurnAndStopsAtOneThatCannotBeTaken)
    {
        const ShaderID base = shader(k_montage_fragment_source, ShaderStage::FRAGMENT);
        ASSERT_NE(base, INVALID_SHADER);

        EXPECT_EQ(PassMontage::rewritten(base, {}), base);
        EXPECT_EQ(PassMontage::rewritten(INVALID_SHADER, { FragmentPass::Solid }), INVALID_SHADER);

        const auto beyond = PassMontage::rewritten(base, { FragmentPass::Beyond });
        const auto gathered = PassMontage::rewritten(base, { FragmentPass::Beyond, FragmentPass::Accumulate });
        EXPECT_NE(beyond, INVALID_SHADER);
        EXPECT_NE(gathered, INVALID_SHADER);
        EXPECT_NE(beyond, base);
        EXPECT_NE(gathered, beyond);

        EXPECT_EQ(PassMontage::rewritten(base, { FragmentPass::Accumulate, FragmentPass::Accumulate }),
            INVALID_SHADER);
        EXPECT_EQ(PassMontage::rewritten(base, { FragmentPass::Behind, FragmentPass::Front }), INVALID_SHADER);
    }

    TEST_F(PassMontageTest, ADrawBlendsOnlyWhenItBlendsAndTestsDepth)
    {
        EXPECT_FALSE(make_draw({}, false, false)->blends());
        EXPECT_FALSE(make_draw({}, true, false)->blends());
        EXPECT_FALSE(make_draw({}, false, true)->blends());
        EXPECT_TRUE(make_draw({}, true, true)->blends());
        EXPECT_FALSE(PassMontage::Draw {}.blends());
    }

    // ------------------------------------------------------------------
    // Built in techniques
    // ------------------------------------------------------------------

    class PassMontageBuiltInTest : public PassMontageTest {
    protected:
        /** A destination with a depth image of its own. */
        PassMontage::Destination deep_destination()
        {
            target = Portal::Graphics::get_texture_manager().create_image_target(
                { .width = k_montage_extent, .height = k_montage_extent, .depth = true });
            EXPECT_NE(target, nullptr);
            auto into = destination(target);
            into.depth = target->depth_format();
            into.depth_view = target->depth_image()->get_image_view();
            return into;
        }

        size_t calls_of(size_t draw) const
        {
            return static_cast<size_t>(std::ranges::count(calls, draw, &Recorded::draw));
        }

        std::shared_ptr<ImageTarget> target;
    };

    TEST_F(PassMontageBuiltInTest, ABlendedDrawIsNotSplitWithNothingTransparent)
    {
        const auto arranged = arrange(deep_destination(),
            { place(make_draw({}, true, true), 11, true) });

        EXPECT_TRUE(calls.empty());
        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 11 }));
        EXPECT_FALSE(arranged.before);
    }

    TEST_F(PassMontageBuiltInTest, ABlendedDrawIsSplitAroundTheTransparentSurfaces)
    {
        const auto arranged = arrange(deep_destination(),
            { place(make_draw({}, true, true), 11, true),
                place(make_draw({ PassMontage::k_transparency }, true), 12, true) });

        EXPECT_EQ(calls_of(0), 2U);
        EXPECT_EQ(calls_of(1), 2U);
        ASSERT_EQ(arranged.draws.size(), 4U);
        EXPECT_NE(arranged.draws[0].first, 11U);
        EXPECT_EQ(arranged.draws[1].first, 12U);
        EXPECT_FALSE(arranged.draws[2].second);
        EXPECT_NE(arranged.draws[3].first, 11U);
        ASSERT_EQ(arranged.breaks.size(), 1U);
        EXPECT_EQ(arranged.breaks[0].first, 2U);
        EXPECT_TRUE(arranged.before);
    }

    TEST_F(PassMontageBuiltInTest, GatheringClearsADestinationDepthNothingHasDrawnYet)
    {
        const auto arranged = arrange(deep_destination(),
            { place(make_draw({ PassMontage::k_transparency }, true), 12, true, true) });

        ASSERT_FALSE(arranged.draws.empty());
        EXPECT_EQ(arranged.draws.front().first, INVALID_COMMAND_BUFFER);
        EXPECT_TRUE(arranged.draws.front().second);
        ASSERT_EQ(arranged.breaks.size(), 1U);
        EXPECT_EQ(arranged.breaks[0].first, 1U);
    }

    TEST_F(PassMontageBuiltInTest, NothingIsDrawnBehindWithoutASurfaceThatPassesLight)
    {
        const auto arranged = arrange(deep_destination(),
            { place(make_draw({}, true), 11, true), place(make_draw({}, true), 12, true) });

        EXPECT_TRUE(calls.empty());
        EXPECT_FALSE(arranged.before);
        EXPECT_TRUE(arranged.breaks.empty());
    }

    TEST_F(PassMontageBuiltInTest, ASurfaceThatPassesLightIsDrawnInTwoPartsOverEverythingElse)
    {
        const auto arranged = arrange(deep_destination(),
            { place(make_draw({ PassMontage::k_transmission }, true), 11, true),
                place(make_draw({}, true), 12, true) });

        EXPECT_EQ(calls_of(0), 5U);
        EXPECT_EQ(calls_of(1), 1U);
        ASSERT_EQ(arranged.draws.size(), 3U);
        EXPECT_NE(arranged.draws[0].first, 11U);
        EXPECT_EQ(arranged.draws[1].first, 12U);
        EXPECT_NE(arranged.draws[2].first, 11U);
        EXPECT_TRUE(arranged.before);
        EXPECT_TRUE(arranged.breaks.empty());
    }

    TEST_F(PassMontageBuiltInTest, ASurfaceAboveTheBandPassesNoLight)
    {
        const auto arranged = arrange(deep_destination(),
            { place(make_draw({ PassMontage::k_transmission }, true), 11, true, true) });

        EXPECT_TRUE(calls.empty());
        EXPECT_EQ(commands(arranged), (std::vector<CommandBufferID> { 11 }));
    }

    // ------------------------------------------------------------------
    // Recorded and executed
    // ------------------------------------------------------------------

    class PassMontageExecutionTest : public PassMontageTest {
    protected:
        /** A real secondary of one triangle over a square destination, through each pipeline in turn. */
        static CommandBufferID record_triangle(std::span<const RenderPipelineID> pipelines,
            std::span<const vk::Format> colors, vk::Format depth)
        {
            auto& relay = Portal::Graphics::get_command_relay();
            auto& flow = Portal::Graphics::get_render_flow();
            const auto id = relay.begin_secondary_commands(colors, depth);
            auto cmd = relay.get_command_buffer(id);
            cmd.setViewport(0, vk::Viewport { 0.0F, 0.0F, k_montage_extent, k_montage_extent, 0.0F, 1.0F });
            cmd.setScissor(0, vk::Rect2D { {}, { k_montage_extent, k_montage_extent } });
            for (const auto pipeline : pipelines) {
                flow.bind_pipeline(id, pipeline);
                flow.draw(id, 3);
            }
            relay.end_commands(id);
            return id;
        }

        /** The middle texel after arranging and drawing one blue draw enlisted in a technique. */
        std::array<uint8_t, 4> drawn(TechniqueID technique)
        {
            auto target = Portal::Graphics::get_texture_manager().create_image_target(
                { .width = k_montage_extent, .height = k_montage_extent });
            EXPECT_NE(target, nullptr);

            const auto draw = make_draw({ technique });
            const std::array formats { target->color_format() };
            const auto main = Portal::Graphics::get_render_flow().create_pipeline(
                *draw->config, { formats.begin(), formats.end() });
            EXPECT_NE(main, Portal::Graphics::INVALID_RENDER_PIPELINE);

            PassMontage::Placed placed;
            placed.draw = draw;
            placed.command = record_triangle(std::array { main }, formats, vk::Format::eUndefined);
            placed.record = [](std::span<const RenderPipelineID> pipelines, std::span<const vk::Format> colors,
                                vk::Format depth, const PassMontage::Reads&) {
                return record_triangle(pipelines, colors, depth);
            };

            auto into = destination(target);
            into.colors = target->color_formats();
            const std::vector<PassMontage::Placed> list { placed };
            const auto arranged = montage().arrange(into, list);
            Portal::Graphics::get_render_flow().draw_image_target_split(
                *target, arranged.draws, 0, true, arranged.before, arranged.breaks);

            std::vector<uint8_t> pixels(static_cast<size_t>(k_montage_extent) * k_montage_extent * 4);
            Portal::Graphics::get_texture_manager().download_data(target->image(), pixels.data(), pixels.size());
            const size_t middle = (k_montage_extent * (k_montage_extent / 2) + k_montage_extent / 2) * 4;
            return { pixels[middle], pixels[middle + 1], pixels[middle + 2], pixels[middle + 3] };
        }
    };

    TEST_F(PassMontageExecutionTest, ADrawNoTechniqueTouchesKeepsItsColor)
    {
        const auto idle = montage().add_technique([](TechniqueID) {
            return PassMontage::Technique { .name = "idle" };
        });

        EXPECT_EQ(drawn(idle), (std::array<uint8_t, 4> { 0, 0, 255, 255 }));
    }

    TEST_F(PassMontageExecutionTest, AClaimIsDrawnInPlaceOfTheDraw)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "green instead" };
            auto green = claim(id, 100);
            green.constants = { { k_color_constant, k_green } };
            technique.draws = { green };
            return technique;
        });

        EXPECT_EQ(drawn(own), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    }

    TEST_F(PassMontageExecutionTest, AStepFillsAnImageThatIsResolvedOverTheDestination)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "echo" };
            technique.images = { image(named("echo", id)) };
            auto red = step(id, 20, named("echo", id));
            red.constants = { { k_color_constant, k_red } };
            technique.draws = { red };
            technique.resolves = { resolve(named("echo", id)) };
            return technique;
        });

        EXPECT_EQ(drawn(own), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
        EXPECT_EQ(drawn(own), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
    }

    TEST_F(PassMontageExecutionTest, ACopyCarriesWhatWasFilledToWhatIsRead)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "carried" };
            auto held = image(named("held", id));
            held.config.mip_levels = 0;
            technique.images = { image(named("made", id)), held };
            auto red = step(id, 20, named("made", id));
            red.constants = { { k_color_constant, k_red } };
            technique.draws = { red };
            technique.copies = { { .rank = 30, .from = named("made", id), .to = held.name } };
            technique.resolves = { resolve(held.name) };
            return technique;
        });

        EXPECT_EQ(drawn(own), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
    }

    TEST_F(PassMontageExecutionTest, AnImageStartsFromTheClearItsTechniqueDerives)
    {
        const auto own = montage().add_technique([](TechniqueID id) {
            PassMontage::Technique technique { .name = "cleared" };
            auto filled = image(named("cleared", id));
            filled.clear = [](const std::array<float, 4>&) { return std::array<float, 4> { 1.0F, 0.0F, 0.0F, 1.0F }; };
            technique.images = { filled };
            auto nothing = step(id, 20, filled.name);
            nothing.state = [](RenderPipelineConfig& config, size_t attachments) {
                config.blend_attachments.assign(attachments, {});
                auto& kept = config.blend_attachments.front();
                kept.blend_enable = true;
                kept.src_color_factor = kept.src_alpha_factor = Portal::Graphics::BlendFactor::ZERO;
                kept.dst_color_factor = kept.dst_alpha_factor = Portal::Graphics::BlendFactor::ONE;
            };
            technique.draws = { nothing };
            technique.resolves = { resolve(filled.name) };
            return technique;
        });

        EXPECT_EQ(drawn(own), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
    }

}
}
