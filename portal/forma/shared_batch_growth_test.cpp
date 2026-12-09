#include "../../support/forma_rig.hpp"
#include "../../support/layer_draw_support.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Primitives/FormFactory.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

/** What a surface's shared batch draws once what it holds outgrows the 4 MiB it starts with. */
class SharedBatchGrowthTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        Portal::Graphics::get_render_flow().shutdown();
        ASSERT_TRUE(Portal::Graphics::get_render_flow().initialize());
        Portal::Graphics::get_compute_press().shutdown();
        ASSERT_TRUE(Portal::Graphics::get_compute_press().initialize());

        target = LayerDraw::square_target();
        ASSERT_NE(target, nullptr);
        surface.emplace(Forma::create_surface(Forma::SurfaceConfig { .image = target }));
    }

    void TearDown() override
    {
        boxes.reset();
        surface.reset();
        target.reset();
        FormaRigTest::TearDown();
        if (!IsSkipped()) {
            Portal::Graphics::get_compute_press().shutdown();
            Portal::Graphics::get_render_flow().shutdown();
        }
    }

    /** The boxes of the left half of the surface, @p count of them one over another, green. */
    static std::vector<float> left_half(size_t count)
    {
        std::vector<float> out;
        out.reserve(count * 7);
        for (size_t i = 0; i < count; ++i) {
            out.insert(out.end(), { -1.0F, 0.0F, -1.0F, 1.0F, 0.0F, 1.0F, 0.0F });
        }
        return out;
    }

    void show(std::vector<float> state)
    {
        if (!boxes) {
            boxes.emplace(Forma::create_element<std::vector<float>>(*surface,
                Forma::Geometry::tinted_boxes(glm::vec2(2.0F / 64.0F), 3.0F), std::move(state),
                Portal::Graphics::PrimitiveTopology::TRIANGLE_LIST));
            surface->layer().set_interactive(boxes->element.id, false);
        } else {
            boxes->state->write(std::move(state));
            boxes->sync(&surface->layer());
        }
        target->request_redraw();
        const auto root = buffer_manager->get_root_graphics_buffer(Buffers::ProcessingToken::GRAPHICS_BACKEND);
        pixels = LayerDraw::draw_cycle(root, target);
    }

    [[nodiscard]] int green(uint32_t column, uint32_t row) const { return LayerDraw::texel_at(pixels, column, row)[1]; }

    std::shared_ptr<Portal::Graphics::ImageTarget> target;
    std::optional<Forma::Surface> surface;
    std::optional<Forma::Mapped<std::vector<float>>> boxes;
    std::vector<uint8_t> pixels;
};

TEST_F(SharedBatchGrowthTest, ABatchInsideTheStartingCapacityDrawsWhereItLiesAndNowhereElse)
{
    show(left_half(10));
    EXPECT_GT(green(16, 32), 200);
    EXPECT_LT(green(48, 32), 20);
}

TEST_F(SharedBatchGrowthTest, ABatchPastTheStartingCapacityDrawsAsOneInsideItDoes)
{
    show(left_half(1500));
    EXPECT_GT(green(16, 32), 200) << "about eight mebibytes of vertices";
    EXPECT_GT(green(8, 8), 200);
    EXPECT_LT(green(48, 32), 20);
}

TEST_F(SharedBatchGrowthTest, ABatchThatGrowsAfterItWasDrawnAndThenShrinksIsDrawnAfterEachChange)
{
    show(left_half(10));
    ASSERT_GT(green(16, 32), 200);

    show(left_half(1500));
    EXPECT_GT(green(16, 32), 200) << "after growing past what it started with";

    show(left_half(10));
    EXPECT_GT(green(16, 32), 200) << "after shrinking again";
    EXPECT_LT(green(48, 32), 20);

    show(left_half(3000));
    EXPECT_GT(green(16, 32), 200) << "after growing again, past what the first growth left room for";
}

TEST_F(SharedBatchGrowthTest, ABatchOfNothingDrawsNothingAndOneThatThenGrowsDraws)
{
    show({});
    EXPECT_LT(green(16, 32), 20);
    show(left_half(1500));
    EXPECT_GT(green(16, 32), 200);
}

} // namespace MayaFlux::Test
