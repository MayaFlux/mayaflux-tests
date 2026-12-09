#include "../../support/forma_rig.hpp"
#include "../../support/layer_draw_support.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Primitives/FormFactory.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

/** Images shown by the shapes of a surface's shared batch, in the slots after its glyph atlases. */
class FormaPictureTest : public FormaRigTest {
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
        pictures.reset();
        tints.reset();
        images.clear();
        surface.reset();
        target.reset();
        FormaRigTest::TearDown();
        if (!IsSkipped()) {
            Portal::Graphics::get_compute_press().shutdown();
            Portal::Graphics::get_render_flow().shutdown();
        }
    }

    /** An image of one colour, @p width by 1. */
    std::shared_ptr<Core::VKImage> image_of(std::vector<std::array<uint8_t, 4>> texels)
    {
        std::vector<uint8_t> bytes;
        for (const auto& texel : texels) {
            bytes.insert(bytes.end(), texel.begin(), texel.end());
        }
        auto image = Portal::Graphics::get_texture_manager().create_2d(
            static_cast<uint32_t>(texels.size()), 1, Portal::Graphics::ImageFormat::RGBA8, bytes.data(), 1);
        images.push_back(image);
        return image;
    }

    /** A box of the picture, over the part of the surface between the given edges. */
    static std::vector<float> box(float left, float right, uint32_t index,
        float u0 = 0.0F, float u1 = 1.0F, glm::vec3 tint = glm::vec3(1.0F))
    {
        return { left, right, -1.0F, 1.0F, u0, u1, 0.0F, 1.0F, static_cast<float>(index), tint.r, tint.g, tint.b };
    }

    void show(std::vector<float> state)
    {
        if (!pictures) {
            pictures.emplace(Forma::create_element<std::vector<float>>(*surface,
                Forma::Geometry::pictured_boxes(), std::move(state),
                Portal::Graphics::PrimitiveTopology::TRIANGLE_LIST));
            surface->layer().set_interactive(pictures->element.id, false);
        } else {
            pictures->state->write(std::move(state));
            pictures->sync(&surface->layer());
        }
        draw();
    }

    void draw()
    {
        target->request_redraw();
        const auto root = buffer_manager->get_root_graphics_buffer(Buffers::ProcessingToken::GRAPHICS_BACKEND);
        pixels = LayerDraw::draw_cycle(root, target);
    }

    [[nodiscard]] std::array<uint8_t, 4> at(uint32_t column, uint32_t row) const { return LayerDraw::texel_at(pixels, column, row); }

    std::shared_ptr<Portal::Graphics::ImageTarget> target;
    std::optional<Forma::Surface> surface;
    std::optional<Forma::Mapped<std::vector<float>>> pictures;
    std::optional<Forma::Mapped<std::vector<float>>> tints;
    std::vector<std::shared_ptr<Core::VKImage>> images;
    std::vector<uint8_t> pixels;
};

namespace {
    constexpr std::array<uint8_t, 4> k_picture_red { 255, 0, 0, 255 };
    constexpr std::array<uint8_t, 4> k_picture_blue { 0, 0, 255, 255 };
    constexpr std::array<uint8_t, 4> k_picture_white { 255, 255, 255, 255 };
    constexpr std::array<uint8_t, 4> k_picture_clear { 255, 255, 255, 0 };
}

TEST_F(FormaPictureTest, ABoundPictureShowsInItsBoxInItsOwnColoursAndNowhereElse)
{
    const auto index = surface->layer().bind_picture(image_of({ k_picture_red }));
    ASSERT_TRUE(index.has_value());

    show(box(-1.0F, 0.0F, *index));

    EXPECT_GT(at(16, 32)[0], 200);
    EXPECT_LT(at(16, 32)[1], 30);
    EXPECT_LT(at(16, 32)[2], 30);
    EXPECT_LT(at(48, 32)[0], 20) << "outside the box";
}

TEST_F(FormaPictureTest, TheTintMultipliesThePictureAndThePicturesOwnAlphaIsKept)
{
    const auto white = surface->layer().bind_picture(image_of({ k_picture_white }));
    const auto clear = surface->layer().bind_picture(image_of({ k_picture_clear }));
    ASSERT_TRUE(white && clear);

    std::vector<float> state = box(-1.0F, 0.0F, *white, 0.0F, 1.0F, glm::vec3(0.0F, 1.0F, 0.0F));
    const auto hidden = box(0.0F, 1.0F, *clear);
    state.insert(state.end(), hidden.begin(), hidden.end());
    show(std::move(state));

    EXPECT_GT(at(16, 32)[1], 200);
    EXPECT_LT(at(16, 32)[0], 30) << "green tint on white";
    EXPECT_LT(at(48, 32)[0], 20) << "a picture of no alpha leaves what is behind it";
    EXPECT_LT(at(48, 32)[1], 20);
}

TEST_F(FormaPictureTest, ABoxShowsTheStretchOfThePictureItNames)
{
    const auto index = surface->layer().bind_picture(image_of({ k_picture_red, k_picture_blue }));
    ASSERT_TRUE(index.has_value());

    std::vector<float> state = box(-1.0F, 0.0F, *index, 0.0F, 0.49F);
    const auto right = box(0.0F, 1.0F, *index, 0.51F, 1.0F);
    state.insert(state.end(), right.begin(), right.end());
    show(std::move(state));

    EXPECT_GT(at(16, 32)[0], 200);
    EXPECT_LT(at(16, 32)[2], 30);
    EXPECT_GT(at(48, 32)[2], 200);
    EXPECT_LT(at(48, 32)[0], 30);
}

TEST_F(FormaPictureTest, PicturesInDifferentSlotsEachShowTheirOwnImageInOneBatch)
{
    const auto first = surface->layer().bind_picture(image_of({ k_picture_red }));
    const auto second = surface->layer().bind_picture(image_of({ k_picture_blue }));
    ASSERT_TRUE(first && second);
    ASSERT_NE(*first, *second);

    std::vector<float> state = box(-1.0F, 0.0F, *first);
    const auto right = box(0.0F, 1.0F, *second);
    state.insert(state.end(), right.begin(), right.end());
    show(std::move(state));

    EXPECT_GT(at(16, 32)[0], 200);
    EXPECT_GT(at(48, 32)[2], 200);
}

TEST_F(FormaPictureTest, ShapesWithoutAPictureDrawBesideOneAsTheyAlwaysDid)
{
    const auto index = surface->layer().bind_picture(image_of({ k_picture_red }));
    ASSERT_TRUE(index.has_value());
    show(box(-1.0F, 0.0F, *index));

    tints.emplace(Forma::create_element<std::vector<float>>(*surface,
        Forma::Geometry::tinted_boxes(glm::vec2(2.0F / 64.0F), 0.0F),
        std::vector<float> { 0.0F, 1.0F, -1.0F, 1.0F, 0.0F, 1.0F, 0.0F },
        Portal::Graphics::PrimitiveTopology::TRIANGLE_LIST));
    surface->layer().set_interactive(tints->element.id, false);
    draw();

    EXPECT_GT(at(16, 32)[0], 200) << "the picture";
    EXPECT_GT(at(48, 32)[1], 200) << "the tinted box";
    EXPECT_LT(at(48, 32)[0], 30);
}

TEST_F(FormaPictureTest, AReleasedSlotShowsNothingAndABoxAskedForBeforeItsImageWasBoundShowsItOnceBound)
{
    show(box(-1.0F, 0.0F, 0));
    EXPECT_LT(at(16, 32)[0], 20) << "nothing is bound yet";

    const auto index = surface->layer().bind_picture(image_of({ k_picture_red }));
    ASSERT_EQ(index, std::optional<uint32_t> { 0 });
    draw();
    EXPECT_GT(at(16, 32)[0], 200) << "bound after the box was made";

    surface->layer().release_picture(*index);
    draw();
    EXPECT_LT(at(16, 32)[0], 20) << "released";
}

TEST_F(FormaPictureTest, ThereAreFourSlotsFreedOnesAreReusedLowestFirstAndNothingElseIsBound)
{
    auto& layer = surface->layer();
    const auto image = image_of({ k_picture_red });

    EXPECT_EQ(layer.bind_picture(nullptr), std::nullopt);
    for (uint32_t expected = 0; expected < Forma::internal::k_picture_slots; ++expected) {
        EXPECT_EQ(layer.bind_picture(image), std::optional<uint32_t> { expected });
    }
    EXPECT_EQ(layer.bind_picture(image), std::nullopt) << "all four hold an image";

    layer.release_picture(2);
    layer.release_picture(1);
    layer.release_picture(2);
    layer.release_picture(Forma::internal::k_picture_slots + 3);
    EXPECT_EQ(layer.bind_picture(image), std::optional<uint32_t> { 1 });
    EXPECT_EQ(layer.bind_picture(image), std::optional<uint32_t> { 2 });
    EXPECT_EQ(layer.bind_picture(image), std::nullopt);
}

TEST_F(FormaPictureTest, ABatchMadeAfterThePictureWasBoundShowsItToo)
{
    const auto index = surface->layer().bind_picture(image_of({ k_picture_red }));
    ASSERT_TRUE(index.has_value());

    surface->layer().clear();
    pictures.reset();
    show(box(-1.0F, 0.0F, *index));

    EXPECT_GT(at(16, 32)[0], 200);
}

} // namespace MayaFlux::Test
