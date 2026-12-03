#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Plot/PlotDetail.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
namespace Plot = Portal::Forma::Plot;

class FormaPlotDetailTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        surface.emplace(make_surface("plot_detail"));
        storage = std::make_unique<Plot::SeriesStorage>(1024, Kakshya::GpuDataFormat::FLOAT32);

        Plot::DevicePlotSpec spec;
        spec.data = storage->source().slice(0, 100 * 4).grouped(4);
        spec.look = Plot::PlotRaster {};
        spec.bounds = { .min = { -0.5F, -0.5F }, .max = { 0.5F, 0.5F } };
        spec.range.min = 0.F;
        spec.range.max = 1.F;
        whole = Plot::DevicePlot::place(*surface, spec);
        navigator = Plot::navigate(*surface, whole);
    }

    void TearDown() override
    {
        navigator = {};
        whole = {};
        storage.reset();
        surface.reset();
        FormaRigTest::TearDown();
    }

    [[nodiscard]] Plot::Detail attach()
    {
        return Plot::Detail::attach(*surface, whole, navigator,
            [this](const Plot::DetailRequest& wanted, const std::function<void(Plot::DetailPatch)>& deliver) {
                requests.push_back(wanted);
                answer = deliver;
            });
    }

    [[nodiscard]] Plot::DetailPatch finer(double from, double to) const
    {
        Plot::DetailPatch patch;
        patch.data = storage->source().slice(0, 64 * 8).grouped(8);
        patch.across = { .min = from, .max = to };
        patch.up = { .min = 0.0, .max = 4.0 };
        return patch;
    }

    [[nodiscard]] bool shows(const Plot::DevicePlot& plot)
    {
        const auto* element = surface->layer().get(plot.id());
        return element && element->visible;
    }

    std::optional<Forma::Surface> surface;
    std::unique_ptr<Plot::SeriesStorage> storage;
    Plot::DevicePlot whole;
    Forma::Navigator navigator;
    std::vector<Plot::DetailRequest> requests;
    std::function<void(Plot::DetailPatch)> answer;
};

TEST_F(FormaPlotDetailTest, NothingIsAskedByZoomingAndARequestSaysWhatIsShown)
{
    auto detail = attach();
    navigator.show({ .min = 20.0, .max = 40.0 }, { .min = 1.0, .max = 3.0 });
    EXPECT_TRUE(requests.empty());

    ASSERT_TRUE(detail.request());

    ASSERT_EQ(requests.size(), 1U);
    EXPECT_EQ(requests[0].across, (Kinesis::AABB1D { .min = 20.0, .max = 40.0 }));
    EXPECT_EQ(requests[0].up, (Kinesis::AABB1D { .min = 1.0, .max = 3.0 }));
    EXPECT_EQ(requests[0].pixels, glm::uvec2(200U, 150U));
}

TEST_F(FormaPlotDetailTest, OnlyOneRequestWaitsAtATime)
{
    auto detail = attach();

    ASSERT_TRUE(detail.request());
    EXPECT_TRUE(detail.pending());
    EXPECT_FALSE(detail.request());
    EXPECT_EQ(requests.size(), 1U);

    answer({});
    EXPECT_FALSE(detail.pending());
    EXPECT_FALSE(static_cast<bool>(detail.patch()));
    EXPECT_TRUE(detail.request());
}

TEST_F(FormaPlotDetailTest, APatchCoversItsPartAndFollowsTheView)
{
    auto detail = attach();
    navigator.show({ .min = 25.0, .max = 75.0 }, { .min = 0.0, .max = 4.0 });
    ASSERT_TRUE(detail.request());
    answer(finer(25.0, 50.0));
    const auto patch = detail.patch();
    ASSERT_TRUE(static_cast<bool>(patch));

    EXPECT_NEAR(patch.spec().bounds.min.x, -0.5F, 1.0e-5F);
    EXPECT_NEAR(patch.spec().bounds.max.x, 0.0F, 1.0e-5F);

    navigator.show({ .min = 30.0, .max = 40.0 }, { .min = 0.0, .max = 4.0 });
    EXPECT_NEAR(patch.spec().bounds.min.x, -0.5F, 1.0e-5F);
    EXPECT_NEAR(patch.spec().bounds.max.x, 0.5F, 1.0e-5F);
    const auto window_shown = std::get<Plot::PlotRaster>(patch.spec().look).window;
    EXPECT_NEAR(window_shown.min.x, 0.2F, 1.0e-5F);
    EXPECT_NEAR(window_shown.max.x, 0.6F, 1.0e-5F);
}

TEST_F(FormaPlotDetailTest, APatchOutOfViewHidesAndComesBack)
{
    auto detail = attach();
    ASSERT_TRUE(detail.request());
    answer(finer(10.0, 20.0));
    ASSERT_TRUE(shows(detail.patch()));

    navigator.show({ .min = 60.0, .max = 80.0 }, { .min = 0.0, .max = 4.0 });
    EXPECT_FALSE(shows(detail.patch()));

    navigator.reset_view();
    EXPECT_TRUE(shows(detail.patch()));
}

TEST_F(FormaPlotDetailTest, APatchTakesItsOwnRangeWhenItGivesOne)
{
    auto detail = attach();
    ASSERT_TRUE(detail.request());
    auto patch = finer(0.0, 50.0);
    patch.range = Plot::AxisRange {}.range(0.F, 0.25F);
    answer(patch);

    EXPECT_FLOAT_EQ(detail.patch().spec().range.max, 0.25F);
    EXPECT_FLOAT_EQ(whole.spec().range.max, 1.F);
}

TEST_F(FormaPlotDetailTest, ALateDeliveryAfterClearingIsIgnored)
{
    auto detail = attach();
    ASSERT_TRUE(detail.request());
    detail.clear();

    answer(finer(0.0, 50.0));

    EXPECT_FALSE(static_cast<bool>(detail.patch()));
    EXPECT_FALSE(detail.pending());
}

TEST_F(FormaPlotDetailTest, DetachingTheNavigatorRemovesThePatchAndRefusesMore)
{
    auto detail = attach();
    ASSERT_TRUE(detail.request());
    answer(finer(0.0, 50.0));
    const uint32_t id = detail.patch().id();

    navigator.detach();

    EXPECT_EQ(surface->layer().get(id), nullptr);
    EXPECT_FALSE(detail.request());
}

TEST_F(FormaPlotDetailTest, ASupplierThatThrowsDoesNotLeaveARequestWaiting)
{
    auto detail = Plot::Detail::attach(*surface, whole, navigator,
        [](const Plot::DetailRequest&, const std::function<void(Plot::DetailPatch)>&) { throw std::runtime_error("no"); });

    EXPECT_THROW(detail.request(), std::runtime_error);
    EXPECT_FALSE(detail.pending());
}

TEST_F(FormaPlotDetailTest, WhatCannotBeRefinedIsRefused)
{
    const Plot::DetailSupplier supplier = [](const Plot::DetailRequest&, const std::function<void(Plot::DetailPatch)>&) { };

    EXPECT_THROW(std::ignore = Plot::Detail::attach(*surface, Plot::DevicePlot {}, navigator, supplier), std::invalid_argument);
    EXPECT_THROW(std::ignore = Plot::Detail::attach(*surface, whole, Forma::Navigator {}, supplier), std::invalid_argument);
    EXPECT_THROW(std::ignore = Plot::Detail::attach(*surface, whole, navigator, {}), std::invalid_argument);
}

}
