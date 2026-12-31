#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/native_window_test_support.hpp"

#if defined(MAYAFLUX_TEST_NATIVE_WINDOWS)

#include "../../support/frame_scheduler.hpp"
#include "../../support/scripted_window.hpp"
#include "../../support/text_test_support.hpp"
#include "../../support/vulkan_test_support.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/BufferProcessingChain.hpp"
#include "MayaFlux/Buffers/Forma/FormaBuffer.hpp"
#include "MayaFlux/Buffers/Root/RootGraphicsBuffer.hpp"
#include "MayaFlux/Buffers/Shaders/RenderProcessor.hpp"
#include "MayaFlux/Core/GlobalInputConfig.hpp"
#include "MayaFlux/Core/SessionManager.hpp"
#include "MayaFlux/Core/Windowing/WindowManager.hpp"
#include "MayaFlux/Kriya/Awaiters/BroadcastAwaiter.hpp"
#include "MayaFlux/Kriya/Awaiters/GetPromise.hpp"
#include "MayaFlux/Nodes/Conduit/Constant.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"
#include "MayaFlux/Portal/Forma/Forma.hpp"
#include "MayaFlux/Portal/Forma/Primitives/Collapsible.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"
#include "MayaFlux/Portal/Graphics/RenderFlow.hpp"
#include "MayaFlux/Portal/Graphics/ShaderFoundry.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"
#include "MayaFlux/Portal/Text/TypeFaceFoundry.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/BufferService.hpp"
#include "MayaFlux/Registry/Service/DisplayService.hpp"
#include "MayaFlux/Transitive/Memory/Persist.hpp"
#include "MayaFlux/Vruta/BroadcastSource.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"
#include "MayaFlux/Portal/Graphics/SamplerForge.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    Vruta::Event idle_listener(std::shared_ptr<Vruta::BroadcastSource<int>> source)
    {
        auto& promise = co_await Kriya::GetEventPromise {};
        while (!promise.should_terminate)
            co_await source->next();
    }

}

class FormaWindowApiTest : public PresentingVulkanTest {
protected:
    static void SetUpTestSuite()
    {
        PresentingVulkanTest::SetUpTestSuite();
        if (!available())
            return;

        auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend(), [](Core::VulkanBackend*) { });
        Portal::Graphics::get_shader_foundry().shutdown();
        Portal::Graphics::get_texture_manager().shutdown();
        Portal::Graphics::SamplerForge::instance().shutdown();
        s_ready = Portal::Graphics::get_shader_foundry().initialize(borrowed)
            && Portal::Graphics::SamplerForge::instance().initialize(borrowed)
            && Portal::Graphics::get_texture_manager().initialize(borrowed);
    }

    static void TearDownTestSuite()
    {
        if (s_ready) {
            Portal::Graphics::get_texture_manager().shutdown();
            Portal::Graphics::SamplerForge::instance().shutdown();
            Portal::Graphics::get_shader_foundry().shutdown();
        }
        s_ready = false;
        PresentingVulkanTest::TearDownTestSuite();
    }

    void SetUp() override
    {
        PresentingVulkanTest::SetUp();
        if (IsSkipped())
            return;
        ASSERT_TRUE(s_ready);

        auto& foundry = Portal::Text::TypeFaceFoundry::instance();
        m_owns_text = !foundry.is_initialized();
        ASSERT_TRUE(foundry.initialize());
        const auto& path = system_font_path();
        ASSERT_TRUE(path.has_value()) << "no system font could be resolved on this host";
        ASSERT_TRUE(foundry.set_default_font(*path, 16, 512));

        Forma::shutdown();
        ASSERT_TRUE(Forma::initialize(nodes, buffer_manager, frames.scheduler, events,
            std::shared_ptr<Core::WindowManager>(&manager(), [](Core::WindowManager*) { })));
    }

    void TearDown() override
    {
        if (!available()) {
            return;
        }
        Forma::shutdown();
        MayaFlux::internal::cleanup_persistent_store();

        for (const auto& title : opened)
            manager().destroy_window_by_title(title);
        opened.clear();

        auto* service = Registry::BackendRegistry::instance()
                            .get_service<Registry::Service::BufferService>();
        const auto buffers = buffer_manager->get_graphics_buffers(Buffers::ProcessingToken::GRAPHICS_BACKEND);
        for (const auto& buffer : buffers) {
            buffer_manager->remove_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);
            if (auto render = buffer->get_render_processor(); render && buffer->get_processing_chain())
                buffer->get_processing_chain()->remove_processor_anywhere(render, buffer);
            buffer->set_default_processor(nullptr);
            if (service && buffer->is_initialized())
                service->destroy_buffer(buffer);
        }

        if (m_owns_text)
            Portal::Text::TypeFaceFoundry::instance().shutdown();
        PresentingVulkanTest::TearDown();
    }

    std::shared_ptr<Core::Window> expect_window(const std::string& title)
    {
        opened.push_back(title);
        auto found = manager().find_window(title);
        EXPECT_NE(found, nullptr) << title;
        return found;
    }

    uint32_t row_px() const
    {
        const auto atlas = Portal::Text::TypeFaceFoundry::instance().get_default_glyph_atlas();
        return std::max(48U, atlas->pixel_size() + 16U);
    }

    FrameScheduler frames;
    std::shared_ptr<Nodes::NodeGraphManager> nodes = std::make_shared<Nodes::NodeGraphManager>();
    std::shared_ptr<Buffers::BufferManager> buffer_manager = std::make_shared<Buffers::BufferManager>();
    std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
    std::vector<std::string> opened;

private:
    bool m_owns_text {};
    static inline bool s_ready {};
};

// =============================================================================
// Surfaces from a window description
// =============================================================================

TEST_F(FormaWindowApiTest, ASurfaceFromAWindowDescriptionOpensItAndTakesElements)
{
    auto surface = Forma::create_surface(
        Core::WindowCreateInfo { .title = "FormaDescribed", .width = 320, .height = 200 }, "described");
    auto window = expect_window("FormaDescribed");

    EXPECT_EQ(surface.window(), window);
    EXPECT_FALSE(window->should_close());
    EXPECT_NE(surface.layer().add(Forma::Element {}).id(), 0U);
}

TEST_F(FormaWindowApiTest, ATitleAlreadyInUseIsRefusedAndTheFirstWindowIsLeftAsItWas)
{
    const Core::WindowCreateInfo info { .title = "FormaTaken", .width = 320, .height = 200 };
    auto first = Forma::create_surface(info, "taken_first");
    auto window = expect_window("FormaTaken");

    EXPECT_THROW((void)Forma::create_surface(info, "taken_second"), std::runtime_error);

    EXPECT_EQ(manager().find_window("FormaTaken"), window);
    EXPECT_EQ(first.window(), window);
    EXPECT_FALSE(window->should_close());
}

// =============================================================================
// Inspect windows
// =============================================================================

TEST_F(FormaWindowApiTest, ADescribedStructIsInspectedWithNothingRegistered)
{
    auto config = std::make_shared<Core::GlobalInputConfig>();

    auto view = Forma::inspect(config, "DescribedInspect");

    ASSERT_NE(view, nullptr);
    expect_window("DescribedInspect");
    EXPECT_NE(view->tree().find(FacetMember<&Core::HIDBackendInfo::enabled>::id()), nullptr);
    EXPECT_TRUE(view->header().has_value());
}

TEST_F(FormaWindowApiTest, InspectNodeGraphOpensOneWindowAndReusesIt)
{
    Forma::inspect_node_graph();
    const size_t opened_count = manager().window_count();
    auto window = expect_window("NodeGraphManager");

    Forma::inspect_node_graph();

    EXPECT_EQ(manager().window_count(), opened_count);
    EXPECT_EQ(manager().find_window("NodeGraphManager"), window);
}

TEST_F(FormaWindowApiTest, EachManagerInspectionOpensItsOwnTitledWindow)
{
    const auto buffers = Forma::inspect_buffers();
    ASSERT_NE(buffers, nullptr);
    EXPECT_EQ(Forma::inspect_buffers(), buffers);
    Forma::inspect_scheduler();
    Forma::inspect_events();

    EXPECT_NE(expect_window("BufferManager"), nullptr);
    EXPECT_NE(expect_window("TaskScheduler"), nullptr);
    EXPECT_NE(expect_window("EventManager"), nullptr);
}

TEST_F(FormaWindowApiTest, InspectingANodeTitlesTheWindowWithItsType)
{
    Forma::inspect(std::static_pointer_cast<Nodes::Node>(std::make_shared<Nodes::Constant>(1.0)));

    EXPECT_NE(expect_window("Constant"), nullptr);
}

TEST_F(FormaWindowApiTest, SeveralNodesOfATypeAreInspectedInNumberedWindowsAndNoNodeOpensNone)
{
    const auto first = std::make_shared<Nodes::Constant>(1.0);
    const auto second = std::make_shared<Nodes::Constant>(2.0);
    const auto one = Forma::inspect(std::static_pointer_cast<Nodes::Node>(first));
    const auto two = Forma::inspect(std::static_pointer_cast<Nodes::Node>(second));
    ASSERT_NE(one, nullptr);
    ASSERT_NE(two, nullptr);
    EXPECT_NE(expect_window("Constant"), expect_window("Constant (2)"));

    const size_t before = manager().window_count();
    EXPECT_EQ(Forma::inspect(std::shared_ptr<Nodes::Node> {}), nullptr);
    EXPECT_EQ(manager().window_count(), before);
}

TEST_F(FormaWindowApiTest, AnObjectHasOneWindowUntilItIsClosedOrDestroyed)
{
    const std::shared_ptr<Nodes::Node> node = std::make_shared<Nodes::Constant>(1.0);
    const auto view = Forma::inspect(node);
    const auto window = expect_window("Constant");
    const size_t count = manager().window_count();
    EXPECT_EQ(Forma::inspect(node), view);
    EXPECT_EQ(manager().window_count(), count);

    window->request_close();
    const auto again = Forma::inspect(node);
    ASSERT_NE(again, nullptr);
    EXPECT_NE(again, view);
    EXPECT_TRUE(view->closed()) << "what was drawn in the closed window is let go of";
    const auto reopened = expect_window("Constant");
    EXPECT_NE(reopened, window) << "a closed window does not come back";
    manager().destroy_closed_windows();

    ASSERT_TRUE(manager().destroy_window_by_title("Constant"));
    const auto third = Forma::inspect(node);
    ASSERT_NE(third, nullptr);
    EXPECT_NE(third, again);
    EXPECT_NE(expect_window("Constant"), reopened);
}

TEST_F(FormaWindowApiTest, AWindowReleasedWithItsSessionIsOpenedAgainAndOneOutsideStays)
{
    const std::shared_ptr<Nodes::Node> node = std::make_shared<Nodes::Constant>(1.0);
    const auto graph_view = Forma::inspect_node_graph();
    const auto graph_window = expect_window("NodeGraphManager");

    const std::shared_ptr<Core::WindowManager> windows(&manager(), [](Core::WindowManager*) { });
    Core::SessionManager sessions(frames.scheduler, events, nodes, buffer_manager, nullptr, windows);
    const auto session = sessions.create_session("looked into");
    std::weak_ptr<Forma::Presented> view;
    session->add([&] { view = Forma::inspect(node); });
    sessions.run(session);
    const auto window = expect_window("Constant");
    ASSERT_NE(window, nullptr);

    sessions.release(session);
    EXPECT_TRUE(window->should_close());
    sessions.run(session);
    const auto again = expect_window("Constant");
    EXPECT_NE(again, window);
    EXPECT_FALSE(again->should_close());
    ASSERT_FALSE(view.expired());
    EXPECT_FALSE(view.lock()->closed());

    EXPECT_FALSE(graph_window->should_close());
    EXPECT_EQ(Forma::inspect_node_graph(), graph_view);
    sessions.release(session);
}

TEST_F(FormaWindowApiTest, ASessionIsShownInItsOneWindowAlsoWhenThatWindowIsItsOwn)
{
    const std::shared_ptr<Core::WindowManager> windows(&manager(), [](Core::WindowManager*) { });
    const auto sessions = std::make_shared<Core::SessionManager>(frames.scheduler, events, nodes, buffer_manager, nullptr, windows);
    const auto session = sessions->create_session();
    EXPECT_EQ(Forma::inspect(sessions, nullptr), nullptr);
    EXPECT_EQ(Forma::inspect(nullptr, session), nullptr);

    sessions->open(session);
    const auto view = Forma::inspect(sessions, session);
    ASSERT_NE(view, nullptr);
    EXPECT_EQ(Forma::inspect(sessions, session), view);
    const auto window = expect_window("Session");
    sessions->close(session);
    frames.tick(4);
    const auto has = [&view](std::string_view name) { return std::ranges::contains(view->tree().values, name, &Accessor::name); };
    EXPECT_TRUE(has("windows"));
    EXPECT_FALSE(has("graphics buffers")) << "those that draw the view are not shown";
    EXPECT_FALSE(view->tree().stale()) << "what it draws with does not make it again";

    sessions->open(session);
    nodes->add_to_root(std::make_shared<Nodes::Constant>(1.0), Nodes::ProcessingToken::AUDIO_RATE, 0);
    sessions->close(session);
    frames.tick(4);
    EXPECT_TRUE(has("nodes"));

    sessions->release(session);
    EXPECT_TRUE(window->should_close());
}

TEST_F(FormaWindowApiTest, OpeningFromTheGraphShowsTheWindowThatIsThere)
{
    const auto constant = std::make_shared<Nodes::Constant>(1.0);
    nodes->add_to_root(constant, Nodes::ProcessingToken::AUDIO_RATE, 0);
    const auto view = Forma::inspect_node_graph();
    expect_window("NodeGraphManager");
    const auto& tokens = view->tree().trees;
    ASSERT_EQ(tokens.size(), 1U);
    const auto listed = std::ranges::find(tokens.front().trees, "nodes", &AccessorTree::name);
    ASSERT_NE(listed, tokens.front().trees.end());
    const auto& open = listed->trees.front().actions.front();

    ASSERT_TRUE(open.run());
    expect_window("Constant");
    const size_t count = manager().window_count();
    ASSERT_TRUE(open.run());
    EXPECT_EQ(manager().window_count(), count);
    nodes->remove_from_root(constant, Nodes::ProcessingToken::AUDIO_RATE, 0);
}

TEST_F(FormaWindowApiTest, AClosedViewIsMadeAgainInTheWindowThatIsStillOpen)
{
    const std::shared_ptr<Nodes::Node> node = std::make_shared<Nodes::Constant>(1.0);
    const auto view = Forma::inspect(node);
    const auto window = expect_window("Constant");
    view->close();
    const auto again = Forma::inspect(node);
    ASSERT_NE(again, nullptr);
    EXPECT_FALSE(again->closed());
    EXPECT_EQ(again->surface().window(), window);
}

TEST_F(FormaWindowApiTest, EveryKindOfInspectionKeepsToOneWindow)
{
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    const auto event = std::make_shared<Vruta::Event>(idle_listener(source));
    const auto config = std::make_shared<Core::GlobalInputConfig>();
    const auto buffer = std::make_shared<Buffers::AudioBuffer>(0, 512);
    const auto all = [&] {
        Forma::inspect_node_graph();
        Forma::inspect_buffers();
        Forma::inspect_scheduler();
        Forma::inspect_events();
        Forma::inspect(event, "one");
        Forma::inspect(config, "config");
        Forma::inspect(std::static_pointer_cast<Buffers::Buffer>(buffer));
    };
    all();
    for (const auto* title : { "NodeGraphManager", "BufferManager", "TaskScheduler", "EventManager", "Event: one", "config", "AudioBuffer" })
        expect_window(title);
    const size_t count = manager().window_count();
    all();
    EXPECT_EQ(manager().window_count(), count);

    manager().find_window("BufferManager")->request_close();
    Forma::inspect_buffers();
    EXPECT_FALSE(manager().find_window("BufferManager")->should_close());
}

TEST_F(FormaWindowApiTest, ATreeUnderTheSameTitleTakesTheWindowAndOneWithoutATitleDoesNot)
{
    const auto tree = [](double number) {
        AccessorTree out { .name = "numbers" };
        out.add(accessor<double>([number] { return std::optional(number); }, {}, "number"));
        return out;
    };
    const auto first = Forma::inspect(tree(1.0), "shown");
    const auto window = expect_window("shown");
    const auto second = Forma::inspect(tree(2.0), "shown");
    EXPECT_TRUE(first->closed());
    EXPECT_EQ(second->surface().window(), window);
    EXPECT_EQ(second->tree().values.front().text(), "2");

    Forma::inspect(tree(1.0));
    Forma::inspect(tree(2.0));
    EXPECT_NE(expect_window("numbers"), expect_window("numbers (2)"));
}

TEST_F(FormaWindowApiTest, InspectingAnEventTitlesTheWindowWithItsName)
{
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    auto event = std::make_shared<Vruta::Event>(idle_listener(source));

    Forma::inspect(event, "listener");

    EXPECT_NE(expect_window("Event: listener"), nullptr);
}

TEST_F(FormaWindowApiTest, InspectingAnUnnamedEventTitlesTheWindowEvent)
{
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    auto event = std::make_shared<Vruta::Event>(idle_listener(source));

    Forma::inspect(event, "");

    EXPECT_NE(expect_window("Event"), nullptr);
}

// =============================================================================
// Picker
// =============================================================================

TEST_F(FormaWindowApiTest, PickingFromNothingReportsNoChoiceWithoutOpeningAWindow)
{
    const size_t before = manager().window_count();
    int calls = 0;
    std::optional<size_t> choice { 99 };

    Forma::pick("empty-pick", {}, [&](std::optional<size_t> index) {
        ++calls;
        choice = index;
    });

    EXPECT_EQ(calls, 1);
    EXPECT_FALSE(choice.has_value());
    EXPECT_EQ(manager().window_count(), before);
}

TEST_F(FormaWindowApiTest, PickingOpensAWindowSizedToOneRowPerLabel)
{
    int calls = 0;

    Forma::pick("short-pick", { "alpha", "beta", "gamma" }, [&](std::optional<size_t>) { ++calls; });
    auto window = expect_window("short-pick");

    ASSERT_NE(window, nullptr);
    EXPECT_EQ(window->get_create_info().width, 520U);
    EXPECT_EQ(window->get_create_info().height, row_px() * 3U);
    EXPECT_EQ(calls, 0);
}

TEST_F(FormaWindowApiTest, PickingFromALongListShowsTenRowsAndScrolls)
{
    std::vector<std::string> labels;
    for (int i = 0; i < 12; ++i)
        labels.push_back("row " + std::to_string(i));

    Forma::pick("long-pick", std::move(labels), [](std::optional<size_t>) { });
    auto window = expect_window("long-pick");

    ASSERT_NE(window, nullptr);
    EXPECT_EQ(window->get_create_info().height, row_px() * 10U + row_px() / 2U);
}

TEST_F(FormaWindowApiTest, PickingGrowsTheWindowToFitALabelWiderThanTheDefault)
{
    Forma::pick("medium-pick", { "short", std::string(70, 'W') }, [](std::optional<size_t>) { });
    Forma::pick("wide-pick", { "short", std::string(200, 'W') }, [](std::optional<size_t>) { });
    auto medium = expect_window("medium-pick");
    auto wide = expect_window("wide-pick");

    ASSERT_NE(medium, nullptr);
    ASSERT_NE(wide, nullptr);
    EXPECT_GT(medium->get_create_info().width, 520U);
    EXPECT_GT(wide->get_create_info().width, medium->get_create_info().width);
    EXPECT_LE(wide->get_create_info().width, 1400U);
    EXPECT_EQ(medium->get_create_info().height, row_px() * 2U);
}

TEST_F(FormaWindowApiTest, PickingSizesTheWindowToTheWidestLabelWhateverItsPosition)
{
    const std::string long_label(70, 'W');

    Forma::pick("alone-pick", { long_label }, [](std::optional<size_t>) { });
    Forma::pick("first-pick", { long_label, "a", "b" }, [](std::optional<size_t>) { });
    Forma::pick("last-pick", { "a", "b", long_label }, [](std::optional<size_t>) { });
    auto alone = expect_window("alone-pick");
    auto first = expect_window("first-pick");
    auto last = expect_window("last-pick");

    ASSERT_NE(alone, nullptr);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(last, nullptr);
    EXPECT_EQ(first->get_create_info().width, alone->get_create_info().width);
    EXPECT_EQ(last->get_create_info().width, alone->get_create_info().width);
}

TEST_F(FormaWindowApiTest, PickingNeverGrowsTheWindowPastItsCap)
{
    Forma::pick("huge-pick", { std::string(600, 'W') }, [](std::optional<size_t>) { });
    auto window = expect_window("huge-pick");

    ASSERT_NE(window, nullptr);
    EXPECT_EQ(window->get_create_info().width, 1400U);
}

// =============================================================================
// Prompt
// =============================================================================

TEST_F(FormaWindowApiTest, AskingOpensAOneRowWindowTitledWithTheKeysThatAnswerIt)
{
    int calls = 0;

    Forma::ask("name-ask", "start", [&](std::optional<std::string>) { ++calls; });
    auto window = expect_window("name-ask  (Enter accepts, Escape cancels)");

    ASSERT_NE(window, nullptr);
    EXPECT_EQ(window->get_create_info().width, 520U);
    EXPECT_EQ(window->get_create_info().height, row_px());
    EXPECT_EQ(calls, 0);
}

class FormaCollapsiblePresentationTest : public FormaWindowApiTest {
protected:
    void SetUp() override
    {
        FormaWindowApiTest::SetUp();
        if (IsSkipped())
            return;

        ASSERT_TRUE(Portal::Graphics::get_render_flow().initialize());
        flow_ready = true;

        Portal::Graphics::get_compute_press().shutdown();
        ASSERT_TRUE(Portal::Graphics::get_compute_press().initialize());
        compute_ready = true;

        native = make_window();
        ASSERT_NE(native, nullptr);
        ASSERT_TRUE(backend().register_window(native));
    }

    void TearDown() override
    {
        if (root)
            root->set_default_processor(nullptr);
        root.reset();
        FormaWindowApiTest::TearDown();
        if (compute_ready)
            Portal::Graphics::get_compute_press().shutdown();
        compute_ready = false;
        if (flow_ready)
            Portal::Graphics::get_render_flow().shutdown();
        flow_ready = false;
    }

    void present()
    {
        root->process_default();
        Buffers::PresentProcessor presenter;
        presenter.processing_function(root);
    }

    [[nodiscard]] std::array<uint8_t, 4> corner_pixel() const
    {
        auto* display = Registry::BackendRegistry::instance()
                            .get_service<Registry::Service::DisplayService>();
        EXPECT_NE(display, nullptr);
        if (!display)
            return {};
        uint32_t width = 0;
        uint32_t height = 0;
        display->get_swapchain_extent(native, width, height);
        EXPECT_GT(width, 8U);
        EXPECT_GT(height, 8U);
        std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4);
        if (pixels.empty())
            return {};
        const bool read = display->readback_swapchain_region(
            native, pixels.data(), 0, 0, width, height, pixels.size());
        EXPECT_TRUE(read);
        if (!read)
            return {};
        const size_t corner = (static_cast<size_t>(height - 4) * width + (width - 4)) * 4;
        return { pixels[corner], pixels[corner + 1], pixels[corner + 2], pixels[corner + 3] };
    }

    std::shared_ptr<Core::Window> native;
    std::shared_ptr<Buffers::RootGraphicsBuffer> root;
    bool flow_ready {};
    bool compute_ready {};
};

TEST_F(FormaCollapsiblePresentationTest, PressingALabelledHeaderRepaintsItsBackgroundColour)
{
    auto scripted = std::make_shared<ScriptedWindow>(400U, 300U);
    Forma::SurfaceConfig config;
    config.window = scripted;
    config.name = "collapsible-presentation";
    config.detach_on_close = false;
    auto surface = Forma::create_surface(std::move(config));

    Forma::LayoutCursor cursor;
    auto header = Forma::Collapsible {}
                      .initially_open(false)
                      .closed_color({ 0.1F, 0.1F, 0.1F })
                      .open_color({ 0.8F, 0.8F, 0.8F })
                      .label("section")
                      .place(Forma::create_buffer({ .target_window = native, .additional_textures = { { "text", nullptr } } }),
                          surface, cursor, -1.F, 1.F, 2.F);
    ASSERT_NE(header.buf, nullptr);

    root = std::make_shared<Buffers::RootGraphicsBuffer>();
    root->initialize();
    root->add_child_buffer(header.buf.buffer());

    present();
    const auto closed = corner_pixel();

    scripted->move_to_ndc({ 0.F, 0.F });
    scripted->press(IO::MouseButtons::Left);
    scripted->release(IO::MouseButtons::Left);
    ASSERT_TRUE(header.open->value);
    present();
    const auto opened = corner_pixel();

    EXPECT_GT(opened[0], closed[0] + 64U);

    scripted->press(IO::MouseButtons::Left);
    scripted->release(IO::MouseButtons::Left);
    ASSERT_FALSE(header.open->value);
    present();
    const auto closed_again = corner_pixel();

    EXPECT_LT(closed_again[0], opened[0] - 64U);
}

}

#endif
