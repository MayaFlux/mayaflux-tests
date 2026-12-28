#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../buffers/network/network_buffer_fixture.hpp"
#include "../io/ffmpeg/ffmpeg_fixture.hpp"
#include "../kakshya/video_test_support.hpp"
#include "../support/frame_scheduler.hpp"
#include "../support/layer_draw_support.hpp"
#include "../support/log_capture.hpp"
#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/Container/VideoContainerBuffer.hpp"
#include "MayaFlux/Buffers/Textures/TextureArrayBuffer.hpp"
#include "MayaFlux/Core/GlobalStreamInfo.hpp"
#include "MayaFlux/IO/Camera/CameraSource.hpp"
#include "MayaFlux/IO/IOManager.hpp"
#include "MayaFlux/Kakshya/Processors/FrameAccessProcessor.hpp"
#include "MayaFlux/Kakshya/Source/CameraContainer.hpp"
#include "MayaFlux/Kakshya/Source/VideoFileContainer.hpp"
#include "MayaFlux/Kriya/BufferPipeline.hpp"
#include "MayaFlux/Kriya/Chimera.hpp"
#include "MayaFlux/Kriya/PipelineHelpers/PipelineGraphicsData.hpp"
#include "MayaFlux/Vruta/ChronUtils.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::ProcessingToken;
    using Buffers::TextureArrayBuffer;
    using Kakshya::ImageData;
    using Kriya::BufferOperation;
    using Kriya::BufferPipeline;
    using Kriya::Chimera;
    using Kriya::ChimeraBuilder;
    using Portal::Graphics::FilterMode;
    using Portal::Graphics::FitMode;
    using Portal::Graphics::RenderConfig;
    using Texel = std::array<uint8_t, 4>;

    constexpr Texel k_red { 255, 0, 0, 255 };
    constexpr Texel k_green { 0, 255, 0, 255 };
    constexpr Texel k_white { 255, 255, 255, 255 };

    /** A device that can draw into an image, and pipelines stepped a frame at a time. */
    class PipelineDrawTest : public NetworkBufferDeviceTest {
    protected:
        void SetUp() override
        {
            NetworkBufferDeviceTest::SetUp();
            if (IsSkipped()) {
                return;
            }
            LayerDraw::start_drawing(backend());
            target = LayerDraw::square_target();
            frames = std::make_unique<FrameScheduler>();
            manager = std::make_shared<Buffers::BufferManager>();
        }

        void TearDown() override
        {
            for (const auto& pipeline : pipelines) {
                pipeline->end();
            }
            pipelines.clear();
            manager.reset();
            frames.reset();
            target.reset();
            if (!IsSkipped()) {
                LayerDraw::stop_drawing();
            }
            NetworkBufferDeviceTest::TearDown();
        }

        void discard(const std::shared_ptr<Buffers::VKBuffer>& held) const
        {
            if (!held) {
                return;
            }
            if (const auto chain = held->get_processing_chain()) {
                if (const auto render = held->get_render_processor()) {
                    chain->remove_processor_anywhere(render, held);
                }
            }
            if (service && held->is_initialized()) {
                service->destroy_buffer(held);
            }
        }

        [[nodiscard]] RenderConfig into_target() const
        {
            RenderConfig config;
            config.target_images = { target };
            return config;
        }

        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::unique_ptr<FrameScheduler> frames;
        std::shared_ptr<Buffers::BufferManager> manager;
        std::vector<std::shared_ptr<BufferPipeline>> pipelines;
    };

    // =========================================================================
    // Chimera
    // =========================================================================

    class ChimeraRenderTest : public PipelineDrawTest {
    protected:
        void SetUp() override
        {
            PipelineDrawTest::SetUp();
            if (IsSkipped()) {
                return;
            }
            root = std::make_shared<Buffers::RootGraphicsBuffer>();
            root->initialize();
        }

        void TearDown() override
        {
            root.reset();
            for (const auto& array : arrays) {
                if (const auto weights = array->get_weights_buffer(); weights && weights->is_initialized()) {
                    service->destroy_buffer(weights);
                }
                discard(array);
            }
            arrays.clear();
            PipelineDrawTest::TearDown();
        }

        /** An array four texels wide and two high, which a draw stretches over the whole target. */
        std::shared_ptr<TextureArrayBuffer> make_array(uint32_t layers)
        {
            auto array = std::make_shared<TextureArrayBuffer>(VideoSupport::rgba8_spec(layers), FitMode::STRETCH);
            array->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
            root->add_child_buffer(array);
            arrays.push_back(array);
            return array;
        }

        ChimeraBuilder builder(const std::shared_ptr<TextureArrayBuffer>& array)
        {
            auto pipeline = BufferPipeline::create(frames->scheduler, manager);
            pipelines.push_back(pipeline);
            return { array, pipeline };
        }

        /** An image whose left half has one color and whose right half has another. */
        static ImageData halves(const Texel& left, const Texel& right, uint32_t width = VideoSupport::k_width, uint32_t height = VideoSupport::k_height)
        {
            std::vector<uint8_t> bytes;
            for (uint32_t y = 0; y < height; ++y) {
                for (uint32_t x = 0; x < width; ++x) {
                    const auto& texel = x < width / 2 ? left : right;
                    bytes.insert(bytes.end(), texel.begin(), texel.end());
                }
            }
            return *ImageData::from_bytes(width, height, 4, Kakshya::ImageFormat::RGBA8, bytes);
        }

        static ImageData solid(const Texel& color) { return halves(color, color); }

        std::vector<uint8_t> draw()
        {
            frames->tick(3);
            return LayerDraw::draw_cycle(root, target);
        }

        static void expect_texel(const std::vector<uint8_t>& pixels, uint32_t x, const Texel& expected)
        {
            const auto actual = LayerDraw::texel_at(pixels, x, LayerDraw::k_extent / 2);
            for (size_t c = 0; c < 3; ++c) {
                EXPECT_NEAR(actual[c], expected[c], 3) << "column " << x << " channel " << c;
            }
        }

        std::shared_ptr<Buffers::RootGraphicsBuffer> root;
        std::vector<std::shared_ptr<TextureArrayBuffer>> arrays;
    };

    TEST_F(ChimeraRenderTest, StartingSetsUpTheDrawThatWasAskedFor)
    {
        const auto drawn = make_array(1);
        const auto left_alone = make_array(1);
        auto asked = builder(drawn).layer().from(solid(k_red)).render(into_target());
        EXPECT_EQ(drawn->get_render_processor(), nullptr);

        const Chimera first = asked.start();
        const Chimera second = builder(left_alone).layer().from(solid(k_red)).start();

        ASSERT_NE(drawn->get_render_processor(), nullptr);
        EXPECT_EQ(drawn->get_render_config().target_images, into_target().target_images);
        EXPECT_EQ(left_alone->get_render_processor(), nullptr);
    }

    TEST_F(ChimeraRenderTest, AStillLayerIsWhatTheTargetShows)
    {
        const Chimera chimera = builder(make_array(1)).layer().from(halves(k_red, k_green)).render(into_target()).start();

        const auto pixels = draw();

        expect_texel(pixels, 8, k_red);
        expect_texel(pixels, LayerDraw::k_extent - 9, k_green);
    }

    TEST_F(ChimeraRenderTest, LevelsDecideWhichLayersAreSeenAndChangeWhileItRuns)
    {
        Chimera chimera = builder(make_array(2))
                              .layer()
                              .from(solid(k_red))
                              .level(0.0)
                              .layer()
                              .from(solid(k_green))
                              .render(into_target())
                              .start();
        expect_texel(draw(), 32, k_green);

        chimera.level(0, 1.0);
        expect_texel(draw(), 32, { 128, 128, 0, 255 });

        chimera.level(1, 0.0);
        expect_texel(draw(), 32, k_red);
    }

    TEST_F(ChimeraRenderTest, ReplacingALayerChangesTheNextDraw)
    {
        Chimera chimera = builder(make_array(1)).layer().from(solid(k_red)).render(into_target()).start();
        expect_texel(draw(), 32, k_red);

        chimera.set(0, solid(k_green));

        expect_texel(draw(), 32, k_green);
    }

    TEST_F(ChimeraRenderTest, AStoppedSetKeepsDrawingItsLastFrame)
    {
        Chimera chimera = builder(make_array(1)).layer().from(solid(k_green)).render(into_target()).start();
        expect_texel(draw(), 32, k_green);

        chimera.stop();
        chimera.set(0, solid(k_red));

        expect_texel(draw(), 32, k_green);
    }

    TEST_F(ChimeraRenderTest, TheDefaultSamplerReachesTheArray)
    {
        const auto beside_the_edge = [this](FilterMode filter) {
            auto config = into_target();
            config.default_sampler = Portal::Graphics::SamplerConfig { .mag_filter = filter, .min_filter = filter };
            const Chimera chimera = builder(make_array(1)).layer().from(halves(k_red, k_green)).render(config).start();
            const auto pixels = draw();
            arrays.back()->get_processing_chain()->remove_processor_anywhere(arrays.back()->get_render_processor(), arrays.back());
            root->remove_child_buffer(arrays.back());
            return LayerDraw::texel_at(pixels, (LayerDraw::k_extent / 2) - 1, LayerDraw::k_extent / 2);
        };

        const auto nearest = beside_the_edge(FilterMode::NEAREST);
        const auto linear = beside_the_edge(FilterMode::LINEAR);

        EXPECT_GT(nearest[0], 250);
        EXPECT_LT(nearest[1], 5);
        EXPECT_GT(linear[0], 60);
        EXPECT_GT(linear[1], 60);
    }

    TEST_F(ChimeraRenderTest, ALayersFitDecidesHowAnImageOfAnotherShapeLies)
    {
        Chimera chimera = builder(make_array(2))
                              .layer()
                              .from(halves(k_white, k_white, 2, 2))
                              .fit(FitMode::CONTAIN)
                              .layer()
                              .from(halves(k_white, k_white, 2, 2))
                              .level(0.0)
                              .render(into_target())
                              .start();

        const auto contained = draw();
        expect_texel(contained, 32, k_white);
        expect_texel(contained, 7, { 0, 0, 0, 0 });

        chimera.level(0, 0.0);
        chimera.level(1, 1.0);
        const auto stretched = draw();
        expect_texel(stretched, 32, k_white);
        expect_texel(stretched, 7, k_white);
    }

    TEST_F(ChimeraRenderTest, AnArrayOfOneLayerDrawsWithoutAValidationError)
    {
        LogCapture::install();
        LogCapture::clear();
        const Chimera chimera = builder(make_array(1)).layer().from(solid(k_red)).render(into_target()).start();

        expect_texel(draw(), 32, k_red);

        EXPECT_FALSE(LogCapture::contains("Validation layer"));
    }

    TEST_F(ChimeraRenderTest, AnImageLayerThatIsReplacedChangesTheNextDraw)
    {
        const auto image_of = [](const Texel& color) {
            const auto picture = solid(color);
            return LayerDraw::loom().create_2d(picture.width, picture.height, Portal::Graphics::ImageFormat::RGBA8, picture.data());
        };
        Chimera chimera = builder(make_array(2)).layer().from(image_of(k_red)).layer().level(0.0).render(into_target()).start();
        expect_texel(draw(), 32, k_red);

        chimera.set(0, image_of(k_green));

        expect_texel(draw(), 32, k_green);
    }

    TEST_F(ChimeraRenderTest, NothingNewAsksForNoRedraw)
    {
        const auto array = make_array(1);
        const Chimera chimera = builder(array).layer().from(solid(k_red)).render(into_target()).start();
        (void)draw();

        frames->tick(5);
        root->process_default();

        EXPECT_FALSE(array->take_content_dirty());
    }

    TEST_F(ChimeraRenderTest, AVideoDrawnIntoAnImageKeepsMoving)
    {
        const auto red = solid(k_red);
        const auto green = solid(k_green);
        const auto bytes_of = [](const ImageData& image) {
            const auto* first = static_cast<const uint8_t*>(image.data());
            return std::vector<uint8_t>(first, first + image.byte_size());
        };
        auto pixels = bytes_of(red);
        for (int i = 0; i < 9; ++i) {
            const auto next = bytes_of(green);
            pixels.insert(pixels.end(), next.begin(), next.end());
        }
        const auto video = std::make_shared<VideoSupport::VideoProbe>(
            VideoSupport::k_width, VideoSupport::k_height, Kakshya::ImageFormat::RGBA8, VideoSupport::k_fps);
        video->load<uint8_t>(pixels, 10);
        video->create_default_processor();
        std::dynamic_pointer_cast<Kakshya::FrameAccessProcessor>(video->get_default_processor())->set_global_fps(VideoSupport::k_fps);
        const auto shown = std::make_shared<Buffers::VideoContainerBuffer>(video);
        shown->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
        shown->setup_rendering(into_target());
        root->add_child_buffer(shown);

        std::vector<uint8_t> last;
        for (int i = 0; i < 5; ++i) {
            last = LayerDraw::draw_cycle(root, target);
        }

        expect_texel(last, 32, k_green);
        root->remove_child_buffer(shown);
        shown->set_default_processor(nullptr);
        discard(shown);
    }

    TEST_F(ChimeraRenderTest, EnsureRenderingSetsUpOnceAndRefusesWhatItCannotDraw)
    {
        const auto array = make_array(1);
        const auto other = LayerDraw::square_target();
        const auto plain = std::make_shared<Buffers::VKBuffer>(64, Buffers::VKBuffer::Usage::HOST_STORAGE, Kakshya::DataModality::UNKNOWN);

        EXPECT_TRUE(Kriya::detail::ensure_rendering(array, into_target()));
        const auto render = array->get_render_processor();
        ASSERT_NE(render, nullptr);
        {
            RenderConfig elsewhere;
            elsewhere.target_images = { other };
            EXPECT_TRUE(Kriya::detail::ensure_rendering(array, elsewhere));
            EXPECT_FALSE(Kriya::detail::ensure_rendering(nullptr, into_target()));
            EXPECT_FALSE(Kriya::detail::ensure_rendering(plain, into_target()));
        }

        EXPECT_EQ(array->get_render_processor(), render);
        EXPECT_EQ(array->get_render_config().target_images, into_target().target_images);
    }

    // =========================================================================
    // capture_to_stream
    // =========================================================================

    class CaptureToStreamTest : public PipelineDrawTest {
    protected:
        static constexpr uint64_t k_ring = 16;

        void SetUp() override
        {
            PipelineDrawTest::SetUp();
            if (IsSkipped()) {
                return;
            }
            stream_info.sample_rate = 48000;
            stream_info.buffer_size = 512;
            io = std::make_shared<IO::IOManager>(stream_info, 60, manager, frames->scheduler);
        }

        void TearDown() override
        {
            for (const auto& pipeline : pipelines) {
                pipeline->end();
            }
            pipelines.clear();
            if (io) {
                io->stop();
                io.reset();
            }
            for (const auto& held : hooked) {
                discard(held);
            }
            hooked.clear();
            PipelineDrawTest::TearDown();
        }

        /** A loaded video of numbered frames, each unlike the others. */
        static std::shared_ptr<VideoSupport::VideoProbe> numbered(uint64_t count)
        {
            auto video = VideoSupport::make_flat_rgba8(count);
            video->create_default_processor();
            std::dynamic_pointer_cast<Kakshya::FrameAccessProcessor>(video->get_default_processor())->set_global_fps(VideoSupport::k_fps);
            return video;
        }

        /** A camera holding one frame, as a device leaves it. */
        static std::shared_ptr<Kakshya::CameraContainer> camera_showing(uint64_t seed)
        {
            auto camera = std::make_shared<Kakshya::CameraContainer>(
                VideoSupport::k_width, VideoSupport::k_height, Kakshya::ImageFormat::RGBA8, VideoSupport::k_fps);
            camera->create_default_processor();
            const auto bytes = VideoSupport::frame_bytes(seed);
            std::memcpy(camera->mutable_frame_ptr(), bytes.data(), bytes.size());
            camera->mark_ready_for_processing(true);
            return camera;
        }

        std::shared_ptr<BufferPipeline> run(BufferOperation&& operation, uint32_t cycles, bool with_io = true)
        {
            auto pipeline = with_io
                ? BufferPipeline::create(frames->scheduler, manager, io)
                : BufferPipeline::create(frames->scheduler, manager);
            pipelines.push_back(pipeline);
            *pipeline >> std::move(operation);
            pipeline->execute_frame_rate();
            step(cycles);
            return pipeline;
        }

        void step(uint32_t cycles)
        {
            for (uint32_t i = 0; i < cycles; ++i) {
                frames->tick();
                manager->process_token(ProcessingToken::GRAPHICS_BACKEND, 1);
            }
        }

        template <typename Container>
        std::shared_ptr<Buffers::VideoContainerBuffer> buffer_of(const std::shared_ptr<Container>& container)
        {
            std::shared_ptr<Buffers::VideoContainerBuffer> found;
            if constexpr (std::is_same_v<Container, Kakshya::CameraContainer>) {
                found = io->get_camera_buffer(container);
            } else {
                found = io->get_video_buffer(container);
            }
            if (found && !std::ranges::contains(hooked, found)) {
                hooked.push_back(found);
            }
            return found;
        }

        /** Which numbered frame each stored one is, in the order they were stored. */
        static std::vector<uint64_t> stored(const Kakshya::DynamicVideoStream& stream, uint64_t count)
        {
            std::vector<uint64_t> numbers;
            for (uint64_t f = 0; f < stream.get_write_head(); ++f) {
                const auto pixels = VideoSupport::pixels_of(stream, f);
                uint64_t number = 0;
                while (number < count && pixels != VideoSupport::frame_bytes(number)) {
                    ++number;
                }
                numbers.push_back(number);
            }
            return numbers;
        }

        ScopedWorkingDir directory;
        Core::GlobalStreamInfo stream_info;
        std::shared_ptr<IO::IOManager> io;
        std::vector<std::shared_ptr<Buffers::VideoContainerBuffer>> hooked;
    };

    TEST_F(CaptureToStreamTest, ALoadedVideoArrivesInOrderInAStreamShapedLikeIt)
    {
        constexpr uint64_t count = 20;
        const auto video = numbered(count);
        auto operation = BufferOperation::capture_to_stream(io, video, k_ring);
        const auto stream = operation.get_graphics_stream();
        ASSERT_NE(stream, nullptr);
        EXPECT_EQ(stream->get_width(), VideoSupport::k_width);
        EXPECT_EQ(stream->get_height(), VideoSupport::k_height);
        EXPECT_EQ(stream->get_format(), Kakshya::ImageFormat::RGBA8);
        EXPECT_EQ(stream->get_ring_capacity(), k_ring);
        EXPECT_EQ(stream->get_write_head(), 0U);
        ASSERT_NE(buffer_of(std::static_pointer_cast<Kakshya::VideoStreamContainer>(video)), nullptr);

        run(std::move(operation), 12);

        const auto numbers = stored(*stream, count);
        ASSERT_GE(numbers.size(), 5U);
        EXPECT_TRUE(std::ranges::is_sorted(numbers));
        EXPECT_LT(numbers.back(), count);
        EXPECT_GT(numbers.back(), numbers.front());
    }

    TEST_F(CaptureToStreamTest, WithNoSizeGivenTheRingKeepsThreeSeconds)
    {
        const auto video = numbered(4);
        const auto operation = BufferOperation::capture_to_stream(io, video);
        (void)buffer_of(std::static_pointer_cast<Kakshya::VideoStreamContainer>(video));

        EXPECT_GE(operation.get_graphics_stream()->get_ring_capacity(), 3U * Vruta::s_registered_frame_rate);
    }

    TEST_F(CaptureToStreamTest, AContainerAlreadyHookedKeepsItsBuffer)
    {
        const std::shared_ptr<Kakshya::VideoStreamContainer> video = numbered(8);
        const auto before = io->hook_video_container_to_buffer(video);
        ASSERT_NE(before, nullptr);

        const auto first = BufferOperation::capture_to_stream(io, video, k_ring);
        const auto second = BufferOperation::capture_to_stream(io, video, k_ring);

        EXPECT_EQ(buffer_of(video), before);
        EXPECT_NE(first.get_graphics_stream(), second.get_graphics_stream());
    }

    TEST_F(CaptureToStreamTest, AnOpenCameraIsHookedAsACameraAndItsFrameIsStoredEachCycle)
    {
        const auto camera = camera_showing(7);
        auto operation = BufferOperation::capture_to_stream(io, camera, k_ring);
        const auto stream = operation.get_graphics_stream();
        const auto held = buffer_of(camera);
        ASSERT_NE(held, nullptr);
        EXPECT_EQ(io->get_video_buffer(camera), nullptr);

        run(std::move(operation), 8);
        ASSERT_GE(stream->get_write_head(), 3U);
        EXPECT_EQ(VideoSupport::pixels_of(*stream, stream->get_write_head() - 1), VideoSupport::frame_bytes(7));

        const auto next = VideoSupport::frame_bytes(9);
        std::memcpy(camera->mutable_frame_ptr(), next.data(), next.size());
        step(6);

        EXPECT_EQ(VideoSupport::pixels_of(*stream, stream->get_write_head() - 1), next);
        const auto again = BufferOperation::capture_to_stream(io, camera, k_ring);
        EXPECT_EQ(buffer_of(camera), held);
    }

    TEST_F(CaptureToStreamTest, AVideoFileIsLoadedAndItsFramesStored)
    {
        const auto clip = std::filesystem::absolute("clip.mp4").string();
        ASSERT_TRUE(FFmpegFixture::write_mpeg4_clip(clip, 64, 48, 30, 24.0));
        IO::VideoLoadConfig config;
        config.target_width = 64;
        config.target_height = 48;
        const auto reference = io->load_video(clip, config).first;
        ASSERT_NE(reference, nullptr);

        auto operation = BufferOperation::capture_to_stream(io, clip, config, k_ring);
        const auto stream = operation.get_graphics_stream();
        EXPECT_EQ(stream->get_width(), 64U);
        EXPECT_EQ(stream->get_height(), 48U);
        run(std::move(operation), 10);

        ASSERT_GE(stream->get_write_head(), 3U);
        const auto shown = VideoSupport::pixels_of(*stream, stream->get_write_head() - 1);
        const auto is_shown = [&](uint64_t f) { return VideoSupport::pixels_of(*reference, f) == shown; };
        EXPECT_TRUE(std::ranges::any_of(std::views::iota(uint64_t { 0 }, uint64_t { 12 }), is_shown));
    }

    TEST_F(CaptureToStreamTest, WhatCannotBeOpenedIsRefusedByEveryForm)
    {
        const std::shared_ptr<Kakshya::VideoStreamContainer> nothing;
        IO::CameraConfig nowhere;
        nowhere.device_name = std::filesystem::absolute("no_such_camera").string();

        EXPECT_THROW((void)BufferOperation::capture_to_stream(io, nothing), std::runtime_error);
        EXPECT_THROW((void)BufferOperation::capture_to_stream(io, nowhere), std::runtime_error);
        EXPECT_THROW((void)BufferOperation::capture_to_stream(io, std::filesystem::absolute("missing.mp4").string(), IO::VideoLoadConfig {}), std::runtime_error);
    }

    TEST_F(CaptureToStreamTest, LiveDrawsTheSourceAndDisplayDrawsTheStream)
    {
        const std::shared_ptr<Kakshya::VideoStreamContainer> video = numbered(20);
        auto operation = BufferOperation::capture_to_stream(io, video, k_ring, into_target(), into_target());
        const auto stream = operation.get_graphics_stream();
        const auto live = buffer_of(video);
        ASSERT_NE(live, nullptr);
        ASSERT_NE(live->get_render_processor(), nullptr);
        EXPECT_EQ(live->get_render_config().target_images, into_target().target_images);
        EXPECT_EQ(io->get_video_buffer(stream), nullptr);

        const auto pipeline = run(std::move(operation), 6);

        const auto display = buffer_of(std::static_pointer_cast<Kakshya::VideoStreamContainer>(stream));
        ASSERT_NE(display, nullptr);
        EXPECT_NE(display->get_render_processor(), nullptr);
        EXPECT_TRUE(pipeline->is_running());
        EXPECT_GE(stream->get_write_head(), 1U);
    }

    TEST_F(CaptureToStreamTest, WithoutADrawNeitherTheSourceNorTheStreamRenders)
    {
        const std::shared_ptr<Kakshya::VideoStreamContainer> video = numbered(20);
        auto operation = BufferOperation::capture_to_stream(io, video, k_ring);
        const auto stream = operation.get_graphics_stream();

        run(std::move(operation), 4);

        EXPECT_EQ(buffer_of(video)->get_render_processor(), nullptr);
        EXPECT_EQ(io->get_video_buffer(stream), nullptr);
    }

    TEST_F(CaptureToStreamTest, ADisplayNeedsAPipelineWithAnIOManager)
    {
        const std::shared_ptr<Kakshya::VideoStreamContainer> video = numbered(20);
        auto operation = BufferOperation::capture_to_stream(io, video, k_ring, std::nullopt, into_target());
        const auto stream = operation.get_graphics_stream();
        (void)buffer_of(video);

        EXPECT_THROW(run(std::move(operation), 4, false), std::invalid_argument);

        EXPECT_EQ(stream->get_write_head(), 0U);
    }

} // namespace
} // namespace MayaFlux::Test
