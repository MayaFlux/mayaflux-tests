#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include <fstream>
#include <random>

#include "../../support/vision_test_support.hpp"

#include "MayaFlux/Kakshya/Source/TextureContainer.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"
#include "MayaFlux/Yantra/Executors/DeviceData.hpp"
#include "MayaFlux/Yantra/Executors/PixelExchange.hpp"
#include "MayaFlux/Yantra/Inference/InferenceOperation.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::InferenceConfig;
    using Yantra::InferenceExecutionContext;
    using Yantra::InferenceGraph;
    using StreamShape = std::vector<uint64_t>;
    using StreamTensor = std::shared_ptr<Kakshya::TensorContainer>;

    /** A tensor of a reference, which can be cut along an axis. */
    struct Signal {
        StreamShape shape;
        std::vector<float> values;

        [[nodiscard]] Signal part(size_t axis, uint64_t first, uint64_t count) const
        {
            const auto times = [](auto begin, auto end) { return std::accumulate(begin, end, uint64_t { 1 }, std::multiplies {}); };
            const uint64_t outer = times(shape.begin(), shape.begin() + static_cast<long>(axis));
            const uint64_t inner = times(shape.begin() + static_cast<long>(axis) + 1, shape.end());
            Signal out { .shape = shape, .values = {} };
            out.shape[axis] = count;
            for (uint64_t lane = 0; lane < outer; ++lane) {
                const auto from = values.begin() + static_cast<long>((lane * shape[axis] + first) * inner);
                out.values.insert(out.values.end(), from, from + static_cast<long>(count * inner));
            }
            return out;
        }

        [[nodiscard]] StreamTensor tensor() const { return std::make_shared<Kakshya::TensorContainer>(*Kakshya::TensorData::from_values<float>(values, shape)); }
    };

    std::string stream_model(const std::string& name) { return "tests/models/streams/" + name + ".pt2"; }

    /** Every input and then the output of the whole signal. */
    std::vector<Signal> stream_reference(const std::string& name)
    {
        std::ifstream shapes("tests/models/streams/" + name + ".txt");
        std::ifstream values("tests/models/streams/" + name + ".ref", std::ios::binary);
        std::vector<Signal> out;
        for (std::string line; std::getline(shapes, line);) {
            std::istringstream words(line);
            std::string kind;
            words >> kind;
            auto& signal = out.emplace_back();
            signal.shape.assign(std::istream_iterator<uint64_t>(words), {});
            signal.values.resize(std::accumulate(signal.shape.begin(), signal.shape.end(), uint64_t { 1 }, std::multiplies {}));
            values.read(reinterpret_cast<char*>(signal.values.data()), static_cast<std::streamsize>(signal.values.size() * sizeof(float)));
            EXPECT_TRUE(values.good()) << name;
        }
        return out;
    }

    void expect_signal(const std::vector<float>& got, const std::vector<float>& want)
    {
        ASSERT_FALSE(want.empty());
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < want.size(); ++i) {
            ASSERT_NEAR(got[i], want[i], 3.0e-6F * std::max(1.0F, std::abs(want[i]))) << "element " << i;
        }
    }

    /** How a part is given. */
    enum class Given { Span,
        Host,
        Device };

    class ModelStreamsGpuTest : public Vision::VisionGpuFixture {
    protected:
        /** Records and reads every result there is, which follow each other along axis of the output. */
        static void take_results(InferenceExecutionContext& context, size_t count, std::vector<Signal>& into)
        {
            for (; count > 0; count = context.advance(std::span<const float> {})) {
                context.record();
                const auto out = context.graph().outputs().front();
                auto values = context.read(out);
                into.push_back({ .shape = context.spec(out)->shape, .values = std::move(values) });
            }
        }

        /** Parts of results as one tensor along an axis. */
        static std::vector<float> joined_results(const std::vector<Signal>& parts, size_t axis)
        {
            std::vector<float> out;
            const auto lanes = std::accumulate(parts.front().shape.begin(), parts.front().shape.begin() + static_cast<long>(axis), uint64_t { 1 }, std::multiplies {});
            for (uint64_t lane = 0; lane < lanes; ++lane) {
                for (const auto& part : parts) {
                    const auto each = static_cast<long>(part.values.size() / lanes);
                    out.insert(out.end(), part.values.begin() + static_cast<long>(lane) * each, part.values.begin() + static_cast<long>(lane + 1) * each);
                }
            }
            return out;
        }
    };

    TEST_F(ModelStreamsGpuTest, SeveralSensorsInPartsOfAnySizeGiveWhatTheWholeSignalDoes)
    {
        for (const auto& [name, axis, ends] : { std::tuple { "sensors", size_t { 1 }, false }, std::tuple { "smooth", size_t { 2 }, true } }) {
            auto model = Yantra::read_exported_model(stream_model(name), ends ? InferenceGraph::StateUse::Fresh : InferenceGraph::StateUse::Carried);
            ASSERT_TRUE(model) << model.error();
            const auto reference = stream_reference(name);
            const auto input = model->graph.inputs().front();
            model->graph.stream(input);
            EXPECT_EQ(model->graph.streamed()->settings.axis, 2U);
            InferenceExecutionContext context(*model);
            std::mt19937 random(5);
            for (const Given given : { Given::Span, Given::Host, Given::Device, Given::Span }) {
                SCOPED_TRACE(std::format("{} given as {}", name, static_cast<int>(given)));
                const Signal& signal = reference.front();
                std::vector<Signal> results;
                for (uint64_t at = 0; at < signal.shape[2];) {
                    const uint64_t count = std::min<uint64_t>(1 + random() % 23, signal.shape[2] - at);
                    const Signal part = signal.part(2, at, count);
                    at += count;
                    const bool last = ends && at == signal.shape[2];
                    const size_t ready = given == Given::Span ? context.advance(part.values, last)
                                                              : context.advance(given == Given::Host ? part.tensor() : Yantra::device_tensor(part.tensor()), last);
                    ASSERT_NO_FATAL_FAILURE(take_results(context, ready, results));
                }
                ASSERT_FALSE(results.empty());
                ASSERT_NO_FATAL_FAILURE(expect_signal(joined_results(results, axis), reference.back().values));
                context.reset_state();
            }
        }
    }

    TEST_F(ModelStreamsGpuTest, SoundAndPicturesAtTheirOwnPaceGiveAResultOnceBothAreThere)
    {
        auto model = Yantra::read_exported_model(stream_model("hears_and_sees"));
        ASSERT_TRUE(model) << model.error();
        const auto reference = stream_reference("hears_and_sees");
        const auto sound = model->graph.inputs()[0];
        const auto pictures = model->graph.inputs()[1];
        auto refused = model->graph;
        const std::array twice { InferenceGraph::StreamedInput::Along { sound, { .hop_size = 8, .after = 12 } }, InferenceGraph::StreamedInput::Along { sound, { .hop_size = 8, .after = 12 } } };
        EXPECT_THROW(refused.stream(twice), std::invalid_argument);
        const std::array along { InferenceGraph::StreamedInput::Along { sound, { .hop_size = 8, .after = 12 } }, InferenceGraph::StreamedInput::Along { pictures, { .hop_size = 1, .after = 2 } } };
        model->graph.stream(along);
        InferenceExecutionContext context(*model);
        EXPECT_THROW(context.set(pictures, reference[1].shape, reference[1].values), std::invalid_argument);

        std::mt19937 random(9);
        for (const bool on_device : { false, true }) {
            std::vector<Signal> results;
            uint64_t heard = 0;
            uint64_t seen = 0;
            uint64_t given = 0;
            while (heard < reference[0].shape[2] || seen < reference[1].shape[2]) {
                const uint64_t samples = std::min<uint64_t>(random() % 40, reference[0].shape[2] - heard);
                const uint64_t frames = std::min<uint64_t>(random() % 4, reference[1].shape[2] - seen);
                if (samples > 0) {
                    context.append(sound, reference[0].part(2, heard, samples).values);
                }
                if (frames > 0) {
                    const auto part = reference[1].part(2, seen, frames);
                    if (on_device) {
                        context.append(pictures, Yantra::device_tensor(part.tensor()));
                    } else {
                        context.append(pictures, part.values);
                    }
                }
                heard += samples;
                seen += frames;
                const size_t ready = context.advance(std::span<const float> {});
                const uint64_t whole = std::min(heard >= 12 ? (heard - 12) / 8 + 1 : 0, seen >= 2 ? seen - 1 : 0);
                EXPECT_EQ(ready, whole - given) << heard << " samples and " << seen << " pictures";
                given = whole;
                ASSERT_NO_FATAL_FAILURE(take_results(context, ready, results));
            }
            ASSERT_NO_FATAL_FAILURE(expect_signal(joined_results(results, 1), reference.back().values));
            context.reset_state();
        }
        EXPECT_THROW(context.append(pictures, std::vector<float>(7)), std::invalid_argument) << "no whole picture";
        EXPECT_THROW(context.append(pictures, reference[0].tensor()), std::invalid_argument) << "sound";
    }

    /** Frames of noise, each another. */
    std::vector<std::shared_ptr<Core::VKImage>> stream_frames(size_t count, uint32_t size)
    {
        std::vector<std::shared_ptr<Core::VKImage>> out;
        std::mt19937 random(3);
        for (size_t i = 0; i < count; ++i) {
            std::vector<uint8_t> pixels(size_t { size } * size * 4);
            std::ranges::generate(pixels, [&] { return static_cast<uint8_t>(random() % 256); });
            out.push_back(Portal::Graphics::TextureLoom::instance().create_2d(size, size, Portal::Graphics::ImageFormat::RGBA8, pixels.data()));
        }
        return out;
    }

    TEST_F(ModelStreamsGpuTest, AModelOfSeveralPicturesIsGivenOneAtATimeAsAnOperation)
    {
        const std::string path = "tests/models/architectures/videomae.pt2";
        const auto frames = stream_frames(9, 32);
        Yantra::PixelExchange pixels;
        std::vector<std::vector<float>> planes;
        std::vector<StreamTensor> held;
        for (const auto& frame : frames) {
            held.push_back(pixels.tensor(frame, { .width = 32, .height = 32 }));
            planes.push_back(*held.back()->get_data().to_vector<float>());
        }
        InferenceExecutionContext whole(*Yantra::read_exported_model(path));
        const auto looks_at = [&](size_t first) {
            std::vector<float> clip;
            for (size_t i = first; i < first + 4; ++i) {
                clip.insert(clip.end(), planes[i].begin(), planes[i].end());
            }
            return whole.run(clip);
        };

        InferenceConfig config { .model_path = path };
        Yantra::ContainerInferenceOperation unsaid(config);
        config.stream = InferenceGraph::Stream { .hop_size = 2, .after = 4 };
        unsaid.set_config(config);
        const auto frame_of = [&](size_t i) { return Yantra::ContainerIO(Kakshya::TextureContainer::holding(frames[i])); };
        EXPECT_THROW(std::ignore = unsaid.apply_operation(frame_of(0)), std::runtime_error) << "which axis the pictures follow each other along";

        config.stream->axis = 1;
        Yantra::ContainerInferenceOperation watch(config);
        for (int again = 0; again < 2; ++again) {
            uint64_t answers = 0;
            for (size_t i = 0; i < frames.size(); ++i) {
                SCOPED_TRACE(std::format("frame {}, time {}", i, again));
                ASSERT_TRUE(watch.submit(frame_of(i)));
                const bool completes = i >= 3 && (i - 3) % 2 == 0;
                auto answer = watch.collect();
                for (int attempt = 0; completes && attempt < 5000 && !answer; ++attempt) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    answer = watch.collect();
                }
                ASSERT_EQ(answer.has_value(), completes);
                if (!answer) {
                    EXPECT_TRUE(watch.ready());
                    continue;
                }
                const auto* which = answer->facets.get<Yantra::StreamedResults>();
                ASSERT_NE(which, nullptr);
                EXPECT_EQ(which->first, answers++);
                EXPECT_EQ(which->count, 1U);
                ASSERT_NO_FATAL_FAILURE(expect_signal(*answer->data->get_data().to_vector<float>(), looks_at(i - 3)));
            }
            EXPECT_EQ(answers, 3U);
            watch.reset_state();
        }
    }

    /** The pictures that go with a part of sound. */
    struct SeenBeside {
        StreamTensor pictures;
    };

    TEST_F(ModelStreamsGpuTest, AnOperationTakesSoundAndThePicturesBesideItAsTwoStreams)
    {
        const auto reference = stream_reference("hears_and_sees");
        InferenceConfig config { .model_path = stream_model("hears_and_sees") };
        config.stream = InferenceGraph::Stream { .hop_size = 8, .after = 12 };
        Yantra::DataInferenceOperation model(config);
        model.feed(1, &SeenBeside::pictures);
        model.stream(1, { .hop_size = 1, .after = 2 });
        std::vector<Signal> results;
        for (uint64_t at = 0; at < 26; ++at) {
            const uint64_t first = std::min<uint64_t>(at * 8, 204);
            Yantra::DataIO heard(std::vector<Kakshya::DataVariant> { reference[0].part(2, first, std::min<uint64_t>(8, 204 - first)).values });
            heard.facets.set(SeenBeside { .pictures = reference[1].part(2, at, 1).tensor() });
            if (const auto answer = model.apply_operation(heard).data) {
                results.push_back({ .shape = answer->spec().shape, .values = *answer->get_data().to_vector<float>() });
            }
        }
        ASSERT_FALSE(results.empty());
        ASSERT_NO_FATAL_FAILURE(expect_signal(joined_results(results, 1), reference.back().values));
    }

} // namespace
} // namespace MayaFlux::Test
