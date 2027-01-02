#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Kinesis/Vision/OpticalFlow.hpp"
#include "MayaFlux/Yantra/Inference/InferenceRecords.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    namespace nn = Yantra::TensorKernels;
    using Kakshya::TensorDType;
    using Kakshya::TensorSpec;
    using Kinesis::Vision::TrackResult;
    using Yantra::InferenceExecutionContext;
    using Yantra::InferenceGraph;
    using Yantra::InferenceRecords;

    struct RecordedEvent {
        glm::vec3 place { 7.0F };
        int32_t label { -1 };
        double weight { 0.0 };
        std::array<glm::vec2, 2> corners {};
        std::vector<float> spectrum;
        uint32_t untouched { 42 };
    };

    struct RecordedRun {
        std::vector<glm::vec2> places;
        float level { 0.0F };
        std::shared_ptr<Kakshya::TensorContainer> plane;
    };

    std::vector<float> recorded_count(size_t count, float first = 0.0F)
    {
        std::vector<float> out(count);
        std::iota(out.begin(), out.end(), first);
        return out;
    }

    template <typename Fixture>
    class InferenceRecordsTest : public Fixture {
    protected:
        /** Gives out each input as it is. */
        void run(const std::vector<std::pair<std::vector<uint64_t>, std::vector<float>>>& given)
        {
            InferenceGraph graph;
            for (const auto& [shape, values] : given) {
                inputs.push_back(graph.input(TensorSpec::contiguous(TensorDType::of<float>(), shape)));
            }
            for (const auto input : inputs) {
                graph.output(graph.add(nn::Map {}, { input }));
            }
            context = std::make_unique<InferenceExecutionContext>(graph, Kakshya::TensorSet {});
            for (size_t i = 0; i < given.size(); ++i) {
                context->set(inputs[i], given[i].first, given[i].second);
            }
            context->record();
            outputs = context->graph().outputs();
        }

        void TearDown() override
        {
            context.reset();
            Fixture::TearDown();
        }

        std::unique_ptr<InferenceExecutionContext> context;
        std::vector<InferenceGraph::Value> inputs;
        std::vector<InferenceGraph::Value> outputs;
    };

    using RecordsHardwareOptions = ::testing::Types<GpuDispatchFixture<true>>;
    TYPED_TEST_SUITE(InferenceRecordsTest, RecordsHardwareOptions);

    TYPED_TEST(InferenceRecordsTest, EachRowFillsTheMembersOfAStructAndLeavesTheOthers)
    {
        this->run({ { { 1, 3, 3 }, recorded_count(9) }, { { 3 }, { 2.0F, 0.9999F, -4.0F } }, { { 3, 1 }, { 0.5F, 1.5F, 2.5F } }, { { 3, 2, 2 }, recorded_count(12) }, { { 3, 5 }, recorded_count(15) } });
        InferenceRecords<RecordedEvent> events;
        events.template fill<&RecordedEvent::place>(this->outputs[0])
            .template fill<&RecordedEvent::label>(this->outputs[1])
            .template fill<&RecordedEvent::weight>(this->outputs[2])
            .template fill<&RecordedEvent::corners>(this->outputs[3])
            .template fill<&RecordedEvent::spectrum>(this->outputs[4]);
        const auto got = events.rows(*this->context);
        ASSERT_EQ(got.size(), 3U);
        EXPECT_EQ(got[1].place, glm::vec3(3.0F, 4.0F, 5.0F));
        EXPECT_EQ(got[1].label, 1) << "a whole number the device gave as 0.9999";
        EXPECT_EQ(got[2].label, -4);
        EXPECT_EQ(got[2].weight, 2.5);
        EXPECT_EQ(got[2].corners[1], glm::vec2(10.0F, 11.0F));
        EXPECT_EQ(got[0].spectrum, recorded_count(5));
        EXPECT_EQ(got[2].spectrum, recorded_count(5, 10.0F));
        EXPECT_EQ(got[2].untouched, 42U);
    }

    TYPED_TEST(InferenceRecordsTest, ACountLeavesOutTheRoomBehindWhatIsThere)
    {
        for (const float count : { 2.0F, 0.0F, 9.0F }) {
            this->inputs.clear();
            this->run({ { { 4, 2 }, recorded_count(8) }, { { 4 }, { 0.0F, 1.0F, 0.0F, 3.0F } }, { { 1 }, { count } } });
            InferenceRecords<TrackResult> tracks;
            tracks.template fill<&TrackResult::position>(this->outputs[0]).template fill<&TrackResult::tracked>(this->outputs[1]).counted(this->outputs[2]);
            const auto got = tracks.rows(*this->context);
            ASSERT_EQ(got.size(), static_cast<size_t>(std::min(count, 4.0F)));
            if (got.size() > 1) {
                EXPECT_EQ(got[1].position, glm::vec2(2.0F, 3.0F));
                EXPECT_FALSE(got[0].tracked);
                EXPECT_TRUE(got[1].tracked);
            }
        }
    }

    TYPED_TEST(InferenceRecordsTest, OneStructHoldsEveryRowAndATensorThatOutlivesTheRun)
    {
        this->run({ { { 1, 3, 2 }, recorded_count(6) }, { { 1 }, { 0.25F } }, { { 2, 4, 4 }, recorded_count(32) } });
        InferenceRecords<RecordedRun> whole;
        whole.template fill<&RecordedRun::places>(this->outputs[0]).template fill<&RecordedRun::level>(this->outputs[1]).template fill<&RecordedRun::plane>(this->outputs[2]);
        const auto got = whole.one(*this->context);
        ASSERT_EQ(got.places.size(), 3U);
        EXPECT_EQ(got.places[2], glm::vec2(4.0F, 5.0F));
        EXPECT_EQ(got.level, 0.25F);
        ASSERT_NE(got.plane, nullptr);
        this->context->set(this->inputs[2], { 2, 4, 4 }, std::vector<float>(32, -1.0F));
        this->context->record();
        static_cast<void>(this->context->read(this->outputs[2]));
        const auto view = got.plane->view();
        ASSERT_TRUE(view);
        EXPECT_EQ(view->template as<float>()[31], 31.0F);
        EXPECT_THROW(static_cast<void>(whole.rows(*this->context)), std::invalid_argument) << "a tensor has no rows";
    }

    TYPED_TEST(InferenceRecordsTest, StructsFeedTheInputsTheyAreNamedFor)
    {
        InferenceGraph graph;
        const auto places = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 1, 0, 2 }));
        const auto ages = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 0 }));
        graph.output(graph.add(nn::Map { .scale = 2.0F }, { places }));
        graph.output(graph.add(nn::Map { .shift = 1.0F }, { ages }));
        this->context = std::make_unique<InferenceExecutionContext>(graph, Kakshya::TensorSet {});
        InferenceRecords<TrackResult> tracks;
        tracks.template feed<&TrackResult::position>(places).template feed<&TrackResult::age>(ages);
        tracks.template fill<&TrackResult::position>(graph.outputs()[0]).template fill<&TrackResult::age>(graph.outputs()[1]);
        for (const size_t count : { size_t { 3 }, size_t { 1 }, size_t { 40 } }) {
            std::vector<TrackResult> given(count);
            for (size_t i = 0; i < count; ++i) {
                given[i].position = glm::vec2(static_cast<float>(i), -static_cast<float>(i));
                given[i].age = static_cast<uint32_t>(10 * i);
            }
            tracks.set(*this->context, given);
            this->context->record();
            const auto got = tracks.rows(*this->context);
            ASSERT_EQ(got.size(), count);
            EXPECT_EQ(got.back().position, 2.0F * given.back().position);
            EXPECT_EQ(got.back().age, given.back().age + 1);
        }
        EXPECT_THROW(tracks.set(*this->context, {}), std::invalid_argument);
        InferenceRecords<TrackResult> wrong;
        wrong.template feed<&TrackResult::position>(graph.outputs()[0]);
        EXPECT_THROW(wrong.set(*this->context, std::vector<TrackResult>(1)), std::invalid_argument) << "not an input";
    }

    TYPED_TEST(InferenceRecordsTest, ValuesThatDoNotFitTheirMemberAreRefused)
    {
        this->run({ { { 2, 3 }, recorded_count(6) }, { { 4 }, recorded_count(4) }, { { 3 }, recorded_count(3) } });
        InferenceRecords<TrackResult> turned;
        turned.template fill<&TrackResult::position>(this->outputs[0]);
        EXPECT_THROW(static_cast<void>(turned.rows(*this->context)), std::invalid_argument) << "two rows of three are not places";
        InferenceRecords<TrackResult> uneven;
        uneven.template fill<&TrackResult::error>(this->outputs[1]).template fill<&TrackResult::age>(this->outputs[2]);
        EXPECT_THROW(static_cast<void>(uneven.rows(*this->context)), std::invalid_argument);
        InferenceRecords<TrackResult> lost;
        lost.template fill<&TrackResult::error>(InferenceGraph::Value { 99 });
        EXPECT_THROW(static_cast<void>(lost.rows(*this->context)), std::invalid_argument) << "not a value of the graph";
    }

    TYPED_TEST(InferenceRecordsTest, RowsGoOnAsRegionsPointsAnAssemblyAndRecords)
    {
        this->run({ { { 3, 2 }, { 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F } }, { { 3 }, { 4.0F, -2.0F, 9.6F } }, { { 3 }, { 7.0F, 3.0F, 9.0F } }, { { 3 }, { 0.5F, 0.25F, 0.125F } } });
        InferenceRecords<TrackResult> tracks;
        tracks.template fill<&TrackResult::position>(this->outputs[0])
            .template fill<&TrackResult::id>(this->outputs[1])
            .template fill<&TrackResult::age>(this->outputs[2])
            .template fill<&TrackResult::error>(this->outputs[3]);
        auto& context = *this->context;
        context.set(this->inputs[1], { 3 }, std::vector { 4.0F, 2.0F, 9.6F });
        context.record();

        const auto group = tracks.template regions<&TrackResult::id, &TrackResult::age>(context);
        ASSERT_EQ(group.regions.size(), 2U) << "10 to 9 ends before it begins";
        EXPECT_EQ(group.regions[0].start_coordinates, std::vector<uint64_t> { 4 });
        EXPECT_EQ(group.regions[0].end_coordinates, std::vector<uint64_t> { 7 });
        ASSERT_NE(group.regions[1].template get<TrackResult>(), nullptr);
        EXPECT_EQ(group.regions[1].template get<TrackResult>()->error, 0.25F);
        const auto places = tracks.template regions<&TrackResult::position>(context);
        EXPECT_EQ(places.regions[2].end_coordinates, (std::vector<uint64_t> { 5, 6 }));

        const auto points = tracks.template points<&TrackResult::position, &TrackResult::id>(context);
        ASSERT_EQ(points->vertices.size(), 3U);
        EXPECT_EQ(points->vertices[1].position, glm::vec3(3.0F, 4.0F, 0.0F));
        EXPECT_EQ(points->ids, (std::vector<uint64_t> { 4, 2, 10 }));
        EXPECT_TRUE(std::ranges::none_of(points->attributes, [](const auto& attribute) { return attribute.name == "position" || attribute.name == "id"; }));
        const auto error = std::ranges::find(points->attributes, "error", &Kakshya::SpatialAttribute::name);
        if constexpr (Reflect::Described<TrackResult>) {
            ASSERT_NE(error, points->attributes.end());
            EXPECT_EQ(std::get<std::vector<float>>(error->values), (std::vector { 0.5F, 0.25F, 0.125F }));
            EXPECT_EQ(tracks.array(context).size(), 3U);
        }

        const auto assembly = tracks.template assembly<&TrackResult::position>(context);
        ASSERT_NE(assembly->spatial(0), nullptr);
        EXPECT_EQ(assembly->spatial(0)->vertices.size(), 3U);
    }

    TEST(RecordsAsRegionsTest, NumbersBelowZeroBeginAtZeroAndNoStructsGiveNoRegions)
    {
        struct Span {
            float first;
            double last;
        };
        const std::vector<Span> spans { { -3.0F, 2.4 }, { 5.0F, 5.0 } };
        const auto group = Yantra::regions_of<&Span::first, &Span::last>(std::span<const Span>(spans));
        ASSERT_EQ(group.regions.size(), 2U);
        EXPECT_EQ(group.regions[0].start_coordinates.front(), 0U);
        EXPECT_EQ(group.regions[0].end_coordinates.front(), 2U);
        EXPECT_TRUE((Yantra::regions_of<&Span::first, &Span::last>(std::span<const Span> {}).regions.empty()));
    }

} // namespace
} // namespace MayaFlux::Test
