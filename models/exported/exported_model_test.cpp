#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>
#include <fstream>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/IO/Tensor/ExportedProgram.hpp"
#include "MayaFlux/Yantra/Executors/InferenceExecutionContext.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    namespace fs = std::filesystem;

    using namespace GpuDispatch;
    using IO::ExportedProgramReader;
    using Yantra::InferenceExecutionContext;
    using Yantra::InferenceGraph;
    using Yantra::read_exported_model;

    const fs::path k_exported = "tests/models/exported";

    std::string exported_path(const std::string& name) { return (k_exported / (name + ".pt2")).string(); }

    std::string bytes_of(const fs::path& path)
    {
        std::ifstream file(path, std::ios::binary);
        return { std::istreambuf_iterator<char>(file), {} };
    }

    std::vector<float> floats_of(const std::string& name)
    {
        const auto raw = bytes_of(k_exported / name);
        std::vector<float> out(raw.size() / sizeof(float));
        std::memcpy(out.data(), raw.data(), out.size() * sizeof(float));
        return out;
    }

    void expect_same_numbers(const std::vector<float>& got, const std::vector<float>& want, float tolerance = 2.0e-6F)
    {
        ASSERT_FALSE(want.empty());
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < got.size(); ++i) {
            ASSERT_NEAR(got[i], want[i], tolerance * std::max(1.0F, std::abs(want[i]))) << "element " << i;
        }
    }

    /** A copy of a file with one text put in place of another as long. */
    class Altered {
    public:
        Altered(const std::string& name, const std::string& from, const std::string& to)
            : Altered(bytes_of(exported_path(name)))
        {
            const size_t at = m_bytes.find(from);
            EXPECT_NE(at, std::string::npos) << from;
            EXPECT_EQ(from.size(), to.size());
            m_bytes.replace(at, from.size(), to);
            write();
        }

        explicit Altered(std::string bytes)
            : m_bytes(std::move(bytes))
        {
            static std::atomic<int> made { 0 };
            m_path = fs::temp_directory_path() / std::format("mayaflux_exported_{}_{}.pt2", ::testing::UnitTest::GetInstance()->random_seed(), made++);
            write();
        }

        Altered(const Altered&) = delete;
        Altered& operator=(const Altered&) = delete;
        ~Altered()
        {
            std::error_code ignored;
            fs::remove(m_path, ignored);
        }

        [[nodiscard]] std::string path() const { return m_path.string(); }

    private:
        void write() const { std::ofstream(m_path, std::ios::binary) << m_bytes; }

        std::string m_bytes;
        fs::path m_path;
    };

    void expect_refused(const std::string& path, std::string_view reason)
    {
        const auto model = read_exported_model(path);
        ASSERT_FALSE(model);
        EXPECT_NE(model.error().find(reason), std::string::npos) << model.error();
    }

    template <typename Fixture>
    class ExportedModelGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(ExportedModelGpuTest, HardwareOptions);

#define MAYAFLUX_EXPORTED_GPU_TEST(Name)                                                                                                             \
    MAYAFLUX_TEST_WITH(TYPED_TEST, ExportedModelGpuTest, Name,                                                                                       \
        (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

    MAYAFLUX_EXPORTED_GPU_TEST(EveryModelGivesTheNumbersPyTorchGives)
    {
        for (const std::string name : { "detector", "holds_length", "encoder", "vit", "residual", "sequence", "shared", "planes",
                 "gpt", "mobile", "wave", "functions", "broadcast", "pads", "masks", "masked", "by_hand", "made_masks", "products", "tokens", "language", "views",
                 "last_state", "recurrent", "separate", "up_planes", "spreads", "listen", "spectra", "masks_spectrum",
                 "ends", "sizes", "letters", "trims", "axes", "places", "picks", "finds", "running", "turns", "plain_cells", "volumes",
                 "taken", "sorts", "planes_of_bins", "names", "roomier", "projected", "cubic", "projects", "lengths", "apart", "both_halves", "sampled", "stretches", "upward", "writes", "writes_apart", "some_of", "crowd", "clones",
                 "rounds", "judges", "shorthands", "pads_by_name", "windows", "distances", "tables", "turned", "frames", "one_number",
                 "writes_over_view", "writes_over_zeros", "through_views", "known_through_views", "may_share_unread", "pairs", "shade", "shades" }) {
            const auto model = read_exported_model(exported_path(name));
            ASSERT_TRUE(model) << model.error();
            InferenceExecutionContext context(*model);
            SCOPED_TRACE(name);
            ASSERT_NO_FATAL_FAILURE(expect_same_numbers(context.run(floats_of(name + ".in")), floats_of(name + ".out")));
        }
    }

    MAYAFLUX_EXPORTED_GPU_TEST(ALengthTheFileLeavesFreeMayBeAnother)
    {
        for (const std::string name : { "detector", "encoder", "sequence", "gpt", "wave", "functions", "pads", "masks", "by_hand", "made_masks", "language", "separate", "spreads", "listen", "masks_spectrum", "ends", "trims", "places", "picks", "finds", "running", "turns", "volumes", "taken", "sorts", "names", "stretches", "upward", "writes", "some_of", "crowd", "rounds", "judges", "shorthands", "frames", "through_views", "pairs", "shades" }) {
            const auto model = read_exported_model(exported_path(name));
            ASSERT_TRUE(model) << model.error();
            InferenceExecutionContext context(*model);
            SCOPED_TRACE(name);
            ASSERT_NO_FATAL_FAILURE(expect_same_numbers(context.run(floats_of(name + ".longer.in")), floats_of(name + ".longer.out")));
            ASSERT_NO_FATAL_FAILURE(expect_same_numbers(context.run(floats_of(name + ".in")), floats_of(name + ".out")));
        }
    }

    MAYAFLUX_EXPORTED_GPU_TEST(AnInputLongerThanTheModelsTableOfPositionsIsRefusedAndTheNextStillRuns)
    {
        const auto model = read_exported_model(exported_path("gpt"));
        ASSERT_TRUE(model) << model.error();
        InferenceExecutionContext context(*model);
        EXPECT_THROW(std::ignore = context.run(std::vector<float>(size_t { 81 } * 16, 0.5F)), std::invalid_argument);
        expect_same_numbers(context.run(floats_of("gpt.in")), floats_of("gpt.out"));
    }

    MAYAFLUX_EXPORTED_GPU_TEST(APartOfAResultIsTakenByNumbersAddedToTheGraphAtAnyLength)
    {
        auto model = read_exported_model(exported_path("encoder"));
        ASSERT_TRUE(model) << model.error();
        InferenceExecutionContext plain(*model);
        auto& graph = model->graph;
        const auto input = graph.inputs().front();
        const auto whole = graph.outputs().front();
        const auto first = graph.number();
        const auto count = graph.number();
        const auto part = graph.add(Yantra::TensorKernels::Slice { .axis = 1 }, { whole }, { first, count });
        graph.output(part);
        InferenceExecutionContext cut(*model);

        for (const std::string name : { "encoder.longer.in", "encoder.in" }) {
            SCOPED_TRACE(name);
            const auto in = floats_of(name);
            const auto all = plain.run(in);
            const auto shape = plain.spec(whole)->shape;
            ASSERT_EQ(shape.size(), 3U);
            ASSERT_GE(shape[1], 4U);
            const auto length = static_cast<uint32_t>(shape[1]);
            cut.set(input, plain.spec(input)->shape, in);
            for (const auto& [from, taken] : std::vector<std::pair<uint32_t, uint32_t>> { { 1, 2 }, { 2, 2 }, { 0, length }, { length - 1, 1 } }) {
                cut.set(first, from);
                cut.set(count, taken);
                cut.record();
                std::vector<float> want;
                for (uint64_t batch = 0; batch < shape[0]; ++batch) {
                    const auto start = all.begin() + static_cast<std::ptrdiff_t>((batch * length + from) * shape[2]);
                    want.insert(want.end(), start, start + static_cast<std::ptrdiff_t>(taken * shape[2]));
                }
                EXPECT_EQ(cut.read(part), want) << from << " and " << taken;
            }
        }
    }

    MAYAFLUX_EXPORTED_GPU_TEST(ResultsOfWhichThereAreAsManyAsTheValuesSayComeWithTheirCount)
    {
        const auto model = read_exported_model(exported_path("how_many"));
        ASSERT_TRUE(model) << model.error();
        InferenceExecutionContext context(*model);
        const auto& outputs = model->graph.outputs();
        ASSERT_EQ(outputs.size(), 4U) << "the places, what is there, and how many of each";
        for (const size_t rows : { size_t { 4 }, size_t { 61 }, size_t { 1 } }) {
            for (const float shift : { 0.0F, 9.0F, -9.0F }) {
                SCOPED_TRACE(std::format("{} rows, shifted {}", rows, shift));
                std::vector<float> in(rows * 6);
                std::vector<float> places;
                std::vector<float> values;
                for (size_t i = 0; i < in.size(); ++i) {
                    in[i] = static_cast<float>((i * 37) % 23) / 11.0F - 1.0F + shift;
                    if (in[i] > 0.5F) {
                        places.insert(places.end(), { static_cast<float>(i / 6), static_cast<float>(i % 6) });
                        values.push_back(in[i] * 2.0F);
                    }
                }
                const auto count = static_cast<float>(values.size());
                places.resize(2 * in.size(), 0.0F);
                values.resize(in.size(), 0.0F);
                context.set(model->graph.inputs().front(), { rows, 6 }, in);
                context.record();
                EXPECT_EQ(context.read(outputs[0]), places);
                EXPECT_EQ(context.read(outputs[1]), values);
                EXPECT_EQ(context.read(outputs[2]), std::vector { count });
                EXPECT_EQ(context.read(outputs[3]), std::vector { count });
            }
        }
    }

    MAYAFLUX_EXPORTED_GPU_TEST(AModelCutToItsExamplesLengthRefusesAnother)
    {
        const auto model = read_exported_model(exported_path("holds_length"));
        ASSERT_TRUE(model) << model.error();
        InferenceExecutionContext context(*model);
        EXPECT_THROW(std::ignore = context.run(floats_of("holds_length.longer.in")), std::invalid_argument);
    }

    MAYAFLUX_EXPORTED_GPU_TEST(StateStartsFreshAsInPyTorchUnlessItIsCarried)
    {
        const auto in = floats_of("detector.in");
        const auto fresh = read_exported_model(exported_path("detector"));
        ASSERT_TRUE(fresh) << fresh.error();
        InferenceExecutionContext every(*fresh);
        const auto first = every.run(in);
        EXPECT_EQ(every.run(in), first);

        const auto carried = read_exported_model(exported_path("detector"), InferenceGraph::StateUse::Carried);
        ASSERT_TRUE(carried) << carried.error();
        InferenceExecutionContext stream(*carried);
        EXPECT_EQ(stream.run(in), first);
        EXPECT_NE(stream.run(in), first);
        stream.reset_state();
        EXPECT_EQ(stream.run(in), first);
    }

    MAYAFLUX_EXPORTED_GPU_TEST(AnExportedModelTakesASignalInPartsOfAnySizeAsAStream)
    {
        auto model = read_exported_model(exported_path("detector"), InferenceGraph::StateUse::Carried);
        ASSERT_TRUE(model) << model.error();
        model->graph.stream(model->graph.inputs().front(), { .hop_size = 16, .after = 32, .max_results = 7 });
        InferenceExecutionContext stream(*model);
        const auto in = floats_of("detector.longer.in");
        const auto want = floats_of("detector.longer.out");

        for (const size_t part : { size_t { 1 }, size_t { 37 }, in.size() }) {
            SCOPED_TRACE(part);
            std::vector<float> got;
            for (size_t at = 0; at < in.size(); at += part) {
                for (size_t count = stream.advance(std::span(in).subspan(at, std::min(part, in.size() - at))); count > 0; count = stream.advance({})) {
                    stream.record();
                    const auto values = stream.read(model->graph.outputs().front());
                    got.insert(got.end(), values.begin(), values.end());
                }
            }
            ASSERT_NO_FATAL_FAILURE(expect_same_numbers(got, want));
            stream.reset_state();
        }
    }

    MAYAFLUX_EXPORTED_GPU_TEST(StateThatIsGivenAndGivenBackIsWhatPyTorchGivesOnEveryRun)
    {
        const auto model = read_exported_model(exported_path("stream"));
        ASSERT_TRUE(model) << model.error();
        const auto& graph = model->graph;
        ASSERT_EQ(graph.inputs().size(), 3U);
        ASSERT_EQ(graph.outputs().size(), 3U);
        const auto in = floats_of("stream.in");
        const std::span<const float> all(in);
        InferenceExecutionContext context(*model);
        context.set(graph.inputs()[0], { 1, 5, 4 }, all.first(20));
        context.set(graph.inputs()[1], { 2, 1, 6 }, all.subspan(20, 12));
        context.set(graph.inputs()[2], { 2, 1, 6 }, all.subspan(32, 12));
        for (int again = 0; again < 2; ++again) {
            context.record();
            std::vector<float> got;
            for (const auto output : graph.outputs()) {
                const auto part = context.read(output);
                got.insert(got.end(), part.begin(), part.end());
            }
            ASSERT_NO_FATAL_FAILURE(expect_same_numbers(got, floats_of("stream.out")));
        }
    }

    MAYAFLUX_EXPORTED_GPU_TEST(StateAModelHandsBackGoesOnByItselfAsWhenTheCallerPassesIt)
    {
        const auto model = read_exported_model(exported_path("stream"));
        ASSERT_TRUE(model) << model.error();
        const auto inputs = model->graph.inputs();
        const auto outputs = model->graph.outputs();
        auto carried = model->graph;
        carried.carry(inputs[1], outputs[1]);
        carried.carry(inputs[2], outputs[2]);
        InferenceExecutionContext by_hand(*model);
        InferenceExecutionContext by_itself(carried, model->weights);

        const auto in = floats_of("stream.in");
        std::vector<float> h(12, 0.0F);
        std::vector<float> c(12, 0.0F);
        for (int run = 0; run < 4; ++run) {
            std::vector<float> x(in.begin(), in.begin() + 20);
            std::ranges::for_each(x, [&](float& value) { value += static_cast<float>(run); });
            by_hand.set(inputs[0], { 1, 5, 4 }, x);
            by_hand.set(inputs[1], { 2, 1, 6 }, h);
            by_hand.set(inputs[2], { 2, 1, 6 }, c);
            by_hand.record();
            by_itself.set(inputs[0], { 1, 5, 4 }, x);
            by_itself.record();
            h = by_hand.read(outputs[1]);
            c = by_hand.read(outputs[2]);
            EXPECT_EQ(by_itself.read(outputs[0]), by_hand.read(outputs[0])) << run;
            EXPECT_EQ(by_itself.read(outputs[1]), h) << run;
        }
    }

    TEST(ExportedModelTest, StateThatCannotGoOnFromRunToRunIsNotCarried)
    {
        const auto both_ways = read_exported_model(exported_path("recurrent"), InferenceGraph::StateUse::Carried);
        ASSERT_FALSE(both_ways);
        EXPECT_NE(both_ways.error().find("reads its sequence backwards too"), std::string::npos) << both_ways.error();
        const auto own_start = read_exported_model(exported_path("stream"), InferenceGraph::StateUse::Carried);
        ASSERT_FALSE(own_start);
        EXPECT_NE(own_start.error().find("a state of its own"), std::string::npos) << own_start.error();
    }

    TEST(ExportedModelTest, ADeepModelMovesItsAxesOnlyOnTheWayInAndOut)
    {
        const auto model = read_exported_model(exported_path("encoder"));
        ASSERT_TRUE(model) << model.error();
        const auto moves = std::ranges::count_if(model->graph.steps(),
            [](const auto& step) { return std::holds_alternative<Yantra::TensorKernels::Permute>(step.layer); });
        EXPECT_LE(moves, 3);
    }

    TEST(ExportedModelTest, WhatAStepCanDoItselfTakesNoStepOfItsOwnUnlessAnotherReadsBetween)
    {
        namespace nn = Yantra::TensorKernels;
        const auto model = read_exported_model(exported_path("upward"));
        ASSERT_TRUE(model) << model.error();
        const auto count = [&]<typename Layer>(std::type_identity<Layer>) {
            return std::ranges::count_if(model->graph.steps(), [](const auto& step) { return std::holds_alternative<Layer>(step.layer); });
        };
        EXPECT_EQ(count(std::type_identity<nn::ConvTranspose> {}), 1) << "the plane with two strides alone";
        EXPECT_EQ(count(std::type_identity<nn::Linear> {}), 3);
        EXPECT_EQ(count(std::type_identity<nn::GroupedConv1d> {}), 3) << "after a value that is read twice, after GELU, and the norm of one that is given out too";
        EXPECT_EQ(count(std::type_identity<nn::Map> {}), 1) << "a row of scales and shifts with the function after it, as each ReLU and GELU folds into its layer";
        for (const auto& weight : model->graph.weights()) {
            if (const auto* needed = std::get_if<nn::TensorRequirement>(&weight.from)) {
                EXPECT_NE(model->weights.find(needed->name), nullptr) << needed->name;
            }
        }
    }

    TEST(ExportedModelTest, WhatDependsOnNoInputIsWorkedOutWhenTheFileIsRead)
    {
        const auto model = read_exported_model(exported_path("picks"));
        ASSERT_TRUE(model) << model.error();
        size_t largest = 0;
        std::set<uint32_t> fixed;
        for (const auto& step : model->graph.steps()) {
            largest += std::holds_alternative<Yantra::TensorKernels::Largest>(step.layer) ? 1 : 0;
            if (std::holds_alternative<Yantra::TensorKernels::Constant>(step.layer)) {
                fixed.insert(step.result.index);
                continue;
            }
            EXPECT_FALSE(std::ranges::all_of(step.from, [&](const auto value) { return fixed.contains(value.index); }))
                << "the step that gives value " << step.result.index << " does the same on every run";
        }
        EXPECT_EQ(largest, 5U) << "a result that nobody reads was made";
    }

    TEST(ExportedModelTest, AnyOrderOfAxesIsReachedByMovesOfFourRunsEach)
    {
        namespace nn = Yantra::TensorKernels;
        const auto model = read_exported_model(exported_path("turned"));
        ASSERT_TRUE(model) << model.error();
        size_t moves = 0;
        for (const auto& step : model->graph.steps()) {
            if (const auto* move = std::get_if<nn::Permute>(&step.layer)) {
                ++moves;
                EXPECT_LE(move->order.size(), nn::permute_max_axes);
            }
        }
        EXPECT_LE(moves, 6U) << "two for each of the three orders";
    }

    TEST(ExportedModelTest, ALengthTheFileNamesIsTheSameTextWhereverItIsTheSame)
    {
        ExportedProgramReader reader;
        ASSERT_TRUE(reader.open(exported_path("frames"))) << reader.get_last_error();
        const auto& program = reader.program();
        const auto& sound = program.shapes.at(program.inputs.front()).at(2);
        const auto& frames = program.shapes.at(program.outputs.front());
        EXPECT_TRUE(frames.at(1).free);
        EXPECT_FALSE(sound.expression.empty());
        EXPECT_NE(frames.at(1).expression, sound.expression);
        EXPECT_TRUE(frames.at(2).expression.empty());
        const auto counted = std::ranges::find(program.nodes, "arange.default", &IO::ExportedNode::target);
        ASSERT_NE(counted, program.nodes.end());
        EXPECT_EQ(program.shapes.at(counted->results.front()).at(0).expression, frames.at(1).expression);
    }

    TEST(ExportedModelTest, AStepThatCannotRunIsNoReasonToRefuseWhereNothingReadsIt)
    {
        ExportedProgramReader reader;
        ASSERT_TRUE(reader.open(exported_path("tables"))) << reader.get_last_error();
        auto program = reader.program();
        const auto random = std::ranges::find(program.nodes, "rand.default", &IO::ExportedNode::target);
        ASSERT_NE(random, program.nodes.end());
        const auto translate = [&] { return Yantra::translate_exported(program, [&](std::string_view name) { return reader.read(name); }); };
        EXPECT_TRUE(translate());

        random->target = "torch.ops.custom.writes.default";
        EXPECT_FALSE(translate()) << "what an operator of somebody else changes is not known";
        random->target = "rand.default";
        program.outputs.push_back(random->results.front());
        const auto read = translate();
        ASSERT_FALSE(read);
        EXPECT_NE(read.error().find("rand.default"), std::string::npos) << read.error();
    }

    TEST(ExportedModelTest, ATensorWithTwoNamesIsHeldOnce)
    {
        const auto model = read_exported_model(exported_path("shared"));
        ASSERT_TRUE(model) << model.error();
        EXPECT_EQ(model->weights.tensors.size(), 2U) << "the shared one and the one stored transposed";
        const auto dense = std::ranges::count_if(model->graph.steps(),
            [](const auto& step) { return std::holds_alternative<Yantra::TensorKernels::Linear>(step.layer); });
        EXPECT_EQ(dense, 3);
    }

    TEST(ExportedModelTest, EveryStepThatCannotRunIsNamedWithItsLineOfPython)
    {
        const auto model = read_exported_model(exported_path("unknown"));
        ASSERT_FALSE(model);
        EXPECT_NE(model.error().find("lgamma.default"), std::string::npos) << model.error();
        EXPECT_NE(model.error().find("digamma.default"), std::string::npos) << model.error();
        EXPECT_NE(model.error().find("return torch.lgamma(x) + torch.digamma(x + 1.0)"), std::string::npos) << model.error();
        EXPECT_NE(model.error().find("2 of the model's 4 steps"), std::string::npos) << model.error();
    }

    TEST(ExportedModelTest, WhatWouldGiveOtherNumbersIsRefused)
    {
        expect_refused(exported_path("training"), "call eval()");
        expect_refused(exported_path("may_share"), "may share its memory");
        expect_refused(exported_path("stretches_by_half"), "not by a whole factor");
        expect_refused(exported_path("how_many_more"), "depends on the values");
        const auto crowd = read_exported_model(exported_path("crowd"), InferenceGraph::StateUse::Carried);
        ASSERT_FALSE(crowd);
        EXPECT_NE(crowd.error().find("no state can be carried"), std::string::npos) << crowd.error();
    }

    TEST(ExportedModelTest, AnInputThatWouldBeRoundedIsRefused)
    {
        ExportedProgramReader reader;
        ASSERT_TRUE(reader.open(exported_path("shared")));
        auto program = reader.program();
        program.dtypes.at(program.inputs.front()) = Kakshya::TensorDType::of<double>();
        const auto model = Yantra::translate_exported(program, [&](std::string_view name) { return reader.read(name); });
        ASSERT_FALSE(model);
        EXPECT_NE(model.error().find("holds neither float32 nor whole numbers"), std::string::npos) << model.error();
    }

    TEST(ExportedModelTest, ATableThatAlsoScoresIsHeldOnce)
    {
        const auto model = read_exported_model(exported_path("language"));
        ASSERT_TRUE(model) << model.error();
        const auto tables = std::ranges::count_if(model->weights.tensors, [](const auto& tensor) { return tensor.spec().shape == std::vector<uint64_t> { 40, 16 }; });
        EXPECT_EQ(tables, 1);
    }

    TEST(ExportedModelTest, AnArgumentNobodyHandlesIsRefusedAndNotDropped)
    {
        const Altered altered("vit", R"("name": "stride")", R"("name": "strode")");
        expect_refused(altered.path(), "its argument strode is not supported");
    }

    TEST(ExportedModelTest, AnotherSchemaIsRefusedWithBothVersions)
    {
        const Altered altered("detector", R"("major": 8)", R"("major": 9)");
        expect_refused(altered.path(), "schema version 9 of PyTorch 2.16.0 is not the 8");
    }

    TEST(ExportedModelTest, AFileThatIsDamagedOrIsSomethingElseIsRefused)
    {
        const auto whole = bytes_of(exported_path("detector"));
        ASSERT_FALSE(whole.empty());
        for (const size_t kept : { size_t { 0 }, size_t { 1 }, size_t { 100 }, whole.size() / 2, whole.size() - 30 }) {
            const Altered altered(whole.substr(0, kept));
            EXPECT_FALSE(read_exported_model(altered.path())) << kept;
        }
        EXPECT_FALSE(read_exported_model((k_exported / "nowhere.pt2").string()));
        EXPECT_FALSE(read_exported_model((k_exported / "detector.in").string()));
        const Altered lost("detector", R"("path_name": "weight_0")", R"("path_name": "weight_x")");
        expect_refused(lost.path(), "are missing from the archive");
        const Altered pickled("detector", R"("use_pickle": false)", R"("use_pickle":  true)");
        expect_refused(pickled.path(), "is not in the file");
    }

    TEST(ExportedProgramReaderTest, StridedAndSharedTensorsReadAsPyTorchSeesThem)
    {
        ExportedProgramReader reader;
        ASSERT_TRUE(reader.open(exported_path("shared"))) << reader.get_last_error();
        const auto a = reader.read("a.weight");
        const auto b = reader.read("b.weight");
        const auto c = reader.read("c");
        ASSERT_TRUE(a && b && c);
        EXPECT_EQ(a->to_vector<float>(), b->to_vector<float>());
        EXPECT_EQ(c->spec().shape, (std::vector<uint64_t> { 4, 6 }));
        EXPECT_TRUE(c->spec().is_contiguous());
        EXPECT_FALSE(reader.read("nothing"));
    }

    TEST(ExportedProgramReaderTest, TheGraphSaysWhichExtentsAreFree)
    {
        ExportedProgramReader reader;
        ASSERT_TRUE(reader.open(exported_path("encoder"))) << reader.get_last_error();
        const auto& program = reader.program();
        ASSERT_EQ(program.inputs.size(), 1U);
        const auto& shape = program.shapes.at(program.inputs.front());
        ASSERT_EQ(shape.size(), 3U);
        EXPECT_FALSE(shape[0].free);
        EXPECT_TRUE(shape[1].free);
        EXPECT_EQ(shape[1].size, 9U);
        EXPECT_FALSE(program.holds_example);

        ASSERT_TRUE(reader.open(exported_path("detector")));
        EXPECT_TRUE(reader.program().holds_example);
    }

} // namespace
} // namespace MayaFlux::Test
