#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/NDData/VertexFormats.hpp"
#include "MayaFlux/Kinesis/Vision/VisionContext.hpp"
#include "MayaFlux/Kinesis/Vision/VisionInsight.hpp"
#include "MayaFlux/Portal/Graphics/GraphicsUtils.hpp"
#include "MayaFlux/Yantra/Analyzers/EnergyAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/VadAnalyzer.hpp"
#include "MayaFlux/Yantra/Extractors/VisionExtractor.hpp"
#include "MayaFlux/Yantra/ComputeMatrix.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationRegistry.hpp"
#include "MayaFlux/Yantra/Transformers/MathematicalTransformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace Yantra;
    using Records = std::shared_ptr<Kakshya::CompositeContainer>;
    using Assembly = std::shared_ptr<Kakshya::MeshAssemblyContainer>;
    using Tensor = std::shared_ptr<Kakshya::TensorContainer>;

    Records two_records()
    {
        Kakshya::CompositeLayout layout;
        layout.add_field<std::string>("label");
        layout.add_field<float>("score");
        layout.add_field<glm::vec2>("position");
        layout.add_field<uint32_t>("id");

        Kakshya::CompositeArray records(std::move(layout));
        Kakshya::CompositeInsertion insertion(records);
        const auto first = insertion.append();
        insertion.set_text(first, "label", "hand");
        insertion.set(first, "score", 0.5F);
        insertion.set(first, "position", glm::vec2(1.0F, 2.0F));
        insertion.set(first, "id", 7U);
        const auto second = insertion.append();
        insertion.set(second, "position", glm::vec2(3.0F, 4.0F));
        insertion.set(second, "id", 9U);
        return std::make_shared<Kakshya::CompositeContainer>(std::move(records));
    }

    Assembly points_and_triangle()
    {
        auto assembly = std::make_shared<Kakshya::MeshAssemblyContainer>();
        Kakshya::SpatialData dots;
        dots.topology = Portal::Graphics::PrimitiveTopology::POINT_LIST;
        dots.vertices = { { .position = { 1.0F, 2.0F, 3.0F }, .color = { 0.5F, 0.0F, 0.0F, 1.0F } } };
        const auto triangle = Kakshya::MeshData::from_positions(
            std::vector<glm::vec3> { { 0.0F, 0.0F, 0.0F }, { 1.0F, 0.0F, 0.0F }, { 0.0F, 1.0F, 0.0F } },
            std::vector<uint32_t> { 0, 1, 2 })
                                  .value();

        const auto points = assembly->add_source({ .geometry = dots, .name = "dots" });
        const auto surface = assembly->add_source({ .geometry = triangle, .name = "surface" });
        std::ignore = assembly->add_placement({ .name = "dots", .source = points });
        std::ignore = assembly->add_placement({ .name = "surface", .source = surface });
        return assembly;
    }

    MathematicalTransformerConfig doubled()
    {
        return { .operation = MathematicalOperation::GAIN, .gain_factor = 2.0 };
    }

    TEST(StructuredDatumTest, AMeshAssemblyIsDataAndAContainerDescribedByItsRows)
    {
        const auto assembly = points_and_triangle();

        const MeshAssemblyContainerIO held { assembly };
        ASSERT_EQ(held.dimensions.size(), 1U);
        EXPECT_EQ(held.dimensions[0].size, 2U);

        const Datum<Kakshya::Region> row { Kakshya::Region({ 1 }, { 1 }), assembly };
        EXPECT_EQ(row.get_container<Kakshya::MeshAssemblyContainer>(), assembly);
        EXPECT_TRUE(row.has_container());
        ASSERT_EQ(row.dimensions.size(), 1U);
        EXPECT_EQ(row.dimensions[0].size, 1U);
    }

    TEST(StructuredChannelsTest, RecordsReadAsTheirNumericFieldsInLayoutOrder)
    {
        CompositeContainerIO input { two_records() };

        auto [channels, info] = OperationHelper::extract_structured_double(input);

        ASSERT_EQ(channels.size(), 4U);
        EXPECT_EQ(std::vector<double>(channels[0].begin(), channels[0].end()), (std::vector<double> { 0.5, 0.0 }));
        EXPECT_EQ(std::vector<double>(channels[1].begin(), channels[1].end()), (std::vector<double> { 1.0, 3.0 }));
        EXPECT_EQ(std::vector<double>(channels[2].begin(), channels[2].end()), (std::vector<double> { 2.0, 4.0 }));
        EXPECT_EQ(std::vector<double>(channels[3].begin(), channels[3].end()), (std::vector<double> { 7.0, 9.0 }));
        EXPECT_NE(info.composite_source, nullptr);
    }

    TEST(StructuredChannelsTest, AnOperationOnRecordsChangesTheirFloatingFieldsAndKeepsTheRest)
    {
        const auto source = two_records();
        MathematicalTransformer<Records> gain { doubled() };

        const auto result = gain.apply_operation(CompositeContainerIO { source });

        ASSERT_NE(result.data, nullptr);
        EXPECT_NE(result.data, source);
        const auto& records = result.data->get_data();
        ASSERT_EQ(records.size(), 2U);
        EXPECT_EQ(records.at(0)->get<float>("score"), 1.0F);
        EXPECT_EQ(records.at(0)->get<glm::vec2>("position"), glm::vec2(2.0F, 4.0F));
        EXPECT_EQ(records.at(0)->get<uint32_t>("id"), 7U);
        EXPECT_EQ(records.at(0)->text("label"), "hand");
        EXPECT_FALSE(records.at(1)->has("score"));
        EXPECT_EQ(records.at(1)->get<glm::vec2>("position"), glm::vec2(6.0F, 8.0F));
        EXPECT_EQ(source->get_data().at(0)->get<float>("score"), 0.5F);
    }

    TEST(StructuredChannelsTest, AnOperationOnAnAssemblyMovesItsVerticesAndKeepsTheirOtherFields)
    {
        const auto source = points_and_triangle();
        MathematicalTransformer<Assembly> gain { doubled() };

        const auto result = gain.apply_operation(MeshAssemblyContainerIO { source });

        ASSERT_NE(result.data, nullptr);
        const auto* dots = result.data->spatial(0);
        ASSERT_NE(dots, nullptr);
        EXPECT_EQ(dots->vertices[0].position, glm::vec3(2.0F, 4.0F, 6.0F));
        EXPECT_EQ(dots->vertices[0].color, glm::vec4(0.5F, 0.0F, 0.0F, 1.0F));
        const auto channels = OperationHelper::extract_assembly_positions(result.data);
        ASSERT_EQ(channels.size(), 3U);
        ASSERT_EQ(channels[0].size(), 4U);
        EXPECT_EQ(channels[0][2], 2.0);
        EXPECT_EQ(channels[1][3], 2.0);
        EXPECT_EQ(source->spatial(0)->vertices[0].position, glm::vec3(1.0F, 2.0F, 3.0F));
    }

    TEST(StructuredRegistryTest, OneBindingTakesEveryDataAnOperationTakes)
    {
        const auto registry = make_default_registry();
        const auto bindings = registry.resolve(ComputationSignature(MathematicalOperation::GAIN), nullptr);
        ASSERT_EQ(bindings.size(), 1U);

        const std::any samples = DataIO { std::vector<Kakshya::DataVariant> { std::vector<double> { 1.0, 2.0 } } };
        const std::any tensor = TensorContainerIO { std::make_shared<Kakshya::TensorContainer>(
            *Kakshya::TensorData::from_values<float>(std::vector<float> { 1.0F, 2.0F })) };
        const std::any records = CompositeContainerIO { two_records() };
        const std::any assembly = MeshAssemblyContainerIO { points_and_triangle() };
        for (const auto* input : { &samples, &tensor, &records, &assembly }) {
            EXPECT_TRUE(bindings.front().matcher(*input, ExecutionContext {}));
        }
        EXPECT_FALSE(bindings.front().matcher(std::any(42), ExecutionContext {}));

        const auto entry = std::ranges::find(registry.entries(), std::type_index(typeid(MathematicalTransformer<>)),
            &OperationRegistry::Entry::type);
        ASSERT_NE(entry, registry.entries().end());
        ASSERT_EQ(entry->inputs.size(), 4U);
        EXPECT_EQ(entry->inputs.front(), entry->input);
    }

    TEST(StructuredRegistryTest, TheSettingsOfTheShownInstanceRunEveryForm)
    {
        const auto bindings = make_default_registry().resolve(ComputationSignature(MathematicalOperation::GAIN), nullptr);
        ASSERT_EQ(bindings.size(), 1U);
        const auto shown = std::any_cast<std::shared_ptr<MathematicalTransformer<>>>(bindings.front().instance);
        const std::any tensor = TensorContainerIO { std::make_shared<Kakshya::TensorContainer>(
            *Kakshya::TensorData::from_values<float>(std::vector<float> { 1.0F, 2.0F })) };

        for (const double factor : { 3.0, 5.0 }) {
            auto config = shown->config<MathematicalTransformerConfig>();
            config.gain_factor = factor;
            shown->set_config(config);

            const auto answer = bindings.front().executor(tensor, ExecutionContext {});
            const auto* scaled = std::any_cast<TensorContainerIO>(&answer);
            ASSERT_NE(scaled, nullptr);
            EXPECT_EQ(scaled->data->get_data().to_vector<double>(), (std::vector<double> { factor, 2.0 * factor }));
        }
    }

    TEST(ChainTakeTest, AMemberOfAResultRecordBecomesTheData)
    {
        DataIO input { std::vector<Kakshya::DataVariant> {} };
        input.facets.set(VadAnalysis { .config = {}, .probabilities = { 0.25F, 0.75F }, .chunk_positions = { { 0, 512 } }, .embeddings = {} });
        auto matrix = std::make_shared<ComputeMatrix>();
        auto chain = matrix->with(input);

        auto probabilities = chain.take(&VadAnalysis::probabilities);
        EXPECT_EQ(probabilities.get(), (std::vector<float> { 0.25F, 0.75F }));
        EXPECT_NE(probabilities.get_datum().facets.get<VadAnalysis>(), nullptr);

        const auto positions = chain.take(&VadAnalysis::chunk_positions);
        ASSERT_EQ(positions.get().size(), 1U);
        EXPECT_EQ(positions.get().at(0)->get<size_t>("first"), 0U);
        EXPECT_EQ(positions.get().at(0)->get<size_t>("second"), 512U);

        EXPECT_THROW((void)chain.take(&EnergyAnalysis::channels), std::runtime_error);
    }

    TEST(ChainTakeTest, AListOfStructsBecomesRecordsThatReadBackAsTheStructs)
    {
        ChannelEnergy channel;
        channel.energy_values = { 1.0, 2.0 };
        channel.mean_energy = 1.5;
        channel.classifications = { EnergyLevel::QUIET, EnergyLevel::LOUD };
        channel.level_counts = { 0, 1, 0, 1, 0 };
        channel.window_positions = { { 0, 4 }, { 4, 8 } };
        EnergyAnalysis analysis;
        analysis.channels = { channel };
        DataIO input { std::vector<Kakshya::DataVariant> {} };
        input.facets.set(analysis);

        const auto taken = std::make_shared<ComputeMatrix>()->with(input).take(&EnergyAnalysis::channels);

        ASSERT_EQ(taken.get().size(), 1U);
        ChannelEnergy back;
        std::string failed;
        ASSERT_TRUE(Kakshya::overlay_described(*taken.get().at(0), back, failed)) << failed;
        EXPECT_EQ(back.energy_values, channel.energy_values);
        EXPECT_EQ(back.mean_energy, 1.5);
        EXPECT_EQ(back.classifications, channel.classifications);
        EXPECT_EQ(back.level_counts, channel.level_counts);
        EXPECT_EQ(back.window_positions, channel.window_positions);
    }

    TEST(ChainTakeTest, OptionalsOnTheWayAreEnteredAndArraysAndTensorsBecomeComputeData)
    {
        using Kinesis::Vision::VisionAnalysis;
        VisionAnalysis vision;
        vision.measure_appearance.emplace();
        vision.measure_appearance->histogram[3] = 5;
        vision.embed.emplace();
        vision.embed->embedding = *Kakshya::TensorData::from_values<float>(std::vector<float> { 1.0F, 2.0F, 3.0F });
        DataIO input { std::vector<Kakshya::DataVariant> {} };
        input.facets.set(vision);
        auto chain = std::make_shared<ComputeMatrix>()->with(input);

        const auto histogram = chain.take(&VisionAnalysis::measure_appearance,
            &Kinesis::Vision::MeasureAppearanceAnalysis::histogram);
        ASSERT_EQ(histogram.get().size(), 256U);
        EXPECT_EQ(histogram.get()[3], 5U);

        const auto embedding = chain.take(&VisionAnalysis::embed, &Kinesis::Vision::EmbedAnalysis::embedding);
        const Tensor& tensor = embedding.get();
        ASSERT_NE(tensor, nullptr);
        EXPECT_EQ(tensor->get_total_elements(), 3U);

        EXPECT_THROW((void)chain.take(&VisionAnalysis::classify, &Kinesis::Vision::ClassifyAnalysis::top),
            std::runtime_error);
    }

    TEST(ChainTakeTest, WhatAnExtractionTookIsDataToo)
    {
        Kinesis::Vision::FieldSample first { .mean = { 1.0F, 2.0F, 3.0F, 4.0F }, .min_val = { 0.0F, 0.0F, 0.0F, 0.0F }, .max_val = { 2.0F, 3.0F, 4.0F, 5.0F } };
        Kinesis::Vision::FieldSample second { .mean = { 5.0F, 6.0F, 7.0F, 8.0F } };
        Yantra::VisionExtraction extraction;
        extraction.sample = first;
        extraction.samples = std::vector { first, second };
        extraction.points = std::vector<glm::vec4> { { 1.0F, 0.0F, 0.0F, 1.0F }, { 0.0F, 1.0F, 0.0F, 1.0F } };
        extraction.element = 3;
        DataIO input { std::vector<Kakshya::DataVariant> {} };
        input.facets.set(extraction);
        auto chain = std::make_shared<ComputeMatrix>()->with(input);
        std::string failed;

        const auto sample = chain.take(&Yantra::VisionExtraction::sample);
        ASSERT_EQ(sample.get().size(), 1U);
        Kinesis::Vision::FieldSample back;
        ASSERT_TRUE(Kakshya::overlay_described(*sample.get().at(0), back, failed)) << failed;
        EXPECT_EQ(back.mean, first.mean);
        EXPECT_EQ(back.max_val, first.max_val);

        const auto samples = chain.take(&Yantra::VisionExtraction::samples);
        ASSERT_EQ(samples.get().size(), 2U);
        ASSERT_TRUE(Kakshya::overlay_described(*samples.get().at(1), back, failed)) << failed;
        EXPECT_EQ(back.mean, second.mean);

        const auto points = chain.take(&Yantra::VisionExtraction::points);
        ASSERT_EQ(points.get().size(), 2U);
        EXPECT_EQ(points.get()[1], glm::vec4(0.0F, 1.0F, 0.0F, 1.0F));

        const auto element = chain.take(&Yantra::VisionExtraction::element);
        ASSERT_EQ(element.get().size(), 1U);
        const auto element_value = element.get().at(0)->template get<size_t>("value");
        ASSERT_TRUE(element_value.has_value());
        EXPECT_EQ(*element_value, 3U);

        Yantra::VisionExtraction nothing;
        DataIO empty { std::vector<Kakshya::DataVariant> {} };
        empty.facets.set(nothing);
        EXPECT_THROW((void)std::make_shared<ComputeMatrix>()->with(empty).take(&Yantra::VisionExtraction::samples), std::runtime_error);
    }

    TEST(ChainTakeTest, VisionSummariesAreRecordsWhoseBoxesAreDescribedToo)
    {
        using Kinesis::Vision::TrackObjectsAnalysis;
        using Kinesis::Vision::VisionAnalysis;
        VisionAnalysis vision;
        vision.track_objects = TrackObjectsAnalysis {
            .centroid = { 0.5F, 0.25F },
            .velocity = { 0.01F, -0.02F },
            .bounds = { .min = { 0.1F, 0.2F }, .max = { 0.1F + 0.3F, 0.2F + 0.4F } },
            .mean_speed_px = 2.0F,
            .mean_age = 3.0F,
            .max_age = 7,
            .tracked_count = 5,
            .lost_count = 1,
        };
        vision.measure_appearance.emplace();
        vision.measure_appearance->gradient.mean = { 1.0F, 2.0F, 3.0F, 4.0F };
        vision.measure_appearance->mean_brightness = 0.4F;
        DataIO input { std::vector<Kakshya::DataVariant> {} };
        input.facets.set(vision);
        auto chain = std::make_shared<ComputeMatrix>()->with(input);

        const auto tracks = chain.take(&VisionAnalysis::track_objects);
        ASSERT_EQ(tracks.get().size(), 1U);
        TrackObjectsAnalysis back;
        std::string failed;
        ASSERT_TRUE(Kakshya::overlay_described(*tracks.get().at(0), back, failed)) << failed;
        EXPECT_EQ(back.centroid, vision.track_objects->centroid);
        EXPECT_EQ(back.velocity, vision.track_objects->velocity);
        EXPECT_FLOAT_EQ(back.bounds.min.x, 0.1F);
        EXPECT_FLOAT_EQ(back.bounds.height(), 0.4F);
        EXPECT_EQ(back.max_age, 7U);
        EXPECT_EQ(back.tracked_count, 5U);

        const auto appearance = chain.take(&VisionAnalysis::measure_appearance);
        ASSERT_EQ(appearance.get().size(), 1U);
        Kinesis::Vision::MeasureAppearanceAnalysis measured;
        ASSERT_TRUE(Kakshya::overlay_described(*appearance.get().at(0), measured, failed)) << failed;
        EXPECT_EQ(measured.gradient.mean, glm::vec4(1.0F, 2.0F, 3.0F, 4.0F));
        EXPECT_FLOAT_EQ(measured.mean_brightness, 0.4F);

        EXPECT_THROW((void)chain.take(&VisionAnalysis::detect_features), std::runtime_error);
    }

} // namespace
} // namespace MayaFlux::Test
