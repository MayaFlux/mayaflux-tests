#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/NDData/SpatialAccess.hpp"
#include "MayaFlux/Kakshya/NDData/VertexFormats.hpp"
#include "MayaFlux/Portal/Graphics/GraphicsUtils.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::SpatialAttribute;
    using Kakshya::SpatialData;
    using Kakshya::SpatialScope;
    using Kakshya::Vertex;
    using Kakshya::VertexAccessConfig;
    using Portal::Graphics::PrimitiveTopology;

    VertexAccessConfig distinct_defaults()
    {
        return VertexAccessConfig {
            .default_color = { 0.1F, 0.2F, 0.3F, 0.4F },
            .default_size = 7.0F,
            .default_thickness = 2.0F,
            .default_uv = { 0.25F, 0.75F },
            .default_normal = { 0.0F, 1.0F, 0.0F },
            .default_tangent = { 0.0F, 0.0F, 1.0F },
        };
    }

    SpatialData points(size_t count)
    {
        SpatialData frame;
        frame.topology = PrimitiveTopology::POINT_LIST;
        for (size_t i = 0; i < count; ++i) {
            const auto f = static_cast<float>(i);
            frame.vertices.push_back({ .position = { f, f * 0.5F, -f } });
        }
        return frame;
    }

    SpatialData strips(const std::vector<int32_t>& counts)
    {
        SpatialData frame;
        frame.topology = PrimitiveTopology::LINE_STRIP;
        frame.vertex_counts_per_curve = counts;
        const auto total = std::accumulate(counts.begin(), counts.end(), 0);
        for (int i = 0; i < total; ++i) {
            frame.vertices.push_back({ .position = { static_cast<float>(i), 0.0F, 0.0F } });
        }
        return frame;
    }

    template <typename T>
    SpatialAttribute attribute(std::string name, SpatialScope scope, std::vector<T> values)
    {
        return SpatialAttribute { .name = std::move(name), .scope = scope, .values = Kakshya::DataVariant { std::move(values) } };
    }

    std::vector<Vertex> records_of(const Kakshya::VertexAccess& access)
    {
        std::vector<Vertex> records(access.byte_count / sizeof(Vertex));
        std::memcpy(records.data(), access.data_ptr, access.byte_count);
        return records;
    }

    TEST(SpatialAccessTest, AFrameOfPositionsOnlyGivesWholeVerticesWithEveryOtherColumnFromTheConfig)
    {
        const auto config = distinct_defaults();
        const auto frame = points(3);

        const auto access = Kakshya::as_spatial_vertex_access(frame, config);

        ASSERT_TRUE(access.has_value());
        EXPECT_EQ(access->layout.vertex_count, 3U);
        const auto records = records_of(*access);
        ASSERT_EQ(records.size(), 3U);
        for (size_t i = 0; i < records.size(); ++i) {
            EXPECT_EQ(records[i].position, frame.vertices[i].position);
            EXPECT_EQ(records[i].color, config.default_color);
            EXPECT_EQ(records[i].scalar, config.default_size);
            EXPECT_EQ(records[i].uv, config.default_uv);
            EXPECT_EQ(records[i].normal, config.default_normal);
            EXPECT_EQ(records[i].tangent, glm::vec4(config.default_tangent, 1.0F));
        }
    }

    TEST(SpatialAccessTest, EveryNamedColumnLandsInItsOwnSlotOfEveryVertex)
    {
        auto frame = points(2);
        frame.attributes.push_back(attribute<glm::vec4>("color", SpatialScope::Varying, { { 1, 0, 0, 1 }, { 0, 1, 0, 1 } }));
        frame.attributes.push_back(attribute<float>("scalar", SpatialScope::Varying, { 5.0F, 6.0F }));
        frame.attributes.push_back(attribute<glm::vec2>("uv", SpatialScope::Varying, { { 0.1F, 0.2F }, { 0.3F, 0.4F } }));
        frame.attributes.push_back(attribute<glm::vec3>("normal", SpatialScope::Varying, { { 1, 0, 0 }, { 0, 0, 1 } }));
        frame.attributes.push_back(attribute<glm::vec4>("tangent", SpatialScope::Varying, { { 0, 1, 0, -1 }, { 1, 0, 0, 1 } }));

        const auto access = Kakshya::as_spatial_vertex_access(frame, distinct_defaults());

        ASSERT_TRUE(access.has_value());
        const auto records = records_of(*access);
        ASSERT_EQ(records.size(), 2U);
        EXPECT_EQ(records[0].color, glm::vec4(1, 0, 0, 1));
        EXPECT_EQ(records[1].color, glm::vec4(0, 1, 0, 1));
        EXPECT_EQ(records[0].scalar, 5.0F);
        EXPECT_EQ(records[1].scalar, 6.0F);
        EXPECT_EQ(records[0].uv, glm::vec2(0.1F, 0.2F));
        EXPECT_EQ(records[1].uv, glm::vec2(0.3F, 0.4F));
        EXPECT_EQ(records[0].normal, glm::vec3(1, 0, 0));
        EXPECT_EQ(records[1].normal, glm::vec3(0, 0, 1));
        EXPECT_EQ(records[0].tangent, glm::vec4(0, 1, 0, -1));
        EXPECT_EQ(records[1].tangent, glm::vec4(1, 0, 0, 1));
    }

    TEST(SpatialAccessTest, AGroupAttributeReachesEveryVertexAndItsAbsenceGivesTheConfigsGroup)
    {
        auto config = distinct_defaults();
        config.default_group = 11;
        auto frame = points(2);

        const auto bare = Kakshya::as_spatial_vertex_access(frame, config);
        ASSERT_TRUE(bare.has_value());
        EXPECT_EQ(records_of(*bare)[1].group, 11U);

        frame.attributes.push_back(attribute<uint32_t>("group", SpatialScope::Varying, { 2U, 4000000000U }));
        const auto grouped = Kakshya::as_spatial_vertex_access(frame, config);

        ASSERT_TRUE(grouped.has_value());
        const auto records = records_of(*grouped);
        EXPECT_EQ(records[0].group, 2U);
        EXPECT_EQ(records[1].group, 4000000000U);
        EXPECT_EQ(records[0].tangent, glm::vec4(config.default_tangent, 1.0F));
    }

    TEST(SpatialAccessTest, ThreeComponentColourAndTangentCompleteToFour)
    {
        auto frame = points(1);
        frame.attributes.push_back(attribute<glm::vec3>("color", SpatialScope::Varying, { { 0.2F, 0.4F, 0.6F } }));
        frame.attributes.push_back(attribute<glm::vec3>("tangent", SpatialScope::Varying, { { 0.0F, 1.0F, 0.0F } }));

        const auto access = Kakshya::as_spatial_vertex_access(frame);

        ASSERT_TRUE(access.has_value());
        const auto records = records_of(*access);
        EXPECT_EQ(records[0].color, glm::vec4(0.2F, 0.4F, 0.6F, 1.0F));
        EXPECT_EQ(records[0].tangent, glm::vec4(0.0F, 1.0F, 0.0F, 1.0F));
    }

    TEST(SpatialAccessTest, AConstantAttributeGivesEveryVertexItsValue)
    {
        auto frame = points(4);
        frame.attributes.push_back(attribute<glm::vec4>("color", SpatialScope::Constant, { { 0.5F, 0.5F, 0.0F, 1.0F } }));

        const auto access = Kakshya::as_spatial_vertex_access(frame);

        ASSERT_TRUE(access.has_value());
        for (const auto& record : records_of(*access)) {
            EXPECT_EQ(record.color, glm::vec4(0.5F, 0.5F, 0.0F, 1.0F));
        }
    }

    TEST(SpatialAccessTest, AUniformAttributeGivesEveryVertexOfACurveItsCurvesValue)
    {
        auto frame = strips({ 2, 3 });
        frame.attributes.push_back(attribute<float>("scalar", SpatialScope::Uniform, { 10.0F, 20.0F }));

        const auto access = Kakshya::as_spatial_vertex_access(frame);

        ASSERT_TRUE(access.has_value());
        const auto records = records_of(*access);
        ASSERT_EQ(records.size(), 5U);
        const std::vector<float> expected { 10.0F, 10.0F, 20.0F, 20.0F, 20.0F };
        for (size_t i = 0; i < records.size(); ++i) {
            EXPECT_EQ(records[i].scalar, expected[i]) << "vertex " << i;
        }
    }

    TEST(SpatialAccessTest, AUniformAttributeOfAPointFrameIsAConstant)
    {
        auto frame = points(3);
        frame.attributes.push_back(attribute<float>("scalar", SpatialScope::Uniform, { 9.0F }));

        const auto access = Kakshya::as_spatial_vertex_access(frame);

        ASSERT_TRUE(access.has_value());
        for (const auto& record : records_of(*access)) {
            EXPECT_EQ(record.scalar, 9.0F);
        }
    }

    TEST(SpatialAccessTest, AColumnTheFrameSkipsBetweenTwoItCarriesComesFromTheConfig)
    {
        const auto config = distinct_defaults();
        auto frame = points(2);
        frame.attributes.push_back(attribute<glm::vec3>("normal", SpatialScope::Varying, { { 1, 0, 0 }, { 1, 0, 0 } }));

        const auto access = Kakshya::as_spatial_vertex_access(frame, config);

        ASSERT_TRUE(access.has_value());
        for (const auto& record : records_of(*access)) {
            EXPECT_EQ(record.color, config.default_color);
            EXPECT_EQ(record.scalar, config.default_size);
            EXPECT_EQ(record.uv, config.default_uv);
            EXPECT_EQ(record.normal, glm::vec3(1, 0, 0));
            EXPECT_EQ(record.tangent, glm::vec4(config.default_tangent, 1.0F));
        }
    }

    TEST(SpatialAccessTest, ACurveFrameTakesTheThicknessDefaultWhereAPointFrameTakesTheSize)
    {
        const auto config = distinct_defaults();

        const auto curves = Kakshya::as_spatial_vertex_access(strips({ 3 }), config);
        const auto cloud = Kakshya::as_spatial_vertex_access(points(3), config);

        ASSERT_TRUE(curves.has_value());
        ASSERT_TRUE(cloud.has_value());
        EXPECT_EQ(records_of(*curves)[0].scalar, config.default_thickness);
        EXPECT_EQ(records_of(*cloud)[0].scalar, config.default_size);
        EXPECT_EQ(curves->layout.vertex_count, 3U);
    }

    TEST(SpatialAccessTest, AnAttributeThatIsNotAColumnIsLeftOut)
    {
        const auto config = distinct_defaults();
        auto frame = points(3);
        frame.attributes.push_back(attribute<float>("color", SpatialScope::Varying, { 1.0F, 1.0F, 1.0F }));
        frame.attributes.push_back(attribute<float>("scalar", SpatialScope::Varying, { 1.0F, 2.0F }));
        frame.attributes.push_back(attribute<glm::vec3>("mass", SpatialScope::Varying, { { 1, 1, 1 }, { 2, 2, 2 }, { 3, 3, 3 } }));
        frame.attributes.push_back(attribute<glm::vec2>("uv", SpatialScope::Constant, { { 1, 1 }, { 2, 2 } }));

        const auto access = Kakshya::as_spatial_vertex_access(frame, config);

        ASSERT_TRUE(access.has_value());
        for (const auto& record : records_of(*access)) {
            EXPECT_EQ(record.color, config.default_color);
            EXPECT_EQ(record.scalar, config.default_size);
            EXPECT_EQ(record.uv, config.default_uv);
        }
    }

    TEST(SpatialAccessTest, AFrameWithNoPositionsGivesNoVertices)
    {
        EXPECT_FALSE(Kakshya::as_spatial_vertex_access(SpatialData {}).has_value());
        EXPECT_FALSE(Kakshya::as_spatial_vertex_access(points(0)).has_value());
    }

    TEST(SpatialClusterIdsTest, AVaryingClusterAttributeIsReadPerVertex)
    {
        auto frame = points(3);
        frame.attributes.push_back(attribute<uint32_t>("cluster", SpatialScope::Varying, { 5U, 6U, 7U }));

        EXPECT_EQ(Kakshya::spatial_cluster_ids(frame), (std::vector<uint32_t> { 5U, 6U, 7U }));
    }

    TEST(SpatialClusterIdsTest, AUniformClusterAttributeSpreadsOverEachCurve)
    {
        auto frame = strips({ 2, 3 });
        frame.attributes.push_back(attribute<uint32_t>("cluster", SpatialScope::Uniform, { 1U, 2U }));

        EXPECT_EQ(Kakshya::spatial_cluster_ids(frame), (std::vector<uint32_t> { 1U, 1U, 2U, 2U, 2U }));
    }

    TEST(SpatialClusterIdsTest, AFrameWithoutAUsableClusterAttributeIsClusterZeroThroughout)
    {
        const std::vector<uint32_t> zeros(3, 0U);

        EXPECT_EQ(Kakshya::spatial_cluster_ids(points(3)), zeros);

        auto wrong_type = points(3);
        wrong_type.attributes.push_back(attribute<float>("cluster", SpatialScope::Varying, { 1.0F, 2.0F, 3.0F }));
        EXPECT_EQ(Kakshya::spatial_cluster_ids(wrong_type), zeros);

        auto wrong_size = points(3);
        wrong_size.attributes.push_back(attribute<uint32_t>("cluster", SpatialScope::Varying, { 1U, 2U }));
        EXPECT_EQ(Kakshya::spatial_cluster_ids(wrong_size), zeros);
    }

    TEST(SpatialClusterIdsTest, AFrameWithNoPositionsHasNoIds)
    {
        EXPECT_TRUE(Kakshya::spatial_cluster_ids(SpatialData {}).empty());
    }

    TEST(SpatialWidthTest, AWidthFillsTheScalarOfAFrameWithoutOne)
    {
        auto frame = points(3);
        frame.attributes.push_back(attribute<float>("width", SpatialScope::Varying, { 0.5F, 0.25F, 0.0F }));

        const auto access = Kakshya::as_spatial_vertex_access(frame, distinct_defaults());

        ASSERT_TRUE(access.has_value());
        const auto records = records_of(*access);
        EXPECT_EQ(records[0].scalar, 0.5F);
        EXPECT_EQ(records[1].scalar, 0.25F);
        EXPECT_EQ(records[2].scalar, 0.0F);
        EXPECT_TRUE(Kakshya::spatial_widths_are_extents(frame));
    }

    TEST(SpatialWidthTest, AScalarIsTakenOverAWidthAndLeavesTheWidthWithoutMeaning)
    {
        auto frame = points(2);
        frame.attributes.push_back(attribute<float>("width", SpatialScope::Varying, { 0.5F, 0.5F }));
        frame.attributes.push_back(attribute<float>("scalar", SpatialScope::Varying, { 4.0F, 8.0F }));

        const auto access = Kakshya::as_spatial_vertex_access(frame);

        ASSERT_TRUE(access.has_value());
        EXPECT_EQ(records_of(*access)[1].scalar, 8.0F);
        EXPECT_FALSE(Kakshya::spatial_widths_are_extents(frame));
    }

    TEST(SpatialWidthTest, AScalarThatCannotBeReadGivesWayToTheWidth)
    {
        auto wrong_type = points(2);
        wrong_type.attributes.push_back(attribute<uint32_t>("scalar", SpatialScope::Varying, { 4U, 8U }));
        wrong_type.attributes.push_back(attribute<float>("width", SpatialScope::Varying, { 0.5F, 0.75F }));
        auto wrong_size = points(2);
        wrong_size.attributes.push_back(attribute<float>("scalar", SpatialScope::Varying, { 4.0F }));
        wrong_size.attributes.push_back(attribute<float>("width", SpatialScope::Varying, { 0.5F, 0.75F }));

        for (const auto* frame : { &wrong_type, &wrong_size }) {
            const auto access = Kakshya::as_spatial_vertex_access(*frame);
            ASSERT_TRUE(access.has_value());
            EXPECT_EQ(records_of(*access)[1].scalar, 0.75F);
            EXPECT_TRUE(Kakshya::spatial_widths_are_extents(*frame));
        }
    }

    TEST(SpatialWidthTest, OneWidthAndAWidthPerCurveReachEveryVertex)
    {
        auto constant = points(3);
        constant.attributes.push_back(attribute<float>("width", SpatialScope::Constant, { 0.3F }));
        auto per_curve = strips({ 2, 1 });
        per_curve.attributes.push_back(attribute<float>("width", SpatialScope::Uniform, { 0.1F, 0.2F }));

        const auto one = Kakshya::as_spatial_vertex_access(constant);
        const auto curves = Kakshya::as_spatial_vertex_access(per_curve);

        ASSERT_TRUE(one.has_value());
        ASSERT_TRUE(curves.has_value());
        EXPECT_EQ(records_of(*one)[2].scalar, 0.3F);
        EXPECT_EQ(records_of(*curves)[1].scalar, 0.1F);
        EXPECT_EQ(records_of(*curves)[2].scalar, 0.2F);
        EXPECT_TRUE(Kakshya::spatial_widths_are_extents(constant));
        EXPECT_TRUE(Kakshya::spatial_widths_are_extents(per_curve));
    }

    TEST(SpatialWidthTest, AWidthThatDoesNotMatchItsFrameIsNoWidth)
    {
        const auto config = distinct_defaults();
        auto short_of = points(3);
        short_of.attributes.push_back(attribute<float>("width", SpatialScope::Varying, { 0.5F, 0.5F }));
        auto wrong_type = points(3);
        wrong_type.attributes.push_back(attribute<glm::vec2>("width", SpatialScope::Constant, { { 1.0F, 1.0F } }));

        for (const auto* frame : { &short_of, &wrong_type }) {
            const auto access = Kakshya::as_spatial_vertex_access(*frame, config);
            ASSERT_TRUE(access.has_value());
            EXPECT_EQ(records_of(*access)[0].scalar, config.default_size);
            EXPECT_FALSE(Kakshya::spatial_widths_are_extents(*frame));
        }
        EXPECT_FALSE(Kakshya::spatial_widths_are_extents(points(3)));
        EXPECT_FALSE(Kakshya::spatial_widths_are_extents(SpatialData {}));
    }

    Kakshya::VertexLayout listing(std::initializer_list<std::string_view> names)
    {
        auto layout = Kakshya::VertexLayout::for_raw();
        std::erase_if(layout.attributes, [&](const auto& column) {
            return !std::ranges::contains(names, std::string_view(column.name));
        });
        return layout;
    }

    const Kakshya::VertexAttributeLayout* column_at(const SpatialData& frame, size_t offset)
    {
        const auto it = std::ranges::find(
            frame.layout.attributes, offset, &Kakshya::VertexAttributeLayout::offset_in_vertex);
        return it == frame.layout.attributes.end() ? nullptr : &*it;
    }

    SpatialData dressed_points()
    {
        auto frame = points(2);
        for (auto& vertex : frame.vertices) {
            vertex.color = { 0.5F, 0.25F, 0.125F, 1.0F };
            vertex.scalar = 12.0F;
            vertex.uv = { 0.5F, 0.5F };
            vertex.normal = { 1.0F, 0.0F, 0.0F };
            vertex.tangent = { 0.0F, 1.0F, 0.0F, -1.0F };
            vertex.group = 9;
        }
        return frame;
    }

    TEST(SpatialColumnsTest, AListedColumnIsTheVertexsAndAnUnlistedOneTheConfigs)
    {
        const auto config = distinct_defaults();
        auto frame = dressed_points();
        frame.layout = listing({ "color", "scalar", "group" });

        const auto access = Kakshya::as_spatial_vertex_access(frame, config);

        ASSERT_TRUE(access.has_value());
        for (const auto& record : records_of(*access)) {
            EXPECT_EQ(record.color, frame.vertices[0].color);
            EXPECT_EQ(record.scalar, 12.0F);
            EXPECT_EQ(record.group, 9U);
            EXPECT_EQ(record.uv, config.default_uv);
            EXPECT_EQ(record.normal, config.default_normal);
            EXPECT_EQ(record.tangent, glm::vec4(config.default_tangent, 1.0F));
        }
    }

    TEST(SpatialColumnsTest, AnAttributeThatFitsTakesThePlaceOfItsColumnAndOneThatDoesNotLeavesIt)
    {
        auto frame = dressed_points();
        frame.layout = listing({ "color", "scalar" });
        frame.attributes.push_back(attribute<glm::vec4>("color", SpatialScope::Constant, { { 0, 0, 1, 1 } }));
        frame.attributes.push_back(attribute<float>("scalar", SpatialScope::Varying, { 3.0F }));

        const auto access = Kakshya::as_spatial_vertex_access(frame);

        ASSERT_TRUE(access.has_value());
        for (const auto& record : records_of(*access)) {
            EXPECT_EQ(record.color, glm::vec4(0, 0, 1, 1));
            EXPECT_EQ(record.scalar, 12.0F);
        }
    }

    TEST(SpatialColumnsTest, AListedWidthColumnIsAWidth)
    {
        auto frame = dressed_points();
        frame.layout = listing({ "scalar" });
        EXPECT_FALSE(Kakshya::spatial_widths_are_extents(frame));

        frame.layout.attributes[0].name = "width";
        EXPECT_TRUE(Kakshya::spatial_widths_are_extents(frame));

        frame.attributes.push_back(attribute<float>("scalar", SpatialScope::Varying, { 1.0F, 2.0F }));
        EXPECT_FALSE(Kakshya::spatial_widths_are_extents(frame));
    }

    TEST(SpatialColumnsTest, FillingWritesEachFittingAttributeIntoTheVerticesAndListsItsColumn)
    {
        auto frame = strips({ 2, 1 });
        frame.attributes.push_back(attribute<glm::vec3>("color", SpatialScope::Varying, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }));
        frame.attributes.push_back(attribute<float>("width", SpatialScope::Uniform, { 0.5F, 0.25F }));
        frame.attributes.push_back(attribute<uint32_t>("group", SpatialScope::Varying, { 4U, 5U, 6U }));
        frame.attributes.push_back(attribute<glm::vec2>("uv", SpatialScope::Varying, { { 1, 1 } }));

        Kakshya::fill_spatial_columns(frame);

        EXPECT_EQ(frame.attributes.size(), 4U);
        EXPECT_EQ(frame.layout.attributes.size(), 3U);
        EXPECT_EQ(frame.vertices[1].color, glm::vec4(0, 1, 0, 1));
        EXPECT_EQ(frame.vertices[1].scalar, 0.5F);
        EXPECT_EQ(frame.vertices[2].scalar, 0.25F);
        EXPECT_EQ(frame.vertices[2].group, 6U);
        EXPECT_EQ(frame.vertices[2].uv, Vertex {}.uv);

        const auto* color = column_at(frame, offsetof(Vertex, color));
        const auto* width = column_at(frame, offsetof(Vertex, scalar));
        ASSERT_NE(color, nullptr);
        ASSERT_NE(width, nullptr);
        EXPECT_EQ(color->component_modality, Kakshya::DataModality::VERTEX_COLORS_RGB);
        EXPECT_EQ(width->name, "width");
        EXPECT_EQ(column_at(frame, offsetof(Vertex, uv)), nullptr);

        Kakshya::fill_spatial_columns(frame);
        EXPECT_EQ(frame.layout.attributes.size(), 3U);
    }

    TEST(SpatialColumnsTest, OnlyListedColumnsNoAttributeNamesBecomeAttributes)
    {
        auto frame = dressed_points();
        EXPECT_TRUE(Kakshya::spatial_attributes(frame).empty());

        frame.layout = listing({ "color", "scalar", "uv" });
        frame.layout.attributes[0].component_modality = Kakshya::DataModality::VERTEX_COLORS_RGB;
        frame.layout.attributes[1].name = "width";
        frame.attributes.push_back(attribute<glm::vec2>("uv", SpatialScope::Constant, { { 1, 1 } }));

        const auto attributes = Kakshya::spatial_attributes(frame);

        ASSERT_EQ(attributes.size(), 3U);
        EXPECT_EQ(attributes[0].name, "uv");
        EXPECT_EQ(attributes[0].scope, SpatialScope::Constant);
        EXPECT_EQ(attributes[1].name, "color");
        EXPECT_EQ(std::get<std::vector<glm::vec3>>(attributes[1].values),
            (std::vector<glm::vec3>(2, { 0.5F, 0.25F, 0.125F })));
        EXPECT_EQ(attributes[2].name, "width");
        EXPECT_EQ(std::get<std::vector<float>>(attributes[2].values), (std::vector<float> { 12.0F, 12.0F }));
    }

    TEST(SpatialColumnsTest, BlendingLeavesPositionGroupAndUnlistedColumnsAlone)
    {
        const Vertex first { .position = glm::vec3(2.0F), .color = { 1, 0, 0, 1 }, .scalar = 4.0F, .uv = { 1, 1 }, .group = 7 };
        const Vertex second { .position = glm::vec3(8.0F), .color = { 0, 0, 1, 1 }, .scalar = 8.0F, .uv = { 0, 0 }, .group = 3 };
        const std::array<std::pair<const Vertex*, float>, 2> sources { { { &first, 0.25F }, { &second, 0.75F } } };

        const auto blended = Kakshya::blend_spatial_columns(listing({ "color", "scalar", "group" }), first, sources);

        EXPECT_EQ(blended.position, first.position);
        EXPECT_EQ(blended.color, glm::vec4(0.25F, 0.0F, 0.75F, 1.0F));
        EXPECT_EQ(blended.scalar, 7.0F);
        EXPECT_EQ(blended.uv, first.uv);
        EXPECT_EQ(blended.group, 7U);
    }

} // namespace
} // namespace MayaFlux::Test
