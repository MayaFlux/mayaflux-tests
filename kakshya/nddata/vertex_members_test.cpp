#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/NDData/VertexAccess.hpp"
#include "MayaFlux/Kakshya/NDData/VertexFormats.hpp"
#include "MayaFlux/Transitive/Facet/Accessor.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::Vertex;
    using Kakshya::VertexLayout;

    /** Something that writes vertices, as a node or an operator does. */
    struct Writer {
        std::vector<Vertex> vertices;
        std::optional<VertexLayout> layout { VertexLayout::for_points() };
        size_t spare {}; ///< Vertices of the bytes that are not in use

        [[nodiscard]] std::span<const uint8_t> get_vertex_data() const
        {
            return { reinterpret_cast<const uint8_t*>(vertices.data()), vertices.size() * sizeof(Vertex) };
        }
        [[nodiscard]] std::optional<VertexLayout> get_vertex_layout() const { return layout; }
        [[nodiscard]] size_t get_vertex_count() const { return vertices.size() - spare; }

        void fill(size_t count)
        {
            vertices.assign(count, {});
            for (size_t i = 0; i < count; ++i) {
                vertices[i].position = { static_cast<float>(i), 0.1F, -2.F };
                vertices[i].scalar = 3.F;
            }
        }
    };

    std::string text_of(const AccessorTree& record, std::string_view name)
    {
        const auto found = std::ranges::find(record.values, name, &Accessor::name);
        return found == record.values.end() ? "no such value" : found->text();
    }

    class VertexMembersTest : public ::testing::Test {
    protected:
        std::shared_ptr<Writer> writer = std::make_shared<Writer>();
        AccessorTree tree = vertex_members(writer);

        void remade(size_t count)
        {
            writer->fill(count);
            ASSERT_TRUE(tree.stale());
            tree = tree.remake();
            EXPECT_FALSE(tree.stale());
        }
    };

    TEST_F(VertexMembersTest, EachVertexIsARecordAndTheLayoutNamesWhatVaries)
    {
        EXPECT_TRUE(tree.trees.empty());
        EXPECT_FALSE(tree.stale());

        for (const auto& [layout, varying] : { std::pair { VertexLayout::for_points(), "size" },
                 { VertexLayout::for_lines(), "thickness" }, { VertexLayout::for_meshes(), "weight" }, { VertexLayout::for_raw(), "scalar" } }) {
            writer->layout = layout;
            writer->fill(6);
            tree = vertex_members(writer);
            ASSERT_EQ(tree.trees.size(), 6U);
            EXPECT_EQ(tree.trees[5].values.size(), 7U);
            EXPECT_EQ(text_of(tree.trees[5], varying), "3");
            EXPECT_EQ(text_of(tree.trees[5], "position"), "5 0.1 -2");
            EXPECT_EQ(text_of(tree.trees[5], "color"), "1 1 1 1");
            EXPECT_TRUE(std::ranges::none_of(tree.trees[5].values, &Accessor::writable));
        }
        EXPECT_EQ(tree.find(FacetMember<&Vertex::normal>::id()), &tree.trees[0].values[4]) << "found by the member of Vertex";
    }

    TEST_F(VertexMembersTest, ACountThatChangesALittleRemakesNothingAndARecordFillsOnceItsVertexIsThere)
    {
        remade(100);
        EXPECT_EQ(tree.trees.size(), 128U);
        EXPECT_EQ(text_of(tree.trees[99], "position"), "99 0.1 -2");
        EXPECT_EQ(text_of(tree.trees[100], "position"), "");
        writer->fill(101);
        EXPECT_FALSE(tree.stale());
        EXPECT_EQ(text_of(tree.trees[100], "position"), "100 0.1 -2");
        writer->spare = 11;
        EXPECT_FALSE(tree.stale());
        EXPECT_EQ(text_of(tree.trees[95], "position"), "") << "bytes beyond the count are not vertices";
    }

    TEST_F(VertexMembersTest, OfManyAPartIsMovedAlongAndStaysWithinThem)
    {
        remade(5000);
        ASSERT_EQ(tree.trees.size(), 256U);
        const auto& from = tree.values.front();
        EXPECT_TRUE(from.parse("700"));
        EXPECT_EQ(text_of(tree.trees[1], "position"), "701 0.1 -2");
        EXPECT_TRUE(from.parse("999999"));
        EXPECT_EQ(from.text(), "4744");
        writer->fill(300);
        EXPECT_EQ(text_of(tree.trees[0], "position"), "") << "they became fewer than where it stands";
        EXPECT_TRUE(from.parse("4744"));
        EXPECT_EQ(from.text(), "44");
        EXPECT_EQ(text_of(tree.trees[255], "position"), "299 0.1 -2");
    }

    TEST_F(VertexMembersTest, ARefreshReadsOnceForAllAndHoldsUntilTheNext)
    {
        int reads = 0;
        writer->fill(20);
        auto counted = vertex_members([&]() -> std::optional<Kakshya::VertexAccess> {
            ++reads;
            const auto bytes = writer->get_vertex_data();
            return Kakshya::VertexAccess { .data_ptr = bytes.data(), .byte_count = bytes.size(), .layout = *writer->layout, .conversion_buffer = {} };
        });
        reads = 0;
        counted.refresh();
        writer->vertices[3].position.x = 50.F;
        for (const auto& record : counted.trees)
            (void)text_of(record, "position");
        EXPECT_EQ(reads, 1);
        EXPECT_EQ(text_of(counted.trees[3], "position"), "3 0.1 -2");
        counted.refresh();
        EXPECT_EQ(text_of(counted.trees[3], "position"), "50 0.1 -2");
        counted.release();
        writer->vertices[3].position.x = 60.F;
        EXPECT_EQ(text_of(counted.trees[3], "position"), "60 0.1 -2");
    }

    TEST_F(VertexMembersTest, AReaderToldWhatIsShownIsAskedForNoMoreAndMayAnswerLater)
    {
        writer->fill(5000);
        size_t most = 0;
        bool here = false;
        const auto shown = vertex_members([&](size_t first, size_t count) -> std::optional<Kakshya::VertexAccess> {
            most = std::max(most, count);
            Kakshya::VertexAccess out { .layout = *writer->layout, .conversion_buffer = {} };
            out.layout.vertex_count = 5000;
            if (here && count > 0) {
                out.data_ptr = writer->vertices.data() + first;
                out.byte_count = count * sizeof(Vertex);
            }
            return out;
        });
        ASSERT_EQ(shown.trees.size(), 256U) << "the count alone makes the records";
        shown.refresh();
        EXPECT_EQ(text_of(shown.trees[7], "position"), "");
        here = true;
        shown.refresh();
        EXPECT_EQ(text_of(shown.trees[7], "position"), "7 0.1 -2");
        EXPECT_TRUE(shown.values.front().parse("999999"));
        shown.refresh();
        const auto last = std::ranges::find(shown.trees[255].values, FacetMember<&Vertex::position>::id(), &Accessor::key);
        ASSERT_NE(last, shown.trees[255].values.end());
        EXPECT_EQ(last->as<glm::vec3>()->read(), std::optional(writer->vertices[4999].position));
        EXPECT_FALSE(shown.stale());
        EXPECT_EQ(most, 256U);
    }

    TEST_F(VertexMembersTest, AnotherLayoutNoneOrAWriterThatIsGoneHasNoRecords)
    {
        remade(6);
        writer->layout = VertexLayout { .stride_bytes = 12, .attributes = {} };
        EXPECT_TRUE(vertex_members(writer).trees.empty());
        writer->layout.reset();
        EXPECT_TRUE(vertex_members(writer).trees.empty());
        EXPECT_TRUE(vertex_members([]() -> std::optional<Kakshya::VertexAccess> { return Kakshya::VertexAccess {}; }).trees.empty());
        writer->layout = VertexLayout::for_points();
        const std::weak_ptr<Writer> gone = writer;
        writer.reset();
        EXPECT_TRUE(gone.expired());
        EXPECT_EQ(text_of(tree.trees[2], "position"), "");
        EXPECT_TRUE(tree.remake().trees.empty());
    }

}
}
