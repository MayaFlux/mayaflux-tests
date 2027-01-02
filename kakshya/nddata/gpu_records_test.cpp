#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/NDData/GpuRecords.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

enum class GpuRecordMood : uint8_t {
    Calm,
    Wild
};

struct GpuRecordMote {
    glm::vec3 position {};
    float age {};
    std::string note;
    glm::vec2 drift {};
    bool lit {};
    double weight {};
    uint64_t id {};
    GpuRecordMood mood {};
    std::array<glm::vec3, 2> ends {};
    int16_t step {};
    glm::quat turn { 1.0F, 0.0F, 0.0F, 0.0F };
};

}

namespace MayaFlux::Reflect::Generated {

template <>
struct Description<Test::GpuRecordMote> {
    static constexpr std::string_view name = "GpuRecordMote";

    static constexpr auto members()
    {
        using Mote = Test::GpuRecordMote;
        return std::tuple {
            Member<&Mote::position> { "position" },
            Member<&Mote::age> { "age" },
            Member<&Mote::note> { "note" },
            Member<&Mote::drift> { "drift" },
            Member<&Mote::lit> { "lit" },
            Member<&Mote::weight> { "weight" },
            Member<&Mote::id> { "id" },
            Member<&Mote::mood> { "mood" },
            Member<&Mote::ends> { "ends" },
            Member<&Mote::step> { "step" },
            Member<&Mote::turn> { "turn" },
        };
    }
};

}

namespace MayaFlux::Test {
namespace {

    using Kakshya::GpuDataFormat;

    std::vector<GpuRecordMote> gpu_record_motes()
    {
        std::vector<GpuRecordMote> out(3);
        for (size_t i = 0; i < out.size(); ++i) {
            const auto at = static_cast<float>(i);
            out[i] = { .position = { at, at + 0.25F, at + 0.5F }, .age = 10.0F + at, .note = "mote", .drift = { -at, at },
                .lit = i == 1, .weight = 0.5 * static_cast<double>(i), .id = (uint64_t { 7 } << 40U) + i, .mood = i == 2 ? GpuRecordMood::Wild : GpuRecordMood::Calm,
                .ends = { glm::vec3(at), glm::vec3(at + 1.0F) }, .step = static_cast<int16_t>(-3 - static_cast<int>(i)), .turn = { 0.5F, at, 0.0F, 1.0F } };
        }
        return out;
    }

    TEST(GpuRecordsTest, MembersLieWhereStd430PutsThemAndTextIsLeftOut)
    {
        const auto& layout = Kakshya::gpu_record_layout<GpuRecordMote>();

        EXPECT_EQ(layout.name, "GpuRecordMote");
        std::vector<std::tuple<std::string_view, GpuDataFormat, uint32_t, uint32_t>> got;
        for (const auto& field : layout.fields) {
            got.emplace_back(field.name, field.format, field.count, field.offset);
        }
        const decltype(got) want {
            { "position", GpuDataFormat::VEC3_F32, 0, 0 },
            { "age", GpuDataFormat::FLOAT32, 0, 12 },
            { "drift", GpuDataFormat::VEC2_F32, 0, 16 },
            { "lit", GpuDataFormat::UINT32, 0, 24 },
            { "weight", GpuDataFormat::FLOAT32, 0, 28 },
            { "id", GpuDataFormat::VEC2_U32, 0, 32 },
            { "mood", GpuDataFormat::UINT32, 0, 40 },
            { "ends", GpuDataFormat::VEC3_F32, 2, 48 },
            { "step", GpuDataFormat::INT32, 0, 80 },
            { "turn", GpuDataFormat::VEC4_F32, 0, 96 },
        };
        EXPECT_EQ(got, want);
        EXPECT_EQ(layout.stride, 112U);
        EXPECT_EQ(layout.alignment, 16U);
    }

    TEST(GpuRecordsTest, PackedStructsComeBackAndWhatIsNotOnTheDeviceIsKept)
    {
        const auto motes = gpu_record_motes();
        const auto bytes = Kakshya::pack_gpu_records<GpuRecordMote>(motes);
        ASSERT_EQ(bytes.size(), 3U * 112U);
        int32_t step = 0;
        std::memcpy(&step, bytes.data() + 112 + 80, sizeof(step));
        EXPECT_EQ(step, -4);

        std::vector<GpuRecordMote> back(3);
        back[0].note = "kept";
        ASSERT_TRUE(Kakshya::unpack_gpu_records<GpuRecordMote>(bytes, back));

        EXPECT_EQ(back[0].note, "kept");
        for (size_t i = 0; i < motes.size(); ++i) {
            EXPECT_EQ(back[i].position, motes[i].position);
            EXPECT_EQ(back[i].age, motes[i].age);
            EXPECT_EQ(back[i].drift, motes[i].drift);
            EXPECT_EQ(back[i].lit, motes[i].lit);
            EXPECT_EQ(back[i].weight, motes[i].weight);
            EXPECT_EQ(back[i].id, motes[i].id);
            EXPECT_EQ(back[i].mood, motes[i].mood);
            EXPECT_EQ(back[i].ends, motes[i].ends);
            EXPECT_EQ(back[i].step, motes[i].step);
            EXPECT_EQ(back[i].turn, motes[i].turn);
        }
    }

    TEST(GpuRecordsTest, TooFewBytesChangeNothing)
    {
        auto motes = gpu_record_motes();
        const std::vector<std::byte> bytes(3 * 112 - 1);

        EXPECT_FALSE(Kakshya::unpack_gpu_records<GpuRecordMote>(bytes, motes));

        EXPECT_EQ(motes[1].age, 11.0F);
    }

} // namespace
} // namespace MayaFlux::Test
