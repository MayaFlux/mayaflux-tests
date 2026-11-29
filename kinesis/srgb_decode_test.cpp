#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include <thread>

#include "MayaFlux/Kinesis/ColorSpace.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    constexpr double kTolerance = 1e-6;
    constexpr float kSentinel = -777.F;

    double reference_eotf(double encoded)
    {
        if (encoded <= 0.04045) {
            return encoded / 12.92;
        }
        return std::pow((encoded + 0.055) / 1.055, 2.4);
    }

    bool is_alpha_slot(size_t index, uint32_t channels)
    {
        return (channels == 2 || channels == 4) && index % channels == channels - 1;
    }

    double expected_from_u8(size_t index, uint8_t code, uint32_t channels)
    {
        const double scaled = static_cast<double>(code) / 255.0;
        return is_alpha_slot(index, channels) ? scaled : reference_eotf(scaled);
    }

    double expected_from_u16(size_t index, uint16_t code, uint32_t channels)
    {
        const double scaled = static_cast<double>(code) / 65535.0;
        return is_alpha_slot(index, channels) ? scaled : reference_eotf(scaled);
    }

    double expected_from_f32(size_t index, float value, uint32_t channels)
    {
        if (is_alpha_slot(index, channels)) {
            return static_cast<double>(value);
        }
        return reference_eotf(static_cast<double>(value));
    }

    std::vector<float> run_u8(const std::vector<uint8_t>& src, uint32_t channels)
    {
        std::vector<float> dst(src.size(), kSentinel);
        Kinesis::srgb_decode_u8(src, dst, channels);
        return dst;
    }

    std::vector<float> run_u16(const std::vector<uint16_t>& src, uint32_t channels)
    {
        std::vector<float> dst(src.size(), kSentinel);
        Kinesis::srgb_decode_u16(src, dst, channels);
        return dst;
    }

    std::vector<float> run_f32(const std::vector<float>& src, uint32_t channels)
    {
        std::vector<float> dst(src.size(), kSentinel);
        Kinesis::srgb_decode_f32(src, dst, channels);
        return dst;
    }

}

TEST(KinesisSrgbDecodeTest, EveryU8CodeMatchesTheExactCurve)
{
    std::vector<uint8_t> all(256);
    for (size_t i = 0; i < all.size(); ++i) {
        all[i] = static_cast<uint8_t>(i);
    }
    const auto out = run_u8(all, 1);
    for (size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(out[i], reference_eotf(static_cast<double>(i) / 255.0), kTolerance) << "code " << i;
    }
}

TEST(KinesisSrgbDecodeTest, EveryU16CodeMatchesTheExactCurve)
{
    std::vector<uint16_t> all(65536);
    for (size_t i = 0; i < all.size(); ++i) {
        all[i] = static_cast<uint16_t>(i);
    }
    const auto out = run_u16(all, 1);
    size_t bad = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (std::fabs(out[i] - reference_eotf(static_cast<double>(i) / 65535.0)) > kTolerance) {
            ++bad;
        }
    }
    EXPECT_EQ(bad, 0U);
}

TEST(KinesisSrgbDecodeTest, FloatDenseSweepOverUnitIntervalMatchesTheExactCurve)
{
    constexpr int steps = 1000000;
    std::vector<float> src(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        src[i] = static_cast<float>(i) / static_cast<float>(steps);
    }
    const auto out = run_f32(src, 1);
    size_t bad = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (std::fabs(out[i] - reference_eotf(static_cast<double>(src[i]))) > kTolerance) {
            ++bad;
        }
    }
    EXPECT_EQ(bad, 0U);
}

TEST(KinesisSrgbDecodeTest, FloatBoundaryAtTheLinearThresholdIsContinuous)
{
    const float threshold = 0.04045F;
    const std::vector<float> src {
        std::nextafter(threshold, 0.F),
        threshold,
        std::nextafter(threshold, 1.F),
    };
    const auto out = run_f32(src, 1);
    for (size_t i = 0; i < src.size(); ++i) {
        EXPECT_NEAR(out[i], reference_eotf(static_cast<double>(src[i])), kTolerance) << "input " << src[i];
    }
}

TEST(KinesisSrgbDecodeTest, FloatNegativeInputsUseTheLinearSegment)
{
    const auto out = run_f32({ -0.5F, -0.0F }, 1);
    EXPECT_NEAR(out[0], -0.5 / 12.92, 1e-7);
    EXPECT_EQ(out[1], 0.F);
}

TEST(KinesisSrgbDecodeTest, FloatAboveOneUsesTheExactPowerCurve)
{
    const auto out = run_f32({ 1.5F, 3.F }, 1);
    EXPECT_NEAR(out[0], reference_eotf(1.5), 1e-5);
    EXPECT_NEAR(out[1], reference_eotf(3.0), 1e-4);
}

TEST(KinesisSrgbDecodeTest, FloatInfinitiesFollowTheirSegments)
{
    const float inf = std::numeric_limits<float>::infinity();
    const auto out = run_f32({ inf, -inf }, 1);
    EXPECT_TRUE(std::isinf(out[0]) && out[0] > 0.F);
    EXPECT_TRUE(std::isinf(out[1]) && out[1] < 0.F);
}

TEST(KinesisSrgbDecodeTest, FloatNaNPropagatesInColourAndAlphaSlots)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto colour = run_f32({ nan }, 1);
    EXPECT_TRUE(std::isnan(colour[0]));

    const auto alpha = run_f32({ 0.5F, nan }, 2);
    EXPECT_NEAR(alpha[0], reference_eotf(0.5), kTolerance);
    EXPECT_TRUE(std::isnan(alpha[1]));
}

TEST(KinesisSrgbDecodeTest, FloatAlphaIsCopiedNotDecoded)
{
    const std::vector<float> src { 0.5F, 2.F, 0.25F, -1.F };
    const auto out = run_f32(src, 4);
    EXPECT_NEAR(out[0], reference_eotf(0.5), kTolerance);
    EXPECT_NEAR(out[1], reference_eotf(2.0), 1e-5);
    EXPECT_NEAR(out[2], reference_eotf(0.25), kTolerance);
    EXPECT_EQ(out[3], -1.F);
}

TEST(KinesisSrgbDecodeTest, BlockWithOneOutOfRangeLaneStillMatchesPerElementReference)
{
    std::vector<float> src(16);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<float>(i) / 20.F;
    }
    src[5] = 1.5F;
    src[7] = 2.F;
    const auto out = run_f32(src, 4);
    for (size_t i = 0; i < src.size(); ++i) {
        EXPECT_NEAR(out[i], expected_from_f32(i, src[i], 4), 1e-5) << "element " << i;
    }
}

TEST(KinesisSrgbDecodeTest, TailLengthsMatchReferenceForEveryKernel)
{
    for (const size_t count : { size_t { 1 }, size_t { 7 }, size_t { 9 }, size_t { 13 }, size_t { 31 } }) {
        for (uint32_t channels = 1; channels <= 4; ++channels) {
            std::vector<uint8_t> bytes(count);
            std::vector<uint16_t> words(count);
            std::vector<float> floats(count);
            for (size_t i = 0; i < count; ++i) {
                bytes[i] = static_cast<uint8_t>((i * 37) & 0xFF);
                words[i] = static_cast<uint16_t>((i * 4099) & 0xFFFF);
                floats[i] = static_cast<float>((i * 13) % 97) / 96.F;
            }
            const auto u8 = run_u8(bytes, channels);
            const auto u16 = run_u16(words, channels);
            const auto f32 = run_f32(floats, channels);
            for (size_t i = 0; i < count; ++i) {
                EXPECT_NEAR(u8[i], expected_from_u8(i, bytes[i], channels), kTolerance)
                    << "u8 count " << count << " channels " << channels << " index " << i;
                EXPECT_NEAR(u16[i], expected_from_u16(i, words[i], channels), kTolerance)
                    << "u16 count " << count << " channels " << channels << " index " << i;
                EXPECT_NEAR(f32[i], expected_from_f32(i, floats[i], channels), kTolerance)
                    << "f32 count " << count << " channels " << channels << " index " << i;
            }
        }
    }
}

TEST(KinesisSrgbDecodeTest, ThreeChannelLayoutHasNoAlphaSlot)
{
    const auto out = run_u8({ 255, 0, 128 }, 3);
    EXPECT_NEAR(out[0], 1.0, kTolerance);
    EXPECT_NEAR(out[1], 0.0, kTolerance);
    EXPECT_NEAR(out[2], reference_eotf(128.0 / 255.0), kTolerance);
}

TEST(KinesisSrgbDecodeTest, TwoChannelLayoutScalesTheSecondSampleAsAlpha)
{
    const auto out = run_u8({ 128, 128 }, 2);
    EXPECT_NEAR(out[0], reference_eotf(128.0 / 255.0), kTolerance);
    EXPECT_NEAR(out[1], 128.0 / 255.0, 1e-7);
}

TEST(KinesisSrgbDecodeTest, U16AlphaIsScaledByTheU16Range)
{
    const auto out = run_u16({ 0, 65535, 0, 32768 }, 4);
    EXPECT_NEAR(out[3], 32768.0 / 65535.0, 1e-7);
    EXPECT_NEAR(out[0], 0.0, kTolerance);
    EXPECT_NEAR(out[1], reference_eotf(1.0), kTolerance);
}

TEST(KinesisSrgbDecodeTest, SourceLongerThanDestinationWritesOnlyTheShorterCount)
{
    const std::vector<uint8_t> src(8, 255);
    std::vector<float> dst(4, kSentinel);
    Kinesis::srgb_decode_u8(src, dst, 1);
    for (const float v : dst) {
        EXPECT_NEAR(v, 1.0, kTolerance);
    }
}

TEST(KinesisSrgbDecodeTest, DestinationLongerThanSourceLeavesTheTailUntouched)
{
    const std::vector<float> src(4, 1.F);
    std::vector<float> dst(8, kSentinel);
    Kinesis::srgb_decode_f32(src, dst, 1);
    for (size_t i = 4; i < dst.size(); ++i) {
        EXPECT_EQ(dst[i], kSentinel) << "index " << i;
    }
}

TEST(KinesisSrgbDecodeTest, UnsupportedChannelCountsLeaveDestinationUntouched)
{
    for (const uint32_t channels : { 0U, 5U, 255U }) {
        const std::vector<uint8_t> bytes(8, 200);
        std::vector<float> dst(8, kSentinel);
        Kinesis::srgb_decode_u8(bytes, dst, channels);
        for (const float v : dst) {
            EXPECT_EQ(v, kSentinel) << "u8 channels " << channels;
        }

        const std::vector<uint16_t> words(8, 40000);
        std::vector<float> dst16(8, kSentinel);
        Kinesis::srgb_decode_u16(words, dst16, channels);
        for (const float v : dst16) {
            EXPECT_EQ(v, kSentinel) << "u16 channels " << channels;
        }

        const std::vector<float> floats(8, 0.5F);
        std::vector<float> dstf(8, kSentinel);
        Kinesis::srgb_decode_f32(floats, dstf, channels);
        for (const float v : dstf) {
            EXPECT_EQ(v, kSentinel) << "f32 channels " << channels;
        }
    }
}

TEST(KinesisSrgbDecodeTest, EmptySpansAreNoOps)
{
    std::span<const uint8_t> none8;
    std::span<float> out;
    Kinesis::srgb_decode_u8(none8, out, 4);
    Kinesis::srgb_decode_u16(std::span<const uint16_t> {}, out, 1);
    Kinesis::srgb_decode_f32(std::span<const float> {}, out, 2);
    EXPECT_TRUE(out.empty());
}

TEST(KinesisSrgbDecodeTest, InPlaceFloatDecodeMatchesOutOfPlace)
{
    std::vector<float> src(37);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<float>((i * 7) % 29) / 28.F;
    }
    src[10] = 1.7F;
    for (const uint32_t channels : { 1U, 2U, 3U, 4U }) {
        const auto separate = run_f32(src, channels);
        std::vector<float> aliased = src;
        Kinesis::srgb_decode_f32(aliased, aliased, channels);
        EXPECT_EQ(aliased, separate) << "channels " << channels;
    }
}

TEST(KinesisSrgbDecodeTest, ConcurrentCallsAgreeWithASerialDecode)
{
    std::vector<uint8_t> bytes(4096);
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<uint8_t>((i * 91) & 0xFF);
    }
    const auto serial = run_u8(bytes, 3);

    constexpr size_t thread_count = 8;
    std::vector<std::vector<float>> results(thread_count);
    std::vector<std::thread> workers;
    workers.reserve(thread_count);
    for (size_t t = 0; t < thread_count; ++t) {
        workers.emplace_back([&bytes, &results, t] {
            results[t] = run_u8(bytes, 3);
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    for (size_t t = 0; t < thread_count; ++t) {
        EXPECT_EQ(results[t], serial) << "thread " << t;
    }
}

}
