#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../io/io_manager_fixture.hpp"

#include "MayaFlux/Yantra/Workflows/Common/Audio/CaptureSubject.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {

namespace {

    using Yantra::Common::CaptureSubject;

    constexpr uint64_t k_frames = uint64_t { 4 } * 48000;

    class CaptureSubjectOpenTest : public IOManagerFixture {
    protected:
        void SetUp() override
        {
            IOManagerFixture::SetUp();
            io = std::make_shared<IO::IOManager>(stream_info, k_fps, buffers, scheduler);
            subject = std::make_shared<CaptureSubject>(scheduler, buffers, io);
            write_wav("four.wav", 2, k_frames);
        }

        void TearDown() override
        {
            subject.reset();
            io.reset();
            IOManagerFixture::TearDown();
        }

        /** The frames of the stream the last open gave, or nothing when it gave none. */
        [[nodiscard]] std::optional<uint64_t> opened(const std::string& name = "four.wav")
        {
            subject->open(path_of(name));
            subject->follow();
            const auto& chosen = subject->source();
            const auto* stream = chosen ? std::get_if<std::shared_ptr<Kakshya::DynamicSoundStream>>(&*chosen) : nullptr;
            return stream && *stream ? std::optional<uint64_t>((*stream)->get_num_frames()) : std::nullopt;
        }

        std::shared_ptr<IO::IOManager> io;
        std::shared_ptr<CaptureSubject> subject;
    };

}

TEST(CaptureSubjectBoundTest, AnExtentIsSecondsOrTimesTheFileAndAnythingThatMeansNothingIsAllOfIt)
{
    constexpr uint64_t all = std::numeric_limits<uint64_t>::max();
    EXPECT_EQ(CaptureSubject::open_bound(1.5, false, 1000, 48000.0), 72000U);
    EXPECT_EQ(CaptureSubject::open_bound(0.5, true, 1000, 48000.0), 500U);
    EXPECT_EQ(CaptureSubject::open_bound(0.25, true, 1001, 48000.0), 251U) << "a part of a frame is a frame";
    EXPECT_EQ(CaptureSubject::open_bound(2.0, true, 1000, 48000.0), 2000U) << "over the length is for the loader to cap";

    EXPECT_EQ(CaptureSubject::open_bound(0.0, false, 1000, 48000.0), all);
    EXPECT_EQ(CaptureSubject::open_bound(-3.0, true, 1000, 48000.0), all);
    EXPECT_EQ(CaptureSubject::open_bound(std::nan(""), false, 1000, 48000.0), all);
    EXPECT_EQ(CaptureSubject::open_bound(5.0, false, 1000, 0.0), all) << "seconds of a file whose rate is not known";
    EXPECT_EQ(CaptureSubject::open_bound(1.0e30, false, 1000, 48000.0), all) << "too many to count";

    EXPECT_EQ(CaptureSubject::open_bound(1.0e-9, false, 1000, 48000.0), 1U) << "never none";
    EXPECT_EQ(CaptureSubject::open_bound(0.5, true, 0, 48000.0), 1U) << "of a file of no known length";
}

TEST_F(CaptureSubjectOpenTest, ByDefaultAFileIsLoadedWhole)
{
    EXPECT_EQ(opened(), k_frames);
    EXPECT_TRUE(subject->problem().empty());
}

TEST_F(CaptureSubjectOpenTest, SecondsCutAFileThatIsLongerAndLeaveOneThatIsShorter)
{
    subject->extent = 1.0;
    EXPECT_EQ(opened(), 48000U);

    subject->extent = 2.5;
    EXPECT_EQ(opened(), 120000U);

    subject->extent = 60.0;
    EXPECT_EQ(opened(), k_frames) << "no more than the file has";
}

TEST_F(CaptureSubjectOpenTest, TimesTheLengthOfTheFileIsReadAgainstTheFileNotTheEngine)
{
    subject->of_file = true;

    subject->extent = 0.25;
    EXPECT_EQ(opened(), k_frames / 4);

    subject->extent = 1.0;
    EXPECT_EQ(opened(), k_frames);

    subject->extent = 3.0;
    EXPECT_EQ(opened(), k_frames) << "the length of the file is as far as it goes";
}

TEST_F(CaptureSubjectOpenTest, WithCuttingOffALongerFileIsRefusedAndSaysByHowMuch)
{
    subject->extent = 1.0;
    subject->truncate = false;

    EXPECT_EQ(opened(), std::nullopt);
    EXPECT_FALSE(subject->source().has_value());
    EXPECT_NE(subject->problem().find("four.wav"), std::string::npos) << subject->problem();
    EXPECT_NE(subject->problem().find("4.00 s"), std::string::npos) << "how long it is";
    EXPECT_NE(subject->problem().find("1.00 s"), std::string::npos) << "and how long was asked for";
}

TEST_F(CaptureSubjectOpenTest, WithCuttingOffAFileThatFitsIsLoadedWholeAndClearsTheLastRefusal)
{
    subject->extent = 1.0;
    subject->truncate = false;
    ASSERT_EQ(opened(), std::nullopt);
    ASSERT_FALSE(subject->problem().empty());

    subject->extent = 4.0;
    EXPECT_EQ(opened(), k_frames) << "exactly its length is not longer";
    EXPECT_TRUE(subject->problem().empty());

    subject->extent = 0.0;
    EXPECT_EQ(opened(), k_frames) << "no extent leaves nothing to be longer than";
}

TEST_F(CaptureSubjectOpenTest, AFileThatIsNotThereOrNotAudioIsRefusedWhateverTheExtent)
{
    subject->extent = 1.0;
    EXPECT_EQ(opened("missing.wav"), std::nullopt);
    EXPECT_NE(subject->problem().find("missing.wav"), std::string::npos) << subject->problem();

    FFmpegFixture::write_bytes(root() / "noise.wav", FFmpegFixture::noise_bytes(4096));
    EXPECT_EQ(opened("noise.wav"), std::nullopt);
    EXPECT_NE(subject->problem().find("noise.wav"), std::string::npos) << subject->problem();
    EXPECT_FALSE(subject->source().has_value());
}

TEST_F(CaptureSubjectOpenTest, EachOpenIsOfferedUnderItsFileNameAndTheLastIsChosen)
{
    subject->extent = 1.0;
    write_wav("other.wav", 1, k_frames);
    ASSERT_EQ(opened("four.wav"), 48000U);
    const auto first = *subject->source();
    EXPECT_EQ(subject->offered_name(first), "four.wav");

    subject->extent = 2.0;
    ASSERT_EQ(opened("other.wav"), 96000U);
    EXPECT_EQ(subject->offered_name(*subject->source()), "other.wav");
    EXPECT_NE(*subject->source(), first);
    EXPECT_EQ(subject->offered_name(first), "four.wav") << "the one before is still offered";
}

TEST_F(CaptureSubjectOpenTest, OpeningWithNoIOManagerGivesNothingAndDoesNotThrow)
{
    io.reset();
    EXPECT_NO_THROW(subject->open(path_of("four.wav")));
    EXPECT_FALSE(subject->follow());
    EXPECT_FALSE(subject->source().has_value());
}

}
