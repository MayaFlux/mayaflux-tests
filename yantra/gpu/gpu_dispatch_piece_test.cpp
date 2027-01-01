#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/concurrent_support.hpp"
#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKCommandManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Yantra::GpuDispatchRecorder;
    using Piece = std::shared_ptr<GpuDispatchRecorder::Piece>;

    constexpr uint32_t k_mark = 0xC0FFEE;

    /** Words the device copies among, so that a step that runs too early leaves a zero behind. */
    class Words {
    public:
        Words(Core::VulkanBackend& backend, size_t count)
            : m_count(count)
            , m_buffer(backend, count * sizeof(uint32_t),
                  vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst, true)
        {
            std::memset(m_buffer.mapped(), 0, count * sizeof(uint32_t));
        }

        void mark(Portal::Graphics::CommandBufferID cmd, size_t word) const
        {
            foundry().get_command_buffer(cmd).fillBuffer(m_buffer.buffer(), word * sizeof(uint32_t), sizeof(uint32_t), k_mark);
        }

        void copy(Portal::Graphics::CommandBufferID cmd, size_t from, size_t to) const
        {
            const vk::BufferCopy region { from * sizeof(uint32_t), to * sizeof(uint32_t), sizeof(uint32_t) };
            foundry().get_command_buffer(cmd).copyBuffer(m_buffer.buffer(), m_buffer.buffer(), region);
        }

        [[nodiscard]] uint32_t operator[](size_t word) const
        {
            uint32_t out = 0;
            std::memcpy(&out, static_cast<const std::byte*>(m_buffer.mapped()) + word * sizeof(uint32_t), sizeof(out));
            return out;
        }

        [[nodiscard]] size_t marked() const
        {
            size_t found = 0;
            for (size_t word = 0; word < m_count; ++word) {
                found += (*this)[word] == k_mark ? 1 : 0;
            }
            return found;
        }

    private:
        size_t m_count;
        RawVulkanBuffer m_buffer;
    };

    template <typename Fixture>
    class GpuDispatchPieceTest : public Fixture {
    protected:
        static uint64_t submissions()
        {
            const auto& manager = Fixture::backend()->get_command_manager();
            uint64_t total = 0;
            for (uint32_t timeline = 0; timeline < manager.timeline_count(); ++timeline) {
                total += manager.submitted_value(timeline);
            }
            return total;
        }
    };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(GpuDispatchPieceTest, HardwareOptions);

    TYPED_TEST(GpuDispatchPieceTest, PiecesGoTogetherInTheOrderTheyWerePushedAndNotTheOneTheyWereBegunIn)
    {
        constexpr size_t k_pieces = 32;
        const Words words(*this->backend(), k_pieces + 1);
        GpuDispatchRecorder recorder(true);
        std::vector<Piece> pieces(k_pieces);
        for (size_t i = k_pieces; i-- > 0;) {
            pieces[i] = recorder.begin_piece();
            words.copy(pieces[i]->command(), i, i + 1);
        }
        words.mark(recorder.command(), 0);
        for (const auto& piece : pieces) {
            recorder.push(piece);
        }

        const uint64_t before = this->submissions();
        EXPECT_TRUE(recorder.wait(*pieces.back()));
        EXPECT_EQ(this->submissions(), before + 1);
        EXPECT_EQ(words.marked(), k_pieces + 1);
    }

    TYPED_TEST(GpuDispatchPieceTest, NothingIsSubmittedUntilItIsAskedFor)
    {
        const Words words(*this->backend(), 1);
        GpuDispatchRecorder recorder(true);
        const uint64_t before = this->submissions();
        const auto piece = recorder.begin_piece();
        words.mark(piece->command(), 0);
        EXPECT_FALSE(recorder.is_open());
        recorder.push(piece);

        EXPECT_TRUE(recorder.is_open());
        EXPECT_FALSE(piece->is_submitted());
        EXPECT_FALSE(recorder.is_complete(*piece));
        EXPECT_EQ(this->submissions(), before);

        const auto fence = recorder.submit();
        EXPECT_NE(fence, Portal::Graphics::INVALID_FENCE);
        EXPECT_TRUE(piece->is_submitted());
        EXPECT_FALSE(recorder.is_open());
        foundry().wait_for_fence(fence);
        EXPECT_TRUE(recorder.is_complete(*piece));
        EXPECT_TRUE(recorder.is_complete(fence));
        EXPECT_TRUE(recorder.wait(*piece));
        EXPECT_EQ(this->submissions(), before + 1);
        EXPECT_EQ(words[0], k_mark);
    }

    TYPED_TEST(GpuDispatchPieceTest, CommandsAndPiecesTakeTurnsInOneSubmission)
    {
        const Words words(*this->backend(), 5);
        GpuDispatchRecorder recorder(true);
        const uint64_t before = this->submissions();

        words.mark(recorder.command(), 0);
        const auto first = recorder.begin_piece();
        words.copy(first->command(), 0, 1);
        recorder.push(first);
        words.copy(recorder.command(), 1, 2);
        const auto second = recorder.begin_piece();
        words.copy(second->command(), 2, 3);
        recorder.push(second);
        words.copy(recorder.command(), 3, 4);
        recorder.wait();

        EXPECT_EQ(words.marked(), 5U);
        EXPECT_EQ(this->submissions(), before + 1);
        EXPECT_TRUE(recorder.is_complete(*second));
    }

    TYPED_TEST(GpuDispatchPieceTest, WaitingForAPieceLeavesWhatWasBegunAfterItOpen)
    {
        const Words words(*this->backend(), 2);
        GpuDispatchRecorder recorder(true);
        const auto piece = recorder.begin_piece();
        words.mark(piece->command(), 0);
        recorder.push(piece);
        const auto open = recorder.command();

        EXPECT_TRUE(recorder.wait(*piece));
        EXPECT_EQ(words[0], k_mark);
        EXPECT_EQ(recorder.command(), open);
        words.copy(recorder.command(), 0, 1);
        EXPECT_EQ(words[1], 0U);

        recorder.wait();
        EXPECT_EQ(words[1], k_mark);
    }

    TYPED_TEST(GpuDispatchPieceTest, AReleaseWaitsForEverythingRecordedBeforeItWhereverItWasGiven)
    {
        const auto with_piece = std::make_shared<int>(0);
        const auto behind_piece = std::make_shared<int>(0);
        const auto behind_command = std::make_shared<int>(0);
        const auto count = [](const std::shared_ptr<int>& runs) { return [runs] { ++*runs; }; };

        GpuDispatchRecorder recorder(true);
        const auto piece = recorder.begin_piece();
        static_cast<void>(piece->command());
        piece->release_after(count(with_piece));
        recorder.push(piece);
        recorder.release_after(count(behind_piece));
        static_cast<void>(recorder.command());
        recorder.release_after(count(behind_command));
        flush_retired_resources();
        EXPECT_EQ(*with_piece + *behind_piece + *behind_command, 0);

        EXPECT_TRUE(recorder.wait(*piece));
        flush_retired_resources();
        EXPECT_EQ(*with_piece, 1);
        EXPECT_EQ(*behind_piece, 1);
        EXPECT_EQ(*behind_command, 0) << "the commands it waits for are still open";

        recorder.wait();
        flush_retired_resources();
        EXPECT_EQ(*behind_command, 1);

        recorder.release_after(count(behind_command));
        flush_retired_resources();
        EXPECT_EQ(*behind_command, 2);
        EXPECT_FALSE(recorder.is_open());
    }

    TYPED_TEST(GpuDispatchPieceTest, APieceThatIsDroppedNeverRunsAndLetsGoOfWhatItHeld)
    {
        const Words words(*this->backend(), 1);
        const auto released = std::make_shared<int>(0);
        GpuDispatchRecorder recorder(true);
        Portal::Graphics::CommandBufferID command {};
        {
            const auto piece = recorder.begin_piece();
            command = piece->command();
            words.mark(command, 0);
            piece->release_after([released] { ++*released; });
        }
        recorder.wait();
        flush_retired_resources();

        EXPECT_EQ(words[0], 0U);
        EXPECT_EQ(*released, 1);
        EXPECT_FALSE(foundry().get_command_buffer(command));
    }

    TYPED_TEST(GpuDispatchPieceTest, APieceWithNothingRecordedIsCompleteOnceItIsReached)
    {
        GpuDispatchRecorder recorder(true);
        const uint64_t before = this->submissions();
        const auto piece = recorder.begin_piece();
        recorder.push(piece);

        EXPECT_FALSE(recorder.is_complete(*piece));
        EXPECT_TRUE(recorder.wait(*piece));
        EXPECT_TRUE(recorder.is_complete(*piece));
        EXPECT_EQ(this->submissions(), before);
    }

    TYPED_TEST(GpuDispatchPieceTest, AFailedSubmissionLetsEveryReaderGoAndTheNextOneRuns)
    {
        const Words words(*this->backend(), 1);
        GpuDispatchRecorder recorder(true);
        const auto released = std::make_shared<int>(0);
        const auto broken = recorder.begin_piece();
        foundry().submit_and_wait(broken->command());
        broken->release_after([released] { ++*released; });
        recorder.push(broken);

        std::atomic<size_t> let_go { 0 };
        run_threads_together(4, [&](size_t) {
            if (!recorder.wait(*broken)) {
                ++let_go;
            }
        });
        EXPECT_EQ(let_go.load(), 4U);
        EXPECT_TRUE(broken->has_failed());
        EXPECT_FALSE(broken->is_submitted());
        EXPECT_TRUE(recorder.is_complete(*broken));
        flush_retired_resources();
        EXPECT_EQ(*released, 1);

        const auto next = recorder.begin_piece();
        words.mark(next->command(), 0);
        recorder.push(next);
        EXPECT_TRUE(recorder.wait(*next));
        EXPECT_EQ(words[0], k_mark);
    }

    TYPED_TEST(GpuDispatchPieceTest, APieceIsRefusedWhereItDoesNotBelong)
    {
        GpuDispatchRecorder isolated(true);
        GpuDispatchRecorder other(true);
        GpuDispatchRecorder shared(false);
        const auto piece = isolated.begin_piece();

        EXPECT_THROW(shared.push(piece), std::invalid_argument);
        EXPECT_FALSE(isolated.wait(*piece)) << "a piece nobody pushed must not be waited for";
        isolated.push(piece);
        EXPECT_FALSE(other.wait(*piece));
        EXPECT_TRUE(isolated.wait(*piece));
    }

    TYPED_TEST(GpuDispatchPieceTest, DestroyingARecorderRunsThePiecesItHolds)
    {
        const Words words(*this->backend(), 1);
        Piece piece;
        {
            GpuDispatchRecorder recorder(true);
            piece = recorder.begin_piece();
            words.mark(piece->command(), 0);
            recorder.push(piece);
        }
        EXPECT_TRUE(piece->is_submitted());
        EXPECT_EQ(words[0], k_mark);
    }

    TYPED_TEST(GpuDispatchPieceTest, OneSubmissionWaitsForWhatEveryBufferInItWaitsFor)
    {
        using CommandType = Portal::Graphics::ShaderFoundry::CommandBufferType;
        auto& foundry = GpuDispatch::foundry();
        const auto& manager = this->backend()->get_command_manager();
        const uint32_t graphics = manager.timeline_index(foundry.get_graphics_queue());
        if (graphics == manager.timeline_index(foundry.get_compute_queue())) {
            GTEST_SKIP() << "the device has no compute queue of its own";
        }

        const uint64_t submitted = manager.submitted_value(graphics);
        const auto first = foundry.begin_commands(CommandType::COMPUTE);
        const auto second = foundry.begin_commands(CommandType::COMPUTE);
        foundry.wait_on(first, { .timeline = graphics, .value = submitted + 2 }, vk::PipelineStageFlagBits2::eAllCommands);
        foundry.wait_on(second, { .timeline = graphics, .value = submitted + 1 }, vk::PipelineStageFlagBits2::eAllCommands);
        const auto fence = foundry.submit_async(std::array { first, second });
        EXPECT_NE(fence, Portal::Graphics::INVALID_FENCE);
        const auto point = foundry.fence_point(fence);

        foundry.submit_and_wait(foundry.begin_commands(CommandType::GRAPHICS));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_FALSE(foundry.is_complete(point)) << "the later of the two waits was dropped";

        foundry.submit_and_wait(foundry.begin_commands(CommandType::GRAPHICS));
        foundry.wait_for(point);
        EXPECT_TRUE(foundry.is_complete(point));
        foundry.release_fence(fence);
    }

    TYPED_TEST(GpuDispatchPieceTest, ThreadsThatRecordWaitAndReleaseOnOneRecorderKeepEveryDependency)
    {
        constexpr size_t k_threads = 8;
        constexpr size_t k_each = 60;
        constexpr size_t k_total = k_threads * k_each;
        const Words words(*this->backend(), k_total + 1);
        GpuDispatchRecorder recorder(true);
        const auto first = recorder.begin_piece();
        words.mark(first->command(), 0);
        recorder.push(first);

        const auto released = std::make_shared<std::atomic<size_t>>(0);
        std::atomic<size_t> latest { 0 };
        std::atomic<size_t> wrong { 0 };
        const uint64_t before = this->submissions();

        run_threads_together(k_threads, [&](size_t thread) {
            for (size_t i = 0; i < k_each; ++i) {
                const size_t word = 1 + thread * k_each + i;
                const auto piece = recorder.begin_piece();
                words.copy(piece->command(), latest.load(), word);
                piece->release_after([released] { ++*released; });
                recorder.push(piece);
                latest.store(word);

                if ((thread + i) % 3 == 0) {
                    if (!recorder.wait(*piece) || words[word] != k_mark) {
                        ++wrong;
                    }
                } else if ((thread + i) % 7 == 0) {
                    const auto fence = recorder.submit();
                    if (!piece->is_submitted() || fence == Portal::Graphics::INVALID_FENCE) {
                        ++wrong;
                    }
                } else if ((thread + i) % 5 == 0) {
                    recorder.release_after([released] { ++*released; });
                }
            }
        });
        recorder.wait();
        flush_retired_resources();

        size_t extra = 0;
        for (size_t thread = 0; thread < k_threads; ++thread) {
            for (size_t i = 0; i < k_each; ++i) {
                extra += (thread + i) % 3 != 0 && (thread + i) % 7 != 0 && (thread + i) % 5 == 0 ? 1 : 0;
            }
        }
        EXPECT_EQ(wrong.load(), 0U);
        EXPECT_EQ(words.marked(), k_total + 1);
        EXPECT_EQ(released->load(), k_total + extra);
        EXPECT_LE(this->submissions() - before, k_total + 2);
    }

} // namespace
} // namespace MayaFlux::Test
