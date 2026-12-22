#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/Staging/DataWriteProcessor.hpp"
#include "MayaFlux/Buffers/VKBuffer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    std::shared_ptr<Buffers::VKBuffer> unallocated_buffer()
    {
        return std::make_shared<Buffers::VKBuffer>(
            64, Buffers::VKBuffer::Usage::STAGING, Kakshya::DataModality::UNKNOWN);
    }

}

TEST(DataWriteQueueTest, AQueuedWriteReleasesItsTargetOnceItHasRun)
{
    auto processor = std::make_shared<Buffers::DataWriteProcessor>();
    const auto attached = unallocated_buffer();

    for (int round = 0; round < 3; ++round) {
        std::vector<std::weak_ptr<Buffers::VKBuffer>> targets;
        for (int i = 0; i < 40; ++i) {
            auto target = unallocated_buffer();
            targets.emplace_back(target);
            processor->write_buffer(std::move(target), Kakshya::DataVariant(std::vector<uint8_t>(16, 1)));
        }
        EXPECT_FALSE(targets.front().expired()) << "round " << round;

        processor->process(attached);

        for (size_t i = 0; i < targets.size(); ++i) {
            EXPECT_TRUE(targets[i].expired()) << "round " << round << " write " << i << " is still held";
        }
    }
}

}
