#include "../../support/test_metadata.hpp"
#include "../../support/vulkan_test_support.hpp"

#include "MayaFlux/Portal/Forma/Plot/SeriesSource.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

class SeriesStorageTest : public VulkanDeviceTest { };

TEST_F(SeriesStorageTest, DropsWhatDoesNotFitAndRefusesWhatCannotBeAddressedOrRead)
{
    Portal::Forma::Plot::SeriesStorage small(64, Kakshya::GpuDataFormat::FLOAT32);
    const std::vector<double> values(100, 0.5);

    EXPECT_EQ(small.write(values), 64U);
    EXPECT_EQ(small.write(values, 60), 4U);
    EXPECT_EQ(small.write(values, 64), 0U);
    EXPECT_EQ(small.write({}, 0), 0U);
    EXPECT_THROW(Portal::Forma::Plot::SeriesStorage(0, Kakshya::GpuDataFormat::FLOAT32), std::invalid_argument);
    EXPECT_THROW(Portal::Forma::Plot::SeriesStorage(size_t { 1 } << 33, Kakshya::GpuDataFormat::FLOAT32), std::invalid_argument);
    EXPECT_THROW(Portal::Forma::Plot::SeriesStorage(8, Kakshya::GpuDataFormat::VEC3_F32), std::invalid_argument);
    EXPECT_THROW(Portal::Forma::Plot::SeriesStorage(8, Kakshya::GpuDataFormat::UINT8), std::invalid_argument);
}

TEST_F(SeriesStorageTest, ItsSourceCarriesTheShapeAndKeepsTheMemoryAfterTheOwnerLetsGo)
{
    auto storage = std::make_unique<Portal::Forma::Plot::SeriesStorage>(32, Kakshya::GpuDataFormat::VEC2_U32);
    const auto source = storage->source();
    const std::weak_ptr<const void> held = source.hold;
    storage.reset();

    EXPECT_FALSE(held.expired());
    EXPECT_NE(source.address, 0U);
    EXPECT_EQ(source.records, 32U);
    EXPECT_EQ(source.width, 1U);
    EXPECT_EQ(source.format, Kakshya::GpuDataFormat::VEC2_U32);
}

} // namespace MayaFlux::Test
