#include "gtest/gtest.h"
#include "../support/registered_rates.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Nodes/Conduit/Constant.hpp"
#include "MayaFlux/Nodes/Generators/Impulse.hpp"
#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Nodes/Network/DuctNetwork.hpp"
#include "MayaFlux/Nodes/Network/ModalNetwork.hpp"
#include "MayaFlux/Nodes/Network/ParticleNetwork.hpp"
#include "MayaFlux/Nodes/Network/ResonatorNetwork.hpp"
#include "MayaFlux/Nodes/Network/WaveguideNetwork.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nodes::Network::DuctNetwork;
    using Nodes::Network::ModalNetwork;
    using Nodes::Network::NodeNetwork;
    using Nodes::Network::ResonatorNetwork;
    using Nodes::Network::WaveguideNetwork;

    std::vector<double> rendered(NodeNetwork& network, unsigned int samples)
    {
        network.process_batch(samples);
        return network.get_audio_buffer().value_or(std::vector<double> {});
    }

    /** The lag at which a sound best repeats, looked for around the one expected. */
    double period_near(const std::vector<double>& sound, double expected)
    {
        double best = 0.0;
        double at = 0.0;
        for (auto lag = static_cast<size_t>(expected * 0.8); lag <= static_cast<size_t>(expected * 1.25); ++lag) {
            double sum = 0.0;
            for (size_t n = 0; n + lag < sound.size(); ++n) {
                sum += sound[n] * sound[n + lag];
            }
            if (sum > best) {
                best = sum;
                at = static_cast<double>(lag);
            }
        }
        return at;
    }

    class NetworkStartingRateTest : public ::testing::TestWithParam<uint32_t> {
    protected:
        RegisteredRates registered { GetParam(), 90 };
        double rate { static_cast<double>(GetParam()) };
    };

    TEST_P(NetworkStartingRateTest, AStringSoundsAtItsFrequency)
    {
        for (const double frequency : { 110.0, 220.0 }) {
            SCOPED_TRACE(frequency);
            WaveguideNetwork string(WaveguideNetwork::WaveguideType::STRING, frequency);
            EXPECT_EQ(string.get_sample_rate(), GetParam());
            string.set_exciter_type(WaveguideNetwork::ExciterType::IMPULSE);
            string.pluck(0.5, 1.0);
            const auto sound = rendered(string, 8192);
            ASSERT_EQ(sound.size(), 8192U);
            EXPECT_NEAR(period_near(sound, rate / frequency), rate / frequency, 2.0);
        }
    }

    TEST_P(NetworkStartingRateTest, ADuctHasTheGridOfItsRate)
    {
        const std::vector<double> radii { 0.0075, 0.0075, 0.015 };
        const auto widening = [](double x) { return 0.006 + 0.01 * x; };

        EXPECT_EQ(DuctNetwork(0.6, 0.0075).get_node_count(), DuctNetwork(0.6, 0.0075, rate).get_node_count());
        EXPECT_EQ(DuctNetwork(0.6, radii).get_node_count(), DuctNetwork(0.6, radii, rate).get_node_count());
        EXPECT_EQ(DuctNetwork(0.6, widening).get_node_count(), DuctNetwork(0.6, widening, rate).get_node_count());
        EXPECT_EQ(DuctNetwork(0.6, 0.0075).get_sample_rate(), GetParam());
    }

    TEST_P(NetworkStartingRateTest, AModeDecaysAndSoundsInSeconds)
    {
        const ModalNetwork network(2, 440.0, ModalNetwork::Spectrum::HARMONIC, 2.0);
        for (size_t n = 0; n < 2; ++n) {
            const auto& mode = network.get_mode(n);
            EXPECT_DOUBLE_EQ(mode.decay_coefficient, std::exp(-1.0 / (2.0 * rate)));
            EXPECT_EQ(mode.oscillator->get_sample_rate(), GetParam());
        }
    }

    TEST_P(NetworkStartingRateTest, AResonatorRingsAtItsFrequency)
    {
        ResonatorNetwork network(std::vector<double> { 1200.0 }, std::vector<double> { 60.0 });
        network.set_exciter(std::make_shared<Nodes::Generator::Impulse>(0.5F));
        const auto sound = rendered(network, 4096);
        size_t crossings = 0;
        for (size_t n = 1; n < sound.size(); ++n) {
            crossings += (sound[n - 1] < 0.0) != (sound[n] < 0.0) ? 1 : 0;
        }
        EXPECT_NEAR(static_cast<double>(crossings) * 0.5 * rate / static_cast<double>(sound.size() - 1), 1200.0, 24.0);
    }

    TEST_P(NetworkStartingRateTest, ARateGivenToTheNetworkCountsOverTheRegisteredOne)
    {
        EXPECT_EQ(WaveguideNetwork(WaveguideNetwork::WaveguideType::STRING, 110.0, 8000.0).get_sample_rate(), 8000U);
        EXPECT_EQ(DuctNetwork(0.6, 0.0075, 32000.0).get_sample_rate(), 32000U);
    }

    TEST_P(NetworkStartingRateTest, AFrameAdvancesANetworkByOneFrameOfTheRegisteredRate)
    {
        const Nodes::Network::ParticleNetwork network(4);
        EXPECT_EQ(network.get_frame_rate(), 90U);
        EXPECT_FLOAT_EQ(network.get_timestep(), 1.0F / 90.0F);
    }

    TEST_P(NetworkStartingRateTest, RegisteringWithAManagerOfTheSameRateChangesNothing)
    {
        const auto sound_of = [this](bool put) {
            const auto string = std::make_shared<WaveguideNetwork>(WaveguideNetwork::WaveguideType::STRING, 110.0);
            Nodes::NodeGraphManager manager { GetParam(), 512, 90 };
            if (put) {
                manager.add_network(string, Nodes::ProcessingToken::AUDIO_RATE);
            }
            string->set_exciter_type(WaveguideNetwork::ExciterType::IMPULSE);
            string->pluck(0.5, 1.0);
            return rendered(*string, 2048);
        };
        EXPECT_EQ(sound_of(true), sound_of(false));
    }

    INSTANTIATE_TEST_SUITE_P(Rates, NetworkStartingRateTest, ::testing::Values(44100U, 48000U, 96000U));

}
}
