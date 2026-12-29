#pragma once

#include "MayaFlux/Nodes/NodeSpec.hpp"

namespace MayaFlux::Test {

/** Puts back the rates new nodes start at, which a node graph manager or a test has moved. */
struct RegisteredRates {
    RegisteredRates() = default;
    explicit RegisteredRates(uint32_t sample, uint32_t frame = 60)
    {
        Nodes::s_registered_sample_rate = sample;
        Nodes::s_registered_frame_rate = frame;
    }
    ~RegisteredRates()
    {
        Nodes::s_registered_sample_rate = sample_before;
        Nodes::s_registered_frame_rate = frame_before;
    }
    RegisteredRates(const RegisteredRates&) = delete;
    RegisteredRates& operator=(const RegisteredRates&) = delete;

    uint32_t sample_before { Nodes::s_registered_sample_rate };
    uint32_t frame_before { Nodes::s_registered_frame_rate };
};

}
