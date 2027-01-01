#pragma once

#include "MayaFlux/Portal/Graphics/CommandRelay.hpp"

namespace MayaFlux::Test {

/**
 * @brief Counts the command buffers begun since it was made that are still kept.
 *
 * IDs are handed out in order, so it asks for every one between two of its own.
 * A holder that never lets go of a finished submission shows up as a count that
 * grows with the work done.
 */
class LiveCommands {
public:
    LiveCommands()
        : m_first(pass_one())
    {
    }

    /** @brief Waits for everything submitted, lets finished buffers be collected, and counts the rest. */
    [[nodiscard]] size_t count() const
    {
        auto& relay = Portal::Graphics::get_command_relay();
        relay.wait_submitted();
        const auto last = pass_one();
        size_t kept = 0;
        for (auto id = m_first + 1; id < last; ++id) {
            kept += relay.get_command_buffer(id) ? 1 : 0;
        }
        return kept;
    }

private:
    static Portal::Graphics::CommandBufferID pass_one()
    {
        auto& relay = Portal::Graphics::get_command_relay();
        const auto id = relay.begin_commands(Portal::Graphics::CommandRelay::CommandBufferType::GRAPHICS);
        relay.submit_and_wait(id);
        return id;
    }

    Portal::Graphics::CommandBufferID m_first;
};

} // namespace MayaFlux::Test
