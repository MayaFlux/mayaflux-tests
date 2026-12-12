// NOLINTBEGIN
#pragma once

#define MAYAFLUX_LIVE
#include "MayaFlux/MayaFlux.hpp"

#include "MayaFlux/Host/Session.hpp"

#include "live_matrix.hpp"

/** MF_LIVE_INPUT opens one input channel, for live code that listens. */
void settings()
{
    if (std::getenv("MF_LIVE_INPUT")) {
        auto& stream = MayaFlux::Config::get_global_stream_info();
        stream.input.enabled = true;
        stream.input.channels = 1;
    }
}

/**
 * @brief The host run_live.py drives.
 *
 * MF_LIVE_PORT serves live code on that TCP port, so the same client works on
 * every platform. Without it the session uses the default socket.
 * MF_LIVE_MATRIX runs the type matrix and exits.
 */
void compose()
{
    if (const char* port = std::getenv("MF_LIVE_PORT")) {
        Host::start_session(Lila::TcpAddress { .port = std::atoi(port) });
    } else {
        Host::start_session();
    }

    if (std::getenv("MF_LIVE_MATRIX")) {
        hc::run_live_matrix();
        hc::run_stop_check();
        std::thread([] {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            MayaFlux::Unblock();
        }).detach();
    }
}
// NOLINTEND
