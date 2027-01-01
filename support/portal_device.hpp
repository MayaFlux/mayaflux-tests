#pragma once

#include "MayaFlux/Portal/Graphics/CommandRelay.hpp"
#include "MayaFlux/Portal/Graphics/ShaderFoundry.hpp"

namespace MayaFlux::Test {

/** @brief Start what Portal::Graphics records with on a backend, in the order it does. */
[[nodiscard]] inline bool start_portal_device(const std::shared_ptr<Core::VulkanBackend>& backend)
{
    return Portal::Graphics::get_shader_foundry().initialize(backend)
        && Portal::Graphics::get_command_relay().initialize(backend);
}

/** @brief End it in the opposite order. What was built on it has to have ended before. */
inline void end_portal_device()
{
    Portal::Graphics::get_command_relay().shutdown();
    Portal::Graphics::get_shader_foundry().shutdown();
}

} // namespace MayaFlux::Test
