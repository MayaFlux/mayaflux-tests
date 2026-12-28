#pragma once

#include "MayaFlux/Kriya/Awaiters/GetPromise.hpp"
#include "MayaFlux/Kriya/Chain.hpp"
#include "MayaFlux/Nexus/Wiring.hpp"
#include "MayaFlux/Transitive/Reflect/Describe.hpp"
#include "MayaFlux/Vruta/Routine.hpp"

namespace MayaFlux::Test {

/** @brief What the functions made below added up when they ran. */
inline int& state_call_total()
{
    static int total = 0;
    return total;
}

/** @brief An influence that adds its amount. */
inline std::function<void(const Nexus::InfluenceContext&)> state_call_influence(int amount)
{
    return [amount](const Nexus::InfluenceContext&) { state_call_total() += amount; };
}

/** @brief A plain callback that adds its amount. */
inline std::function<void()> state_call_note(int amount)
{
    return [amount] { state_call_total() += amount; };
}

/** @brief A scroll function that adds its amount. */
inline std::function<void(double, double)> state_call_scrolled(int amount)
{
    return [amount](double, double) { state_call_total() += amount; };
}

/** @brief A condition that holds once the total has reached its amount. */
inline std::function<bool()> state_call_reached(int amount)
{
    return [amount] { return state_call_total() >= amount; };
}

/** @brief A script that adds its amount and fires, twice. */
inline Nexus::Wiring::Script state_call_script(int amount)
{
    return [amount](Kriya::EventChain& steps, const std::function<void()>& fire) {
        steps.then([amount] { state_call_total() += amount; }).then(fire).times(2);
    };
}

/** @brief How much the routines made by state_call_worker added, on their worker. */
inline std::atomic<int>& state_call_worked()
{
    static std::atomic<int> total { 0 };
    return total;
}

/** @brief A factory of a worker routine that adds its amount. */
inline Nexus::Wiring::FreeFactory state_call_worker(int amount)
{
    return [amount]() -> Vruta::FreeRoutine {
        std::ignore = co_await Kriya::GetFreePromise {};
        state_call_worked().fetch_add(amount);
    };
}

/** @brief A setup that adds a typed influence delivering its amount. */
inline std::function<void(Nexus::Agent&)> state_call_typed(int amount)
{
    return [amount](Nexus::Agent& agent) {
        agent.add_influence<int>([amount](const Nexus::InfluenceContext&) { return amount; })
            ->add_target([](const int& value) { state_call_total() += value; });
    };
}

}

MF_DESCRIBE_FUNCTION(&MayaFlux::Test::state_call_typed)
MF_DESCRIBE_FUNCTION(&MayaFlux::Test::state_call_influence)
MF_DESCRIBE_FUNCTION(&MayaFlux::Test::state_call_note)
MF_DESCRIBE_FUNCTION(&MayaFlux::Test::state_call_reached)
MF_DESCRIBE_FUNCTION(&MayaFlux::Test::state_call_script)
MF_DESCRIBE_FUNCTION(&MayaFlux::Test::state_call_scrolled)
MF_DESCRIBE_FUNCTION(&MayaFlux::Test::state_call_worker)

#include "state_call_support.signatures.hpp"
