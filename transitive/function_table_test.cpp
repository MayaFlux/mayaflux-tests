#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/described_call_support.hpp"
#include "MayaFlux/Transitive/Reflect/CallTrail.hpp"
#include "MayaFlux/Transitive/Reflect/FunctionTable.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using FunctionTableVoices = std::map<std::string, std::shared_ptr<DescribedCallVoice>, std::less<>>;

    struct ConfiguredHost {
        std::vector<int> parts;
        Reflect::CallTrail<ConfiguredHost, int> held;

        void configure(Reflect::FunctionCall call, const std::function<void(ConfiguredHost&)>& apply)
        {
            held.run(*this, std::move(call), apply, [this] { return parts; });
        }

        [[nodiscard]] const std::vector<Reflect::FunctionCall>& configurations() const { return held.calls(); }
    };

}

TEST(FunctionTable, MakesWhatACallNamesWithItsArguments)
{
    Reflect::FunctionTable<> calls;
    calls.expose<&described_call_scaled>();
    std::string error;

    const auto defaulted = calls.make<std::function<int()>>({ "described_call_scaled", { { "value", "4" } } }, error);
    const auto given = calls.make<std::function<int()>>(
        { "described_call_scaled", { { "value", "4" }, { "scale", "10" } } }, error);

    ASSERT_TRUE(defaulted && given) << error;
    EXPECT_EQ((*defaulted)(), 8);
    EXPECT_EQ((*given)(), 40);
}

TEST(FunctionTable, ArgumentsReferIntoTheCallersTables)
{
    Reflect::FunctionTable<FunctionTableVoices> calls;
    calls.expose<&described_call_route>("route");
    const FunctionTableVoices voices { { "low", std::make_shared<DescribedCallVoice>(DescribedCallVoice { "bass" }) } };
    std::string error;

    const auto made = calls.make<std::string>(
        { "route", { { "count", "1" }, { "gain", "1" }, { "voice", "low" } } }, error, voices);

    EXPECT_EQ(made, "1 10 bass none") << error;
}

TEST(FunctionTable, RefusesUnknownNamesOtherTypesAndBadArguments)
{
    Reflect::FunctionTable<> calls;
    calls.expose<&described_call_scaled>("scaled");
    std::string error;

    EXPECT_FALSE(calls.make<std::function<int()>>({ "absent", {} }, error));
    EXPECT_NE(error.find("no function named absent"), std::string::npos);

    EXPECT_FALSE(calls.make<std::string>({ "scaled", { { "value", "1" } } }, error));
    EXPECT_NE(error.find("does not make"), std::string::npos);

    EXPECT_FALSE(calls.make<std::function<int()>>({ "scaled", {} }, error));
    EXPECT_NE(error.find("needs value"), std::string::npos);
}

TEST(FunctionTable, MergesUnderAPrefix)
{
    Reflect::FunctionTable<> first;
    Reflect::FunctionTable<> second;
    second.expose<&described_call_scaled>("scaled");
    std::string error;

    ASSERT_TRUE(first.merge(second, "other.", error)) << error;

    EXPECT_EQ(first.names(), std::vector<std::string> { "other.scaled" });
}

TEST(FunctionCall, ARecordWritesACallAndGivesTheSameCallBack)
{
    const Reflect::FunctionCall call { "scaled", { { "value", "4" }, { "scale", "10" } } };
    const auto record = Reflect::record_of(call);

    EXPECT_EQ(record.name, "scaled");
    EXPECT_EQ(record.arguments.size(), 2U);
    EXPECT_EQ(Reflect::call_of(record), call);
    EXPECT_EQ(Reflect::call_of(Reflect::record_of({})), Reflect::FunctionCall {});

    const auto records = Reflect::records_of({ call, { "plain", {} } });
    ASSERT_EQ(records.size(), 2U);
    EXPECT_EQ(records[1].name, "plain");
    EXPECT_TRUE(records[1].arguments.empty());
    EXPECT_TRUE(Reflect::Described<Reflect::CallRecord>);
}

TEST(CallTrail, KeepsEachCallInOrderAndMarksOnlyWhatARunAdded)
{
    ConfiguredHost host;
    host.parts = { 1 };

    host.configure({ "first", {} }, [](ConfiguredHost& h) { h.parts.push_back(2); });
    host.configure({ "second", { { "n", "1" } } }, [](ConfiguredHost& h) { h.parts.push_back(3); h.parts.push_back(4); });
    host.configure({ "none", {} }, [](ConfiguredHost&) { });

    ASSERT_EQ(host.configurations().size(), 3U);
    EXPECT_EQ(host.configurations()[0].first, "first");
    EXPECT_EQ(host.configurations()[2].first, "none");
    EXPECT_FALSE(host.held.made(1));
    EXPECT_TRUE(host.held.made(2));
    EXPECT_TRUE(host.held.made(4));
    EXPECT_FALSE(host.held.made(5));
}

TEST(CallTrail, ASharedThingARunMadeIsNeitherKeptAliveNorTakenForALaterOne)
{
    struct SharedHost {
        std::vector<std::shared_ptr<int>> parts;
        Reflect::CallTrail<SharedHost, std::weak_ptr<int>> held;
    };
    SharedHost host;
    host.held.run(host, { "part", {} }, [](SharedHost& h) { h.parts.push_back(std::make_shared<int>(1)); }, [&host] { return host.parts; });
    const std::weak_ptr<int> made = host.parts.front();
    ASSERT_TRUE(host.held.made(host.parts.front()));

    host.parts.clear();

    EXPECT_TRUE(made.expired());
    for (int i = 0; i < 64; ++i) {
        host.parts.push_back(std::make_shared<int>(1));
        EXPECT_FALSE(host.held.made(host.parts.back())) << i;
    }
}

TEST(CallTrail, FollowedItRunsOnlyTheCallsTheHostLacksAndCanMake)
{
    ConfiguredHost host;
    host.configure({ "held", {} }, [](ConfiguredHost& h) { h.parts.push_back(1); });

    const std::vector<Reflect::CallRecord> saved {
        { .name = "held", .arguments = {} },
        { .name = "added", .arguments = { { "n", "7" } } },
        { .name = "unknown", .arguments = {} },
    };
    std::vector<std::string> asked;
    Reflect::follow_trail(host, saved, [&asked](const Reflect::CallRecord& record)
            -> std::optional<std::function<void(ConfiguredHost&)>> {
        asked.push_back(record.name);
        if (record.name == "added") {
            return [](ConfiguredHost& h) { h.parts.push_back(7); };
        }
        return std::nullopt;
    });

    EXPECT_EQ(asked, (std::vector<std::string> { "added", "unknown" }));
    ASSERT_EQ(host.configurations().size(), 2U);
    EXPECT_EQ(host.configurations()[1], (Reflect::FunctionCall { "added", { { "n", "7" } } }));
    EXPECT_EQ(host.parts, (std::vector<int> { 1, 7 }));
    EXPECT_TRUE(host.held.made(7));
}

}
