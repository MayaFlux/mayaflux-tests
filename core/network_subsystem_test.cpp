#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include <chrono>
#include <future>
#include <string_view>
#include <thread>

#include <asio/ip/tcp.hpp>
#include <asio/ip/udp.hpp>
#include <asio/write.hpp>

#include "MayaFlux/Core/ProcessingArchitecture.hpp"
#include "MayaFlux/Core/Subsystems/NetworkSubsystem.hpp"
#include "MayaFlux/Portal/Network/Network.hpp"
#include "MayaFlux/Portal/Network/NetworkSink.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/NetworkService.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace std::chrono_literals;
    using Core::EndpointInfo;
    using Core::EndpointRole;
    using Core::EndpointState;
    using Core::GlobalNetworkConfig;
    using Core::NetworkSubsystem;
    using Core::NetworkTransport;

    template <typename Predicate>
    bool network_subsystem_eventually(Predicate predicate, std::chrono::milliseconds timeout = 3s)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate())
                return true;
            std::this_thread::sleep_for(1ms);
        }
        return predicate();
    }

    bool network_service_registered()
    {
        return Registry::BackendRegistry::instance().has_service<Registry::Service::NetworkService>();
    }

    uint16_t free_udp_port()
    {
        asio::io_context context;
        asio::ip::udp::socket socket(context, asio::ip::udp::endpoint(asio::ip::udp::v4(), 0));
        return socket.local_endpoint().port();
    }

    uint16_t free_tcp_port()
    {
        asio::io_context context;
        asio::ip::tcp::acceptor acceptor(context, asio::ip::tcp::endpoint(asio::ip::tcp::v4(), 0));
        return acceptor.local_endpoint().port();
    }

    struct NetCounters {
        int initialize { 0 };
        int start { 0 };
        int stop { 0 };
        int shutdown { 0 };
        std::vector<EndpointInfo> opened;
        std::vector<uint64_t> closed;
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> sent;
        std::vector<std::pair<uint64_t, std::string>> sent_to;
    };

    class FakeNetworkBackend : public Core::INetworkBackend {
    public:
        FakeNetworkBackend(NetworkTransport transport, std::shared_ptr<NetCounters> counters,
            bool initialize_succeeds = true)
            : m_transport(transport)
            , m_counters(std::move(counters))
            , m_initialize_succeeds(initialize_succeeds)
        {
        }

        bool initialize() override
        {
            ++m_counters->initialize;
            m_initialized = m_initialize_succeeds;
            return m_initialize_succeeds;
        }

        void start() override
        {
            ++m_counters->start;
            m_running = true;
        }

        void stop() override
        {
            ++m_counters->stop;
            m_running = false;
        }

        void shutdown() override
        {
            ++m_counters->shutdown;
            m_initialized = false;
            m_running = false;
        }

        [[nodiscard]] bool is_initialized() const override { return m_initialized; }
        [[nodiscard]] bool is_running() const override { return m_running; }
        [[nodiscard]] NetworkTransport get_transport() const override { return m_transport; }
        [[nodiscard]] std::string get_name() const override { return "Fake"; }
        [[nodiscard]] std::string get_version() const override { return "0"; }

        uint64_t open_endpoint(const EndpointInfo& info) override
        {
            m_counters->opened.push_back(info);
            if (fail_open)
                return 0;
            EndpointInfo stored = info;
            stored.state = EndpointState::OPEN;
            m_endpoints[info.id] = stored;
            return info.id;
        }

        void close_endpoint(uint64_t endpoint_id) override
        {
            m_counters->closed.push_back(endpoint_id);
            m_endpoints.erase(endpoint_id);
        }

        [[nodiscard]] EndpointState get_endpoint_state(uint64_t endpoint_id) const override
        {
            const auto it = m_endpoints.find(endpoint_id);
            return it == m_endpoints.end() ? EndpointState::CLOSED : it->second.state;
        }

        [[nodiscard]] std::vector<EndpointInfo> get_endpoints() const override
        {
            std::vector<EndpointInfo> result;
            for (const auto& [id, info] : m_endpoints)
                result.push_back(info);
            return result;
        }

        bool send(uint64_t endpoint_id, const uint8_t* data, size_t size) override
        {
            m_counters->sent.emplace_back(endpoint_id, std::vector<uint8_t>(data, data + size));
            return m_endpoints.contains(endpoint_id);
        }

        bool send_to(uint64_t endpoint_id, const uint8_t*, size_t,
            const std::string& address, uint16_t port) override
        {
            m_counters->sent_to.emplace_back(endpoint_id, address + ":" + std::to_string(port));
            return m_endpoints.contains(endpoint_id);
        }

        void set_receive_callback(Core::NetworkReceiveCallback callback) override { m_receive = std::move(callback); }
        void set_state_callback(Core::EndpointStateCallback callback) override { m_state = std::move(callback); }

        void set_endpoint_id_allocator(std::function<uint64_t()> allocator) override { m_allocator = std::move(allocator); }

        [[nodiscard]] size_t get_write_backlog(uint64_t endpoint_id) const override
        {
            const auto it = backlog.find(endpoint_id);
            return it == backlog.end() ? 0 : it->second;
        }

        bool set_control_lines(uint64_t endpoint_id, std::optional<bool> dtr, std::optional<bool> rts) override
        {
            control_calls.push_back({ endpoint_id, dtr, rts });
            return m_endpoints.contains(endpoint_id);
        }

        bool send_break(uint64_t endpoint_id) override
        {
            breaks.push_back(endpoint_id);
            return m_endpoints.contains(endpoint_id);
        }

        void transition(uint64_t endpoint_id, EndpointState previous, EndpointState current)
        {
            EndpointInfo info;
            info.id = endpoint_id;
            if (const auto it = m_endpoints.find(endpoint_id); it != m_endpoints.end()) {
                it->second.state = current;
                info = it->second;
            }
            if (m_state)
                m_state(info, previous, current);
        }

        struct ControlCall {
            uint64_t id {};
            std::optional<bool> dtr;
            std::optional<bool> rts;
        };

        std::unordered_map<uint64_t, size_t> backlog;
        std::vector<ControlCall> control_calls;
        std::vector<uint64_t> breaks;

        uint64_t accept(uint64_t listener_id)
        {
            EndpointInfo child;
            child.id = m_allocator ? m_allocator() : 0;
            child.transport = m_transport;
            child.state = EndpointState::OPEN;
            child.parent_id = listener_id;
            m_endpoints[child.id] = child;
            if (m_state)
                m_state(child, EndpointState::CLOSED, EndpointState::OPEN);
            return child.id;
        }

        void emit(uint64_t endpoint_id, const std::vector<uint8_t>& bytes, std::string_view sender)
        {
            if (m_receive)
                m_receive(endpoint_id, bytes.data(), bytes.size(), sender);
        }

        bool fail_open { false };

    private:
        NetworkTransport m_transport;
        std::shared_ptr<NetCounters> m_counters;
        bool m_initialize_succeeds;
        bool m_initialized { false };
        bool m_running { false };
        std::unordered_map<uint64_t, EndpointInfo> m_endpoints;
        Core::NetworkReceiveCallback m_receive;
        Core::EndpointStateCallback m_state;
        std::function<uint64_t()> m_allocator;
    };

    class NetworkSubsystemSubsystemRig {
    public:
        explicit NetworkSubsystemSubsystemRig(const GlobalNetworkConfig& network_config = {})
            : scheduler(std::make_shared<Vruta::TaskScheduler>(48000))
            , subsystem(network_config)
            , handle(nullptr, nullptr, scheduler, nullptr, nullptr, subsystem.get_tokens())
        {
        }

        NetworkSubsystemSubsystemRig(const NetworkSubsystemSubsystemRig&) = delete;
        NetworkSubsystemSubsystemRig& operator=(const NetworkSubsystemSubsystemRig&) = delete;
        NetworkSubsystemSubsystemRig(NetworkSubsystemSubsystemRig&&) = delete;
        NetworkSubsystemSubsystemRig& operator=(NetworkSubsystemSubsystemRig&&) = delete;

        ~NetworkSubsystemSubsystemRig() { subsystem.shutdown(); }

        void initialize() { subsystem.initialize(handle); }

        FakeNetworkBackend* add_fake(NetworkTransport transport, const std::shared_ptr<NetCounters>& counters)
        {
            auto backend = std::make_unique<FakeNetworkBackend>(transport, counters);
            auto* raw = backend.get();
            return subsystem.add_backend(std::move(backend)) ? raw : nullptr;
        }

        [[nodiscard]] static Registry::Service::NetworkService* service()
        {
            return Registry::BackendRegistry::instance().get_service<Registry::Service::NetworkService>();
        }

        std::shared_ptr<Vruta::TaskScheduler> scheduler;
        NetworkSubsystem subsystem;
        Core::SubsystemProcessingHandle handle;
    };

    EndpointInfo info_for(NetworkTransport transport, EndpointRole role = EndpointRole::BIDIRECTIONAL)
    {
        EndpointInfo info;
        info.transport = transport;
        info.role = role;
        return info;
    }

    struct Inbox {
        void push(std::vector<uint8_t> bytes)
        {
            std::scoped_lock lock(mutex);
            items.push_back(std::move(bytes));
        }

        [[nodiscard]] size_t size()
        {
            std::scoped_lock lock(mutex);
            return items.size();
        }

        std::mutex mutex;
        std::vector<std::vector<uint8_t>> items;
    };

    // ------------------------------------------------------------------
    // Construction and initialization
    // ------------------------------------------------------------------

    TEST(NetworkSubsystemTest, NewSubsystemIsIdleAndReportsItsTokens)
    {
        NetworkSubsystemSubsystemRig rig;

        EXPECT_FALSE(rig.subsystem.is_ready());
        EXPECT_FALSE(rig.subsystem.is_running());
        EXPECT_EQ(rig.subsystem.get_type(), Core::SubsystemType::NETWORK);
        EXPECT_EQ(rig.subsystem.get_processing_context_handle(), nullptr);
        EXPECT_EQ(rig.subsystem.get_tokens().Buffer, Buffers::ProcessingToken::EVENT_RATE);
        EXPECT_EQ(rig.subsystem.get_tokens().Node, Nodes::ProcessingToken::EVENT_RATE);
        EXPECT_EQ(rig.subsystem.get_tokens().Task, Vruta::ProcessingToken::EVENT_DRIVEN);
    }

    TEST(NetworkSubsystemTest, StartBeforeInitializeIsRejected)
    {
        NetworkSubsystemSubsystemRig rig;

        rig.subsystem.start();

        EXPECT_FALSE(rig.subsystem.is_running());
    }

    TEST(NetworkSubsystemTest, InitializeRegistersTheServiceAndTheNetworkPortal)
    {
        ASSERT_FALSE(network_service_registered());
        ASSERT_FALSE(Portal::Network::is_initialized());
        NetworkSubsystemSubsystemRig rig;

        rig.initialize();

        EXPECT_TRUE(rig.subsystem.is_ready());
        EXPECT_FALSE(rig.subsystem.is_running());
        EXPECT_EQ(rig.subsystem.get_processing_context_handle(), &rig.handle);
        EXPECT_TRUE(network_service_registered());
        EXPECT_TRUE(Portal::Network::is_initialized());
        EXPECT_TRUE(rig.subsystem.get_backends().empty());
    }

    TEST(NetworkSubsystemTest, ConfigFlagsCreateTheMatchingBackends)
    {
        GlobalNetworkConfig config;
        config.udp.enabled = true;
        config.tcp.enabled = true;
        config.uds.enabled = true;
        NetworkSubsystemSubsystemRig rig(config);

        rig.initialize();

        EXPECT_EQ(rig.subsystem.get_backends().size(), 3U);
        ASSERT_NE(rig.subsystem.get_backend(NetworkTransport::UDP), nullptr);
        ASSERT_NE(rig.subsystem.get_backend(NetworkTransport::TCP), nullptr);
        ASSERT_NE(rig.subsystem.get_backend(NetworkTransport::UDS), nullptr);
        EXPECT_EQ(rig.subsystem.get_backend(NetworkTransport::UDP)->get_transport(), NetworkTransport::UDP);
        EXPECT_EQ(rig.subsystem.get_backend(NetworkTransport::TCP)->get_transport(), NetworkTransport::TCP);
        EXPECT_EQ(rig.subsystem.get_backend(NetworkTransport::UDS)->get_transport(), NetworkTransport::UDS);
    }

    TEST(NetworkSubsystemTest, SharedMemoryConfigCreatesNoBackend)
    {
        GlobalNetworkConfig config;
        config.shared_memory.enabled = true;
        NetworkSubsystemSubsystemRig rig(config);

        rig.initialize();

        EXPECT_TRUE(rig.subsystem.is_ready());
        EXPECT_TRUE(rig.subsystem.get_backends().empty());
        EXPECT_EQ(rig.subsystem.get_backend(NetworkTransport::SHARED_MEMORY), nullptr);
    }

    // ------------------------------------------------------------------
    // Backend management
    // ------------------------------------------------------------------

    TEST(NetworkSubsystemTest, AddBackendRejectsNull)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();

        EXPECT_FALSE(rig.subsystem.add_backend(nullptr));
        EXPECT_TRUE(rig.subsystem.get_backends().empty());
    }

    TEST(NetworkSubsystemTest, AddBackendInitializesAndRegistersTheBackend)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();

        auto* backend = rig.add_fake(NetworkTransport::UDP, counters);

        ASSERT_NE(backend, nullptr);
        EXPECT_EQ(counters->initialize, 1);
        EXPECT_EQ(rig.subsystem.get_backend(NetworkTransport::UDP), backend);
        ASSERT_EQ(rig.subsystem.get_backends().size(), 1U);
        EXPECT_EQ(rig.subsystem.get_backends().front(), backend);
    }

    TEST(NetworkSubsystemTest, AddBackendRejectsADuplicateTransportWithoutInitializingIt)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto first_counters = std::make_shared<NetCounters>();
        auto second_counters = std::make_shared<NetCounters>();
        auto* first = rig.add_fake(NetworkTransport::UDP, first_counters);
        ASSERT_NE(first, nullptr);

        EXPECT_EQ(rig.add_fake(NetworkTransport::UDP, second_counters), nullptr);

        EXPECT_EQ(second_counters->initialize, 0);
        EXPECT_EQ(rig.subsystem.get_backend(NetworkTransport::UDP), first);
    }

    TEST(NetworkSubsystemTest, AddBackendRejectsABackendThatFailsToInitialize)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();

        const bool added = rig.subsystem.add_backend(
            std::make_unique<FakeNetworkBackend>(NetworkTransport::UDP, counters, false));

        EXPECT_FALSE(added);
        EXPECT_EQ(counters->initialize, 1);
        EXPECT_EQ(rig.subsystem.get_backend(NetworkTransport::UDP), nullptr);
    }

    // ------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------

    TEST(NetworkSubsystemTest, StartAndStopDriveEveryBackend)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto udp = std::make_shared<NetCounters>();
        auto tcp = std::make_shared<NetCounters>();
        rig.add_fake(NetworkTransport::UDP, udp);
        rig.add_fake(NetworkTransport::TCP, tcp);

        rig.subsystem.start();
        EXPECT_TRUE(rig.subsystem.is_running());
        EXPECT_EQ(udp->start, 1);
        EXPECT_EQ(tcp->start, 1);

        rig.subsystem.stop();
        EXPECT_FALSE(rig.subsystem.is_running());
        EXPECT_EQ(udp->stop, 1);
        EXPECT_EQ(tcp->stop, 1);
    }

    TEST(NetworkSubsystemTest, StartAndStopAreIdempotent)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        rig.add_fake(NetworkTransport::UDP, counters);

        EXPECT_NO_THROW(rig.subsystem.stop());
        EXPECT_EQ(counters->stop, 0);

        rig.subsystem.start();
        rig.subsystem.start();
        EXPECT_EQ(counters->start, 1);

        rig.subsystem.stop();
        rig.subsystem.stop();
        EXPECT_EQ(counters->stop, 1);
    }

    TEST(NetworkSubsystemTest, PauseLeavesTheBackendsUpAndStopStillClosesThem)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        rig.add_fake(NetworkTransport::UDP, counters);
        rig.subsystem.start();

        rig.subsystem.pause();
        EXPECT_FALSE(rig.subsystem.is_running());
        EXPECT_EQ(counters->stop, 0);

        rig.subsystem.resume();
        EXPECT_TRUE(rig.subsystem.is_running());

        rig.subsystem.pause();
        rig.subsystem.stop();
        EXPECT_FALSE(rig.subsystem.is_running());
        EXPECT_EQ(counters->stop, 1);
    }

    TEST(NetworkSubsystemTest, ShutdownReleasesBackendsServiceAndPortal)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        rig.add_fake(NetworkTransport::UDP, counters);
        rig.subsystem.start();

        rig.subsystem.shutdown();

        EXPECT_FALSE(rig.subsystem.is_ready());
        EXPECT_FALSE(rig.subsystem.is_running());
        EXPECT_EQ(counters->stop, 1);
        EXPECT_EQ(counters->shutdown, 1);
        EXPECT_TRUE(rig.subsystem.get_backends().empty());
        EXPECT_FALSE(network_service_registered());
        EXPECT_FALSE(Portal::Network::is_initialized());
    }

    TEST(NetworkSubsystemTest, ShutdownIsIdempotentAndDestructionShutsDown)
    {
        auto counters = std::make_shared<NetCounters>();
        {
            NetworkSubsystemSubsystemRig rig;
            rig.initialize();
            rig.add_fake(NetworkTransport::UDP, counters);
            rig.subsystem.shutdown();
            EXPECT_NO_THROW(rig.subsystem.shutdown());
        }

        EXPECT_EQ(counters->shutdown, 1);
        EXPECT_FALSE(network_service_registered());
    }

    TEST(NetworkSubsystemTest, ReinitializeAfterShutdownIsPossible)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        rig.subsystem.shutdown();
        ASSERT_FALSE(rig.subsystem.is_ready());

        rig.initialize();

        EXPECT_TRUE(rig.subsystem.is_ready());
        EXPECT_TRUE(network_service_registered());
    }

    // ------------------------------------------------------------------
    // Endpoint routing
    // ------------------------------------------------------------------

    TEST(NetworkSubsystemTest, OpenEndpointAssignsDistinctIdsAndRoutesToTheTransportBackend)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto udp = std::make_shared<NetCounters>();
        auto tcp = std::make_shared<NetCounters>();
        rig.add_fake(NetworkTransport::UDP, udp);
        rig.add_fake(NetworkTransport::TCP, tcp);

        const uint64_t first = rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP));
        const uint64_t second = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP));
        const uint64_t third = rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP));

        EXPECT_NE(first, 0U);
        EXPECT_NE(second, 0U);
        EXPECT_NE(third, 0U);
        EXPECT_NE(first, second);
        EXPECT_NE(first, third);
        ASSERT_EQ(udp->opened.size(), 2U);
        ASSERT_EQ(tcp->opened.size(), 1U);
        EXPECT_EQ(udp->opened[0].id, first);
        EXPECT_EQ(udp->opened[1].id, third);
        EXPECT_EQ(tcp->opened[0].id, second);
    }

    TEST(NetworkSubsystemTest, OpenEndpointWithoutABackendForTheTransportFails)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto udp = std::make_shared<NetCounters>();
        rig.add_fake(NetworkTransport::UDP, udp);

        EXPECT_EQ(rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP)), 0U);
        EXPECT_TRUE(udp->opened.empty());
    }

    TEST(NetworkSubsystemTest, OpenEndpointThatTheBackendRefusesIsNotRouted)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        auto* backend = rig.add_fake(NetworkTransport::UDP, counters);
        ASSERT_NE(backend, nullptr);
        backend->fail_open = true;
        const std::vector<uint8_t> data { 1 };

        EXPECT_EQ(rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP)), 0U);

        ASSERT_EQ(counters->opened.size(), 1U);
        EXPECT_FALSE(rig.subsystem.send(counters->opened.front().id, data.data(), data.size()));
        EXPECT_EQ(rig.subsystem.get_endpoint_state(counters->opened.front().id), EndpointState::CLOSED);
    }

    TEST(NetworkSubsystemTest, SendAndSendToReachTheOwningBackend)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto udp = std::make_shared<NetCounters>();
        auto tcp = std::make_shared<NetCounters>();
        rig.add_fake(NetworkTransport::UDP, udp);
        rig.add_fake(NetworkTransport::TCP, tcp);
        const uint64_t id = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP));
        const std::vector<uint8_t> data { 4, 5, 6 };

        EXPECT_TRUE(rig.subsystem.send(id, data.data(), data.size()));
        EXPECT_TRUE(rig.subsystem.send_to(id, data.data(), data.size(), "10.0.0.2", 7000));

        ASSERT_EQ(tcp->sent.size(), 1U);
        EXPECT_EQ(tcp->sent.front().first, id);
        EXPECT_EQ(tcp->sent.front().second, data);
        ASSERT_EQ(tcp->sent_to.size(), 1U);
        EXPECT_EQ(tcp->sent_to.front().second, "10.0.0.2:7000");
        EXPECT_TRUE(udp->sent.empty());
        EXPECT_TRUE(udp->sent_to.empty());
    }

    TEST(NetworkSubsystemTest, UnknownEndpointIsClosedAndRejectsTraffic)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        rig.add_fake(NetworkTransport::UDP, counters);
        const std::vector<uint8_t> data { 1 };

        EXPECT_EQ(rig.subsystem.get_endpoint_state(999), EndpointState::CLOSED);
        EXPECT_FALSE(rig.subsystem.send(999, data.data(), data.size()));
        EXPECT_FALSE(rig.subsystem.send_to(999, data.data(), data.size(), "10.0.0.2", 7000));
        EXPECT_NO_THROW(rig.subsystem.close_endpoint(999));
        EXPECT_TRUE(counters->closed.empty());
    }

    TEST(NetworkSubsystemTest, CloseEndpointForgetsTheRoute)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        rig.add_fake(NetworkTransport::UDP, counters);
        const uint64_t id = rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP));
        const std::vector<uint8_t> data { 1 };
        ASSERT_EQ(rig.subsystem.get_endpoint_state(id), EndpointState::OPEN);

        rig.subsystem.close_endpoint(id);

        EXPECT_EQ(counters->closed, (std::vector<uint64_t> { id }));
        EXPECT_EQ(rig.subsystem.get_endpoint_state(id), EndpointState::CLOSED);
        EXPECT_FALSE(rig.subsystem.send(id, data.data(), data.size()));

        rig.subsystem.close_endpoint(id);
        EXPECT_EQ(counters->closed.size(), 1U);
    }

    TEST(NetworkSubsystemTest, GetAllEndpointsAggregatesEveryBackend)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        rig.add_fake(NetworkTransport::UDP, std::make_shared<NetCounters>());
        rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        const uint64_t udp_id = rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP));
        const uint64_t tcp_id = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP));

        const auto endpoints = rig.subsystem.get_all_endpoints();

        ASSERT_EQ(endpoints.size(), 2U);
        const bool has_udp = std::ranges::any_of(endpoints, [&](const auto& e) { return e.id == udp_id; });
        const bool has_tcp = std::ranges::any_of(endpoints, [&](const auto& e) { return e.id == tcp_id; });
        EXPECT_TRUE(has_udp);
        EXPECT_TRUE(has_tcp);
    }

    // ------------------------------------------------------------------
    // Receive dispatch
    // ------------------------------------------------------------------

    TEST(NetworkSubsystemTest, ReceiveCallbackIsDispatchedPerEndpoint)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::UDP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t watched = rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP));
        const uint64_t other = rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP));
        uint64_t seen_id = 0;
        std::vector<uint8_t> seen_bytes;
        std::string seen_sender;
        int calls = 0;
        rig.subsystem.set_endpoint_receive_callback(watched,
            [&](uint64_t id, const uint8_t* data, size_t size, std::string_view sender) {
                ++calls;
                seen_id = id;
                seen_bytes.assign(data, data + size);
                seen_sender = std::string(sender);
            });

        backend->emit(other, { 9 }, "9.9.9.9:1");
        EXPECT_EQ(calls, 0);

        backend->emit(watched, { 1, 2, 3 }, "1.2.3.4:5");

        EXPECT_EQ(calls, 1);
        EXPECT_EQ(seen_id, watched);
        EXPECT_EQ(seen_bytes, (std::vector<uint8_t> { 1, 2, 3 }));
        EXPECT_EQ(seen_sender, "1.2.3.4:5");
    }

    TEST(NetworkSubsystemTest, ReplacingTheReceiveCallbackRedirectsDelivery)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::UDP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t id = rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP));
        int first = 0;
        int second = 0;
        rig.subsystem.set_endpoint_receive_callback(id,
            [&](uint64_t, const uint8_t*, size_t, std::string_view) { ++first; });
        rig.subsystem.set_endpoint_receive_callback(id,
            [&](uint64_t, const uint8_t*, size_t, std::string_view) { ++second; });

        backend->emit(id, { 1 }, "1.1.1.1:1");

        EXPECT_EQ(first, 0);
        EXPECT_EQ(second, 1);
    }

    TEST(NetworkSubsystemTest, ClosedEndpointNoLongerReceivesCallbacks)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::UDP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t id = rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP));
        int calls = 0;
        rig.subsystem.set_endpoint_receive_callback(id,
            [&](uint64_t, const uint8_t*, size_t, std::string_view) { ++calls; });
        backend->emit(id, { 1 }, "1.1.1.1:1");
        ASSERT_EQ(calls, 1);

        rig.subsystem.close_endpoint(id);
        backend->emit(id, { 1 }, "1.1.1.1:1");

        EXPECT_EQ(calls, 1);
    }

    // ------------------------------------------------------------------
    // Accepted connections
    // ------------------------------------------------------------------

    TEST(NetworkSubsystemTest, EveryBackendReceivesTheEndpointIdAllocator)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::UDP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP));

        const uint64_t first = backend->accept(listener);
        const uint64_t second = backend->accept(listener);

        EXPECT_NE(first, 0U);
        EXPECT_NE(second, 0U);
        EXPECT_NE(first, second);
        EXPECT_NE(first, listener);
        EXPECT_NE(second, listener);
    }

    TEST(NetworkSubsystemTest, AcceptedConnectionDeliversToTheListenersCallback)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        std::vector<uint64_t> seen_ids;
        std::vector<uint8_t> seen_bytes;
        rig.subsystem.set_endpoint_receive_callback(listener,
            [&](uint64_t id, const uint8_t* data, size_t size, std::string_view) {
                seen_ids.push_back(id);
                seen_bytes.assign(data, data + size);
            });
        const uint64_t child = backend->accept(listener);

        backend->emit(child, { 7, 8 }, "peer");

        ASSERT_EQ(seen_ids.size(), 1U);
        EXPECT_EQ(seen_ids.front(), child);
        EXPECT_EQ(seen_bytes, (std::vector<uint8_t> { 7, 8 }));
    }

    TEST(NetworkSubsystemTest, ListenerCallbackSetAfterTheAcceptStillApplies)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        const uint64_t child = backend->accept(listener);
        int calls = 0;

        rig.subsystem.set_endpoint_receive_callback(listener,
            [&](uint64_t, const uint8_t*, size_t, std::string_view) { ++calls; });
        backend->emit(child, { 1 }, "peer");

        EXPECT_EQ(calls, 1);
    }

    TEST(NetworkSubsystemTest, AcceptedConnectionsOfOneListenerShareItsCallback)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        std::vector<uint64_t> seen_ids;
        rig.subsystem.set_endpoint_receive_callback(listener,
            [&](uint64_t id, const uint8_t*, size_t, std::string_view) { seen_ids.push_back(id); });
        const uint64_t first = backend->accept(listener);
        const uint64_t second = backend->accept(listener);

        backend->emit(first, { 1 }, "a");
        backend->emit(second, { 2 }, "b");

        EXPECT_EQ(seen_ids, (std::vector<uint64_t> { first, second }));
    }

    TEST(NetworkSubsystemTest, AcceptedConnectionOwnCallbackTakesPrecedence)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        const uint64_t child = backend->accept(listener);
        int from_listener = 0;
        int from_child = 0;
        rig.subsystem.set_endpoint_receive_callback(listener,
            [&](uint64_t, const uint8_t*, size_t, std::string_view) { ++from_listener; });
        rig.subsystem.set_endpoint_receive_callback(child,
            [&](uint64_t, const uint8_t*, size_t, std::string_view) { ++from_child; });

        backend->emit(child, { 1 }, "peer");

        EXPECT_EQ(from_listener, 0);
        EXPECT_EQ(from_child, 1);
    }

    TEST(NetworkSubsystemTest, AcceptedConnectionIsRoutedForSendAndStateQueries)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        auto* backend = rig.add_fake(NetworkTransport::TCP, counters);
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        const uint64_t child = backend->accept(listener);
        const std::vector<uint8_t> data { 5, 6 };

        EXPECT_EQ(rig.subsystem.get_endpoint_state(child), EndpointState::OPEN);
        EXPECT_TRUE(rig.subsystem.send(child, data.data(), data.size()));

        ASSERT_EQ(counters->sent.size(), 1U);
        EXPECT_EQ(counters->sent.front().first, child);
        EXPECT_EQ(counters->sent.front().second, data);
    }

    TEST(NetworkSubsystemTest, ConnectionWithoutAKnownListenerIsNotRouted)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        auto* backend = rig.add_fake(NetworkTransport::TCP, counters);
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        rig.subsystem.close_endpoint(listener);
        const uint64_t child = backend->accept(listener);
        const std::vector<uint8_t> data { 1 };

        EXPECT_FALSE(rig.subsystem.send(child, data.data(), data.size()));
        EXPECT_TRUE(counters->sent.empty());
    }

    TEST(NetworkSubsystemTest, ClosingAListenerClosesItsAcceptedConnections)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        auto* backend = rig.add_fake(NetworkTransport::TCP, counters);
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        const uint64_t other = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        const uint64_t first = backend->accept(listener);
        const uint64_t second = backend->accept(listener);
        const uint64_t unrelated = backend->accept(other);
        int calls = 0;
        rig.subsystem.set_endpoint_receive_callback(listener,
            [&](uint64_t, const uint8_t*, size_t, std::string_view) { ++calls; });

        rig.subsystem.close_endpoint(listener);

        EXPECT_EQ(rig.subsystem.get_endpoint_state(first), EndpointState::CLOSED);
        EXPECT_EQ(rig.subsystem.get_endpoint_state(second), EndpointState::CLOSED);
        EXPECT_EQ(rig.subsystem.get_endpoint_state(unrelated), EndpointState::OPEN);
        EXPECT_EQ(counters->closed.size(), 3U);
        backend->emit(first, { 1 }, "peer");
        EXPECT_EQ(calls, 0);
    }

    TEST(NetworkSubsystemTest, ClosingAnAcceptedConnectionLeavesTheListenerServing)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        auto* backend = rig.add_fake(NetworkTransport::TCP, counters);
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        const uint64_t first = backend->accept(listener);
        const uint64_t second = backend->accept(listener);
        std::vector<uint64_t> seen_ids;
        rig.subsystem.set_endpoint_receive_callback(listener,
            [&](uint64_t id, const uint8_t*, size_t, std::string_view) { seen_ids.push_back(id); });

        rig.subsystem.close_endpoint(first);
        backend->emit(first, { 1 }, "gone");
        backend->emit(second, { 2 }, "kept");

        EXPECT_EQ(counters->closed, (std::vector<uint64_t> { first }));
        EXPECT_EQ(rig.subsystem.get_endpoint_state(listener), EndpointState::OPEN);
        EXPECT_EQ(seen_ids, (std::vector<uint64_t> { second }));
    }

    // ------------------------------------------------------------------
    // Callbacks that call back into the subsystem
    // ------------------------------------------------------------------

    template <typename Body>
    bool finishes_within(Body body, std::chrono::milliseconds limit)
    {
        auto done = std::make_shared<std::promise<void>>();
        auto finished = done->get_future();
        std::thread worker([body = std::move(body), done]() mutable {
            body();
            done->set_value();
        });

        if (finished.wait_for(limit) == std::future_status::ready) {
            worker.join();
            return true;
        }
        worker.detach();
        return false;
    }

    TEST(NetworkSubsystemTest, HandlerMayCloseItsOwnConnection)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        auto* backend = rig.add_fake(NetworkTransport::TCP, counters);
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        const uint64_t child = backend->accept(listener);
        int calls = 0;
        rig.subsystem.set_endpoint_receive_callback(listener,
            [&](uint64_t id, const uint8_t*, size_t, std::string_view) {
                ++calls;
                rig.subsystem.close_endpoint(id);
            });

        ASSERT_TRUE(finishes_within([&] { backend->emit(child, { 1 }, "peer"); }, 5s));

        EXPECT_EQ(calls, 1);
        EXPECT_EQ(counters->closed, (std::vector<uint64_t> { child }));
        EXPECT_EQ(rig.subsystem.get_endpoint_state(child), EndpointState::CLOSED);
    }

    TEST(NetworkSubsystemTest, HandlerMayReplaceItsOwnCallback)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        const uint64_t child = backend->accept(listener);
        int first = 0;
        int second = 0;
        rig.subsystem.set_endpoint_receive_callback(listener,
            [&](uint64_t, const uint8_t*, size_t, std::string_view) {
                ++first;
                rig.subsystem.set_endpoint_receive_callback(listener,
                    [&](uint64_t, const uint8_t*, size_t, std::string_view) { ++second; });
            });

        ASSERT_TRUE(finishes_within([&] {
            backend->emit(child, { 1 }, "peer");
            backend->emit(child, { 2 }, "peer");
        },
            5s));

        EXPECT_EQ(first, 1);
        EXPECT_EQ(second, 1);
    }

    TEST(NetworkSubsystemTest, HandlerMayOpenAnotherEndpoint)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto udp = std::make_shared<NetCounters>();
        auto* tcp_backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(rig.add_fake(NetworkTransport::UDP, udp), nullptr);
        ASSERT_NE(tcp_backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        const uint64_t child = tcp_backend->accept(listener);
        uint64_t opened = 0;
        rig.subsystem.set_endpoint_receive_callback(listener,
            [&](uint64_t, const uint8_t*, size_t, std::string_view) {
                opened = rig.subsystem.open_endpoint(info_for(NetworkTransport::UDP));
                rig.subsystem.set_endpoint_receive_callback(opened,
                    [](uint64_t, const uint8_t*, size_t, std::string_view) { });
            });

        ASSERT_TRUE(finishes_within([&] { tcp_backend->emit(child, { 1 }, "peer"); }, 5s));

        EXPECT_NE(opened, 0U);
        EXPECT_EQ(udp->opened.size(), 1U);
        EXPECT_EQ(rig.subsystem.get_endpoint_state(opened), EndpointState::OPEN);
    }

    // ------------------------------------------------------------------
    // State callbacks
    // ------------------------------------------------------------------

    struct StateEvent {
        uint64_t id {};
        EndpointState previous {};
        EndpointState current {};
    };

    TEST(NetworkSubsystemTest, StateCallbackReportsTheTransitionsOfItsEndpointOnly)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t watched = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP));
        const uint64_t other = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP));
        std::vector<StateEvent> events;
        rig.subsystem.set_endpoint_state_callback(watched,
            [&](uint64_t id, EndpointState previous, EndpointState current) {
                events.push_back({ id, previous, current });
            });

        backend->transition(other, EndpointState::OPEN, EndpointState::ERROR);
        backend->transition(watched, EndpointState::OPEN, EndpointState::RECONNECTING);
        backend->transition(watched, EndpointState::RECONNECTING, EndpointState::OPEN);

        ASSERT_EQ(events.size(), 2U);
        EXPECT_EQ(events[0].id, watched);
        EXPECT_EQ(events[0].previous, EndpointState::OPEN);
        EXPECT_EQ(events[0].current, EndpointState::RECONNECTING);
        EXPECT_EQ(events[1].previous, EndpointState::RECONNECTING);
        EXPECT_EQ(events[1].current, EndpointState::OPEN);
    }

    TEST(NetworkSubsystemTest, ReplacingTheStateCallbackRedirectsDelivery)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t id = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP));
        int first = 0;
        int second = 0;
        rig.subsystem.set_endpoint_state_callback(id,
            [&](uint64_t, EndpointState, EndpointState) { ++first; });
        rig.subsystem.set_endpoint_state_callback(id,
            [&](uint64_t, EndpointState, EndpointState) { ++second; });

        backend->transition(id, EndpointState::OPEN, EndpointState::ERROR);

        EXPECT_EQ(first, 0);
        EXPECT_EQ(second, 1);
    }

    TEST(NetworkSubsystemTest, AcceptedConnectionReportsThroughTheListenersStateCallback)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        std::vector<StateEvent> events;
        rig.subsystem.set_endpoint_state_callback(listener,
            [&](uint64_t id, EndpointState previous, EndpointState current) {
                events.push_back({ id, previous, current });
            });

        const uint64_t child = backend->accept(listener);
        backend->transition(child, EndpointState::OPEN, EndpointState::ERROR);

        ASSERT_EQ(events.size(), 2U);
        EXPECT_EQ(events[0].id, child);
        EXPECT_EQ(events[0].previous, EndpointState::CLOSED);
        EXPECT_EQ(events[0].current, EndpointState::OPEN);
        EXPECT_EQ(events[1].id, child);
        EXPECT_EQ(events[1].current, EndpointState::ERROR);
    }

    TEST(NetworkSubsystemTest, AcceptedConnectionOwnStateCallbackTakesPrecedence)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t listener = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP, EndpointRole::RECEIVE));
        const uint64_t child = backend->accept(listener);
        int from_listener = 0;
        int from_child = 0;
        rig.subsystem.set_endpoint_state_callback(listener,
            [&](uint64_t, EndpointState, EndpointState) { ++from_listener; });
        rig.subsystem.set_endpoint_state_callback(child,
            [&](uint64_t, EndpointState, EndpointState) { ++from_child; });

        backend->transition(child, EndpointState::OPEN, EndpointState::ERROR);

        EXPECT_EQ(from_listener, 0);
        EXPECT_EQ(from_child, 1);
    }

    TEST(NetworkSubsystemTest, ClosedEndpointNoLongerReportsState)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t id = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP));
        int calls = 0;
        rig.subsystem.set_endpoint_state_callback(id,
            [&](uint64_t, EndpointState, EndpointState) { ++calls; });
        backend->transition(id, EndpointState::OPEN, EndpointState::ERROR);
        ASSERT_EQ(calls, 1);

        rig.subsystem.close_endpoint(id);
        backend->transition(id, EndpointState::OPEN, EndpointState::ERROR);

        EXPECT_EQ(calls, 1);
    }

    TEST(NetworkSubsystemTest, StateHandlerMayCloseItsOwnEndpoint)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        auto* backend = rig.add_fake(NetworkTransport::TCP, counters);
        ASSERT_NE(backend, nullptr);
        const uint64_t id = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP));
        rig.subsystem.set_endpoint_state_callback(id,
            [&](uint64_t endpoint, EndpointState, EndpointState) { rig.subsystem.close_endpoint(endpoint); });

        backend->transition(id, EndpointState::OPEN, EndpointState::ERROR);

        EXPECT_EQ(counters->closed, (std::vector<uint64_t> { id }));
    }

    // ------------------------------------------------------------------
    // Write backlog and serial line control
    // ------------------------------------------------------------------

    TEST(NetworkSubsystemTest, WriteBacklogComesFromTheOwningBackend)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::TCP, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t id = rig.subsystem.open_endpoint(info_for(NetworkTransport::TCP));
        backend->backlog[id] = 4096;

        EXPECT_EQ(rig.subsystem.get_write_backlog(id), 4096U);
        EXPECT_EQ(rig.subsystem.get_write_backlog(id + 100), 0U);
    }

    TEST(NetworkSubsystemTest, LineControlReachesTheOwningBackendWithEachLineOptional)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto* backend = rig.add_fake(NetworkTransport::SERIAL, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        const uint64_t id = rig.subsystem.open_endpoint(info_for(NetworkTransport::SERIAL));

        EXPECT_TRUE(rig.subsystem.set_control_lines(id, false, std::nullopt));
        EXPECT_TRUE(rig.subsystem.set_control_lines(id, std::nullopt, true));
        EXPECT_TRUE(rig.subsystem.send_break(id));

        ASSERT_EQ(backend->control_calls.size(), 2U);
        EXPECT_EQ(backend->control_calls[0].id, id);
        EXPECT_EQ(backend->control_calls[0].dtr, std::optional<bool> { false });
        EXPECT_FALSE(backend->control_calls[0].rts.has_value());
        EXPECT_FALSE(backend->control_calls[1].dtr.has_value());
        EXPECT_EQ(backend->control_calls[1].rts, std::optional<bool> { true });
        EXPECT_EQ(backend->breaks, (std::vector<uint64_t> { id }));
    }

    TEST(NetworkSubsystemTest, LineControlOfAnUnknownEndpointIsRefused)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();

        EXPECT_FALSE(rig.subsystem.set_control_lines(99, true, true));
        EXPECT_FALSE(rig.subsystem.send_break(99));
    }

    MAYAFLUX_TEST_WITH(TEST, NetworkSubsystemTest, ABackendWithoutLineControlRefusesIt, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::loopback_tcp>() }))
    {
        NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_tcp());
        rig.initialize();
        EndpointInfo listener = info_for(NetworkTransport::TCP, EndpointRole::RECEIVE);
        listener.local_port = free_tcp_port();
        const uint64_t id = rig.subsystem.open_endpoint(listener);
        ASSERT_NE(id, 0U);

        EXPECT_FALSE(rig.subsystem.set_control_lines(id, true, true));
        EXPECT_FALSE(rig.subsystem.send_break(id));
        EXPECT_EQ(rig.subsystem.get_write_backlog(id), 0U);
    }

    // ------------------------------------------------------------------
    // Timer
    // ------------------------------------------------------------------

    TEST(NetworkSubsystemTest, PostedCallableRunsOnceAfterItsDelay)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        rig.subsystem.start();
        std::atomic<int> runs { 0 };
        const auto posted = std::chrono::steady_clock::now();
        std::atomic<std::chrono::steady_clock::time_point> ran_at {};

        const uint64_t token = rig.subsystem.post_after(40ms, [&] {
            ran_at.store(std::chrono::steady_clock::now());
            ++runs;
        });

        EXPECT_NE(token, 0U);
        ASSERT_TRUE(network_subsystem_eventually([&] { return runs.load() == 1; }));
        EXPECT_GE(ran_at.load() - posted, 40ms);
        std::this_thread::sleep_for(60ms);
        EXPECT_EQ(runs.load(), 1);
    }

    TEST(NetworkSubsystemTest, EachPostedTimerGetsItsOwnToken)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();

        const uint64_t first = rig.subsystem.post_after(10s, [] { });
        const uint64_t second = rig.subsystem.post_after(10s, [] { });

        EXPECT_NE(first, 0U);
        EXPECT_NE(second, 0U);
        EXPECT_NE(first, second);
    }

    TEST(NetworkSubsystemTest, CancelledTimerNeverRuns)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        rig.subsystem.start();
        std::atomic<int> runs { 0 };
        const uint64_t token = rig.subsystem.post_after(80ms, [&] { ++runs; });

        rig.subsystem.cancel_post(token);

        std::this_thread::sleep_for(200ms);
        EXPECT_EQ(runs.load(), 0);
    }

    TEST(NetworkSubsystemTest, CancellingATimerThatAlreadyRanOrIsUnknownIsHarmless)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        rig.subsystem.start();
        std::atomic<int> runs { 0 };
        const uint64_t token = rig.subsystem.post_after(5ms, [&] { ++runs; });
        ASSERT_TRUE(network_subsystem_eventually([&] { return runs.load() == 1; }));

        EXPECT_NO_THROW(rig.subsystem.cancel_post(token));
        EXPECT_NO_THROW(rig.subsystem.cancel_post(token));
        EXPECT_NO_THROW(rig.subsystem.cancel_post(987654));
        EXPECT_EQ(runs.load(), 1);
    }

    TEST(NetworkSubsystemTest, TimersRunTogetherOnOneThreadThatIsNotTheCaller)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        rig.subsystem.start();
        std::promise<std::thread::id> first;
        std::promise<std::thread::id> second;
        auto first_id = first.get_future();
        auto second_id = second.get_future();

        rig.subsystem.post_after(5ms, [&] { first.set_value(std::this_thread::get_id()); });
        rig.subsystem.post_after(10ms, [&] { second.set_value(std::this_thread::get_id()); });

        ASSERT_EQ(first_id.wait_for(3s), std::future_status::ready);
        ASSERT_EQ(second_id.wait_for(3s), std::future_status::ready);
        const auto runner = first_id.get();
        EXPECT_NE(runner, std::this_thread::get_id());
        EXPECT_EQ(second_id.get(), runner);
    }

    TEST(NetworkSubsystemTest, PendingTimersAreDroppedAtShutdown)
    {
        std::atomic<int> runs { 0 };
        {
            NetworkSubsystemSubsystemRig rig;
            rig.initialize();
            rig.subsystem.start();
            rig.subsystem.post_after(100ms, [&] { ++runs; });
            rig.subsystem.shutdown();
        }

        std::this_thread::sleep_for(200ms);
        EXPECT_EQ(runs.load(), 0);
    }

    // ------------------------------------------------------------------
    // Registered service
    // ------------------------------------------------------------------

    TEST(NetworkSubsystemTest, RegisteredServiceRoutesEveryOperationToTheSubsystem)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        auto counters = std::make_shared<NetCounters>();
        auto* backend = rig.add_fake(NetworkTransport::UDP, counters);
        ASSERT_NE(backend, nullptr);
        auto* service = NetworkSubsystemSubsystemRig::service();
        ASSERT_NE(service, nullptr);
        const std::vector<uint8_t> data { 8, 9 };

        const uint64_t id = service->open_endpoint(info_for(NetworkTransport::UDP));
        ASSERT_NE(id, 0U);
        EXPECT_EQ(service->get_endpoint_state(id), EndpointState::OPEN);
        EXPECT_EQ(service->get_all_endpoints().size(), 1U);
        EXPECT_TRUE(service->send(id, data.data(), data.size()));
        EXPECT_TRUE(service->send_to(id, data.data(), data.size(), "10.1.1.1", 4000));

        int calls = 0;
        service->set_endpoint_receive_callback(id,
            [&](uint64_t, const uint8_t*, size_t, std::string_view) { ++calls; });
        backend->emit(id, data, "2.2.2.2:2");
        EXPECT_EQ(calls, 1);

        service->close_endpoint(id);
        EXPECT_EQ(counters->closed, (std::vector<uint64_t> { id }));
        EXPECT_EQ(service->get_endpoint_state(id), EndpointState::CLOSED);
    }

    TEST(NetworkSubsystemTest, RegisteredServiceRoutesTheStateBacklogLineControlAndTimerMembers)
    {
        NetworkSubsystemSubsystemRig rig;
        rig.initialize();
        rig.subsystem.start();
        auto* backend = rig.add_fake(NetworkTransport::SERIAL, std::make_shared<NetCounters>());
        ASSERT_NE(backend, nullptr);
        auto* service = NetworkSubsystemSubsystemRig::service();
        ASSERT_NE(service, nullptr);
        ASSERT_TRUE(service->set_endpoint_state_callback);
        ASSERT_TRUE(service->get_write_backlog);
        ASSERT_TRUE(service->set_control_lines);
        ASSERT_TRUE(service->send_break);
        ASSERT_TRUE(service->post_after);
        ASSERT_TRUE(service->cancel_post);
        const uint64_t id = service->open_endpoint(info_for(NetworkTransport::SERIAL));
        ASSERT_NE(id, 0U);

        int transitions = 0;
        service->set_endpoint_state_callback(id,
            [&](uint64_t, EndpointState, EndpointState) { ++transitions; });
        backend->transition(id, EndpointState::OPEN, EndpointState::RECONNECTING);
        EXPECT_EQ(transitions, 1);

        backend->backlog[id] = 12;
        EXPECT_EQ(service->get_write_backlog(id), 12U);
        EXPECT_TRUE(service->set_control_lines(id, true, std::nullopt));
        EXPECT_TRUE(service->send_break(id));
        EXPECT_EQ(backend->control_calls.size(), 1U);
        EXPECT_EQ(backend->breaks.size(), 1U);

        std::atomic<int> runs { 0 };
        const uint64_t token = service->post_after(5ms, [&] { ++runs; });
        EXPECT_NE(token, 0U);
        ASSERT_TRUE(network_subsystem_eventually([&] { return runs.load() == 1; }));
        service->cancel_post(token);
    }

    // ------------------------------------------------------------------
    // Real UDP loopback through the service
    // ------------------------------------------------------------------

    MAYAFLUX_TEST_WITH(TEST, NetworkSubsystemTest, UdpLoopbackThroughTheRegisteredService, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::loopback_udp>() }))
    {
        Inbox inbox;
        NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_udp());
        rig.initialize();
        rig.subsystem.start();
        auto* service = NetworkSubsystemSubsystemRig::service();
        ASSERT_NE(service, nullptr);
        const uint16_t port = free_udp_port();

        EndpointInfo receiver = info_for(NetworkTransport::UDP, EndpointRole::RECEIVE);
        receiver.local_port = port;
        const uint64_t receiver_id = service->open_endpoint(receiver);
        ASSERT_NE(receiver_id, 0U);
        service->set_endpoint_receive_callback(receiver_id,
            [&inbox](uint64_t, const uint8_t* data, size_t size, std::string_view) {
                inbox.push(std::vector<uint8_t>(data, data + size));
            });

        EndpointInfo sender = info_for(NetworkTransport::UDP, EndpointRole::SEND);
        sender.remote_address = "127.0.0.1";
        sender.remote_port = port;
        const uint64_t sender_id = service->open_endpoint(sender);
        ASSERT_NE(sender_id, 0U);
        const std::vector<uint8_t> data { 0xCA, 0xFE };

        ASSERT_TRUE(service->send(sender_id, data.data(), data.size()));

        ASSERT_TRUE(network_subsystem_eventually([&] { return inbox.size() == 1; }));
        EXPECT_EQ(inbox.items.front(), data);
        EXPECT_EQ(service->get_endpoint_state(receiver_id), EndpointState::OPEN);
    }

    MAYAFLUX_TEST_WITH(TEST, NetworkSubsystemTest, UdpKeepsDeliveringAfterPauseAndResume, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::loopback_udp>() }))
    {
        Inbox inbox;
        NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_udp());
        rig.initialize();
        rig.subsystem.start();
        auto* service = NetworkSubsystemSubsystemRig::service();
        ASSERT_NE(service, nullptr);
        const uint16_t port = free_udp_port();

        EndpointInfo receiver = info_for(NetworkTransport::UDP, EndpointRole::RECEIVE);
        receiver.local_port = port;
        const uint64_t receiver_id = service->open_endpoint(receiver);
        ASSERT_NE(receiver_id, 0U);
        service->set_endpoint_receive_callback(receiver_id,
            [&inbox](uint64_t, const uint8_t* data, size_t size, std::string_view) {
                inbox.push(std::vector<uint8_t>(data, data + size));
            });
        EndpointInfo sender = info_for(NetworkTransport::UDP, EndpointRole::SEND);
        sender.remote_address = "127.0.0.1";
        sender.remote_port = port;
        const uint64_t sender_id = service->open_endpoint(sender);
        ASSERT_NE(sender_id, 0U);
        const std::vector<uint8_t> data { 1 };

        rig.subsystem.pause();
        rig.subsystem.resume();
        ASSERT_TRUE(rig.subsystem.is_running());
        ASSERT_TRUE(service->send(sender_id, data.data(), data.size()));

        ASSERT_TRUE(network_subsystem_eventually([&] { return inbox.size() == 1; }));
    }

    // ------------------------------------------------------------------
    // Real TCP loopback through the service
    // ------------------------------------------------------------------

    MAYAFLUX_TEST_WITH(TEST, NetworkSubsystemTest, TcpClientReachesTheListenerCallbackAndGetsAReply, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::loopback_tcp>() }))
    {
        std::mutex mutex;
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> seen;
        NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_tcp());
        rig.initialize();
        rig.subsystem.start();
        auto* service = NetworkSubsystemSubsystemRig::service();
        ASSERT_NE(service, nullptr);
        const uint16_t port = free_tcp_port();

        EndpointInfo listener = info_for(NetworkTransport::TCP, EndpointRole::RECEIVE);
        listener.local_port = port;
        const uint64_t listener_id = service->open_endpoint(listener);
        ASSERT_NE(listener_id, 0U);
        service->set_endpoint_receive_callback(listener_id,
            [&](uint64_t id, const uint8_t* data, size_t size, std::string_view) {
                std::scoped_lock lock(mutex);
                seen.emplace_back(id, std::vector<uint8_t>(data, data + size));
            });

        asio::io_context context;
        asio::ip::tcp::socket client(context);
        client.connect(asio::ip::tcp::endpoint(asio::ip::make_address("127.0.0.1"), port));
        const std::vector<uint8_t> frame { 0, 0, 0, 3, 1, 2, 3 };
        asio::write(client, asio::buffer(frame));

        ASSERT_TRUE(network_subsystem_eventually([&] {
            std::scoped_lock lock(mutex);
            return seen.size() == 1;
        }));
        const uint64_t connection_id = seen.front().first;
        EXPECT_NE(connection_id, listener_id);
        EXPECT_EQ(seen.front().second, (std::vector<uint8_t> { 1, 2, 3 }));
        EXPECT_EQ(service->get_endpoint_state(connection_id), EndpointState::OPEN);

        const std::vector<uint8_t> reply { 0xAB, 0xCD };
        ASSERT_TRUE(service->send(connection_id, reply.data(), reply.size()));

        std::array<uint8_t, 6> received {};
        size_t got = 0;
        client.non_blocking(true);
        ASSERT_TRUE(network_subsystem_eventually([&] {
            asio::error_code ec;
            got += client.read_some(asio::buffer(received.data() + got, received.size() - got), ec);
            return got == received.size();
        }));
        EXPECT_EQ(received, (std::array<uint8_t, 6> { 0, 0, 0, 2, 0xAB, 0xCD }));

        service->close_endpoint(listener_id);
        EXPECT_EQ(service->get_endpoint_state(connection_id), EndpointState::CLOSED);
    }

    MAYAFLUX_TEST_WITH(TEST, NetworkSubsystemTest, ATcpConnectionSurvivesPauseAndGetsWhatArrivedMeanwhile, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::loopback_tcp>() }))
    {
        std::mutex mutex;
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> seen;
        const auto count = [&] {
            std::scoped_lock lock(mutex);
            return seen.size();
        };
        NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_tcp());
        rig.initialize();
        rig.subsystem.start();
        auto* service = NetworkSubsystemSubsystemRig::service();
        ASSERT_NE(service, nullptr);
        const uint16_t port = free_tcp_port();

        EndpointInfo listener = info_for(NetworkTransport::TCP, EndpointRole::RECEIVE);
        listener.local_port = port;
        const uint64_t listener_id = service->open_endpoint(listener);
        ASSERT_NE(listener_id, 0U);
        service->set_endpoint_receive_callback(listener_id,
            [&](uint64_t id, const uint8_t* data, size_t size, std::string_view) {
                std::scoped_lock lock(mutex);
                seen.emplace_back(id, std::vector<uint8_t>(data, data + size));
            });

        asio::io_context context;
        asio::ip::tcp::socket client(context);
        client.connect(asio::ip::tcp::endpoint(asio::ip::make_address("127.0.0.1"), port));
        asio::write(client, asio::buffer(std::vector<uint8_t> { 0, 0, 0, 1, 1 }));
        ASSERT_TRUE(network_subsystem_eventually([&] { return count() == 1; }));
        const uint64_t connection_id = seen.front().first;

        rig.subsystem.pause();
        asio::write(client, asio::buffer(std::vector<uint8_t> { 0, 0, 0, 1, 2 }));
        std::this_thread::sleep_for(100ms);
        EXPECT_EQ(count(), 1U);
        EXPECT_EQ(service->get_endpoint_state(connection_id), EndpointState::OPEN);

        rig.subsystem.resume();

        ASSERT_TRUE(network_subsystem_eventually([&] { return count() == 2; }));
        EXPECT_EQ(seen.back().first, connection_id);
        EXPECT_EQ(seen.back().second, (std::vector<uint8_t> { 2 }));
    }

    // ------------------------------------------------------------------
    // Portal sink over a Unix domain socket
    // ------------------------------------------------------------------

    MAYAFLUX_TEST_WITH(TEST, NetworkSubsystemTest, UdsSinkDeliversToAListenerOnThePath, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        const std::filesystem::path directory = std::filesystem::temp_directory_path() / "mfu-sink";
        std::error_code ec;
        std::filesystem::remove_all(directory, ec);
        std::filesystem::create_directory(directory);
        const std::string path = (directory / "s.sock").string();

        Inbox inbox;
        {
            NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_uds());
            rig.initialize();
            rig.subsystem.start();
            auto* service = NetworkSubsystemSubsystemRig::service();
            ASSERT_NE(service, nullptr);

            EndpointInfo listener = info_for(NetworkTransport::UDS, EndpointRole::RECEIVE);
            listener.local_path = path;
            const uint64_t listener_id = service->open_endpoint(listener);
            ASSERT_NE(listener_id, 0U);
            service->set_endpoint_receive_callback(listener_id,
                [&inbox](uint64_t, const uint8_t* data, size_t size, std::string_view) {
                    inbox.push(std::vector<uint8_t>(data, data + size));
                });

            Portal::Network::NetworkSink sink(Portal::Network::StreamConfig {
                .name = "uds_out",
                .endpoint = { .path = path },
                .profile = Portal::Network::StreamProfile::ARBITRARY,
                .transport = Portal::Network::NetworkTransportHint::UDS,
            });
            ASSERT_TRUE(sink.is_open());
            const std::vector<uint8_t> data { 0xCA, 0xFE };

            ASSERT_TRUE(network_subsystem_eventually([&] { return sink.send(data); }));

            ASSERT_TRUE(network_subsystem_eventually([&] { return inbox.size() == 1; }));
            EXPECT_EQ(inbox.items.front(), data);
        }

        std::filesystem::remove_all(directory, ec);
    }

    class TempSocketDirectory {
    public:
        explicit TempSocketDirectory(const std::string& name)
            : m_path(std::filesystem::temp_directory_path() / name)
        {
            std::error_code ec;
            std::filesystem::remove_all(m_path, ec);
            std::filesystem::create_directory(m_path);
        }

        ~TempSocketDirectory()
        {
            std::error_code ec;
            std::filesystem::remove_all(m_path, ec);
        }

        TempSocketDirectory(const TempSocketDirectory&) = delete;
        TempSocketDirectory& operator=(const TempSocketDirectory&) = delete;
        TempSocketDirectory(TempSocketDirectory&&) = delete;
        TempSocketDirectory& operator=(TempSocketDirectory&&) = delete;

        [[nodiscard]] std::string socket() const { return (m_path / "s.sock").string(); }

    private:
        std::filesystem::path m_path;
    };

    std::vector<uint8_t> text_bytes(std::string_view text)
    {
        return { text.begin(), text.end() };
    }

    MAYAFLUX_TEST_WITH(TEST, NetworkSubsystemTest, ConnectionSinkRepliesToTheClientThatSpoke, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        const TempSocketDirectory directory("mfu-reply");
        Inbox replies;
        NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_uds());
        rig.initialize();
        rig.subsystem.start();
        auto* service = NetworkSubsystemSubsystemRig::service();
        ASSERT_NE(service, nullptr);

        EndpointInfo listener = info_for(NetworkTransport::UDS, EndpointRole::RECEIVE);
        listener.local_path = directory.socket();
        listener.framing = Core::FramingPolicy::LINE;
        const uint64_t listener_id = service->open_endpoint(listener);
        ASSERT_NE(listener_id, 0U);
        service->set_endpoint_receive_callback(listener_id,
            [](uint64_t connection, const uint8_t*, size_t, std::string_view) {
                const auto answer = text_bytes("pong");
                const auto reply = Portal::Network::NetworkSink::to_connection(connection);
                (void)reply.send(answer);
            });

        EndpointInfo client = info_for(NetworkTransport::UDS);
        client.remote_path = directory.socket();
        client.framing = Core::FramingPolicy::LINE;
        const uint64_t client_id = service->open_endpoint(client);
        ASSERT_NE(client_id, 0U);
        service->set_endpoint_receive_callback(client_id,
            [&replies](uint64_t, const uint8_t* data, size_t size, std::string_view) {
                replies.push(std::vector<uint8_t>(data, data + size));
            });
        ASSERT_TRUE(network_subsystem_eventually([&] { return service->get_endpoint_state(client_id) == EndpointState::OPEN; }));
        const auto question = text_bytes("ping");

        ASSERT_TRUE(service->send(client_id, question.data(), question.size()));

        ASSERT_TRUE(network_subsystem_eventually([&] { return replies.size() == 1; }));
        EXPECT_EQ(replies.items.front(), text_bytes("pong"));
    }

    MAYAFLUX_TEST_WITH(TEST, NetworkSubsystemTest, StoredConnectionSinkSendsLaterAndLeavesTheConnectionOpen, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        const TempSocketDirectory directory("mfu-stored");
        Inbox received;
        std::atomic<uint64_t> connection { 0 };
        NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_uds());
        rig.initialize();
        rig.subsystem.start();
        auto* service = NetworkSubsystemSubsystemRig::service();
        ASSERT_NE(service, nullptr);

        EndpointInfo listener = info_for(NetworkTransport::UDS, EndpointRole::RECEIVE);
        listener.local_path = directory.socket();
        const uint64_t listener_id = service->open_endpoint(listener);
        ASSERT_NE(listener_id, 0U);
        service->set_endpoint_receive_callback(listener_id,
            [&connection](uint64_t id, const uint8_t*, size_t, std::string_view) { connection.store(id); });

        EndpointInfo client = info_for(NetworkTransport::UDS);
        client.remote_path = directory.socket();
        const uint64_t client_id = service->open_endpoint(client);
        ASSERT_NE(client_id, 0U);
        service->set_endpoint_receive_callback(client_id,
            [&received](uint64_t, const uint8_t* data, size_t size, std::string_view) {
                received.push(std::vector<uint8_t>(data, data + size));
            });
        ASSERT_TRUE(network_subsystem_eventually([&] { return service->get_endpoint_state(client_id) == EndpointState::OPEN; }));
        const auto hello = text_bytes("hello");
        ASSERT_TRUE(service->send(client_id, hello.data(), hello.size()));
        ASSERT_TRUE(network_subsystem_eventually([&] { return connection.load() != 0; }));

        {
            const auto sink = Portal::Network::NetworkSink::to_connection(connection.load());
            ASSERT_TRUE(sink.is_open());
            const auto first = text_bytes("one");
            const auto second = text_bytes("two");
            EXPECT_TRUE(sink.send(first));
            EXPECT_TRUE(sink.send(second));
        }

        ASSERT_TRUE(network_subsystem_eventually([&] { return received.size() == 2; }));
        EXPECT_EQ(received.items[0], text_bytes("one"));
        EXPECT_EQ(received.items[1], text_bytes("two"));
        EXPECT_EQ(service->get_endpoint_state(connection.load()), EndpointState::OPEN);
        EXPECT_EQ(service->get_endpoint_state(client_id), EndpointState::OPEN);
    }

    MAYAFLUX_TEST_WITH(TEST, NetworkSubsystemTest, ConnectionSinkRefusesWhenTheConnectionIsGone, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        const TempSocketDirectory directory("mfu-gone");
        std::atomic<uint64_t> connection { 0 };
        NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_uds());
        rig.initialize();
        rig.subsystem.start();
        auto* service = NetworkSubsystemSubsystemRig::service();
        ASSERT_NE(service, nullptr);

        EndpointInfo listener = info_for(NetworkTransport::UDS, EndpointRole::RECEIVE);
        listener.local_path = directory.socket();
        const uint64_t listener_id = service->open_endpoint(listener);
        ASSERT_NE(listener_id, 0U);
        service->set_endpoint_receive_callback(listener_id,
            [&connection](uint64_t id, const uint8_t*, size_t, std::string_view) { connection.store(id); });
        EndpointInfo client = info_for(NetworkTransport::UDS);
        client.remote_path = directory.socket();
        const uint64_t client_id = service->open_endpoint(client);
        ASSERT_NE(client_id, 0U);
        ASSERT_TRUE(network_subsystem_eventually([&] { return service->get_endpoint_state(client_id) == EndpointState::OPEN; }));
        const auto hello = text_bytes("hello");
        ASSERT_TRUE(service->send(client_id, hello.data(), hello.size()));
        ASSERT_TRUE(network_subsystem_eventually([&] { return connection.load() != 0; }));
        const auto sink = Portal::Network::NetworkSink::to_connection(connection.load());
        const auto data = text_bytes("late");
        ASSERT_TRUE(sink.send(data));

        service->close_endpoint(connection.load());

        EXPECT_FALSE(sink.send(data));
        EXPECT_FALSE(Portal::Network::NetworkSink::to_connection(0).is_open());
        EXPECT_FALSE(Portal::Network::NetworkSink::to_connection(987654).send(data));
    }

    TEST(NetworkSubsystemTest, UdsSinkWithoutAPathDoesNotOpen)
    {
        NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_uds());
        rig.initialize();

        const Portal::Network::NetworkSink sink(Portal::Network::StreamConfig {
            .name = "uds_none",
            .transport = Portal::Network::NetworkTransportHint::UDS,
        });

        EXPECT_FALSE(sink.is_open());
    }

    // ------------------------------------------------------------------
    // Real Unix domain socket loopback through the service
    // ------------------------------------------------------------------

    MAYAFLUX_TEST_WITH(TEST, NetworkSubsystemTest, UdsClientReachesTheListenerCallbackAndGetsAReply, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        const std::filesystem::path directory = std::filesystem::temp_directory_path() / "mfu-subsystem";
        std::error_code ec;
        std::filesystem::remove_all(directory, ec);
        std::filesystem::create_directory(directory);
        const std::string path = (directory / "s.sock").string();

        std::mutex mutex;
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> seen;
        {
            NetworkSubsystemSubsystemRig rig(GlobalNetworkConfig::with_uds());
            rig.initialize();
            rig.subsystem.start();
            auto* service = NetworkSubsystemSubsystemRig::service();
            ASSERT_NE(service, nullptr);

            EndpointInfo listener = info_for(NetworkTransport::UDS, EndpointRole::RECEIVE);
            listener.local_path = path;
            const uint64_t listener_id = service->open_endpoint(listener);
            ASSERT_NE(listener_id, 0U);
            service->set_endpoint_receive_callback(listener_id,
                [&](uint64_t id, const uint8_t* data, size_t size, std::string_view) {
                    std::scoped_lock lock(mutex);
                    seen.emplace_back(id, std::vector<uint8_t>(data, data + size));
                });

            EndpointInfo client = info_for(NetworkTransport::UDS);
            client.remote_path = path;
            const uint64_t client_id = service->open_endpoint(client);
            ASSERT_NE(client_id, 0U);
            ASSERT_TRUE(network_subsystem_eventually([&] { return service->get_endpoint_state(client_id) == EndpointState::OPEN; }));

            const std::vector<uint8_t> request { 1, 2, 3 };
            ASSERT_TRUE(service->send(client_id, request.data(), request.size()));
            ASSERT_TRUE(network_subsystem_eventually([&] {
                std::scoped_lock lock(mutex);
                return seen.size() == 1;
            }));
            const uint64_t connection_id = seen.front().first;
            EXPECT_NE(connection_id, listener_id);
            EXPECT_NE(connection_id, client_id);
            EXPECT_EQ(seen.front().second, request);

            std::vector<uint64_t> client_seen;
            service->set_endpoint_receive_callback(client_id,
                [&](uint64_t id, const uint8_t*, size_t, std::string_view) {
                    std::scoped_lock lock(mutex);
                    client_seen.push_back(id);
                });
            const std::vector<uint8_t> reply { 0xAB, 0xCD };
            ASSERT_TRUE(service->send(connection_id, reply.data(), reply.size()));
            ASSERT_TRUE(network_subsystem_eventually([&] {
                std::scoped_lock lock(mutex);
                return client_seen.size() == 1;
            }));
            EXPECT_EQ(client_seen.front(), client_id);

            service->close_endpoint(listener_id);
            EXPECT_EQ(service->get_endpoint_state(connection_id), EndpointState::CLOSED);
        }

        std::filesystem::remove_all(directory, ec);
    }

} // namespace
} // namespace MayaFlux::Test
