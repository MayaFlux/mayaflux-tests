#pragma once

/**
 * @file live_matrix.hpp
 * @brief Which C++ constructs cross between the host and live code.
 *
 * Set MF_LIVE_MATRIX and run host_check. Lines read "HOST name=ok" or
 * "JIT name=ok"; anything that does not link or gives a wrong value reads FAIL.
 */

#include "live_types.hpp"

namespace hc {

int host_only_function(int x) { return x + 1; }

thread_local int host_thread_local = 17;

int host_thread_local_value() { return host_thread_local; }

inline void report(const char* side, const char* name, bool ok)
{
    std::cout << side << ' ' << name << '=' << (ok ? "ok" : "FAIL") << std::endl;
}

template <class T>
void give(const char* key, T value)
{
    MayaFlux::store(key, std::make_shared<T>(std::move(value)));
}

inline void expose_from_host()
{
    give("h_pod", Pod { 1, 2.5F });
    MayaFlux::store("h_base", std::shared_ptr<Base>(std::make_shared<Derived>()));
    MayaFlux::store("h_wide", std::make_shared<Wide>(Wide { { 1, 2, 3, 4, 5, 6, 7, 8 } }));
    give("h_colour", Colour::Green);
    give("h_bits", Bits { 5, 17 });
    give("h_union", Number { 1.0F });
    give("h_box", Box<double> { 1.5 });
    give("h_vector", std::vector<int> { 1, 2, 3 });
    give("h_string", std::string("from the host"));
    give("h_map", std::map<std::string, int> { { "a", 1 } });
    give("h_umap", std::unordered_map<std::string, int> { { "a", 1 } });
    give("h_set", std::set<int> { 3, 1, 2 });
    give("h_deque", std::deque<int> { 1, 2 });
    give("h_list", std::list<int> { 1, 2 });
    give("h_array", std::array<int, 4> { 1, 2, 3, 4 });
    give("h_optional", std::optional<int> { 9 });
    give("h_variant", std::variant<int, std::string> { std::string("v") });
    give("h_any", std::any { 11 });
    give("h_tuple", std::tuple<int, std::string> { 1, "t" });
    give("h_pair", std::pair<int, float> { 1, 2.0F });
    give("h_function", std::function<int(int)> { [k = 10](int x) { return x + k; } });
    give("h_sptr", std::make_shared<int>(21));
    give("h_uptr", std::make_unique<int>(22));
    MayaFlux::store("h_counter", std::make_shared<Counter>());
    give("h_thrower", Thrower {});
    give("h_glm", glm::vec3 { 1.0F, 2.0F, 2.0F });
    give("h_eigen", Eigen::Matrix2f { Eigen::Matrix2f::Identity() });
    MayaFlux::store("h_node", std::make_shared<MayaFlux::Nodes::Generator::Sine>(330.0F));
}

struct Case {
    const char* name;
    const char* code;
};

/** Each body runs inside its own function in live code and leaves `ok` set. */
inline const Case k_read_host[] = {
    { "h_pod", "auto p = live_cast<hc::Pod>(\"h_pod\"); ok = p->a == 1 && p->b == 2.5F; p->a = 100;" },
    { "h_base_virtual", "auto p = live_cast<hc::Base>(\"h_base\"); ok = p->name() == \"derived\";" },
    { "h_dynamic_cast", "auto p = live_cast<hc::Base>(\"h_base\"); auto* d = dynamic_cast<hc::Derived*>(p.get()); ok = d && d->extra == 7;" },
    { "h_typeid", "auto p = live_cast<hc::Base>(\"h_base\"); ok = typeid(*p) == typeid(hc::Derived);" },
    { "h_overaligned", "auto p = live_cast<hc::Wide>(\"h_wide\"); ok = p->v[7] == 8 && reinterpret_cast<std::uintptr_t>(p.get()) % 64 == 0;" },
    { "h_enum", "ok = *live_cast<hc::Colour>(\"h_colour\") == hc::Colour::Green;" },
    { "h_bitfield", "auto p = live_cast<hc::Bits>(\"h_bits\"); ok = p->a == 5 && p->b == 17;" },
    { "h_union", "ok = live_cast<hc::Number>(\"h_union\")->u == 0x3f800000U;" },
    { "h_template", "ok = live_cast<hc::Box<double>>(\"h_box\")->twice() == 3.0;" },
    { "h_vector", "auto p = live_cast<std::vector<int>>(\"h_vector\"); ok = p->size() == 3 && std::find(p->begin(), p->end(), 2) != p->end(); p->push_back(4);" },
    { "h_string", "auto p = live_cast<std::string>(\"h_string\"); ok = *p == \"from the host\"; *p += \" and back, long enough to reallocate the buffer\";" },
    { "h_map", "auto p = live_cast<std::map<std::string, int>>(\"h_map\"); ok = p->at(\"a\") == 1; (*p)[\"b\"] = 2;" },
    { "h_unordered_map", "auto p = live_cast<std::unordered_map<std::string, int>>(\"h_umap\"); ok = p->at(\"a\") == 1; (*p)[\"b\"] = 2;" },
    { "h_set", "auto p = live_cast<std::set<int>>(\"h_set\"); ok = *p->begin() == 1; p->insert(4);" },
    { "h_deque", "auto p = live_cast<std::deque<int>>(\"h_deque\"); ok = p->back() == 2; p->push_front(0);" },
    { "h_list", "auto p = live_cast<std::list<int>>(\"h_list\"); ok = p->front() == 1; p->push_back(3);" },
    { "h_std_array", "ok = (*live_cast<std::array<int, 4>>(\"h_array\"))[3] == 4;" },
    { "h_optional", "ok = live_cast<std::optional<int>>(\"h_optional\")->value() == 9;" },
    { "h_variant", "ok = std::get<std::string>(*live_cast<std::variant<int, std::string>>(\"h_variant\")) == \"v\";" },
    { "h_any", "ok = std::any_cast<int>(*live_cast<std::any>(\"h_any\")) == 11;" },
    { "h_tuple", "auto [a, b] = *live_cast<std::tuple<int, std::string>>(\"h_tuple\"); ok = a == 1 && b == \"t\";" },
    { "h_pair", "ok = live_cast<std::pair<int, float>>(\"h_pair\")->second == 2.0F;" },
    { "h_std_function", "ok = (*live_cast<std::function<int(int)>>(\"h_function\"))(5) == 15;" },
    { "h_shared_ptr", "auto p = live_cast<std::shared_ptr<int>>(\"h_sptr\"); ok = **p == 21; *p = std::make_shared<int>(210);" },
    { "h_unique_ptr", "auto p = live_cast<std::unique_ptr<int>>(\"h_uptr\"); ok = **p == 22; *p = std::make_unique<int>(220);" },
    { "h_atomic_mutex", "auto p = live_cast<hc::Counter>(\"h_counter\"); std::lock_guard lock(p->m); ok = p->n.fetch_add(5) == 0;" },
    { "h_host_throws", "try { live_cast<hc::Thrower>(\"h_thrower\")->fire(); } catch (const std::runtime_error& e) { ok = std::string(e.what()) == \"host threw\"; }" },
    { "h_glm", "ok = glm::length(*live_cast<glm::vec3>(\"h_glm\")) == 3.0F;" },
    { "h_eigen", "ok = live_cast<Eigen::Matrix2f>(\"h_eigen\")->trace() == 2.0F;" },
    { "h_node", "auto p = live_cast<Nodes::Generator::Sine>(\"h_node\"); ok = p->get_frequency() == 330.0F; p->set_frequency(660.0F);" },
    { "h_state", "auto& s = state<hc::HostState>(); ok = s.hits == 30; s.hits = 31; s.seen.push_back(9);" },
    { "h_state_from_the_left", "hc::HostState& s = state(); ok = &s == &state<hc::HostState>();" },
    { "h_host_only_function", "ok = hc::host_only_function(1) == 2;" },
};

inline const Case k_make_live[] = {
    { "j_pod", "store(\"j_pod\", std::make_shared<hc::Pod>(hc::Pod { 4, 5.0F })); ok = true;" },
    { "j_virtual", "struct Jit : hc::Base { std::string name() const override { return \"from live\"; } }; store(\"j_base\", std::shared_ptr<hc::Base>(std::make_shared<Jit>())); ok = true;" },
    { "j_overaligned", "auto p = std::make_shared<hc::Wide>(); p->v[0] = 3; store(\"j_wide\", p); ok = true;" },
    { "j_template", "store(\"j_box\", std::make_shared<hc::Box<std::string>>(hc::Box<std::string> { \"ab\" })); ok = true;" },
    { "j_vector", "store(\"j_vector\", std::make_shared<std::vector<std::string>>(3, std::string(64, 'x'))); ok = true;" },
    { "j_map", "store(\"j_map\", std::make_shared<std::map<int, std::string>>(std::map<int, std::string> { { 1, \"one\" } })); ok = true;" },
    { "j_lambda", "int k = 3; store(\"j_function\", std::make_shared<std::function<int(int)>>([k](int x) { return x * k; })); ok = true;" },
    { "j_throwing_lambda", "store(\"j_throws\", std::make_shared<std::function<void()>>([] { throw std::runtime_error(\"live threw\"); })); ok = true;" },
    { "j_node", "store(\"j_node\", std::make_shared<Nodes::Generator::Sine>(550.0F)); ok = true;" },
    { "j_persistent_shared", "auto p = make_persistent_shared<double>(2.75); ok = *p == 2.75;" },
    { "j_make_live", "ok = make_live<hc::Pod>(\"j_in_arena\", hc::Pod { 6, 7.0F }) != nullptr;" },
    { "j_state", "state<hc::LiveState>().text = std::string(64, 'x'); ok = true;" },
    { "j_state_described", "state<Kakshya::TensorQuantization>().axis = 2; ok = std::ranges::any_of(described_states(), [](const auto& tree) { return tree.name == \"TensorQuantization\"; });" },
    { "j_format", "ok = std::format(\"{}-{:.1f}\", 1, 2.0) == \"1-2.0\";" },
    { "j_static_local", "struct S { static int next() { static int n = [] { return 40; }(); return ++n; } }; S::next(); ok = S::next() == 42;" },
};

inline void run_cases(std::span<const Case> cases)
{
    for (const auto& c : cases) {
        const std::string code = std::string("void mx_") + c.name + "() { using namespace MayaFlux; bool ok = false; "
            + c.code + " hc::report(\"JIT \", \"" + c.name + "\", ok); } mx_" + c.name + "();";
        if (!MayaFlux::Host::eval(code)) {
            report("JIT ", c.name, false);
        }
    }
}

inline void check_host_saw_changes()
{
    using MayaFlux::live_cast;
    const auto check = [](const char* name, auto&& test) {
        bool ok = false;
        try {
            ok = test();
        } catch (const std::exception& e) {
            std::cout << "HOST " << name << " threw " << e.what() << std::endl;
        }
        report("HOST", name, ok);
    };

    check("wrote_pod", [] { return live_cast<Pod>("h_pod")->a == 100; });
    check("wrote_vector", [] { return live_cast<std::vector<int>>("h_vector")->back() == 4; });
    check("wrote_string", [] { return live_cast<std::string>("h_string")->ends_with("buffer"); });
    check("wrote_map", [] { return live_cast<std::map<std::string, int>>("h_map")->at("b") == 2; });
    check("wrote_unordered_map", [] { return live_cast<std::unordered_map<std::string, int>>("h_umap")->at("b") == 2; });
    check("wrote_set", [] { return live_cast<std::set<int>>("h_set")->contains(4); });
    check("wrote_deque", [] { return live_cast<std::deque<int>>("h_deque")->front() == 0; });
    check("wrote_list", [] { return live_cast<std::list<int>>("h_list")->back() == 3; });
    check("wrote_shared_ptr", [] { return **live_cast<std::shared_ptr<int>>("h_sptr") == 210; });
    check("wrote_unique_ptr", [] { return **live_cast<std::unique_ptr<int>>("h_uptr") == 220; });
    check("wrote_atomic", [] { return live_cast<Counter>("h_counter")->n.load() == 5; });
    check("wrote_state", [] { const auto& s = MayaFlux::state<HostState>(); return s.hits == 31 && s.seen == std::vector<int> { 9 }; });
    check("wrote_node", [] { return live_cast<MayaFlux::Nodes::Generator::Sine>("h_node")->get_frequency() == 660.0F; });

    check("j_pod", [] { auto p = live_cast<Pod>("j_pod"); return p && p->a == 4; });
    check("j_virtual", [] { auto p = live_cast<Base>("j_base"); return p && p->name() == "from live"; });
    check("j_overaligned", [] { auto p = live_cast<Wide>("j_wide"); return p && p->v[0] == 3; });
    check("j_template", [] { auto p = live_cast<Box<std::string>>("j_box"); return p && p->twice() == "abab"; });
    check("j_vector", [] { auto p = live_cast<std::vector<std::string>>("j_vector"); return p && p->size() == 3 && p->front().size() == 64; });
    check("j_map", [] { auto p = live_cast<std::map<int, std::string>>("j_map"); return p && p->at(1) == "one"; });
    check("j_lambda", [] { auto p = live_cast<std::function<int(int)>>("j_function"); return p && (*p)(4) == 12; });
    check("j_throws_into_host", [] {
        auto p = live_cast<std::function<void()>>("j_throws");
        if (!p) {
            return false;
        }
        try {
            (*p)();
        } catch (const std::runtime_error& e) {
            return std::string_view(e.what()) == "live threw";
        }
        return false;
    });
    check("j_node", [] { auto p = live_cast<MayaFlux::Nodes::Generator::Sine>("j_node"); return p && p->get_frequency() == 550.0F; });
    check("j_state", [] { return MayaFlux::state<LiveState>().text.size() == 64; });
    check("j_state_described", [] {
        const auto trees = MayaFlux::described_states();
        const auto at = std::ranges::find(trees, "TensorQuantization", &MayaFlux::AccessorTree::name);
        return at != trees.end() && MayaFlux::state<MayaFlux::Kakshya::TensorQuantization>().axis == 2
            && std::ranges::any_of(at->values, [](const auto& value) { return value.name == "axis" && value.text() == "2"; });
    });
    check("j_make_live", [] { auto p = live_cast<Pod>("j_in_arena"); return p && p->a == 6; });
}

inline void run_live_matrix()
{
    expose_from_host();
    MayaFlux::state<HostState>().hits = 30;

    std::string types = std::string(MayaFlux::Config::project_root()) + "/src/live_types.hpp";
    std::ranges::replace(types, '\\', '/');
    const auto included = MayaFlux::Host::eval("#include \"" + types + "\"");
    const auto declared = MayaFlux::Host::eval(
        "namespace hc { inline void report(const char* s, const char* n, bool ok) "
        "{ std::cout << s << ' ' << n << '=' << (ok ? \"ok\" : \"FAIL\") << std::endl; } }");
    report("HOST", "include_types", included.has_value() && declared.has_value());

    run_cases(k_read_host);
    run_cases(k_make_live);
    check_host_saw_changes();
    std::cout << "MATRIX done" << std::endl;
}

inline int arena_entries_named(std::string_view key)
{
    struct Search {
        std::string_view key;
        int found {};
    } search { key, 0 };

    MayaFlux::live_arena_for_each(
        [](void* user, const MayaFlux::LiveArenaView& entry) {
            auto* wanted = static_cast<Search*>(user);
            wanted->found += entry.key == wanted->key ? 1 : 0;
        },
        &search);
    return search.found;
}

inline int arena_entry_count()
{
    int count = 0;
    MayaFlux::live_arena_for_each(
        [](void* user, const MayaFlux::LiveArenaView&) { ++*static_cast<int*>(user); }, &count);
    return count;
}

/**
 * @brief Stops the session the matrix ran in and starts another, then checks what the live arena kept.
 *
 * Everything the first session exposed is gone, a type defined in live code has its destructor run
 * while its code is still loaded, a key the first session used is free again, and what was exposed
 * before the second session began is still there.
 */
inline void run_stop_check()
{
    namespace Host = MayaFlux::Host;

    Host::stop_session(true);
    report("HOST", "stop_retires_what_the_session_exposed", arena_entry_count() == 0);

    auto destroyed = std::make_shared<std::atomic<int>>(0);
    MayaFlux::expose_live("stop_destroyed", destroyed);
    auto static_destroyed = std::make_shared<std::atomic<int>>(0);
    MayaFlux::expose_live("stop_static_destroyed", static_destroyed);

    const auto restarted = Host::start_session();
    report("HOST", "stop_then_start_again", restarted.has_value());
    if (!restarted) {
        return;
    }

    const bool declared = Host::eval(
        "struct StopProbe { std::atomic<int>* n; explicit StopProbe(std::atomic<int>* c) : n(c) {} "
        "~StopProbe() { n->fetch_add(1); } };")
                              .has_value();
    const bool exposed = Host::eval("MayaFlux::store(\"stop_shared\", std::make_shared<int>(5));").has_value();
    const bool made = Host::eval(
        "auto stop_probe = MayaFlux::make_live<StopProbe>(\"stop_probe\", "
        "MayaFlux::live_cast<std::atomic<int>>(\"stop_destroyed\").get());")
                          .has_value();
    auto state_destroyed = std::make_shared<std::atomic<int>>(0);
    MayaFlux::expose_live("stop_state_destroyed", state_destroyed);
    const bool kept = Host::eval(
        "struct StateProbe { std::atomic<int>* n = nullptr; ~StateProbe() { if (n) n->fetch_add(1); } }; "
        "MayaFlux::state<StateProbe>().n = MayaFlux::live_cast<std::atomic<int>>(\"stop_state_destroyed\").get();")
                          .has_value();
    const bool reused = Host::eval("MayaFlux::store(\"h_pod\", std::make_shared<int>(1));").has_value();
    const bool static_defined = Host::eval(
        "struct StaticProbe { std::atomic<int>* n; explicit StaticProbe(std::atomic<int>* c) : n(c) {} "
        "~StaticProbe() { n->fetch_add(1); } }; "
        "StaticProbe static_probe(MayaFlux::live_cast<std::atomic<int>>(\"stop_static_destroyed\").get());")
                                     .has_value();
    report("HOST", "stop_session_exposes", declared && exposed && made && kept && reused && static_defined);
    report("HOST", "stop_key_of_the_last_session_is_free", arena_entries_named("h_pod") == 1);
    report("HOST", "stop_entries_listed_while_running",
        arena_entries_named("stop_shared") == 1 && arena_entries_named("stop_probe") == 1);

    Host::stop_session(true);
    report("HOST", "stop_runs_the_live_destructor", destroyed->load() == 1);
    report("HOST", "stop_runs_static_destructors", static_destroyed->load() == 1);
    report("HOST", "stop_runs_the_destructor_of_a_live_state", state_destroyed->load() == 1);
    report("HOST", "stop_starts_the_states_over", MayaFlux::state<HostState>().hits == 3);
    report("HOST", "stop_removes_the_entries",
        arena_entries_named("stop_shared") == 0 && arena_entries_named("stop_probe") == 0
            && arena_entries_named("h_pod") == 0);
    report("HOST", "stop_keeps_what_was_exposed_before_it", arena_entries_named("stop_destroyed") == 1);
}

} // namespace hc
