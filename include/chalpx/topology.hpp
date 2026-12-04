//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Detect big/LITTLE CPU classes and shared-L3 cache groups from Linux sysfs.
//
// Class detection uses the following priority:
//   1. CHALPX: explicit override, e.g. "big=0-9;little=10-19", or "off".
//      A nonempty override bypasses automatic classification.
//   2. MIDR_EL1: identifies each CPU's implementer and core design.
//      Different designs are ranked by cpu_capacity, then maximum
//      frequency, then the built-in table of known Arm parts.
//   3. cpu_capacity: CPUs with the highest reported capacity are big;
//      all others are LITTLE.
//   4. cpuinfo_max_freq: the same split using reported maximum frequency.
//
// If automatic detection cannot distinguish CPU classes, all CPUs remain
// classified as big. This does not establish that the hardware is symmetric.
//
// Clusters are identified by shared L3 cache lists. If none are available,
// use topology/cluster_id; if neither is available, use one cluster.
//
// CHALPX_SYSFS overrides the sysfs root (default "/sys"), allowing detection
// to be tested against a prepared directory tree.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <string_view>
#include <string>
#include <sstream>
#include <fstream>
#include <cstdlib>
#include <tuple>
#include <map>
#include <utility>

#include <unistd.h>

namespace chalpx {

    enum class core_class : std::uint8_t {
        big = 0,
        little = 1
    };
    inline constexpr int num_classes = 2;

    inline char const* name(core_class c) {
        return c == core_class::big ? "big" : "little";
    }

    // "0-3,5,11-15" -> {0,1,2,3,5,11,12,13,14,15}. Linux writes
    // CPU sets this way in sysfs. Empty or malformed parts are skipped.
    inline std::vector<int> parse_cpu_list(std::string_view text) {
        std::vector<int> cpus;
        while (!text.empty()) {
            std::size_t const comma = text.find(',');
            std::string const part(text.substr(0, comma));
            text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
            int first_cpu = 0, last_cpu = 0;
            char dash = 0;
            std::istringstream input(part);
            if (!(input >> first_cpu))
                continue;
            if (input >> dash && dash == '-' && input >> last_cpu)
                ;
            else
                last_cpu = first_cpu;
            for (int cpu = first_cpu; cpu <= last_cpu; ++cpu)
                cpus.push_back(cpu);
        }
        return cpus;
    }

    // ---- MIDR_EL1 --------------------------------------------------------
    // The 64-bit file holds a 32-bit register:
    //   bits 31..24 implementer (0x41 = Arm Ltd, 0x4e = NVIDIA)
    //   bits 15..4  part number (which core design)
    struct midr {
        unsigned implementer = 0;
        unsigned part = 0;
        bool valid() const {
            return implementer != 0 || part != 0;
        }
    };

    inline midr decode_midr(std::uint64_t value) {
        midr m;
        m.implementer = unsigned((value >> 24) & 0xff);
        m.part = unsigned((value >> 4) & 0xfff);
        return m;
    }
    
    // Arm's own core designs (implementer 0x41). rank: higher is faster.
    // Used only when the kernel's capacity and frequency don't tell the
    // kinds apart.
    struct known_part {
        unsigned part;
        char const* name;
        int rank;
    };

    inline constexpr known_part arm_parts[] = {
        {0xc07, "Cortex-A7", 1},
        {0xc0f, "Cortex-A15", 3},
        {0xd03, "Cortex-A53", 1},
        {0xd05, "Cortex-A55", 1},
        {0xd07, "Cortex-A57", 2},
        {0xd08, "Cortex-A72", 2},
        {0xd0b, "Cortex-A76", 3},
        {0xd41, "Cortex-A78", 3},
        {0xd44, "Cortex-X1", 4},
        {0xd46, "Cortex-A510", 1},
        {0xd47, "Cortex-A710", 3},
        {0xd48, "Cortex-X2", 4},
        {0xd4d, "Cortex-A715", 3},
        {0xd4e, "Cortex-X3", 4},
        {0xd80, "Cortex-A520", 1},
        {0xd81, "Cortex-A720", 3},
        {0xd82, "Cortex-X4", 4},
        {0xd85, "Cortex-X925", 4},
        {0xd87, "Cortex-A725", 3},
    };

    inline known_part const* find_part(midr m) {
        if (m.implementer != 0x41) 
            return nullptr;
        for (auto const& k : arm_parts)
            if (k.part == m.part)
                return &k;
        return nullptr;
    }

    inline std::string part_name(midr m) {
        if (known_part const* k = find_part(m))
            return k->name;
        char buf[32];
        std::snprintf(buf, sizeof buf, "impl 0x%02x part 0x%03x", m.implementer, m.part);
        return buf;
    }

    struct cpu_facts {
        midr id;
        long capacity = 0;              // cpu_capacity, 0 = not available
        long max_khz = 0;               // cpuinfo_max_freq, 0 = not available
        long l2_kib = 0;                // private L2 cache size
        long l3_kib = 0;                // shared cache size
        std::string l3_shared;          // CPUs sharing that cache, e.g. "0-9"
        long cluster_id = -1;           // topology/cluster_id, -1 = not available
    };

    struct core_group {
        core_class cls = core_class::big;
        int cluster = 0;
        std::vector<int> cpus;
    };

    struct topology {
        std::vector<core_class> cpu_class;      // indexed by OS CPU number
        std::vector<cpu_facts> facts;           // indexed by OS CPU number
        std::vector<int> cpu_cluster;           // indexed by OS CPU number
        std::string source;
        std::string cluster_source;
        std::string note;

        core_class class_of_cpu(int cpu) const {
            return cpu >= 0 && std::size_t(cpu) < cpu_class.size() ? cpu_class[cpu] : core_class::big;
        }

        std::size_t count(core_class c) const {
            return std::size_t(std::count(cpu_class.begin(), cpu_class.end(), c));
        }

        std::vector<int> cpus_of(core_class c) const {
            std::vector<int> v;
            for (std::size_t i = 0; i != cpu_class.size(); ++i)
                if (cpu_class[i] == c)
                    v.push_back(int(i));
            return v;
        }

        bool asymmetric() const {
            return count(core_class::big) && count(core_class::little);
        }

        int cluster_of_cpu(int cpu) const {
            return cpu >=0 && std::size_t(cpu) < cpu_cluster.size() ? cpu_cluster[cpu] : 0;
        }

        int num_clusters() const {
            int n = 0;
            for (int c : cpu_cluster)
                n = std::max(n, c + 1);
            return n;
        }

        std::vector<core_group> groups() const {
            std::vector<core_group> g;
            for (core_class c : {core_class::big, core_class::little})
                for (int k = 0; k != num_clusters(); ++k) {
                    core_group grp{c, k, {}};
                    for (std::size_t cpu = 0; cpu != cpu_class.size(); ++cpu)
                        if (cpu_class[cpu] == c && cpu_cluster[cpu] == k)
                            grp.cpus.push_back(int(cpu));
                    if (!grp.cpus.empty())
                        g.push_back(std::move(grp));
                }
            return g;
        }
    };

    namespace detail {

        inline std::string sysfs_root() {
            char const* r = std::getenv("CHALPX_SYSFS");
            return r && *r ? r : "/sys";
        }

        inline std::string read_line(std::string const& path) {
            std::ifstream f(path);
            std::string s;
            std::getline(f, s);
            return s;
        }

        inline long read_long(std::string const& path) {
            std::string const s = read_line(path);
            return s.empty() ? 0 : std::atol(s.c_str());
        }

        inline long parse_kib(std::string const& s) {
            if (s.empty())
                return 0;
            long v = std::atol(s.c_str());
            if (s.back() == 'M')
                v *= 1024;
            return v;
        }

        inline cpu_facts read_cpu(int cpu) {
            std::string const base = sysfs_root() + "/devices/system/cpu/cpu" + std::to_string(cpu);
            cpu_facts f;
            std::string const m = read_line(base + "/regs/identification/midr_el1");
            if(!m.empty())
                f.id = decode_midr(std::strtoull(m.c_str(), nullptr, 16));
            f.capacity = read_long(base + "/cpu_capacity");
            f.max_khz = read_long(base + "/cpufreq/cpuinfo_max_freq");
            for (int idx = 0; idx != 8; ++idx) {
                std::string const c = base + "/cache/index" + std::to_string(idx);
                long const level = read_long(c + "/level");
                if (!level)
                    continue;
                if (read_line(c + "/type") == "Instruction")
                    continue;
                long const kib = parse_kib(read_line(c + "/size"));
                if (level == 2)
                    f.l2_kib = kib;
                if (level >= 3) {
                    f.l3_kib = kib;
                    f.l3_shared = read_line(c + "/shared_cpu_list");
                }
            }
            std::string const cid = read_line(base + "/topology/cluster_id");
            f.cluster_id = cid.empty() ? -1 : std::atol(cid.c_str());
            return f;
        }

        // Split CPUs into big and LITTLE by a number per CPU (bigger number =
        // faster). The CPUs with the largest value are big, all others LITTLE.
        // Returns false if every CPU has the same value (or none has one).
        inline bool split_by_value(topology& t, std::vector<long> const& v) {
            long hi = 0, lo = 0;
            bool any = false;
            for (long x : v)
                if (x > 0) {
                    hi = any ? std::max(hi, x) : x;
                    lo = any ? std::min(lo, x) : x;
                    any = true;
                }
            if (!any || hi == lo)
                return false;
            for (std::size_t c = 0; c != v.size(); ++c)
                t.cpu_class[c] = v[c] == hi ? core_class::big : core_class::little;
            return true;
        }

    } // namespace detail

    // Classify by core design (MIDR part). Each distinct part is one kind of
    // core. Kinds are ranked by the best capacity among their CPUs, then by
    // the best max frequency, then by the known-part table. The top kind is
    // big; every other kind is LITTLE.
    // Returns false if the machine has only one kind of core (or no MIDR).
    inline bool classify_by_parts(topology& t) {
        // part key -> {capacity, max_khz, table_rank}
        struct score
        {
            long capacity = 0;
            long khz = 0;
            int rank = 0;
            auto key() const {
                return std::tuple(capacity, khz, rank);
            }
        };
        std::map<unsigned, score> kinds;
        for (auto const& f : t.facts) {
            if (!f.id.valid())
                return false;
            unsigned const key = (f.id.implementer << 12) | f.id.part;
            score& s = kinds[key];
            s.capacity = std::max(s.capacity, f.capacity);
            s.khz = std::max(s.khz, f.max_khz);
            known_part const* k = find_part(f.id);
            s.rank = k ? k->rank : 0;
        }
        if (kinds.size() < 2)
            return false;
        unsigned best = kinds.begin()->first;
        for (auto const& [key, s] : kinds)
            if (kinds[best].key() < s.key())
                best = key;
        for (std::size_t c = 0; c != t.facts.size(); ++c) {
            unsigned const key = (t.facts[c].id.implementer << 12) | t.facts[c].id.part;
            t.cpu_class[c] = key == best ? core_class::big : core_class::little;
        }
        if (kinds.size() > 2)
            t.note = std::to_string(kinds.size()) + 
                " kinds of core: the fastest kind is BIG, all others LITTLE";
        score const& b = kinds[best];
        bool tie = false;
        for (auto const& [key, s] : kinds)
            if (key != best && s.key() == b.key())
                tie = true;
        if (tie)
            t.note += 
                "two kinds of core rank the same; check the measured per-core speeds";
        return true;
    }

    // Number the clusters 0, 1, ... Two CPUs are in the same cluster if they
    // share the last-level cache (same l3_shared list). If no CPU reports an
    // L3, use topology/cluster_id instead. If neither exists, everything is
    // cluster 0. Clusters are numbered in order of their lowest CPU, so on
    // the Spark CPUs 0-9 are cluster 0 and 10-19 cluster 1.
    // Sets t.cpu_cluster and t.cluster_source.
    inline void assign_clusters(topology& t) {
        std::size_t const n = t.facts.size();
        t.cpu_cluster.assign(n, 0);
        bool any_l3 = false, any_id = false;
        for (auto const& f : t.facts) {
            any_l3 |= !f.l3_shared.empty();
            any_id |= f.cluster_id >= 0;
        }
        if (!any_l3 && !any_id) {
            t.cluster_source = "none found (one cluster)";
            return;
        }
        // key of each CPU: its L3 sharing list, or its cluster_id as text
        std::map<std::string, int> number;
        for (std::size_t c = 0; c != n; ++c) {
            std::string const key = any_l3 ? t.facts[c].l3_shared : std::to_string(t.facts[c].cluster_id);
            auto it = number.find(key);
            if (it == number.end())
                it = number.emplace(key, int(number.size())).first;
            t.cpu_cluster[c] = it->second;
        }
        t.cluster_source = any_l3 ? "shared L3 (cache/index*/shared_cpu_list)" : "topology/cluster_id";
    }

    inline topology detect() {
        topology t;
        char const* nc = std::getenv("CHALPX_NCPU");
        int const ncpu = nc && *nc ? std::atoi(nc) : int(sysconf(_SC_NPROCESSORS_CONF));
        t.cpu_class.assign(std::size_t(ncpu), core_class::big);
        for (int c = 0; c!= ncpu; ++c)
            t.facts.push_back(detail::read_cpu(c));
        assign_clusters(t);

        char const* env = std::getenv("CHALPX");
        if (env && std::string_view(env) == "off") {
            t.source = "CHALPX=off (all cores big)";
            return t;
        }
        if (env && *env) {
            t.source = std::string("CHALPX=") + env;
            std::string_view s(env);
            while (!s.empty()) {
                std::size_t const semi = s.find(';');
                std::string_view kv = s.substr(0, semi);
                s = semi == std::string_view::npos ? std::string_view{} : s.substr(semi + 1);
                std::size_t const eq = kv.find('=');
                if (eq == std::string_view::npos)
                    continue;
                std::string_view const k = kv.substr(0, eq);
                if (k == "big"  || k == "little")
                    for (int c : parse_cpu_list(kv.substr(eq + 1)))
                        if (c >= 0 && c < ncpu)
                            t.cpu_class[c] = k == "big" ? core_class::big : core_class::little;
            }
            return t;
        }
        if (classify_by_parts(t)) {
            t.source = "MIDR_EL1 (core design per CPU)";
            return t;
        }
        std::vector<long> cap, khz;
        for (auto const& f : t.facts) {
            cap.push_back(f.capacity);
            khz.push_back(f.max_khz);
        }
        if (detail::split_by_value(t, cap)) {
            t.source = "cpu_capacity";
            return t;
        }
        if (detail::split_by_value(t, khz)) {
            t.source = "cpuinfo_max_freq";
            return t;
        }
        t.source = "no asymmetry found (every core is big)";
        t.note = 
            "this project requires real BIG and LITTLE cores";
        return t;
    }

    inline topology const& machine() {
        static topology const t = detect();
        return t;
    }

    inline std::string cpu_list_string(std::vector<int> const& v) {
        std::string s;
        for (std::size_t i = 0; i < v.size();) {
            std::size_t j = i;
            while (j + 1 < v.size() && v[j + 1] == v[j] + 1)
                ++j;
            if (!s.empty())
                s += ',';
            s += std::to_string(v[i]);
            if (j > i)
                s += '-' + std::to_string(v[j]);
            i = j + 1;
        }
        return s;
    }

    inline void print_classes(topology const& t, std::FILE* out = stdout) {
        std::fprintf(out, "core classes: %s\n", t.source.c_str());
        for (core_class c : {core_class::big, core_class::little}) {
            std::vector<int> const cpus = t.cpus_of(c);
            if (cpus.empty())
                continue;
            cpu_facts const& f = t.facts[std::size_t(cpus.front())];
            std::fprintf(out, 
                "  %-6s %2zu cpus  %-12s %-12s cap %4ld  %5ld MHz  L2 %5ld KiB\n",
                name(c), cpus.size(), cpu_list_string(cpus).c_str(),
                f.id.valid() ? part_name(f.id).c_str() : "?", f.capacity,
                f.max_khz / 1000, f.l2_kib);
        }
        std::fprintf(out, "clusters: %d, from %s\n", t.num_clusters(), t.cluster_source.c_str());
        for (auto const& g : t.groups()) {
            cpu_facts const& f = t.facts[std::size_t(g.cpus.front())];
            std::fprintf(out,
                "  cluster %d  %-6s %-10s L3 %6ld KiB  cap %4ld\n", g.cluster,
                name(g.cls), cpu_list_string(g.cpus).c_str(), f.l3_kib,
                f.capacity);
        }
        bool const gb10 = [&] {
            bool x925 = false, a725 = false;
            for (auto const& f : t.facts) {
                x925 |= f.id.implementer == 0x41 && f.id.part == 0xd85;
                a725 |= f.id.implementer == 0x41 && f.id.part == 0xd87;
            }
            return x925 && a725;
        }();
        if (gb10)
            std::fprintf(
                out, "  X925 + A725: looks like NVIDIA GB10 (DGX Spark)\n");
        if (!t.note.empty())
            std::fprintf(out, "  NOTE: %s\n", t.note.c_str());
    }

} // namespace chalpx
