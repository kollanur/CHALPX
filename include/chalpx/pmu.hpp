//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Count hardware events (cycles, instructions, cache refills, ...) on the
// calling thread, using the PMU of the core it is pinned to. Uses
// perf_event_open directly; needs no HPX and no root when
// perf_event_paranoid <= 1.
//
// On a heterogeneous Arm chip each core design has its own PMU
// (e.g. armv8_pmuv3_0 and armv8_pmuv3_1), and each PMU lists its CPUs in
// /sys/bus/event_source/devices/<pmu>/cpus. An event opened on one PMU
// counts nothing while the thread runs on a core of the other design, so
// the PMU is chosen from the CPU the thread is pinned to. Small cores may
// have fewer general counters (5 on Cortex-A725), so keep an event group to
// at most that many events besides cpu_cycles.
//
//   chalpx::counters c;
//   c.open({"cpu_cycles", "inst_retired", "l2d_cache_refill"});   // this thread
//   auto a = c.read(); work(); auto b = c.read();
//   auto d = b - a;   // d.v[i]: count of event i, d.running: time counted

#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <linux/perf_event.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <chalpx/topology.hpp>    // parse_cpu_list

namespace chalpx {

    struct core_pmu
    {
        std::string name;          // e.g. armv8_pmuv3_1
        std::uint32_t type = 0;    // perf "type" number of this PMU
        std::vector<int> cpus;     // the CPUs it counts on
    };

    namespace detail {

        inline std::string pmu_root()
        {
            char const* root = std::getenv("CHALPX_SYSFS");
            return std::string(root && *root ? root : "/sys") +
                "/bus/event_source/devices";
        }

        inline std::string read_first_line(std::string const& path)
        {
            std::ifstream input(path);
            std::string line;
            std::getline(input, line);
            return line;
        }

        // Arm's "common architectural and microarchitectural" event numbers.
        // Used when the PMU's events/ folder does not list a name.
        struct arm_event
        {
            char const* name;
            std::uint64_t code;
        };
        inline constexpr arm_event arm_common_events[] = {
            {"l1d_cache_refill", 0x03},
            {"l1d_cache", 0x04},
            {"inst_retired", 0x08},
            {"mem_access", 0x13},
            {"cpu_cycles", 0x11},
            {"l2d_cache", 0x16},
            {"l2d_cache_refill", 0x17},
            {"l2d_cache_wb", 0x18},
            {"bus_access", 0x19},
            {"stall_frontend", 0x23},
            {"stall_backend", 0x24},
            {"ll_cache_rd", 0x36},
            {"ll_cache_miss_rd", 0x37},
            {"bus_access_rd", 0x60},
            {"bus_access_wr", 0x61},
        };

    }    // namespace detail

    // Every PMU that names its CPUs (that is, every core PMU on a
    // heterogeneous machine). Read once.
    inline std::vector<core_pmu> const& core_pmus()
    {
        static std::vector<core_pmu> const pmus = [] {
            std::vector<core_pmu> v;
            std::string const root = detail::pmu_root();
            if (DIR* d = opendir(root.c_str()))
            {
                while (dirent* e = readdir(d))
                {
                    std::string const n = e->d_name;
                    if (n.empty() || n[0] == '.')
                        continue;
                    std::string const cpus =
                        detail::read_first_line(root + "/" + n + "/cpus");
                    std::string const type =
                        detail::read_first_line(root + "/" + n + "/type");
                    // core PMUs have an events/ folder with cpu_cycles
                    // (armv8) or cpu-cycles (x86 hybrid: cpu_core/cpu_atom)
                    bool const core = !detail::read_first_line(
                                          root + "/" + n + "/events/cpu_cycles")
                                           .empty() ||
                        !detail::read_first_line(
                            root + "/" + n + "/events/cpu-cycles")
                             .empty();
                    if (cpus.empty() || type.empty() || !core)
                        continue;
                    v.push_back({n, std::uint32_t(std::atol(type.c_str())),
                        parse_cpu_list(cpus)});
                }
                closedir(d);
            }
            std::sort(
                v.begin(), v.end(), [](core_pmu const& a, core_pmu const& b) {
                    return a.name < b.name;
                });
            return v;
        }();
        return pmus;
    }

    inline core_pmu const* pmu_of_cpu(int cpu)
    {
        for (auto const& p : core_pmus())
            if (std::find(p.cpus.begin(), p.cpus.end(), cpu) != p.cpus.end())
                return &p;
        return nullptr;
    }

    // The raw event number of `name` on this PMU: from
    // /sys/bus/event_source/devices/<pmu>/events/<name> ("event=0x0017"),
    // else from Arm's common event table (armv8 PMUs only).
    inline std::optional<std::uint64_t> event_code(
        core_pmu const& p, std::string const& name)
    {
        std::string const s = detail::read_first_line(
            detail::pmu_root() + "/" + p.name + "/events/" + name);
        if (s.rfind("event=", 0) == 0 && s.find(',') == std::string::npos)
            return std::strtoull(s.c_str() + 6, nullptr, 0);
        if (p.name.rfind("armv8", 0) == 0)
            for (auto const& e : detail::arm_common_events)
                if (name == e.name)
                    return e.code;
        return std::nullopt;
    }

    // Open one counter for the calling thread (pid 0), on any CPU (-1).
    // group_fd = -1 makes it a group leader; otherwise it joins that group,
    // so all events of a group are counted over exactly the same time.
    // Returns the file descriptor, or -1 (errno says why).
    inline int open_event(
        std::uint32_t type, std::uint64_t config, int group_fd)
    {
        perf_event_attr a;
        std::memset(&a, 0, sizeof a);
        a.size = sizeof a;
        a.type = type;
        a.config = config;
        a.disabled = 0;    // count from the moment it is opened
        a.exclude_kernel =
            1;    // only our own code (allowed at paranoid 1 or 2)
        a.exclude_hv = 1;
        a.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED |
            PERF_FORMAT_TOTAL_TIME_RUNNING;
        return int(syscall(SYS_perf_event_open, &a, 0 /* this thread */,
            -1 /* any cpu */, group_fd, 0UL));
    }

    // A group of counters on the calling thread. Values only grow; take two
    // samples and subtract.
    class counters
    {
    public:
        struct sample
        {
            std::vector<std::uint64_t> v;
            std::uint64_t enabled = 0;    // ns the group existed
            std::uint64_t running = 0;    // ns it was really counting
            sample operator-(sample const& o) const
            {
                sample d;
                d.v.resize(v.size());
                for (std::size_t i = 0; i != v.size() && i != o.v.size(); ++i)
                    d.v[i] = v[i] - o.v[i];
                d.enabled = enabled - o.enabled;
                d.running = running - o.running;
                return d;
            }
            // false if the kernel had to share counters (multiplexing)
            bool exact() const
            {
                return running == enabled && running != 0;
            }
        };

        counters() = default;
        counters(counters const&) = delete;
        counters& operator=(counters const&) = delete;
        counters(counters&& o) noexcept
        {
            *this = std::move(o);
        }
        counters& operator=(counters&& o) noexcept
        {
            close();
            fds_ = std::move(o.fds_);
            names_ = std::move(o.names_);
            pmu_ = std::move(o.pmu_);
            error_ = std::move(o.error_);
            o.fds_.clear();
            return *this;
        }
        ~counters()
        {
            close();
        }

        // Opens the events this thread's PMU knows; unknown names are left
        // out (see names()). `cpu` is the core the thread is pinned to.
        bool open(
            std::vector<std::string> const& wanted, int cpu = sched_getcpu())
        {
            close();
            core_pmu const* p = pmu_of_cpu(cpu);
            if (!p)
            {
                error_ = "no core PMU lists cpu " + std::to_string(cpu);
                return false;
            }
            pmu_ = p->name;
            for (auto const& n : wanted)
            {
                auto const code = event_code(*p, n);
                if (!code)
                {
                    skipped_ += (skipped_.empty() ? "" : ",") + n;
                    continue;
                }
                int const fd = open_event(
                    p->type, *code, fds_.empty() ? -1 : fds_.front());
                if (fd < 0)
                {
                    error_ = "perf_event_open(" + n +
                        ") failed: " + std::strerror(errno) +
                        " (check /proc/sys/kernel/perf_event_paranoid)";
                    close();
                    return false;
                }
                fds_.push_back(fd);
                names_.push_back(n);
            }
            if (fds_.empty())
                error_ = "none of the events exist on " + pmu_;
            return !fds_.empty();
        }

        sample read() const
        {
            sample s;
            if (fds_.empty())
                return s;
            std::vector<std::uint64_t> buf(3 + fds_.size());
            ssize_t const got =
                ::read(fds_.front(), buf.data(), buf.size() * 8);
            if (got < ssize_t(3 * 8))
                return s;
            std::size_t const nr = std::min<std::size_t>(buf[0], fds_.size());
            s.enabled = buf[1];
            s.running = buf[2];
            s.v.assign(buf.begin() + 3, buf.begin() + 3 + std::ptrdiff_t(nr));
            return s;
        }

        bool ok() const
        {
            return !fds_.empty();
        }
        std::vector<std::string> const& names() const
        {
            return names_;
        }
        // index of an event in a sample, or -1 if it was not opened
        int index(std::string const& n) const
        {
            auto it = std::find(names_.begin(), names_.end(), n);
            return it == names_.end() ? -1 : int(it - names_.begin());
        }
        std::string const& pmu() const
        {
            return pmu_;
        }
        std::string const& error() const
        {
            return error_;
        }
        std::string const& skipped() const
        {
            return skipped_;
        }

    private:
        void close()
        {
            for (int fd : fds_)
                ::close(fd);
            fds_.clear();
            names_.clear();
        }

        std::vector<int> fds_;
        std::vector<std::string> names_;
        std::string pmu_, error_, skipped_;
    };

}    // namespace chalpx
