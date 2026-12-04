//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Benchmark helper, not part of the CHALPX runtime: was the machine quiet
// during a measurement?
//
// A shared node may run services outside the batch system (for example a
// vLLM server) that an exclusive job allocation does not stop. When such a
// service is busy it uses CPU time and memory bandwidth. Without root it
// cannot be stopped, so every measurement is wrapped like this:
//   chalpx::quiet_check q;            // finds the watched processes
//   auto a = q.take();  run();  auto b = q.take();
//   auto v = q.compare(a, b);             // v.quiet == false: throw the run away
// Two signals, both from /proc and both readable without root:
//   * watched processes: total CPU time (user + system) of every process
//     whose name or command line contains a watched word. Default word
//     "EngineCor" (vLLM names its engine process "VLLM::EngineCore"; Linux
//     cuts the name to 15 letters). Change with CHALPX_QUIET_WATCH="a,b,c".
//     If they used more than CHALPX_QUIET_MAX_PCT percent of one core
//     during the run (default 2), the run is not quiet. The limit is a rate
//     because idle service processes still use a little CPU time.
//   * other CPU time: all busy time on the machine (/proc/stat) minus our
//     own process's. Reported, and used only if CHALPX_QUIET_OTHER_MS is set
//     (a run with more than that many ms of other work is not quiet).
// The kernel counts CPU time in ticks of 1/100 s (10 ms), so a run must
// last long enough for these numbers to mean anything. Short kernels are
// grouped: the check wraps one whole repetition, not one kernel call.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace chalpx {

    // CPU time (user + system) of process `pid` in clock ticks, or -1 if it
    // is gone or unreadable. From /proc/<pid>/stat, where field 2 is the
    // name in parentheses (which may contain spaces), so we start after the
    // LAST ')'. After it come field 3 (state) ... field 14 (utime) and
    // field 15 (stime).
    inline long long proc_cpu_ticks(int pid)
    {
        std::ifstream f("/proc/" + std::to_string(pid) + "/stat");
        std::string s;
        if (!std::getline(f, s))
            return -1;
        std::size_t const close = s.rfind(')');
        if (close == std::string::npos)
            return -1;
        std::istringstream in(s.substr(close + 1));
        std::string field;
        long long utime = 0, stime = 0;
        // tokens after ')' are fields 3, 4, 5, ...: utime is the 12th, stime the 13th
        for (int k = 3; k <= 15 && (in >> field); ++k)
        {
            if (k == 14)
                utime = std::atoll(field.c_str());
            if (k == 15)
                stime = std::atoll(field.c_str());
        }
        return utime + stime;
    }

    // Busy ticks of the whole machine: user + nice + system + irq + softirq
    // + steal, from the first line of /proc/stat.
    inline long long machine_busy_ticks()
    {
        std::ifstream f("/proc/stat");
        std::string cpu;
        long long user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0,
                  softirq = 0, steal = 0;
        f >> cpu >> user >> nice >> sys >> idle >> iowait >> irq >> softirq >>
            steal;
        return user + nice + sys + irq + softirq + steal;
    }

    struct quiet_verdict
    {
        bool quiet = true;
        double watched_ms =
            0;                  // CPU time the watched processes used meanwhile
        double other_ms = 0;    // CPU time everything except us used meanwhile
        std::string who;        // which watched processes moved
    };

    class quiet_check
    {
    public:
        struct snapshot
        {
            std::vector<std::pair<int, long long>> watched;    // pid, ticks
            long long busy = 0, self = 0;
            double wall_s = 0;
        };

        quiet_check()
        {
            char const* w = std::getenv("CHALPX_QUIET_WATCH");
            std::string list = w && *w ? w : "EngineCor";
            std::size_t pos = 0;
            while (pos <= list.size())
            {
                std::size_t const comma = list.find(',', pos);
                std::string const word = list.substr(pos, comma - pos);
                if (!word.empty())
                    words_.push_back(word);
                if (comma == std::string::npos)
                    break;
                pos = comma + 1;
            }
            if (char const* m = std::getenv("CHALPX_QUIET_MAX_PCT"))
                max_pct_ = std::atof(m);
            if (char const* m = std::getenv("CHALPX_QUIET_OTHER_MS"))
                other_limit_ms_ = std::atof(m);
            rescan();
        }

        // Look for the watched processes again (they may restart).
        void rescan()
        {
            pids_.clear();
            names_.clear();
            DIR* d = opendir("/proc");
            if (!d)
                return;
            int const self = int(getpid());
            while (dirent* e = readdir(d))
            {
                int const pid = std::atoi(e->d_name);
                if (pid <= 0 || pid == self)
                    continue;
                std::string const base = "/proc/" + std::string(e->d_name);
                std::string comm, cmd;
                std::ifstream cm(base + "/comm");
                std::getline(cm, comm);
                std::ifstream c(base + "/cmdline");
                std::getline(
                    c, cmd, '\0');    // argv[0] (vLLM rewrites it to its title)
                for (auto const& w : words_)
                    if (comm.find(w) != std::string::npos ||
                        cmd.find(w) != std::string::npos)
                    {
                        pids_.push_back(pid);
                        names_.push_back(comm);
                        break;
                    }
            }
            closedir(d);
        }

        snapshot take() const
        {
            snapshot s;
            for (int p : pids_)
                s.watched.emplace_back(p, proc_cpu_ticks(p));
            s.busy = machine_busy_ticks();
            s.self = proc_cpu_ticks(int(getpid()));
            s.wall_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch())
                           .count();
            return s;
        }

        quiet_verdict compare(snapshot const& a, snapshot const& b) const
        {
            quiet_verdict v;
            double const ms_per_tick = 1000.0 / double(sysconf(_SC_CLK_TCK));
            for (std::size_t i = 0;
                 i != a.watched.size() && i != b.watched.size(); ++i)
            {
                long long const d = b.watched[i].second - a.watched[i].second;
                if (a.watched[i].second < 0 || b.watched[i].second < 0 ||
                    d == 0)
                    continue;
                v.watched_ms += double(d) * ms_per_tick;
                v.who += (v.who.empty() ? "" : ",") + names_[i] + "(" +
                    std::to_string(a.watched[i].first) + ")";
            }
            v.other_ms =
                double((b.busy - a.busy) - (b.self - a.self)) * ms_per_tick;
            if (v.other_ms < 0)
                v.other_ms = 0;
            double const wall_ms = (b.wall_s - a.wall_s) * 1000.0;
            // one tick (10 ms) always counts as allowed: below that we can't tell
            double const allowed =
                std::max(ms_per_tick, max_pct_ / 100.0 * wall_ms);
            v.quiet = v.watched_ms <= allowed &&
                (other_limit_ms_ < 0 || v.other_ms <= other_limit_ms_);
            return v;
        }

        std::size_t num_watched() const
        {
            return pids_.size();
        }

        // e.g. "watching 2 processes matching EngineCor: VLLM::EngineCor(4123) ..."
        std::string describe() const
        {
            std::string s = "quiet check: watching " +
                std::to_string(pids_.size()) + " process(es) matching";
            for (auto const& w : words_)
                s += " '" + w + "'";
            for (std::size_t i = 0; i != pids_.size(); ++i)
                s += (i ? ", " : ": ") + names_[i] + "(" +
                    std::to_string(pids_[i]) + ")";
            if (pids_.empty())
                s +=
                    " (none found: vLLM stopped, or not visible from this job)";
            return s;
        }

    private:
        std::vector<std::string> words_;
        std::vector<int> pids_;
        std::vector<std::string> names_;
        double other_limit_ms_ = -1;
        double max_pct_ = 2.0;
    };

    // Run `f` until it runs quietly or `tries` runs were noisy. Returns the
    // verdict of the last try; f gets the try number. Use it around ONE
    // repetition of a measurement.
    template <typename F>
    quiet_verdict run_quietly(
        quiet_check const& q, int tries, F&& f, int* used_tries = nullptr)
    {
        quiet_verdict v;
        int t = 0;
        for (; t != tries; ++t)
        {
            auto const a = q.take();
            f(t);
            auto const b = q.take();
            v = q.compare(a, b);
            if (v.quiet)
                break;
        }
        if (used_tries)
            *used_tries = t == tries ? tries : t + 1;
        return v;
    }

}    // namespace chalpx
