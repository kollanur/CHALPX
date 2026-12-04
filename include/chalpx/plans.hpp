//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Plan files: store learned configurations so a later run of the same
// program on the same machine can start from them instead of learning again.
//
// File format, one record per line:
//   loop <name> <n> <share> <scheme> <grain> <a_big> <a_LITTLE> <8 speeds>
//   graph <batch key> seq|graph <reverse> <k> <share_1> ... <share_k> [tentative]
//   sticky <mode|group key> <set> <8 weights>
//
// A loop is saved with its best point so far, even if its search has not
// finished. A graph batch whose learner has not finished is marked
// "tentative": the next run skips the search and only confirms that point
// against the model point and sequential execution.
//
// A loaded loop starts in exploit with its drift watch enabled, so a changed
// machine or input sends it back to learning after three bad windows.
// Lines that do not parse, and loops whose item count differs, are ignored.

#pragma once

#include <chalpx/graph.hpp>
#include <chalpx/split.hpp>
#include <chalpx/sticky.hpp>

#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace chalpx {

    struct loop_plan_entry
    {
        loop_learner::point pt;
        double rates[2][max_clusters] = {};
    };

    struct graph_plan_entry
    {
        graph_point p;
        bool tentative = false;    // saved before the learner was done
    };

    struct plan_book
    {
        std::map<std::string, loop_plan_entry> loops;      // key: name:n
        std::map<std::string, graph_plan_entry> graphs;    // key: batch key
        std::map<std::string, split_plan> sticky;    // key: mode|group key

        // a quick learner's plan once it is in exploit (its plan
        // while learning is a probe, not worth keeping)
        void put_sticky(std::string const& key, quick_learner const& Q)
        {
            if (!Q.learning())
                sticky[key] = Q.plan();
        }

        void put_graph(std::string const& key, graph_learner const& G)
        {
            graph_plan_entry e;
            e.p = G.best_so_far();
            e.tentative = !G.done();
            graphs[key] = e;
        }

        static std::string loop_key(std::string const& name, std::uint32_t n)
        {
            return name + ":" + std::to_string(n);
        }

        void put(
            std::string const& name, std::uint32_t n, loop_learner const& L)
        {
            loop_plan_entry e;
            e.pt = L.best_point();
            for (int c = 0; c != 2; ++c)
                for (int k = 0; k != max_clusters; ++k)
                    e.rates[c][k] = L.rate(c, k);
            loops[loop_key(name, n)] = e;
        }

        bool save(std::string const& file) const
        {
            std::FILE* f = std::fopen(file.c_str(), "w");
            if (!f)
                return false;
            std::fprintf(
                f, "# CHALPX plans: what each loop and each batch learned\n");
            for (auto const& [key, e] : loops)
            {
                std::size_t const c = key.rfind(':');
                std::fprintf(f, "loop %s %s %.4f %d %u %d %d",
                    key.substr(0, c).c_str(), key.substr(c + 1).c_str(), e.pt.f,
                    int(e.pt.sch), unsigned(e.pt.g), int(e.pt.a[0]),
                    int(e.pt.a[1]));
                for (int cl = 0; cl != 2; ++cl)
                    for (int k = 0; k != max_clusters; ++k)
                        std::fprintf(f, " %.6g", e.rates[cl][k]);
                std::fprintf(f, "\n");
            }
            for (auto const& [key, e] : graphs)
            {
                graph_point const& g = e.p;
                std::fprintf(f, "graph %s %s %d %zu", key.c_str(),
                    g.seq ? "seq" : "graph", int(g.reverse), g.f.size());
                for (double x : g.f)
                    std::fprintf(f, " %.4f", x);
                std::fprintf(f, "%s\n", e.tentative ? " tentative" : "");
            }
            for (auto const& [key, p] : sticky)
            {
                std::fprintf(f, "sticky %s %d", key.c_str(), int(p.set));
                for (int cl = 0; cl != 2; ++cl)
                    for (int k = 0; k != max_clusters; ++k)
                        std::fprintf(f, " %.6g", p.w[cl][k]);
                std::fprintf(f, "%s", p.steal[0] ? " steal" : "");    //
                if (p.ver[0] || p.ver[1])
                    std::fprintf(f, " v%d.%d", int(p.ver[0]),
                        int(p.ver[1]));    // code versions per class
                std::fprintf(f, "\n");
            }
            std::fclose(f);
            return true;
        }

        bool load(std::string const& file)
        {
            std::FILE* f = std::fopen(file.c_str(), "r");
            if (!f)
                return false;
            char line[2048];
            while (std::fgets(line, sizeof line, f))
            {
                std::istringstream in(line);
                std::string what;
                in >> what;
                if (what == "loop")
                {
                    std::string name, n;
                    loop_plan_entry e;
                    int sch = 0, a0 = 0, a1 = 0;
                    unsigned g = 0;
                    in >> name >> n >> e.pt.f >> sch >> g >> a0 >> a1;
                    for (int cl = 0; cl != 2; ++cl)
                        for (int k = 0; k != max_clusters; ++k)
                            in >> e.rates[cl][k];
                    if (!in || sch < 0 || sch > 3)
                        continue;
                    e.pt.sch = scheme(sch);
                    e.pt.g = g;
                    e.pt.a[0] = std::uint8_t(a0);
                    e.pt.a[1] = std::uint8_t(a1);
                    loops[name + ":" + n] = e;
                }
                else if (what == "graph")
                {
                    std::string key, kind;
                    int rev = 1;
                    std::size_t k = 0;
                    in >> key >> kind >> rev >> k;
                    graph_point g;
                    g.seq = kind == "seq";
                    g.reverse = rev != 0;
                    if (!in || k > std::size_t(max_nodes))
                        continue;
                    g.f.resize(k);
                    for (auto& x : g.f)
                        in >> x;
                    if (!in)
                        continue;
                    graph_plan_entry e;
                    e.p = g;
                    std::string flag;
                    in >> flag;
                    e.tentative = flag == "tentative";
                    graphs[key] = e;
                }
                else if (what == "sticky")
                {
                    std::string key;
                    int set = 0;
                    split_plan p;
                    in >> key >> set;
                    for (int cl = 0; cl != 2; ++cl)
                        for (int k = 0; k != max_clusters; ++k)
                            in >> p.w[cl][k];
                    if (!in || set < 0 || set > 2)
                        continue;
                    p.set = core_set(set);
                    std::string tail;
                    in.clear();
                    p.steal[0] = p.steal[1] = false;
                    while (in >> tail)    // "steal"; "v<big>.<LITTLE>"
                    {
                        if (tail == "steal")
                            p.steal[0] = p.steal[1] = true;
                        else if (tail.size() > 1 && tail[0] == 'v')
                        {
                            int b = 0, l = 0;
                            if (std::sscanf(
                                    tail.c_str() + 1, "%d.%d", &b, &l) == 2)
                            {
                                p.ver[0] = std::uint8_t(b);
                                p.ver[1] = std::uint8_t(l);
                            }
                        }
                    }
                    sticky[key] = p;
                }
            }
            std::fclose(f);
            return true;
        }
    };

}    // namespace chalpx
