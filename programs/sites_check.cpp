//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// sites_check: print the CHALPX plugin's loop records and graph
// records that are INSIDE this binary (ELF sections chalpx_sites and
// chalpx_graph), and check them. No HPX.
// The records come from four files the plugin analyzed at build time:
//   programs/kernels.cpp      the twelve loops and seven steps of chalpx_bench
//   programs/apps.cpp         the three whole programs (cg, mp, pb)
//   tests/plugin_cases.cpp    eight small loops with other patterns
//   tests/graph_cases.cpp     twenty-one small steps, one per graph rule
// Expected verdicts are in the tables below; for the twelve loops, the
// hand-written kind is shown next to it.
//   ./sites_check            exit code 0 = every record as expected
//   readelf -x chalpx_graph ./sites_check      the raw bytes

#include <chalpx/model.hpp>
#include <chalpx/sites.hpp>
#include <chalpx/steps.hpp>

#include "kernels.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

    struct expected
    {
        char const* name;
        chalpx::loop_kind kind;
        std::uint32_t flags;    // these flags must be set (others may be)
        char const* note;
    };

    using K = chalpx::loop_kind;
    expected const want[] = {
        {"fma", K::compute, 0, ""},
        {"chain", K::latency, 0, ""},
        {"l2", K::cache, chalpx::has_reuse, ""},
        {"triad", K::stream, 0, ""},
        {"store", K::store, 0, ""},
        {"gather", K::gather, 0, ""},
        {"jacobi", K::stream, 0,
            "the hand label was cache: its 16 MiB fit the caches, which the source cannot show"},
        {"spmv", K::gather, chalpx::uneven_data,
            "row lengths come from rowp[]"},
        {"stencil", K::stream, 0, ""},
        {"gemm", K::compute, 0, ""},
        {"nbody", K::compute, 0, ""},
        {"mandel", K::latency, chalpx::uneven_data,
            "the while loop stops when |z| > 2"},
        {"t-triangle", K::stream, chalpx::uneven_item,
            "a chain over memory (0.12 flops/B) is a memory loop; the hand label was latency"},
        {"t-scatter", K::gather, 0, ""},
        {"t-while", K::latency, chalpx::uneven_data, ""},
        {"t-copy", K::stream, 0, ""},
        {"t-fill", K::store, 0, ""},
        {"t-blocked", K::cache, chalpx::has_reuse, ""},
        {"t-math", K::compute, 0, "exp and sin count 8 flops each"},
        {"t-opaque", K::stream, chalpx::opaque_call,
            "the call's cost is unknown"},
        // the loops of the three programs
        {"cg-spmv", K::gather, chalpx::uneven_data,
            "7-point rows, through col[]"},
        {"cg-dot", K::stream, 0,
            "a sum per item: a chain over memory is a memory loop"},
        {"cg-axpy", K::stream, 0, ""},
        {"cg-xpay", K::stream, 0, ""},
        {"mp-diffuse", K::stream, 0, ""},
        {"mp-react", K::latency, 0, "16 dependent Euler steps per cell"},
        {"mp-advect", K::stream, 0,
            "the cell index goes through locals: the plugin does not see the gather"},
        {"mp-pressure", K::gather, chalpx::uneven_data, ""},
        {"mp-couple", K::stream, 0, ""},
        {"mp-energy", K::stream, 0, "a row sum: memory, not latency"},
        {"pb-mm", K::compute, 0, ""},
        {"pb-mv", K::stream, 0, "a dot product per row of A2"},
        {"pb-mvt", K::stream, 0, ""},
    };

    // what the graph record of every loop call should say.
    // waits: "k:WHY ..." for each earlier call k it waits for (WHY as
    // short_name: RAW, WAR, WAW, alias, shared, opaque); flush: the mask of
    // calls that must be done before the statements after this call.
    struct expected_node
    {
        char const* step;
        std::uint32_t index;
        char const* waits;
        std::uint32_t flush;
        bool opaque;
        char const* note;
    };
    expected_node const want_nodes[] = {
        // the seven two-loop steps, as graphs
        {"fma+store", 1, "", 0, false, ""},
        {"nbody+stencil", 1, "", 0, false, ""},
        {"chain+gather", 1, "", 0, false, ""},
        {"mandel+triad", 1, "", 0, false, ""},
        {"spmv+l2", 1, "", 0, false, ""},
        {"triad+store", 1, "0:alias", 0, false,
            "two stream_data references: checked at run time"},
        {"stencil+stencil", 0, "", 0x1, false,
            "g.flip = !g.flip writes a member of g, which sweep 0 reads"},
        {"stencil+stencil", 1, "0:WAW", 0x3, false,
            "the second sweep writes the same grid"},
        // the programs
        {"cg", 1, "0:RAW", 0x2, false,
            "alpha = rr / sum(pq) needs the dot product (and so the spmv)"},
        {"cg", 2, "", 0, false, "x += alpha p: free"},
        {"cg", 3, "0:RAW", 0, false, "r -= alpha q reads q"},
        {"cg", 4, "3:RAW", 0x10, false,
            "rr_new = sum(rrp) needs the dot product"},
        {"cg", 5, "0:WAR 1:WAR 2:WAR 3:RAW", 0, false,
            "p = r + beta p writes p, which 0-2 read"},
        {"mp", 1, "", 0, false, ""},
        {"mp", 2, "", 0, false, ""},
        {"mp", 3, "", 0, false, ""},
        {"mp", 4, "0:WAW 1:RAW", 0, false, "couple reads Cn, adds into Tn"},
        {"mp", 5, "0:RAW 4:RAW", 0x3F, false, "the swaps need every loop done"},
        {"pb", 1, "0:RAW", 0, false, "D = tmp C needs tmp"},
        {"pb", 2, "", 0, false, "bicg is free of 2mm"},
        {"pb", 3, "", 0, false, ""},
        // tests/graph_cases.cpp
        {"g-indep", 1, "", 0, false, "different objects of unrelated types"},
        {"g-readers", 1, "", 0, false, "both only read `in`"},
        {"g-raw", 1, "0:RAW", 0, false, ""},
        {"g-war", 1, "0:WAR", 0, false, ""},
        {"g-waw", 1, "0:WAW", 0, false, ""},
        {"g-alias", 1, "0:alias", 0, false,
            "two va&: the caller could pass one object twice"},
        {"g-derived", 1, "0:alias", 0, false, "a base and a derived type"},
        {"g-contain", 1, "0:alias", 0, false,
            "p.a could be a (pair_ab holds a va)"},
        {"g-fields", 1, "", 0, false, "p.a and p.b are different members"},
        {"g-prefix", 1, "0:RAW", 0, false, "the same member p.a"},
        {"g-stmt", 0, "", 0x1, false, "out = sum(a) reads what loop 0 writes"},
        {"g-stmt", 1, "", 0, false, ""},
        {"g-stmt-other", 0, "", 0x0, false, "c.w[3] = 2 does not touch a"},
        {"g-stmt-other", 1, "0:WAW", 0, false, ""},
        {"g-scalar", 0, "", 0x1, false, "s = 3 writes what loop 0 reads"},
        {"g-scalar", 1, "0:WAW", 0, false, ""},
        {"g-swap", 1, "0:alias", 0x3, false,
            "a (read) could be b (written); the swap needs both"},
        {"g-global", 1, "0:shared", 0, false, "g_count is a global"},
        {"g-extern", 1, "0:shared", 0, false, "ext_fn has no body here"},
        {"g-view", 1, "0:shared", 0, false, "view holds a raw pointer"},
        {"g-ctrl", 0, "", 0x1, true, "a loop call inside an if"},
        {"g-noend", 1, "0:opaque", 0x3, true, "no R.end()"},
        {"g-three", 1, "0:RAW", 0, false, ""},
        {"g-three", 2, "", 0, false, ""},
        {"g-size", 0, "", 0x1, false,
            "loop 1's size reads p.a, which loop 0 writes"},
        {"g-size", 1, "0:alias", 0, false,
            "c.w[0] vs p.a: the plugin cannot rule it out, the run time can"},
    };

    std::string waits_text(chalpx::graph_record const& r)
    {
        std::string s;
        for (std::uint32_t k = 0; k != r.index && k != 32; ++k)
            if (r.waits_for(int(k)))
                s += (s.empty() ? "" : " ") + std::to_string(k) + ":" +
                    chalpx::short_name(chalpx::edge_why(r.why[k]));
        return s;
    }

    std::string flag_text(std::uint32_t f)
    {
        std::string s;
        auto add = [&](std::uint32_t bit, char const* t) {
            if (f & bit)
                s += (s.empty() ? "" : ",") + std::string(t);
        };
        add(chalpx::uneven_data, "uneven-data");
        add(chalpx::uneven_item, "uneven-item");
        add(chalpx::has_reuse, "reuse");
        add(chalpx::opaque_call, "opaque");
        add(chalpx::trip_guessed, "guessed");
        add(chalpx::no_item_loop, "no-item-loop");
        return s.empty() ? "-" : s;
    }

}    // namespace

int main()
{
    auto const all = chalpx::compiler_sites();
    std::printf(
        "CHALPX plugin loop records in this binary (section chalpx_sites): %zu\n",
        all.size());
    if (all.size() == 0)
    {
        std::printf(
            "none: this binary was built without the plugin.\nsites: NO PLUGIN\n");
        return 2;
    }
    std::printf("\n  %-11s %-22s %-8s %-8s %7s %7s %7s %7s %6s %8s  %s\n",
        "loop", "file:line", "kind", "hand", "flops", "load B", "store B",
        "ind B", "chain", "flops/B", "flags");
    for (auto const& r : all)
    {
        if (r.magic != chalpx::site_magic)
            continue;
        char where[64];
        std::snprintf(where, sizeof where, "%s:%u", r.file, r.line);
        chalpx::loop_kind const h = kern::hand_kind(r.name);
        std::printf(
            "  %-11s %-22s %-8s %-8s %7.0f %7.0f %7.0f %7.0f %5.0f%% %8.3f  %s\n",
            r.name, where, chalpx::name(r.kind_of()),
            h == K::unknown ? "" : chalpx::name(h), r.flops, r.load_bytes,
            r.store_bytes, r.indirect_bytes, 100 * r.chain_fraction,
            r.intensity, flag_text(r.flags).c_str());
    }
    std::printf(
        "\n  numbers per iteration of the item loop; trip counts the compiler cannot see count 16\n\n");
    int bad = 0, agree_hand = 0, n_hand = 0;
    for (auto const& w : want)
    {
        chalpx::site_record const* r = chalpx::find_site(w.name);
        bool const ok =
            r && r->kind_of() == w.kind && (r->flags & w.flags) == w.flags;
        bad += !ok;
        chalpx::loop_kind const h = kern::hand_kind(w.name);
        if (h != K::unknown && r)
        {
            ++n_hand;
            agree_hand += r->kind_of() == h;
        }
        std::printf("  %s  %-11s want %-8s%s%s -> %s%s%s\n",
            ok ? "ok  " : "FAIL", w.name, chalpx::name(w.kind),
            w.flags ? " +" : "", w.flags ? flag_text(w.flags).c_str() : "",
            r ? chalpx::name(r->kind_of()) : "(no record)",
            *w.note ? "   # " : "", w.note);
    }
    std::printf(
        "\nthe plugin agrees with the hand-written kind on %d of %d benchmark loops\n",
        agree_hand, n_hand);

    // ---- the seed the runtime takes from each benchmark record
    std::printf(
        "\nseed: a first LITTLE share from each record's counts (model.hpp)\n");
    for (char const* n : {"fma", "chain", "l2", "triad", "store", "gather",
             "jacobi", "spmv", "stencil", "gemm", "nbody", "mandel"})
        if (chalpx::site_record const* r = chalpx::find_site(n))
        {
            chalpx::seed_guess const g = chalpx::model_seed(*r);
            if (g.share >= 0)
                std::printf("  %-8s %-8s seed %.3f (LITTLE/big %.2f)%s  %s\n",
                    n, chalpx::name(r->kind_of()), g.share, g.little_per_big,
                    g.one_pass ? " one-pass" : "", g.why);
            else
                std::printf("  %-8s %-8s no seed: %s\n", n,
                    chalpx::name(r->kind_of()), g.why);
        }

    // ---- graph records
    auto const graph = chalpx::compiler_graph();
    std::printf(
        "\nCHALPX plugin graph records in this binary (section chalpx_graph): %zu\n",
        graph.size());
    std::printf("  %-16s %-3s %-12s %-28s %-6s %s\n", "step", "#", "loop",
        "waits for", "flush", "flags");
    for (auto const& r : graph)
        if (r.magic == chalpx::graph_magic)
        {
            std::string const w = waits_text(r);
            char fl[16] = "-";
            if (r.flush)
                std::snprintf(fl, sizeof fl, "0x%X", r.flush);
            std::printf("  %-16.24s %-3u %-12.24s %-28s %-6s %s%s\n", r.step,
                r.index, r.loop, w.empty() ? "nothing" : w.c_str(), fl,
                (r.flags & chalpx::graph_opaque) ? "opaque " : "",
                (r.flags & chalpx::graph_last) ? "last" : "");
        }
    std::printf("\n");
    for (auto const& w : want_nodes)
    {
        chalpx::graph_record const* r = chalpx::find_node(w.step, w.index);
        std::string const got = r ? waits_text(*r) : "(no record)";
        bool const ok = r && got == w.waits && r->flush == w.flush &&
            bool(r->flags & chalpx::graph_opaque) == w.opaque;
        bad += !ok;
        char want_f[16] = "", got_f[16] = "";
        if (w.flush)
            std::snprintf(want_f, sizeof want_f, " flush 0x%X", w.flush);
        if (r && r->flush)
            std::snprintf(got_f, sizeof got_f, " flush 0x%X", r->flush);
        std::printf("  %s  %-16s %u want %s%s%s -> %s%s%s%s%s\n",
            ok ? "ok  " : "FAIL", w.step, w.index,
            *w.waits ? w.waits : "nothing", want_f, w.opaque ? " opaque" : "",
            got.empty() ? "nothing" : got.c_str(), got_f,
            r && (r->flags & chalpx::graph_opaque) ? " opaque" : "",
            *w.note ? "   # " : "", w.note);
    }
    std::printf("sites: %s (%d unexpected)\n", bad ? "FAILED" : "PASS", bad);
    return bad ? 1 : 0;
}
