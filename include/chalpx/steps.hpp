//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A program's time step as a graph of loops, and the plugin's record of
// which loop must wait for which.
//
// Source side. A "step" is a function marked CHALPX_STEP("name"). It runs its
// loops through a step_runner, one statement each, and may have ordinary
// statements in between:
//   CHALPX_STEP("mp")
//   void mp_step(chalpx::step_runner& R, world& w)
//   {
//       R.loop("diffuse", w.rows, diffuse_items, w.T, w.Tn);   // reads T, writes Tn
//       R.loop("react",   w.rows, react_items,   w.T, w.C, w.Cn);
//       R.loop("couple",  w.rows, couple_items,  w.Cn, w.Tn);
//       w.time += w.dt;                                         // a statement
//       R.end();
//   }
//   R.loop(name, n, item_function, data...) runs item_function(data..., b, e)
//   over the n items [0, n). The item function is marked CHALPX_LOOP(name).
//   A data parameter taken by `const&` is only READ; one taken by `&` is
//   WRITTEN (the compiler enforces const, the plugin reads it from the
//   function's signature).
// Build side. The CHALPX plugin (plugin/GraphAnalyzer.h) reads every step and
// writes ONE graph record per loop call into the ELF section chalpx_graph:
//   deps    the earlier loop calls this one must wait for: they write what it
//           reads or writes, or read what it writes (a loop that only READS
//           what another only reads does not wait)
//   alias   the subset of deps that exist only because two different
//           variables COULD be one object (two references of related types).
//           The runtime checks the real addresses and drops such an edge
//           when the objects do not overlap: exact, and nearly free.
//   flush   the loop calls that must be finished before the statements that
//           follow this loop (they touch the same data), so the runtime
//           runs them before it returns from R.loop
//   writes  which data arguments this loop writes
// A step the plugin cannot read safely (a loop call inside an if or a for, no
// R.end() at the end, ...) is marked opaque: every loop then runs at once,
// one after the other, exactly as written.
// Run side. graph_driver below collects the loop calls of a step, holds them
// back while that is safe, and hands each batch (loops and their edges) to
// an executor: CHALPX's graph runner (graph.hpp), HPX dataflow, or one loop
// after the other. What the executor gets is always a correct order: every
// loop starts only after the loops it depends on.

#pragma once

#include <chalpx/sites.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__clang__)
#define CHALPX_STEP(name) __attribute__((annotate("chalpx.step:" name)))
#else
#define CHALPX_STEP(name)
#endif

namespace chalpx {

    using item_body = std::function<void(std::uint32_t, std::uint32_t)>;

    inline constexpr int max_args = 8;      // data arguments per loop call
    inline constexpr int max_nodes = 32;    // loop calls per step (bit masks)

    // the memory of one data argument: [p, p + size)
    struct arg_span
    {
        void const* p = nullptr;
        std::size_t size = 0;
    };

    inline bool overlap(arg_span const& a, arg_span const& b)
    {
        auto const x = reinterpret_cast<std::uintptr_t>(a.p),
                   y = reinterpret_cast<std::uintptr_t>(b.p);
        return x < y + b.size && y < x + a.size;
    }

    // What a step function runs its loops through.
    class step_runner
    {
    public:
        virtual ~step_runner() = default;

        // run fn(data..., b, e) over the items [0, n); name = fn's CHALPX_LOOP name
        template <typename F, typename... D>
        void loop(char const* name, std::uint32_t n, F fn, D&&... data)
        {
            static_assert(sizeof...(D) <= max_args, "too many data arguments");
            static_assert((std::is_lvalue_reference_v<D> && ...),
                "data arguments must be objects (lvalues): the loop may run after this call returns");
            static_assert(
                std::is_invocable_v<F, D..., std::uint32_t, std::uint32_t>,
                "fn(data..., b, e) must be callable");
            arg_span spans[max_args > 0 ? max_args : 1];
            int k = 0;
            ((spans[k++] =
                     arg_span{static_cast<void const*>(std::addressof(data)),
                         sizeof(std::remove_reference_t<D>)}),
                ...);
            // the body keeps pointers to the objects, never copies
            item_body body =
                [fn, ptrs = std::make_tuple(std::addressof(data)...)](
                    std::uint32_t b, std::uint32_t e) {
                    std::apply([&](auto*... p) { fn(*p..., b, e); }, ptrs);
                };
            run_loop(name, n, std::move(body), spans, int(sizeof...(D)));
        }

        // the step is over: everything held back runs now
        virtual void end() = 0;

        // a program step that calls SEVERAL step functions (NAS CG:
        // start, 25 x iter, finish) names each one before calling it, from
        // the plain function around them (not inside a CHALPX_STEP), so the
        // driver reads that step's records:
        //     R.begin_step("npb-cg-iter"); cg_iter(R, s);
        // Runners without records ignore it.
        virtual void begin_step(char const* /*step*/) {}

    protected:
        virtual void run_loop(char const* name, std::uint32_t n, item_body body,
            arg_span const* args, int nargs) = 0;
    };

    // ------------------------------------------------------------ records
    inline constexpr std::uint32_t graph_magic = 0x36475848;    // "HXG6"
    inline constexpr std::uint32_t graph_version = 1;

    // why loop k must wait for this one (graph_record::why[k])
    enum edge_why : std::uint8_t
    {
        edge_none = 0,    // independent: may run side by side
        edge_raw = 1,     // reads what k writes
        edge_war = 2,     // writes what k reads
        edge_waw = 3,     // both write the same data
        edge_alias =
            4,    // two variables that could be one object (checked at run time)
        edge_shared =
            5,    // an item function touches globals, calls code it cannot see,
                  // or a data type does not own its memory
        edge_opaque =
            6    // the step cannot be read (every loop waits for every earlier one)
    };

    inline char const* name(edge_why w)
    {
        switch (w)
        {
        case edge_none:
            return "independent";
        case edge_raw:
            return "reads what it writes";
        case edge_war:
            return "writes what it reads";
        case edge_waw:
            return "both write";
        case edge_alias:
            return "may alias";
        case edge_shared:
            return "shared state";
        case edge_opaque:
            return "opaque step";
        default:
            return "?";
        }
    }
    inline char const* short_name(edge_why w)
    {
        switch (w)
        {
        case edge_none:
            return "-";
        case edge_raw:
            return "RAW";
        case edge_war:
            return "WAR";
        case edge_waw:
            return "WAW";
        case edge_alias:
            return "alias";
        case edge_shared:
            return "shared";
        case edge_opaque:
            return "opaque";
        default:
            return "?";
        }
    }

    enum graph_flags : std::uint32_t
    {
        graph_opaque = 1,    // the step cannot be read: run as written
        graph_last = 2,      // the last loop call of the step
        graph_name_odd =
            4    // R.loop's name is not the function's CHALPX_LOOP name
    };

    // 128 bytes, plain data: what the plugin writes is what the program reads.
    struct alignas(32) graph_record
    {
        std::uint32_t magic;
        std::uint32_t version;
        char step[24];          // CHALPX_STEP("...")
        char loop[24];          // CHALPX_LOOP name of the item function
        std::uint32_t index;    // loop call number in the step (from 0)
        std::uint32_t count;    // loop calls in the step
        std::uint32_t deps;     // bit k: wait for loop call k (k < index)
        std::uint32_t alias;    // bits of deps that are "may alias" only
        std::uint32_t
            flush;    // bit k: call k must be done before the statements after this call
        std::uint32_t writes;    // bit a: data argument a is written
        std::uint32_t nargs;
        std::uint32_t flags;     // graph_flags
        std::uint8_t why[32];    // why[k]: edge_why of the edge k -> index
        char reserved[8];

        bool waits_for(int k) const
        {
            return (deps >> k) & 1u;
        }
    };
    static_assert(sizeof(graph_record) == 128, "records must tile the section");

    struct graph_range
    {
        graph_record const* b;
        graph_record const* e;
        graph_record const* begin() const
        {
            return b;
        }
        graph_record const* end() const
        {
            return e;
        }
        std::size_t size() const
        {
            return std::size_t(e - b);
        }
    };

}    // namespace chalpx

#define CHALPX_GRAPH_RECORD(id)                                                                \
    __attribute__((used, section("chalpx_graph"))) constexpr chalpx::graph_record         \
        chalpx_graph_record_##id

extern "C" {
extern chalpx::graph_record const __start_chalpx_graph[] __attribute__((weak));
extern chalpx::graph_record const __stop_chalpx_graph[] __attribute__((weak));
}

namespace chalpx {

    inline graph_range compiler_graph()
    {
        graph_record const* b = __start_chalpx_graph;
        graph_record const* e = __stop_chalpx_graph;
        if (!b || !e || e < b)
            return {nullptr, nullptr};
        return {b, e};
    }

    // the record of loop call `index` of step `step` (nullptr: none)
    inline graph_record const* find_node(char const* step, std::uint32_t index)
    {
        for (auto const& r : compiler_graph())
            if (r.magic == graph_magic && r.index == index &&
                std::strncmp(r.step, step, sizeof r.step) == 0)
                return &r;
        return nullptr;
    }

    // every record of a step, by index (empty: none)
    inline std::vector<graph_record const*> step_records(char const* step)
    {
        std::vector<graph_record const*> v;
        for (auto const& r : compiler_graph())
            if (r.magic == graph_magic &&
                std::strncmp(r.step, step, sizeof r.step) == 0)
                v.push_back(&r);
        std::sort(v.begin(), v.end(),
            [](auto* a, auto* b) { return a->index < b->index; });
        for (std::size_t i = 0; i != v.size(); ++i)
            if (v[i]->index != i || v[i]->count != v.size())
                return {};    // incomplete: treat as no records
        return v;
    }

    // ------------------------------------------------------------ batches
    // One loop call, held by the driver.
    struct graph_node
    {
        int index = 0;          // loop call number in the step
        std::string name;       // CHALPX_LOOP name
        std::uint32_t n = 0;    // items
        item_body body;
        arg_span args[max_args];
        int nargs = 0;
        std::uint32_t writes =
            0;                     // from the record (all written if no record)
        std::vector<int> preds;    // positions in the batch this node waits for
    };

    // What the driver hands to an executor: nodes in program order; every
    // node's preds point to earlier nodes of the same batch.
    struct graph_batch
    {
        std::string step;
        std::vector<graph_node> nodes;
        std::uint32_t members = 0;    // bit i: loop call i is in this batch
        bool sequential =
            false;    // the driver could not read the step: run in order
        int alias_checked = 0;    // "may alias" edges looked at ...
        int alias_dropped =
            0;    // ... and dropped (the objects do not overlap)

        // a stable name for this batch's shape ("mp:0/4096.1/4096."), for
        // learners. with each node's item count, so one step
        // function run at several sizes (NAS MG's levels) gets one learner
        // per size.
        std::string key() const
        {
            std::string k = step + ":";
            for (auto const& x : nodes)
                k += std::to_string(x.index) + "/" + std::to_string(x.n) + ".";
            return k;
        }
    };

    // How a batch is run. The executor may run nodes side by side, but a node
    // only after all its preds are done.
    using batch_exec = std::function<void(graph_batch&)>;

    // The rule for "may alias" edges: given two nodes' argument spans and
    // write masks, do they really touch the same memory? Data types own their
    // memory (the plugin checked that before it said "may alias" instead of
    // "shared state"), so two objects share memory only if their bytes overlap.
    inline bool really_overlap(graph_node const& a, graph_node const& b)
    {
        for (int x = 0; x != a.nargs; ++x)
            for (int y = 0; y != b.nargs; ++y)
            {
                bool const wx = (a.writes >> x) & 1u, wy = (b.writes >> y) & 1u;
                if ((wx || wy) && overlap(a.args[x], b.args[y]))
                    return true;
            }
        return false;
    }

    // The program's step_runner. Holds loop calls back and runs them in
    // batches through `exec`:
    //   use_graph = false   every loop call runs at once, alone (the reference)
    //   use_graph = true    loop calls are held until the step ends or a
    //                       statement needs one done (record.flush); each
    //                       batch carries the edges from the records
    // check_alias = false keeps every "may alias" edge.
    // flush_everything = true (the default): when a statement needs some
    //   loops done, EVERY held loop runs in that batch, so loops that do not
    //   depend on each other overlap there (CG: x += alpha p runs beside
    //   r -= alpha q and the dot product after it). false: only the loops
    //   the statement needs and what they wait for (the rest stay held and
    //   join a later batch, possibly alone).
    class graph_driver : public step_runner
    {
    public:
        explicit graph_driver(batch_exec exec, bool use_graph = true,
            bool check_alias = true, bool flush_everything = true)
          : exec_(std::move(exec))
          , graph_(use_graph)
          , check_alias_(check_alias)
          , flush_everything_(flush_everything)
        {
        }

        // call before running the step function
        void begin(char const* step)
        {
            step_ = step;
            index_ = 0;
            pending_.clear();
            fallback_ = false;
            recs_ = graph_ ? step_records(step) :
                             std::vector<graph_record const*>{};
            if (graph_ && (recs_.empty() || (recs_[0]->flags & graph_opaque)))
                fallback_ = true;
            batches_ = 0;
        }

        void end() override
        {
            flush_all();
        }

        void begin_step(char const* step) override
        {
            flush_all();
            int const b = batches_;
            begin(step);
            batches_ = b;    // count the batches of the whole program step
        }

        // what the driver did in the last step
        int batches() const
        {
            return batches_;
        }
        bool fell_back() const
        {
            return fallback_;
        }
        int alias_checked() const
        {
            return alias_checked_;
        }
        int alias_dropped() const
        {
            return alias_dropped_;
        }

    protected:
        void run_loop(char const* name, std::uint32_t n, item_body body,
            arg_span const* args, int nargs) override
        {
            int const i = index_++;
            graph_node x;
            x.index = i;
            x.name = name;
            x.n = n;
            x.body = std::move(body);
            x.nargs = std::min(nargs, max_args);
            for (int a = 0; a != x.nargs; ++a)
                x.args[a] = args[a];
            x.writes = ~0u;
            graph_record const* r = nullptr;
            if (graph_ && !fallback_)
            {
                r = std::size_t(i) < recs_.size() ? recs_[std::size_t(i)] :
                                                    nullptr;
                // the program does not match what the plugin read: run as written
                if (!r || std::strncmp(r->loop, name, sizeof r->loop) != 0 ||
                    int(r->nargs) != x.nargs)
                {
                    fallback_ = true;
                    r = nullptr;
                }
            }
            if (!r)
            {
                // no graph: everything before it, then this loop alone
                flush_all();
                graph_batch b;
                b.step = step_;
                b.sequential = true;
                b.members = 1u << (i & 31);
                b.nodes.push_back(std::move(x));
                run(b);
                return;
            }
            x.writes = r->writes;
            pending_.push_back(std::move(x));
            pending_rec_.push_back(r);
            if (r->flush)
            {
                if (flush_everything_)
                    flush_all();
                else
                    flush(r->flush);
            }
        }

    private:
        void flush_all()
        {
            std::uint32_t all = 0;
            for (auto const& x : pending_)
                all |= 1u << x.index;
            if (all)
                flush(all);
        }

        // run the pending calls in `want` and every pending call they wait for
        void flush(std::uint32_t want)
        {
            // dependence bits among the pending calls (alias edges checked)
            std::size_t const P = pending_.size();
            std::vector<std::uint32_t> dep(P, 0);
            std::uint32_t pend = 0;
            for (auto const& x : pending_)
                pend |= 1u << x.index;
            for (std::size_t p = 0; p != P; ++p)
            {
                graph_record const* r = pending_rec_[p];
                std::uint32_t d = r->deps & pend;
                std::uint32_t al = r->alias & d;
                for (int k = 0; al; ++k, al >>= 1)
                    if (al & 1u)
                    {
                        ++alias_checked_;
                        graph_node const* other = nullptr;
                        for (auto const& y : pending_)
                            if (y.index == k)
                                other = &y;
                        if (check_alias_ && other &&
                            !really_overlap(*other, pending_[p]))
                        {
                            d &= ~(1u << k);
                            ++alias_dropped_;
                        }
                    }
                dep[p] = d;
            }
            // closure of `want` over the dependences
            std::uint32_t take = want & pend;
            for (bool grew = true; grew;)
            {
                grew = false;
                for (std::size_t p = 0; p != P; ++p)
                    if ((take >> pending_[p].index) & 1u)
                    {
                        std::uint32_t const more = dep[p] & ~take;
                        if (more)
                        {
                            take |= more;
                            grew = true;
                        }
                    }
            }
            if (!take)
                return;
            graph_batch b;
            b.step = step_;
            b.members = take;
            std::vector<graph_node> keep;
            std::vector<graph_record const*> keep_rec;
            std::vector<int> pos_of(max_nodes, -1);
            for (std::size_t p = 0; p != P; ++p)
            {
                if ((take >> pending_[p].index) & 1u)
                {
                    graph_node x = std::move(pending_[p]);
                    x.preds.clear();
                    for (int k = 0; k != max_nodes; ++k)
                        if (((dep[p] >> k) & 1u) && pos_of[std::size_t(k)] >= 0)
                            x.preds.push_back(pos_of[std::size_t(k)]);
                    pos_of[std::size_t(x.index)] = int(b.nodes.size());
                    b.nodes.push_back(std::move(x));
                }
                else
                {
                    keep.push_back(std::move(pending_[p]));
                    keep_rec.push_back(pending_rec_[p]);
                }
            }
            pending_ = std::move(keep);
            pending_rec_ = std::move(keep_rec);
            run(b);
        }

        void run(graph_batch& b)
        {
            ++batches_;
            exec_(b);
        }

        batch_exec exec_;
        bool graph_ = true, check_alias_ = true, flush_everything_ = true;
        std::string step_;
        int index_ = 0;
        bool fallback_ = false;
        std::vector<graph_record const*> recs_;
        std::vector<graph_node> pending_;
        std::vector<graph_record const*> pending_rec_;
        int batches_ = 0;
        int alias_checked_ = 0, alias_dropped_ = 0;
    };

}    // namespace chalpx
