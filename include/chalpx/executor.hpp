//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// CHALPX as an HPX executor, so that HPX's parallel algorithms run through
// the CHALPX loop runner:
//
//   prog.step("mp", [&](chalpx::step_runner& R) {
//       chalpx::chalpx_executor ex(R);
//       hpx::experimental::for_loop(hpx::execution::par.on(ex), 0, n,
//           [&](std::size_t i) { y[i] += a * x[i]; });
//       // with a name, so the loop has its own plan (and its plugin record
//       // if one has that name):
//       hpx::experimental::for_loop(hpx::execution::par.on(
//           hpx::execution::experimental::with_annotation(ex, "diffuse")), ...);
//   });
//
// Division of work between HPX and CHALPX:
//   * HPX's algorithm (for_loop, for_each, transform, ...) cuts the iteration
//     space into chunks, the shape of a bulk execution. The executor decides
//     how many: it answers the execution-parameter customization points
//     get_chunk_size and maximal_number_of_chunks itself (an executor's
//     answer takes precedence over the policy's parameters), with at most
//     `items` chunks (default 4096, CHALPX_EXEC_ITEMS), and one chunk per
//     iteration when the loop has fewer iterations than that.
//   * bulk_sync_execute hands the shape to the CHALPX step runner as one loop
//     of shape-size items (step_runner::loop). CHALPX decides which core runs
//     which items (learned big/LITTLE shares, sticky rows, in-class stealing,
//     sit-outs, caller hop), exactly as for a loop called through R.loop.
//     Item i runs f(shape[i], ts...).
//   * A for_loop is synchronous, so the call returns only when every item is
//     done: the runner is flushed, and a loop called through the executor
//     never overlaps a later loop, as R.loop calls may in graph modes.
//
// Rules (as for R.loop):
//   * call it from the thread that runs the step (the caller of
//     prog_exec::step); the runner is not re-entrant, so a loop body must not
//     start another loop through this executor;
//   * an exception in an item is caught, the remaining items still run, and
//     the first exception is rethrown as hpx::exception_list.
//
// The executor holds only a pointer to the runner: copies are cheap and all
// refer to the same runner. It owns and starts no threads; the workers are
// those of the runner (HPX's pools, see pools.hpp).

#pragma once

#include "steps.hpp"

#include <hpx/execution.hpp>
#include <hpx/future.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/runtime.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iterator>
#include <mutex>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

namespace chalpx {

    // the most chunks an HPX algorithm cuts a loop into for CHALPX
    inline std::size_t exec_items_default()
    {
        static std::size_t const v = [] {
            char const* s = std::getenv("CHALPX_EXEC_ITEMS");
            long const x = s ? std::strtol(s, nullptr, 10) : 0;
            return x > 0 ? std::size_t(x) : std::size_t(4096);
        }();
        return v;
    }

    class chalpx_executor
    {
    public:
        using execution_category = hpx::execution::parallel_execution_tag;

        // R: the step runner of the step this executor is used in
        // cores: what processing_units_count reports to HPX (default: all
        //        worker threads); it only matters to algorithms that size
        //        their own temporary data by the number of cores
        explicit chalpx_executor(
            step_runner& R, std::size_t items = 0, std::size_t cores = 0)
          : R_(&R)
          , items_(items ? items : exec_items_default())
          , cores_(cores)
        {
        }

        bool operator==(chalpx_executor const& o) const noexcept
        {
            return R_ == o.R_ && items_ == o.items_ && name_ == o.name_;
        }
        bool operator!=(chalpx_executor const& o) const noexcept
        {
            return !(*this == o);
        }
        chalpx_executor const& context() const noexcept
        {
            return *this;
        }

        std::size_t items() const noexcept
        {
            return items_;
        }

        // -------------------------------------------- the loop's name
        // HPX's annotation is the loop's name for CHALPX: its plan, its
        // statistics and (if a CHALPX_LOOP has the same name) its plugin record
        [[nodiscard]] chalpx_executor query(
            hpx::execution::experimental::with_annotation_t,
            char const* annotation) const
        {
            chalpx_executor e = *this;
            e.name_ = annotation;
            return e;
        }
        [[nodiscard]] chalpx_executor query(
            hpx::execution::experimental::with_annotation_t,
            std::string annotation) const
        {
            chalpx_executor e = *this;
            e.name_ =
                hpx::detail::store_function_annotation(std::move(annotation));
            return e;
        }
        [[nodiscard]] char const* query(
            hpx::execution::experimental::get_annotation_t) const noexcept
        {
            return name_;
        }

        // ---------------------- HPX's execution-parameter customization points
        template <typename Parameters>
            requires(hpx::executor_parameters<Parameters>)
        [[nodiscard]] std::size_t query(
            hpx::execution::experimental::processing_units_count_t,
            Parameters&&,
            hpx::chrono::steady_duration const& = hpx::chrono::null_duration,
            std::size_t = 0) const
        {
            return cores_ ? cores_ : hpx::get_num_worker_threads();
        }

        // CHALPX distributes the chunks, so it wants many small ones
        template <typename Parameters>
        std::size_t get_chunk_size(Parameters&&,
            hpx::chrono::steady_duration const&, std::size_t,
            std::size_t count) const noexcept
        {
            return count <= items_ ? 1 : (count + items_ - 1) / items_;
        }
        template <typename Parameters>
        std::size_t maximal_number_of_chunks(
            Parameters&&, std::size_t, std::size_t count) const noexcept
        {
            return count <= items_ ? (count ? count : 1) : items_;
        }

        // ------------------------------------------------ one-way, two-way
        template <typename F, typename... Ts>
        decltype(auto) sync_execute(F&& f, Ts&&... ts) const
        {
            return HPX_INVOKE(std::forward<F>(f), std::forward<Ts>(ts)...);
        }
        template <typename F, typename... Ts>
        auto async_execute(F&& f, Ts&&... ts) const
        {
            using R = std::invoke_result_t<F, Ts...>;
            try
            {
                if constexpr (std::is_void_v<R>)
                {
                    HPX_INVOKE(std::forward<F>(f), std::forward<Ts>(ts)...);
                    return hpx::make_ready_future();
                }
                else
                    return hpx::make_ready_future(HPX_INVOKE(
                        std::forward<F>(f), std::forward<Ts>(ts)...));
            }
            catch (...)
            {
                return hpx::make_exceptional_future<R>(
                    std::current_exception());
            }
        }
        template <typename F, typename... Ts>
        void post(F&& f, Ts&&... ts) const
        {
            HPX_INVOKE(std::forward<F>(f), std::forward<Ts>(ts)...);
        }

        // ------------------------------------------------------------- bulk
        // f(shape[i], ts...) for every element i of the shape, as one CHALPX
        // loop; returns the results in shape order (nothing for void)
        template <typename F, typename S, typename... Ts>
            requires(!std::is_integral_v<S>)
        decltype(auto) bulk_sync_execute(
            F&& f, S const& shape, Ts&&... ts) const
        {
            using result_type =
                hpx::parallel::execution::detail::bulk_function_result_t<F, S,
                    Ts...>;
            return run_bulk<result_type>(f, shape, ts...);
        }

        // the same, for the task policies (par(task)): the loop runs now and
        // the futures are ready (one per element, or one for a void loop)
        template <typename F, typename S, typename... Ts>
            requires(!std::is_integral_v<S>)
        auto bulk_async_execute(F&& f, S const& shape, Ts&&... ts) const
        {
            using result_type =
                hpx::parallel::execution::detail::bulk_function_result_t<F, S,
                    Ts...>;
            std::vector<hpx::future<result_type>> out;
            try
            {
                if constexpr (std::is_void_v<result_type>)
                {
                    run_bulk<void>(f, shape, ts...);
                    out.push_back(hpx::make_ready_future());
                }
                else
                {
                    auto r = run_bulk<result_type>(f, shape, ts...);
                    out.reserve(r.size());
                    for (auto& x : r)
                        out.push_back(hpx::make_ready_future(std::move(x)));
                }
            }
            catch (...)
            {
                out.clear();
                out.push_back(hpx::make_exceptional_future<result_type>(
                    std::current_exception()));
            }
            return out;
        }

    private:
        // the elements of a shape by index: random access iterators are used
        // as they are, other shapes are copied once
        template <typename S>
        struct indexed
        {
            using It = decltype(std::begin(std::declval<S const&>()));
            using V = std::decay_t<decltype(*std::declval<It>())>;
            static constexpr bool random = std::random_access_iterator<It>;
            It first;
            std::vector<V> copy;
            std::size_t n = 0;

            explicit indexed(S const& s)
              : first(std::begin(s))
            {
                if constexpr (random)
                    n = std::size_t(std::distance(std::begin(s), std::end(s)));
                else
                {
                    for (auto it = std::begin(s); it != std::end(s); ++it)
                        copy.push_back(*it);
                    n = copy.size();
                }
            }
            decltype(auto) operator[](std::size_t i) const
            {
                if constexpr (random)
                    return *(first + std::ptrdiff_t(i));
                else
                    return (copy[i]);
            }
        };

        template <typename Result, typename F, typename S, typename... Ts>
        struct bulk_ctx
        {
            F& f;
            indexed<S> const& shape;
            std::tuple<Ts&...> ts;
            std::conditional_t<std::is_void_v<Result>, char,
                std::vector<Result>>
                out;
            std::exception_ptr error;
            std::mutex error_mtx;

            void items(std::uint32_t b, std::uint32_t e)
            {
                for (std::uint32_t i = b; i != e; ++i)
                {
                    try
                    {
                        std::apply(
                            [&](auto&... t) {
                                if constexpr (std::is_void_v<Result>)
                                    HPX_INVOKE(f, shape[i], t...);
                                else
                                    out[i] = HPX_INVOKE(f, shape[i], t...);
                            },
                            ts);
                    }
                    catch (...)
                    {
                        std::lock_guard<std::mutex> l(error_mtx);
                        if (!error)
                            error = std::current_exception();
                    }
                }
            }
        };

        template <typename F>
        static char const* auto_name()
        {
            static std::string const s = [] {
                std::uint64_t h = 1469598103934665603ull;    // FNV-1a
                for (char const* c = typeid(F).name(); *c; ++c)
                    h = (h ^ std::uint64_t(static_cast<unsigned char>(*c))) *
                        1099511628211ull;
                char b[32];
                std::snprintf(
                    b, sizeof b, "hpx-loop-%08x", unsigned(h ^ (h >> 32)));
                return std::string(b);
            }();
            return s.c_str();
        }

        template <typename Result, typename F, typename S, typename... Ts>
        auto run_bulk(F& f, S const& shape, Ts&... ts) const
        {
            indexed<S> const idx(shape);
            using ctx_t = bulk_ctx<Result, F, S, Ts...>;
            ctx_t ctx{f, idx, std::tuple<Ts&...>(ts...), {}, {}, {}};
            if constexpr (!std::is_void_v<Result>)
                ctx.out.resize(idx.n);
            if (idx.n != 0)
            {
                // a loop's name: its annotation, else one per type of the
                // algorithm's chunk function (one per call site and element
                // type): "hpx-loop-" and a hash of the type's name
                char const* const name = name_ ? name_ : auto_name<F>();
                R_->loop(
                    name, std::uint32_t(idx.n),
                    [](ctx_t& c, std::uint32_t b, std::uint32_t e) {
                        c.items(b, e);
                    },
                    ctx);
                R_->end();    // the call is synchronous: run anything held back now
            }
            if (ctx.error)
                throw hpx::exception_list(ctx.error);
            if constexpr (!std::is_void_v<Result>)
                return std::move(ctx.out);
        }

        step_runner* R_ = nullptr;
        std::size_t items_ = 4096;
        std::size_t cores_ = 0;
        char const* name_ = nullptr;
    };
}    // namespace chalpx

namespace hpx::execution::experimental {
    template <>
    struct is_one_way_executor<chalpx::chalpx_executor> : std::true_type
    {
    };
    template <>
    struct is_two_way_executor<chalpx::chalpx_executor> : std::true_type
    {
    };
    template <>
    struct is_bulk_one_way_executor<chalpx::chalpx_executor> : std::true_type
    {
    };
    template <>
    struct is_bulk_two_way_executor<chalpx::chalpx_executor> : std::true_type
    {
    };
}    // namespace hpx::execution::experimental
