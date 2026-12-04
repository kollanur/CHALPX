//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Busy neighbour on the caller's own core.
//
// caller_spinner::start() forks a child process pinned to the core the
// calling thread currently runs on; the child spins there until stop().
// The benchmark programs use it for --spin-caller: each mode gets a
// neighbour on the core of the thread that starts its loops (CHALPX: the
// HPX thread that issues each loop call; OpenMP: the master thread; TBB:
// the main thread). A runtime whose caller cannot leave that core must wait
// for its time slices.

#pragma once
#include <sched.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>

namespace chalpx {
    struct caller_spinner
    {
        pid_t pid = -1;
        int cpu = -1;
        void start()
        {
            stop();
            cpu = sched_getcpu();
            pid = fork();
            if (pid == 0)
            {
                cpu_set_t cpu_set;
                CPU_ZERO(&cpu_set);
                CPU_SET(cpu, &cpu_set);
                sched_setaffinity(0, sizeof cpu_set, &cpu_set);
                volatile unsigned long counter = 0;
                for (;;)
                    counter = counter + 1;
            }
        }
        void stop()
        {
            if (pid > 0)
            {
                kill(pid, SIGKILL);
                waitpid(pid, nullptr, 0);
            }
            pid = -1;
        }
        ~caller_spinner()
        {
            stop();
        }
    };
}    // namespace chalpx
