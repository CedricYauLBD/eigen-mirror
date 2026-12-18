// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// parallelFor() and parallelForAsync() evaluate a block on the calling thread after scheduling the others, and the
// scheduled blocks use the caller's barrier or completion context. A throw from that block cannot unwind safely, so
// it must terminate, as a throw on a worker does. Each scenario runs in a forked child, since termination ends the
// process, and passes only if the child's terminate handler runs.

#define EIGEN_USE_THREADS
#include "main.h"
#include <Eigen/Tensor>

#include <exception>
#include <stdexcept>
#include <thread>

#if (defined(__unix__) || defined(__APPLE__)) && defined(EIGEN_EXCEPTIONS)
#include <sys/wait.h>
#include <unistd.h>
#define EIGEN_TEST_CAN_FORK 1
#endif

#ifdef EIGEN_TEST_CAN_FORK

static constexpr int kTerminated = 42;
static constexpr int kReturned = 1;
static constexpr int kThrew = 2;

// n is at most the number of threads, so that the calling thread runs the root of the tree and the first block.
// The expensive cost makes the device use all its threads for so small a range.
template <bool Async>
static void run_scenario() {
  Eigen::ThreadPool pool(4);
  Eigen::ThreadPoolDevice device(&pool, 4);
  const std::thread::id caller = std::this_thread::get_id();
  const auto block = [caller](Index first, Index) {
    if (first == 0 && std::this_thread::get_id() == caller) throw std::runtime_error("block on the calling thread");
  };
  const Eigen::TensorOpCost cost(0, 0, 1e6);
  if (Async) {
    device.parallelForAsync(4, cost, block, []() {});
  } else {
    device.parallelFor(4, cost, block);
  }
}

// Returns the exit status of a child that ran the scenario, or -1 if it did not exit.
template <bool Async>
static int run_in_child() {
  const pid_t pid = fork();
  if (pid == 0) {
    alarm(60);
    std::set_terminate([]() { _exit(kTerminated); });
    try {
      run_scenario<Async>();
    } catch (...) {
      _exit(kThrew);
    }
    _exit(kReturned);
  }
  int status = 0;
  if (pid < 0 || waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) return -1;
  return WEXITSTATUS(status);
}

#endif  // EIGEN_TEST_CAN_FORK

EIGEN_DECLARE_TEST(tensor_thread_pool_terminate) {
#ifdef EIGEN_TEST_CAN_FORK
  // Forked while this process has no threads of its own.
  VERIFY_IS_EQUAL(run_in_child<false>(), kTerminated);
  VERIFY_IS_EQUAL(run_in_child<true>(), kTerminated);
#endif
}
