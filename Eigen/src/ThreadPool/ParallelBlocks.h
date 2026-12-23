// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_THREADPOOL_PARALLEL_BLOCKS_H
#define EIGEN_THREADPOOL_PARALLEL_BLOCKS_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

// The state of one parallel_blocks() call. A helper that starts after the call has returned finds no block to claim and
// touches only this state. `f` and `pool` may be gone by then, so a helper uses them only while its thread
// holds a claimed block that has not finished, which the caller waits for.
template <typename BlockFn>
class claimed_blocks {
 public:
  claimed_blocks(Index count, const BlockFn& f)
      : f_(f), count_(count), next_(1), barrier_(convert_index<unsigned int>(count)) {}

  // Schedules `helpers` helpers by halves, so that they share the cost of waking each other.
  static void spawn(const std::shared_ptr<claimed_blocks>& blocks, ThreadPoolInterface* pool, Index helpers) {
    // The blocks can finish without a helper that could not be scheduled.
    EIGEN_TRY {
      while (helpers > 0 && blocks->next_.load(std::memory_order_relaxed) < blocks->count_) {
        Index half = (helpers + 1) / 2;
        std::thread::id scheduler = std::this_thread::get_id();
        pool->Schedule([blocks, pool, half, scheduler]() {
          // A pool with a full queue runs this inside Schedule(). Running blocks there would delay the helpers that are
          // not scheduled yet, and the scheduling thread runs every block that is left anyway.
          if (std::this_thread::get_id() == scheduler) {
            spawn(blocks, pool, half - 1);
            return;
          }
          Index i = blocks->next_.fetch_add(1, std::memory_order_relaxed);
          if (i >= blocks->count_) return;
          spawn(blocks, pool, half - 1);
          blocks->run(i);
          blocks->work();
        });
        helpers -= half;
      }
    }
    EIGEN_CATCH(...) {}
  }

  // The calling thread's share. Block 0 is reserved for it.
  void work_and_wait() {
    run(0);
    work();
    barrier_.Wait();
  }

 private:
  void work() {
    for (Index i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < count_;) run(i);
  }

  // Other threads may be using the caller's frame, so a throw cannot unwind.
  void run(Index i) noexcept {
    f_(i);
    barrier_.Notify();
  }

  const BlockFn& f_;
  const Index count_;
  std::atomic<Index> next_;
  Barrier barrier_;
};

// Runs f(i) once for each i in [0, count) on the calling thread and at most max_threads - 1 threads of
// `pool`, and returns when all have finished. f(0) runs on the calling thread. A throw from f terminates.
//
// The caller claims blocks like any other thread, so it waits only for blocks that are already running, never for a
// task in the queue of the pool. All threads of a pool can therefore call this at once, and calls can nest. f must not
// wait for another block.
template <typename BlockFn>
void parallel_blocks(ThreadPoolInterface* pool, Index count, int max_threads, const BlockFn& f) {
  if (count <= 0) return;
  auto blocks = std::make_shared<claimed_blocks<BlockFn>>(count, f);
  claimed_blocks<BlockFn>::spawn(blocks, pool, numext::mini<Index>(count, max_threads) - 1);
  blocks->work_and_wait();
}

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_THREADPOOL_PARALLEL_BLOCKS_H
