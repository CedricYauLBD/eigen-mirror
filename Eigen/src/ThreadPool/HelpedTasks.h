// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_THREADPOOL_HELPED_TASKS_H
#define EIGEN_THREADPOOL_HELPED_TASKS_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

// Tasks that schedule each other, run by the threads of a pool and by the thread that waits for them.
//
// The waiting thread runs any task that has not started, so it sleeps only while all unfinished work depends on tasks
// that are running on other threads. If no task waits for another one, all threads of a pool can wait like this
// at once.
//
// A task runs only between other tasks on its thread, never inside a call to schedule(): a caller of schedule() may be
// using memory that belongs to its thread.
class helped_tasks : public std::enable_shared_from_this<helped_tasks> {
 public:
  // At most max_helpers threads of `pool` run tasks at a time.
  helped_tasks(ThreadPoolInterface* pool, int max_helpers) : pool_(pool), max_helpers_(max_helpers) {}

  void schedule(std::function<void()> f) {
    // f may complete the evaluation and destroy the owner of this object before this function returns.
    std::shared_ptr<helped_tasks> self = shared_from_this();
    std::thread::id this_thread = std::this_thread::get_id();
    {
      EIGEN_MUTEX_LOCK lock(mutex_);
      ready_.push_back(std::move(f));
      if (sleeping_) wake_.notify_one();
      // A helper that has not started yet, or that is running a task, will find f.
      if (num_helpers_ == max_helpers_) return;
      ++num_helpers_;
      scheduling_.push_back(this_thread);
    }
    pool_->Schedule([self]() { self->help(); });
    EIGEN_MUTEX_LOCK lock(mutex_);
    scheduling_.erase(std::find(scheduling_.begin(), scheduling_.end(), this_thread));
    if (sleeping_) wake_.notify_one();
  }

  // Called once, when all tasks have run or are about to return.
  void finish() {
    EIGEN_MUTEX_LOCK lock(mutex_);
    finished_ = true;
    if (sleeping_) wake_.notify_one();
  }

  // Runs tasks until finish() has been called and no thread uses the pool on behalf of this object.
  void work_and_wait() {
    int num_yields = 0;
    while (true) {
      std::function<void()> task;
      {
        EIGEN_MUTEX_LOCK lock(mutex_);
        if (!ready_.empty()) {
          task = take_newest();
        } else if (finished_ && scheduling_.empty()) {
          return;
        } else if (num_yields == kMaxYields) {
          sleeping_ = true;
          wake_.wait(lock);
          sleeping_ = false;
          continue;
        }
      }
      if (task) {
        task();
        num_yields = 0;
      } else {
        ++num_yields;
        EIGEN_THREAD_YIELD();
      }
    }
  }

 private:
  // Sleeping and waking up take longer than most waits for the next task.
  static constexpr int kMaxYields = 300;

  // Can start long after the evaluation has returned, and then finds no task.
  void help() {
    while (true) {
      std::function<void()> task;
      {
        EIGEN_MUTEX_LOCK lock(mutex_);
        // A pool runs what it cannot queue inside Schedule(). The waiting thread will run the tasks in that case.
        bool in_place =
            std::find(scheduling_.begin(), scheduling_.end(), std::this_thread::get_id()) != scheduling_.end();
        if (in_place || ready_.empty()) {
          --num_helpers_;
          return;
        }
        task = take_newest();
      }
      task();
    }
  }

  // Newest first, as a thread of the pool does with its own tasks: their operands are the most likely to be in cache.
  std::function<void()> take_newest() {
    std::function<void()> task = std::move(ready_.back());
    ready_.pop_back();
    return task;
  }

  ThreadPoolInterface* const pool_;
  const int max_helpers_;
  EIGEN_MUTEX mutex_;
  EIGEN_CONDVAR wake_;
  std::vector<std::function<void()>> ready_;
  // The threads that are inside pool_->Schedule().
  std::vector<std::thread::id> scheduling_;
  int num_helpers_ = 0;
  bool sleeping_ = false;
  bool finished_ = false;
};

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_THREADPOOL_HELPED_TASKS_H
