// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_THREADPOOL_TASK_GROUP_H
#define EIGEN_THREADPOOL_TASK_GROUP_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

// Tasks that can add further tasks to their group. The thread that waits for the group runs its tasks meanwhile, so it
// sleeps only while every unfinished task is running on another thread. If no task waits for another one, all threads
// of a pool can wait like this at once.
class TaskGroup : public std::enable_shared_from_this<TaskGroup> {
 public:
  // At most max_helpers threads of `pool` run tasks at a time, besides the waiting thread.
  TaskGroup(ThreadPoolInterface* pool, int max_helpers) : pool_(pool), max_helpers_(max_helpers) {}

  // Called by the waiting thread before wait(), and by tasks of the group.
  void run(std::function<void()> f) {
    {
      EIGEN_MUTEX_LOCK lock(mutex_);
      ready_.push_back(std::move(f));
      ++unfinished_;
      if (sleeping_) wake_.notify_one();
      // A helper that has not started yet, or that is running a task, will find f.
      if (num_helpers_ == max_helpers_) return;
      ++num_helpers_;
    }
    QueuedHelper queued;
    if (!queued) {
      // The waiting thread, or a helper that has started, will find f.
      EIGEN_MUTEX_LOCK lock(mutex_);
      --num_helpers_;
      return;
    }
    std::thread::id scheduler = std::this_thread::get_id();
    pool_->Schedule([self = shared_from_this(), scheduler, queued]() mutable {
      queued.started();
      self->help(scheduler);
    });
  }

  // Returns when all tasks have returned, so none of them is using the pool or its operands any more.
  void wait() {
    int num_yields = 0;
    std::function<void()> task;
    while (true) {
      {
        EIGEN_MUTEX_LOCK lock(mutex_);
        if (task) {
          task = nullptr;
          --unfinished_;
          num_yields = 0;
        }
        if (!ready_.empty()) {
          task = take_newest();
        } else if (unfinished_ == 0) {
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
      } else {
        ++num_yields;
        EIGEN_THREAD_YIELD();
      }
    }
  }

 private:
  // Sleeping and waking up take longer than most waits for the next task.
  static constexpr int kMaxYields = 300;

  // Can start long after wait() has returned, and then finds no task.
  void help(std::thread::id scheduler) {
    // A pool runs what it cannot queue inside Schedule(). The waiting thread will run the tasks in that case.
    bool in_place = std::this_thread::get_id() == scheduler;
    std::function<void()> task;
    while (true) {
      {
        EIGEN_MUTEX_LOCK lock(mutex_);
        if (task) {
          task = nullptr;
          if (--unfinished_ == 0 && sleeping_) wake_.notify_one();
        }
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
  // Tasks that have not returned.
  Index unfinished_ = 0;
  int num_helpers_ = 0;
  bool sleeping_ = false;
};

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_THREADPOOL_TASK_GROUP_H
