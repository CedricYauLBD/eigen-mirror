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
// that are running on other threads. If no task waits for another one, all threads of a pool can wait like this at
// once.
class helped_tasks {
 public:
  // The object that owns `tasks` and `pool` may be destroyed as soon as f has run, hence the copies.
  static void schedule(std::shared_ptr<helped_tasks> tasks, ThreadPoolInterface* pool, std::function<void()> f) {
    {
      EIGEN_MUTEX_LOCK lock(tasks->mutex_);
      tasks->ready_.push_back(std::move(f));
      if (tasks->sleeping_) tasks->wake_.notify_one();
    }
    // Finds nothing to run if the waiting thread was faster, possibly long after finish().
    pool->Schedule([tasks]() {
      std::function<void()> task;
      {
        EIGEN_MUTEX_LOCK lock(tasks->mutex_);
        if (tasks->ready_.empty()) return;
        tasks->pop(task);
      }
      task();
    });
  }

  // Called once, when all tasks have run or are about to return.
  void finish() {
    EIGEN_MUTEX_LOCK lock(mutex_);
    finished_ = true;
    if (sleeping_) wake_.notify_one();
  }

  // Runs tasks until finish() is called.
  void work_and_wait() {
    EIGEN_MUTEX_LOCK lock(mutex_);
    while (true) {
      if (!ready_.empty()) {
        std::function<void()> task;
        pop(task);
        lock.unlock();
        task();
        task = nullptr;
        lock.lock();
      } else if (finished_) {
        return;
      } else {
        sleeping_ = true;
        wake_.wait(lock);
        sleeping_ = false;
      }
    }
  }

 private:
  // Newest first, as a thread of the pool does with its own tasks: their operands are the most likely to be in cache.
  void pop(std::function<void()>& task) {
    task = std::move(ready_.back());
    ready_.pop_back();
  }

  EIGEN_MUTEX mutex_;
  EIGEN_CONDVAR wake_;
  std::vector<std::function<void()>> ready_;
  bool sleeping_ = false;
  bool finished_ = false;
};

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_THREADPOOL_HELPED_TASKS_H
