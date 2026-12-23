// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Synchronous evaluation on a ThreadPoolDevice by the threads of its own pool. When all of them evaluate at once, none
// is left to run what they schedule, so each has to be able to complete its evaluation alone.

#define EIGEN_USE_THREADS
#include "main.h"
#include <Eigen/Tensor>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

using Eigen::Index;
using Eigen::Tensor;
using Eigen::ThreadPoolDevice;

// Runs evaluate(device) on every thread of a pool at the same time. Ends the process if they do not finish, since the
// pool could not be destroyed.
template <typename Evaluate>
static void run_on_all_threads(const char* name, const Evaluate& evaluate) {
  for (int num_threads : {2, 4, 7}) {
    Eigen::ThreadPool pool(num_threads);
    const ThreadPoolDevice device(&pool, num_threads);
    std::atomic<int> started(0), finished(0);
    for (int i = 0; i < num_threads; ++i) {
      pool.Schedule([&]() {
        ++started;
        while (started < num_threads) std::this_thread::yield();
        evaluate(device);
        ++finished;
      });
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (finished < num_threads) {
      if (std::chrono::steady_clock::now() > deadline) {
        std::cerr << name << " deadlocked on " << num_threads << " threads" << std::endl;
        std::_Exit(EXIT_FAILURE);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
}

static const Eigen::TensorOpCost kExpensive(0, 0, 1e6);

static void test_parallel_for() {
  // At most, and more than, one block per thread.
  for (Index n : {Index(2), Index(1000)}) {
    run_on_all_threads("parallelFor", [n](const ThreadPoolDevice& device) {
      std::vector<std::atomic<int>> visits(static_cast<std::size_t>(n));
      for (auto& v : visits) v = 0;
      device.parallelFor(n, kExpensive, [&](Index first, Index last) {
        for (Index i = first; i < last; ++i) ++visits[static_cast<std::size_t>(i)];
      });
      for (auto& v : visits) VERIFY_IS_EQUAL(v.load(), 1);
    });
  }
}

static void test_nested_parallel_for() {
  run_on_all_threads("nested parallelFor", [](const ThreadPoolDevice& device) {
    std::atomic<Index> sum(0);
    device.parallelFor(16, kExpensive, [&](Index first, Index last) {
      for (Index i = first; i < last; ++i) {
        device.parallelFor(16, kExpensive, [&](Index a, Index b) { sum += b - a; });
      }
    });
    VERIFY_IS_EQUAL(sum.load(), Index(256));
  });
}

// Counts the calls to Schedule(), and those that have not returned, and notes one that begins after `closed` is set.
struct TrackingPool : Eigen::ThreadPoolInterface {
  explicit TrackingPool(Eigen::ThreadPool& p) : pool(p) {}
  void Schedule(std::function<void()> fn) override {
    ++active;
    ++calls;
    if (closed) late = true;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
    pool.Schedule(std::move(fn));
    --active;
  }
  int NumThreads() const override { return pool.NumThreads(); }
  int CurrentThreadId() const override { return pool.CurrentThreadId(); }

  Eigen::ThreadPool& pool;
  std::atomic<int> active{0}, calls{0};
  std::atomic<bool> closed{false}, late{false};
};

// The threads of a pool can outlive the ThreadPoolInterface that a device uses, so no helper may use the interface once
// the evaluation has returned.
static void test_pool_unused_after_return() {
  constexpr int num_threads = 8;
  std::vector<std::unique_ptr<TrackingPool>> trackers;
  bool active = false;
  {
    Eigen::ThreadPool pool(num_threads);
    for (int i = 0; i < 200; ++i) {
      trackers.emplace_back(new TrackingPool(pool));
      TrackingPool& tracker = *trackers.back();
      const ThreadPoolDevice device(&tracker, num_threads);
      device.parallelFor(num_threads, kExpensive, [](Index, Index) {});
      tracker.closed = true;
      if (tracker.active != 0) active = true;
    }
  }
  VERIFY(!active);
  for (const auto& tracker : trackers) VERIFY(!tracker->late);
}

static void test_memcpy() {
  const std::vector<int> src(1 << 22, 3);
  run_on_all_threads("memcpy", [&src](const ThreadPoolDevice& device) {
    std::vector<int> dst(src.size());
    device.memcpy(dst.data(), src.data(), src.size() * sizeof(int));
    VERIFY(dst == src);
  });
}

static void test_assignment() {
  Tensor<float, 1> x(1 << 18);
  x.setRandom();
  const Tensor<float, 1> expected = x.exp();
  run_on_all_threads("assignment", [&](const ThreadPoolDevice& device) {
    Tensor<float, 1> y(x.size());
    y.device(device) = x.exp();
    for (Index i = 0; i < x.size(); ++i) VERIFY_IS_APPROX(y(i), expected(i));
  });
}

static void test_full_reduction() {
  Tensor<float, 1> x((1 << 20) + 5);
  x.setConstant(1.0f);
  run_on_all_threads("full reduction", [&](const ThreadPoolDevice& device) {
    Tensor<float, 0> sum;
    sum.device(device) = x.sum();
    VERIFY_IS_EQUAL(sum(), static_cast<float>(x.size()));
  });
}

// A short, wide product with a long inner dimension is sharded by that dimension.
static void test_contraction_sharded_by_inner_dim() {
  Tensor<float, 2> a(2, 200000), b(200000, 2);
  a.setConstant(1.0f);
  b.setConstant(2.0f);
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  run_on_all_threads("contraction", [&](const ThreadPoolDevice& device) {
    Tensor<float, 2> c(2, 2);
    c.device(device) = a.contract(b, dims);
    for (Index i = 0; i < 4; ++i) VERIFY_IS_EQUAL(c.data()[i], 400000.0f);
  });
}

// Products with many rows, many columns, and neither dimension short, which are sharded by rows or columns.
static void test_contraction_sharded_by_outer_dim() {
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  const Index k = 100;
  for (const auto& size : {std::make_pair(2000, 32), std::make_pair(32, 2000), std::make_pair(300, 300)}) {
    Tensor<float, 2> a(size.first, k), b(k, size.second);
    a.setConstant(1.0f);
    b.setConstant(2.0f);
    run_on_all_threads("contraction", [&](const ThreadPoolDevice& device) {
      Tensor<float, 2> c(size.first, size.second);
      c.device(device) = a.contract(b, dims);
      for (Index i = 0; i < c.size(); ++i) VERIFY_IS_EQUAL(c.data()[i], 200.0f);
    });
  }
}

// A long inner dimension is split into slices that depend on each other. The sizes choose between sharding by rows, by
// columns and by both.
static void test_contraction_with_dependent_slices() {
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  const Index k = 1500;
  for (const auto& size : {std::make_pair(1000, 40), std::make_pair(40, 1000), std::make_pair(200, 200)}) {
    Tensor<float, 2> a(size.first, k), b(k, size.second);
    a.setRandom();
    b.setRandom();
    const Tensor<float, 2> expected = a.contract(b, dims);
    run_on_all_threads("contraction", [&](const ThreadPoolDevice& device) {
      for (int repeat = 0; repeat < 5; ++repeat) {
        Tensor<float, 2> c(size.first, size.second);
        c.device(device) = a.contract(b, dims);
        const Tensor<float, 0> error = (c - expected).abs().maximum();
        VERIFY(error() < 1e-2f);
      }
    });
  }
}

// A thread of the pool that evaluates a contraction shares the work with the others.
static void test_contraction_uses_pool() {
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  Tensor<float, 2> a(300, 300), b(300, 300), c(300, 300);
  a.setConstant(1.0f);
  b.setConstant(2.0f);
  Eigen::ThreadPool pool(4);
  TrackingPool tracker(pool);
  const ThreadPoolDevice device(&tracker, 4);
  Eigen::Notification done;
  pool.Schedule([&]() {
    c.device(device) = a.contract(b, dims);
    done.Notify();
  });
  done.Wait();
  VERIFY(tracker.calls > 0);
  for (Index i = 0; i < c.size(); ++i) VERIFY_IS_EQUAL(c.data()[i], 600.0f);
}

EIGEN_DECLARE_TEST(tensor_thread_pool_nested) {
  CALL_SUBTEST(test_parallel_for());
  CALL_SUBTEST(test_nested_parallel_for());
  CALL_SUBTEST(test_pool_unused_after_return());
  CALL_SUBTEST(test_memcpy());
  CALL_SUBTEST(test_assignment());
  CALL_SUBTEST(test_full_reduction());
  CALL_SUBTEST(test_contraction_sharded_by_inner_dim());
  CALL_SUBTEST(test_contraction_sharded_by_outer_dim());
  CALL_SUBTEST(test_contraction_with_dependent_slices());
  CALL_SUBTEST(test_contraction_uses_pool());
}
