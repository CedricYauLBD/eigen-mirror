// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// The size bound under test is the real one, not the one scaled to the test suite's cache model.
#define EIGEN_NO_DEBUG_SMALL_PRODUCT_BLOCKS
#include "main.h"
#include "product_test_helpers.h"

#include <array>
#include <functional>

// Row counts on both sides of every packet-count boundary of the row cover: one to seven packets of each width, a
// row short of and a row past each.
template <typename Scalar>
std::vector<Index> row_counts() {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  std::vector<Index> rows;
  for (Index r = Kernel::kMinRows; r <= 2 * Kernel::kFull + 1; ++r) rows.push_back(r);
  for (Index packets = 3; packets <= 7; ++packets)
    for (Index offset : {-1, 0, 1}) rows.push_back(packets * Kernel::kFull + offset);
  return rows;
}

// gemm_unpacked_kernel::run on blocks of larger matrices, in each mode and rhs order, against the lazy product.
template <typename Scalar, int RhsOrder>
void kernel_shapes(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  using Lhs = Matrix<Scalar, Dynamic, Dynamic>;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic, RhsOrder>;
  std::vector<Index> col_counts;
  for (Index c = Kernel::kMinCols; c <= 2 * Kernel::kCols + 1; ++c) col_counts.push_back(c);
  col_counts.push_back(3 * Kernel::kCols + 3);
  for (Index m : row_counts<Scalar>()) {
    for (Index n : col_counts) {
      for (Index k : {1, 2, 3, 5, 8, 17}) {
        const Lhs lhs = Lhs::Random(m + 3, k + 2);
        const Rhs rhs = Rhs::Random(k + 3, n + 2);
        const auto a = lhs.block(2, 1, m, k);
        const auto b = rhs.block(1, 2, k, n);
        const Index res_stride = m + 5;
        for (const bool overwrite : {false, true}) {
          const Scalar alpha = overwrite ? Scalar(-0.75) : Scalar(1);
          Lhs storage = Lhs::Random(res_stride, n + 2);
          const Lhs original = storage;
          const Lhs c0 = overwrite ? Lhs::Zero(m, n).eval() : storage.block(3, 1, m, n).eval();
          const Lhs expected = c0 + alpha * a.lazyProduct(b);
          Kernel::run({/*overwrite=*/overwrite, /*rows=*/m, /*cols=*/n, /*depth=*/k, /*lhs=*/&a.coeffRef(0, 0),
                       /*lhsStride=*/a.outerStride(), /*rhs=*/&b.coeffRef(0, 0),
                       /*rhsDepthStride=*/RhsOrder == ColMajor ? Index(1) : b.outerStride(),
                       /*rhsColStride=*/RhsOrder == ColMajor ? b.outerStride() : Index(1),
                       /*res=*/&storage.coeffRef(3, 1), /*resStride=*/res_stride, /*alpha=*/alpha});
          VERIFY(verifyProductUpdateCoeffwise(storage.block(3, 1, m, n), expected, alpha, a, b, c0));
          VERIFY(strided_block_gaps_untouched(storage, original, 3 + res_stride, m, n, 1, res_stride));
        }
      }
    }
  }
}
template <typename Scalar, int RhsOrder>
void kernel_shapes(std::false_type) {}

// A coefficient of the result has the same bits whatever the rows and columns of the product it is computed in: each
// one is the same sum over the depth, whichever packet group, column block and packet width holds it.
template <typename Scalar, int RhsOrder>
void kernel_rounding_ignores_shape(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  using Lhs = Matrix<Scalar, Dynamic, Dynamic>;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic, RhsOrder>;
  const Index rows = 7 * Kernel::kFull + 1, cols = 3 * Kernel::kCols + 3, k = 19;
  const Lhs a = Lhs::Random(rows, k);
  const Rhs b = Rhs::Random(k, cols);
  const Lhs c0 = Lhs::Random(rows, cols);
  // The m x n product whose first coefficient is (row, col) of the whole one.
  auto run = [&](Index row, Index col, Index m, Index n, Lhs& c) {
    Kernel::run({/*overwrite=*/false, /*rows=*/m, /*cols=*/n, /*depth=*/k, /*lhs=*/&a.coeffRef(row, 0),
                 /*lhsStride=*/a.outerStride(), /*rhs=*/&b.coeffRef(0, col),
                 /*rhsDepthStride=*/RhsOrder == ColMajor ? Index(1) : b.outerStride(),
                 /*rhsColStride=*/RhsOrder == ColMajor ? b.outerStride() : Index(1), /*res=*/&c.coeffRef(row, col),
                 /*resStride=*/c.outerStride(), /*alpha=*/Scalar(-0.75)});
  };
  Lhs whole = c0;
  run(0, 0, rows, cols, whole);
  for (Index m : row_counts<Scalar>()) {
    for (Index n : {Index(Kernel::kMinCols), Index(Kernel::kCols + 1), Index(2 * Kernel::kCols + 3), cols}) {
      for (Index row : {Index(0), (rows - m) / 2, rows - m}) {
        for (Index col : {Index(0), cols - n}) {
          Lhs part = c0;
          run(row, col, m, n, part);
          VERIFY(bitwise_equal(part.block(row, col, m, n), whole.block(row, col, m, n)));
        }
      }
    }
  }
}
template <typename Scalar, int RhsOrder>
void kernel_rounding_ignores_shape(std::false_type) {}

// A coefficient of the result has the same bits whatever the strides of the rhs. A unit depth or column stride lets
// the kernel take several rhs entries per load; with neither it takes one per load, in depth order.
template <typename Scalar>
void kernel_rounding_ignores_rhs_strides(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using RowMat = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;
  for (Index m : row_counts<Scalar>()) {
    for (Index n : {Index(Kernel::kMinCols), Index(Kernel::kMinCols + 1), Index(Kernel::kCols + 1),
                    Index(2 * Kernel::kCols + 3)}) {
      for (Index k : {1, 2, 3, 8, 19}) {
        const Mat c0 = Mat::Random(m, n);
        auto same_bits = [&](const Mat& a, const Mat& b) {
          auto run = [&](const Scalar* rhs, Index depth_stride, Index col_stride) {
            Mat c = c0;
            Kernel::run({/*overwrite=*/false, /*rows=*/m, /*cols=*/n, /*depth=*/k, /*lhs=*/a.data(), /*lhsStride=*/m,
                         /*rhs=*/rhs, /*rhsDepthStride=*/depth_stride, /*rhsColStride=*/col_stride, /*res=*/c.data(),
                         /*resStride=*/m, /*alpha=*/Scalar(-0.75)});
            return c;
          };
          const RowMat by_rows = b;
          Mat spread = Mat::Random(2 * k, n);
          spread(seqN(0, k, 2), placeholders::all) = b;
          const Mat one_per_load = run(spread.data(), 2, 2 * k);
          return bitwise_equal(run(b.data(), 1, k), one_per_load) &&
                 bitwise_equal(run(by_rows.data(), n, 1), one_per_load);
        };
        const Mat a = Mat::Random(m, k), b = Mat::Random(k, n);
        VERIFY(same_bits(a, b));
        Mat special = a;
        special.row(m / 2).setConstant(NumTraits<Scalar>::infinity());
        VERIFY(same_bits(special, b));
        special = b;
        special.col(n - 2).setConstant(std::numeric_limits<Scalar>::quiet_NaN());
        VERIFY(same_bits(a, special));
      }
    }
  }
}
template <typename Scalar>
void kernel_rounding_ignores_rhs_strides(std::false_type) {}

// Overwriting computes what accumulating into a zeroed result does, bit for bit. A non-finite row of A, column of B or
// coefficient of C reaches the coefficients of C it enters and no other, also where two packets share the row and
// where two column blocks share the column.
template <typename Scalar>
void kernel_overwrite_and_nonfinite(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const Index n = Kernel::kCols + 1, k = 5;
  for (Index m : row_counts<Scalar>()) {
    const Mat a = Mat::Random(m, k);
    // Positive, so that the infinite row's sums do not cancel to NaN.
    const Mat b = Mat::Random(k, n).cwiseAbs() + Mat::Constant(k, n, Scalar(1));
    auto run = [&](bool overwrite, const Mat& lhs, const Mat& rhs, Mat& c) {
      Kernel::run({/*overwrite=*/overwrite, /*rows=*/m, /*cols=*/n, /*depth=*/k, /*lhs=*/lhs.data(), /*lhsStride=*/m,
                   /*rhs=*/rhs.data(), /*rhsDepthStride=*/Index(1), /*rhsColStride=*/k, /*res=*/c.data(),
                   /*resStride=*/m, /*alpha=*/Scalar(-0.75)});
    };
    Mat accumulated = Mat::Zero(m, n), overwritten = Mat::Random(m, n);
    run(false, a, b, accumulated);
    run(true, a, b, overwritten);
    VERIFY(bitwise_equal(overwritten, accumulated));

    // True where `actual` is NaN at exactly the coefficients `is_nan` names and has the bits of `accumulated`
    // elsewhere.
    auto nan_only_where = [&](const Mat& actual, const std::function<bool(Index, Index)>& is_nan) {
      for (Index j = 0; j < n; ++j)
        for (Index i = 0; i < m; ++i)
          if (is_nan(i, j) ? !(numext::isnan)(actual(i, j)) : !test::biteq(actual(i, j), accumulated(i, j)))
            return false;
      return true;
    };
    const Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
    for (Index row = 0; row < m; ++row) {
      Mat special = a;
      special.row(row).setConstant(NumTraits<Scalar>::infinity());
      Mat c = Mat::Zero(m, n);
      run(false, special, b, c);
      Mat expected = accumulated;
      expected.row(row).setConstant(-NumTraits<Scalar>::infinity());
      VERIFY(bitwise_equal(c, expected));

      special.row(row).setConstant(nan);
      c.setZero();
      run(false, special, b, c);
      VERIFY(nan_only_where(c, [row](Index i, Index) { return i == row; }));

      // A NaN the result held is added to once.
      c.setZero();
      c(row, n - 1) = nan;
      run(false, a, b, c);
      VERIFY(nan_only_where(c, [&](Index i, Index j) { return i == row && j == n - 1; }));
    }
    // The moved-left column block computes the columns before its first stored one a second time.
    for (Index col = 0; col < n; ++col) {
      Mat special = b;
      special.col(col).setConstant(nan);
      Mat c = Mat::Zero(m, n);
      run(false, a, special, c);
      VERIFY(nan_only_where(c, [col](Index, Index j) { return j == col; }));
    }
  }
}
template <typename Scalar>
void kernel_overwrite_and_nonfinite(std::false_type) {}

template <typename Scalar>
void size_gate(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  const Index min_rows = Kernel::kMinRows, min_cols = Kernel::kMinCols;
  // A fixed cache model for the cases stated in coefficients, which are then the same on every host.
  std::ptrdiff_t l1, l2, l3, l3_per_cpu;
  internal::manage_caching_sizes(GetAction, &l1, &l2, &l3, &l3_per_cpu);
  setCpuCacheSizes(32 * 1024, 256 * 1024, l3);
  const Index bound = Index(l1CacheSize() / std::ptrdiff_t(sizeof(Scalar)));
  const Index huge = NumTraits<Index>::highest();
  auto wins = [](Index rows, Index cols, Index depth, Index lhs_stride, Index rhs_depth_stride, Index rhs_col_stride,
                 Index res_stride) {
    return internal::gemm_unpacked_wins<Scalar, Index>(rows, cols, depth, lhs_stride, rhs_depth_stride, rhs_col_stride,
                                                       res_stride);
  };
  // Operands with no gap between their columns, the rhs column-major, and with the rhs row-major.
  auto contiguous = [&](Index rows, Index cols, Index depth) { return wins(rows, cols, depth, rows, 1, depth, rows); };
  auto contiguous_row_major_rhs = [&](Index rows, Index cols, Index depth) {
    return wins(rows, cols, depth, rows, cols, 1, rows);
  };
  VERIFY(contiguous(min_rows, min_cols, 1));
  VERIFY(!contiguous(min_rows - 1, min_cols, 1));
  VERIFY(!contiguous(min_rows, min_cols - 1, 1));
  // The largest count along a strided dimension that keeps (count - 1) * stride + inner within the bound.
  const Index stride = 128;
  auto largest = [&](Index inner) { return (bound - inner) / stride + 1; };
  VERIFY(largest(min_rows) >= 2);
  // The lhs, at depth.
  Index n = largest(min_rows);
  VERIFY(wins(min_rows, min_cols, n, stride, 1, n, min_rows));
  VERIFY(!wins(min_rows, min_cols, n + 1, stride, 1, n + 1, min_rows));
  VERIFY(!wins(min_rows, min_cols, n, 2 * stride, 1, n, min_rows));
  // The result, at cols.
  VERIFY(wins(min_rows, n, 1, min_rows, 1, 1, stride));
  VERIFY(!wins(min_rows, n + 1, 1, min_rows, 1, 1, stride));
  // A column-major rhs, at cols, and a row-major one, at depth.
  n = largest(8);
  VERIFY(wins(min_rows, n, 8, min_rows, 1, stride, min_rows));
  VERIFY(!wins(min_rows, n + 1, 8, min_rows, 1, stride, min_rows));
  VERIFY(wins(min_rows, 8, n, min_rows, stride, 1, min_rows));
  VERIFY(!wins(min_rows, 8, n + 1, min_rows, stride, 1, min_rows));
  // A single column of the lhs, and a single row of a row-major rhs, leave no gap whatever their stride.
  VERIFY(wins(min_rows, min_cols, 1, bound + 1, 1, 1, min_rows));
  VERIFY(wins(min_rows, min_cols, 1, min_rows, bound + 1, 1, min_rows));
  VERIFY(wins(min_rows, min_cols, 1, huge, 1, 1, min_rows));
  VERIFY(wins(min_rows, min_cols, 1, min_rows, huge, 1, min_rows));
  // Reversing the outer dimension leaves its span unchanged, even for a single column.
  const Index lowest = NumTraits<Index>::lowest();
  VERIFY(wins(min_rows, min_cols, 1, lowest, lowest, 1, min_rows));
  VERIFY(wins(min_rows, min_cols, 2, -stride, 1, -stride, -stride));
  VERIFY(wins(min_rows, min_cols, 2, -stride, -stride, 1, -stride));
  VERIFY(!wins(min_rows, min_cols, 2, -bound, 1, 2, min_rows));
  VERIFY(!wins(min_rows, min_cols, 2, min_rows, 1, -bound, min_rows));
  VERIFY(!wins(min_rows, min_cols, 2, min_rows, -bound, 1, min_rows));
  VERIFY(!wins(min_rows, min_cols, 2, min_rows, 1, 2, -bound));
  VERIFY(!wins(min_rows, min_cols, 2, lowest, 1, 2, min_rows));
  VERIFY(!wins(min_rows, min_cols, 2, min_rows, 1, lowest, min_rows));
  // A narrower index type: the same answers at sizes it holds, and no overflow at its largest.
  auto narrow = [](int rows, int cols, int depth, int lhs_stride, int rhs_depth_stride, int rhs_col_stride,
                   int res_stride) {
    return internal::gemm_unpacked_wins<Scalar, int>(rows, cols, depth, lhs_stride, rhs_depth_stride, rhs_col_stride,
                                                     res_stride);
  };
  const int top = NumTraits<int>::highest(), few_rows = int(min_rows), few_cols = int(min_cols);
  VERIFY(narrow(few_rows, few_cols, 1, few_rows, 1, 1, few_rows));
  VERIFY(!narrow(few_rows - 1, few_cols, 1, few_rows, 1, 1, few_rows));
  n = largest(min_rows);
  VERIFY(narrow(few_rows, few_cols, int(n), int(stride), 1, int(n), few_rows));
  VERIFY(!narrow(few_rows, few_cols, int(n) + 1, int(stride), 1, int(n) + 1, few_rows));
  VERIFY(!narrow(top, few_cols, 1, top, 1, 1, top));
  VERIFY(!narrow(few_rows, top, 1, few_rows, 1, 1, few_rows));
  VERIFY(!narrow(few_rows, few_cols, top, few_rows, 1, top, few_rows));
  VERIFY(!narrow(few_rows, few_cols, 2, top, top, top, top));
  VERIFY(!narrow(top, top, top, top, top, top, top));
  // In an L1 of 2^20 coefficients, 1023 strides of 2^10 fit. A span of (2^17 - 1) strides of 2^17 overflows int.
  setCpuCacheSizes((std::ptrdiff_t(1) << 20) * std::ptrdiff_t(sizeof(Scalar)), std::ptrdiff_t(1) << 24, l3);
  VERIFY(narrow(few_rows, few_cols, 1024, 1024, 1, 1024, few_rows));
  VERIFY(!narrow(few_rows, few_cols, 1025, 1024, 1, 1025, few_rows));
  VERIFY(!narrow(few_rows, few_cols, 1 << 17, 1 << 17, 1, 1 << 17, few_rows));
  // Past L1, against the rule restated in bytes: contiguous operands with columns (rows, for a row-major rhs) of at
  // most 1 KB that take at most a quarter of L2 and at most 128 KB. With this host's caches, and with an L2 on each
  // side of four times 128 KB.
  internal::manage_caching_sizes(SetAction, &l1, &l2, &l3, &l3_per_cpu);
#if EIGEN_ARCH_ARM64 && defined(EIGEN_VECTORIZE_NEON)
  constexpr bool allow_dense = false;
#else
  constexpr bool allow_dense = true;
#endif
  for (int model = 0; model < 3; ++model) {
    if (model == 1) setCpuCacheSizes(32 * 1024, 256 * 1024, l3);
    if (model == 2) setCpuCacheSizes(48 * 1024, 2048 * 1024, l3);
    const double l1_bytes = double(l1CacheSize()), sz = double(sizeof(Scalar));
    const double most = numext::mini(double(l2CacheSize()) / 4, 128.0 * 1024);
    const Index inner = Index(1024 / sizeof(Scalar)), outer = Index(most / 1024);
    int admitted = 0, refused = 0;
    for (Index rows : {min_rows, Index(17), inner, inner + 1})
      for (Index cols : {min_cols, Index(24), Index(48), inner, inner + 1, outer, outer + 1})
        for (Index depth : {Index(1), Index(8), Index(48), inner, inner + 1, outer, outer + 1})
          for (int rhs_row_major = 0; rhs_row_major < 2; ++rhs_row_major)
            for (int gap = 0; gap < 4; ++gap) {
              const Index lhs_stride = rows + (gap == 1), res_stride = rows + (gap == 2);
              const Index rhs_inner = rhs_row_major ? cols : depth, rhs_outer = rhs_row_major ? depth : cols;
              const Index rhs_stride = rhs_inner + (gap == 3);
              const bool in_l1 = (double(depth - 1) * double(lhs_stride) + double(rows)) * sz <= l1_bytes &&
                                 (double(cols - 1) * double(res_stride) + double(rows)) * sz <= l1_bytes &&
                                 (double(rhs_outer - 1) * double(rhs_stride) + double(rhs_inner)) * sz <= l1_bytes;
              // A stride past a single column, or a single row of the rhs, leaves no gap.
              const bool contiguous_operands = gap == 0 || (gap == 1 && depth == 1) || (gap == 3 && rhs_outer == 1);
              const bool expected =
                  rows >= min_rows &&
                  (in_l1 || (allow_dense && contiguous_operands && double(rows) * sz <= 1024 &&
                             double(rhs_inner) * sz <= 1024 && double(rows) * double(depth) * sz <= most &&
                             double(rows) * double(cols) * sz <= most && double(cols) * double(depth) * sz <= most));
              VERIFY_IS_EQUAL(wins(rows, cols, depth, lhs_stride, rhs_row_major ? rhs_stride : Index(1),
                                   rhs_row_major ? Index(1) : rhs_stride, res_stride),
                              expected);
              if (!in_l1) ++(expected ? admitted : refused);
            }
    VERIFY(refused > 0);
    VERIFY(allow_dense ? (admitted > 0 || most <= l1_bytes) : admitted == 0);
  }
  internal::manage_caching_sizes(SetAction, &l1, &l2, &l3, &l3_per_cpu);
  // Sizes and strides whose products overflow Index.
  VERIFY(!contiguous(huge, min_cols, 1));
  VERIFY(!contiguous(min_rows, huge, 1));
  VERIFY(!contiguous(min_rows, min_cols, huge));
  VERIFY(!contiguous_row_major_rhs(min_rows, min_cols, huge));
  VERIFY(!contiguous_row_major_rhs(min_rows, huge, 1));
  VERIFY(!wins(min_rows, min_cols, 2, huge, 1, 2, min_rows));
  VERIFY(!wins(min_rows, min_cols, 2, min_rows, huge, 1, min_rows));
  VERIFY(!wins(min_rows, min_cols, 2, min_rows, 1, huge, min_rows));
  VERIFY(!wins(min_rows, min_cols, 2, min_rows, 1, 2, huge));
  VERIFY(!wins(huge, huge, huge, huge, huge, huge, huge));
  // Caches of unknown size admit nothing.
  setCpuCacheSizes(0, 0, 0);
  VERIFY(!contiguous(min_rows, min_cols, 1));
  VERIFY(!contiguous_row_major_rhs(min_rows, min_cols, 1));
  internal::manage_caching_sizes(SetAction, &l1, &l2, &l3, &l3_per_cpu);
  VERIFY(contiguous(min_rows, min_cols, 1));
}
template <typename Scalar>
void size_gate(std::false_type) {}

// The products the GEMM driver routes to the kernel and the ones next to them, through the public entry points.
template <typename Scalar, int LhsOrder, int RhsOrder, int ResOrder>
void product_entry_points() {
  using Lhs = Matrix<Scalar, Dynamic, Dynamic, LhsOrder>;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic, RhsOrder>;
  using Res = Matrix<Scalar, Dynamic, Dynamic, ResOrder>;
  // Inside the bound of gemm_unpacked_wins, close to it on both sides (side * side coefficients are one L1 data cache)
  // and past it, and on both sides of the smallest row and column counts.
  const Index side = Index(numext::sqrt(double(l1CacheSize()) / double(sizeof(Scalar))));
  // Contiguous operands past L1 run the kernel while their columns, or the rows of a row-major rhs, are at most 1 KB.
  const Index kb = Index(1024 / sizeof(Scalar));
  std::vector<std::array<Index, 3>> shapes = {{7, 7, 7},
                                              {9, 13, 6},
                                              {17, 8, 31},
                                              {33, 5, 12},
                                              {17, 24, 1},
                                              {25, 27, 23},
                                              {41, 37, 43},
                                              {4, 61, 9},
                                              {61, 4, 9},
                                              {2, 30, 9},
                                              {3, 30, 9},
                                              {30, 2, 9},
                                              {30, 3, 9},
                                              {side - 6, side - 6, side - 6},
                                              {side - 2, side - 3, side - 1},
                                              {side, side, side},
                                              {side + 9, side + 7, side + 8},
                                              {kb, 24, 64},
                                              {kb + 1, 24, 64},
                                              {17, kb, 70},
                                              {17, kb + 1, 70}};
  // The operands as blocks of larger matrices, and contiguous.
  for (std::size_t i = 0; i < 2 * shapes.size(); ++i) {
    const Index m = shapes[i / 2][0], n = shapes[i / 2][1], k = shapes[i / 2][2];
    const Index pad = i % 2 == 0 ? 1 : 0;
    const Lhs lhs = Lhs::Random(m + 2 * pad, k + 3 * pad);
    const Rhs rhs = Rhs::Random(k + 2 * pad, n + 3 * pad);
    const auto a = lhs.block(pad, pad, m, k);
    const auto b = rhs.block(pad, pad, k, n);
    const Index outer_stride = (ResOrder == ColMajor ? m : n) + 3 * pad;
    const Index size = outer_stride * (ResOrder == ColMajor ? n : m) + 2;
    using Storage = Matrix<Scalar, Dynamic, 1>;
    for (int operation = 0; operation < 4; ++operation) {
      const Scalar alpha = operation == 3 ? Scalar(-0.75) : Scalar(1);
      Storage storage = Storage::Random(size);
      const Storage original = storage;
      Map<Res, Unaligned, OuterStride<>> c(storage.data() + 1, m, n, OuterStride<>(outer_stride));
      const Res c0 = operation == 0 ? Res::Zero(m, n).eval() : Res(c);
      const Scalar sign = operation == 2 ? Scalar(-1) : Scalar(1);
      const Res expected = c0 + (sign * alpha) * a.lazyProduct(b);
      switch (operation) {
        case 0:
          c.noalias() = a * b;
          break;
        case 1:
          c.noalias() += a * b;
          break;
        case 2:
          c.noalias() -= a * b;
          break;
        default:
          c.noalias() += alpha * a * b;
      }
      VERIFY(verifyProductUpdateCoeffwise(c, expected, sign * alpha, a, b, c0));
      VERIFY(strided_block_gaps_untouched(storage, original, 1, ResOrder == ColMajor ? m : n,
                                          ResOrder == ColMajor ? n : m, 1, outer_stride));
    }
  }
}

// A product that gemm_unpacked_wins admits runs on the kernel: the entry points give the kernel's own bits, which the
// packed kernel does not. A row-major result is the transposed product, C^T = B^T * A^T.
template <typename Scalar, int LhsOrder, int RhsOrder, int ResOrder>
void entry_points_reach_kernel(std::true_type) {
  STATIC_CHECK((ResOrder == ColMajor ? LhsOrder == ColMajor : RhsOrder == RowMajor));
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  using Lhs = Matrix<Scalar, Dynamic, Dynamic, LhsOrder>;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic, RhsOrder>;
  using Res = Matrix<Scalar, Dynamic, Dynamic, ResOrder>;
  const bool transposed = ResOrder == RowMajor;
  const bool rhs_col_major = transposed ? LhsOrder == RowMajor : RhsOrder == ColMajor;
  // A product on several threads packs.
  const int threads = nbThreads();
  setNbThreads(1);
  // A row-major result swaps rows and cols, so both are at least the kernel's least column count.
  const Index full = numext::maxi<Index>(Kernel::kFull, Kernel::kCols), block = Kernel::kCols;
  const std::array<Index, 3> shapes[] = {{17, 24, 31},
                                         {33, 21, 12},
                                         {17, 24, 1},
                                         {full, 2 * block + 3, 9},
                                         {2 * full + 1, block, 40},
                                         {2 * full + 1, Index(Kernel::kMinCols), 40},
                                         {5 * full - 1, block + 1, 7}};
  for (const auto& shape : shapes) {
    const Index m = shape[0], n = shape[1], k = shape[2];
    VERIFY(m + n + k >= EIGEN_GEMM_TO_COEFFBASED_THRESHOLD);
    const Lhs lhs = Lhs::Random(m + 2, k + 3);
    const Rhs rhs = Rhs::Random(k + 2, n + 3);
    const auto a = lhs.block(1, 1, m, k);
    const auto b = rhs.block(1, 1, k, n);
    const Res c0 = Res::Random(m, n);
    const Index rhs_stride = transposed ? a.outerStride() : b.outerStride();
    typename Kernel::Operands op = {/*overwrite=*/false,
                                    /*rows=*/transposed ? n : m,
                                    /*cols=*/transposed ? m : n,
                                    /*depth=*/k,
                                    /*lhs=*/transposed ? b.data() : a.data(),
                                    /*lhsStride=*/transposed ? b.outerStride() : a.outerStride(),
                                    /*rhs=*/transposed ? a.data() : b.data(),
                                    /*rhsDepthStride=*/rhs_col_major ? Index(1) : rhs_stride,
                                    /*rhsColStride=*/rhs_col_major ? rhs_stride : Index(1),
                                    /*res=*/nullptr,
                                    /*resStride=*/c0.outerStride(),
                                    /*alpha=*/Scalar(-0.75)};
    VERIFY((internal::gemm_unpacked_wins<Scalar, Index>(op.rows, op.cols, op.depth, op.lhsStride, op.rhsDepthStride,
                                                        op.rhsColStride, op.resStride)));
    Res from_kernel = c0;
    op.res = from_kernel.data();
    // With a single depth step, the unused strides need not be valid pointer offsets.
    if (op.depth == 1) {
      op.lhsStride = NumTraits<Index>::highest();
      if (!rhs_col_major) op.rhsDepthStride = NumTraits<Index>::highest();
    }
    Kernel::run(op);
    Res c = c0;
    c.noalias() += Scalar(-0.75) * a * b;
    VERIFY(bitwise_equal(c, from_kernel));
  }
  setNbThreads(threads);
}
template <typename Scalar, int LhsOrder, int RhsOrder, int ResOrder>
void entry_points_reach_kernel(std::false_type) {}

template <typename Scalar>
void unpacked_kernel() {
  using Available = internal::bool_constant<internal::gemm_unpacked_kernel<Scalar, Index>::kAvailable>;
  kernel_shapes<Scalar, ColMajor>(Available());
  kernel_shapes<Scalar, RowMajor>(Available());
  kernel_rounding_ignores_shape<Scalar, ColMajor>(Available());
  kernel_rounding_ignores_shape<Scalar, RowMajor>(Available());
  kernel_rounding_ignores_rhs_strides<Scalar>(Available());
  kernel_overwrite_and_nonfinite<Scalar>(Available());
  size_gate<Scalar>(Available());
}

template <typename Scalar>
void entry_points() {
  product_entry_points<Scalar, ColMajor, ColMajor, ColMajor>();
  product_entry_points<Scalar, ColMajor, RowMajor, ColMajor>();
  product_entry_points<Scalar, RowMajor, ColMajor, ColMajor>();
  product_entry_points<Scalar, RowMajor, RowMajor, RowMajor>();
  product_entry_points<Scalar, ColMajor, ColMajor, RowMajor>();
  product_entry_points<Scalar, ColMajor, RowMajor, RowMajor>();
  using Reached = internal::bool_constant<internal::gemm_has_unpacked_kernel<Scalar, Scalar, Index>::value>;
  entry_points_reach_kernel<Scalar, ColMajor, ColMajor, ColMajor>(Reached());
  entry_points_reach_kernel<Scalar, ColMajor, RowMajor, ColMajor>(Reached());
  entry_points_reach_kernel<Scalar, RowMajor, RowMajor, RowMajor>(Reached());
  entry_points_reach_kernel<Scalar, ColMajor, RowMajor, RowMajor>(Reached());
}

EIGEN_DECLARE_TEST(gemm_unpacked) {
  // The scalars that never take the kernel, whatever the target.
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<std::complex<float>, std::complex<float>, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<std::complex<double>, std::complex<double>, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<long double, long double, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<float, double, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<int, int, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<half, half, Index>::value));
  // float and double take it exactly where the target opts in and the kernel has a row cover.
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<float, float, Index>::value ==
                (EIGEN_GEMM_UNPACKED_SMALL_PRODUCTS && internal::gemm_unpacked_kernel<float, Index>::kAvailable)));
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<double, double, Index>::value ==
                (EIGEN_GEMM_UNPACKED_SMALL_PRODUCTS && internal::gemm_unpacked_kernel<double, Index>::kAvailable)));
#if ((EIGEN_ARCH_x86_64 && defined(EIGEN_VECTORIZE_SSE2)) || (EIGEN_ARCH_ARM64 && defined(EIGEN_VECTORIZE_NEON))) && \
    (EIGEN_COMP_GNUC_STRICT || EIGEN_COMP_CLANG)
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<float, float, Index>::value));
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<double, double, Index>::value));
#endif

  CALL_SUBTEST_1(unpacked_kernel<float>());
  CALL_SUBTEST_2(unpacked_kernel<double>());
  CALL_SUBTEST_3(entry_points<float>());
  CALL_SUBTEST_4(entry_points<double>());
}
