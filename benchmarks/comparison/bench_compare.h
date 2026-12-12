// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Registration machinery for the cross-library comparison benchmarks. Benchmark
// names follow the grammar run.py parses back:
//
//     op "/" arm "/" scalar ( "/" dimname ":" value )+
//
// The reference arm registers only when the build linked a vendor library, so the
// same source is a valid Eigen-only benchmark with no vendor present.

#ifndef EIGEN_BENCHMARKS_COMPARISON_BENCH_COMPARE_H
#define EIGEN_BENCHMARKS_COMPARISON_BENCH_COMPARE_H

#include <benchmark/benchmark.h>

#include <Eigen/Core>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

// EIGEN_BENCH_REFERENCE_ARM is the only macro that changes what is registered,
// and CMake passes it as a BARE TOKEN (-DEIGEN_BENCH_REFERENCE_ARM=openblas) so
// that no quoting has to survive the CMake command line. Every other macro here
// is metadata with a defined fallback.

#define EIGEN_BENCH_STRINGIZE_(x) #x
#define EIGEN_BENCH_STRINGIZE(x) EIGEN_BENCH_STRINGIZE_(x)

#ifdef EIGEN_BENCH_REFERENCE_ARM
#define EIGEN_BENCH_REFERENCE_ARM_STR EIGEN_BENCH_STRINGIZE(EIGEN_BENCH_REFERENCE_ARM)
#else
#define EIGEN_BENCH_REFERENCE_ARM_STR ""
#endif

// Accelerate exports every BLAS and LAPACK routine twice. The unsuffixed symbol
// is the deprecated CLAPACK-era interface, which keeps the f2c convention (sdot_
// returns double); name$NEWLAPACK is the current one, which Apple's headers
// select under ACCELERATE_NEW_LAPACK. A declaration ends with
// EIGEN_BENCH_FORTRAN_SYMBOL(name) to bind to it.
#ifdef EIGEN_BENCH_ACCELERATE_NEW_LAPACK
#define EIGEN_BENCH_FORTRAN_SYMBOL(name) __asm("_" #name "$NEWLAPACK")
#else
#define EIGEN_BENCH_FORTRAN_SYMBOL(name)
#endif

// Both arms of ONE grid point, registered adjacently. Google Benchmark runs
// instances in registration order, so a whole arm's grid followed by the other's
// would put minutes of thermal and background drift between the two numbers a
// ratio is formed from, always in the same direction.
//
// DIM_NAMES is the name of a std::vector<std::string>, never a literal
// {"m", "n"}: braces do not protect commas from macro argument splitting. For
// the same reason SCALAR_TYPE is one argument; eigen_bench::c32_t and c64_t
// below exist so a comma-spelled type can be passed.
//
// FLOPS names the flop count's function template, called as
// FLOPS<SCALAR_TYPE>(dims...) with the grid point's dimensions in DIM_NAMES
// order; see recordCell().
#define REGISTER_COMPARISON_ARM(NAME, FN, SCALAR_TYPE, DIM_NAMES, FLOPS, ...) \
  BENCHMARK_TEMPLATE(FN, SCALAR_TYPE)                                         \
      ->Name(NAME)                                                            \
      ->ArgNames(DIM_NAMES)                                                   \
      ->Args(::eigen_bench::recordCell(NAME, DIM_NAMES, {__VA_ARGS__}, FLOPS<SCALAR_TYPE>(__VA_ARGS__)));
#ifdef EIGEN_BENCH_REFERENCE_ARM
#define REGISTER_COMPARISON_POINT(MNEMONIC, SCALAR_TAG, SCALAR_TYPE, EIGEN_FN, REF_FN, DIM_NAMES, FLOPS, ...)          \
  REGISTER_COMPARISON_ARM(#MNEMONIC "/eigen/" #SCALAR_TAG, EIGEN_FN, SCALAR_TYPE, DIM_NAMES, FLOPS, __VA_ARGS__)       \
  REGISTER_COMPARISON_ARM(#MNEMONIC "/" EIGEN_BENCH_REFERENCE_ARM_STR "/" #SCALAR_TAG, REF_FN, SCALAR_TYPE, DIM_NAMES, \
                          FLOPS, __VA_ARGS__)
#else
#define REGISTER_COMPARISON_POINT(MNEMONIC, SCALAR_TAG, SCALAR_TYPE, EIGEN_FN, REF_FN, DIM_NAMES, FLOPS, ...) \
  REGISTER_COMPARISON_ARM(#MNEMONIC "/eigen/" #SCALAR_TAG, EIGEN_FN, SCALAR_TYPE, DIM_NAMES, FLOPS, __VA_ARGS__)
#endif

// One grid point for the four scalar types. REF_FN is defined only with a vendor
// linked; without one REGISTER_COMPARISON_POINT drops the argument, so the name
// is never substituted.
#define REGISTER_COMPARISON_SCALARS(MNEMONIC, EIGEN_FN, REF_FN, DIM_NAMES, FLOPS, ...)                          \
  REGISTER_COMPARISON_POINT(MNEMONIC, f32, float, EIGEN_FN, REF_FN, DIM_NAMES, FLOPS, __VA_ARGS__)              \
  REGISTER_COMPARISON_POINT(MNEMONIC, f64, double, EIGEN_FN, REF_FN, DIM_NAMES, FLOPS, __VA_ARGS__)             \
  REGISTER_COMPARISON_POINT(MNEMONIC, c32, eigen_bench::c32_t, EIGEN_FN, REF_FN, DIM_NAMES, FLOPS, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(MNEMONIC, c64, eigen_bench::c64_t, EIGEN_FN, REF_FN, DIM_NAMES, FLOPS, __VA_ARGS__)

// The sizes the grids share, as POINT(n). A source maps POINT onto its own
// shape, lists the pieces in the order they are to run, and appends the shapes
// that are its own. run.py narrows a grid with --benchmark_filter, so a shape
// absent from a source is out of reach.
// clang-format off
#define EIGEN_BENCH_SIZES_TO_4096(POINT) \
  /* fixed_tiny */ POINT(2) POINT(3) POINT(4) POINT(6) POINT(8) POINT(12) POINT(16) \
  /* small */      POINT(24) POINT(32) POINT(48) POINT(64) POINT(96) POINT(128) \
  /* medium */     POINT(192) POINT(256) POINT(384) POINT(512) POINT(768) POINT(1024) \
  /* large */      POINT(1536) POINT(2048) POINT(3072) POINT(4096)
#define EIGEN_BENCH_SIZES_XLARGE(POINT) POINT(6144) POINT(8192) POINT(12288) POINT(16384)
#define EIGEN_BENCH_SIZES_ALIASING(POINT) POINT(100) POINT(200) POINT(257) POINT(500) POINT(1000) POINT(1001)
#define EIGEN_BENCH_SIZES_SQUARE(POINT) \
  EIGEN_BENCH_SIZES_TO_4096(POINT) EIGEN_BENCH_SIZES_XLARGE(POINT) EIGEN_BENCH_SIZES_ALIASING(POINT) POINT(4097)
// Vector lengths. The streaming ones carry the operands through L2 and L3 into
// DRAM: 16 Mi doubles are 128 MiB per vector.
#define EIGEN_BENCH_SIZES_VECTOR(POINT) \
  EIGEN_BENCH_SIZES_TO_4096(POINT) EIGEN_BENCH_SIZES_XLARGE(POINT) \
  /* streaming */ \
  POINT(32768) POINT(65536) POINT(131072) POINT(262144) POINT(524288) POINT(1048576) \
  POINT(2097152) POINT(4194304) POINT(8388608) POINT(16777216) \
  /* aliasing */ \
  POINT(100) POINT(1000) POINT(1001) POINT(10000) POINT(100000) POINT(1000000)
// clang-format on

namespace eigen_bench {

// Aliases for the scalar tags whose C++ spelling contains a comma.
using c32_t = std::complex<float>;
using c64_t = std::complex<double>;

// Integer width of the reference library's Fortran interface. Eigen::BlasIndex
// (Eigen/src/Core/util/BlasTypes.h) is already that switch, keyed off
// EIGEN_64BIT_BLAS; aliasing it keeps ONE BLAS integer width in the binary. Two
// independent switches would let these benchmarks and Eigen's own BLAS backend
// disagree, which passes the compiler and the linker and then corrupts every
// by-pointer Fortran argument. A source declares the Fortran routines it calls
// with this type rather than including a vendor header, so a build needs the
// reference library but not its development headers.
using BlasInt = Eigen::BlasIndex;

#if defined(EIGEN_BENCH_REFERENCE_ILP64)
static_assert(sizeof(BlasInt) == 8,
              "EIGEN_BENCH_REFERENCE_ILP64 selects a 64-bit-integer reference BLAS, but Eigen::BlasIndex is 32-bit: "
              "the build must define EIGEN_64BIT_BLAS as well.");
#elif defined(EIGEN_BENCH_REFERENCE_ARM)
static_assert(sizeof(BlasInt) == 4,
              "The reference BLAS has a 32-bit-integer (LP64) interface, but Eigen::BlasIndex is 64-bit: "
              "the build defines EIGEN_64BIT_BLAS for an LP64 library.");
#endif

// Bytes a benchmark may allocate for its operands, zero meaning unenforced.
// Google Benchmark completes its JSON output only after every benchmark in the
// invocation has finished, so a cell that outgrows the host loses every cell
// already measured beside it; a skipped cell loses only itself. A value past
// SIZE_MAX (a 64-bit host's budget given to a 32-bit binary) saturates.
inline std::size_t memoryBudgetBytes() {
  const char* raw = std::getenv("EIGEN_BENCH_MEMORY_BUDGET_BYTES");
  if (raw == nullptr) return 0;
  char* end = nullptr;
  const unsigned long long value = std::strtoull(raw, &end, 10);
  if (end == raw || value == 0) return 0;
  constexpr unsigned long long kMaxSize = (std::numeric_limits<std::size_t>::max)();
  return static_cast<std::size_t>(value < kMaxSize ? value : kMaxSize);
}

// Call BEFORE allocating, with every array that is live at once counted.
inline bool skipIfOverMemoryBudget(benchmark::State& state, double bytes) {
  const std::size_t budget = memoryBudgetBytes();
  if (budget == 0 || bytes <= static_cast<double>(budget)) return false;
  const double mib = 1024.0 * 1024.0;
  std::ostringstream message;
  message.setf(std::ios::fixed);
  message.precision(1);
  message << "over memory budget: operands need " << bytes / mib << " MiB, EIGEN_BENCH_MEMORY_BUDGET_BYTES is "
          << static_cast<double>(budget) / mib << " MiB";
  state.SkipWithError(message.str());
  return true;
}

template <typename Scalar>
using ColMatrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;

template <typename Scalar>
using ColVector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

// Eigen::Index is 64-bit, so an LP64 reference BLAS narrows every dimension on
// the way out; a caller checks before it converts.
inline bool fitsBlasInt(Eigen::Index value) {
  return value >= 0 &&
         static_cast<std::uintmax_t>(value) <= static_cast<std::uintmax_t>((std::numeric_limits<BlasInt>::max)());
}

template <typename... Dims>
bool skipIfDimsExceedBlasInt(benchmark::State& state, Dims... dims) {
  const Eigen::Index values[] = {static_cast<Eigen::Index>(dims)...};
  for (const Eigen::Index value : values) {
    if (!fitsBlasInt(value)) {
      state.SkipWithError("dimension " + std::to_string(value) + " does not fit the reference library's " +
                          std::to_string(8 * sizeof(BlasInt)) + "-bit integer width");
      return true;
    }
  }
  return false;
}

// Memoises the untimed correctness check per shape. Google Benchmark enters a
// body once per repetition plus several times while it searches for an
// iteration count, and the check runs a full untimed operation, so at the large
// end of a grid re-checking every entry would cost more than the measurement.
template <typename Key>
class ValidatedShapes {
 public:
  bool contains(const Key& key) const {
    const std::lock_guard<std::mutex> guard(mutex_);
    return set_.count(key) != 0;
  }
  // Only after the check passed: a failure must not mark the shape good for the
  // entries that follow it.
  void insert(const Key& key) {
    const std::lock_guard<std::mutex> guard(mutex_);
    set_.insert(key);
  }

 private:
  mutable std::mutex mutex_;
  std::set<Key> set_;
};

// Every registered cell's name and flop count. run.py reads them back with
// --eigen_bench_list_flops and gives the cells above its threshold fewer
// repetitions; a per-benchmark Repetitions() would do it here, but Google
// Benchmark then appends "/repeats:N" to the name.
struct CellFlops {
  std::string name;
  double flops;
};

inline std::vector<CellFlops>& registeredCells() {
  static std::vector<CellFlops> cells;
  return cells;
}

// Records a cell under the name Google Benchmark gives it and returns its
// dimensions, so that the call can stand as the argument of Args().
inline std::vector<std::int64_t> recordCell(const std::string& name, const std::vector<std::string>& dim_names,
                                            std::vector<std::int64_t> dims, double flops) {
  std::string full_name = name;
  for (std::size_t i = 0; i < dims.size(); ++i) full_name += "/" + dim_names[i] + ":" + std::to_string(dims[i]);
  registeredCells().push_back({full_name, flops});
  return dims;
}

// Checked ahead of benchmark::ReportUnrecognizedArguments(), which would reject
// the flag.
inline bool listCellFlops(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) != "--eigen_bench_list_flops") continue;
    for (const CellFlops& cell : registeredCells()) std::printf("%s %.17g\n", cell.name.c_str(), cell.flops);
    return true;
  }
  return false;
}

// A cell's operand, its destination and the kernel bound to the destination,
// kept between the entries Google Benchmark makes into one body. An in-place
// Eigen decomposition factorizes when it binds, so a kernel built on every entry
// would run one full untimed factorization per repetition.
template <typename Operand, typename Kernel>
struct KernelCell {
  template <typename... KernelArgs>
  explicit KernelCell(Operand operand, KernelArgs&&... kernel_args)
      : a(std::move(operand)), out(a), kernel(out, std::forward<KernelArgs>(kernel_args)...) {}

  const Operand a;
  Operand out;
  Kernel kernel;
};

struct KernelCellSlot {
  std::shared_ptr<void> cell;
  const std::type_info* type = nullptr;
  std::vector<std::int64_t> key;
};

// One slot for every cell: a new cell frees the previous one before it
// allocates, so skipIfOverMemoryBudget still sees one cell's buffers. Not
// thread-safe; every comparison body runs on one thread.
inline KernelCellSlot& kernelCellSlot() {
  static KernelCellSlot slot;
  return slot;
}

// The cell for `key`, building it with make_operand() only when the previous
// entry was for another cell.
template <typename Kernel, typename MakeOperand, typename... KernelArgs>
auto& reusedKernelCell(std::vector<std::int64_t> key, MakeOperand make_operand, KernelArgs&&... kernel_args) {
  using Cell = KernelCell<decltype(make_operand()), Kernel>;
  KernelCellSlot& slot = kernelCellSlot();
  if (slot.type == nullptr || *slot.type != typeid(Cell) || slot.key != key) {
    slot.cell.reset();
    slot.type = nullptr;
    slot.cell = std::make_shared<Cell>(make_operand(), std::forward<KernelArgs>(kernel_args)...);
    slot.type = &typeid(Cell);
    slot.key = std::move(key);
  }
  return *static_cast<Cell*>(slot.cell.get());
}

// One numerical policy for every comparison:
//   ||actual - expected|| <= 64 * sqrt(contraction_length) * eps * magnitude,
// magnitude = max(||expected||, ||actual||), or for a result that can cancel the
// operands' scale (|x^T y| can be far below ||x|| ||y||). Non-finite values fail
// explicitly, since `inf <= inf` holds. A zero magnitude fails too: operands are
// random, so it means a routine wrote nothing, which a check built from its own
// outputs on both sides (A*V against V*W) would otherwise pass.
template <typename Derived, typename OtherDerived>
bool agreesWithin(const Eigen::MatrixBase<Derived>& expected, const Eigen::MatrixBase<OtherDerived>& actual,
                  Eigen::Index contraction_length,
                  typename Eigen::NumTraits<typename Derived::Scalar>::Real magnitude) {
  using RealScalar = typename Eigen::NumTraits<typename Derived::Scalar>::Real;
  const RealScalar error = (actual - expected).norm();
  if (!(Eigen::numext::isfinite)(error) || !(Eigen::numext::isfinite)(magnitude) || !(magnitude > RealScalar(0))) {
    return false;
  }
  const RealScalar tolerance =
      RealScalar(64) * Eigen::numext::sqrt(RealScalar(contraction_length)) * Eigen::NumTraits<RealScalar>::epsilon();
  return !!(error <= tolerance * magnitude);
}

template <typename Derived, typename OtherDerived>
bool agreesWithEigen(const Eigen::MatrixBase<Derived>& expected, const Eigen::MatrixBase<OtherDerived>& actual,
                     Eigen::Index contraction_length) {
  using RealScalar = typename Eigen::NumTraits<typename Derived::Scalar>::Real;
  const RealScalar expected_norm = expected.norm();
  const RealScalar actual_norm = actual.norm();
  if (!(Eigen::numext::isfinite)(expected_norm) || !(Eigen::numext::isfinite)(actual_norm)) return false;
  return agreesWithin(expected, actual, contraction_length, Eigen::numext::maxi(expected_norm, actual_norm));
}

// A grid point's operands, seeded by its dimensions so that both arms time the
// same values (pivoting work depends on them). Entries uniform on [-1, 1) like
// Random(). splitmix64: Steele, Lea, Flood, OOPSLA 2014.
class OperandStream {
 public:
  explicit OperandStream(std::initializer_list<std::int64_t> dims) {
    for (const std::int64_t dim : dims) {
      state_ ^= static_cast<std::uint64_t>(dim);
      next();
    }
  }

  template <typename Scalar>
  ColMatrix<Scalar> matrix(Eigen::Index rows, Eigen::Index cols) {
    ColMatrix<Scalar> m(rows, cols);
    fill(m);
    return m;
  }

  template <typename Scalar>
  ColVector<Scalar> vector(Eigen::Index size) {
    ColVector<Scalar> v(size);
    fill(v);
    return v;
  }

 private:
  std::uint64_t next() {
    std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  // The top 53 bits as a double in [0, 1), mapped to [-1, 1).
  double uniform() { return 2.0 * static_cast<double>(next() >> 11) * 0x1.0p-53 - 1.0; }

  template <typename Scalar>
  Scalar draw() {
    if constexpr (Eigen::NumTraits<Scalar>::IsComplex) {
      using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
      const RealScalar re = static_cast<RealScalar>(uniform());
      return Scalar(re, static_cast<RealScalar>(uniform()));
    } else {
      return static_cast<Scalar>(uniform());
    }
  }

  template <typename Plain>
  void fill(Plain& m) {
    using Scalar = typename Plain::Scalar;
    for (Eigen::Index j = 0; j < m.cols(); ++j) {
      for (Eigen::Index i = 0; i < m.rows(); ++i) m(i, j) = draw<Scalar>();
    }
  }

  std::uint64_t state_ = 0;
};

}  // namespace eigen_bench

// Version queries declared rather than included, so a build needs the reference
// library but not its development headers. CMake defines the matching
// EIGEN_BENCH_HAVE_* macro only after a check that links the symbol.
#if defined(EIGEN_BENCH_HAVE_OPENBLAS_GET_CONFIG)
extern "C" char* openblas_get_config(void);
#endif
#if defined(EIGEN_BENCH_HAVE_MKL_GET_VERSION_STRING)
extern "C" void mkl_get_version_string(char* buffer, int length);
#endif
#if defined(EIGEN_BENCH_HAVE_BLI_INFO_GET_VERSION_STR)
extern "C" const char* bli_info_get_version_str(void);
#endif
#if defined(EIGEN_BENCH_HAVE_ARMPLVERSION)
extern "C" void armplversion(int* major, int* minor, int* patch, const char** tag);
#endif
#if defined(EIGEN_BENCH_HAVE_NVPL_BLAS_GET_VERSION)
extern "C" int nvpl_blas_get_version(void);
#endif

namespace eigen_bench {

inline const char* referenceArmKey() { return EIGEN_BENCH_REFERENCE_ARM_STR; }

inline bool hasReference() { return referenceArmKey()[0] != '\0'; }

// The library's own answer first, then the version CMake found at configure
// time, then "unknown".
inline std::string referenceLibraryVersion() {
  if (!hasReference()) return "";
#if defined(EIGEN_BENCH_HAVE_OPENBLAS_GET_CONFIG)
  {
    const char* config = openblas_get_config();
    if (config != nullptr && config[0] != '\0') return config;
  }
#elif defined(EIGEN_BENCH_HAVE_MKL_GET_VERSION_STRING)
  {
    char buffer[256] = {0};
    mkl_get_version_string(buffer, static_cast<int>(sizeof(buffer)) - 1);
    std::string version(buffer);
    const std::string::size_type last = version.find_last_not_of(' ');
    if (last != std::string::npos) return version.substr(0, last + 1);
  }
#elif defined(EIGEN_BENCH_HAVE_BLI_INFO_GET_VERSION_STR)
  {
    const char* version = bli_info_get_version_str();
    if (version != nullptr && version[0] != '\0') return version;
  }
#elif defined(EIGEN_BENCH_HAVE_ARMPLVERSION)
  {
    int major = 0, minor = 0, patch = 0;
    const char* tag = nullptr;
    armplversion(&major, &minor, &patch, &tag);
    std::string version = std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
    if (tag != nullptr && tag[0] != '\0') version += std::string(" ") + tag;
    return version;
  }
#elif defined(EIGEN_BENCH_HAVE_NVPL_BLAS_GET_VERSION)
  {
    const int packed = nvpl_blas_get_version();
    if (packed > 0) {
      return std::to_string(packed / 10000) + "." + std::to_string((packed / 100) % 100) + "." +
             std::to_string(packed % 100);
    }
  }
#elif defined(EIGEN_BENCH_ACCELERATE_NEW_LAPACK) && defined(__APPLE__)
  // Accelerate ships with macOS and reports no version of its own, so the macOS
  // release and build name it. They are read when the binary runs, not when it is
  // configured: an OS update replaces the library under an existing build.
  {
    char release[64] = {0};
    char build[64] = {0};
    std::size_t release_size = sizeof(release) - 1;
    std::size_t build_size = sizeof(build) - 1;
    if (sysctlbyname("kern.osproductversion", release, &release_size, nullptr, 0) == 0 &&
        sysctlbyname("kern.osversion", build, &build_size, nullptr, 0) == 0) {
      return std::string("Apple Accelerate, macOS ") + release + " (build " + build + ")";
    }
  }
#endif
#if defined(EIGEN_BENCH_REFERENCE_VERSION_FALLBACK)
  {
    const std::string fallback = EIGEN_BENCH_REFERENCE_VERSION_FALLBACK;
    if (!fallback.empty()) return fallback;
  }
#endif
  return "unknown";
}

// Everything run.py records about the build, published into the Google
// Benchmark JSON context. MUST run before benchmark::Initialize().
inline void publishArmContext() {
  using benchmark::AddCustomContext;
#define EIGEN_BENCH_CONTEXT_(key, macro) AddCustomContext("eigen_bench." key, macro)
#if defined(EIGEN_BENCH_COMPILER_ID)
  EIGEN_BENCH_CONTEXT_("compiler_id", EIGEN_BENCH_COMPILER_ID);
#endif
#if defined(EIGEN_BENCH_COMPILER_VERSION)
  EIGEN_BENCH_CONTEXT_("compiler_version", EIGEN_BENCH_COMPILER_VERSION);
#endif
#if defined(EIGEN_BENCH_CXX_STANDARD)
  EIGEN_BENCH_CONTEXT_("cxx_standard", EIGEN_BENCH_CXX_STANDARD);
#endif
#if defined(EIGEN_BENCH_CXX_FLAGS)
  EIGEN_BENCH_CONTEXT_("cxx_flags", EIGEN_BENCH_CXX_FLAGS);
#endif
#if defined(EIGEN_BENCH_ISA_TARGET)
  EIGEN_BENCH_CONTEXT_("isa_target", EIGEN_BENCH_ISA_TARGET);
#endif
#if defined(EIGEN_BENCH_EIGEN_COMMIT)
  EIGEN_BENCH_CONTEXT_("eigen_commit", EIGEN_BENCH_EIGEN_COMMIT);
#endif
#if defined(EIGEN_BENCH_REFERENCE_LIBRARY_NAME)
  EIGEN_BENCH_CONTEXT_("reference_library_name", EIGEN_BENCH_REFERENCE_LIBRARY_NAME);
#endif
#if defined(EIGEN_BENCH_REFERENCE_PATH)
  EIGEN_BENCH_CONTEXT_("reference_library_path", EIGEN_BENCH_REFERENCE_PATH);
#endif
#undef EIGEN_BENCH_CONTEXT_
  AddCustomContext("eigen_bench.reference_arm", referenceArmKey());
  AddCustomContext("eigen_bench.reference_library_version", referenceLibraryVersion());
  AddCustomContext("eigen_bench.eigen_version", EIGEN_VERSION_STRING);
}

}  // namespace eigen_bench

// Defining main here is safe alongside the benchmark_main archive that
// eigen_add_benchmark links: that archive member is only extracted while `main`
// is still undefined. A reference result that disagrees with Eigen's is reported
// through SkipWithError, which run.py records per cell.
#define EIGEN_BENCH_COMPARISON_MAIN()                                   \
  int main(int argc, char** argv) {                                     \
    ::eigen_bench::publishArmContext();                                 \
    if (::eigen_bench::listCellFlops(argc, argv)) return 0;             \
    ::benchmark::Initialize(&argc, argv);                               \
    if (::benchmark::ReportUnrecognizedArguments(argc, argv)) return 1; \
    ::benchmark::RunSpecifiedBenchmarks();                              \
    ::benchmark::Shutdown();                                            \
    return 0;                                                           \
  }                                                                     \
  static_assert(true, "")

#endif  // EIGEN_BENCHMARKS_COMPARISON_BENCH_COMPARE_H
