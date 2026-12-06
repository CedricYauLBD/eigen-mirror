# Cross-library comparison benchmarks

Eigen against a BLAS/LAPACK library, head to head: one Google Benchmark binary per operation, each
carrying an Eigen arm and a library arm that run the same operation on the same operands in the same
process. The library's result is validated against Eigen's before it is timed, both arms report the
same nominal flop count (`benchmarks/bench_common.h`), and ratios are formed within one run. The
pages under <https://libeigen.gitlab.io/benchmarks/> are drawn from the result files this directory
produces.

Operations, one `bench_<op>_compare.cpp` each, keyed by the BLAS/LAPACK routine they compare against:
AXPY, DOT and NRM2 (level 1), GEMV, SYMV, TRMV and TRSV (level 2), GEMM, TRSM, TRMM, SYMM and SYRK
(level 3), POTRF, POTRS, PSTRF (against Eigen's LDLT, which pivots on the same diagonal), SYTRF
(against BunchKaufman), GETRF, GETRS, GEQRF, GEQP3, GELS, SYEV, GESDD and GEEV (LAPACK; eigenvectors
and the thin singular vectors included). A complex SYMV, SYMM, SYRK, SYTRF or SYEV is the Hermitian
`?hemv`, `?hemm`, `?herk`, `?hetrf` or `?heev`. POTRS and GETRS time the solve alone, from a
factorization made outside the timed region. DOT is real-only: the Fortran convention for returning
a complex function value differs between library builds. NRM2 is `stableNorm()`, which like `?nrm2`
does not overflow in the sum of squares; NORM is `norm()`, which can, against the same `?nrm2`.
Benchmark names are `OP/arm/scalar/dim:value/...`, for example `GEMM/openblas/f64/m:256/n:256/k:256`.

## Producing the data for a new machine

1. **Install the libraries** to compare against. Google Benchmark 1.8 or newer must be findable by
   CMake; with an older one the comparison benchmarks are skipped at configure time.

2. **Write a machine profile**, `machines/<id>.toml`, copying the closest existing one. The minimum:

   ```toml
   id = "zen5-ai-max-395"                # equals the file name
   display_name = "AMD Ryzen AI MAX+ 395 (16C/32T, Zen 5), WSL2"
   cpu_model = "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S"   # /proc/cpuinfo verbatim; probed if absent
   max_load_avg = 1.0                    # run.py refuses to measure above this without --allow-noisy
   default_isa = "x86-64-avx512"

   [pinning]
   cpu_list = "0,2,4,6"                  # taskset list, one logical CPU per physical core; omit on macOS

   [isa."x86-64-avx512"]
   flags = ["-mavx512dq", "-mfma"]       # becomes CMAKE_CXX_FLAGS; the key is recorded as the ISA target

   [arms.openblas]
   cmake_options = ["-DEIGEN_BENCH_REFERENCE=openblas"]
   thread_env = { OPENBLAS_NUM_THREADS = "{threads}" }
   ```

   `EIGEN_BENCH_REFERENCE` names a row of `vendors.cmake` (`openblas`, `mkl`, `aocl`,
   `blis`, `armpl`, `nvpl`, `accelerate`, `netlib`). Where CMake's FindBLAS cannot find
   the library, name it: `-DBLAS_LIBRARIES=<path>`, `-DLAPACK_LIBRARIES=<path>[;<path>...]`, and
   `-DCMAKE_LIBRARY_PATH=<dir>` for an install layout no default prefix covers. A library with no
   version query (netlib) gets `-DEIGEN_BENCH_REFERENCE_VERSION="..."`; Accelerate, which has none
   either, is recorded by the macOS release and build the binary runs on. The existing profiles carry
   the exact lines each library needed on its host. The `accelerate` arm binds to Apple's
   current interface, the `$NEWLAPACK` symbols, rather than the deprecated unsuffixed one, whose `sdot_`
   returns `double`.

3. **Run**, one arm at a time, on an otherwise idle machine:

   ```bash
   cd benchmarks/comparison
   python3 run.py --machine <id> --arms openblas --scalars f32,f64 \
       --exclude '/[mnk]:(6144|8192|12288|16384)(/|$)'
   ```

   Each invocation configures and builds `benchmarks/` into `build-comparison/<isa>__<arm>`, runs every
   `bench_*_compare` binary with every library's thread count set to `--threads` (default 1), and
   writes `results/<id>/<eigen-commit>/<id>-<isa>-<arm>-<commit>-<time>.json`. `--ops`, `--scalars`,
   `--filter` and `--exclude` narrow a run; `--isa` selects other `[isa.*]` targets from the profile;
   `--repetitions` (10) and `--min-time` (0.2s) go to Google Benchmark; cells above
   `--large-cell-flops` (10^10) run `--large-cell-repetitions` (3), since one call there is already a
   long average. The script refuses a worktree with modified tracked files and a loaded machine, so
   that every file records the commit it measured and conditions it was measured under; `--note` adds
   free text to the record. The largest sizes in the grids take minutes per repetition, hence the
   `--exclude` above. A cell whose operands would exceed the memory budget is skipped and recorded as
   errored rather than run: `--memory-budget-gib`, else the profile's `memory_budget_gib`, else half of
   the physical memory; 0 disables the check. A binary that dies loses only its own cells, which the
   result lists under `run.failures`. `--no-build` reuses a tree only if it was configured from the
   current commit and for the requested ISA target.

4. **Make the page.** The website repository, <https://gitlab.com/libeigen/libeigen.gitlab.io>, has
   `scripts/benchmarks/plot_comparison.py`, which takes the result files and writes the charts, the
   per-shape tables and a ratio summary; a page is that plus a conditions block and observations,
   following the existing pages under `content/en/benchmarks/`. Commit the result files beside the
   charts so the page can be regenerated.

## What a result file holds

`machine` (id, CPU model, OS, kernel), `build` (ISA target, compiler and flags, Eigen commit and
version, whether the worktree was dirty), `arms` (Eigen, and the library with the version string it
reported at run time, the file it was linked from and where its LAPACK came from), `run` (times,
thread caps, pinning, memory budget, load before and after, failures, operations measured Eigen-only,
notes) and `measurements`: one entry per benchmark name with the shape, the per-repetition wall
times and the flop rates formed from them, in flops per second of wall time.

## Adding an operation

Copy one of the `bench_*_compare.cpp` files: declare the Fortran routine, write the Eigen and the
reference kernels, and run both through one driver, so that allocation, fill, validation, the timed
region and the counter cannot drift apart between the arms. Validate the reference result against
Eigen outside the timed loop and report the flop count through `eigen_bench::setFlopRate` with a
formula from `bench_common.h`. Register the grid with `REGISTER_COMPARISON_SCALARS`, composing it
from the `EIGEN_BENCH_SIZES_*` lists in `bench_compare.h` and naming the same flop formula, which
the binary prints for run.py under `--eigen_bench_list_flops`. The macro registers both arms of each
point adjacently so a ratio is never formed across minutes of drift. An Eigen decomposition that
works in place factorizes when it binds its destination, so keep the operand, the destination and
the kernel in `eigen_bench::reusedKernelCell` across Google Benchmark's entries into the body. A
source whose reference is a LAPACK routine carries the `// EIGEN_BENCH_REFERENCE_FAMILY: lapack`
marker, alone on its line, so it is built Eigen-only against a library with no LAPACK, or with a
LAPACK that CMake found but that is not the library's own. Draw operands from
`eigen_bench::OperandStream`, seeded by the grid point's dimensions, so both arms time the same
values. `ctest` runs one iteration of every cell whose dimensions are all tiny, which exercises the
validation.
