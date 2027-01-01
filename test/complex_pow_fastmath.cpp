// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// The error-free transformations and the selection of the scalar lanes must survive the compiler's fast-math flags.
#include "complex_pow.cpp"  // NOLINT(bugprone-suspicious-include)
