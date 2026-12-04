# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

# Console filter for the MSVC build output.
#
# One failing translation unit prints about 50 KB, three quarters of it template
# context: "note:" lines and "with [ ... ]" blocks.  A header error therefore
# fills the runner's 4 MiB job log after some 80 failures, and GitLab drops
# everything after that.  Invoke-FilteredBuild writes every line to a log file
# and passes to the console the lines that are not template context, each cut
# to $build_log_max_line characters, until $build_log_console_budget bytes are
# used.  The counters are shared by all calls in one job.

$script:build_log_console_budget = 3MB
$script:build_log_max_line = 400
$script:build_log_console_bytes = 0
$script:build_log_omitted_lines = 0
$script:build_log_failed_steps = 0
$script:build_log_budget_spent = $false
$script:build_log_in_with_block = $false
# Set when the compiler or linker reported that it ran out of memory, or crashed,
# which under memory pressure is the usual cause: C1001 internal compiler error,
# C1002 and C1060 out of heap space, C1076 internal heap limit reached, C3859
# virtual memory for the PCH, LNK1102 out of memory.
$script:build_log_resource_error = $false
$script:build_log_resource_pattern =
  'fatal error (C1001|C1002|C1060|C1076|C3859|LNK1102)\b|out of memory|not enough (memory|space|storage)'

function Select-BuildLogLine {
  param([string]$Text)

  if ($Text -match $script:build_log_resource_pattern) { $script:build_log_resource_error = $true }
  if ($Text.StartsWith('FAILED: ')) { $script:build_log_failed_steps++ }

  # "with" or "and" alone on an indented line opens a block of template
  # arguments that ends at the next indented "]".  An unindented line also ends
  # it, so a block cut short cannot swallow the rest of the build.
  if ($script:build_log_in_with_block) {
    if ($Text -match '^\s') {
      if ($Text -match '^\s+\]\s*$') { $script:build_log_in_with_block = $false }
      $script:build_log_omitted_lines++
      return
    }
    $script:build_log_in_with_block = $false
  }
  if ($Text -match '^\s+(with|and)\s*$') {
    $script:build_log_in_with_block = $true
    $script:build_log_omitted_lines++
    return
  }
  if ($Text -match ': note: ') {
    $script:build_log_omitted_lines++
    return
  }

  if ($Text.Length -gt $script:build_log_max_line) {
    $Text = $Text.Substring(0, $script:build_log_max_line) + ' [...]'
  }
  $bytes = $Text.Length + 1
  if (-not $script:build_log_budget_spent -and
      $script:build_log_console_bytes + $bytes -gt $script:build_log_console_budget) {
    $script:build_log_budget_spent = $true
    "Console budget of $($script:build_log_console_budget) bytes for build output is used up; " +
      "the remaining output is in the log file only."
  }
  if ($script:build_log_budget_spent) {
    $script:build_log_omitted_lines++
    return
  }
  $script:build_log_console_bytes += $bytes
  $Text
}

# Runs $Command, appends its complete output to $LogFile, which must be an
# absolute path, and writes the filtered output to the console.  $LASTEXITCODE
# is that of the native command $Command ran.
function Invoke-FilteredBuild {
  param([string]$LogFile, [scriptblock]$Command)

  # Lines a native command writes to stderr arrive through 2>&1 as error
  # records; they must not stop the script.
  $ErrorActionPreference = 'Continue'
  $script:build_log_in_with_block = $false
  $writer = New-Object System.IO.StreamWriter($LogFile, $true)
  try {
    & $Command 2>&1 | ForEach-Object {
      $text = "$_"
      $writer.WriteLine($text)
      Select-BuildLogLine $text
    }
  } finally {
    $writer.Dispose()
  }
}

function Write-BuildLogSummary {
  param([string]$LogFile)

  if ($script:build_log_omitted_lines -gt 0 -or $script:build_log_failed_steps -gt 0) {
    "Build steps failed: $($script:build_log_failed_steps).  Lines left out of this log: " +
      "$($script:build_log_omitted_lines).  The job artifact holds the complete output in $LogFile."
  }
}
