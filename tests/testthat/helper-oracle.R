# Oracle test infrastructure
#
# The shared harness that every dplyr-parity test builds on:
#
#   expect_same_as_dplyr(df, pipeline, ...)       - eager GPU vs dplyr-on-tibble
#   expect_same_as_dplyr_lazy(df, pipeline, ...)  - lazy GPU vs dplyr-on-tibble
#   expect_parquet_same_as_dplyr(df, pipeline)    - the same over parquet reads
#                                                   (helper-parity-F85.R)
#
# The idea: write ONE `pipeline` function (a plain function of one table
# argument, using dplyr verbs) and run it against a tibble (the "oracle") and
# against a tbl_gpu (eager or lazy). Both results are normalized and compared.
#
# Design decisions (documented here since they affect every parity test):
#
# 1. Exact types and NaN. testthat's expect_equal() is tolerant: integer and
#    double are one numeric type to it, and NaN equals NA. So after the tolerant
#    value comparison, `oracle_expect_exact()` compares, exactly,
#    (a) each column's type (`vctrs::vec_ptype_full()`: integer vs double,
#    factor levels, Date vs POSIXct, time zone, ...) and (b) the positions of
#    the NaNs in every double column. A failure names the column.
#    A test that legitimately needs a looser comparison says why, in a string:
#      `ignore_col_types = "<reason>"`  coerces the numeric family
#          (integer/double/logical) to double on both sides and skips (a);
#      `ignore_nan = "<reason>"`        skips (b).
#    Each takes FALSE (the default) or one non-empty string; TRUE is an error.
#    Unknown arguments are an error too, so a misspelled opt-out can't turn
#    into no check at all.
#
# 2. Row order: dplyr guarantees row order is preserved (filter/mutate/select)
#    or well-defined (arrange). Some GPU operations (group-by aggregation,
#    joins) do not guarantee a particular row order even though the current
#    implementation happens to produce one deterministically. Callers pass
#    `arrange_by = c("col1", "col2")` to sort both sides before comparing
#    when order is not part of the contract being tested.
#
# 3. Grouping metadata: `collect.tbl_gpu()` keeps the grouping, like
#    `dplyr::collect()` on a database backend (a grouped `tbl_gpu` collects to a
#    `grouped_df` with the same `.drop`). The oracle ungroups both sides before
#    comparing the data (`oracle_normalize()`), and compares the grouping
#    separately: we capture `dplyr::group_vars()` on the pipeline's return
#    value BEFORE collecting on both sides: the oracle's tibble/grouped-df
#    result, and the GPU's tbl_gpu result (via `group_vars.tbl_gpu()`, i.e.
#    `$groups`). `summarise()`'s `.groups=`
#    semantics (Phase 6, task 3: real `"drop_last"` default, `"keep"`,
#    `"drop"`, matching dplyr exactly -- see R/summarise.R's
#    `resolve_summarise_groups()`) are no longer a divergence, so oracle
#    pipelines exercising `summarise()`'s default grouping behavior can (and
#    should) omit `.groups=` entirely and let this group_vars() comparison
#    catch any regression -- see test-dplyr-summarise.R.

# =============================================================================
# Internal helpers
# =============================================================================

# Coerce numeric-family columns (integer/double/logical) to double, on both
# sides, so type mismatches (e.g. INT32 vs FLOAT64) don't fail the comparison
# when only *values* are under test.
# @keywords internal
oracle_coerce_numeric <- function(tbl) {
  # NB: is.numeric() is FALSE for logicals, so test both to match the
  # documented integer/double/logical contract.
  numeric_family <- function(x) is.numeric(x) || is.logical(x)
  dplyr::mutate(tbl, dplyr::across(dplyr::where(numeric_family), as.double))
}

# Normalize a pipeline result (tibble or data.frame) for comparison:
# drop grouping structure (compared separately) and coerce to a tibble.
# `ignore_col_types` is treated as on for anything but FALSE: this function does
# no reason check, so callers must come through a public helper's validation
# (oracle_check_reason()), or pass FALSE.
# @keywords internal
oracle_normalize <- function(x, arrange_by = NULL, ignore_col_types = FALSE) {
  tbl <- dplyr::ungroup(tibble::as_tibble(x))

  # callers pass FALSE or a reason string (already validated by the caller)
  if (!isFALSE(ignore_col_types)) {
    tbl <- oracle_coerce_numeric(tbl)
  }

  if (!is.null(arrange_by)) {
    tbl <- dplyr::arrange(tbl, dplyr::across(dplyr::all_of(arrange_by)))
  }

  tbl
}

# Get group_vars() of a pre-collect pipeline result, whether it's a
# tbl_gpu (use the package's own group_vars.tbl_gpu / $groups) or a
# tibble/grouped_df/data.frame (use dplyr::group_vars()).
# @keywords internal
oracle_group_vars <- function(x) {
  if (is_tbl_gpu(x)) {
    return(x$groups)
  }
  dplyr::group_vars(x)
}

# An opt-out is FALSE or one non-empty, non-NA string giving the reason.
# @keywords internal
oracle_check_reason <- function(x, arg, call = rlang::caller_env()) {
  if (isFALSE(x) || (is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x))) {
    return(invisible(x))
  }
  rlang::abort(
    sprintf(
      "`%s` must be FALSE or a single non-empty string giving the reason the test needs the looser comparison.",
      arg
    ),
    call = call
  )
}

# One type string per column, as a named list so a failure reads
# `actual$col` vs `expected$col`.
# @keywords internal
oracle_col_types <- function(tbl) {
  # the factor type string hashes the level bytes, so levels that differ only
  # in declared encoding (cuplyr uploads latin1 levels as UTF-8) would differ
  utf8_levels <- function(x) {
    if (is.factor(x)) levels(x) <- enc2utf8(levels(x))
    x
  }
  as.list(vapply(tbl, function(x) vctrs::vec_ptype_full(utf8_levels(x)), character(1)))
}

# Positions of the NaNs in every double column (integer64 excluded: its bits
# can read as NaN), recursing into data-frame columns; named by column path.
# @keywords internal
oracle_nan_positions <- function(tbl, prefix = "") {
  out <- list()
  for (nm in names(tbl)) {
    col <- tbl[[nm]]
    path <- paste0(prefix, nm)
    if (is.data.frame(col)) {
      out <- c(out, oracle_nan_positions(col, paste0(path, "$")))
    } else if (typeof(col) == "double" && !inherits(col, "integer64")) {
      out[[path]] <- which(is.nan(unclass(col)))
    }
  }
  out
}

# The exact half of the comparison, run after the tolerant expect_equal():
# column types and NaN positions. Shared by oracle_compare() and
# expect_parquet_same_as_dplyr(). Both tables are already normalized.
# @keywords internal
oracle_expect_exact <- function(got, want, ignore_col_types = FALSE,
                                ignore_nan = FALSE, info = NULL) {
  if (isFALSE(ignore_col_types)) {
    testthat::expect_identical(
      oracle_col_types(got), oracle_col_types(want),
      info = paste(c(info, "column types differ"), collapse = ": ")
    )
  }
  if (isFALSE(ignore_nan)) {
    # a column that is double on one side only is a type mismatch, reported
    # above (or excused), not a second NaN failure
    got_nan <- oracle_nan_positions(got)
    want_nan <- oracle_nan_positions(want)
    shared <- intersect(names(got_nan), names(want_nan))
    got_nan <- stats::setNames(got_nan[shared], shared)
    want_nan <- stats::setNames(want_nan[shared], shared)
    testthat::expect_identical(
      got_nan, want_nan,
      info = paste(c(info, "NaN positions differ"), collapse = ": ")
    )
  }
  invisible(NULL)
}

# Shared comparison body used by both expect_same_as_dplyr() and
# expect_same_as_dplyr_lazy(). `label` distinguishes error messages
# between the eager and lazy variants.
# @keywords internal
oracle_compare <- function(df, pipeline, arrange_by, ignore_col_types,
                           ignore_nan, label, info = NULL) {
  oracle_check_reason(ignore_col_types, "ignore_col_types", call = rlang::caller_env(2))
  oracle_check_reason(ignore_nan, "ignore_nan", call = rlang::caller_env(2))
  stopifnot(is.data.frame(df), is.function(pipeline))

  # the caller's `info` leads every expectation's message
  msg <- function(...) paste(c(info, sprintf(...)), collapse = " / ")

  # --- CPU oracle ---
  oracle_input <- dplyr::as_tibble(df)
  oracle_result <- pipeline(oracle_input)
  oracle_groups <- oracle_group_vars(oracle_result)

  # --- GPU side ---
  # the mode is explicit: the package default is lazy
  gpu_input <- tbl_gpu(df, lazy = identical(label, "lazy"))
  gpu_result <- pipeline(gpu_input)
  gpu_groups <- oracle_group_vars(gpu_result)

  testthat::expect_equal(
    gpu_groups, oracle_groups,
    info = msg("group_vars() mismatch between GPU (%s) and dplyr oracle result", label)
  )

  gpu_collected <- collect(gpu_result)

  oracle_tbl <- oracle_normalize(oracle_result, arrange_by, ignore_col_types)
  gpu_tbl <- oracle_normalize(gpu_collected, arrange_by, ignore_col_types)

  testthat::expect_equal(
    names(gpu_tbl), names(oracle_tbl),
    info = msg("column names mismatch between GPU (%s) and dplyr oracle", label)
  )

  testthat::expect_equal(
    gpu_tbl, oracle_tbl,
    info = msg("GPU (%s) result differs from dplyr oracle", label)
  )

  oracle_expect_exact(
    gpu_tbl, oracle_tbl, ignore_col_types, ignore_nan,
    info = msg("GPU (%s) vs dplyr oracle", label)
  )

  invisible(list(oracle = oracle_tbl, gpu = gpu_tbl))
}

# =============================================================================
# Public helpers
# =============================================================================

#' Compare an eager tbl_gpu pipeline against dplyr-on-tibble
#'
#' Runs `pipeline(dplyr::as_tibble(df))` as the CPU oracle and
#' `pipeline(tbl_gpu(df)) |> collect()` on GPU, then compares.
#'
#' @param df A plain data.frame.
#' @param pipeline A function taking one table argument (tibble or tbl_gpu)
#'   and returning a table (may be grouped/ungrouped; may be a tbl_gpu that
#'   has not yet been collected).
#' @param arrange_by Optional character vector of column names. When given,
#'   both the oracle and GPU results are arranged by these columns before
#'   comparing, for operations that don't guarantee row order (e.g. joins,
#'   group-by aggregation).
#' @param ignore_col_types Default `FALSE`: column types must match exactly.
#'   A single non-empty string giving the reason relaxes that: numeric-family
#'   columns (integer/double/logical) are coerced to double on both sides and
#'   the exact type check is skipped. `TRUE` is an error.
#' @param ignore_nan Default `FALSE`: NaN and NA must sit in the same places.
#'   A single non-empty string giving the reason skips that check.
#' @param info Optional text added to the message of every expectation.
#' @return Invisibly, a list with the normalized `oracle` and `gpu` tibbles.
expect_same_as_dplyr <- function(df, pipeline, ...,
                                  arrange_by = NULL,
                                  ignore_col_types = FALSE,
                                  ignore_nan = FALSE,
                                  info = NULL) {
  rlang::check_dots_empty()
  oracle_compare(df, pipeline, arrange_by, ignore_col_types, ignore_nan,
                 label = "eager", info = info)
}

#' Compare a lazy tbl_gpu pipeline against dplyr-on-tibble
#'
#' Same contract as [expect_same_as_dplyr()], but runs the GPU side through
#' `tbl_gpu(df, lazy = TRUE)`, verifying that the lazy execution path
#' (AST build -> optimizer -> lower_and_execute on `collect()`) also matches
#' the dplyr oracle.
#'
#' @inheritParams expect_same_as_dplyr
#' @return Invisibly, a list with the normalized `oracle` and `gpu` tibbles.
expect_same_as_dplyr_lazy <- function(df, pipeline, ...,
                                      arrange_by = NULL,
                                      ignore_col_types = FALSE,
                                      ignore_nan = FALSE,
                                      info = NULL) {
  rlang::check_dots_empty()
  oracle_compare(df, pipeline, arrange_by, ignore_col_types, ignore_nan,
                 label = "lazy", info = info)
}
