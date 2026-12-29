# Rolling-window functions.
#
# Inside mutate()/filter(), roll_mean()/roll_sum()/roll_min()/roll_max()/roll_sd() run on
# the GPU like any other window function (R/ir.R's ir_parse_roll_call() and
# ir_parse_froll_call()). The R versions below serve plain vectors and are the reference the
# GPU results are tested against. roll_median() has no libcudf aggregation: it always runs
# here, on the CPU route included, so it must be an exported function.

#' Rolling-window aggregates
#'
#' Compute a right-aligned rolling (moving) aggregate over a numeric
#' vector: `n`-wide windows ending at (and including) each element. The
#' leading `n - 1` elements have no complete window and are always `NA`.
#' The windows and the `NA` rules are those of `data.table::frollmean()`/
#' `frollsum()`/etc. with their own `align = "right"` default (see `Details`;
#' "Result types" lists where the results differ).
#'
#' @details
#' `na.rm = FALSE` (the default): any window containing at least one `NA`
#'   produces `NA` for that position ("NA poisoning").
#' `na.rm = TRUE`: a window is only ever `NA` because it doesn't yet have
#'   `n` physical elements available (the leading `n - 1` positions,
#'   always). Once a window has `n` elements, `NA`s within it are dropped
#'   before computing (an all-`NA` window still yields `NA`, but see "Result
#'   types" for `frollmin()`/`frollmax()`). This is what
#'   `data.table::frollmean(x, n, na.rm = TRUE)` does: the leading
#'   incomplete positions stay `NA` even with `na.rm = TRUE`.
#'
#' Inside `mutate()`/`filter()` on a `tbl_gpu`, `roll_mean()`/`roll_sum()`/
#' `roll_min()`/`roll_max()`/`roll_sd()` (not `roll_median()`, see below)
#' run on the GPU, and per group on a grouped table; on an integer or double
#' column they take time that does not depend on the window width. Called on
#' an ordinary R vector, these functions run in R and give the same values,
#' except that `roll_sum()` and `roll_mean()` of values near the double limit
#' (about 1e308) can overflow to `Inf` on the GPU where R's long double
#' arithmetic gives a finite result.
#' The GPU library has no rolling median, so a `mutate()` or `filter()` with
#' `roll_median()` runs in dplyr on the CPU (see "Median engines").
#' `data.table::frollmean(x, n)` (and its siblings `frollsum()`,
#' `frollmin()`, `frollmax()` and `frollsd()`) run on the GPU inside
#' `mutate()`/`filter()` too, as long as `align`, `fill`, `adaptive`,
#' `partial` and `give.names` keep their defaults (`"right"`, `NA`, `FALSE`,
#' `FALSE`, `FALSE`); any other value runs in dplyr on the CPU.
#'
#' **Result types.** `roll_min()` and `roll_max()` return the type of `x`:
#' integer, logical, double, `Date`, `POSIXct` (with the same time zone; one
#' without a `tzone` attribute gets `""`, the local zone) and `bit64::integer64`
#' (exact), on a vector, in dplyr on a data frame, on the GPU and in a
#' `mutate()` that runs on the CPU. A leading incomplete window, an all-`NA`
#' window, `n` longer than `x` and a zero-length `x` give a typed `NA` or an
#' empty vector of that type; `NaN` reads as missing. Any other input (a factor,
#' say) gives a double, and a logical of any class a plain logical.
#' `roll_mean()`, `roll_sum()`, `roll_sd()` and `roll_median()` always return a
#' double. data.table's `frollmin()` and `frollmax()` return a double for every
#' non-empty input, and so do they on the GPU (a `Date` or `POSIXct` is then a
#' day or second count; those run on the CPU). With `na.rm = TRUE` they give
#' `Inf` (`frollmin()`) or `-Inf` (`frollmax()`) for a complete window of
#' nothing but `NA` or `NaN`, on the GPU as in data.table (the leading `n - 1`
#' rows of each group stay `NA`), where `roll_min()`/`roll_max()` give `NA`.
#' Two differences remain between `frollmin()`/`frollmax()` on the GPU and
#' data.table. Without `na.rm`, the GPU reads `NaN` as missing (`NA`), where
#' data.table keeps `NaN` in the windows around it. And on zero rows the GPU
#' gives a double, where data.table returns its zero-length input unchanged
#' (an `integer(0)` for an integer column, say).
#'
#' **Median engines.** By default `roll_median()` uses a built-in exact
#' engine that returns exactly `stats::median()` of each window converted to
#' double (so integer and logical input give double, as `median()` of the
#' window cast to double would): the same NA/`na.rm` handling, `NaN` treated
#' as missing, `Inf`, and grouped windows. It runs in O(n log n) whatever the
#' width (roughly 0.2 s per 1e6 rows). `options(cuplyr.roll_median = "frollmedian")`
#' (or the environment variable `CUPLYR_ROLL_MEDIAN`; the option wins) opts
#' in to `data.table::frollmedian()`, which needs data.table >= 1.18.4
#' (Suggests). Its result equals `data.table::frollmedian(x, n, na.rm = na.rm)`
#' with `NaN` treated as `NA` first, except that every position where
#' data.table returns `Inf` or `-Inf` takes the exact engine's value (so a
#' midpoint of two finite values that overflows comes out finite, as in
#' `stats::median()`). Everywhere else it can differ from `stats::median()`
#' by one rounding step (1 ulp) on windows with an even number of non-missing
#' values. It is faster on wide windows without `NA`s, but slower than the
#' default with `NA`s and `na.rm = TRUE` on wide windows (about 4x slower at
#' width 1001 with 1% `NA`) and on thousands of small groups (several times
#' slower). If it is requested but data.table is missing or too
#' old, the exact engine is used and a message says so once per session. Any
#' other value of the option warns once (class `cuplyr_warning_invalid_option`)
#' and the exact engine is used; see [cuplyr-options]. `data.table::frollmedian()` written
#' inside `mutate()` keeps data.table's own result.
#'
#' The GPU computes these windows in one of two ways: with scans, whose time
#' does not depend on the window width, or with a direct rolling kernel,
#' which is faster on narrow windows (and also used for `roll_min()` and
#' `roll_max()` of dates, date-times and logicals). The internal option
#' `cuplyr.roll_path` (else the environment variable `CUPLYR_ROLL_PATH`), one
#' of `"auto"` (the default), `"scans"` or `"cudf"`, forces one of them. It
#' exists for tests and benchmarks and changes speed, not results.
#'
#' @section Clash with RcppRoll:
#' The RcppRoll package also exports `roll_mean()`, `roll_sum()`, `roll_min()`,
#' `roll_max()`, `roll_sd()` and `roll_median()`, and the two do not agree.
#' Going by RcppRoll's documentation, its defaults are `align = "center"` and
#' `fill = numeric(0)`: the result is `n - 1` values shorter than `x`, and
#' `align` only takes effect once `fill` is given. These functions are
#' right-aligned and return `length(x)` values, the first `n - 1` of them `NA`.
#' On a plain vector the package attached last wins.
#'
#' Inside `mutate()` or `filter()` on a `tbl_gpu`, when another `roll_mean()`
#' (say RcppRoll's) is in front of cuplyr's, cuplyr notices and runs that
#' function in dplyr on the CPU, and the GPU path is lost without a word
#' unless `options(cuplyr.fallback = "warn")`. Going by RcppRoll's
#' documentation, with its default `fill` the result has `n - 1` values fewer
#' than the table (or group), so `mutate()` stops with dplyr's size error until
#' `fill` is given; a window as wide as the table (or group) gives one value,
#' which `mutate()` recycles to every row without a word. Write
#' `cuplyr::roll_mean()` (and so on) to be sure which one runs.
#'
#' @param x A logical, numeric, `Date`, `POSIXct` or `bit64::integer64` vector.
#' @param n A single positive whole number: the window width.
#' @param na.rm Logical scalar, default `FALSE`. See Details.
#' @return A vector the same length as `x`: of the type of `x` for `roll_min()`
#'   and `roll_max()`, a double for the others. See "Result types".
#' @name roll
#' @examplesIf has_gpu()
#' library(dplyr)
#' prices <- tbl_gpu(data.frame(day = 1:6, price = c(10, 12, 11, 15, 14, 16)))
#'
#' # three-day windows; the first two rows have no complete window, so NA
#' prices |>
#'   mutate(avg3 = roll_mean(price, 3), sum3 = roll_sum(price, 3)) |>
#'   collect()
#'
#' # the cuplyr:: prefix picks these functions over RcppRoll's
#' prices |>
#'   mutate(max3 = cuplyr::roll_max(price, 3)) |>
#'   collect()
#'
#' # on an ordinary vector they run in R
#' roll_mean(c(1, 2, 3, NA, 5), 2, na.rm = TRUE)
NULL

#' @rdname roll
#' @export
roll_mean <- function(x, n, na.rm = FALSE) {
  roll_apply_generic(x, n, base::mean, na.rm)
}

#' @rdname roll
#' @export
roll_sum <- function(x, n, na.rm = FALSE) {
  roll_apply_generic(x, n, base::sum, na.rm)
}

#' @rdname roll
#' @export
roll_min <- function(x, n, na.rm = FALSE) {
  roll_extreme(x, n, base::min, na.rm)
}

#' @rdname roll
#' @export
roll_max <- function(x, n, na.rm = FALSE) {
  roll_extreme(x, n, base::max, na.rm)
}

#' @rdname roll
#' @export
roll_sd <- function(x, n, na.rm = FALSE) {
  roll_apply_generic(x, n, stats::sd, na.rm)
}

#' @rdname roll
#' @export
roll_median <- function(x, n, na.rm = FALSE) {
  roll_check_n(n)
  n <- as.integer(n)
  nx <- length(x)
  engine <- roll_median_engine() # an invalid option warns even on short input
  if (nx == 0 || n > nx) {
    return(rep(NA_real_, nx))
  }
  # base R's rule, as in roll_apply_generic()'s `if (na.rm)`: 1 and "TRUE"
  # are TRUE; NA and a vector of length != 1 are errors. Both engines then
  # get a strict flag, so neither silently reads a non-flag as FALSE.
  na.rm <- if (na.rm) TRUE else FALSE
  if (identical(engine, "frollmedian")) {
    if (roll_has_frollmedian()) {
      return(roll_median_dt(x, n, na.rm))
    }
    roll_median_note_exact()
  }
  roll_median_sorted(x, n, na.rm)
}

# Which engine roll_median() uses, read per call: "exact" (the default) or "frollmedian"; an
# invalid value warns once and means "exact" (registry: R/options.R).
roll_median_engine <- function() {
  # Read once per group, so the valid and unset paths cost what a bare getOption() does;
  # anything else goes to the registry.
  opt <- getOption("cuplyr.roll_median")
  if (is.null(opt)) {
    opt <- Sys.getenv("CUPLYR_ROLL_MEDIAN", "")
    if (identical(opt, "")) {
      return("exact")
    }
  }
  if (is.character(opt) && length(opt) == 1L && opt %in% cuplyr_roll_medians) {
    return(opt)
  }
  cuplyr_opt("roll_median")
}

# Per-session state of the opt-in engine: `noted` is the one-time message flag, `has_dt` the
# data.table check. Fields of an environment so tests can reset them.
roll_median_state <- new.env(parent = emptyenv())

roll_median_note_exact <- function() {
  if (isTRUE(roll_median_state$noted)) {
    return(invisible())
  }
  roll_median_state$noted <- TRUE
  rlang::inform(
    paste0("The \"frollmedian\" engine (option `cuplyr.roll_median` or ",
           "environment variable CUPLYR_ROLL_MEDIAN) needs data.table >= 1.18.4, ",
           "which is not available; roll_median() uses the exact engine instead."),
    class = "cuplyr_message_roll_median_exact")
}

# The internal switch forcing gpu_window()'s rolling path (see ?roll), read when a plan is
# lowered.
roll_path_option <- function() {
  # The same fast path as roll_median_engine().
  opt <- getOption("cuplyr.roll_path")
  if (is.null(opt)) {
    opt <- Sys.getenv("CUPLYR_ROLL_PATH", "")
    if (identical(opt, "")) {
      return("auto")
    }
  }
  if (is.character(opt) && length(opt) == 1L && opt %in% cuplyr_roll_paths) {
    return(opt)
  }
  cuplyr_opt("roll_path")
}

# Can data.table serve the "frollmedian" engine? 1.18.4 is the release its output was checked
# against. Cached per session: packageVersion() costs ~0.1 ms, which adds up over thousands
# of groups. A data.table installed mid-session is not seen until a restart, by design.
# A function so tests can mock it.
roll_has_frollmedian <- function() {
  if (is.null(roll_median_state$has_dt)) {
    roll_median_state$has_dt <- requireNamespace("data.table", quietly = TRUE) &&
      utils::packageVersion("data.table") >= "1.18.4"
  }
  roll_median_state$has_dt
}

# data.table::frollmedian(), with NaN nulled first (a NaN is missing). It matches
# roll_apply_generic(x, n, stats::median, na.rm) except (a) by one rounding step on windows
# with an even number of non-missing values, since data.table averages the two middle values
# in double and R's mean() in long double, and (b) where that midpoint overflows
# ((1e308 + 1.5e308) / 2 = Inf). Every (b) position comes back +-Inf, so all +-Inf positions
# take the exact engine's value; where the true median is infinite that is the same +-Inf.
roll_median_dt <- function(x, n, na.rm) {
  x <- as.double(x)
  x[is.nan(x)] <- NA_real_
  out <- data.table::frollmedian(x, n, na.rm = na.rm)
  bad <- which(is.infinite(out))
  if (length(bad) > 0) {
    out[bad] <- roll_median_sorted(x, n, na.rm)[bad]
  }
  out
}

# The exact engine: O(n log n) setup, O(log n) per row. Same values as
# roll_apply_generic(x, n, stats::median, na.rm). `na.rm` must be a strict TRUE/FALSE (Rcpp
# would read NA as true).
roll_median_sorted <- function(x, n, na.rm = FALSE) {
  if (!isTRUE(na.rm) && !isFALSE(na.rm)) {
    stop("roll_median_sorted(): `na.rm` must be TRUE or FALSE.", call. = FALSE)
  }
  roll_check_n(n)
  n <- as.integer(n)
  nx <- length(x)
  if (nx == 0 || n > nx) {
    return(rep(NA_real_, nx))
  }
  roll_median_cpp(as.double(x), n, na.rm)
}

roll_check_n <- function(n) {
  if (!is.numeric(n) || length(n) != 1 || is.na(n) || n != trunc(n) || n < 1) {
    stop("`n` must be a single positive whole number.", call. = FALSE)
  }
  invisible(n)
}

# roll_min()/roll_max(): the input's type back (integer, logical, double, Date, POSIXct with
# its tzone, integer64), the values those of roll_apply_generic(). An integer64 selects its
# elements, as a double would lose its low bits. Any other class gives a double. A POSIXct
# without a tzone attribute gets "" (the local zone), as the GPU does and as dplyr's grouped
# roll_max() does.
roll_extreme <- function(x, n, stat_fn, na.rm = FALSE) {
  if (inherits(x, "integer64")) {
    return(roll_extreme_int64(x, n, stat_fn, na.rm))
  }
  out <- roll_apply_generic(x, n, stat_fn, na.rm)
  if (is.logical(x)) {
    as.logical(out)
  } else if (is.integer(x) && !is.object(x)) {
    as.integer(out)
  } else if (inherits(x, "Date")) {
    attributes(out) <- attributes(x)["class"]
    out
  } else if (inherits(x, "POSIXct")) {
    attributes(out) <- list(class = attr(x, "class"), tzone = attr(x, "tzone") %||% "")
    out
  } else {
    out
  }
}

# The extreme of an integer64 window is one of its elements. The values are mapped to their
# ranks among the distinct values (bit64's own sort/unique/match: base match() compares the
# bits as doubles, and a negative int64 can have a NaN bit pattern), the windows run on those
# integer codes, and the result is gathered once. A per-row `out[i] <- ` would copy the whole
# vector in bit64's `[<-` every time.
roll_extreme_int64 <- function(x, n, stat_fn, na.rm) {
  roll_check_n(n)
  nx <- length(x)
  out <- rep(bit64::NA_integer64_, nx)
  if (nx == 0 || n > nx) {
    return(out)
  }
  distinct <- sort(unique(x[!is.na(x)]))
  hit <- roll_apply_generic(bit64::match(x, distinct), n, stat_fn, na.rm)
  at <- which(!is.na(hit))
  out[at] <- distinct[hit[at]]
  out
}

# The plain R engine of roll_mean/sum/min/max/sd, O(n * width). `stat_fn` takes a numeric
# vector and returns one number.
roll_apply_generic <- function(x, n, stat_fn, na.rm = FALSE) {
  roll_check_n(n)
  n <- as.integer(n)
  nx <- length(x)
  out <- rep(NA_real_, nx)
  if (nx == 0 || n > nx) {
    return(out)
  }

  x <- as.double(x)
  # (a row of embed() holds its window in reverse; no stat_fn depends on the order)
  m <- stats::embed(x, n)
  for (i in seq_len(nrow(m))) {
    w <- m[i, ]
    if (na.rm) {
      w <- w[!is.na(w)]
      if (length(w) == 0) {
        next
      }
    } else if (anyNA(w)) {
      next
    }
    out[i + n - 1L] <- stat_fn(w)
  }
  out
}
