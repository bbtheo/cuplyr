# summarise(.by =) memory and speed against group_by() |> summarise(.groups = "drop"), and a
# cheap ungrouped row_number() (#50).
#
# The first-appearance position is a MIN over a row position inside the one groupby. At
# libcudf's hash-groupby peak that is at most three INT32 columns: the n-row position, the
# n-row sparse MIN intermediate and its k-row dense result. So
#   peak(.by) <= 1.2 x peak(group_by)          on the issue's pipelines
#   peak(.by) <= peak(group_by) + 12 bytes/row on any summary
# and an ungrouped bare row_number() allocates about its own INT32 column.
#
# Memory is measured with gpu_alloc_tracking(): exact counts of the bytes allocated while
# the call runs (`allocated_bytes`) and held at once (`peak_bytes`), without the resident
# input. They do not depend on other processes, so the bounds are tight.

mem50_n <- 2e6
mem50_slack <- 1024^2 # bytes, for the k-row results and cudf's small scratch

mem50_df <- function(n) {
  set.seed(5001)
  data.frame(
    k = sample.int(5000L, n, replace = TRUE),
    s = sprintf("g%02d", sample.int(20L, n, replace = TRUE)),
    x = runif(n),
    y = runif(n),
    su = sprintf("key-%09d", sample.int(n)),
    # n/2 string groups, short and long, and n/2 - 1000 pairs plus 2000 singletons
    s2 = sprintf("key-%09d", sample(rep(seq_len(n / 2), 2))),
    l2 = sprintf("customer-account-identifier-%012d", sample(rep(seq_len(n / 2), 2))),
    s2p = sprintf("key-%09d", sample(c(rep(seq_len(n / 2 - 1000), 2), n / 2 - 1000 + seq_len(2000)))),
    # narrow keys: all-unique INT32, and all-unique (INT32, small INT32) and
    # (INT32, logical) pairs
    iu = sample.int(n),
    ib = sample.int(3L, n, replace = TRUE),
    lb = sample(c(TRUE, FALSE), n, replace = TRUE),
    stringsAsFactors = FALSE
  )
}

# the issue's table: 8 columns (4 integer, 2 double, 2 character), z 5% NA
mem50_task_df <- function(n) {
  set.seed(20261114L)
  z <- sample.int(100L, n, replace = TRUE)
  z[stats::runif(n) < 0.05] <- NA_integer_
  data.frame(
    id = seq_len(n),
    g_low = sprintf("k%02d", sample.int(10L, n, replace = TRUE)),
    g_high = sample.int(max(1L, as.integer(n) %/% 100L), n, replace = TRUE),
    g_skew = sample.int(10000L, n, replace = TRUE, prob = 1 / seq_len(10000L)^1.1),
    x = stats::rnorm(n), y = stats::runif(n), z = z,
    s = sample(sprintf("s%04d", seq_len(1000L) * 7L), n, replace = TRUE),
    stringsAsFactors = FALSE
  )
}

mem50_measure <- function(gt, pipeline) {
  run <- function() {
    res <- pipeline(gt)
    if (identical(gt$exec_mode, "lazy")) res <- compute(res)
    gpu_sync()
    res
  }
  invisible(run()) # first-use state (module loading, cudf caches) is not counted
  gc(verbose = FALSE)
  gpu_gc(verbose = FALSE)
  tr <- gpu_alloc_tracking(run())
  list(peak = tr$peak_bytes, allocated = tr$allocated_bytes)
}

# One summary as group_by() |> summarise(.groups = "drop") and as summarise(.by =), each
# the call a user would write (`.by = k`, `.by = c(s, k)`).
mem50_forms <- function(keys, ...) {
  dots <- rlang::enexprs(...)
  keys <- rlang::syms(keys)
  by <- if (length(keys) == 1L) keys[[1L]] else rlang::call2("c", !!!keys)
  rlang::inject(list(
    gb = function(d) dplyr::group_by(d, !!!keys) |> dplyr::summarise(!!!dots, .groups = "drop"),
    by = function(d) dplyr::summarise(d, !!!dots, .by = !!by)
  ))
}

# The .by / group_by() time ratio of `forms` on `gt` is at most `bound`; a ratio up to
# `retry` is measured again.
mem50_expect_ratio <- function(gt, forms, bound, retry, label, samples = 7L, digits = 2L,
                               finish = compute) {
  fns <- lapply(forms, function(form) {
    force(form)
    function() {
      r <- finish(form(gt))
      gpu_sync()
      r
    }
  })
  attempts <- timing_retry(
    measure = function() {
      m <- timing_medians(fns, samples = samples)
      m[["by"]] / m[["gb"]]
    },
    ok = function(v) v <= bound,
    retry_if = function(v) v <= retry
  )
  expect_lte(
    attempts[[length(attempts)]], bound,
    label = sprintf("%s: .by / group_by time ratio (attempts: %s)", label,
                    paste(sprintf("%.*f", digits, unlist(attempts)), collapse = ", "))
  )
}

test_that("summarise(.by) on the issue's pipelines peaks within 1.2x of group_by()", {
  skip_if_no_gpu()
  testthat::skip_on_ci()
  skip_if_insufficient_gpu_memory(512 * 1024^2)

  df <- mem50_task_df(mem50_n)
  cases <- list(
    lowcard = mem50_forms("g_low", n = dplyr::n(), mean_x = mean(x), sum_y = sum(y)),
    highcard = mem50_forms("g_high", n = dplyr::n(), mean_x = mean(x)),
    skew = mem50_forms("g_skew", n = dplyr::n(), sum_x = sum(x)),
    across = mem50_forms("g_low", dplyr::across(c(x, y), list(mean = mean, sd = sd))),
    na = mem50_forms("g_low", mean_z = mean(z, na.rm = TRUE), n_na = sum(is.na(z)))
  )
  for (lazy in c(FALSE, TRUE)) {
    gt <- compute(tbl_gpu(df, lazy = lazy))
    for (nm in names(cases)) {
      gb <- mem50_measure(gt, cases[[nm]]$gb)
      by <- mem50_measure(gt, cases[[nm]]$by)
      expect_lte(
        by$peak, 1.2 * gb$peak + mem50_slack,
        label = sprintf("%s (%s) .by peak %.1f MiB (group_by peak %.1f MiB, ratio %.3f)",
                        nm, if (lazy) "lazy" else "eager", by$peak / 2^20, gb$peak / 2^20, by$peak / gb$peak)
      )
    }
    rm(gt)
  }
})

test_that("summarise(.by) peaks at most three INT32 columns above group_by()", {
  skip_if_no_gpu()
  testthat::skip_on_ci()
  skip_if_insufficient_gpu_memory(512 * 1024^2)

  n <- mem50_n
  df <- mem50_df(n)
  cases <- list(
    int_key = mem50_forms("k", m = mean(x), s = sum(y), n = dplyr::n()),
    string_key = mem50_forms("s", m = mean(x), n = dplyr::n()),
    two_keys = mem50_forms(c("s", "k"), s_y = sum(y)),
    # every row its own group: the reorder of the k-row result is the peak
    unique_strings = mem50_forms("su", s_x = sum(x)),
    half_strings = mem50_forms("s2", s_x = sum(x)),
    half_long_strings = mem50_forms("l2", s_x = sum(x)),
    half_plus_strings = mem50_forms("s2p", s_x = sum(x)),
    # a count over narrow keys keeps the groupby's own peak low
    unique_pairs_count = mem50_forms(c("iu", "ib"), n = dplyr::n()),
    unique_int_count = mem50_forms("iu", n = dplyr::n()),
    unique_logical_pairs_count = mem50_forms(c("iu", "lb"), n = dplyr::n())
  )
  for (lazy in c(FALSE, TRUE)) {
    gt <- compute(tbl_gpu(df, lazy = lazy))
    for (nm in names(cases)) {
      label <- sprintf("%s (%s)", nm, if (lazy) "lazy" else "eager")
      gb <- mem50_measure(gt, cases[[nm]]$gb)
      by <- mem50_measure(gt, cases[[nm]]$by)
      expect_lte(
        by$peak, gb$peak + 12 * n + mem50_slack,
        label = sprintf("%s .by peak %.1f MiB (group_by peak %.1f MiB, +%.2f B/row)",
                        label, by$peak / 2^20, gb$peak / 2^20, (by$peak - gb$peak) / n)
      )
    }
    rm(gt)
  }
})

test_that("an ungrouped row_number() allocates about one INT32 column", {
  skip_if_no_gpu()
  testthat::skip_on_ci()
  skip_if_insufficient_gpu_memory(512 * 1024^2)

  n <- mem50_n
  per_row <- 4 * n
  df <- data.frame(x = runif(n))
  for (lazy in c(FALSE, TRUE)) {
    gt <- compute(tbl_gpu(df, lazy = lazy))
    label <- if (lazy) "lazy" else "eager"
    m <- mem50_measure(gt, function(d) dplyr::mutate(d, r = dplyr::row_number()))
    expect_lte(m$peak, 1.25 * per_row + mem50_slack,
               label = sprintf("%s row_number() peak %.1f MiB", label, m$peak / 2^20))
    expect_lte(m$allocated, 1.5 * per_row + mem50_slack,
               label = sprintf("%s row_number() allocated %.1f MiB", label, m$allocated / 2^20))
    rm(gt)
  }
})

test_that("summarise(.by) costs about what group_by() |> summarise() costs", {
  skip_timing_under_check()
  skip_if_no_gpu()
  testthat::skip_on_ci()

  for (n in c(1e3, 1e6)) {
    set.seed(5002)
    df <- data.frame(
      id = sample.int(5000L, n, replace = TRUE),
      x = runif(n), y = runif(n),
      grp = sample(paste0("g", seq_len(20)), n, replace = TRUE),
      stringsAsFactors = FALSE
    )
    for (lazy in c(FALSE, TRUE)) {
      gt <- compute(tbl_gpu(df, lazy = lazy))
      mem50_expect_ratio(
        gt, mem50_forms("grp", m = mean(x), s = sum(y), n = dplyr::n()), bound = 1.3, retry = 1.6,
        label = sprintf("n=%g %s", n, if (lazy) "lazy" else "eager"), samples = 15L, finish = collect
      )
    }
  }
})

test_that("summarise(.by) on input sorted by the key costs no more than it used to", {
  skip_timing_under_check()
  skip_if_no_gpu()
  testthat::skip_on_ci()
  skip_if_insufficient_gpu_memory(1024^3)

  # every group starts where the previous one ends, so the first rows are the k
  # run starts: finding them must not cost several hash passes over the table
  n <- 1e7
  set.seed(5003)
  df <- data.frame(
    s = rep(sprintf("k%02d", 1:10), each = n / 10),
    k = rep(seq_len(1000L), each = n / 1000),
    x = runif(n), y = runif(n),
    stringsAsFactors = FALSE
  )
  for (lazy in c(FALSE, TRUE)) {
    gt <- compute(tbl_gpu(df, lazy = lazy))
    bound <- c(s = 1.6, k = 1.35)
    for (key in names(bound)) {
      mem50_expect_ratio(
        gt, mem50_forms(key, n = dplyr::n(), m = mean(x), sy = sum(y)), bound = bound[[key]], retry = 2,
        label = sprintf("sorted key %s (%s)", key, if (lazy) "lazy" else "eager"), samples = 9L
      )
    }
    rm(gt)
  }
})

test_that("summarise(.by) with high-cardinality string keys costs less than group_by()", {
  skip_timing_under_check()
  skip_if_no_gpu()
  testthat::skip_on_ci()
  skip_if_insufficient_gpu_memory(1024^3)

  # the group_by() form sorts its k-row result by the string keys, which dominates
  # its time at high cardinality; the first-appearance order needs no such sort
  n <- 4e6
  set.seed(5004)
  df <- data.frame(
    su = sprintf("key-%09d", sample.int(n)),
    s2 = sprintf("key-%09d", sample(rep(seq_len(n / 2), 2))),
    x = runif(n), y = runif(n),
    stringsAsFactors = FALSE
  )
  for (lazy in c(FALSE, TRUE)) {
    gt <- compute(tbl_gpu(df, lazy = lazy))
    for (key in c("su", "s2")) {
      mem50_expect_ratio(
        gt, mem50_forms(key, n = dplyr::n(), m = mean(x), sy = sum(y)), bound = 0.8, retry = 1,
        label = sprintf("high-cardinality key %s (%s)", key, if (lazy) "lazy" else "eager")
      )
    }
    rm(gt)
  }
})

test_that("summarise(.by) with shuffled keys is no slower than before #50", {
  skip_timing_under_check()
  skip_if_no_gpu()
  testthat::skip_on_ci()
  skip_if_insufficient_gpu_memory(1024^3)

  # `bound` is the ratio measured with a row_number() column in place of the MIN over
  # the row position (5% is added for timing noise). A first-appearance pass that hashes
  # every key a second time shows up as string keys over this bound.
  n <- 1e7
  specs <- list(
    i4 = list(make = function(n) sample.int(n / 4, n, replace = TRUE), bound = 1.42),
    iu = list(make = function(n) sample.int(n), bound = 1.19),
    d4 = list(make = function(n) sample.int(n / 4, n, replace = TRUE) / 7, bound = 0.88),
    s4 = list(make = function(n) sprintf("key-%08d", sample.int(n / 4, n, replace = TRUE)), bound = 0.25),
    L4 = list(make = function(n) sprintf("customer-account-identifier-%012d", sample.int(n / 4, n, replace = TRUE)),
              bound = 0.09)
  )
  for (key in names(specs)) {
    set.seed(5600 + match(key, names(specs)))
    df <- data.frame(k = specs[[key]]$make(n), x = runif(n), y = runif(n), stringsAsFactors = FALSE)
    gt <- tbl_gpu(df, lazy = FALSE)
    rm(df)
    invisible(gc())
    bound <- 1.05 * specs[[key]]$bound
    mem50_expect_ratio(
      gt, mem50_forms("k", n = dplyr::n(), m = mean(x), sy = sum(y)), bound = bound, retry = 2 * bound,
      label = sprintf("shuffled key %s", key), digits = 3L
    )
    rm(gt)
    invisible(gc())
    gpu_gc(verbose = FALSE)
  }
})
