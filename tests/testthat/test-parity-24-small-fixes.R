# Small dplyr edges: empty mutate(), if_any()/if_all() with a NULL body, the vctrs
# "unspecified" marker, get() of a name that is not a column, Date/POSIXct constants
# the GPU can't hold exactly, and bind_cols() name edges.
#
# - A Date/POSIXct vector constant is kept exactly by dplyr (+-Inf, a fractional day,
#   a date beyond the GPU's range). The GPU stores such a column with NA (or floored)
#   and warns once per mutate()/transmute() call, in lazy mode when the call is made.
#   Later expressions must still give dplyr's values.
# - as.POSIXct() of a Date never overflows in R. A GPU POSIXct holds int64
#   microseconds, i.e. dates within +-106751991 days: a Date beyond that gives NA with
#   `cuplyr_warning_timestamp_out_of_range`, never a wrapped value.
# - bind_cols() is vctrs::vec_cbind() then dplyr_reconstruct(out, first): a grouped
#   first input gives a grouped result and fails on blank names before any data is
#   touched; a blank-named factor keeps its levels.

bind_dplyr("if_any", "if_all", "if_else", "lag")

p24_modes <- c(eager = FALSE, lazy = TRUE)

p24_err <- function(expr) {
  e <- tryCatch(
    {
      r <- expr
      if (is_tbl_gpu(r)) collect(r)
      NULL
    },
    error = identity
  )
  if (is.null(e)) {
    return("no error")
  }
  list(class = class(e), parent = class(e$parent))
}

# Every pipeline fails with dplyr's condition classes, also on zero rows.
p24_expect_same_error <- function(df, pipes) {
  for (nm in names(pipes)) {
    for (data in list(rows = df, zero = df[0, ])) {
      want <- p24_err(pipes[[nm]](data))
      expect_false(identical(want, "no error"), info = nm)
      for (lz in p24_modes) {
        got <- p24_err(pipes[[nm]](tbl_gpu(data, lazy = lz)))
        expect_identical(got, want, info = paste(nm, nrow(data), "rows, lazy =", lz))
      }
    }
  }
}

# Every pipeline gives dplyr's values and column prototypes.
p24_expect_same_ptypes <- function(df, pipes) {
  abbr <- function(t) vapply(t, vctrs::vec_ptype_abbr, "")
  for (nm in names(pipes)) {
    want <- pipes[[nm]](df)
    for (lz in p24_modes) {
      got <- collect(pipes[[nm]](tbl_gpu(df, lazy = lz)))
      expect_identical(abbr(got), abbr(want), info = paste(nm, "lazy =", lz))
      expect_equal(tibble::as_tibble(dplyr::ungroup(got)), tibble::as_tibble(dplyr::ungroup(want)),
                   info = paste(nm, "lazy =", lz))
    }
  }
}

# Run `expr`, muffling the timestamp warnings it gives; their messages.
p24_count_ts <- function(expr) {
  msgs <- character()
  handler <- function(w) {
    msgs <<- c(msgs, conditionMessage(w))
    invokeRestart("muffleWarning")
  }
  withCallingHandlers(
    expr,
    cuplyr_warning_timestamp_unrepresentable = handler,
    cuplyr_warning_fractional_date = handler
  )
  msgs
}

# --- empty mutate(), if_any()/if_all() with a NULL body ---

test_that("mutate(.keep = 'none') with no expressions matches dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2, 3), g = c(1L, 1L, 2L))
  expect_dplyr_both(df, function(t) mutate(t, .keep = "none"))
  expect_dplyr_both(df, function(t) mutate(t, , .keep = "none"))
  expect_dplyr_both(df, function(t) mutate(group_by(t, g), .keep = "none"))
  expect_dplyr_both(df, function(t) mutate(t, .by = g, .keep = "none"))
  expect_dplyr_both(df, function(t) mutate(rowwise(t, g), .keep = "none"))
  expect_dplyr_both(df, function(t) transmute(t))
  expect_dplyr_both(df, function(t) transmute(group_by(t, g)))
  for (lz in p24_modes) {
    res <- collect(mutate(tbl_gpu(df, lazy = lz), .keep = "none"))
    expect_identical(dim(res), c(3L, 0L))
  }
})

test_that("if_any()/if_all() with a NULL body over two columns is dplyr's error", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2, 3), y2 = c(1, 5, 2))
  cfg <- list(trh = NULL)
  pipes <- list(
    mut_any_var = function(t) mutate(t, z = if_any(c(x, y2), ~ cfg$trh)),
    mut_all_var = function(t) mutate(t, z = if_all(c(x, y2), ~ cfg$trh)),
    mut_any_lit = function(t) mutate(t, z = if_any(c(x, y2), ~ NULL)),
    trans_any_var = function(t) transmute(t, z = if_any(c(x, y2), ~ cfg$trh)),
    mut_grouped = function(t) mutate(group_by(t, x), z = if_all(c(x, y2), ~ cfg$trh)),
    filt_any_var = function(t) filter(t, if_any(c(x, y2), ~ cfg$trh)),
    filt_all_var = function(t) filter(t, if_all(c(x, y2), ~ cfg$trh)),
    filt_all_lit = function(t) filter(t, if_all(c(x, y2), ~ NULL))
  )
  p24_expect_same_error(df, pipes)
})

test_that("if_any() over several columns with non-NULL bodies stays native", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2, 3), y2 = c(1, 5, 2))
  withr::local_options(cuplyr.fallback = "error")
  expect_dplyr_both(df, function(t) mutate(t, z = if_any(c(x, y2), ~ .x > 2)))
  expect_dplyr_both(df, function(t) filter(t, if_all(c(x, y2), list(~ .x > 1, ~ .x < 6))))
})

test_that("a NULL function first in an if_any()/if_all() list is dplyr's error", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2, 3), y2 = c(1, 5, 2))
  pipes <- list(
    mut_lead = function(t) mutate(t, z = if_any(x, list(~ NULL, ~ .x > 1))),
    mut_lead_all = function(t) mutate(t, z = if_all(x, list(~ NULL, ~ .x > 1))),
    mut_two_lead = function(t) mutate(t, z = if_any(x, list(~ NULL, ~ NULL, ~ .x > 1))),
    mut_lead_cols = function(t) mutate(t, z = if_any(c(x, y2), list(~ NULL, ~ .x > 1))),
    mut_grouped = function(t) mutate(group_by(t, x), z = if_any(y2, list(~ NULL, ~ .x > 1))),
    filt_lead = function(t) filter(t, if_any(x, list(~ NULL, ~ .x > 1))),
    filt_lead_all = function(t) filter(t, if_all(c(x, y2), list(~ NULL, ~ .x > 1))),
    mut_trail = function(t) mutate(t, z = if_any(x, list(~ .x > 1, ~ NULL)))
  )
  p24_expect_same_error(df, pipes)
})

# --- the vctrs "unspecified" marker ---

test_that("the unspecified marker survives verbs that pass the column through", {
  skip_if_no_gpu()
  du <- tibble::tibble(u = vctrs::unspecified(3), y = 1:3)
  pipes <- list(
    rename = function(t) rename(t, v = u),
    rename_with = function(t) rename_with(t, toupper),
    select_rename = function(t) select(t, v = u, y),
    select = function(t) select(t, y, u),
    relocate = function(t) relocate(t, y),
    relocate_rename = function(t) relocate(t, v = u, .after = y),
    mutate_other = function(t) mutate(t, z = y + 1L),
    mutate_copy = function(t) mutate(t, w = u),
    filter_then_rename = function(t) rename(filter(t, y > 1L), v = u),
    rename_then_arrange = function(t) arrange(rename(t, v = u), desc(y)),
    rename_twice = function(t) rename(rename(t, v = u), w = v)
  )
  p24_expect_same_ptypes(du, pipes)
})

test_that("the unspecified marker survives a window mutate() and a window filter()", {
  skip_if_no_gpu()
  du <- tibble::tibble(u = vctrs::unspecified(3), y = 1:3, g = c(1L, 1L, 2L))
  pipes <- list(
    cumsum = function(t) mutate(t, z = cumsum(y)),
    grouped_n = function(t) mutate(group_by(t, g), n = n()),
    lag = function(t) mutate(t, z = lag(y), w = u),
    window_filter = function(t) filter(t, y == max(y)),
    grouped_window_filter = function(t) filter(group_by(t, g), y == max(y))
  )
  p24_expect_same_ptypes(du, pipes)
})

# --- a dead rowwise aggregate, get() ---

test_that("a dead rowwise min()/max() under a plain select() keeps its warning", {
  skip_if_no_gpu()
  dr <- tibble::tibble(x = c(NA_real_, 1), y = c(NA_real_, 2), z = c(2, 1), k = 1:2)
  rt <- tibble::tibble(k = 1:2, v = c(3, 4))
  pipes <- list(
    sel_min = list(function(t) t |> rowwise() |> mutate(m = min(c(x, y), na.rm = TRUE)) |>
                     ungroup() |> select(z), "no non-missing arguments to min"),
    sel_minus = list(function(t) t |> rowwise() |> mutate(m = min(c(x, y), na.rm = TRUE)) |>
                       ungroup() |> select(-m), "no non-missing arguments to min"),
    sel_rowwise_max = list(function(t) t |> rowwise() |> mutate(m = max(c(x, y), na.rm = TRUE)) |>
                             select(z), "no non-missing arguments to max"),
    join_sel = list(function(t) t |> rowwise() |> mutate(m = min(c(x, y), na.rm = TRUE)) |>
                      ungroup() |> left_join(table_like(t, rt), by = "k") |> select(z, v),
                    "no non-missing arguments to min")
  )
  for (nm in names(pipes)) {
    p <- pipes[[nm]][[1]]
    msg <- pipes[[nm]][[2]]
    want <- suppressWarnings(p(dr))
    for (lz in p24_modes) {
      expect_warning(got <- collect(p(tbl_gpu(dr, lazy = lz))), msg, info = paste(nm, "lazy =", lz))
      expect_equal(tibble::as_tibble(dplyr::ungroup(got)), tibble::as_tibble(dplyr::ungroup(want)),
                   info = paste(nm, "lazy =", lz))
    }
  }
})

test_that("get() of a name that is not a column stays on the GPU", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2, 3), y2 = c(1, 5, 2), g = c(1L, 1L, 2L))
  thr <- 1.5
  local_thr <- function(t) {
    thr <- 2.5
    filter(t, x > get("thr"))
  }
  withr::local_options(cuplyr.fallback = "error")
  expect_dplyr_both(df, function(t) filter(t, x > get("thr")))
  expect_dplyr_both(df, function(t) filter(t, x > get0("thr"), y2 > 1))
  expect_dplyr_both(df, function(t) mutate(t, z = x > get("thr")))
  expect_dplyr_both(df, local_thr)
})

test_that("get() of a column name still reads the column, as in dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2, 3), y2 = c(1, 5, 2), g = c(1L, 1L, 2L))
  thr <- 1.5
  x <- 100
  # a column of the input
  expect_dplyr_both(df, function(t) filter(t, y2 > get("x")))
  expect_dplyr_both(df, function(t) mutate(t, z = y2 > get("x")))
  # a column an earlier expression of the same call creates
  expect_dplyr_both(df, function(t) mutate(t, thr = x * 10, z = y2 > get("thr")))
  expect_dplyr_both(df, function(t) mutate(t, thr = x * 10, z = y2 > get0("thr")))
  # a pronoun, and a grouped filter
  expect_dplyr_both(df, function(t) filter(t, x > get(".data")$y2))
  expect_dplyr_both(df, function(t) filter(group_by(t, g), x > get("thr")))
})

# --- Date/POSIXct constants the GPU can't hold exactly ---

test_that("a later expression reading a lossy Date/POSIXct vector constant matches dplyr", {
  skip_if_no_gpu()
  g <- tibble::tibble(a = 1:3)
  pipes <- list(
    inf = function(t) mutate(t, e = as.Date(c(1, Inf, 3)), f = is.na(e), h = e > as.Date(2)),
    neg_inf = function(t) mutate(t, e = as.Date(c(1, -Inf, 3)), f = is.na(e), h = e < as.Date(2)),
    beyond = function(t) mutate(t, e = as.Date(c(1, 3e9, 3)), f = is.na(e), h = e > as.Date(2)),
    posixct_beyond = function(t) mutate(t, e = as.POSIXct(c(1, 1e17, 3), tz = "UTC"), f = is.na(e)),
    posixct_inf = function(t) mutate(t, e = as.POSIXct(c(1, Inf, 3), tz = "UTC"), f = is.na(e)),
    trans_inf = function(t) transmute(t, a, e = as.Date(c(1, Inf, 3)), f = is.na(e)),
    if_else_reader = function(t) mutate(t, e = as.Date(c(1, Inf, 3)), f = if_else(is.na(e), 0L, a))
  )
  for (nm in names(pipes)) {
    want <- pipes[[nm]](g)
    for (lz in p24_modes) {
      msgs <- p24_count_ts(got <- collect(pipes[[nm]](tbl_gpu(g, lazy = lz))))
      expect_length(msgs, 1L)
      expect_equal(dplyr::select(got, -e), dplyr::select(want, -e), info = paste(nm, "lazy =", lz))
      # the stored column itself is NA where the GPU can't hold the value
      expect_identical(is.na(got$e), c(FALSE, TRUE, FALSE), info = paste(nm, "lazy =", lz))
    }
  }
})

test_that("a later expression reading a fractional Date vector constant still matches dplyr", {
  skip_if_no_gpu()
  g <- tibble::tibble(a = 1:3)
  p <- function(t) mutate(t, e = as.Date(c(1.5, 2, 3)), f = as.numeric(e))
  for (lz in p24_modes) {
    msgs <- p24_count_ts(got <- collect(p(tbl_gpu(g, lazy = lz))))
    expect_length(msgs, 1L)
    expect_equal(got$f, p(g)$f)
  }
})

test_that("a Date vector constant warns once per mutate() call, not once per run", {
  skip_if_no_gpu()
  g <- tibble::tibble(a = 1:3)
  consts <- list(
    inf = quote(as.Date(c(1, Inf, 3))),
    beyond = quote(as.Date(c(1, 3e9, 3))),
    fractional = quote(as.Date(c(1.5, 2, 3))),
    posixct_inf = quote(as.POSIXct(c(1, Inf, 3), tz = "UTC"))
  )
  for (nm in names(consts)) {
    cst <- consts[[nm]]
    # lazy: once when the plan is built, then silent however often it runs
    msgs <- p24_count_ts(lz <- mutate(tbl_gpu(g, lazy = TRUE), e = !!cst))
    expect_length(msgs, 1L)
    expect_match(msgs, "`e`", fixed = TRUE)
    expect_length(p24_count_ts(r1 <- collect(lz)), 0L)
    expect_length(p24_count_ts(collect(lz)), 0L)
    expect_length(p24_count_ts(compute(lz)), 0L)
    expect_length(p24_count_ts(utils::capture.output(print(lz))), 0L)
    expect_length(p24_count_ts(collect(inner_join(lz, lz, by = "a"))), 0L)
    expect_length(p24_count_ts(collect(filter(lz, a > 1L))), 0L)
    expect_identical(nrow(r1), 3L)

    # transmute(), lazy
    msgs <- p24_count_ts(lt <- transmute(tbl_gpu(g, lazy = TRUE), a, e = !!cst))
    expect_length(msgs, 1L)
    expect_length(p24_count_ts(collect(lt)), 0L)

    # eager: once, at the call
    msgs <- p24_count_ts(ea <- mutate(tbl_gpu(g, lazy = FALSE), e = !!cst))
    expect_length(msgs, 1L)
    expect_length(p24_count_ts(collect(ea)), 0L)

    # same stored values either way
    expect_equal(collect(ea), r1, info = nm)
  }
})

test_that("a lossy Date vector in a staged across() warns once, naming the user's columns", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = 1:3, y = 4:6)
  # (`c(y = x, z = y)` writes `y` while another piece reads it: staged)
  p <- function(t) mutate(t, across(c(y = x, z = y), ~ as.Date(c(1, Inf, 3))))
  pt <- function(t) transmute(t, across(c(y = x, z = y), ~ as.Date(c(1, Inf, 3))))
  for (fn in list(p, pt)) {
    # eager: one warning at the call
    msgs <- p24_count_ts(ea <- fn(tbl_gpu(d, lazy = FALSE)))
    expect_length(msgs, 1L)
    expect_match(msgs, "`y`", fixed = TRUE)
    expect_match(msgs, "`z`", fixed = TRUE)
    expect_false(any(grepl("..across", msgs, fixed = TRUE)))
    got <- collect(ea)
    expect_identical(is.na(got$y), c(FALSE, TRUE, FALSE))
    expect_identical(is.na(got$z), c(FALSE, TRUE, FALSE))
    expect_s3_class(got$y, "Date")
    # lazy: one warning at the call, none when the plan runs
    msgs <- p24_count_ts(lz <- fn(tbl_gpu(d, lazy = TRUE)))
    expect_length(msgs, 1L)
    expect_match(msgs, "`y`", fixed = TRUE)
    expect_length(p24_count_ts(got_l <- collect(lz)), 0L)
    expect_equal(got_l, got)
  }
  # the unstaged form keeps working the same way
  pu <- function(t) mutate(t, across(c(x, y), ~ as.Date(c(1, Inf, 3))))
  for (lz in p24_modes) {
    msgs <- p24_count_ts(res <- collect(pu(tbl_gpu(d, lazy = lz))))
    expect_length(msgs, 1L)
    expect_identical(is.na(res$x), c(FALSE, TRUE, FALSE))
  }
})

test_that("an ir_vec() is marked warned only when its recorded loss is lossy", {
  v <- as.Date(c(1, Inf, 3))
  expect_true(ir_vec(v, "TIMESTAMP_DAYS", NULL, "y", loss = timestamp_vector_loss(v))$warned)
  expect_false(ir_vec(v, "TIMESTAMP_DAYS", NULL, "y")$warned)
  ok <- as.Date(1:3)
  expect_false(ir_vec(ok, "TIMESTAMP_DAYS", NULL, "y", loss = timestamp_vector_loss(ok))$warned)
})

test_that("a lazy mutate() with a lossy Date vector warns at the call only, also next to a clean one", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = 1:3)
  msgs <- p24_count_ts(lz <- mutate(tbl_gpu(d, lazy = TRUE), a = as.Date(1:3), b = as.Date(c(1, Inf, 3))))
  expect_length(msgs, 1L)
  expect_length(p24_count_ts(collect(lz)), 0L)
})

# --- as.POSIXct() of a Date beyond the POSIXct range ---

test_that("as.POSIXct() of a Date beyond the POSIXct range is NA with a warning, never wrapped", {
  skip_if_no_gpu()
  days <- c(1e8, 106751991, -106751991, 106751992, -106751992, 1.1e8, 2e9, NA, 0, -2e9)
  dd <- tibble::tibble(d = as.Date(days))
  beyond <- !is.na(days) & abs(days) > 106751991
  want <- as.POSIXct(dd$d)
  want[beyond] <- NA
  for (lz in p24_modes) {
    expect_warning(
      got <- collect(mutate(tbl_gpu(dd, lazy = lz), p = as.POSIXct(d))),
      class = "cuplyr_warning_timestamp_out_of_range"
    )
    expect_equal(got$p, want, info = paste("lazy =", lz))
    expect_equal(got$d, dd$d)

    # transmute(), and a nested use
    expect_warning(
      got2 <- collect(transmute(tbl_gpu(dd, lazy = lz), p = as.POSIXct(d), q = is.na(p))),
      class = "cuplyr_warning_timestamp_out_of_range"
    )
    expect_equal(got2$p, want)
    expect_identical(got2$q, is.na(want))
  }
})

test_that("as.POSIXct() of in-range Dates is exact and silent", {
  skip_if_no_gpu()
  dd <- tibble::tibble(d = as.Date(c(0, 19000, -7000, 106751991, -106751991, NA)))
  expect_no_warning(expect_dplyr_both(dd, function(t) mutate(t, p = as.POSIXct(d))))
  expect_no_warning(expect_dplyr_both(dd, function(t) filter(t, as.POSIXct(d) > as.POSIXct("2000-01-01", tz = "UTC"))))
})

test_that("filter() on as.POSIXct() of a Date beyond the range warns", {
  skip_if_no_gpu()
  dd <- tibble::tibble(d = as.Date(c(1, 2e9, 19000)))
  for (lz in p24_modes) {
    expect_warning(
      got <- collect(filter(tbl_gpu(dd, lazy = lz), as.POSIXct(d) > as.POSIXct("2000-01-01", tz = "UTC"))),
      class = "cuplyr_warning_timestamp_out_of_range"
    )
    # the in-range rows are dplyr's
    expect_true(as.Date(19000) %in% got$d)
    expect_false(as.Date(1) %in% got$d)
  }
})

# --- bind_cols() name edges ---

test_that("bind_cols() keeps the levels of a blank-named factor", {
  skip_if_no_gpu()
  a <- tibble::tibble(a = 1:2, k = c(1, 2))
  dfb <- tibble::tibble(f = factor(c("x", "y"), levels = c("y", "x", "z")))
  names(dfb) <- ""
  for (lz in p24_modes) {
    want <- bind_cols(a, factor(c("x", "y")), .name_repair = "minimal")
    got <- collect(bind_cols(tbl_gpu(a, lazy = lz), factor(c("x", "y")), .name_repair = "minimal"))
    expect_identical(names(got), names(want))
    expect_identical(as.list(got), as.list(want))

    want <- bind_cols(a, dfb, .name_repair = "minimal")
    got <- collect(bind_cols(tbl_gpu(a, lazy = lz), dfb, .name_repair = "minimal"))
    expect_identical(names(got), names(want))
    expect_identical(as.list(got), as.list(want))
  }
})

test_that("bind_cols(.name_repair = 'check_unique') raises vctrs' errors", {
  skip_if_no_gpu()
  a <- tibble::tibble(a = 1:2, k = c(1, 2))
  b <- tibble::tibble(b = c(3, 4))
  dfb <- tibble::tibble(f = c(5, 6))
  names(dfb) <- ""
  # (the classes are dplyr's own)
  expect_error(bind_cols(a, a, .name_repair = "check_unique"), class = "vctrs_error_names_must_be_unique")
  expect_error(bind_cols(a, 5:6, .name_repair = "check_unique"), class = "vctrs_error_names_cannot_be_empty")
  for (lz in p24_modes) {
    ga <- tbl_gpu(a, lazy = lz)
    expect_error(bind_cols(ga, ga, .name_repair = "check_unique"),
                 class = "vctrs_error_names_must_be_unique")
    expect_error(bind_cols(ga, a, .name_repair = "check_unique"),
                 class = "vctrs_error_names_must_be_unique")
    expect_error(bind_cols(ga, 5:6, .name_repair = "check_unique"),
                 class = "vctrs_error_names_cannot_be_empty")
    expect_error(bind_cols(ga, dfb, .name_repair = "check_unique"),
                 class = "vctrs_error_names_cannot_be_empty")
    expect_equal(collect(bind_cols(ga, tbl_gpu(b, lazy = lz), .name_repair = "check_unique")),
                 bind_cols(a, b, .name_repair = "check_unique"))
  }
})

test_that("bind_cols() with a grouped first input keeps dplyr's grouping", {
  skip_if_no_gpu()
  a <- tibble::tibble(a = 1:2, k = c(1, 2))
  b <- tibble::tibble(b = c(3, 4))
  expect_dplyr_both(a, function(t) bind_cols(group_by(t, k), b))
  for (lz in p24_modes) {
    got <- collect(bind_cols(group_by(tbl_gpu(a, lazy = lz), k), tbl_gpu(b, lazy = lz)))
    expect_s3_class(got, "grouped_df")
    expect_identical(dplyr::group_vars(got), "k")
  }
})

test_that("bind_cols() with a grouped first input fails on blank names before uploading", {
  skip_if_no_gpu()
  g2 <- tibble::tibble(a = 1:2)
  expect_error(bind_cols(group_by(g2, a), 3:4, .name_repair = "minimal"),
               class = "tibble_error_column_names_cannot_be_empty")
  expect_error(bind_cols(group_by(g2, a), 3:4, 5:6, .name_repair = "minimal"),
               class = "tibble_error_column_names_cannot_be_empty")
  expect_error(bind_cols(group_by(g2, a), tibble::tibble(a = 3:4), .name_repair = "minimal"),
               class = "tibble_error_column_names_must_be_unique")
  for (lz in p24_modes) {
    gg <- group_by(tbl_gpu(g2, lazy = lz), a)
    # raised by the bind_cols() call itself, with no upload warning first
    msgs <- p24_count_ts(
      expect_error(bind_cols(gg, as.Date(c(Inf, 2)), .name_repair = "minimal"),
                   class = "tibble_error_column_names_cannot_be_empty")
    )
    expect_length(msgs, 0L)
    expect_error(bind_cols(gg, 3:4, .name_repair = "minimal"),
                 class = "tibble_error_column_names_cannot_be_empty")
    expect_error(bind_cols(gg, 3:4, 5:6, .name_repair = "minimal"),
                 class = "tibble_error_column_names_cannot_be_empty")
    expect_error(bind_cols(gg, tibble::tibble(a = 3:4), .name_repair = "minimal"),
                 class = "tibble_error_column_names_must_be_unique")
    # an ungrouped first input may have blank names under "minimal"
    got <- collect(bind_cols(tbl_gpu(g2, lazy = lz), 3:4, .name_repair = "minimal"))
    expect_identical(as.list(got), as.list(bind_cols(g2, 3:4, .name_repair = "minimal")))
  }
})

test_that("a blank-named column next to a factor survives slicing and printing", {
  skip_if_no_gpu()
  a <- tibble::tibble(a = 1:2, f = factor(c("x", "y"), levels = c("y", "x")))
  want_all <- bind_cols(a, 3:4, .name_repair = "minimal")
  for (lz in p24_modes) {
    xb <- bind_cols(tbl_gpu(a, lazy = lz), 3:4, .name_repair = "minimal")
    expect_identical(as.list(collect(xb)), as.list(want_all))
    expect_identical(as.list(collect(xb[1, ])), as.list(want_all[1, ]), info = paste("lazy =", lz))
    expect_identical(as.list(collect(xb[2:1, ])), as.list(want_all[2:1, ]), info = paste("lazy =", lz))
    expect_no_error(utils::capture.output(print(xb[1, ])))
    expect_no_error(utils::capture.output(print(xb)))
  }
})

test_that("two blank-named factors keep their own levels", {
  skip_if_no_gpu()
  a1 <- tibble::tibble(a = 1:2)
  f1 <- factor(c("x", "y"))
  f2 <- factor(c("q", "p"), levels = c("q", "p", "r"))
  want <- bind_cols(a1, f1, f2, .name_repair = "minimal")
  dfb <- tibble::tibble(f = f2, h = f1)
  names(dfb) <- c("", "")
  want2 <- bind_cols(a1, dfb, .name_repair = "minimal")
  for (lz in p24_modes) {
    got <- collect(bind_cols(tbl_gpu(a1, lazy = lz), f1, f2, .name_repair = "minimal"))
    expect_identical(as.list(got), as.list(want), info = paste("lazy =", lz))
    got2 <- collect(bind_cols(tbl_gpu(a1, lazy = lz), dfb, .name_repair = "minimal"))
    expect_identical(as.list(got2), as.list(want2), info = paste("lazy =", lz))
  }
})

test_that("a blank-named factor keeps its levels through distinct(), relocate() and `[`", {
  skip_if_no_gpu()
  a <- tibble::tibble(a = 3:1, f = factor(c("x", "y", "x"), levels = c("y", "x")))
  f2 <- factor(c("q", "p", "q"), levels = c("q", "p", "r"))
  want <- bind_cols(a, f2, .name_repair = "minimal")
  pipes <- list(
    distinct = function(t) distinct(t),
    relocate = function(t) relocate(t, f, .before = 1),
    bracket = function(t) t[2:3, ],
    bracket_cols = function(t) t[, c(3, 2, 1)]
  )
  for (lz in c(FALSE, TRUE)) {
    xb <- bind_cols(tbl_gpu(a, lazy = lz), f2, .name_repair = "minimal")
    for (nm in names(pipes)) {
      expect_identical(as.list(collect(pipes[[nm]](xb))), as.list(pipes[[nm]](want)),
                       info = paste(nm, "lazy =", lz))
    }
  }
})
