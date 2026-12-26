# A tbl_gpu restored by readRDS(), load() or unserialize() (#285).
#
# Serialization keeps a tbl_gpu's external pointer but resets its address to
# NULL, so the GPU data is gone. Every use of that data raises one classed
# error, `cuplyr_error_table_invalid`, whose message says what happened, why
# (GPU data lives in the R session that made it) and what to do (`collect()`
# before saving or sending to a worker). Eager and lazy alike; a lazy plan
# whose source is a restored table raises it when the plan runs, and so does a
# multi-table verb with one restored side.
#
# print() and glimpse() don't raise: as for a lazy plan that fails, they show
# the header, the schema and the message in place of the rows.
#
# gpu_object_info() reports `valid = FALSE` and `pointer_valid = FALSE` for such
# a table. A lazy plan over a parquet or CSV file holds no GPU data and still
# collects after the round trip. ?tbl_gpu documents the limit.

p285_restore_rds <- function(x) {
  f <- withr::local_tempfile(fileext = ".rds")
  saveRDS(x, f)
  readRDS(f)
}

p285_restore_raw <- function(x) unserialize(serialize(x, NULL))

p285_restore_load <- function(x) {
  f <- withr::local_tempfile(fileext = ".rda")
  env <- new.env()
  env$tbl <- x
  save(tbl, file = f, envir = env)
  out <- new.env()
  load(f, envir = out)
  out$tbl
}

p285_restorers <- list(
  readRDS = p285_restore_rds,
  unserialize = p285_restore_raw,
  load = p285_restore_load
)

p285_df <- function() {
  tibble::tibble(
    k = c(1L, 2L, 1L, 3L),
    x = c(1.5, NA, 3, 4),
    s = c("a", "b", NA, "d")
  )
}

# The condition `expr` raises; fails the test when it raises none.
p285_catch <- function(expr) {
  err <- tryCatch({
    force(expr)
    NULL
  }, error = function(e) e)
  if (is.null(err)) testthat::fail("expected an error, none was raised")
  err
}

# The contract of the error: its class, and a message that names the cause and
# the fix, with no internal text and no internal function as its call.
p285_expect_gone <- function(expr, label = "") {
  err <- p285_catch(expr)
  if (is.null(err)) return(invisible(NULL))
  info <- paste0(label, ": ", paste(class(err), collapse = "/"), ": ", conditionMessage(err))
  testthat::expect_true(inherits(err, "cuplyr_error_table_invalid"), info = info)
  msg <- conditionMessage(err)
  testthat::expect_match(msg, "collect()", fixed = TRUE, info = info)
  testthat::expect_match(msg, "R (session|process)", info = info)
  testthat::expect_match(msg, "sav|serializ|restor", info = info)
  testthat::expect_no_match(msg, "pointer is NULL", fixed = TRUE)
  testthat::expect_no_match(msg, "GPU operation '", fixed = TRUE)
  call <- conditionCall(err)
  if (!is.null(call)) {
    head <- deparse(call, nlines = 1L)
    testthat::expect_no_match(head, "^(gpu_|\\.Call|wrap_gpu_call|lower_|compute_plan|collect_frame|base_dim)",
                              info = info)
  }
  invisible(err)
}

# --- eager --------------------------------------------------------------------

test_that("an eager tbl_gpu restored from disk raises one classed error for its data", {
  skip_if_no_gpu()
  for (how in names(p285_restorers)) {
    h <- p285_restorers[[how]](tbl_gpu(p285_df(), lazy = FALSE))
    errs <- list(
      nrow = p285_expect_gone(nrow(h), paste(how, "nrow")),
      dim = p285_expect_gone(dim(h), paste(how, "dim")),
      collect = p285_expect_gone(collect(h), paste(how, "collect")),
      as_tibble = p285_expect_gone(tibble::as_tibble(h), paste(how, "as_tibble")),
      as.data.frame = p285_expect_gone(as.data.frame(h), paste(how, "as.data.frame")),
      pull = p285_expect_gone(pull(h, x), paste(how, "pull")),
      filter = p285_expect_gone(filter(h, x > 2), paste(how, "filter")),
      mutate = p285_expect_gone(mutate(h, y = x * 2), paste(how, "mutate")),
      arrange = p285_expect_gone(arrange(h, x), paste(how, "arrange")),
      summarise = p285_expect_gone(summarise(h, m = mean(x, na.rm = TRUE)), paste(how, "summarise")),
      grouped = p285_expect_gone(summarise(group_by(h, k), n = n()), paste(how, "grouped summarise"))
    )
    # one error: the same message whichever use found it
    msgs <- unique(vapply(Filter(Negate(is.null), errs), conditionMessage, ""))
    expect_length(msgs, 1L)
  }
})

test_that("a restored tbl_gpu keeps what lives in R: names and the schema", {
  skip_if_no_gpu()
  h <- p285_restore_raw(tbl_gpu(p285_df(), lazy = FALSE))
  expect_identical(names(h), c("k", "x", "s"))
  expect_identical(colnames(h), c("k", "x", "s"))
  expect_s3_class(h, "tbl_gpu")
})

test_that("print() and glimpse() of a restored eager tbl_gpu show the message instead of raising", {
  skip_if_no_gpu()
  h <- p285_restore_rds(tbl_gpu(p285_df(), lazy = FALSE))
  msg <- conditionMessage(p285_catch(collect(h)))
  first <- strsplit(msg, "\n", fixed = TRUE)[[1L]][[1L]]

  out <- NULL
  expect_no_error(out <- capture.output(print(h)))
  text <- paste(out, collapse = "\n")
  expect_match(text, "collect()", fixed = TRUE)
  # the schema is still shown
  expect_match(text, "k", fixed = TRUE)
  expect_match(text, "INT32|<int>")
  expect_no_match(text, "pointer is NULL", fixed = TRUE)

  # format() is what print() writes
  expect_no_error(format(h))

  out_g <- NULL
  expect_no_error(out_g <- capture.output(glimpse(h)))
  expect_match(paste(out_g, collapse = "\n"), "collect()", fixed = TRUE)

  # grouped: the group count needs the data too
  hg <- p285_restore_raw(group_by(tbl_gpu(p285_df(), lazy = FALSE), k))
  out_gr <- NULL
  expect_no_error(out_gr <- capture.output(print(hg)))
  expect_match(paste(out_gr, collapse = "\n"), "collect()", fixed = TRUE)
})

# --- lazy ---------------------------------------------------------------------

test_that("a lazy tbl_gpu with no pending steps, restored, raises the same error", {
  skip_if_no_gpu()
  for (how in c("readRDS", "unserialize")) {
    h <- p285_restorers[[how]](tbl_gpu(p285_df(), lazy = TRUE))
    p285_expect_gone(nrow(h), paste(how, "nrow"))
    p285_expect_gone(collect(h), paste(how, "collect"))
    p285_expect_gone(collect(filter(h, x > 2)), paste(how, "filter then collect"))
    p285_expect_gone(compute(mutate(h, y = x + 1)), paste(how, "mutate then compute"))
    p285_expect_gone(nrow(arrange(h, x)), paste(how, "arrange then nrow"))
    expect_no_error(capture.output(print(h)))
    expect_match(paste(capture.output(print(h)), collapse = "\n"), "collect()", fixed = TRUE)
  }
})

test_that("a lazy plan saved with pending steps raises the error when it runs", {
  skip_if_no_gpu()
  for (how in c("readRDS", "unserialize")) {
    plan <- tbl_gpu(p285_df(), lazy = TRUE) |>
      filter(x > 1) |>
      mutate(y = x * 2) |>
      group_by(k) |>
      summarise(m = sum(y))
    h <- p285_restorers[[how]](plan)
    p285_expect_gone(collect(h), paste(how, "collect"))
    p285_expect_gone(compute(h), paste(how, "compute"))
    p285_expect_gone(nrow(h), paste(how, "nrow"))
    p285_expect_gone(collect(arrange(h, k)), paste(how, "a step added after restoring"))

    out <- NULL
    expect_no_error(out <- capture.output(print(h)))
    text <- paste(out, collapse = "\n")
    expect_match(text, "collect()", fixed = TRUE)
    expect_no_match(text, "pointer is NULL", fixed = TRUE)
    out_g <- NULL
    expect_no_error(out_g <- capture.output(glimpse(h)))
    expect_match(paste(out_g, collapse = "\n"), "collect()", fixed = TRUE)
  }
})

test_that("an eager and a lazy restored table give the same message", {
  skip_if_no_gpu()
  e <- p285_restore_raw(tbl_gpu(p285_df(), lazy = FALSE))
  l <- p285_restore_raw(filter(tbl_gpu(p285_df(), lazy = TRUE), x > 1))
  expect_identical(conditionMessage(p285_catch(collect(e))),
                   conditionMessage(p285_catch(collect(l))))
})

# --- several tables -----------------------------------------------------------

test_that("joins, binds and set operations with one restored side raise the error", {
  skip_if_no_gpu()
  df <- p285_df()
  other <- tibble::tibble(k = 1:3, z = c(10, 20, 30))
  for (lazy in c(FALSE, TRUE)) {
    gone <- p285_restore_raw(tbl_gpu(df, lazy = lazy))
    gone_other <- p285_restore_raw(tbl_gpu(other, lazy = lazy))
    live <- tbl_gpu(df, lazy = lazy)
    live_other <- tbl_gpu(other, lazy = lazy)
    run <- function(expr) collect(expr)
    lab <- function(what) paste0(what, " (lazy = ", lazy, ")")

    p285_expect_gone(run(left_join(live, gone_other, by = "k")), lab("left_join, y restored"))
    p285_expect_gone(run(left_join(gone, live_other, by = "k")), lab("left_join, x restored"))
    p285_expect_gone(run(inner_join(live, gone_other, by = "k")), lab("inner_join"))
    p285_expect_gone(run(semi_join(live, gone_other, by = "k")), lab("semi_join"))
    p285_expect_gone(run(bind_rows(live, gone)), lab("bind_rows, second restored"))
    p285_expect_gone(run(bind_rows(gone, live)), lab("bind_rows, first restored"))
    p285_expect_gone(run(union_all(live, gone)), lab("union_all"))
    p285_expect_gone(run(union(gone, live)), lab("union"))
    p285_expect_gone(run(intersect(live, gone)), lab("intersect"))
    p285_expect_gone(run(setdiff(live, gone)), lab("setdiff"))
  }
})

# --- uses that read the table's size before any GPU step ----------------------
#
# min()/max() planning, vector constants, zero-column results, rowwise, `[`,
# `[[`, slice_sample() and vctrs read the row count first: the same error there.

test_that("verbs that read the row count first raise the same error", {
  skip_if_no_gpu()
  df <- p285_df()
  eager <- p285_restore_raw(tbl_gpu(df, lazy = FALSE))
  lazy0 <- p285_restore_raw(tbl_gpu(df, lazy = TRUE))
  lazy2 <- p285_restore_raw(arrange(tbl_gpu(df, lazy = TRUE), x))
  run <- function(expr) {
    out <- expr
    if (inherits(out, "tbl_gpu")) collect(out) else out
  }
  for (nm in c("eager", "lazy0", "lazy2")) {
    h <- list(eager = eager, lazy0 = lazy0, lazy2 = lazy2)[[nm]]
    lab <- function(what) paste0(what, " (", nm, ")")
    p285_expect_gone(run(summarise(h, m = min(x))), lab("summarise(min())"))
    p285_expect_gone(run(summarise(h, m = max(x, na.rm = TRUE))), lab("summarise(max(na.rm))"))
    p285_expect_gone(run(mutate(h, m = max(x))), lab("mutate(max())"))
    p285_expect_gone(run(filter(h, x == max(x))), lab("filter(max())"))
    p285_expect_gone(run(mutate(h, y = 1:4)), lab("mutate(vector constant)"))
    p285_expect_gone(run(transmute(h)), lab("transmute()"))
    p285_expect_gone(run(select(h, !everything())), lab("select(nothing)"))
    p285_expect_gone(run(slice_sample(h, n = 2)), lab("slice_sample()"))
    p285_expect_gone(run(mutate(rowwise(h), t = x + 1)), lab("rowwise mutate()"))
    p285_expect_gone(run(h[1:2, ]), lab("[i, ]"))
    p285_expect_gone(run(h[["x"]]), lab("[[name]]"))
    p285_expect_gone(run(h[[1, "x"]]), lab("[[i, j]]"))
    p285_expect_gone(run(vctrs::vec_slice(h, 1:2)), lab("vec_slice()"))
  }
  p285_expect_gone(eager["x"], "eager [j]")
})

test_that("set operations with an all-NA logical column on the restored side raise the same error", {
  skip_if_no_gpu()
  # an all-NA logical column meeting a character or Date column is checked before
  # the set operation runs
  partners <- list(
    chr = tibble::tibble(u = c("a", "b"), k = 3:4),
    date = tibble::tibble(u = as.Date(c("2024-01-01", "2024-01-02")), k = 3:4)
  )
  ops <- list(
    union_all = dplyr::union_all, union = dplyr::union, intersect = dplyr::intersect,
    setdiff = dplyr::setdiff, symdiff = dplyr::symdiff, setequal = dplyr::setequal
  )
  for (lazy in c(FALSE, TRUE)) {
    gone <- p285_restore_raw(tbl_gpu(tibble::tibble(u = c(NA, NA), k = 1:2), lazy = lazy))
    for (pn in names(partners)) {
      live <- tbl_gpu(partners[[pn]], lazy = lazy)
      for (op in names(ops)) {
        lab <- paste0(op, " with ", pn, " (lazy = ", lazy, ")")
        run <- function(expr) {
          out <- expr
          if (inherits(out, "tbl_gpu")) collect(out) else out
        }
        p285_expect_gone(run(ops[[op]](gone, live)), paste(lab, "restored first"))
        p285_expect_gone(run(ops[[op]](live, gone)), paste(lab, "restored second"))
      }
    }
  }
})

test_that("write_parquet_gpu() of a restored table raises the same error", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    h <- p285_restore_raw(tbl_gpu(p285_df(), lazy = lazy))
    path <- withr::local_tempfile(fileext = ".parquet")
    p285_expect_gone(write_parquet_gpu(h, path), paste("write_parquet_gpu, lazy =", lazy))
  }
})

# --- gpu_object_info() and verify_gpu_data() ----------------------------------

test_that("gpu_object_info() reports a restored table's pointer as invalid", {
  skip_if_no_gpu()
  for (how in c("readRDS", "unserialize")) {
    for (lazy in c(FALSE, TRUE)) {
      h <- p285_restorers[[how]](tbl_gpu(p285_df(), lazy = lazy))
      info <- NULL
      expect_no_error(info <- gpu_object_info(h))
      expect_false(info$pointer_valid)
      expect_false(info$valid)
      expect_false(info$data_on_gpu)
      expect_identical(info$nrow, NA_integer_)
      expect_identical(info$column_names, c("k", "x", "s"))
      expect_false(verify_gpu_data(h))
    }
  }

  # a live table is unchanged
  live <- gpu_object_info(tbl_gpu(p285_df(), lazy = FALSE))
  expect_true(live$pointer_valid)
  expect_true(live$valid)
  expect_true(live$data_on_gpu)
  expect_identical(live$nrow, 4L)
})

# --- plans over a file hold no GPU data ---------------------------------------

test_that("a lazy plan over a parquet file still collects after the round trip", {
  skip_if_no_gpu()
  df <- p285_df()
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(df, lazy = FALSE), path)
  plan <- read_parquet_gpu(path, lazy = TRUE) |>
    filter(k < 3) |>
    mutate(y = x * 2)
  expected <- df |> filter(k < 3) |> mutate(y = x * 2)
  for (how in c("readRDS", "unserialize")) {
    h <- p285_restorers[[how]](plan)
    expect_equal(tibble::as_tibble(collect(h)), expected)
    expect_true(gpu_object_info(h)$valid)
  }
  # a bare scan too
  h <- p285_restore_rds(read_parquet_gpu(path, lazy = TRUE))
  expect_equal(tibble::as_tibble(collect(h)), df)
  expect_identical(nrow(h), 4L)
})

test_that("a lazy plan over a CSV file still collects after the round trip", {
  skip_if_no_gpu()
  df <- tibble::tibble(k = c(1L, 2L, 1L, 3L), x = c(1.5, 2, 3, 4))
  path <- withr::local_tempfile(fileext = ".csv")
  utils::write.csv(df, path, row.names = FALSE)
  plan <- read_csv_gpu(path, lazy = TRUE) |> filter(k < 3)
  expected <- tibble::as_tibble(collect(plan))
  expect_equal(expected$x, c(1.5, 2, 3))
  h <- p285_restore_raw(plan)
  expect_equal(tibble::as_tibble(collect(h)), expected)
  # a bare scan too
  scan <- read_csv_gpu(path, lazy = TRUE)
  expect_equal(tibble::as_tibble(collect(p285_restore_rds(scan))), tibble::as_tibble(collect(scan)))
})

# --- ?tbl_gpu -----------------------------------------------------------------

test_that("?tbl_gpu says that a tbl_gpu can't be saved and what to do instead", {
  skip_if_no_source_tree()
  f <- testthat::test_path("..", "..", "man", "tbl_gpu.Rd")
  skip_if_not(file.exists(f), "man/tbl_gpu.Rd not available in this test context")
  rd <- paste(readLines(f, warn = FALSE, encoding = "UTF-8"), collapse = " ")
  rd <- gsub("[[:space:]]+", " ", rd)
  expect_match(rd, "saveRDS", fixed = TRUE)
  expect_match(rd, "serialize", fixed = TRUE)
  expect_match(rd, "cuplyr_error_table_invalid", fixed = TRUE)
  expect_match(rd, "collect()", fixed = TRUE)
})

# --- ?tbl_gpu: the vctrs::unspecified() paragraph -------------------------------
#
# The help page said that select(), mutate() and other verbs turn an unspecified
# column into a plain logical one. They keep it now, as dplyr does; these pin the
# verbs the corrected paragraph names.

test_that("an unspecified column stays unspecified through the verbs ?tbl_gpu names", {
  skip_if_no_gpu()
  df <- tibble::tibble(u = vctrs::unspecified(3), x = 1:3)
  pipelines <- list(
    select = function(d) select(d, u, x),
    select_one = function(d) select(d, u),
    rename = function(d) rename(d, v = u),
    relocate = function(d) relocate(d, x),
    mutate_other = function(d) mutate(d, y = x + 1L),
    mutate_copy = function(d) mutate(d, w = u),
    filter = function(d) filter(d, x > 1L),
    arrange = function(d) arrange(d, desc(x)),
    group_by = function(d) ungroup(group_by(d, x)),
    slice_min = function(d) slice_min(d, x, n = 2)
  )
  for (nm in names(pipelines)) {
    want <- pipelines[[nm]](df)
    for (lazy in c(FALSE, TRUE)) {
      got <- tibble::as_tibble(collect(pipelines[[nm]](tbl_gpu(df, lazy = lazy))))
      for (col in names(want)) {
        expect_identical(class(got[[col]]), class(want[[col]]),
                         info = paste(nm, col, "lazy =", lazy))
      }
    }
  }
})
