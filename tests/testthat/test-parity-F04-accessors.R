# F04: tibble's `$`, `[[`, `$<-`, `[[<-` and whole-column
# `[<-` (cell assignment errors loudly) on tbl_gpu.
#
# Each case runs the same function on a plain tibble (the oracle) and on a
# tbl_gpu (eager, lazy, lazy with a pending filter, grouped, zero rows). The
# functions are re-homed to the global environment before they run, so they
# call `$`/`[[` exactly as user code does (not as code inside the cuplyr
# namespace, which may read the object's internal fields).

f04_df <- data.frame(
  g = c("a", "b", "a", "c"),
  x = c(1.5, 2, NA, 4.5),
  i = c(1L, NA, 3L, 4L),
  s = c("p", "q", NA, "s"),
  f = factor(c("u", "v", "u", NA), levels = c("u", "v", "w")),
  d = as.Date("2024-01-01") + c(0L, 1L, NA, 3L),
  l = c(TRUE, NA, FALSE, TRUE)
)

# User columns that share a name with tbl_gpu's internal fields
f04_fields_df <- data.frame(
  ptr = 1:4, schema = c("a", "b", "a", "c"), groups = c(1.5, 2.5, NA, 4),
  lazy_ops = c(TRUE, FALSE, NA, TRUE), exec_mode = 4:1,
  group_drop = c("w", "x", "y", "z"), i = c(1L, NA, 3L, 4L), g = c("a", "b", "a", "c")
)

f04_global <- function(fn) {
  environment(fn) <- globalenv()
  fn
}

# Input shapes: name -> list(prep applied to the tibble / tbl_gpu, lazy?)
f04_shapes <- list(
  eager = list(prep = identity, lazy = FALSE),
  lazy = list(prep = identity, lazy = TRUE),
  lazy_pending = list(prep = function(t) dplyr::filter(t, i > 1L | is.na(i)), lazy = TRUE),
  eager_filtered = list(prep = function(t) dplyr::filter(t, i > 1L | is.na(i)), lazy = FALSE),
  grouped = list(prep = function(t) dplyr::group_by(t, g), lazy = FALSE),
  grouped_lazy = list(prep = function(t) dplyr::group_by(t, g), lazy = TRUE),
  zero_rows = list(prep = function(t) dplyr::filter(t, i > 100L), lazy = FALSE),
  zero_rows_lazy = list(prep = function(t) dplyr::filter(t, i > 100L), lazy = TRUE)
)

# Run `expr`, recording its value, warnings (class + message) and error.
f04_run <- function(expr_fn) {
  warnings <- list()
  value <- tryCatch(
    withCallingHandlers(
      expr_fn(),
      warning = function(w) {
        warnings[[length(warnings) + 1L]] <<- list(class = class(w)[[1]], message = conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) e
  )
  list(value = value, warnings = warnings)
}

# Compare fn(oracle input) with fn(tbl_gpu input) for every shape in `shapes`.
# A data-frame oracle result must be a tbl_gpu with the same group_vars(),
# .drop and collected content (and the same exec_mode as its input); anything
# else must be identical. Warnings must match. Errors must match by class
# (and by message when `same_message`).
f04_same <- function(fn, shapes = names(f04_shapes), df = f04_df, same_message = TRUE) {
  fn <- f04_global(fn)
  for (nm in shapes) {
    sh <- f04_shapes[[nm]]
    label <- paste0(nm, ": ", paste(deparse(body(fn)), collapse = " "))
    oracle <- f04_run(function() fn(sh$prep(tibble::as_tibble(df))))
    gpu_in <- sh$prep(tbl_gpu(df, lazy = sh$lazy))
    gpu <- f04_run(function() fn(gpu_in))

    expect_identical(gpu$warnings, oracle$warnings, info = paste(label, "- warnings"))

    if (inherits(oracle$value, "error")) {
      expect_s3_class(gpu$value, class(oracle$value)[[1]])
      if (same_message && inherits(gpu$value, "error")) {
        expect_identical(conditionMessage(gpu$value), conditionMessage(oracle$value), info = label)
      }
      next
    }
    if (inherits(gpu$value, "error")) {
      fail(paste(label, "- tbl_gpu errored:", conditionMessage(gpu$value)))
      next
    }
    if (is.data.frame(oracle$value)) {
      out <- gpu$value
      expect_true(is_tbl_gpu(out), info = paste(label, "- result should be a tbl_gpu"))
      if (!is_tbl_gpu(out)) next
      expect_identical(dplyr::group_vars(out), dplyr::group_vars(oracle$value), info = label)
      expect_identical(
        dplyr::group_by_drop_default(out),
        dplyr::group_by_drop_default(oracle$value),
        info = label
      )
      expect_identical(unclass(out)$exec_mode, unclass(gpu_in)$exec_mode, info = paste(label, "- exec_mode"))
      expect_identical(
        tibble::as_tibble(dplyr::ungroup(collect(out))),
        tibble::as_tibble(dplyr::ungroup(oracle$value)),
        info = label
      )
    } else {
      expect_identical(gpu$value, oracle$value, info = label)
    }
  }
}

# ---------------------------------------------------------------------------
# `$` and `[[` read

test_that("x$col returns the column as an R vector for every type and shape", {
  skip_if_no_gpu()
  for (col in names(f04_df)) {
    fn <- function(t) NULL
    body(fn) <- call("$", quote(t), as.name(col))
    f04_same(fn)
  }
})

test_that("x$col on an unknown or partial name warns like tibble and returns NULL", {
  skip_if_no_gpu()
  f04_same(function(t) t$zz)
  f04_same(function(t) t$s2, shapes = c("eager", "lazy_pending", "grouped"))
  f04_same(function(t) t$gg, shapes = c("eager", "lazy"))
})

test_that("user code reads user columns that share a name with internal fields", {
  skip_if_no_gpu()
  shapes <- c("eager", "lazy", "lazy_pending", "grouped")
  for (col in names(f04_fields_df)) {
    dollar <- function(t) NULL
    body(dollar) <- call("$", quote(t), as.name(col))
    f04_same(dollar, shapes = shapes, df = f04_fields_df)
    double_bracket <- function(t) NULL
    body(double_bracket) <- call("[[", quote(t), col)
    f04_same(double_bracket, shapes = shapes, df = f04_fields_df)
  }
  # and with no such column, user code gets tibble's warning and NULL
  f04_same(function(t) t$ptr, shapes = c("eager", "lazy"))
  f04_same(function(t) t$schema, shapes = c("eager", "grouped"))
  f04_same(function(t) t[["lazy_ops"]], shapes = c("eager", "lazy"))
})

test_that("package-internal code still reaches the raw fields", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  gt <- dplyr::group_by(tbl_gpu(f04_fields_df), schema)
  expect_true(inherits(gt$ptr, "externalptr"))
  expect_identical(gt$groups, "schema")
  expect_identical(gt[["exec_mode"]], "eager")
  gt$lazy_ops <- NULL
  gt[["group_drop"]] <- FALSE
  expect_false(unclass(gt)$group_drop)
  expect_identical(names(gt), names(f04_fields_df))
})

test_that("x[[name]] and x[[position]] return the column; unknown name gives NULL", {
  skip_if_no_gpu()
  f04_same(function(t) t[["s"]])
  f04_same(function(t) t[["f"]])
  f04_same(function(t) t[[6]])
  f04_same(function(t) t[[2L]])
  f04_same(function(t) t[["zz"]])
  f04_same(function(t) t[["g", exact = FALSE]], shapes = c("eager", "lazy"))
})

test_that("x[[i, j]] returns one cell", {
  skip_if_no_gpu()
  f04_same(function(t) t[[2, "x"]], shapes = c("eager", "lazy", "lazy_pending", "grouped"))
  f04_same(function(t) t[[1, 5]], shapes = c("eager", "lazy", "lazy_pending"))
  f04_same(function(t) t[[3, "d"]], shapes = c("eager", "lazy"))
  f04_same(function(t) t[[2, "x", exact = FALSE]], shapes = "eager")
})

test_that("x[[i, j]] gathers a single row on the GPU", {
  skip_if_no_gpu()
  gt <- tbl_gpu(f04_df)
  rows_collected <- integer()
  orig <- gpu_collect
  local_mocked_bindings(
    gpu_collect = function(ptr, ...) {
      rows_collected <<- c(rows_collected, gpu_dim(ptr)[1])
      orig(ptr, ...)
    },
    .package = "cuplyr"
  )
  rd <- f04_global(function(t) list(t[[2, "x"]], t[[3, "f"]], t[[3, 3]]))
  expect_identical(rd(gt), rd(tibble::as_tibble(f04_df)))
  expect_identical(rd(as_lazy(dplyr::filter(gt, i > 1L | is.na(i)))),
                   rd(dplyr::filter(tibble::as_tibble(f04_df), i > 1L | is.na(i))))
  expect_true(all(rows_collected == 1L))
})

test_that("x[[i, j]] accepts named i and j", {
  skip_if_no_gpu()
  df <- data.frame(a = 1:3, b = 4:6, c = 7:9)
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(df, lazy = lazy)
    expect_identical(gt[[i = 3, "a"]], 3L)
    expect_identical(gt[[3, j = "a"]], 3L)
    expect_identical(gt[[i = 3, j = "a"]], 3L)
    expect_identical(gt[[j = "b", i = 1]], 4L)
    expect_error(gt[[j = "c"]], class = "tibble_error_subset_columns_non_missing_only")
  }
})

test_that("x[[j]] raises tibble's errors for invalid subscripts", {
  skip_if_no_gpu()
  shapes <- c("eager", "lazy", "grouped")
  f04_same(function(t) t[[99]], shapes = shapes)
  f04_same(function(t) t[[-1]], shapes = shapes)
  f04_same(function(t) t[[0]], shapes = shapes)
  f04_same(function(t) t[[NA]], shapes = shapes)
  f04_same(function(t) t[[NA_character_]], shapes = shapes)
  f04_same(function(t) t[[TRUE]], shapes = shapes)
  f04_same(function(t) t[[1.5]], shapes = shapes)
  f04_same(function(t) t[[c(1, 2)]], shapes = shapes, same_message = FALSE)
})

test_that("[[ errors report the user's call, with tibble's class and message", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c("a", "b"), levels = c("a", "b", "c")), k = 1:2)
  gt <- tbl_gpu(df)
  for (call in expression(t[[5]], t[[NA]], t[[]], t[[5, "k"]], t[[1, 5]])) {
    label <- deparse(call)
    got <- tryCatch(eval(call, list(t = gt)), error = identity)
    want <- tryCatch(eval(call, list(t = df)), error = identity)
    expect_s3_class(got, "error")
    expect_identical(class(got), class(want), info = label)
    expect_identical(conditionMessage(got), conditionMessage(want), info = label)
    expect_identical(conditionCall(got), call, info = label)
  }
  # an error raised while evaluating the user's own subscript is left alone
  boom <- function() rlang::abort("boom")
  e <- tryCatch(gt[[boom()]], error = identity)
  expect_identical(conditionMessage(e), "boom")
  expect_identical(conditionCall(e), quote(boom()))
})

test_that("the motivating idioms give tibble's answer", {
  skip_if_no_gpu()
  f04_same(function(t) t[which(t$i > 1L), ])
  f04_same(function(t) t[t$l %in% TRUE, c("g", "x")])
  f04_same(function(t) t[nrow(t), ])
  f04_same(function(t) sum(t$x, na.rm = TRUE))
  f04_same(function(t) levels(t$f))
})

test_that("x$col and x[[col]] transfer only the requested column", {
  skip_if_no_gpu()
  one_column <- function(orig) {
    # (before the binding of the same name is replaced)
    force(orig)
    function(ptr, ...) {
      if (gpu_dim(ptr)[2] > 1L) stop("F04: whole table collected")
      orig(ptr, ...)
    }
  }
  local_mocked_bindings(
    gpu_collect = one_column(gpu_collect),
    gpu_head = one_column(gpu_head),
    .package = "cuplyr"
  )
  gt <- tbl_gpu(f04_df)
  rd <- f04_global(function(t) list(t$x, t[["f"]], t[[6]]))
  expected <- list(f04_df$x, f04_df$f, f04_df$d)
  expect_identical(rd(gt), expected)
  expect_identical(rd(dplyr::group_by(gt, g)), expected)
  lzf <- dplyr::filter(as_lazy(gt), i > 1L | is.na(i))
  expect_identical(rd(lzf), lapply(expected, function(v) v[c(2, 3, 4)]))
})

# ---------------------------------------------------------------------------
# `$<-` and `[[<-`

test_that("x$new <- scalar recycles to every row, all types", {
  skip_if_no_gpu()
  f04_same(function(t) { t$z <- 1; t })
  f04_same(function(t) { t$z <- "k"; t })
  f04_same(function(t) { t$z <- NA; t })
  f04_same(function(t) { t$z <- 7L; t }, shapes = c("eager", "lazy_pending", "grouped_lazy"))
  f04_same(function(t) { t$z <- as.Date("2020-02-02"); t }, shapes = c("eager", "lazy", "zero_rows"))
  f04_same(function(t) { t$z <- factor("w", levels = c("v", "w")); t }, shapes = c("eager", "lazy"))
  f04_same(function(t) { t$z <- TRUE; t }, shapes = c("eager", "zero_rows_lazy"))
})

test_that("x$col <- full-length vector adds or replaces in place", {
  skip_if_no_gpu()
  shapes <- c("eager", "lazy", "grouped", "grouped_lazy")
  f04_same(function(t) { t$z <- c(4, 3, 2, 1); t }, shapes = shapes)
  f04_same(function(t) { t$x <- c(10L, NA, 30L, 40L); t }, shapes = shapes)
  f04_same(function(t) { t$s <- c("w", "x", "y", NA); t }, shapes = shapes)
  f04_same(function(t) { t$d <- as.Date("2021-05-05") + 0:3; t }, shapes = shapes)
  f04_same(function(t) { t$f <- factor(c("b", "a", NA, "b")); t }, shapes = shapes)
  f04_same(function(t) { t$l <- c(FALSE, FALSE, NA, TRUE); t }, shapes = shapes)
})

test_that("x$col <- vector on a lazy table with pending ops uses the post-op row count", {
  skip_if_no_gpu()
  # the pending filter keeps 3 of 4 rows
  f04_same(function(t) { t$z <- c(7, 8, 9); t }, shapes = c("lazy_pending", "eager_filtered"))
  f04_same(function(t) { t$z <- c(1, 2, 3, 4); t }, shapes = c("lazy_pending", "eager_filtered"),
           same_message = FALSE)
  f04_same(function(t) { t$z <- c(7, 8, 9); t$z }, shapes = c("lazy_pending", "eager_filtered"))
})

test_that("x[[name]] <- and x[[position]] <- follow tibble", {
  skip_if_no_gpu()
  shapes <- c("eager", "lazy", "grouped")
  f04_same(function(t) { t[["z"]] <- 2.5; t }, shapes = shapes)
  f04_same(function(t) { t[["i"]] <- c(9L, 8L, 7L, 6L); t }, shapes = shapes)
  f04_same(function(t) { t[[2]] <- 99; t }, shapes = shapes)
  f04_same(function(t) { t[[8]] <- c("a", "b", "c", "d"); t }, shapes = shapes)
  f04_same(function(t) { t[[10]] <- 1; t }, shapes = shapes, same_message = FALSE)
})

test_that("assigning NULL drops a column, or does nothing if it is absent", {
  skip_if_no_gpu()
  shapes <- c("eager", "lazy", "lazy_pending", "grouped")
  f04_same(function(t) { t$s <- NULL; t }, shapes = shapes)
  f04_same(function(t) { t[["f"]] <- NULL; t }, shapes = shapes)
  f04_same(function(t) { t[[3]] <- NULL; t }, shapes = shapes)
  f04_same(function(t) { t$zz <- NULL; t }, shapes = shapes)
})

test_that("assignment keeps groups and .drop, regroups on a group column, drops a removed one", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    prep <- function(t) dplyr::group_by(t, g, .drop = FALSE)
    oracle <- prep(tibble::as_tibble(f04_df))
    gpu <- prep(tbl_gpu(f04_df, lazy = lazy))
    for (fn in list(
      function(t) { t$z <- 1; t },
      function(t) { t$g <- c("q", "q", "r", "q"); t },
      function(t) { t$g <- NULL; t },
      function(t) { t$z <- factor(c("u", "v", "u", "v")); t$d2 <- as.Date("2024-01-01") + 0:3; t },
      # length-one values, in place and new
      function(t) { t$x <- 7L; t$b <- TRUE; t$s <- "q"; t$f <- 1L; t$i <- 2.5; t }
    )) {
      fn <- f04_global(fn)
      o <- fn(oracle)
      r <- fn(gpu)
      expect_identical(dplyr::group_vars(r), dplyr::group_vars(o))
      expect_identical(dplyr::group_by_drop_default(r), dplyr::group_by_drop_default(o))
      expect_identical(dplyr::n_groups(r), dplyr::n_groups(o))
      expect_identical(tibble::as_tibble(dplyr::ungroup(collect(r))), tibble::as_tibble(dplyr::ungroup(o)))
    }
  }
})

test_that("a length-one or NULL assignment extends a lazy plan instead of running it", {
  skip_if_no_gpu()
  executed <- 0L
  orig <- lower_and_execute
  local_mocked_bindings(
    lower_and_execute = function(...) {
      executed <<- executed + 1L
      orig(...)
    },
    .package = "cuplyr"
  )
  prep <- f04_shapes$lazy_pending$prep
  lz <- prep(as_lazy(tbl_gpu(f04_df)))
  set <- f04_global(function(t) { t$z <- 5L; t[["w"]] <- "k"; t$s <- NULL; t })
  out <- set(lz)
  expect_identical(executed, 0L)
  expect_true(has_pending_ops(out))
  expect_identical(tibble::as_tibble(collect(out)), set(prep(tibble::as_tibble(f04_df))))
})

test_that("assigning to a field-named column from user code edits the column only", {
  skip_if_no_gpu()
  fn <- function(t) { t$groups <- 0; t[["ptr"]] <- NULL; t }
  f04_same(fn, shapes = c("eager", "lazy"), df = f04_fields_df)
  # the metadata field is untouched
  expect_identical(unclass(f04_global(fn)(tbl_gpu(f04_fields_df)))$groups, character())
})

test_that("a table's only column can be replaced, not removed", {
  skip_if_no_gpu()
  f04_same(function(t) { t$a <- c("x", "y"); t }, shapes = c("eager", "lazy"),
           df = data.frame(a = 1:2))
  gt <- tbl_gpu(data.frame(a = 1:2))
  expect_error(f04_global(function(t) { t$a <- NULL; t })(gt), "zero columns")
  expect_identical(names(gt), "a")
})

test_that("dplyr_col_modify() keeps groups and exec_mode", {
  skip_if_no_gpu()
  gd <- dplyr::group_by(as_lazy(tbl_gpu(data.frame(g = c(1L, 2L), x = c(1, 2)))), g, .drop = FALSE)
  out <- dplyr::dplyr_col_modify(gd, list(y = c(5, 6), x = NULL))
  expect_identical(dplyr::group_vars(out), "g")
  expect_false(dplyr::group_by_drop_default(out))
  expect_identical(out$exec_mode, "lazy")
  expect_identical(names(out), c("g", "y"))
})

test_that("assignment on zero-row tables follows tibble", {
  skip_if_no_gpu()
  shapes <- c("zero_rows", "zero_rows_lazy")
  f04_same(function(t) { t$z <- 1; t }, shapes = shapes)
  f04_same(function(t) { t$z <- integer(); t }, shapes = shapes)
  f04_same(function(t) { t$z <- 1:2; t }, shapes = shapes, same_message = FALSE)
})

test_that("assignment errors use tibble's classes", {
  skip_if_no_gpu()
  shapes <- c("eager", "lazy", "grouped")
  f04_same(function(t) { t$z <- 1:2; t }, shapes = shapes, same_message = FALSE)
  f04_same(function(t) { t[["z"]] <- c(1, 2, 3, 4, 5); t }, shapes = shapes, same_message = FALSE)
  f04_same(function(t) { t$z <- mean; t }, shapes = shapes, same_message = FALSE)
})

test_that("assignment does not modify other references to the same table", {
  skip_if_no_gpu()
  gt <- tbl_gpu(f04_df)
  fn <- f04_global(function(t) { t$z <- 1; t$x <- NULL; t })
  out <- fn(gt)
  expect_identical(names(gt), names(f04_df))
  expect_identical(tibble::as_tibble(collect(gt)), tibble::as_tibble(f04_df))
  expect_identical(names(out), c(setdiff(names(f04_df), "x"), "z"))
})

test_that("assigning a data frame or matrix column errors loudly", {
  skip_if_no_gpu()
  gt <- tbl_gpu(f04_df)
  expect_error(f04_global(function(t) { t$z <- data.frame(a = 1:4); t })(gt))
  expect_error(f04_global(function(t) { t$z <- matrix(1:8, ncol = 2); t })(gt))
  expect_identical(tibble::as_tibble(collect(gt)), tibble::as_tibble(f04_df))
})

test_that("cell assignment errors loudly, pointing at mutate(), and leaves x intact", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f04_df, lazy = lazy)
    fns <- list(
      function(t) { t[1, "x"] <- 5; t },
      function(t) { t[1:2, ] <- 0; t },
      function(t) { t[[2, "x"]] <- 5; t },
      function(t) { t[] <- 0; t },
      function(t) { t[, ] <- 0; t },
      # f04_df has as many columns as an uploaded data.frame's tbl_gpu has
      # internal fields: is.na() must not answer about those
      function(t) { t[is.na(t)] <- 0; t },
      function(t) { t[matrix(c(TRUE, FALSE), 4L, 7L)] <- 0; t }
    )
    for (fn in fns) {
      fn <- f04_global(fn)
      expect_error(fn(gt), "mutate\\(\\)", info = paste(deparse(body(fn)), collapse = " "))
    }
    expect_error(is.na(gt), class = "cuplyr_error_unsupported_base")
    expect_error(anyNA(gt), class = "cuplyr_error_unsupported_base")
    # A logical column subscript of the wrong length is tibble's error.
    expect_error(f04_global(function(t) { t[c(TRUE, FALSE)] <- 0; t })(gt),
                 class = "vctrs_error_subscript")
    expect_true(is_tbl_gpu(gt))
    expect_identical(tibble::as_tibble(collect(gt)), tibble::as_tibble(f04_df))
  }
})

test_that("whole-column `[<-` matches tibble and leaves x intact", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f04_df, lazy = lazy)
    fns <- list(
      function(t) { t["z"] <- 1; t },
      function(t) { t[, "x"] <- 0; t },
      function(t) { t[c("x", "i")] <- list(1, 2L); t },
      function(t) { t["x"] <- NULL; t }
    )
    for (fn in fns) {
      fn <- f04_global(fn)
      expect_identical(tibble::as_tibble(collect(fn(gt))), tibble::as_tibble(fn(f04_df)),
                       info = paste(deparse(body(fn)), collapse = " "))
    }
    expect_identical(tibble::as_tibble(collect(gt)), tibble::as_tibble(f04_df))
  }
})

test_that("[[ and [[<- evaluate the subscript once, in the caller's frame", {
  skip_if_no_gpu()
  df <- data.frame(x = 1:3, y = 4:6)
  oracle <- tibble::as_tibble(df)
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(df, lazy = lazy)
    f <- f04_global(function(tbls) { nm <- "x"; lapply(tbls, `[[`, nm) })
    expect_identical(f(list(gt)), f(list(oracle)))
    g <- f04_global(function(tbls, col) vapply(tbls, `[[`, integer(3), col))
    expect_identical(g(list(gt), "x"), g(list(oracle), "x"))
    h <- f04_global(function(t, ...) t[[...]])
    expect_identical(h(gt, "y"), h(oracle, "y"))
    s <- f04_global(function(tbls, v) lapply(tbls, `[[<-`, "x", value = v))
    expect_identical(
      tibble::as_tibble(collect(s(list(gt), 0L)[[1]])),
      s(list(oracle), 0L)[[1]]
    )

    calls <- 0L
    nxt <- function() { calls <<- calls + 1L; c("x", "y")[[calls]] }
    expect_identical(gt[[nxt()]], df$x)
    expect_identical(calls, 1L)
    calls <- 0L
    t2 <- gt
    t2[[nxt()]] <- 0L
    expect_identical(calls, 1L)
    expect_identical(tibble::as_tibble(collect(t2)), tibble::tibble(x = c(0L, 0L, 0L), y = 4:6))
  }
})

test_that("assignment keeps `...N` column names exactly as tibble does", {
  skip_if_no_gpu()
  f04_same(function(t) { t[[3]] <- 5:6; t$a <- 0L; t }, shapes = c("eager", "lazy"),
           df = data.frame(a = 1:2, b = 3:4))
  df2 <- setNames(data.frame(3:4, 1:2), c("b", "...1"))
  f04_same(function(t) { t$z <- 0; t }, shapes = c("eager", "lazy"), df = df2)
  f04_same(function(t) { t[["...1"]] <- c(9L, 8L); t }, shapes = c("eager", "lazy"), df = df2)
  f04_same(function(t) { t$b <- NULL; t }, shapes = c("eager", "lazy"), df = df2)
  df3 <- setNames(data.frame(3:4, 1:2, 5:6), c("b", "...1", "...7"))
  f04_same(function(t) { t$z <- c(1, 2); t[["...7"]] <- 0L; t$b <- NULL; t },
           shapes = c("eager", "lazy"), df = df3)
  expect_identical(
    tibble::as_tibble(collect(dplyr::dplyr_col_modify(tbl_gpu(df3), list(z = 9L)))),
    dplyr::dplyr_col_modify(tibble::as_tibble(df3), list(z = 9L))
  )
})
