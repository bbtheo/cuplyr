# #112: a filter above a join pushes its side-only conditions into the join's
# inputs for every relationship, not only `relationship = "many-to-many"`.
# dplyr checks the relationship (its many-to-many warning, the one-to-one /
# one-to-many / many-to-one errors) and `unmatched = "error"` on the join keys
# of the full inputs, before the filter runs, so the warning or error must stay
# exactly dplyr's (text, row numbers, class) on inputs where the filter would
# remove the offending rows. A join that states a relationship or
# `unmatched = "error"` stays in the lazy plan instead of running at the verb.
# Helpers f35_inputs()/f35_expect_parity() are in helper-parity-F35.R,
# pq_write() in helper-parity-F85.R.

# x: key 1 twice (rows 1-2), an unmatched key 3 (row 4) and an NA key (row 5).
# y: key 1 twice (rows 2-3), an unmatched key 4 (row 4).
# A default join warns many-to-many (x row 1, y row 2); the filters used below
# remove every offending row before the join when pushed.
p112_x <- tibble::tibble(k = c(1L, 1L, 2L, 3L, NA), a = c(1, 2, 30, 40, 50),
                         g = c("u", "u", "v", "v", "w"))
p112_y <- tibble::tibble(k = c(2L, 1L, 1L, 4L), b = c("p", "q", "r", "s"),
                         w = c(10, 20, 30, 40))

# Every condition an expression signals, the value or the error.
p112_conditions <- function(expr) {
  warnings <- list()
  error <- NULL
  value <- withCallingHandlers(
    tryCatch(expr, error = function(e) {
      error <<- e
      NULL
    }),
    warning = function(w) {
      warnings[[length(warnings) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }
  )
  list(value = value, warnings = warnings, error = error)
}

p112_join_class <- function(cnd) {
  cls <- class(cnd)
  cls[startsWith(cls, "dplyr_")][1L]
}

# `fn` on tibbles (dplyr) and on GPU tables in each mode, collected: the same
# error (class and message), the same warnings (count; class and message of
# dplyr's join warnings; message of the others) and, without an error, the
# same result.
p112_expect_same_conditions <- function(tables, fn, modes = c("lazy", "mixed", "eager"),
                                        arrange_by = NULL) {
  want <- p112_conditions(do.call(fn, unname(f35_inputs(tables, "dplyr"))))
  # an error of dplyr's that is not a join condition (a function the test run
  # can't see, a typo) would be matched by the identical error on the GPU side
  # and pass without comparing anything
  if (!is.null(want$error)) {
    expect_false(is.na(p112_join_class(want$error)),
                 info = paste("dplyr's error is not a join condition:",
                              conditionMessage(want$error)))
  }
  for (m in modes) {
    got <- p112_conditions(collect(do.call(fn, unname(f35_inputs(tables, m)))))
    if (is.null(want$error)) {
      expect_null(got$error, info = paste("error", m))
    } else {
      expect_false(is.null(got$error), info = paste("error", m))
      if (!is.null(got$error)) {
        expect_identical(p112_join_class(got$error), p112_join_class(want$error),
                         info = paste("error class", m))
        expect_identical(conditionMessage(got$error), conditionMessage(want$error),
                         info = paste("error message", m))
      }
    }
    expect_identical(length(got$warnings), length(want$warnings),
                     info = paste("warning count", m))
    if (length(got$warnings) == length(want$warnings)) {
      for (i in seq_along(want$warnings)) {
        ww <- want$warnings[[i]]
        gw <- got$warnings[[i]]
        if (inherits(ww, "dplyr_warning_join")) {
          expect_identical(p112_join_class(gw), p112_join_class(ww),
                           info = paste("warning class", m, i))
          expect_identical(conditionMessage(gw), conditionMessage(ww),
                           info = paste("warning message", m, i))
        }
      }
    }
    if (is.null(want$error) && is.null(got$error)) {
      expect_equal(oracle_normalize(got$value, arrange_by),
                   oracle_normalize(want$value, arrange_by),
                   info = paste("values", m))
    }
  }
}

# Where do filters sit relative to the topmost join after optimize_ast()?
# NULL when the plan holds no join (it ran at the verb).
p112_plan <- function(tbl) {
  node <- optimize_ast(.subset2(tbl, "lazy_ops"))
  above <- character()
  while (!is.null(node) && node$type != "join") {
    above <- c(above, node$type)
    node <- node$input
  }
  if (is.null(node)) return(NULL)
  has_filter <- function(n) {
    while (!is.null(n)) {
      if (n$type == "filter") return(TRUE)
      if (n$type == "join") return(FALSE)
      n <- n$input
    }
    FALSE
  }
  list(above = "filter" %in% above,
       left = has_filter(node$left),
       right = has_filter(node$right))
}

# ---- the plan: side-only conditions go into each input ----------------------

test_that("a default inner_join() pushes each side's conditions into its input", {
  skip_if_no_gpu()
  lx <- tbl_gpu(p112_x, lazy = TRUE)
  ly <- tbl_gpu(p112_y, lazy = TRUE)
  p <- p112_plan(inner_join(lx, ly, by = "k") |> filter(a > 5, b != "q"))
  expect_equal(p, list(above = FALSE, left = TRUE, right = TRUE))
  # a condition on both sides stays above, the side-only ones still move
  p <- p112_plan(inner_join(lx, ly, by = "k") |> filter(a > 5, a < w))
  expect_equal(p, list(above = TRUE, left = TRUE, right = FALSE))
})

test_that("a default left_join() pushes its x-side conditions, right_join() its y-side ones", {
  skip_if_no_gpu()
  lx <- tbl_gpu(p112_x, lazy = TRUE)
  ly <- tbl_gpu(p112_y, lazy = TRUE)
  p <- p112_plan(left_join(lx, ly, by = "k") |> filter(a > 5, b != "q"))
  expect_equal(p, list(above = TRUE, left = TRUE, right = FALSE))
  p <- p112_plan(right_join(lx, ly, by = "k") |> filter(a > 5, b != "q"))
  expect_equal(p, list(above = TRUE, left = FALSE, right = TRUE))
  # full_join(): nothing is pushed
  p <- p112_plan(full_join(lx, ly, by = "k") |> filter(a > 5, b != "q"))
  expect_equal(p, list(above = TRUE, left = FALSE, right = FALSE))
})

test_that("a stated relationship or unmatched = 'error' stays lazy and pushes too", {
  skip_if_no_gpu()
  lx <- tbl_gpu(p112_x, lazy = TRUE)
  ly <- tbl_gpu(p112_y, lazy = TRUE)
  joins <- list(
    function() inner_join(lx, ly, by = "k", relationship = "one-to-one"),
    function() inner_join(lx, ly, by = "k", relationship = "one-to-many"),
    function() inner_join(lx, ly, by = "k", relationship = "many-to-one"),
    function() inner_join(lx, ly, by = "k", unmatched = "error"),
    function() inner_join(lx, ly, by = "k", relationship = "many-to-one", unmatched = "error")
  )
  for (i in seq_along(joins)) {
    # nothing runs at the verb (the data here fails every one of these checks)
    expect_no_condition(j <- joins[[i]](), class = "cuplyr_plan_break")
    expect_true(has_pending_ops(j), info = i)
    expect_true(is_lazy(j), info = i)
    p <- p112_plan(filter(j, a > 5, b != "q"))
    expect_equal(p, list(above = FALSE, left = TRUE, right = TRUE), info = i)
  }
  # the left join's check moves no y-side condition
  j <- left_join(lx, ly, by = "k", relationship = "many-to-one")
  expect_true(has_pending_ops(j))
  expect_equal(p112_plan(filter(j, a > 5, b != "q")),
               list(above = TRUE, left = TRUE, right = FALSE))
})

test_that("multiple = 'first' with a stated relationship keeps the y side whole", {
  skip_if_no_gpu()
  lx <- tbl_gpu(p112_x, lazy = TRUE)
  ly <- tbl_gpu(p112_y, lazy = TRUE)
  p <- p112_plan(inner_join(lx, ly, by = "k", multiple = "first", relationship = "one-to-many") |>
                   filter(a > 5, b != "q"))
  expect_equal(p, list(above = TRUE, left = TRUE, right = FALSE))
})

test_that("relationship = 'many-to-many' still pushes both sides", {
  skip_if_no_gpu()
  lx <- tbl_gpu(p112_x, lazy = TRUE)
  ly <- tbl_gpu(p112_y, lazy = TRUE)
  p <- p112_plan(inner_join(lx, ly, by = "k", relationship = "many-to-many") |>
                   filter(a > 5, b != "q"))
  expect_equal(p, list(above = FALSE, left = TRUE, right = TRUE))
})

test_that("a side built with steps the check can read twice still receives its conditions", {
  skip_if_no_gpu()
  lx <- tbl_gpu(p112_x, lazy = TRUE) |> mutate(a2 = a * 2) |> select(k, a, a2) |>
    rename(kk = k)
  ly <- tbl_gpu(p112_y, lazy = TRUE) |> filter(w > 0)
  p <- p112_plan(inner_join(lx, ly, by = c(kk = "k")) |> filter(a2 > 5, b != "q"))
  expect_equal(p, list(above = FALSE, left = TRUE, right = TRUE))
})

# ---- the warning and the errors are dplyr's, from the full inputs -----------

test_that("the many-to-many warning names the full inputs' rows", {
  skip_if_no_gpu()
  for (fn in list(
    function(x, y) inner_join(x, y, by = "k") |> filter(a > 5, b != "q"),
    function(x, y) left_join(x, y, by = "k") |> filter(a > 5),
    function(x, y) right_join(x, y, by = "k") |> filter(b != "q"),
    function(x, y) inner_join(x, y, by = "k") |> filter(a > 100),
    function(x, y) inner_join(x, y, by = "k") |> filter(b == "s")
  )) {
    p112_expect_same_conditions(list(p112_x, p112_y), fn)
  }
})

test_that("the warning comes once, with the result dplyr gives", {
  skip_if_no_gpu()
  lx <- tbl_gpu(p112_x, lazy = TRUE)
  ly <- tbl_gpu(p112_y, lazy = TRUE)
  got <- p112_conditions(collect(inner_join(lx, ly, by = "k") |> filter(a > 5, b != "q")))
  expect_length(got$warnings, 1L)
  expect_s3_class(got$warnings[[1L]], "dplyr_warning_join_relationship_many_to_many")
})

test_that("NA keys: na_matches = 'na' warns from the NA rows, 'never' does not", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(NA, NA, 1L, 2L), a = c(1, 2, 3, 4))
  y <- tibble::tibble(k = c(1L, NA, NA), b = c("p", "q", "r"))
  p112_expect_same_conditions(list(x, y), function(x, y) {
    inner_join(x, y, by = "k") |> filter(a > 2, b == "p")
  })
  p112_expect_same_conditions(list(x, y), function(x, y) {
    inner_join(x, y, by = "k", na_matches = "never") |> filter(a > 2, b == "p")
  })
  p112_expect_same_conditions(list(x, y), function(x, y) {
    inner_join(x, y, by = "k", na_matches = "never", relationship = "one-to-one") |>
      filter(a > 2, b == "p")
  })
})

test_that("NaN keys match each other and not NA, in the check too", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(1, NaN, NA, NaN, 2), a = c(1, 2, 3, 4, 50))
  y <- tibble::tibble(k = c(NaN, NA, 1, NaN), b = c("p", "q", "r", "s"))
  # (one-to-one is left out here: with both sides failing it, which side
  # dplyr names is a separate, pre-existing question)
  for (rel in list(NULL, "many-to-one", "one-to-many")) {
    p112_expect_same_conditions(list(x, y), function(x, y) {
      inner_join(x, y, by = "k", relationship = rel) |> filter(a > 10, b == "r")
    })
  }
  # y's keys are distinct, x's are not: only the relationships that look at
  # x's duplicates fail
  y1 <- tibble::tibble(k = c(NaN, NA, 1), b = c("p", "q", "r"))
  for (rel in list(NULL, "many-to-one", "one-to-many", "one-to-one")) {
    p112_expect_same_conditions(list(x, y1), function(x, y) {
      inner_join(x, y, by = "k", relationship = rel) |> filter(a > 10, b == "r")
    })
  }
})

test_that("relationship errors report the full inputs' rows", {
  skip_if_no_gpu()
  for (rel in c("one-to-one", "one-to-many", "many-to-one")) {
    for (fn in list(
      function(x, y) inner_join(x, y, by = "k", relationship = rel) |> filter(a > 5, b != "q"),
      function(x, y) left_join(x, y, by = "k", relationship = rel) |> filter(a > 5),
      function(x, y) right_join(x, y, by = "k", relationship = rel) |> filter(b != "q")
    )) {
      p112_expect_same_conditions(list(p112_x, p112_y), fn)
    }
  }
})

test_that("a relationship that holds gives dplyr's result with filters pushed", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(3L, 1L, 2L, 4L), a = c(1, 2, 3, 4))
  y <- tibble::tibble(k = c(1L, 2L, 3L), b = c("p", "q", "r"))
  for (rel in c("one-to-one", "many-to-one", "one-to-many", "many-to-many")) {
    f35_expect_parity(list(x, y), function(x, y) {
      inner_join(x, y, by = "k", relationship = rel) |> filter(a > 1, b != "q")
    })
    f35_expect_parity(list(x, y), function(x, y) {
      left_join(x, y, by = "k", relationship = rel) |> filter(a > 1)
    })
  }
})

test_that("unmatched = 'error' reports the full inputs' rows", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(1L, 2L, 3L, 4L), a = c(1, 2, 30, 40))
  y <- tibble::tibble(k = c(2L, 1L, 5L), b = c("p", "q", "s"))
  for (fn in list(
    # x row 3 has no match; the filter removes it
    function(x, y) inner_join(x, y, by = "k", unmatched = "error") |> filter(a < 25),
    # y row 3 is not matched; the filter removes it
    function(x, y) inner_join(x, y, by = "k", unmatched = c("drop", "error")) |> filter(b != "s"),
    function(x, y) left_join(x, y, by = "k", unmatched = "error") |> filter(a < 25),
    # every y row below is matched by the full x, not by the rows the filter keeps
    function(x, y) left_join(x, filter(y, k < 5L), by = "k", unmatched = "error") |>
      filter(a > 25),
    function(x, y) right_join(x, y, by = "k", unmatched = "error") |> filter(b != "s"),
    # the relationship is checked before unmatched rows
    function(x, y) inner_join(x, y, by = "k", unmatched = "error", relationship = "one-to-one") |>
      filter(a < 25, b != "s")
  )) {
    p112_expect_same_conditions(list(x, y), fn)
  }
  # both checks hold: dplyr's result
  x2 <- tibble::tibble(k = c(1L, 2L), a = c(1, 2))
  y2 <- tibble::tibble(k = c(2L, 1L), b = c("p", "q"))
  f35_expect_parity(list(x2, y2), function(x, y) {
    inner_join(x, y, by = "k", unmatched = "error", relationship = "one-to-one") |>
      filter(a > 1, b != "q")
  })
})

test_that("multiple = 'first' with a relationship checks the kept matches", {
  skip_if_no_gpu()
  for (rel in c("one-to-many", "many-to-one", "one-to-one")) {
    p112_expect_same_conditions(list(p112_x, p112_y), function(x, y) {
      inner_join(x, y, by = "k", multiple = "first", relationship = rel) |> filter(a > 5)
    })
  }
})

test_that("row numbers count the rows of each side's own plan", {
  skip_if_no_gpu()
  for (fn in list(
    # a filter written below the join: the rows dplyr's join sees are its rows
    function(x, y) filter(x, a > 1) |> inner_join(y, by = "k") |> filter(a > 5, b != "q"),
    function(x, y) inner_join(filter(x, a > 1), y, by = "k", relationship = "many-to-one") |>
      filter(a > 5, b != "q"),
    # columns renamed and computed below the join
    function(x, y) mutate(x, a2 = a * 2) |> rename(kk = k) |>
      inner_join(y, by = c(kk = "k")) |> filter(a2 > 5, b != "q"),
    function(x, y) mutate(x, a2 = a * 2) |>
      inner_join(y, by = "k", relationship = "one-to-many") |> filter(a2 > 5)
  )) {
    p112_expect_same_conditions(list(p112_x, p112_y), fn)
  }
})

test_that("grouped and zero-row inputs give dplyr's result and conditions", {
  skip_if_no_gpu()
  p112_expect_same_conditions(list(p112_x, p112_y), function(x, y) {
    group_by(x, g) |> inner_join(y, by = "k") |> filter(a > 5, b != "q")
  })
  p112_expect_same_conditions(list(p112_x, p112_y), function(x, y) {
    group_by(x, g) |> left_join(y, by = "k", relationship = "many-to-one") |> filter(a > 5)
  })
  x0 <- p112_x[0, ]
  p112_expect_same_conditions(list(x0, p112_y), function(x, y) {
    inner_join(x, y, by = "k") |> filter(a > 5, b != "q")
  })
  p112_expect_same_conditions(list(x0, p112_y), function(x, y) {
    inner_join(x, y, by = "k", unmatched = c("drop", "error")) |> filter(b != "q")
  })
})

test_that("key casts, non-equi and rolling joins keep dplyr's checks", {
  skip_if_no_gpu()
  # integer x key against a double y key
  yd <- dplyr::mutate(p112_y, k = as.double(k))
  for (rel in list(NULL, "many-to-one", "one-to-many")) {
    p112_expect_same_conditions(list(p112_x, yd), function(x, y) {
      inner_join(x, y, by = "k", relationship = rel) |> filter(a > 5, b != "q")
    })
  }
  # non-equi: dplyr checks only a stated relationship
  xn <- tibble::tibble(k = c(1L, 5L, 9L), a = c(1, 2, 3))
  yn <- tibble::tibble(lo = c(0L, 4L, 4L), b = c("p", "q", "r"))
  # (x rows 2-3 match y rows 2-3 too; the filters keep x row 1 and y row 1)
  for (rel in list(NULL, "many-to-one", "one-to-one")) {
    p112_expect_same_conditions(list(xn, yn), function(x, y) {
      inner_join(x, y, by = dplyr::join_by(k >= lo), relationship = rel) |> filter(a < 2, b == "p")
    })
  }
  # rolling: only x-side conditions may move
  p112_expect_same_conditions(list(xn, yn), function(x, y) {
    inner_join(x, y, by = dplyr::join_by(closest(k >= lo)), relationship = "one-to-one") |>
      filter(a < 2)
  })
  # every y row is matched by the full x, not by x row 1 alone
  p112_expect_same_conditions(list(xn, yn), function(x, y) {
    left_join(x, y, by = dplyr::join_by(closest(k >= lo)), unmatched = "error") |> filter(a < 2)
  })
})

test_that("a side whose steps warn when run still warns once", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(1L, 1L, 2L), i = c(.Machine$integer.max, 1L, 2L),
                      a = c(1, 2, 30))
  y <- p112_y
  want <- p112_conditions(
    x |> mutate(s = i + 1L) |> inner_join(y, by = "k") |> filter(a > 5)
  )
  got <- p112_conditions(collect(
    tbl_gpu(x, lazy = TRUE) |> mutate(s = i + 1L) |> inner_join(tbl_gpu(y, lazy = TRUE), by = "k") |>
      filter(a > 5)
  ))
  overflow <- function(ws) sum(vapply(ws, function(w) grepl("integer overflow", conditionMessage(w)), NA))
  m2m <- function(ws) sum(vapply(ws, inherits, NA, "dplyr_warning_join_relationship_many_to_many"))
  expect_identical(overflow(got$warnings), overflow(want$warnings))
  expect_identical(m2m(got$warnings), m2m(want$warnings))
  expect_equal(oracle_normalize(got$value), oracle_normalize(want$value))
})

test_that("a self-join warns once", {
  skip_if_no_gpu()
  p112_expect_same_conditions(list(p112_x), function(x) {
    inner_join(x, x, by = "k") |> filter(a.x > 1, a.y < 50)
  })
  p112_expect_same_conditions(list(p112_x), function(x) {
    inner_join(x, x, by = "k", relationship = "one-to-one") |> filter(a.x > 1)
  })
})

test_that("a stated relationship's error comes at collect() with dplyr's text", {
  skip_if_no_gpu()
  lx <- tbl_gpu(p112_x, lazy = TRUE)
  ly <- tbl_gpu(p112_y, lazy = TRUE)
  j <- inner_join(lx, ly, by = "k", relationship = "many-to-one")
  want <- tryCatch(inner_join(p112_x, p112_y, by = "k", relationship = "many-to-one"),
                   error = identity)
  got <- tryCatch(collect(j), error = identity)
  expect_s3_class(got, "dplyr_error_join_relationship_many_to_one")
  expect_identical(conditionMessage(got), conditionMessage(want))
  # compute() too
  expect_error(compute(j), class = "dplyr_error_join_relationship_many_to_one")
})

# ---- parquet: the filter reaches each reader ------------------------------

p112_parquet_frames <- function() {
  set.seed(112)
  n <- 20000L
  fl <- data.frame(carrier = sample(sprintf("C%02d", 1:20), n, TRUE),
                   distance = sample(100:3000, n, TRUE),
                   air_time = round(runif(n, 30, 400), 2))
  fl <- fl[order(fl$distance), ]
  rownames(fl) <- NULL
  # (the first two rows share a carrier, so with a duplicated C01 in y the
  # first x row and y row that match several rows are row 1 of each)
  fl$carrier[1:2] <- "C01"
  cr <- data.frame(carrier = sprintf("C%02d", 1:20), founded = 1910L + 1:20)
  list(fl = fl, cr = cr)
}

test_that("explain() shows each side's condition in its parquet reader", {
  skip_if_no_gpu()
  d <- p112_parquet_frames()
  f1 <- pq_write(d$fl, row_group_size = 2000L)
  f2 <- pq_write(d$cr)
  q <- function(...) {
    read_parquet_gpu(f1, lazy = TRUE) |>
      inner_join(read_parquet_gpu(f2, lazy = TRUE), by = "carrier", ...) |>
      filter(distance > 2800L, founded < 1925L)
  }
  for (args in list(list(), list(relationship = "many-to-one"),
                    list(relationship = "one-to-one"), list(unmatched = "error"))) {
    out <- utils::capture.output(explain(do.call(q, args)))
    info <- paste(deparse(args), collapse = "")
    expect_true(any(grepl("reader filter: distance > 2800L", out, fixed = TRUE)), info = info)
    expect_true(any(grepl("reader filter: founded < 1925L", out, fixed = TRUE)), info = info)
    # the join step is printed as written, and says its check reads the
    # unfiltered inputs
    expect_false(any(grepl("many-to-many", out, fixed = TRUE)), info = info)
    if (length(args) > 0L) {
      expect_true(any(grepl(paste0(names(args), " = \"", args[[1L]], "\""), out, fixed = TRUE)),
                  info = info)
    }
    expect_true(any(grepl("unfiltered", out, fixed = TRUE)), info = info)
  }
  # many-to-many checks nothing: no such line
  out <- utils::capture.output(explain(q(relationship = "many-to-many")))
  expect_true(any(grepl("reader filter: distance > 2800L", out, fixed = TRUE)))
  expect_false(any(grepl("unfiltered", out, fixed = TRUE)))
})

test_that("parquet inputs give dplyr's result, warning and errors", {
  skip_if_no_gpu()
  d <- p112_parquet_frames()
  # a duplicated carrier in y, in the last row: the many-to-many warning and
  # the many-to-one error name it, and founded < 1925L removes it
  cr_dup <- rbind(d$cr, data.frame(carrier = "C01", founded = 1990L))
  f1 <- pq_write(d$fl, row_group_size = 2000L)
  f2 <- pq_write(d$cr)
  f3 <- pq_write(cr_dup)
  want_ok <- dplyr::inner_join(tibble::as_tibble(d$fl), tibble::as_tibble(d$cr), by = "carrier") |>
    dplyr::filter(distance > 2800L, founded < 1925L)
  for (rel in list(NULL, "many-to-one")) {
    got <- read_parquet_gpu(f1, lazy = TRUE) |>
      inner_join(read_parquet_gpu(f2, lazy = TRUE), by = "carrier", relationship = rel) |>
      filter(distance > 2800L, founded < 1925L) |>
      collect()
    expect_equal(oracle_normalize(got), oracle_normalize(want_ok))
  }
  for (rel in list(NULL, "many-to-one")) {
    want <- p112_conditions(
      dplyr::inner_join(tibble::as_tibble(d$fl), tibble::as_tibble(cr_dup), by = "carrier",
                        relationship = rel) |>
        dplyr::filter(distance > 2800L, founded < 1925L)
    )
    got <- p112_conditions(
      read_parquet_gpu(f1, lazy = TRUE) |>
        inner_join(read_parquet_gpu(f3, lazy = TRUE), by = "carrier", relationship = rel) |>
        filter(distance > 2800L, founded < 1925L) |>
        collect()
    )
    if (is.null(want$error)) {
      expect_null(got$error)
      expect_identical(length(got$warnings), length(want$warnings))
      expect_identical(conditionMessage(got$warnings[[1L]]), conditionMessage(want$warnings[[1L]]))
      expect_equal(oracle_normalize(got$value), oracle_normalize(want$value))
    } else {
      expect_s3_class(got$error, class(want$error)[[1L]])
      expect_identical(conditionMessage(got$error), conditionMessage(want$error))
    }
  }
})

test_that("a parquet side whose read rounds values warns once", {
  skip_if_no_gpu()
  path <- pq_fixture("arrow_precision.parquet")
  keys <- suppressWarnings(collect(read_parquet_gpu(path, lazy = FALSE)))
  y <- tbl_gpu(tibble::tibble(t = keys$t, z = seq_along(keys$t)), lazy = TRUE)
  got <- p112_conditions(collect(
    read_parquet_gpu(path, lazy = TRUE) |> inner_join(y, by = "t") |> filter(dec > 1, z > 0L)
  ))
  expect_null(got$error)
  expect_identical(
    sum(vapply(got$warnings, inherits, NA, "cuplyr_warning_collect_precision")), 1L
  )
})
