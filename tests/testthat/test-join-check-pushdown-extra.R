# #112: more shapes of the join check run on the unfiltered keys (the acceptance
# tests are in test-parity-112-join-pushdown.R). Helpers f35_inputs() is in
# helper-parity-F35.R.

# The error (class, message) and the warnings (class, message) an expression
# signals, and its value.
jc_conditions <- function(expr) {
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

# `fn` on tibbles (dplyr) and on lazy, mixed and eager GPU tables, collected:
# the same error, warnings and result.
jc_expect_same <- function(tables, fn) {
  want <- jc_conditions(do.call(fn, unname(f35_inputs(tables, "dplyr"))))
  for (m in c("lazy", "mixed", "eager")) {
    got <- jc_conditions(collect(do.call(fn, unname(f35_inputs(tables, m)))))
    expect_identical(class(got$error), class(want$error), info = m)
    expect_identical(conditionMessage(got$error %||% simpleError("")),
                     conditionMessage(want$error %||% simpleError("")), info = m)
    expect_identical(vapply(got$warnings, conditionMessage, ""),
                     vapply(want$warnings, conditionMessage, ""), info = m)
    if (is.null(want$error) && is.null(got$error)) {
      expect_equal(oracle_normalize(got$value), oracle_normalize(want$value), info = m)
    }
  }
}

# The plan-break notices an expression signals.
jc_breaks <- function(expr) {
  got <- list()
  withCallingHandlers(expr, cuplyr_plan_break = function(cnd) got[[length(got) + 1L]] <<- cnd)
  got
}

# Where do filters sit relative to the topmost join after optimize_ast()?
jc_plan <- function(tbl) {
  node <- optimize_ast(.subset2(tbl, "lazy_ops"))
  above <- character()
  while (node$type != "join") {
    above <- c(above, node$type)
    node <- node$input
  }
  has_filter <- function(n) {
    while (!is.null(n)) {
      if (n$type == "filter") return(TRUE)
      if (n$type == "join") return(FALSE)
      n <- n$input
    }
    FALSE
  }
  list(above = "filter" %in% above, left = has_filter(node$left), right = has_filter(node$right))
}

jc_x <- tibble::tibble(k1 = c(1L, 1L, 2L, 3L), k2 = c("a", "b", "a", "a"), a = c(1, 2, 30, 40))
jc_y <- tibble::tibble(k1 = c(1L, 1L, 2L, 4L), k2 = c("a", "a", "a", "b"), b = c(10, 20, 30, 40))

test_that("two filters in a row keep the first push's check", {
  skip_if_no_gpu()
  for (rel in list(NULL, "many-to-one", "one-to-one")) {
    jc_expect_same(list(jc_x, jc_y), function(x, y) {
      inner_join(x, y, by = c("k1", "k2"), relationship = rel) |>
        filter(a > 5) |> filter(b < 100, a < 50)
    })
  }
  lx <- tbl_gpu(jc_x, lazy = TRUE)
  ly <- tbl_gpu(jc_y, lazy = TRUE)
  node <- optimize_ast(.subset2(
    inner_join(lx, ly, by = c("k1", "k2"), relationship = "many-to-one") |>
      filter(a > 5) |> filter(b < 100), "lazy_ops"))
  expect_identical(node$type, "join")
  expect_identical(node$check$relationship, "many-to-one")
  expect_identical(node$relationship, "many-to-many")
})

test_that("a multi-column and a character key check from the unfiltered inputs", {
  skip_if_no_gpu()
  for (rel in list(NULL, "one-to-many", "many-to-one", "one-to-one")) {
    for (fn in list(
      function(x, y) inner_join(x, y, by = c("k1", "k2"), relationship = rel) |> filter(a > 5, b > 15),
      function(x, y) left_join(x, y, by = c("k1", "k2"), relationship = rel) |> filter(a > 5),
      function(x, y) right_join(x, y, by = c("k1", "k2"), relationship = rel) |> filter(b > 15)
    )) {
      jc_expect_same(list(jc_x, jc_y), fn)
    }
  }
  jc_expect_same(list(jc_x, jc_y), function(x, y) {
    inner_join(x, y, by = "k2") |> filter(a > 5, b > 15)
  })
})

test_that("factor keys give dplyr's check", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = factor(c("u", "u", "v")), a = c(1, 2, 3))
  y <- tibble::tibble(k = factor(c("u", "u", "v")), b = c(1, 2, 3))
  for (rel in list(NULL, "many-to-one")) {
    jc_expect_same(list(x, y), function(x, y) {
      inner_join(x, y, by = "k", relationship = rel) |> filter(a > 1, b > 1)
    })
  }
})

test_that("a join whose conditions all run on a distinct side checks nothing more", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(1L, 1L, 2L, NA, NA), a = c(1, 2, 30, 40, 50))
  y <- tibble::tibble(k = c(1L, 2L, 3L, NA), b = c("p", "q", "r", "s"))
  # y's keys are distinct (one NA): no warning, no many-to-one error
  jc_expect_same(list(x, y), function(x, y) {
    inner_join(x, y, by = "k", relationship = "many-to-one") |> filter(a > 1)
  })
  jc_expect_same(list(x, y), function(x, y) {
    inner_join(x, y, by = "k") |> filter(a > 1)
  })
  # ... and a one-to-many one fails on x's duplicates
  jc_expect_same(list(y, x), function(x, y) {
    inner_join(x, y, by = "k", relationship = "many-to-one") |> filter(b != "q")
  })
})

test_that("by = character() pushes under many-to-many and keeps dplyr's check otherwise", {
  skip_if_no_gpu()
  lx <- tbl_gpu(tibble::tibble(a = 1:2), lazy = TRUE)
  ly <- tbl_gpu(tibble::tibble(b = 1:2), lazy = TRUE)
  j <- suppressWarnings(inner_join(lx, ly, by = character(), relationship = "many-to-many"))
  p <- jc_plan(filter(j, a > 1, b > 1))
  expect_equal(p, list(above = FALSE, left = TRUE, right = TRUE))
  jc_expect_same(list(tibble::tibble(a = 1:2), tibble::tibble(b = 1:2)), function(x, y) {
    suppressWarnings(inner_join(x, y, by = character(), relationship = "many-to-one")) |>
      filter(a > 1, b > 1)
  })
})

# ---- round 2 -----------------------------------------------------------------

test_that("a condition put back above a join keeps the join's output names (B1)", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = 1:3, a = c(1, 2, 3))
  y <- tibble::tibble(k = 1:3, a = c(30, 20, 10), b = c("p", "q", "r"))
  z <- tibble::tibble(k = 1:3, c = c(5, 6, 7))
  # x is not re-readable (arrange, summarise, a join): its condition stays
  # above the join, where `a.x` / `a` is the output name
  jc_expect_same(list(x, y), function(x, y) {
    arrange(x, desc(a)) |> inner_join(y, by = "k") |> filter(a.x > 1, b != "q")
  })
  jc_expect_same(list(x, y), function(x, y) {
    arrange(x, desc(a)) |> inner_join(y, by = "k", suffix = c(".x", "")) |> filter(a.x > 1, b != "q")
  })
  jc_expect_same(list(x, y), function(x, y) {
    group_by(x, k) |> summarise(a = mean(a)) |>
      inner_join(y, by = "k") |> filter(a.x > 1, b != "q")
  })
  jc_expect_same(list(x, z, y), function(x, z, y) {
    inner_join(x, z, by = "k") |> inner_join(y, by = "k") |> filter(a.x > 1, b != "q")
  })
  # a non-re-readable y: its condition (named `a.y`/`a` above) stays too
  for (suffix in list(c(".x", ".y"), c("", ".y"))) {
    jc_expect_same(list(x, y), function(x, y) {
      inner_join(x, arrange(y, desc(a)), by = "k", suffix = suffix) |> filter(a > 1, b != "q")
    })
  }
  jc_expect_same(list(x, y), function(x, y) {
    inner_join(x, arrange(y, desc(a)), by = "k") |> filter(a.x > 1, a.y > 10)
  })
})

test_that("a by = character() join with a stated check errors at the verb (B2)", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  one <- function() tbl_gpu(tibble::tibble(x = 1:2), lazy = TRUE)
  zero <- function() tbl_gpu(tibble::tibble(), lazy = TRUE)
  expect_error(left_join(one(), one(), by = character(), relationship = "many-to-one"),
               class = "dplyr_error_join_relationship_many_to_one")
  expect_error(left_join(zero(), tbl_gpu(tibble::tibble(x = 1), lazy = TRUE),
                         by = character(), unmatched = "error"),
               class = "dplyr_error_join_matches_remaining")
  # the join that passes ran at the verb, as a plan break that names its own step
  y <- tbl_gpu(tibble::tibble(b = 1L), lazy = TRUE)
  breaks <- jc_breaks(j1 <- left_join(one(), y, by = character(), relationship = "many-to-one"))
  expect_length(breaks, 1L)
  expect_match(conditionMessage(breaks[[1]]), "left_join() ran on the GPU at the verb", fixed = TRUE)
  expect_no_match(conditionMessage(breaks[[1]]), "pending step")
  expect_false(has_pending_ops(j1))
  breaks <- jc_breaks(j2 <- left_join(filter(one(), x > 0), y, by = character(), unmatched = "error"))
  expect_length(breaks, 1L)
  expect_match(conditionMessage(breaks[[1]]), "with 1 pending step", fixed = TRUE)
  expect_equal(nrow(collect(j2)), 2L)
  # a stated many-to-many (nothing to check) stays lazy
  expect_length(jc_breaks(j3 <- left_join(one(), y, by = character(), relationship = "many-to-many")), 0L)
  expect_true(has_pending_ops(j3))
})

test_that("a rowwise condition that warns stays above a join that drops its rows (B3)", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = 1:2, a = c(NA, 1), a2 = c(NA, 2))
  y <- tibble::tibble(k = 2L, b = "p")
  for (rel in list(NULL, "many-to-one", "many-to-many")) {
    jc_expect_same(list(x, y), function(x, y) {
      rowwise(x) |> inner_join(y, by = "k", relationship = rel) |>
        filter(max(a, a2, na.rm = TRUE) > 0)
    })
  }
  jc_expect_same(list(x, y), function(x, y) {
    rowwise(x) |> semi_join(y, by = "k") |> filter(max(a, a2, na.rm = TRUE) > 0)
  })
  # a left join keeps every x row: the condition may move into x, and warns
  # once for the all-NA row, as in dplyr (cuplyr's message is the bare one)
  q <- function(x, y) rowwise(x) |> left_join(y, by = "k") |> filter(max(a, a2, na.rm = TRUE) > 0)
  want <- jc_conditions(q(x, y))
  expect_length(want$warnings, 1L)
  for (m in c("lazy", "eager")) {
    got <- jc_conditions(collect(q(tbl_gpu(x, lazy = m == "lazy"), tbl_gpu(y, lazy = m == "lazy"))))
    expect_length(got$warnings, 1L)
    expect_match(conditionMessage(got$warnings[[1]]), "no non-missing arguments to max")
    expect_equal(oracle_normalize(got$value), oracle_normalize(want$value))
  }
})

test_that("unmatched = \"error\" gives dplyr's result and error with the anti-join precheck (B4)", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(1, 2, 2, 3, NA, NaN), a = c(1, 2, 30, 40, 50, 60))
  y_all <- tibble::tibble(k = c(1, 2, 3, NA, NaN, NaN), b = c(10, 20, 30, 40, 50, 60))
  y_missing_x <- tibble::tibble(k = c(1, 2, 3, NA, 5), b = c(10, 20, 30, 40, 50))
  y_nan_as_na <- tibble::tibble(k = c(1, 2, 3, NA, NA), b = c(10, 20, 30, 40, 50))
  x_matched <- tibble::tibble(k = c(1, 2, 2, 3, NA), a = c(1, 2, 30, 40, 50))
  y_matched <- tibble::tibble(k = c(1, 2, 3, NA), b = c(10, 20, 30, 40))
  for (y in list(y_all, y_missing_x, y_nan_as_na)) {
    # (only inner_join() takes one value per side)
    for (jt in list(inner_join, left_join, right_join)) {
      for (un in list("error", c("error", "drop"), c("drop", "error"))) {
        if (length(un) == 2L && !identical(jt, inner_join)) next
        for (na in c("na", "never")) {
          jc_expect_same(list(x, y), function(x, y) {
            jt(x, y, by = "k", unmatched = un, na_matches = na, relationship = "many-to-many") |>
              filter(a > 1, b > 15)
          })
        }
      }
    }
  }
  # nothing unmatched (x has duplicates, so the default warns)
  for (jt in list(inner_join, left_join, right_join)) {
    jc_expect_same(list(x_matched, y_matched), function(x, y) {
      jt(x, y, by = "k", unmatched = "error") |> filter(a > 1, b > 15)
    })
    jc_expect_same(list(x_matched, y_matched), function(x, y) {
      jt(x, y, by = "k", unmatched = "error", relationship = "many-to-one") |> filter(a > 1, b > 15)
    })
  }
  # a y row that only multiple = "first" leaves over is unmatched
  y_dup <- tibble::tibble(k = c(1, 1, 2, 3, NA), b = c(10, 11, 20, 30, 40))
  for (mult in c("all", "first", "last", "any")) {
    jc_expect_same(list(x_matched, y_dup), function(x, y) {
      inner_join(x, y, by = "k", unmatched = c("drop", "error"), multiple = mult,
                 relationship = "many-to-many") |> filter(a > 1, b > 5)
    })
  }
  # a relationship error comes before an unmatched one
  jc_expect_same(list(x, y_missing_x), function(x, y) {
    inner_join(x, y, by = "k", unmatched = "error", relationship = "one-to-one") |> filter(a > 1, b > 15)
  })
  # strings, two keys
  xs <- tibble::tibble(k1 = c("a", "b", "b"), k2 = c(1L, 2L, 2L), a = 1:3)
  ys <- tibble::tibble(k1 = c("a", "b", "c"), k2 = c(1L, 2L, 3L), b = c(5, 6, 7))
  jc_expect_same(list(xs, ys), function(x, y) {
    inner_join(x, y, by = c("k1", "k2"), unmatched = "error") |> filter(a > 1, b > 5)
  })
  jc_expect_same(list(xs, ys), function(x, y) {
    inner_join(x, y, by = c("k1", "k2"), unmatched = c("error", "drop")) |> filter(a > 1, b > 5)
  })
})

test_that("a join check's explain() line names what is checked (N6)", {
  skip_if_no_gpu()
  lx <- tbl_gpu(jc_x, lazy = TRUE)
  ly <- tbl_gpu(jc_y, lazy = TRUE)
  text <- function(j) paste(utils::capture.output(explain(j)), collapse = "\n")
  j <- inner_join(lx, ly, by = c("k1", "k2")) |> filter(a > 5, b > 5)
  expect_match(text(j), "check: relationship on the join keys of the unfiltered inputs", fixed = TRUE)
  j <- inner_join(lx, ly, by = c("k1", "k2"), multiple = "first", unmatched = "error") |>
    filter(a > 5)
  expect_match(text(j), "check: unmatched on the join keys of the unfiltered inputs", fixed = TRUE)
  j <- inner_join(lx, ly, by = c("k1", "k2"), relationship = "many-to-one", unmatched = "error") |>
    filter(a > 5, b > 5)
  expect_match(text(j), "check: relationship and unmatched on the join keys", fixed = TRUE)
})

# The path the check of `fn`'s join took on lazy inputs: "precheck" (no join of
# the key columns) or "exact" (N9).
jc_check_path <- function(tables, fn) {
  rm(list = ls(join_check_trace), envir = join_check_trace)
  # (the conditions themselves are compared by jc_expect_same())
  try(suppressWarnings(collect(do.call(fn, unname(f35_inputs(tables, "lazy"))))), silent = TRUE)
  get0("path", envir = join_check_trace, inherits = FALSE)
}

test_that("plain, factor and cast keys are checked without a key join when nothing is wrong (B5, N9)", {
  skip_if_no_gpu()
  chr <- c("a", "a", "b", "c", "c")
  lv <- c("a", "b", "c")
  # x's keys repeat, y's are distinct, every row on each side has a match
  cases <- list(
    "chr-chr" = list(chr, lv),
    "int-int" = list(match(chr, lv), seq_along(lv)),
    "fct-fct" = list(factor(chr, levels = lv), factor(lv, levels = lv)),
    "chr-fct" = list(chr, factor(lv, levels = lv)),
    "fct-chr" = list(factor(chr, levels = lv), lv),
    "int-dbl" = list(match(chr, lv), as.double(seq_along(lv))),
    "dbl-int" = list(as.double(match(chr, lv)), seq_along(lv)),
    "date-dttm" = list(as.Date("2020-01-01") + match(chr, lv),
                       as.POSIXct(as.Date("2020-01-01") + seq_along(lv), tz = "UTC"))
  )
  fns <- list(
    default = function(x, y) inner_join(x, y, by = "k") |> filter(a > 1, b > 1),
    many_to_one = function(x, y) {
      inner_join(x, y, by = "k", relationship = "many-to-one") |> filter(a > 1, b > 1)
    },
    unmatched = function(x, y) inner_join(x, y, by = "k", unmatched = "error") |> filter(a > 1, b > 1),
    left_unmatched = function(x, y) {
      left_join(x, y, by = "k", unmatched = "error", relationship = "many-to-one") |> filter(a > 1)
    },
    keep = function(x, y) {
      inner_join(x, y, by = "k", keep = TRUE, unmatched = "error") |> filter(a > 1, b > 1)
    }
  )
  for (nm in names(cases)) {
    x <- tibble::tibble(k = cases[[nm]][[1]], a = seq_along(chr))
    y <- tibble::tibble(k = cases[[nm]][[2]], b = seq_along(lv) + 0.5)
    for (fn_nm in names(fns)) {
      expect_identical(jc_check_path(list(x, y), fns[[fn_nm]]), "precheck",
                       info = paste(nm, fn_nm))
      jc_expect_same(list(x, y), fns[[fn_nm]])
    }
    # duplicates on both sides: the warning needs the exact check
    y2 <- y[c(1, 1, 2, 3), ]
    expect_identical(jc_check_path(list(x, y2), fns$default), "exact", info = nm)
    jc_expect_same(list(x, y2), fns$default)
    # an x key without a match: the anti join finds it, the exact check reports it
    expect_identical(jc_check_path(list(x, y[-2, ]), fns$unmatched), "exact", info = nm)
    jc_expect_same(list(x, y[-2, ]), fns$unmatched)
  }
})

test_that("a cast key is checked on its cast values: two Dates outside a date-time's range are both NA (B5)", {
  skip_if_no_gpu()
  # vctrs casts a Date before year 0 to an NA date-time (#233), so y's two
  # distinct Dates are two NA keys and both of x's NA rows match both of them
  x <- tibble::tibble(k = as.POSIXct(c(NA, NA, 0), tz = "UTC"), a = c(1, 2, 3))
  y <- tibble::tibble(k = as.Date(c(-1e7, -2e7, 0)), b = c(1, 2, 3))
  fn <- function(x, y) inner_join(x, y, by = "k") |> filter(a > 1, b > 1)
  expect_identical(jc_check_path(list(x, y), fn), "exact")
  jc_expect_same(list(x, y), fn)
  fn <- function(x, y) inner_join(x, y, by = "k", relationship = "many-to-one") |> filter(a > 1)
  expect_identical(jc_check_path(list(x, y), fn), "exact")
  jc_expect_same(list(x, y), fn)
})

test_that("factor keys with NA codes and unused levels match dplyr's check", {
  skip_if_no_gpu()
  lv <- c("a", "b", "c", "z")
  x <- tibble::tibble(k = factor(c("a", NA, NA, "b"), levels = lv), a = 1:4)
  y <- tibble::tibble(k = factor(c("a", "b", NA), levels = lv), b = c(1, 2, 3))
  for (rel in list(NULL, "many-to-one", "one-to-one")) {
    for (na in c("na", "never")) {
      jc_expect_same(list(x, y), function(x, y) {
        inner_join(x, y, by = "k", relationship = rel, na_matches = na) |> filter(a > 1, b > 1)
      })
      jc_expect_same(list(x, y), function(x, y) {
        inner_join(x, y, by = "k", relationship = rel, na_matches = na, unmatched = "error") |>
          filter(a > 1, b > 1)
      })
    }
  }
  expect_identical(jc_check_path(list(x, y), function(x, y) {
    inner_join(x, y, by = "k", unmatched = "error") |> filter(a > 1)
  }), "precheck")
})
