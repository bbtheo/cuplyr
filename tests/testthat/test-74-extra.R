# #74, the coder's own cases next to the acceptance tests (test-parity-74-*.R):
# the warning of min()/max(na.rm = TRUE) for several calls of one dot, the forms
# that stay on the CPU, and the rank under an order. Helpers: helper-parity-74.R.

test_that("#74: a min()/max(na.rm = TRUE) call written twice in a dot warns for each", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = c(3L, 3L, 1L, 1L, 2L, 2L),
    v = c(NA, NaN, 1, NA, NA, NA),
    w = c(1, 2, NA, NA, 3, 4)
  )
  # group order: sorted keys for group_by(), first appearance for `.by`
  p74_native_warn(df, function(d) mutate(d, r = max(v, na.rm = TRUE) - max(v, na.rm = TRUE), .by = g))
  p74_native_warn(df, function(d) mutate(group_by(d, g), r = max(v, na.rm = TRUE) - max(v, na.rm = TRUE)))
  # a hit in a later call names its own group; the first warning is the first group
  p74_native_warn(df, function(d) mutate(d, r = max(w, na.rm = TRUE) + min(v, na.rm = TRUE), .by = g))
  # an expression argument
  p74_native_warn(df, function(d) mutate(d, r = max(v * 2, na.rm = TRUE), .by = g))
  # two dots: the first dot's group is the first warning
  p74_native_warn(df, function(d) mutate(d, a = min(w, na.rm = TRUE), b = max(v, na.rm = TRUE), .by = g))
})

test_that("#74: min()/max(na.rm = TRUE) shapes the GPU leaves to dplyr keep its result", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L), v = c(NA, 2, NA, NaN), s = c("a", NA, NA, "b"))
  # in filter(): the warning names the predicate
  p74_parity(df, function(d) filter(d, v < max(v, na.rm = TRUE), .by = g))
  # a call whose result feeds a later window stage
  p74_parity(df, function(d) mutate(d, m = max(v, na.rm = TRUE), l = dplyr::lag(m), .by = g))
  # a string, and a call over a window result
  p74_parity(df, function(d) mutate(d, m = max(s, na.rm = TRUE), .by = g))
  p74_parity(df, function(d) mutate(d, m = max(cumsum(v), na.rm = TRUE), .by = g))
})

test_that("#74: mean(na.rm = TRUE) next to a lazy filter and an order_by rank", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 1L, 2L, 2L), v = c(1, NA, 3, NaN, NA), k = c(2, 1, 3, 1, 2))
  p74_native(df, function(d) {
    mutate(filter(d, k < 3), m = mean(v, na.rm = TRUE), r = dplyr::order_by(k, row_number(v)), .by = g)
  })
  # ranks under desc(): ties of x broken by the order
  p74_native(df, function(d) mutate(d, r = dplyr::order_by(desc(k), row_number(desc(v))), .by = g))
})

# ---- the audit of every verb that can see a window min()/max(na.rm = TRUE) ----
# dplyr evaluates the call per group and base R warns for a group with no value
# left. mutate() plans that warning (and across() inside it); every other verb
# leaves the call to dplyr, whose warning names that verb. `u` is all NA: a call
# over it warns for the whole table.

p74_nm <- function() {
  tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), v = c(1, 2, NA, NaN, 5),
                 w = c(1, 2, 3, 4, 5), k = c(2, 1, 2, 1, 2), u = NA_real_)
}

test_that("#74: summarise() of a window min()/max(na.rm = TRUE) keeps dplyr's warning", {
  skip_if_no_gpu()
  df <- p74_nm()
  p74_parity(df, function(d) summarise(d, z = mean(v / max(v, na.rm = TRUE)), .by = g))
  p74_parity(df, function(d) summarise(group_by(d, g), z = sum(v == max(v, na.rm = TRUE), na.rm = TRUE)))
  # ungrouped, over the all-NA column
  p74_parity(df, function(d) summarise(d, z = mean(w / min(u, na.rm = TRUE))))
  # across() of the aggregate, and an aggregate of an aggregate's arithmetic
  p74_parity(df, function(d) summarise(d, across(c(v, w), ~ mean(.x / max(.x, na.rm = TRUE))), .by = g))
  p74_parity(df, function(d) summarise(d, z = max(v / max(v, na.rm = TRUE), na.rm = TRUE) + 1, .by = g))
  # the aggregate itself is native
  p74_native(df, function(d) summarise(d, z = max(w, na.rm = TRUE) + 1, .by = g))
})

test_that("#74: reframe() of a window min()/max(na.rm = TRUE) keeps dplyr's warning", {
  skip_if_no_gpu()
  df <- p74_nm()
  p74_parity(df, function(d) reframe(d, z = mean(v / max(v, na.rm = TRUE)), .by = g))
  p74_parity(df, function(d) reframe(d, z = v / max(v, na.rm = TRUE), .by = g))
  p74_parity(df, function(d) reframe(group_by(d, g), z = sum(v == max(v, na.rm = TRUE), na.rm = TRUE)))
})

test_that("#74: count()/add_count()/tally() with a min()/max(na.rm = TRUE) in wt or a key", {
  skip_if_no_gpu()
  df <- p74_nm()
  p74_parity(df, function(d) count(d, g, wt = v / max(v, na.rm = TRUE)))
  p74_parity(df, function(d) tally(group_by(d, g), wt = v / max(v, na.rm = TRUE)))
  p74_parity(df, function(d) add_count(group_by(d, g), wt = v / max(v, na.rm = TRUE)))
  p74_parity(df, function(d) add_count(d, g, wt = v / max(v, na.rm = TRUE)))
  p74_parity(df, function(d) count(d, g, z = max(u, na.rm = TRUE)))
  p74_parity(df, function(d) add_count(d, g, z = max(u, na.rm = TRUE)))
})

test_that("#74: slice_*()/arrange()/distinct()/group_by() with a min()/max(na.rm = TRUE)", {
  skip_if_no_gpu()
  df <- p74_nm()
  p74_parity(df, function(d) slice_min(d, v - max(v, na.rm = TRUE), by = g))
  p74_parity(df, function(d) slice_max(group_by(d, g), v / max(v, na.rm = TRUE), n = 1))
  p74_parity(df, function(d) slice_min(d, u - max(u, na.rm = TRUE)))
  p74_parity(df, function(d) arrange(d, v / max(v, na.rm = TRUE)))
  p74_parity(df, function(d) arrange(d, u - max(u, na.rm = TRUE)))
  p74_parity(df, function(d) arrange(group_by(d, g), u - max(u, na.rm = TRUE), .by_group = TRUE))
  p74_parity(df, function(d) distinct(d, g, z = max(v, na.rm = TRUE)))
  p74_parity(df, function(d) distinct(d, g, z = max(u, na.rm = TRUE)))
  p74_parity(df, function(d) distinct(group_by(d, g), z = max(u, na.rm = TRUE)))
  p74_parity(df, function(d) group_by(d, z = max(u, na.rm = TRUE)))
  p74_parity(df, function(d) group_by(group_by(d, g), z = max(u, na.rm = TRUE), .add = TRUE))
})

test_that("#74: transmute() and a rowwise mutate() with a min()/max(na.rm = TRUE)", {
  skip_if_no_gpu()
  df <- p74_nm()
  p74_parity(df, function(d) transmute(d, z = max(u, na.rm = TRUE) + w))
  p74_parity(df, function(d) transmute(group_by(d, g), z = max(v, na.rm = TRUE)))
  # a window call over a rowwise column (the call of one row's value) is dplyr's
  p74_parity(df, function(d) mutate(rowwise(d, g), z = max(v / max(v, na.rm = TRUE), na.rm = TRUE)))
})

test_that("#74: across() of min()/max(na.rm = TRUE) warns once, naming the first group", {
  skip_if_no_gpu()
  df <- p74_nm()
  p74_native_warn(df, function(d) mutate(d, across(c(v, w), ~ max(.x, na.rm = TRUE)), .by = g))
  p74_native_warn(df, function(d) mutate(group_by(d, g), across(c(v, w), ~ min(.x, na.rm = TRUE), .names = "lo_{.col}")))
  p74_native_warn(df, function(d) mutate(d, a = 1, across(c(w, v), list(mx = ~ max(.x, na.rm = TRUE))), .by = g))
})

test_that("#74: min()/max(na.rm = TRUE) over columns with no NA or NaN gives no warning", {
  skip_if_no_gpu()
  # (lower_window_narm_warn() ends at one whole-column sum for this input)
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L), v = c(1, 2, 3, 4), w = c(5, 6, 7, 8))
  p74_native(df, function(d) mutate(d, a = max(v, na.rm = TRUE), b = min(w, na.rm = TRUE), .by = g))
  p74_native(df, function(d) mutate(d, a = max(v, na.rm = TRUE) - min(v, na.rm = TRUE)))
  # a NaN and a NA in different columns still name their groups
  df2 <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), v = c(1, 2, NaN, NaN, 5), w = c(1, NA, 3, 4, NA))
  p74_native_warn(df2, function(d) mutate(d, a = max(v, na.rm = TRUE), b = min(w, na.rm = TRUE), .by = g))
  # an Inf in the column (its sum is Inf, a -Inf one makes it NaN)
  df3 <- tibble::tibble(g = c(1L, 1L, 2L, 2L), v = c(Inf, -Inf, 1, 2))
  p74_native(df3, function(d) mutate(d, a = max(v, na.rm = TRUE), .by = g))
})

test_that("#74: explain() shows the frame of a row_number(x) under order_by()", {
  skip_if_no_gpu()
  lz <- tbl_gpu(tibble::tibble(g = c(1L, 1L, 2L), v = c(3, 1, 2), w = c(1, 2, 3)), lazy = TRUE)
  q <- mutate(lz, r = dplyr::order_by(w, row_number(v)), .by = g)
  for (optimized in c(FALSE, TRUE)) {
    txt <- paste(utils::capture.output(show_query(q, optimized = optimized)), collapse = "\n")
    expect_match(txt, "row_number(v, order_by = c(v, w))", fixed = TRUE)
  }
  q2 <- mutate(lz, m = max(v, na.rm = TRUE), .by = g)
  expect_match(paste(utils::capture.output(show_query(q2)), collapse = "\n"), "max(v, na.rm = TRUE)", fixed = TRUE)
})

# ---- round 3: the verb dplyr's warning names, and the keys that stay native ----

test_that("#74: an unsupplied {{ arg }} in a computed key or `wt` does not break the key check", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(2L, 1L, 2L, 1L), a = c(1, 2, 3, 2))
  ignore <- function(x) 1
  p74_parity(df, function(d, var) group_by(d, g2 = ignore({{ var }})))
  p74_parity(df, function(d, var) group_by(d, ignore({{ var }})))
  p74_parity(df, function(d, var) count(d, g2 = ignore({{ var }})))
  p74_parity(df, function(d, var) distinct(d, g2 = ignore({{ var }})))
  p74_parity(df, function(d, w) add_count(d, g, wt = ignore({{ w }})))
  # (the check itself, on an embedded quosure of a missing argument)
  f <- function(var) rlang::quo(ignore({{ var }}))
  expect_false(expr_has_minmax_na_rm(f()))
  expect_false(expr_has_minmax_na_rm(list(f(), f())))
})

test_that("#74: add_tally()'s min()/max(na.rm = TRUE) in `wt` warns in `add_tally()`", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), v = c(1, 2, NA, NaN, 5))
  # dplyr's add_tally() is no generic: it marks its frame, then calls mutate()
  p74_native_warn(df, function(d) add_tally(group_by(d, g), wt = v / max(v, na.rm = TRUE)))
  p74_native_warn(df, function(d) dplyr::add_tally(group_by(d, g), wt = v - min(v, na.rm = TRUE)))
  # a plain mutate() still names itself
  p74_native_warn(df, function(d) mutate(group_by(d, g), n = sum(v / max(v, na.rm = TRUE), na.rm = TRUE)))
})

test_that("#74: the native warning for an NA-only column and next to a lazy filter", {
  skip_if_no_gpu()
  # all-NA group without a NaN anywhere (the whole-column sum is NA)
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), v = c(1, NA, NA, NA, 5))
  p74_native_warn(df, function(d) mutate(d, m = max(v, na.rm = TRUE), lo = min(v, na.rm = TRUE), .by = g))
  # the group is all NA only after the filter: the warning is over the filtered rows
  df2 <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L, 3L), v = c(1, 2, NA, 7, 5, NA), k = c(1, 1, 1, 0, 1, 1))
  p74_native_warn(df2, function(d) mutate(filter(d, k == 1), m = max(v, na.rm = TRUE), .by = g))
})

test_that("#74: a key whose min()/max() has no na.rm = TRUE call left stays on the GPU", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), v = c(1, 2, NA, NaN, 5), x = c(1, 2, 3, 4, 5))
  # a column-free call folds to a constant; na.rm = FALSE is the plain call
  p74_native(df, function(d) group_by(d, k = x > max(c(1, NA), na.rm = TRUE)))
  p74_native(df, function(d) group_by(d, k = max(v, na.rm = FALSE)))
  p74_native(df, function(d) count(d, k = x > max(c(1, NA), na.rm = TRUE)))
  p74_native(df, function(d) distinct(d, k = max(x, na.rm = FALSE)))
  p74_native(df, function(d) add_count(d, g, wt = x > max(c(1, NA), na.rm = TRUE)))
})

test_that("#74: a key's min()/max(na.rm = TRUE) on the CPU names the key in its notice", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), v = c(NA, NA, NA_real_), x = c(1, 2, 3))
  verbs <- list(
    function(d) group_by(d, max(v, na.rm = TRUE)),
    function(d) group_by(d, k = x - min(v, na.rm = TRUE)),
    function(d) count(d, max(v, na.rm = TRUE)),
    function(d) distinct(d, k = x - min(v, na.rm = TRUE)),
    function(d) add_count(d, g, wt = max(v, na.rm = TRUE))
  )
  for (p in verbs) {
    oracle <- p74_parity(df, p)
    got <- f124_capture(p(tbl_gpu(df)))
    expect_length(got$fallback, 1L)
    expect_match(got$fallback, "for: [^\n]*(max|min)\\(v, na.rm = TRUE\\)", info = got$fallback)
    expect_no_match(got$fallback, "for: (group_by|count|distinct|add_count)\\(\\)")
  }
})

# ---- round 4: a column-free call runs as often as dplyr runs it ----
# A verb that parses a dot and then gives it to dplyr would run the dot's
# column-free calls twice (the parse folds them, dplyr evaluates them again).
# A call whose dots mention min()/max() with na.rm can be given up that way, so
# one that also holds a call not known to be pure goes to dplyr unparsed.

# How often `pipeline(d, f)` calls `f()`, for dplyr and for a tbl_gpu, eager
# and lazy: the same each time.
p74_evals <- function(df, pipeline) {
  count_for <- function(d) {
    cnt <- 0L
    f <- function() {
      cnt <<- cnt + 1L
      0.4
    }
    suppressWarnings(suppressMessages(collect(pipeline(d, f))))
    cnt
  }
  want <- count_for(tibble::as_tibble(df))
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(count_for(tbl_gpu(df, lazy = lazy)), want,
                     label = paste(if (lazy) "lazy" else "eager", "evaluations of f()"))
  }
  invisible(want)
}

# The result and the RNG state after `pipeline` under set.seed(1): dplyr's.
p74_same_rng <- function(df, pipeline) {
  withr::local_preserve_seed()
  set.seed(1)
  want <- tibble::as_tibble(suppressWarnings(pipeline(tibble::as_tibble(df))))
  seed <- .Random.seed
  for (lazy in c(FALSE, TRUE)) {
    set.seed(1)
    got <- tibble::as_tibble(suppressWarnings(suppressMessages(collect(pipeline(tbl_gpu(df, lazy = lazy))))))
    expect_equal(got, want, ignore_attr = TRUE, info = paste("lazy:", lazy))
    expect_identical(.Random.seed, seed, info = paste("lazy:", lazy))
  }
}

test_that("#74: a column-free call next to min()/max(na.rm = TRUE) runs once (folded call)", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(0.1, 0.3, 0.5, 0.7, 0.9))
  p74_evals(df, function(d, f) group_by(d, k = x > max(f(), na.rm = TRUE)))
  p74_evals(df, function(d, f) add_count(d, wt = x * max(f(), na.rm = TRUE)))
  p74_evals(df, function(d, f) count(d, k = x > max(f(), na.rm = TRUE)))
  p74_evals(df, function(d, f) distinct(d, k = x > max(f(), na.rm = TRUE)))
  p74_evals(df, function(d, f) mutate(d, k = x > max(f(), na.rm = TRUE)))
  p74_evals(df, function(d, f) filter(d, x > max(f(), na.rm = TRUE)))
  p74_same_rng(df, function(d) group_by(d, k = x > max(runif(1), na.rm = TRUE)))
  p74_same_rng(df, function(d) add_count(d, wt = x * max(runif(1), na.rm = TRUE)))
})

test_that("#74: a column-free call next to a column's min()/max(na.rm = TRUE) runs once", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2), x = c(1, 2, 3), v = c(1, NA, 3), i = c(1L, NA, 3L))
  p74_evals(df, function(d, f) filter(d, x - max(v, na.rm = TRUE) > f()))
  p74_evals(df, function(d, f) filter(d, f() < x, x - max(v, na.rm = TRUE) > 0))
  p74_evals(df, function(d, f) count(d, k = x - max(v, na.rm = TRUE) > f()))
  p74_evals(df, function(d, f) count(d, k = max(v, na.rm = TRUE) > 0, a = x + f()))
  p74_evals(df, function(d, f) count(d, a = x + f(), k = max(v, na.rm = TRUE) > 0))
  p74_evals(df, function(d, f) distinct(d, k = x - max(v, na.rm = TRUE) > f()))
  p74_evals(df, function(d, f) distinct(d, a = x + f(), k = max(v, na.rm = TRUE)))
  p74_evals(df, function(d, f) group_by(d, k = x - max(v, na.rm = TRUE) > f()))
  p74_evals(df, function(d, f) add_count(d, wt = x - max(v, na.rm = TRUE) + f()))
  p74_evals(df, function(d, f) add_count(d, k = x + f(), wt = max(v, na.rm = TRUE)))
  p74_evals(df, function(d, f) add_count(d, g, wt = x * max(f(), na.rm = TRUE)))
  # mutate(): an integer argument (the CPU's), and calls in two window stages
  p74_evals(df, function(d, f) mutate(d, k = max(i + as.integer(f()), na.rm = TRUE)))
  p74_evals(df, function(d, f) mutate(d, a = max(v, na.rm = TRUE), b = max(a + x, na.rm = TRUE) + f()))
  p74_evals(df, function(d, f) mutate(d, k = x - max(v, na.rm = TRUE) > f()))
  # summarise(), and grouped calls (dplyr runs f() once per group)
  p74_evals(df, function(d, f) summarise(d, z = mean(x / max(v, na.rm = TRUE)) + f()))
  p74_evals(df, function(d, f) summarise(d, z = mean(x / max(v, na.rm = TRUE)) + f(), .by = g))
  p74_evals(df, function(d, f) filter(group_by(d, g), x - max(v, na.rm = TRUE) > f()))
  p74_evals(df, function(d, f) mutate(d, k = x - max(v, na.rm = TRUE) > f(), .by = g))
  # transmute() and slice_min()/slice_max() leave a window call to dplyr too
  p74_evals(df, function(d, f) transmute(d, k = x - max(v, na.rm = TRUE) + f()))
  p74_evals(df, function(d, f) transmute(d, a = max(v, na.rm = TRUE), b = max(a + x, na.rm = TRUE) + f()))
  p74_evals(df, function(d, f) slice_min(d, x - max(v, na.rm = TRUE) + f()))
  p74_evals(df, function(d, f) slice_max(d, x - max(v, na.rm = TRUE) + f(), by = g))
})

test_that("#74: a folded min()/max(na.rm = TRUE) that warns warns once", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2), x = c(1, 2, 3), v = c(1, NA, 3))
  p74_parity(df, function(d) group_by(d, k = x > max(NA_real_, na.rm = TRUE)))
  p74_parity(df, function(d) add_count(d, wt = x + max(NA_real_, na.rm = TRUE)))
  p74_parity(df, function(d) add_count(d, g, wt = x + max(NA_real_, na.rm = TRUE)))
  p74_parity(df, function(d) count(d, k = x - max(v, na.rm = TRUE) > max(NA_real_, na.rm = TRUE)))
  p74_parity(df, function(d) distinct(d, k = x - max(v, na.rm = TRUE) > max(NA_real_, na.rm = TRUE)))
  p74_parity(df, function(d) filter(d, x - max(v, na.rm = TRUE) > max(NA_real_, na.rm = TRUE)))
  p74_parity(df, function(d) filter(group_by(d, g), x - max(v, na.rm = TRUE) > max(NA_real_, na.rm = TRUE)))
  p74_parity(df, function(d) mutate(d, a = max(v, na.rm = TRUE), b = max(a + x, na.rm = TRUE) + max(NA_real_, na.rm = TRUE)))
  p74_parity(df, function(d) summarise(d, z = mean(x) + max(NA_real_, na.rm = TRUE), .by = g))
  p74_parity(df, function(d) transmute(d, k = x - max(v, na.rm = TRUE) + max(NA_real_, na.rm = TRUE)))
  p74_parity(df, function(d) slice_min(d, x - max(v, na.rm = TRUE) + max(NA_real_, na.rm = TRUE)))
})

test_that("#74: a key reading an earlier key is judged on that key's column", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = 1:2, v = c(NA_real_, NA_real_))
  a2 <- 5
  p74_parity(df, function(d) group_by(d, a2 = v * 2, k = max(a2, na.rm = TRUE)))
  p74_parity(df, function(d) count(d, a2 = v * 2, k = max(a2, na.rm = TRUE)))
  p74_parity(df, function(d) distinct(d, a2 = v * 2, k = max(a2, na.rm = TRUE)))
  p74_parity(df, function(d) add_count(d, a2 = v * 2, wt = max(a2, na.rm = TRUE)))
})

test_that("#74: add_tally() of a zero-row table warns in `add_tally()` (F124)", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = numeric(0), v = numeric(0))
  p74_native_warn(df, function(d) add_tally(d, wt = max(v)))
})

test_that("#74: an unsupplied {{ arg }} in min()/max(na.rm = TRUE) is dplyr's error", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2), x = c(1, 2, 3), v = c(1, NA, 3))
  verbs <- list(
    function(d, w) add_count(d, wt = max({{ w }}, na.rm = TRUE)),
    function(d, w) group_by(d, k = max({{ w }}, na.rm = TRUE)),
    function(d, w) count(d, k = max({{ w }}, na.rm = TRUE)),
    function(d, w) distinct(d, k = max({{ w }}, na.rm = TRUE)),
    function(d, w) filter(d, x > max({{ w }}, na.rm = TRUE)),
    function(d, w) mutate(d, k = max({{ w }}, na.rm = TRUE))
  )
  for (p in verbs) {
    want <- tryCatch(p(df), error = function(e) e)
    expect_s3_class(want, "error")
    for (lazy in c(FALSE, TRUE)) {
      got <- tryCatch(suppressMessages(collect(p(tbl_gpu(df, lazy = lazy)))), error = function(e) e)
      expect_s3_class(got, "error")
      expect_identical(conditionMessage(got), conditionMessage(want))
    }
  }
})
