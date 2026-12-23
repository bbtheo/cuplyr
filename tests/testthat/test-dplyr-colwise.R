# The superseded colwise family (mutate_at(), summarise_all(), filter_all(), top_n(), ...)
# has no methods for tbl_gpu: dplyr's own functions build and call mutate(), filter() and
# summarise(), and the results must match dplyr.

bind_dplyr("vars", "mutate_at", "mutate_all", "filter_all", "summarise_all")

test_that("mutate_at()/mutate_all()/mutate_if() work on tbl_gpu and match dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:5, y = 6:10, g = c(1, 1, 2, 2, 2))

  expect_same_as_dplyr(df, function(tbl) dplyr::mutate_at(tbl, dplyr::vars(x, y), ~ . * 2))
  expect_same_as_dplyr(df, function(tbl) dplyr::mutate_all(tbl, ~ . * 2))
  expect_same_as_dplyr(df, function(tbl) dplyr::mutate_if(tbl, is.numeric, ~ . + 1))
})

test_that("summarise_at()/summarise_all()/summarise_if() work on tbl_gpu and match dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:5, y = 6:10, g = c(1, 1, 2, 2, 2))

  expect_same_as_dplyr(df, function(tbl) {
    dplyr::summarise_at(dplyr::group_by(tbl, g), dplyr::vars(x), sum)
  }, arrange_by = "g")
  expect_same_as_dplyr(df, function(tbl) {
    dplyr::summarise_all(dplyr::group_by(tbl, g), sum)
  }, arrange_by = "g")
  expect_same_as_dplyr(df, function(tbl) {
    dplyr::summarise_if(dplyr::group_by(tbl, g), is.numeric, sum)
  }, arrange_by = "g")
})

test_that("top_n()/top_frac() work on tbl_gpu and match dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:5, y = 6:10, g = c(1, 1, 2, 2, 2))

  expect_same_as_dplyr(df, function(tbl) dplyr::top_n(tbl, 2, x), arrange_by = "x")
  expect_same_as_dplyr(df, function(tbl) dplyr::top_frac(tbl, 0.4, x), arrange_by = "x")
  expect_same_as_dplyr(df, function(tbl) {
    dplyr::top_n(dplyr::group_by(tbl, g), 1, x)
  }, arrange_by = c("g", "x"))
})

# --- a colwise dot comparing a STRING with a non-STRING operand ---

# The plain verbs' type gate sends these to the CPU.
colwise_df <- data.frame(x = c(1.5, 2, NA, 4), s = c("a", "b", NA, "d"))

test_that("a known function with a string argument compares like dplyr", {
  skip_if_no_gpu()
  df <- colwise_df
  expect_dplyr_both(df, function(d) mutate_at(d, vars(x), "==", "a"))
  expect_dplyr_both(df, function(d) mutate_at(d, vars(x, s), `!=`, "b"))
})

test_that("%in% with a string set on a numeric column matches dplyr", {
  skip_if_no_gpu()
  df <- colwise_df
  expect_dplyr_both(df, function(d) filter_all(d, function(v) v %in% c("a", "2", "b")))
  expect_dplyr_both(df, function(d) mutate_all(d, function(v) v %in% c("a", "b")))
})

test_that("a string held in a variable is seen through a closure", {
  skip_if_no_gpu()
  df <- colwise_df
  lbl <- "b"
  expect_dplyr_both(df, function(d) filter_all(d, function(v) v != lbl))
  expect_dplyr_both(df, function(d) mutate_at(d, vars(x, s), function(v) v == lbl))
})

test_that("string-vs-string colwise comparisons are still rewritten", {
  skip_if_no_gpu()
  df <- colwise_df
  q <- rlang::new_quosure(as.call(list(function(v) v == "a", quote(s))), globalenv())
  dots <- colwise_rewrite_dots(list(s = q), current_schema(tbl_gpu(df)))
  expect_false(colwise_has_fn_head(rlang::quo_get_expr(dots[[1]])))
  # the rewrite checks no types: the plain verbs' gate decides native vs CPU
  q <- rlang::new_quosure(as.call(list(function(v) v == "a", quote(x))), globalenv())
  dots <- colwise_rewrite_dots(list(x = q), current_schema(tbl_gpu(df)))
  expect_false(colwise_has_fn_head(rlang::quo_get_expr(dots[[1]])))
})

test_that("plain filter() of a number against a string matches dplyr", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1.5, 2, NA, 4))
  expect_dplyr_both(df, function(d) filter(d, x != "a"))
})

test_that("cur_ prefixed variables do not force a fallback (call heads only)", {
  skip_if_no_gpu()
  expect_false(colwise_calls_cur(quote(.x * cur_rate)))
  expect_true(colwise_calls_cur(quote(.x + nchar(cur_column()))))
  expect_true(colwise_calls_cur(quote(dplyr::cur_column())))
  expect_false(colwise_calls_cur(quote(case_when(x > 1 ~ 1, ))))
})

test_that("a comparison inside an aggregate stays native", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- data.frame(x = c(1, 3, NA, 5), y = c(0, 4, 2, 1))
  for (coll in c("C", "en_US.UTF-8")) {
    ok <- tryCatch({ withr::local_collate(coll); TRUE }, warning = function(w) FALSE)
    if (!ok) next
    withr::local_collate(coll)
    expect_dplyr_both(df, function(d) summarise_all(d, ~ any(. > 2, na.rm = TRUE)))
    expect_dplyr_both(df, function(d) summarise_all(d, ~ mean(. > 2, na.rm = TRUE)))
    expect_dplyr_both(df, function(d) summarise_all(d, ~ max(. > 2, na.rm = TRUE)))
  }
})

test_that("only C and POSIX count as byte-order collations", {
  skip_if_no_gpu()
  withr::local_collate("C")
  expect_true(session_collation_is_c())
  ok <- tryCatch({ withr::local_collate("C.UTF-8"); TRUE }, warning = function(w) FALSE)
  skip_if_not(ok, "C.UTF-8 unavailable")
  withr::local_collate("C.UTF-8")
  expect_identical(session_collation_is_c(), identical(sort(c("a", "B")), c("B", "a")))
})

# --- colwise_rewrite_dots() resolves each distinct function once per call ---

# What the memo (colwise_fn_plan()) must keep apart: closures that differ only in their
# environment, extra args, and the column-dependent checks (desc() on a string, a column
# landing in a call head).

f60m_schema <- function(names, types) list(names = names, types = types)

f60m_dot <- function(fn, col, ..., env = globalenv()) {
  rlang::new_quosure(as.call(c(list(fn, as.name(col)), list(...))), env)
}

f60m_inline <- function(fml) {
  structure(rlang::as_function(fml), class = "inline_colwise_function", formula = fml)
}

test_that("closures with the same body but different environments keep their own", {
  mk <- function(k) function(x) x * k
  f1 <- mk(2)
  f2 <- mk(3)
  schema <- f60m_schema(c("v1", "v2"), c("FLOAT64", "FLOAT64"))
  dots <- colwise_rewrite_dots(
    list(a = f60m_dot(f1, "v1"), b = f60m_dot(f2, "v1"), c = f60m_dot(f1, "v2")),
    schema
  )
  for (q in dots) expect_false(colwise_has_fn_head(rlang::quo_get_expr(q)))
  data <- list(v1 = 10, v2 = 100)
  expect_equal(rlang::eval_tidy(dots$a, data), 20)
  expect_equal(rlang::eval_tidy(dots$b, data), 30)
  expect_equal(rlang::eval_tidy(dots$c, data), 200)
})

test_that("the same function with different extra args is resolved per args", {
  schema <- f60m_schema(c("v1", "v2"), c("FLOAT64", "FLOAT64"))
  dots <- colwise_rewrite_dots(
    list(a = f60m_dot(round, "v1", 1), b = f60m_dot(round, "v2", digits = 2), c = f60m_dot(round, "v1", 1)),
    schema
  )
  expect_identical(rlang::quo_get_expr(dots$a), quote(round(v1, 1)))
  expect_identical(rlang::quo_get_expr(dots$b), quote(round(v2, digits = 2)))
  expect_identical(rlang::quo_get_expr(dots$c), quote(round(v1, 1)))
})

test_that("desc() is still checked per column within one call", {
  schema <- f60m_schema(c("s", "x", "t"), c("STRING", "FLOAT64", "STRING"))
  env <- new.env(parent = globalenv())
  env$desc <- dplyr::desc
  orig <- lapply(c("x", "s", "x", "t"), function(col) f60m_dot(dplyr::desc, col, env = env))
  dots <- colwise_rewrite_dots(orig, schema)
  expect_identical(rlang::quo_get_expr(dots[[1]]), quote(desc(x)))
  expect_identical(dots[[2]], orig[[2]])
  expect_identical(rlang::quo_get_expr(dots[[3]]), quote(desc(x)))
  expect_identical(dots[[4]], orig[[4]])
})

test_that("a column substituted into a call head is checked per column", {
  # `~ .x(1)` is only native when the column's name is one the IR knows
  fn <- f60m_inline(~ .x(1))
  schema <- f60m_schema(c("zz", "mean"), c("FLOAT64", "FLOAT64"))
  for (cols in list(c("zz", "mean"), c("mean", "zz"))) {
    orig <- list(f60m_dot(fn, cols[1]), f60m_dot(fn, cols[2]))
    dots <- colwise_rewrite_dots(orig, schema)
    is_mean <- cols == "mean"
    expect_identical(rlang::quo_get_expr(dots[[which(is_mean)]]), quote(mean(1)))
    expect_identical(dots[[which(!is_mean)]], orig[[which(!is_mean)]])
  }
})

test_that("a function that can't be rewritten leaves every dot untouched", {
  f <- function(x) x + nchar(cur_column())
  schema <- f60m_schema(c("v1", "v2"), c("FLOAT64", "FLOAT64"))
  orig <- list(a = f60m_dot(f, "v1"), b = f60m_dot(f, "v2"), c = f60m_dot(abs, "v2"))
  dots <- colwise_rewrite_dots(orig, schema)
  expect_identical(dots$a, orig$a)
  expect_identical(dots$b, orig$b)
  expect_identical(rlang::quo_get_expr(dots$c), quote(abs(v2)))
})

test_that("the registry name cache follows a mocked registry", {
  expect_false("f60_bogus" %in% across_registry_names()$known)
  local({
    testthat::local_mocked_bindings(
      ir_call_registry = local({
        r <- ir_call_registry
        r[["f60_bogus"]] <- list(arity = 1L, parse = NULL, type = type_arg1, lower = NULL)
        r
      }),
      .package = "cuplyr"
    )
    expect_true("f60_bogus" %in% across_registry_names()$known)
    expect_true("f60_bogus" %in% across_registry_names()$heads)
  })
  expect_false("f60_bogus" %in% across_registry_names()$known)
  expect_false("f60_bogus" %in% across_registry_names()$heads)
})

# The per-dot screens before across() expansion skip their walk when
# all.names() rules the name out; what the walk finds must not change.
test_that("the zero-arg-call and fallback screens still find nested, quoted and pkg:: calls", {
  q <- rlang::quo(cur_group_id())
  expect_true(expr_contains_zero_arg_call(quote(f(x, dplyr::cur_group_id())), "cur_group_id"))
  expect_true(expr_contains_zero_arg_call(rlang::expr(g(!!q)), "cur_group_id"))
  expect_false(expr_contains_zero_arg_call(quote(f(cur_group_id(1))), "cur_group_id"))
  expect_false(expr_contains_zero_arg_call(quote(f(cur_group_id)), "cur_group_id"))
  expect_false(expr_contains_zero_arg_call(quote(scale(x)[, 1]), "cur_group_id"))
  expect_true(expr_contains_zero_arg_call(quote(scale(cur_group_id())[, 1]), "cur_group_id"))

  fb <- function(e) dots_need_fallback(list(rlang::new_quosure(e, globalenv())))
  expect_true(fb(quote(mean(dplyr::pick(x)))))
  expect_true(fb(rlang::expr(sum(!!rlang::quo(c_across(a:b))))))
  expect_true(fb(quote(f(across(x, mean)))))
  expect_true(fb(quote(across(x, mean, .unpack = TRUE))))
  expect_false(fb(quote(across(x, mean))))
  expect_false(fb(quote(scale(x)[, 1])))
  expect_false(fb(quote(mean(x))))
})
