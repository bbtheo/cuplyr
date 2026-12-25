# A formula object spliced into recode_values(), case_match(), replace_values(),
# case_when() or replace_when() keeps its own environment (#270).
#
# dplyr evaluates each side of a formula in `f_env(dot) %||% user_env`
# (validate_and_split_formula()). A formula written in the call is an unevaluated
# `~` call: its sides see the columns, then the caller's variables. A formula
# object built elsewhere (a helper's `list(key ~ "hit")` spliced with `!!!` or
# `!!`, or `rlang::new_formula()`) sees the environment it was made in, never the
# columns, and never a variable of the same name where mutate() is called.
# - recode_values()/case_match()/replace_values(): a spliced formula stays on the
#   GPU only when each side is a literal constant or a bare symbol bound, from the
#   formula's environment up, to an atomic vector. Its values then enter the plan
#   as constants. Any other side (a call of any kind, `-1`, `.env$k`, `.data$x`, a
#   symbol not found there or bound to a function or a list) goes to dplyr on the
#   CPU, which gives its result or its error.
# - case_when()/replace_when(): a condition that names a column fails in dplyr; a
#   column-free one gives dplyr's result (and its warnings).

use_dplyr("mutate", "filter", "group_by", "recode_values", "case_match",
          "replace_values", "case_when", "replace_when", "across", "if_any",
          "cur_group_id", "summarise", "transmute", "if_all", "mutate_at",
          "filter_at", "vars")

p270_df <- function() {
  data.frame(g = c(1, 1, 2), s = c("a", "b", "c"), u = c("A", "B", "C"), n = 1:3,
             stringsAsFactors = FALSE)
}

# Helpers that build formulas in their own environment.
p270_rule <- function(key) list(key ~ "hit")
p270_rule1 <- function(key) key ~ "hit"
p270_both <- function(key, val) list(key ~ val)
p270_rule_free <- function() list(zz ~ "hit")
p270_rule_free_rhs <- function(key) list(key ~ zz)

test_that("recode_values() with a spliced formula reads the helper's variables", {
  skip_if_no_gpu()
  df <- p270_df()
  # no `key` where mutate() is called: dplyr finds the helper's
  same_native(df, function(d) mutate(d, y = recode_values(s, !!!p270_rule("b"), default = "miss")))
  # a `key` of the caller must not be used
  key <- "c"
  same_native(df, function(d) mutate(d, y = recode_values(s, !!!p270_rule("b"), default = "miss")))
  same_native(df, function(d) mutate(d, y = recode_values(s, !!!p270_rule("b"))))
})

test_that("case_match() with a spliced formula reads the helper's variables", {
  skip_if_no_gpu()
  df <- p270_df()
  same_native(df, function(d) mutate(d, y = case_match(s, !!!p270_rule("b"), .default = "miss")))
  key <- "c"
  same_native(df, function(d) mutate(d, y = case_match(s, !!!p270_rule("b"), .default = "miss")))
})

test_that("replace_values() with a spliced formula reads the helper's variables", {
  skip_if_no_gpu()
  df <- p270_df()
  same_native(df, function(d) mutate(d, y = replace_values(s, !!!p270_rule("b"))))
  key <- "c"
  same_native(df, function(d) mutate(d, y = replace_values(s, !!!p270_rule("b"))))
})

test_that("a single formula spliced with !! keeps its environment", {
  skip_if_no_gpu()
  df <- p270_df()
  key <- "a"
  same_native(df, function(d) mutate(d, y = recode_values(s, !!p270_rule1("b"), default = "miss")))
  same_native(df, function(d) mutate(d, y = replace_values(s, !!p270_rule1("c"))))
})

test_that("both sides of a spliced formula read the helper's variables", {
  skip_if_no_gpu()
  df <- p270_df()
  same_native(df, function(d) {
    mutate(d, y = recode_values(s, !!!p270_both("b", "VAL"), default = "miss"))
  })
  key <- "c"
  val <- "WRONG"
  same_native(df, function(d) {
    mutate(d, y = recode_values(s, !!!p270_both("b", "VAL"), default = "miss"))
  })
  same_native(df, function(d) mutate(d, y = case_match(s, !!!p270_both("b", "VAL"), .default = "miss")))
  same_native(df, function(d) mutate(d, y = replace_values(s, !!!p270_both("b", "VAL"))))
  # several formulas, from several helper calls
  same_native(df, function(d) {
    mutate(d, y = recode_values(s, !!!p270_both("a", "one"), !!!p270_both("c", "three"), default = "-"))
  })
})

test_that("a formula made in the global environment reads it, not the caller's", {
  skip_if_no_gpu()
  df <- p270_df()
  f_glob <- eval(quote(LETTERS[2] ~ "hit"), globalenv())
  expect_identical(rlang::f_env(f_glob), globalenv())
  # a LETTERS of the caller's must not be used: the formula's is base's
  LETTERS <- c("Z", "C")
  # `LETTERS[2]` is a call: dplyr evaluates it on the CPU
  same_value(df, function(d) mutate(d, y = recode_values(u, !!f_glob, default = "miss")))
  same_value(df, function(d) mutate(d, y = replace_values(u, !!f_glob)))
  # a bare symbol found from the global environment (base's LETTERS, a vector
  # of 26) and literal sides stay on the GPU
  f_sym <- eval(quote(LETTERS ~ "hit"), globalenv())
  same_native(df, function(d) mutate(d, y = recode_values(u, !!f_sym, default = "miss")))
  f_lit <- eval(quote("B" ~ "hit"), globalenv())
  same_native(df, function(d) mutate(d, y = replace_values(u, !!f_lit)))
})

test_that("a formula built with rlang::new_formula() reads its environment", {
  skip_if_no_gpu()
  df <- p270_df()
  e <- new.env(parent = emptyenv())
  e$key <- "c"
  e$val <- "NEW"
  nf <- rlang::new_formula(quote(key), quote(val), env = e)
  key <- "a"
  val <- "WRONG"
  same_native(df, function(d) mutate(d, y = recode_values(s, !!nf, default = "miss")))
  same_native(df, function(d) mutate(d, y = replace_values(s, !!nf)))
  same_native(df, function(d) mutate(d, y = case_match(s, !!nf, .default = "miss")))
})

test_that("a formula written in the call, or spliced unevaluated, still reads the caller", {
  skip_if_no_gpu()
  df <- p270_df()
  key <- "b"
  same_native(df, function(d) mutate(d, y = recode_values(s, key ~ "hit", default = "miss")))
  same_native(df, function(d) mutate(d, y = recode_values(s, !!quote(key ~ "hit"), default = "miss")))
  same_native(df, function(d) mutate(d, y = replace_values(s, !!!rlang::exprs(key ~ "hit"))))
  # an unevaluated right-hand side that names a column reads the column
  same_native(df, function(d) mutate(d, y = recode_values(s, !!quote(key ~ u), default = "miss")))
})

test_that("a spliced formula whose side names a column reads the helper's environment", {
  skip_if_no_gpu()
  df <- p270_df()
  rhs_col <- function(key) list(key ~ toupper(s))
  rhs_col_helper <- function(key) {
    s <- "HELPER"
    list(key ~ s)
  }
  lhs_col <- function() list(s ~ "hit")
  # `s` is a column, not in the helper: dplyr's "object not found" error
  same_error(df, function(d) mutate(d, y = recode_values(s, !!!rhs_col("b"), default = "miss")))
  same_error(df, function(d) mutate(d, y = replace_values(s, !!!rhs_col("b"))))
  same_error(df, function(d) mutate(d, y = recode_values(s, !!!lhs_col(), default = "miss")))
  # the helper's own `s` wins over the column (a bare symbol bound in the
  # formula's environment: the GPU takes it as a constant)
  same_native(df, function(d) mutate(d, y = recode_values(s, !!!rhs_col_helper("b"), default = "miss")))
  same_native(df, function(d) mutate(d, y = case_match(s, !!!rhs_col_helper("b"), .default = "miss")))
  same_native(df, function(d) mutate(d, y = replace_values(s, !!!rhs_col_helper("b"))))
})

test_that("spliced formulas in grouped mutate(), .by and filter()", {
  skip_if_no_gpu()
  df <- p270_df()
  key <- "c"
  same_native(df, function(d) {
    d |> group_by(g) |> mutate(y = recode_values(s, !!!p270_rule("b"), default = "miss"))
  })
  same_native(df, function(d) mutate(d, y = replace_values(s, !!!p270_rule("b")), .by = g))
  same_native(df, function(d) filter(d, recode_values(s, !!!p270_rule("b"), default = "miss") == "hit"))
})

test_that("case_when() with a spliced formula gives dplyr's error or result", {
  skip_if_no_gpu()
  df <- p270_df()
  above <- function(k) list(n > k ~ "hi")
  # the condition names a column, which the helper's environment lacks
  same_error(df, function(d) mutate(d, y = case_when(!!!above(2), .default = "lo")))
  k <- 0
  same_error(df, function(d) mutate(d, y = case_when(!!!above(2), .default = "lo")))
  same_error(df, function(d) mutate(d, y = case_when(!!above(2)[[1]], .default = "lo")))
  # a column-free condition from the helper: dplyr's result
  const_cond <- function(k) list(k > 1 ~ "hi")
  same_value(df, function(d) mutate(d, y = case_when(!!!const_cond(2), .default = "lo")))
  same_value(df, function(d) mutate(d, y = case_when(!!!const_cond(0), .default = "lo")))
  same_value(df, function(d) mutate(d, y = case_when(!!!const_cond(2))))
  # a formula written in the call is unchanged (and stays on the GPU)
  same_native(df, function(d) mutate(d, y = case_when(n > k ~ "hi", .default = "lo")))
})

test_that("replace_when() with a spliced formula gives dplyr's error or result", {
  skip_if_no_gpu()
  df <- p270_df()
  above <- function(k) list(n > k ~ 0L)
  same_error(df, function(d) mutate(d, y = replace_when(n, !!!above(2))))
  k <- 0
  same_error(df, function(d) mutate(d, y = replace_when(n, !!!above(2))))
  # a column-free condition from the helper has size 1, which replace_when()
  # rejects ("`..1 (left)` must have size 3, not size 1.")
  const_cond <- function(k) list(k > 1 ~ 0L)
  same_error(df, function(d) mutate(d, y = replace_when(n, !!!const_cond(2))))
  same_error(df, function(d) mutate(d, y = replace_when(n, !!!const_cond(0))))
  same_native(df, function(d) mutate(d, y = replace_when(n, n > k ~ 0L)))
})

test_that("a spliced formula naming a variable only the caller has is dplyr's error", {
  skip_if_no_gpu()
  df <- p270_df()
  rule_free <- p270_rule_free
  rule_free_rhs <- p270_rule_free_rhs
  # dplyr evaluates the sides in the helpers' environments (made at the top of
  # this file), which have no `zz`
  zz <- "b"
  same_error(df, function(d) mutate(d, y = recode_values(s, !!!rule_free(), default = "miss")))
  same_error(df, function(d) mutate(d, y = case_match(s, !!!rule_free(), .default = "miss")))
  same_error(df, function(d) mutate(d, y = replace_values(s, !!!rule_free())))
  same_error(df, function(d) mutate(d, y = recode_values(s, !!!rule_free_rhs("b"), default = "miss")))
})

test_that("a spliced formula reading a column through .data is dplyr's", {
  skip_if_no_gpu()
  df <- p270_df()
  data_rhs <- function(key) list(key ~ .data$u)
  same_error(df, function(d) mutate(d, y = recode_values(s, !!!data_rhs("b"), default = "miss")))
})

test_that("a spliced formula keeps its environment inside across(), if_any() and beside cur_group_id()", {
  skip_if_no_gpu()
  df <- p270_df()
  df$v <- c("b", "b", "a")
  key <- "c"
  same_native(df, function(d) {
    mutate(d, across(c(s, v), ~ recode_values(.x, !!!p270_rule("b"), default = "miss")))
  })
  same_native(df, function(d) {
    mutate(d, across(c(s, v), function(col) replace_values(col, !!!p270_rule("b"))))
  })
  same_native(df, function(d) {
    filter(d, if_any(c(s, v), ~ recode_values(.x, !!!p270_rule("b"), default = "miss") == "hit"))
  })
  same_native(df, function(d) {
    mutate(d, id = cur_group_id(), y = recode_values(s, !!!p270_rule("b"), default = "miss"))
  })
  same_native(df, function(d) {
    d |> group_by(g) |> mutate(id = cur_group_id(), y = replace_values(s, !!!p270_rule("b")))
  })
  same_value(df, function(d) {
    d |> group_by(g) |> filter(cur_group_id() == 1L, recode_values(s, !!!p270_rule("b"), default = "miss") == "hit")
  })
  # case_when(): the helper's condition names a column, dplyr's error
  above <- function(k) list(n > k ~ "hi")
  k <- 0
  same_error(df, function(d) {
    mutate(d, id = cur_group_id(), y = case_when(!!!above(2), .default = "lo"))
  })
  same_error(df, function(d) mutate(d, across(s, ~ case_when(!!!above(2), .default = .x))))
  # a clause written in the lambda still sees `.x` and the columns
  same_native(df, function(d) mutate(d, across(c(s, v), ~ recode_values(.x, "b" ~ u, default = .x))))
})

test_that("spliced formulas in summarise(across()), transmute(across()) and if_all()", {
  skip_if_no_gpu()
  df <- p270_df()
  df$v <- c("b", "b", "a")
  key <- "c"
  same_value(df, function(d) {
    summarise(d, across(c(s, v), ~ sum(recode_values(.x, !!!p270_rule("b"), default = "miss") == "hit")))
  })
  same_value(df, function(d) {
    transmute(d, across(c(s, v), ~ recode_values(.x, !!!p270_rule("b"), default = "miss")))
  })
  same_value(df, function(d) {
    filter(d, if_all(c(s, v), ~ recode_values(.x, !!!p270_rule("b"), default = "miss") == "hit"))
  })
})

test_that("a quosure injected into an across()/if_any() lambda keeps dplyr's meaning", {
  skip_if_no_gpu()
  df <- data.frame(x = c(10, 20, 30), a = c(1, 2, 3), b = c(4, 5, 6))
  # `{{ k }}` is the column `x`, which the lambda's own `x` must not replace
  scale_by <- function(d, k) mutate(d, across(c(a, b), function(x) x * {{ k }}))
  below <- function(d, k) filter(d, if_any(c(a, b), function(x) x < {{ k }}))
  scale_by_v <- function(d, k) mutate(d, across(c(a, b), function(v) v * {{ k }}))
  same_value(df, function(d) scale_by(d, x))
  same_value(df, function(d) below(d, x))
  same_value(df, function(d) scale_by_v(d, x))
  # a quosure that names `.x` is evaluated in its own environment: dplyr's error
  q <- rlang::quo(.x * 2)
  same_error(df, function(d) mutate(d, across(c(a, b), ~ !!q + 1)))
  # a quosure that names no lambda argument
  k2 <- rlang::quo(x)
  same_value(df, function(d) mutate(d, across(c(a, b), ~ .x * !!k2)))
})

test_that("a quosure inside a function or formula given as a value is inert, as in dplyr", {
  skip_if_no_gpu()
  df <- data.frame(x = c(10, 20, 30), a = c(1, 2, 3), b = c(4, 5, 6))
  k <- 2
  # dplyr calls these values; the embedded quosure is an object there, and
  # arithmetic on it is rlang's error
  f_val <- rlang::new_function(rlang::exprs(v = ), rlang::expr(v * !!rlang::quo(k)))
  g_val <- rlang::new_formula(NULL, rlang::expr(.x * !!rlang::quo(k)))
  p_val <- rlang::new_function(rlang::exprs(v = ), rlang::expr(v > !!rlang::quo(k)))
  h_val <- rlang::inject(~ .x > !!rlang::quo(k))
  same_error(df, function(d) mutate(d, across(c(a, b), f_val)))
  same_error(df, function(d) mutate(d, across(c(a, b), g_val)))
  same_error(df, function(d) mutate_at(d, vars(a, b), f_val))
  same_error(df, function(d) filter(d, if_any(c(a, b), p_val)))
  same_error(df, function(d) filter_at(d, vars(a, b), h_val))
  # a scoped verb's lambda whose quosure names `.x`
  same_error(df, function(d) mutate_at(d, vars(a, b), ~ .x * !!rlang::quo(.x)))
  # the same body written in the call: dplyr evaluates the quosure
  same_value(df, function(d) mutate(d, across(c(a, b), function(v) v * !!rlang::quo(k))))
})

# --- what a side may be and stay on the GPU ---------------------------------------

test_that("a function called in a spliced formula's side is dplyr's", {
  skip_if_no_gpu()
  df <- p270_df()
  # the helper's own toupper() shadows base's: dplyr calls the helper's
  rule_fn <- function() {
    toupper <- function(x) "zzz"
    list("b" ~ toupper("hit"))
  }
  same_value(df, function(d) mutate(d, y = recode_values(s, !!!rule_fn(), default = "miss")))
  same_value(df, function(d) mutate(d, y = replace_values(s, !!!rule_fn())))
  # a formula whose environment can't see toupper() at all: dplyr's error
  e5 <- new.env(parent = emptyenv())
  e5$key <- "b"
  e5$val <- "new"
  nf5 <- rlang::new_formula(quote(key), quote(toupper(val)), env = e5)
  same_error(df, function(d) mutate(d, y = recode_values(s, !!nf5, default = "miss")))
  same_error(df, function(d) mutate(d, y = case_match(s, !!nf5, .default = "miss")))
  # a namespaced call
  rule_ns <- function() list("b" ~ base::toupper("hit"))
  same_value(df, function(d) mutate(d, y = recode_values(s, !!!rule_ns(), default = "miss")))
  # c() of literals and a negative literal are calls too: dplyr's result
  rule_c <- function() list(c("a", "b") ~ "hit")
  same_value(df, function(d) mutate(d, y = recode_values(s, !!!rule_c(), default = "miss")))
  rule_neg <- function() list("b" ~ -1)
  same_value(df, function(d) mutate(d, y = recode_values(s, !!!rule_neg(), default = 0)))
  rule_neg_lhs <- function() list(-2L ~ 0L)
  same_value(df, function(d) mutate(d, y = replace_values(n, !!!rule_neg_lhs())))
})

test_that("the .env pronoun in a spliced formula's side is dplyr's error", {
  skip_if_no_gpu()
  df <- p270_df()
  rule_env <- function(k) list(.env$k ~ "hit")
  same_error(df, function(d) mutate(d, y = recode_values(s, !!!rule_env("b"), default = "miss")))
  rule_env_rhs <- function(k) list("b" ~ .env$k)
  same_error(df, function(d) mutate(d, y = replace_values(s, !!!rule_env_rhs("B"))))
})

test_that("a symbol bound to something other than a vector is dplyr's", {
  skip_if_no_gpu()
  df <- p270_df()
  rule_list <- function() {
    k <- list("b")
    list(k ~ "hit")
  }
  rule_fun <- function() {
    v <- toupper
    list("b" ~ v)
  }
  rule_null <- function() {
    v <- NULL
    list("b" ~ v)
  }
  same_error(df, function(d) mutate(d, y = recode_values(s, !!!rule_list(), default = "miss")))
  same_error(df, function(d) mutate(d, y = recode_values(s, !!!rule_fun(), default = "miss")))
  same_error(df, function(d) mutate(d, y = recode_values(s, !!!rule_null(), default = "miss")))
})

test_that("literal sides and symbols bound to vectors stay on the GPU", {
  skip_if_no_gpu()
  df <- p270_df()
  key <- "a"
  # a formula whose environment is the empty one, with literal sides
  ee <- rlang::new_formula("b", "hit", env = emptyenv())
  same_native(df, function(d) mutate(d, y = recode_values(s, !!ee, default = "miss")))
  same_native(df, function(d) mutate(d, y = replace_values(s, !!ee)))
  # a symbol bound to a vector of several values on the left
  rule_vec <- function() {
    k <- c("a", "b")
    list(k ~ "hit")
  }
  same_native(df, function(d) mutate(d, y = recode_values(s, !!!rule_vec(), default = "miss")))
  same_native(df, function(d) mutate(d, y = case_match(s, !!!rule_vec(), .default = "miss")))
  # numbers: an integer `x`, values of the helper
  rule_num <- function(k, v) list(k ~ v)
  same_native(df, function(d) mutate(d, y = replace_values(n, !!!rule_num(2L, 0L))))
  same_native(df, function(d) mutate(d, y = recode_values(n, !!!rule_num(3L, 10), default = 0)))
})

test_that("values from a spliced formula are cast as constants written in the call", {
  skip_if_no_gpu()
  df <- p270_df()
  rule_num <- function(k, v) list(k ~ v)
  # vctrs casts 5 into an integer `x` without loss: GPU
  same_native(df, function(d) mutate(d, y = replace_values(n, !!!rule_num(2L, 5))))
  # 1.5 into an integer `x` is lossy: dplyr's error, on either side
  same_error(df, function(d) mutate(d, y = replace_values(n, !!!rule_num(2L, 1.5))))
  same_error(df, function(d) mutate(d, y = replace_values(n, !!!rule_num(1.5, 0L))))
})

test_that("a right-hand side that is a whole column of values is dplyr's", {
  skip_if_no_gpu()
  df <- p270_df()
  rule_rhs3 <- function() {
    v <- c("x", "y", "z")
    list("b" ~ v)
  }
  same_value(df, function(d) mutate(d, y = recode_values(s, !!!rule_rhs3(), default = "miss")))
})

test_that(".x inside a spliced formula in an across()/if_any() lambda gives dplyr's result", {
  skip_if_no_gpu()
  df <- p270_df()
  df$v <- c("b", "b", "a")
  # dplyr replaces `.x` inside the formula by the column's name, then
  # evaluates it in the helper's environment
  hx <- function() list(.x ~ "hit")
  same_error(df, function(d) mutate(d, across(c(s, v), ~ recode_values(.x, !!!hx(), default = "miss"))))
  hx2 <- function() {
    s <- "b"
    v <- "a"
    list(.x ~ "hit")
  }
  same_value(df, function(d) {
    filter(d, if_any(c(s, v), ~ recode_values(.x, !!!hx2(), default = "miss") == "hit"))
  })
  same_value(df, function(d) {
    mutate(d, across(c(s, v), ~ recode_values(.x, !!!hx2(), default = "miss")))
  })
})

test_that("spliced formulas in summarise() and on a rowwise table", {
  skip_if_no_gpu()
  df <- p270_df()
  key <- "c"
  same_value(df, function(d) {
    d |> group_by(g) |> summarise(y = sum(recode_values(s, !!!p270_rule("b"), default = "miss") == "hit"))
  })
  same_value(df, function(d) {
    d |> dplyr::rowwise() |> mutate(y = recode_values(s, !!!p270_rule("b"), default = "miss"))
  })
})

test_that("the fallback notice says why a spliced formula left the GPU", {
  skip_if_no_gpu()
  df <- p270_df()
  reasons <- character()
  rule_fn <- function() list("b" ~ toupper("hit"))
  withr::with_options(list(cuplyr.fallback = "silent"), withCallingHandlers(
    collect(mutate(tbl_gpu(df), y = recode_values(s, !!!rule_fn(), default = "miss"))),
    cuplyr_cpu_fallback = function(c) reasons <<- c(reasons, c$reason)
  ))
  expect_true(any(grepl("outside the call", reasons, fixed = TRUE)), info = paste(reasons, collapse = " / "))
})

test_that("a lambda argument inside a spliced formula in if_any()/if_all() in mutate() is dplyr's", {
  skip_if_no_gpu()
  # dplyr's mutate() and transmute() call if_any()/if_all() as functions: the
  # lambda's argument inside a spliced formula is not replaced, and the
  # formula's sides are evaluated in the helper's environment as they are
  x <- c("b", "a", "c")
  df2 <- data.frame(x = x)
  rule_for <- function(.x) list(.x ~ "hit")
  same_value(df2, function(d) {
    mutate(d, y = if_any(x, ~ recode_values(.x, !!!rule_for("c"), default = "miss") == "hit"))
  })
  df <- data.frame(s = c("a", "b", "c"), v = c("b", "b", "a"))
  hx2 <- function() {
    s <- "b"
    v <- "a"
    list(.x ~ "hit")
  }
  same_error(df, function(d) {
    mutate(d, y = if_any(c(s, v), ~ recode_values(.x, !!!hx2(), default = "miss") == "hit"))
  })
  same_error(df, function(d) {
    transmute(d, y = if_all(c(s, v), ~ recode_values(.x, !!!hx2(), default = "miss") == "hit"))
  })
  hcol <- function() {
    s <- "b"
    v <- "b"
    list(col ~ "hit")
  }
  same_error(df, function(d) {
    transmute(d, y = if_all(c(s, v), function(col) recode_values(col, !!!hcol(), default = "miss") == "hit"))
  })
  # cur_column() inside a spliced formula: dplyr evaluates it in the helper's
  # environment, which (in this file) can't find dplyr's cur_column()
  rule_cc <- function() list(cur_column() ~ "hit")
  same_error(df, function(d) {
    mutate(d, across(c(s, v), ~ recode_values(.x, !!!rule_cc(), default = "miss")))
  })
})

test_that("inlined vectors, factors and dates from a spliced formula give dplyr's result", {
  skip_if_no_gpu()
  df <- p270_df()
  # a vector inlined as the left-hand side (not a call, not a symbol)
  nf_vec <- rlang::new_formula(c("a", "b"), "hit", env = emptyenv())
  same_native(df, function(d) mutate(d, y = recode_values(s, !!nf_vec, default = "miss")))
  # a factor and a Date from a helper's variables
  rule_fac <- function() {
    k <- factor("b")
    list(k ~ "hit")
  }
  same_value(df, function(d) mutate(d, y = recode_values(s, !!!rule_fac(), default = "miss")))
  rule_date <- function() {
    k <- as.Date("2020-01-01")
    list("b" ~ k)
  }
  same_error(df, function(d) mutate(d, y = recode_values(s, !!!rule_date(), default = "miss")))
  dd <- data.frame(d = as.Date(c("2020-01-01", "2020-01-02")))
  rule_d2 <- function() {
    k <- as.Date("2020-01-02")
    v <- as.Date("1999-12-31")
    list(k ~ v)
  }
  same_value(dd, function(d) mutate(d, y = replace_values(d, !!!rule_d2())))
})

test_that("cur_column() inside a spliced formula is dplyr's, also where nothing reads a column", {
  skip_if_no_gpu()
  # dplyr never replaces cur_column(): it calls the function found from the
  # formula's own environment (here the helper's), in its column context
  df <- data.frame(s = c("s", "v"), v = c("v", "s"))
  h <- function() {
    cur_column <- function() "v"
    list(cur_column() ~ "hit")
  }
  same_value(df, function(d) mutate(d, across(c(s, v), ~ recode_values("v", !!!h(), default = "miss"))))
  same_value(df, function(d) {
    transmute(d, across(c(s, v), ~ recode_values("v", !!!h(), default = "miss")))
  })
  same_value(df, function(d) {
    filter(d, if_all(c(s, v), ~ recode_values("v", !!!h(), default = "miss") == "hit"))
  })
  same_value(df, function(d) {
    mutate(d, y = if_all(c(s, v), ~ recode_values("v", !!!h(), default = "miss") == "hit"))
  })
  hcw <- function() {
    cur_column <- function() "v"
    list(cur_column() == "v" ~ "hit")
  }
  same_value(df, function(d) mutate(d, across(c(s, v), ~ case_when(!!!hcw(), .default = "miss"))))
  # an environment where cur_column() can't be found: dplyr's error
  f <- rlang::new_formula(quote(cur_column()), "hit", env = emptyenv())
  same_error(df, function(d) mutate(d, across(c(s, v), ~ recode_values("s", !!f, default = "miss"))))
  rule_cc <- function() list(cur_column() ~ "hit")
  same_error(df, function(d) {
    mutate(d, across(c(s, v), ~ recode_values("s", !!!rule_cc(), default = "miss")))
  })
})

test_that("a placeholder inside a spliced formula in a computed if_any() of group_by() and arrange()", {
  skip_if_no_gpu()
  x <- c("b", "a", "c")
  df2 <- data.frame(x = x, n = c(2, 1, 3))
  rule_for <- function(.x) list(.x ~ "hit")
  same_value(df2, function(d) {
    group_by(d, y = if_any(x, ~ recode_values(.x, !!!rule_for("c"), default = "miss") == "hit"))
  })
  same_value(df2, function(d) {
    dplyr::arrange(d, if_any(x, ~ recode_values(.x, !!!rule_for("c"), default = "miss") == "hit"), n)
  })
})

test_that("cur_group_id() inside a spliced formula gives dplyr's result", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2, 3), n = c(1L, 2L, 2L, 3L))
  hd <- function() list(cur_group_id() ~ "hit")
  hg <- function() {
    cur_group_id <- function() 2L
    list(cur_group_id() ~ "hit")
  }
  same_value(df, function(d) {
    mutate(group_by(d, g), y = recode_values(n, !!!hd(), default = "miss"),
           z = recode_values(n, !!!hg(), default = "miss"))
  })
  # nothing in the dot reads a column
  same_value(df, function(d) {
    mutate(group_by(d, g), y = recode_values(2L, !!!hd(), default = "miss"),
           z = recode_values(2L, !!!hg(), default = "miss"))
  })
  same_value(df, function(d) {
    filter(group_by(d, g), recode_values(2L, !!!hg(), default = "miss") == "hit")
  })
  same_value(df, function(d) {
    mutate(group_by(d, g), across(n, ~ recode_values(2L, !!!hg(), default = "miss")))
  })
})
