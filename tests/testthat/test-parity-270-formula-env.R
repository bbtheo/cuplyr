# Acceptance tests for #270: a formula object spliced into recode_values(),
# case_match(), replace_values(), case_when() or replace_when() keeps its own
# environment.
#
# Contract (dplyr 1.2.1, R/case-when.R validate_and_split_formula()): each
# side of a formula is evaluated in `f_env(dot) %||% user_env`. A formula
# written inside the call is an unevaluated `~` call: R evaluates it in the
# data mask, so its sides see the columns and then the caller's variables. A
# formula object built elsewhere (a helper's `list(key ~ "hit")`, spliced with
# `!!!` or `!!`, or `rlang::new_formula()`) keeps the environment it was made
# in: its sides see that environment, never the columns, and never a variable
# of the same name where mutate() is called.
# - recode_values()/case_match()/replace_values(): a spliced formula stays on
#   the GPU only when each side is a literal constant or a bare symbol bound,
#   from the formula's environment up, to an atomic vector. Its values then
#   enter the plan as constants (and go through the same type checks as a
#   constant written in the call). Any other side (a call of any kind,
#   `-1`, `c("a", "b")`, `toupper("x")`, `.env$k`, `.data$x`, `pkg::f()`, a
#   symbol not found there or bound to a function or a list) goes to dplyr on
#   the CPU, which gives its result or its error.
# - A side that names a column: dplyr reads the formula's environment
#   (an error when the name is not there, the helper's value when it is).
# - case_when()/replace_when(): a condition that names a column fails in
#   dplyr ("Failed to evaluate the left-hand side of formula 1."); a
#   column-free one gives dplyr's result (and its warnings).

for (p270_fn in c("mutate", "filter", "group_by", "recode_values", "case_match",
                  "replace_values", "case_when", "replace_when", "across", "if_any",
                  "cur_group_id", "summarise", "transmute", "if_all", "mutate_at",
                  "filter_at", "vars")) {
  assign(p270_fn, getExportedValue("dplyr", p270_fn))
}
rm(p270_fn)

p270_df <- function() {
  data.frame(g = c(1, 1, 2), s = c("a", "b", "c"), u = c("A", "B", "C"), n = 1:3,
             stringsAsFactors = FALSE)
}

# Runs `pipeline(x)`; a tbl_gpu result is collected afterwards. Returns the
# value or the error, where the error was raised ("verb" or "collect"), and
# every warning, in order.
p270_run <- function(x, pipeline) {
  warns <- list()
  stage <- "verb"
  value <- tryCatch(
    withCallingHandlers(
      {
        out <- pipeline(x)
        if (inherits(out, "tbl_gpu")) {
          stage <- "collect"
          out <- collect(out)
        }
        out
      },
      warning = function(w) {
        warns[[length(warns) + 1L]] <<- w
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) e
  )
  list(value = value, stage = stage, warnings = warns)
}

p270_call <- function(e) {
  if (is.null(e$call)) NA_character_ else rlang::format_error_call(e$call)
}

p270_warning_text <- function(ws) {
  vapply(ws, function(w) paste(c(class(w), conditionMessage(w)), collapse = " | "), "")
}

# dplyr on a tibble and cuplyr (eager and lazy) give the same value (types and
# groups included) or the same error (class, message, call, and the parent's
# class and message), raised at the verb, and the same warnings. `error` says
# whether dplyr itself errors, so a test can't compare two errors by accident.
# `native = TRUE` runs the GPU side under `cuplyr.fallback = "error"`: the
# call must not leave the GPU.
p270_same <- function(df, pipeline, error, native = FALSE) {
  withr::local_options(lifecycle_verbosity = "quiet")
  cpu <- p270_run(tibble::as_tibble(df), pipeline)
  expect_identical(inherits(cpu$value, "error"), error,
                   info = if (inherits(cpu$value, "error")) conditionMessage(cpu$value) else "dplyr gave a value")
  for (lazy in c(FALSE, TRUE)) {
    mode <- if (lazy) "lazy" else "eager"
    gpu <- withr::with_options(
      list(cuplyr.fallback = if (native) "error" else "silent"),
      p270_run(tbl_gpu(df, lazy = lazy), pipeline)
    )
    if (error) {
      e <- gpu$value
      expect_true(inherits(e, "error"), info = sprintf("GPU side errors (%s)", mode))
      if (!inherits(e, "error")) next
      c0 <- cpu$value
      expect_identical(gpu$stage, "verb", info = sprintf("error raised at the verb (%s)", mode))
      expect_identical(class(e), class(c0), info = sprintf("error class (%s): %s", mode, conditionMessage(e)))
      expect_identical(conditionMessage(e), conditionMessage(c0), info = sprintf("error message (%s)", mode))
      expect_identical(p270_call(e), p270_call(c0), info = sprintf("error call (%s)", mode))
      expect_identical(class(e$parent), class(c0$parent), info = sprintf("parent class (%s)", mode))
      if (!is.null(c0$parent) && !is.null(e$parent)) {
        expect_identical(conditionMessage(e$parent), conditionMessage(c0$parent),
                         info = sprintf("parent message (%s)", mode))
      }
    } else {
      expect_false(inherits(gpu$value, "error"),
                   info = sprintf("GPU side (%s) errors: %s", mode,
                                  if (inherits(gpu$value, "error")) conditionMessage(gpu$value) else ""))
      if (inherits(gpu$value, "error")) next
      expect_identical(dplyr::group_vars(gpu$value), dplyr::group_vars(cpu$value),
                       info = sprintf("group vars (%s)", mode))
      expect_equal(dplyr::ungroup(tibble::as_tibble(gpu$value)),
                   dplyr::ungroup(tibble::as_tibble(cpu$value)),
                   info = sprintf("value (%s)", mode))
      expect_identical(lapply(gpu$value, class), lapply(cpu$value, class),
                       info = sprintf("column classes (%s)", mode))
    }
    expect_identical(p270_warning_text(gpu$warnings), p270_warning_text(cpu$warnings),
                     info = sprintf("warnings (%s)", mode))
  }
  invisible(cpu)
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
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!p270_rule("b"), default = "miss")),
            error = FALSE, native = TRUE)
  # a `key` of the caller must not be used
  key <- "c"
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!p270_rule("b"), default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!p270_rule("b"))),
            error = FALSE, native = TRUE)
})

test_that("case_match() with a spliced formula reads the helper's variables", {
  skip_if_no_gpu()
  df <- p270_df()
  p270_same(df, function(d) mutate(d, y = case_match(s, !!!p270_rule("b"), .default = "miss")),
            error = FALSE, native = TRUE)
  key <- "c"
  p270_same(df, function(d) mutate(d, y = case_match(s, !!!p270_rule("b"), .default = "miss")),
            error = FALSE, native = TRUE)
})

test_that("replace_values() with a spliced formula reads the helper's variables", {
  skip_if_no_gpu()
  df <- p270_df()
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!!p270_rule("b"))),
            error = FALSE, native = TRUE)
  key <- "c"
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!!p270_rule("b"))),
            error = FALSE, native = TRUE)
})

test_that("a single formula spliced with !! keeps its environment", {
  skip_if_no_gpu()
  df <- p270_df()
  key <- "a"
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!p270_rule1("b"), default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!p270_rule1("c"))),
            error = FALSE, native = TRUE)
})

test_that("both sides of a spliced formula read the helper's variables", {
  skip_if_no_gpu()
  df <- p270_df()
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!p270_both("b", "VAL"), default = "miss")),
            error = FALSE, native = TRUE)
  key <- "c"
  val <- "WRONG"
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!p270_both("b", "VAL"), default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = case_match(s, !!!p270_both("b", "VAL"), .default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!!p270_both("b", "VAL"))),
            error = FALSE, native = TRUE)
  # several formulas, from several helper calls
  p270_same(df, function(d) {
    mutate(d, y = recode_values(s, !!!p270_both("a", "one"), !!!p270_both("c", "three"), default = "-"))
  }, error = FALSE, native = TRUE)
})

test_that("a formula made in the global environment reads it, not the caller's", {
  skip_if_no_gpu()
  df <- p270_df()
  f_glob <- eval(quote(LETTERS[2] ~ "hit"), globalenv())
  expect_identical(rlang::f_env(f_glob), globalenv())
  # a LETTERS of the caller's must not be used: the formula's is base's
  LETTERS <- c("Z", "C")
  # `LETTERS[2]` is a call: dplyr evaluates it on the CPU
  p270_same(df, function(d) mutate(d, y = recode_values(u, !!f_glob, default = "miss")),
            error = FALSE)
  p270_same(df, function(d) mutate(d, y = replace_values(u, !!f_glob)),
            error = FALSE)
  # a bare symbol found from the global environment (base's LETTERS, a vector
  # of 26) and literal sides stay on the GPU
  f_sym <- eval(quote(LETTERS ~ "hit"), globalenv())
  p270_same(df, function(d) mutate(d, y = recode_values(u, !!f_sym, default = "miss")),
            error = FALSE, native = TRUE)
  f_lit <- eval(quote("B" ~ "hit"), globalenv())
  p270_same(df, function(d) mutate(d, y = replace_values(u, !!f_lit)),
            error = FALSE, native = TRUE)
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
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!nf, default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!nf)),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = case_match(s, !!nf, .default = "miss")),
            error = FALSE, native = TRUE)
})

test_that("a formula written in the call, or spliced unevaluated, still reads the caller", {
  skip_if_no_gpu()
  df <- p270_df()
  key <- "b"
  p270_same(df, function(d) mutate(d, y = recode_values(s, key ~ "hit", default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!quote(key ~ "hit"), default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!!rlang::exprs(key ~ "hit"))),
            error = FALSE, native = TRUE)
  # an unevaluated right-hand side that names a column reads the column
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!quote(key ~ u), default = "miss")),
            error = FALSE, native = TRUE)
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
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rhs_col("b"), default = "miss")),
            error = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!!rhs_col("b"))),
            error = TRUE)
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!lhs_col(), default = "miss")),
            error = TRUE)
  # the helper's own `s` wins over the column (a bare symbol bound in the
  # formula's environment: the GPU takes it as a constant)
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rhs_col_helper("b"), default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = case_match(s, !!!rhs_col_helper("b"), .default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!!rhs_col_helper("b"))),
            error = FALSE, native = TRUE)
})

test_that("spliced formulas in grouped mutate(), .by and filter()", {
  skip_if_no_gpu()
  df <- p270_df()
  key <- "c"
  p270_same(df, function(d) {
    d |> group_by(g) |> mutate(y = recode_values(s, !!!p270_rule("b"), default = "miss"))
  }, error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!!p270_rule("b")), .by = g),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) filter(d, recode_values(s, !!!p270_rule("b"), default = "miss") == "hit"),
            error = FALSE, native = TRUE)
})

test_that("case_when() with a spliced formula gives dplyr's error or result", {
  skip_if_no_gpu()
  df <- p270_df()
  above <- function(k) list(n > k ~ "hi")
  # the condition names a column, which the helper's environment lacks
  p270_same(df, function(d) mutate(d, y = case_when(!!!above(2), .default = "lo")), error = TRUE)
  k <- 0
  p270_same(df, function(d) mutate(d, y = case_when(!!!above(2), .default = "lo")), error = TRUE)
  p270_same(df, function(d) mutate(d, y = case_when(!!above(2)[[1]], .default = "lo")), error = TRUE)
  # a column-free condition from the helper: dplyr's result
  const_cond <- function(k) list(k > 1 ~ "hi")
  p270_same(df, function(d) mutate(d, y = case_when(!!!const_cond(2), .default = "lo")), error = FALSE)
  p270_same(df, function(d) mutate(d, y = case_when(!!!const_cond(0), .default = "lo")), error = FALSE)
  p270_same(df, function(d) mutate(d, y = case_when(!!!const_cond(2))), error = FALSE)
  # a formula written in the call is unchanged (and stays on the GPU)
  p270_same(df, function(d) mutate(d, y = case_when(n > k ~ "hi", .default = "lo")),
            error = FALSE, native = TRUE)
})

test_that("replace_when() with a spliced formula gives dplyr's error or result", {
  skip_if_no_gpu()
  df <- p270_df()
  above <- function(k) list(n > k ~ 0L)
  p270_same(df, function(d) mutate(d, y = replace_when(n, !!!above(2))), error = TRUE)
  k <- 0
  p270_same(df, function(d) mutate(d, y = replace_when(n, !!!above(2))), error = TRUE)
  # a column-free condition from the helper has size 1, which replace_when()
  # rejects ("`..1 (left)` must have size 3, not size 1.")
  const_cond <- function(k) list(k > 1 ~ 0L)
  p270_same(df, function(d) mutate(d, y = replace_when(n, !!!const_cond(2))), error = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_when(n, !!!const_cond(0))), error = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_when(n, n > k ~ 0L)),
            error = FALSE, native = TRUE)
})

test_that("a spliced formula naming a variable only the caller has is dplyr's error", {
  skip_if_no_gpu()
  df <- p270_df()
  rule_free <- p270_rule_free
  rule_free_rhs <- p270_rule_free_rhs
  # dplyr evaluates the sides in the helpers' environments (made at the top of
  # this file), which have no `zz`
  zz <- "b"
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_free(), default = "miss")), error = TRUE)
  p270_same(df, function(d) mutate(d, y = case_match(s, !!!rule_free(), .default = "miss")), error = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!!rule_free())), error = TRUE)
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_free_rhs("b"), default = "miss")),
            error = TRUE)
})

test_that("a spliced formula reading a column through .data is dplyr's", {
  skip_if_no_gpu()
  df <- p270_df()
  data_rhs <- function(key) list(key ~ .data$u)
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!data_rhs("b"), default = "miss")),
            error = TRUE)
})

test_that("a spliced formula keeps its environment inside across(), if_any() and beside cur_group_id()", {
  skip_if_no_gpu()
  df <- p270_df()
  df$v <- c("b", "b", "a")
  key <- "c"
  p270_same(df, function(d) {
    mutate(d, across(c(s, v), ~ recode_values(.x, !!!p270_rule("b"), default = "miss")))
  }, error = FALSE, native = TRUE)
  p270_same(df, function(d) {
    mutate(d, across(c(s, v), function(col) replace_values(col, !!!p270_rule("b"))))
  }, error = FALSE, native = TRUE)
  p270_same(df, function(d) {
    filter(d, if_any(c(s, v), ~ recode_values(.x, !!!p270_rule("b"), default = "miss") == "hit"))
  }, error = FALSE, native = TRUE)
  p270_same(df, function(d) {
    mutate(d, id = cur_group_id(), y = recode_values(s, !!!p270_rule("b"), default = "miss"))
  }, error = FALSE, native = TRUE)
  p270_same(df, function(d) {
    d |> group_by(g) |> mutate(id = cur_group_id(), y = replace_values(s, !!!p270_rule("b")))
  }, error = FALSE, native = TRUE)
  p270_same(df, function(d) {
    d |> group_by(g) |> filter(cur_group_id() == 1L, recode_values(s, !!!p270_rule("b"), default = "miss") == "hit")
  }, error = FALSE)
  # case_when(): the helper's condition names a column, dplyr's error
  above <- function(k) list(n > k ~ "hi")
  k <- 0
  p270_same(df, function(d) mutate(d, id = cur_group_id(), y = case_when(!!!above(2), .default = "lo")),
            error = TRUE)
  p270_same(df, function(d) mutate(d, across(s, ~ case_when(!!!above(2), .default = .x))), error = TRUE)
  # a clause written in the lambda still sees `.x` and the columns
  p270_same(df, function(d) mutate(d, across(c(s, v), ~ recode_values(.x, "b" ~ u, default = .x))),
            error = FALSE, native = TRUE)
})

test_that("spliced formulas in summarise(across()), transmute(across()) and if_all()", {
  skip_if_no_gpu()
  df <- p270_df()
  df$v <- c("b", "b", "a")
  key <- "c"
  p270_same(df, function(d) {
    summarise(d, across(c(s, v), ~ sum(recode_values(.x, !!!p270_rule("b"), default = "miss") == "hit")))
  }, error = FALSE)
  p270_same(df, function(d) {
    transmute(d, across(c(s, v), ~ recode_values(.x, !!!p270_rule("b"), default = "miss")))
  }, error = FALSE)
  p270_same(df, function(d) {
    filter(d, if_all(c(s, v), ~ recode_values(.x, !!!p270_rule("b"), default = "miss") == "hit"))
  }, error = FALSE)
})

test_that("a quosure injected into an across()/if_any() lambda keeps dplyr's meaning", {
  skip_if_no_gpu()
  df <- data.frame(x = c(10, 20, 30), a = c(1, 2, 3), b = c(4, 5, 6))
  # `{{ k }}` is the column `x`, which the lambda's own `x` must not replace
  scale_by <- function(d, k) mutate(d, across(c(a, b), function(x) x * {{ k }}))
  below <- function(d, k) filter(d, if_any(c(a, b), function(x) x < {{ k }}))
  scale_by_v <- function(d, k) mutate(d, across(c(a, b), function(v) v * {{ k }}))
  p270_same(df, function(d) scale_by(d, x), error = FALSE)
  p270_same(df, function(d) below(d, x), error = FALSE)
  p270_same(df, function(d) scale_by_v(d, x), error = FALSE)
  # a quosure that names `.x` is evaluated in its own environment: dplyr's error
  q <- rlang::quo(.x * 2)
  p270_same(df, function(d) mutate(d, across(c(a, b), ~ !!q + 1)), error = TRUE)
  # a quosure that names no lambda argument
  k2 <- rlang::quo(x)
  p270_same(df, function(d) mutate(d, across(c(a, b), ~ .x * !!k2)), error = FALSE)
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
  p270_same(df, function(d) mutate(d, across(c(a, b), f_val)), error = TRUE)
  p270_same(df, function(d) mutate(d, across(c(a, b), g_val)), error = TRUE)
  p270_same(df, function(d) mutate_at(d, vars(a, b), f_val), error = TRUE)
  p270_same(df, function(d) filter(d, if_any(c(a, b), p_val)), error = TRUE)
  p270_same(df, function(d) filter_at(d, vars(a, b), h_val), error = TRUE)
  # a scoped verb's lambda whose quosure names `.x`
  p270_same(df, function(d) mutate_at(d, vars(a, b), ~ .x * !!rlang::quo(.x)), error = TRUE)
  # the same body written in the call: dplyr evaluates the quosure
  p270_same(df, function(d) mutate(d, across(c(a, b), function(v) v * !!rlang::quo(k))), error = FALSE)
})

# ---------------------------------------------------------------------------
# Attempt 2: the shape a spliced formula needs to stay on the GPU. Each side
# is a literal constant or a bare symbol bound, from the formula's own
# environment up, to an atomic vector. Everything else is dplyr's.
# ---------------------------------------------------------------------------

test_that("a function called in a spliced formula's side is dplyr's", {
  skip_if_no_gpu()
  df <- p270_df()
  # the helper's own toupper() shadows base's: dplyr calls the helper's
  rule_fn <- function() {
    toupper <- function(x) "zzz"
    list("b" ~ toupper("hit"))
  }
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_fn(), default = "miss")),
            error = FALSE)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!!rule_fn())), error = FALSE)
  # a formula whose environment can't see toupper() at all: dplyr's error
  e5 <- new.env(parent = emptyenv())
  e5$key <- "b"
  e5$val <- "new"
  nf5 <- rlang::new_formula(quote(key), quote(toupper(val)), env = e5)
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!nf5, default = "miss")), error = TRUE)
  p270_same(df, function(d) mutate(d, y = case_match(s, !!nf5, .default = "miss")), error = TRUE)
  # a namespaced call
  rule_ns <- function() list("b" ~ base::toupper("hit"))
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_ns(), default = "miss")),
            error = FALSE)
  # c() of literals and a negative literal are calls too: dplyr's result
  rule_c <- function() list(c("a", "b") ~ "hit")
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_c(), default = "miss")),
            error = FALSE)
  rule_neg <- function() list("b" ~ -1)
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_neg(), default = 0)),
            error = FALSE)
  rule_neg_lhs <- function() list(-2L ~ 0L)
  p270_same(df, function(d) mutate(d, y = replace_values(n, !!!rule_neg_lhs())), error = FALSE)
})

test_that("the .env pronoun in a spliced formula's side is dplyr's error", {
  skip_if_no_gpu()
  df <- p270_df()
  rule_env <- function(k) list(.env$k ~ "hit")
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_env("b"), default = "miss")),
            error = TRUE)
  rule_env_rhs <- function(k) list("b" ~ .env$k)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!!rule_env_rhs("B"))), error = TRUE)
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
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_list(), default = "miss")),
            error = TRUE)
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_fun(), default = "miss")),
            error = TRUE)
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_null(), default = "miss")),
            error = TRUE)
})

test_that("literal sides and symbols bound to vectors stay on the GPU", {
  skip_if_no_gpu()
  df <- p270_df()
  key <- "a"
  # a formula whose environment is the empty one, with literal sides
  ee <- rlang::new_formula("b", "hit", env = emptyenv())
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!ee, default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_values(s, !!ee)), error = FALSE, native = TRUE)
  # a symbol bound to a vector of several values on the left
  rule_vec <- function() {
    k <- c("a", "b")
    list(k ~ "hit")
  }
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_vec(), default = "miss")),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = case_match(s, !!!rule_vec(), .default = "miss")),
            error = FALSE, native = TRUE)
  # numbers: an integer `x`, values of the helper
  rule_num <- function(k, v) list(k ~ v)
  p270_same(df, function(d) mutate(d, y = replace_values(n, !!!rule_num(2L, 0L))),
            error = FALSE, native = TRUE)
  p270_same(df, function(d) mutate(d, y = recode_values(n, !!!rule_num(3L, 10), default = 0)),
            error = FALSE, native = TRUE)
})

test_that("values from a spliced formula are cast as constants written in the call", {
  skip_if_no_gpu()
  df <- p270_df()
  rule_num <- function(k, v) list(k ~ v)
  # vctrs casts 5 into an integer `x` without loss: GPU
  p270_same(df, function(d) mutate(d, y = replace_values(n, !!!rule_num(2L, 5))),
            error = FALSE, native = TRUE)
  # 1.5 into an integer `x` is lossy: dplyr's error, on either side
  p270_same(df, function(d) mutate(d, y = replace_values(n, !!!rule_num(2L, 1.5))), error = TRUE)
  p270_same(df, function(d) mutate(d, y = replace_values(n, !!!rule_num(1.5, 0L))), error = TRUE)
})

test_that("a right-hand side that is a whole column of values is dplyr's", {
  skip_if_no_gpu()
  df <- p270_df()
  rule_rhs3 <- function() {
    v <- c("x", "y", "z")
    list("b" ~ v)
  }
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_rhs3(), default = "miss")),
            error = FALSE)
})

test_that(".x inside a spliced formula in an across()/if_any() lambda gives dplyr's result", {
  skip_if_no_gpu()
  df <- p270_df()
  df$v <- c("b", "b", "a")
  # dplyr replaces `.x` inside the formula by the column's name, then
  # evaluates it in the helper's environment
  hx <- function() list(.x ~ "hit")
  p270_same(df, function(d) mutate(d, across(c(s, v), ~ recode_values(.x, !!!hx(), default = "miss"))),
            error = TRUE)
  hx2 <- function() {
    s <- "b"
    v <- "a"
    list(.x ~ "hit")
  }
  p270_same(df, function(d) filter(d, if_any(c(s, v), ~ recode_values(.x, !!!hx2(), default = "miss") == "hit")),
            error = FALSE)
  p270_same(df, function(d) mutate(d, across(c(s, v), ~ recode_values(.x, !!!hx2(), default = "miss"))),
            error = FALSE)
})

test_that("spliced formulas in summarise() and on a rowwise table", {
  skip_if_no_gpu()
  df <- p270_df()
  key <- "c"
  p270_same(df, function(d) {
    d |> group_by(g) |> summarise(y = sum(recode_values(s, !!!p270_rule("b"), default = "miss") == "hit"))
  }, error = FALSE)
  p270_same(df, function(d) {
    d |> dplyr::rowwise() |> mutate(y = recode_values(s, !!!p270_rule("b"), default = "miss"))
  }, error = FALSE)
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
  p270_same(df2, function(d) mutate(d, y = if_any(x, ~ recode_values(.x, !!!rule_for("c"), default = "miss") == "hit")),
            error = FALSE)
  df <- data.frame(s = c("a", "b", "c"), v = c("b", "b", "a"))
  hx2 <- function() {
    s <- "b"
    v <- "a"
    list(.x ~ "hit")
  }
  p270_same(df, function(d) mutate(d, y = if_any(c(s, v), ~ recode_values(.x, !!!hx2(), default = "miss") == "hit")),
            error = TRUE)
  p270_same(df, function(d) transmute(d, y = if_all(c(s, v), ~ recode_values(.x, !!!hx2(), default = "miss") == "hit")),
            error = TRUE)
  hcol <- function() {
    s <- "b"
    v <- "b"
    list(col ~ "hit")
  }
  p270_same(df, function(d) {
    transmute(d, y = if_all(c(s, v), function(col) recode_values(col, !!!hcol(), default = "miss") == "hit"))
  }, error = TRUE)
  # cur_column() inside a spliced formula: dplyr evaluates it in the helper's
  # environment, which (in this file) can't find dplyr's cur_column()
  rule_cc <- function() list(cur_column() ~ "hit")
  p270_same(df, function(d) mutate(d, across(c(s, v), ~ recode_values(.x, !!!rule_cc(), default = "miss"))),
            error = TRUE)
})

test_that("inlined vectors, factors and dates from a spliced formula give dplyr's result", {
  skip_if_no_gpu()
  df <- p270_df()
  # a vector inlined as the left-hand side (not a call, not a symbol)
  nf_vec <- rlang::new_formula(c("a", "b"), "hit", env = emptyenv())
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!nf_vec, default = "miss")),
            error = FALSE, native = TRUE)
  # a factor and a Date from a helper's variables
  rule_fac <- function() {
    k <- factor("b")
    list(k ~ "hit")
  }
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_fac(), default = "miss")), error = FALSE)
  rule_date <- function() {
    k <- as.Date("2020-01-01")
    list("b" ~ k)
  }
  p270_same(df, function(d) mutate(d, y = recode_values(s, !!!rule_date(), default = "miss")), error = TRUE)
  dd <- data.frame(d = as.Date(c("2020-01-01", "2020-01-02")))
  rule_d2 <- function() {
    k <- as.Date("2020-01-02")
    v <- as.Date("1999-12-31")
    list(k ~ v)
  }
  p270_same(dd, function(d) mutate(d, y = replace_values(d, !!!rule_d2())), error = FALSE)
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
  p270_same(df, function(d) mutate(d, across(c(s, v), ~ recode_values("v", !!!h(), default = "miss"))),
            error = FALSE)
  p270_same(df, function(d) transmute(d, across(c(s, v), ~ recode_values("v", !!!h(), default = "miss"))),
            error = FALSE)
  p270_same(df, function(d) filter(d, if_all(c(s, v), ~ recode_values("v", !!!h(), default = "miss") == "hit")),
            error = FALSE)
  p270_same(df, function(d) mutate(d, y = if_all(c(s, v), ~ recode_values("v", !!!h(), default = "miss") == "hit")),
            error = FALSE)
  hcw <- function() {
    cur_column <- function() "v"
    list(cur_column() == "v" ~ "hit")
  }
  p270_same(df, function(d) mutate(d, across(c(s, v), ~ case_when(!!!hcw(), .default = "miss"))),
            error = FALSE)
  # an environment where cur_column() can't be found: dplyr's error
  f <- rlang::new_formula(quote(cur_column()), "hit", env = emptyenv())
  p270_same(df, function(d) mutate(d, across(c(s, v), ~ recode_values("s", !!f, default = "miss"))),
            error = TRUE)
  rule_cc <- function() list(cur_column() ~ "hit")
  p270_same(df, function(d) mutate(d, across(c(s, v), ~ recode_values("s", !!!rule_cc(), default = "miss"))),
            error = TRUE)
})

test_that("a placeholder inside a spliced formula in a computed if_any() of group_by() and arrange()", {
  skip_if_no_gpu()
  x <- c("b", "a", "c")
  df2 <- data.frame(x = x, n = c(2, 1, 3))
  rule_for <- function(.x) list(.x ~ "hit")
  p270_same(df2, function(d) {
    group_by(d, y = if_any(x, ~ recode_values(.x, !!!rule_for("c"), default = "miss") == "hit"))
  }, error = FALSE)
  p270_same(df2, function(d) {
    dplyr::arrange(d, if_any(x, ~ recode_values(.x, !!!rule_for("c"), default = "miss") == "hit"), n)
  }, error = FALSE)
})

test_that("cur_group_id() inside a spliced formula gives dplyr's result", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2, 3), n = c(1L, 2L, 2L, 3L))
  hd <- function() list(cur_group_id() ~ "hit")
  hg <- function() {
    cur_group_id <- function() 2L
    list(cur_group_id() ~ "hit")
  }
  p270_same(df, function(d) {
    mutate(group_by(d, g), y = recode_values(n, !!!hd(), default = "miss"),
           z = recode_values(n, !!!hg(), default = "miss"))
  }, error = FALSE)
  # nothing in the dot reads a column
  p270_same(df, function(d) {
    mutate(group_by(d, g), y = recode_values(2L, !!!hd(), default = "miss"),
           z = recode_values(2L, !!!hg(), default = "miss"))
  }, error = FALSE)
  p270_same(df, function(d) filter(group_by(d, g), recode_values(2L, !!!hg(), default = "miss") == "hit"),
            error = FALSE)
  p270_same(df, function(d) mutate(group_by(d, g), across(n, ~ recode_values(2L, !!!hg(), default = "miss"))),
            error = FALSE)
})
