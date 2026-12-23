# The shortcuts in the per-call screens, each against the general path it stands
# in for (the way test-perf-F68b-fastpaths.R does it).

f110_text <- function(e) paste(deparse(e), collapse = "")

test_that("the checked-integer flag of a record is worked out on demand, once", {
  sch <- list(names = c("a", "b", "x"), types = c("INT32", "INT32", "FLOAT64"))
  q <- function(e) ir_parse_quo(rlang::new_quosure(e, globalenv()), sch)
  p_int <- make_predicate(q(quote(a + b > 3L)), sch)
  p_dbl <- make_predicate(q(quote(a + x > 3)), sch)
  m_int <- make_mutate_expr("z", q(quote(a * b)), sch)
  m_dbl <- make_mutate_expr("z", q(quote(x * 2 + a)), sch)
  expect_true(record_checked_int(p_int))
  expect_false(record_checked_int(p_dbl))
  expect_true(record_checked_int(m_int))
  expect_false(record_checked_int(m_dbl))
  # asked again: the same answer, from the cell
  expect_true(record_checked_int(p_int))
  expect_false(record_checked_int(m_dbl))
  expect_true(is.environment(.subset2(m_int, "checked_int")))
  # a record carrying a plain logical (built by hand) still reads
  expect_true(record_checked_int(list(checked_int = TRUE)))
  expect_false(record_checked_int(list(checked_int = FALSE)))
  expect_false(record_checked_int(list()))
})

test_that("only record_checked_int() reads a record's checked_int flag", {
  root <- file.path(test_path("..", ".."), "R")
  skip_if_not(dir.exists(root))
  for (f in list.files(root, pattern = "[.]R$", full.names = TRUE)) {
    lines <- readLines(f, warn = FALSE)
    lines <- lines[!grepl("^\\s*#", lines)]
    hit <- grep("[$]checked_int|\"checked_int\"", lines, value = TRUE)
    if (basename(f) == "ast.R") {
      # the constructors and the accessor
      hit <- hit[!grepl("checked_int = new_checked_int_cell|\\.subset2\\(record, \"checked_int\"\\)", hit)]
    }
    expect_length(hit, 0L)
  }
})

# The filter may not move below the checked mutate.
test_that("a lazy plan warns once about an overflow in a row the filter drops", {
  skip_if_no_gpu()
  d <- data.frame(a = 1:4, b = c(1L, 1L, 2147483647L, 3L), keep = c(TRUE, TRUE, FALSE, TRUE))
  for (x in list(tbl_gpu(d, lazy = TRUE), d)) {
    warned <- value_and_warnings(
      collect(dplyr::filter(dplyr::mutate(x, y = a + b), keep))
    )$warnings
    expect_equal(sum(grepl("integer overflow", warned)), 1L, info = class(x)[[1]])
  }
})

# --- impure_const_call_text(): ir_impure_none() against the walk alone ----------

test_that("ir_impure_none() never hides a call the walk reports", {
  env <- new.env()
  env$bump <- function() 1
  env$vec <- c(1, 2)
  cols <- c("x", "y", "g")
  schema <- list(names = cols, types = c("FLOAT64", "FLOAT64", "INT32"))
  exprs <- list(
    quote(mean(x)), quote(x > 0.5), quote(x * 2 + y), quote(sum(x, na.rm = TRUE)),
    quote(x + runif(1)), quote(x + bump()), quote(bump()), quote(bump() + 1),
    quote(abs(1) + x), quote(sqrt(x) + abs(-1)), quote(f(x) + g()), quote(mean(x) + bump()),
    quote(if_else(x > 1, bump(), 1)), quote(x[, 1]), quote(x[1]), quote(.data$x + bump()),
    quote(.data$x > 1), quote(.env$vec[1] + x), quote(dplyr::lag(x)), quote(x + stats::runif(1)),
    quote(~ x + bump()), quote(function(v) bump()), quote(ifelse(x > 1, x, bump())),
    quote(across(c(x, y), mean)), quote(across(c(x, y), ~ .x + bump())),
    quote(across(c(x, y), function(v) v + bump())), quote(across(c(x, y), list(a = mean, b = bump))),
    quote(if_any(c(x, y), ~ .x > bump())), quote(pick(x, y)), quote(rowSums(pick(x, y))),
    quote(n()), quote(n() + x), quote(cur_group_id() + x), quote(x), quote(1), quote("a"),
    quote(case_when(x > 1 ~ bump(), TRUE ~ 0)), quote(case_when(x > 1 ~ 1, TRUE ~ 0)),
    quote((x + 1) * (y - bump())), quote(-x), quote(!is.na(x)), quote(x %in% c(1, 2)),
    quote(x %in% vec), quote(paste0(g, "a")), quote(nchar(letters[1])),
    quote(mean(x) / n()), quote(x + (function() 1)()), quote(`my fn`(x))
  )
  strip <- function(r) if (is.null(r)) NULL else list(unclass(r), attr(r, "expr"))
  # `dots` scored with the gate off, after checking that the gate changes nothing
  without_gate <- function(dots, schema, ..., info = NULL) {
    with_gate <- strip(impure_const_call_text(dots, schema, ...))
    testthat::local_mocked_bindings(ir_impure_none = function(expr, cols) FALSE)
    without <- strip(impure_const_call_text(dots, schema, ...))
    expect_identical(with_gate, without, info = info)
    without
  }
  # a column named like a lambda formal, with a shadowed `list`: the walk scores
  # `.x` inside the lambda as a formal, so the gate must not skip the dot
  env$list <- function(...) base::list(...)
  schema_x <- list(names = c("g", "a", ".x"), types = c("INT32", "FLOAT64", "FLOAT64"))
  dots_x <- list(rlang::new_quosure(quote(across(a, list(m = ~ mean(.x)))), env))
  expect_false(is.null(without_gate(dots_x, schema_x)))
  expect_false(ir_impure_none(quote(across(a, list(m = ~ mean(.x)))), schema_x$names))
  expect_false(ir_impure_none(quote(across(a, function(.x) mean(.x))), schema_x$names))
  rm("list", envir = env)
  for (e in exprs) {
    dots <- list(rlang::new_quosure(e, env))
    for (nm in list(NULL, "out")) {
      names(dots) <- nm
      for (grouped in c(TRUE, FALSE)) {
        without_gate(dots, schema, grouped = grouped, info = f110_text(e))
      }
    }
  }
  # the gate itself: TRUE only for calls that read a column all the way down
  for (e in list(quote(mean(x)), quote(x * 2 + y), quote(x > 0.5), quote(x[, 1]))) {
    expect_true(ir_impure_none(e, cols), info = f110_text(e))
  }
  for (e in list(quote(x + bump()), quote(bump()), quote(x), quote(f(1)), quote(.data$x),
                 quote(x$y + x), quote((function() 1)() + x))) {
    expect_false(ir_impure_none(e, cols), info = f110_text(e))
  }
})

# --- filter(): the top_n screens and the column-free test -----------------------

test_that("top_n_rank_any() is FALSE only for dots the top_n screens leave alone", {
  skip_if_no_binding()
  env <- globalenv()
  q <- function(e) rlang::new_quosure(e, env)
  dot_sets <- list(
    list(q(quote(x > 1))), list(q(quote(top_n_rank(2, x)))),
    list(q(quote(x > 1)), q(quote(top_n_rank(2, x)))),
    list(q(quote(dplyr:::top_n_rank(2, x)))), list(q(quote(dplyr::top_n_rank(2, x)))),
    list(q(quote(x))), list(q(1)), list(q(TRUE)), list(),
    list(q(quote(top_n_rank))), list(q(quote((top_n_rank)(2, x)))),
    list(q(quote(f(x)(2))))
  )
  .data <- tbl_gpu(data.frame(x = 1:3, y = 3:1), lazy = TRUE)
  for (dots in dot_sets) {
    screens <- function() {
      list(top_n_rank_decline(dots, .data), rewrite_top_n_rank_dots(dots, .data))
    }
    gated <- screens()
    open <- testthat::with_mocked_bindings(screens(), top_n_rank_any = function(dots) TRUE)
    expect_identical(gated, open)
    if (!top_n_rank_any(dots)) {
      expect_null(open[[1]])
      expect_identical(open[[2]], dots)
    }
  }
})

test_that("quo_reads_column_fast() only answers TRUE when expr_has_column_ref() does", {
  env <- globalenv()
  schema <- list(names = c("x", "y", "g"), types = c("FLOAT64", "FLOAT64", "INT32"))
  exprs <- list(
    quote(x > 1), quote(f(x)), quote(1 + z), quote(z), quote(x), quote(.data$x), quote(.env$x + 1),
    quote(function(v) x), quote(~ x), quote(sum(x[1:3])), quote(x$y), quote(g + y),
    quote(mean(c(x, y))), quote(rlang::.data$x), quote(sin(pi)),
    quote(x(1)), quote(`x`(1)), quote(if (a) b else x), quote(NULL), 1, "x"
  )
  for (e in exprs) {
    quo <- rlang::new_quosure(e, env)
    fast <- quo_reads_column_fast(quo, schema)
    full <- expr_has_column_ref(e, schema)
    if (fast) expect_true(full, info = f110_text(e))
    # the verbs' tests that use it give the same answer with it mocked off
    answers <- function() {
      list(filter_dot_is_column_free(quo, schema), mutate_constant_value(quo, schema))
    }
    got <- answers()
    off <- testthat::with_mocked_bindings(answers(),
                                          quo_reads_column_fast = function(quo, schema) FALSE)
    expect_identical(got, off, info = f110_text(e))
  }
  expect_false(quo_reads_column_fast(quote(x > 1), schema))
})

test_that("quo_is_null_fast() is rlang::quo_is_null() on the verbs' quosures", {
  env <- globalenv()
  cases <- list(rlang::quo(NULL), rlang::quo(x), rlang::quo(), rlang::new_quosure(NULL, env),
                null_quo, rlang::quo(c(a, b)), rlang::quo(g), rlang::quo(!!NULL))
  for (qq in cases) {
    expect_identical(quo_is_null_fast(qq), rlang::quo_is_null(qq))
  }
})

# --- ir_parse_quo(): the factor_labels screen needs a DICTIONARY32 column -------

test_that("no factor_labels node is built without a DICTIONARY32 column", {
  schema <- list(names = c("a", "x", "s"), types = c("INT32", "FLOAT64", "STRING"))
  for (e in list(quote(as.character(a)), quote(as.character(s) == "b"), quote(as.integer(a)),
                 quote(as.numeric(x)), quote(s == "\xe9"), quote(paste0(s, "a")))) {
    ir <- tryCatch(ir_parse_quo(rlang::new_quosure(e, globalenv()), schema), error = function(err) NULL)
    if (!is.null(ir)) {
      expect_false(ir_has_factor_labels(ir), info = f110_text(e))
    }
  }
  # with one, the screen still runs (a non-UTF-8 literal against decoded labels)
  fschema <- list(names = c("f"), types = c("DICTIONARY32"),
                  factor_levels = list(f = c("a", "b")))
  ir <- ir_parse_quo(rlang::new_quosure(quote(as.character(f)), globalenv()), fschema)
  expect_true(ir_has_factor_labels(ir))
})

# --- the dots screens (R/colwise.R, R/across.R) ---------------------------------

test_that("colwise_dot_has_fn_head() is colwise_has_fn_head() of the dot's expression", {
  env <- globalenv()
  fn_call <- as.call(list(function(v) v, quote(x)))
  nested <- as.call(list(as.name("+"), quote(y), fn_call))
  inner_quo <- rlang::new_quosure(fn_call, env)
  exprs <- list(
    quote(x), quote(x > 1), quote(mean(x)), 1, "a", NULL, quote(x[, 1]), quote(f(g(h(x)))),
    fn_call, nested, quote(`(`(x)), as.call(list(as.name("+"), inner_quo, 1)),
    as.call(list(as.name("+"), rlang::new_quosure(quote(x), env), 1)),
    as.call(list(mean, quote(x))), quote(across(c(x, y), mean)), quote(~ x)
  )
  for (e in exprs) {
    quo <- rlang::new_quosure(e, env)
    expect_identical(colwise_dot_has_fn_head(quo), colwise_has_fn_head(rlang::quo_get_expr(quo)),
                     info = f110_text(e))
  }
  expect_false(colwise_dot_has_fn_head(rlang::quo()))
})

test_that("dots_mention() and expand_plain_dots() keep their results", {
  env <- globalenv()
  q <- function(e) rlang::new_quosure(e, env)
  sets <- list(
    list(), list(q(quote(x > 1))), list(a = q(quote(x + y)), b = q(quote(across(c(x, y), mean)))),
    list(q(quote(x)), q(quote(pick(x)))), list(q(1)), list(q(NULL)), list(q(quote(cur_group_id() + x)))
  )
  ref_expand <- function(dots) {
    n <- length(dots)
    in_names <- names(dots)
    out_quos <- vector("list", n)
    out_names <- character(n)
    for (i in seq_len(n)) {
      out_quos[[i]] <- dots[[i]]
      nm <- in_names[i]
      out_names[[i]] <- if (!is.null(nm) && !is.na(nm) && nzchar(nm)) nm else ""
    }
    names(out_quos) <- out_names
    attr(out_quos, "needs_fallback") <- FALSE
    attr(out_quos, "staged_temps") <- character()
    attr(out_quos, "provenance") <- list(origin = seq_len(n), kind = rep("dot", n))
    out_quos
  }
  ref_mention <- function(dots, fns) {
    for (i in seq_along(dots)) {
      if (any(fns %in% all.names(rlang::quo_get_expr(dots[[i]])))) return(TRUE)
    }
    FALSE
  }
  for (dots in sets) {
    expect_identical(expand_plain_dots(dots), ref_expand(dots))
    expect_identical(dots_mention(dots, dots_screen_fns), ref_mention(dots, dots_screen_fns))
    qs <- rlang::as_quosures(unname(dots), env = env)
    expect_identical(dots_are_plain(qs), !ref_mention(qs, dots_screen_fns))
  }
})

test_that("ir_cols() of a call keeps its names and order", {
  sch <- list(names = c("a", "b", "x"), types = c("INT32", "INT32", "FLOAT64"))
  q <- function(e) ir_parse_quo(rlang::new_quosure(e, globalenv()), sch)
  expect_identical(ir_cols(q(quote(a + b))), c("a", "b"))
  expect_identical(ir_cols(q(quote(a + b * a))), c("a", "b"))
  expect_identical(ir_cols(q(quote(a + a))), "a")
  expect_identical(ir_cols(q(quote(a))), "a")
  expect_identical(ir_cols(q(quote(x > 1))), "x")
  expect_identical(ir_cols(q(quote(sqrt(x)))), "x")
})
