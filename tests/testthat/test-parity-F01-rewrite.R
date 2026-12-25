# The conformance harness's source rewriter, which decides which constructor calls
# are uploaded, the class() mask, and the crediting of error snapshots
# (tools/conformance-lib.R).

f01x_lib <- function() repo_tool_lib("conformance-lib.R")

f01x_rewrite <- function(code) f01x_lib()$conformance_rewrite_source(code)

f01x_wrapped <- function(code) {
  out <- f01x_rewrite(code)
  lengths(regmatches(out, gregexpr("cuplyr.conformance.upload", out, fixed = TRUE)))
}

test_that("F01 rewrite: statement-level assignments and verb table arguments are wrapped", {
  expect_equal(f01x_wrapped("df <- tibble(x = 1)"), 1L)
  expect_equal(f01x_wrapped("test_that('a', { df <- data.frame(x = 1); y <- 2 })"), 1L)
  expect_equal(f01x_wrapped("a <- b <- tibble(x = 1)"), 1L)
  expect_equal(f01x_wrapped("filter(tibble(x = 1), x > 0)"), 1L)
  expect_equal(f01x_wrapped("dplyr::filter(.data = tibble(x = 1), x > 0)"), 1L)
  expect_equal(f01x_wrapped("tibble(x = 1) |> filter(x > 0)"), 1L)
  expect_equal(f01x_wrapped("tibble(x = 1) %>% filter(x > 0)"), 1L)
  expect_equal(f01x_wrapped("left_join(tibble(k = 1), tibble(k = 1), by = 'k')"), 2L)
  expect_equal(f01x_wrapped("tibble(k = 1) %>% left_join(tibble(k = 1), by = 'k')"), 2L)
  expect_equal(f01x_wrapped("bind_rows(tibble(x = 1), tibble(x = 2), .id = 'i')"), 2L)
  expect_equal(f01x_wrapped("expect_equal(arrange(tibble(x = 2:1), x), tibble(x = 1:2))"), 1L)
})

test_that("F01 rewrite: other constructor calls stay plain", {
  expect_equal(f01x_wrapped("make <- function() tibble(x = 1)"), 0L)
  expect_equal(f01x_wrapped("lapply(1:2, \\(i) data.frame(i = i))"), 0L)
  expect_equal(f01x_wrapped("df <- tibble(z = data.frame(a = 1))"), 1L)
  expect_equal(f01x_wrapped("mutate(df, data.frame(z = x))"), 0L)
  expect_equal(f01x_wrapped("df %>% mutate(data.frame(z = x))"), 0L)
  expect_equal(f01x_wrapped("mutate(df, y = { z <- tibble(a = 1); z })"), 0L)
  expect_equal(f01x_wrapped("helper(data.frame(x = 1))"), 0L)
  expect_equal(f01x_wrapped("x$y <- tibble(a = 1)"), 0L)
  expect_equal(f01x_wrapped("df <- tibble::tibble(x = 1)"), 0L)
  expect_equal(f01x_wrapped("q <- quote(tibble(x = 1))"), 0L)
  expect_equal(f01x_wrapped("expect_equal(out, tibble(x = 1))"), 0L)
  expect_equal(f01x_wrapped("df %>% mutate(y = 1) %>% helper(tibble(a = 1))"), 0L)
})

test_that("F01 rewrite: the wrapped code is the original code plus the upload calls", {
  code <- c(
    "test_that('x', {",
    "  df <- tibble(x = c(1, NA), y = 'a')  # comment",
    "  expect_equal(filter(df, !is.na(x))$y, 'a')",
    "  f <- function(a = 1L, ...) if (a > 0) a else -a",
    "})"
  )
  out <- f01x_rewrite(code)
  unwrap <- function(e) {
    if (!is.call(e)) {
      return(e)
    }
    if (is.call(e[[1]]) && identical(deparse(e[[1]]), "(base::getOption(\"cuplyr.conformance.upload\"))")) {
      return(unwrap(e[[2]]))
    }
    for (i in seq_along(e)) {
      if (!identical(e[[i]], quote(expr = )) && is.call(e[[i]])) e[[i]] <- unwrap(e[[i]])
    }
    e
  }
  expect_match(out, "cuplyr.conformance.upload", fixed = TRUE)
  expect_identical(
    unwrap(parse(text = out, keep.source = FALSE)[[1]]),
    parse(text = code, keep.source = FALSE)[[1]]
  )
})

test_that("F01 rewrite: every vendored file round-trips through deparse unchanged", {
  lib <- f01x_lib()
  vdir <- repo_tool("..", "inst", "dplyr-conformance", "tests")
  skip_if_not(dir.exists(vdir), "vendored dplyr tests not present")
  files <- list.files(vdir, pattern = "^(test|helper)-.*[.]R$", full.names = TRUE)
  expect_gt(length(files), 50L)
  for (f in files) {
    lines <- readLines(f, warn = FALSE, encoding = "UTF-8")
    before <- parse(text = lines, keep.source = FALSE)
    after <- parse(text = lib$conformance_rewrite_source(lines, wrap = FALSE), keep.source = FALSE)
    expect_equal(length(after), length(before), info = basename(f))
    for (i in seq_along(before)) {
      # Complex literals (2i) deparse as (0+2i): same value, different parse tree.
      if (grepl("[0-9]i\\b", paste(deparse(before[[i]]), collapse = " "))) next
      expect_identical(after[[i]], before[[i]], info = paste(basename(f), i))
    }
  }
})

# Run `code` as a vendored file (with `snaps` as its _snaps reference).
f01x_run <- function(code, snaps = NULL, ...) {
  dir <- withr::local_tempdir("f01x-")
  writeLines(code, file.path(dir, "test-s.R"))
  if (!is.null(snaps)) {
    dir.create(file.path(dir, "_snaps"))
    writeLines(snaps, file.path(dir, "_snaps", "s.md"))
  }
  f01x_lib()$conformance_run_file(file.path(dir, "test-s.R"), ...)
}

# A test of the fake file with a fixture `df`, and its block of the reference file.
f01x_case <- function(name, code, ref = NULL) {
  list(
    code = c(sprintf('test_that("%s", {', name), "  df <- tibble(x = 1:3)", paste0("  ", code), "})"),
    snaps = if (!is.null(ref)) c(paste("#", name), "", ref, "")
  )
}

# Reference blocks: `code` that errors with `message` lines, and `code` that prints.
f01x_ref_error <- function(code, ..., head = "Error:") {
  message <- c(...)
  c("    Code", paste0("      ", code), "    Condition",
    paste0("      ", c(head, message)))
}
f01x_ref_output <- function(code, output) {
  c("    Code", paste0("      ", code), "    Output", paste0("      ", output))
}

f01x_run_cases <- function(...) {
  cases <- list(...)
  f01x_run(unlist(lapply(cases, `[[`, "code")), unlist(lapply(cases, `[[`, "snaps")))
}

test_that("F01: class() of a tbl_gpu fixture reports the fixture's class, results report tibble classes", {
  skip_if_no_gpu()
  res <- f01x_run(c(
    'test_that("class of fixtures", {',
    '  tb <- tibble(g = c(1, 1, 2), x = 1:3)',
    '  df <- data.frame(g = c(1, 1, 2), x = 1:3)',
    '  expect_equal(class(tb), c("tbl_df", "tbl", "data.frame"))',
    '  expect_equal(class(df), "data.frame")',
    '  expect_equal(class(mutate(tb, y = x)), c("tbl_df", "tbl", "data.frame"))',
    '  expect_equal(class(group_by(tb, g)), c("grouped_df", "tbl_df", "tbl", "data.frame"))',
    '  expect_s3_class(mutate(tb, y = x), class(tb), exact = TRUE)',
    '})',
    'test_that("bare data.frame fixtures compare as bare data.frames", {',
    '  df <- data.frame(x = 1:3)',
    '  expect_s3_class(mutate(df, y = x), class(df), exact = TRUE)',
    '  expect_equal(mutate(df, y = x), data.frame(x = 1:3, y = 1:3))',
    '})',
    'test_that("a grouped result is not a bare data.frame", {',
    '  df <- data.frame(x = 1:3)',
    '  expect_s3_class(group_by(df, x), class(df), exact = TRUE)',
    '})'
  ))
  expect_equal(res$ids$status, c("pass", "pass", "fail"))
})

test_that("F01: fixtures evaluated in the global environment are still uploaded", {
  skip_if_no_gpu()
  res <- f01x_run(c(
    'test_that("global env", {',
    '  out <- rlang::eval_bare(rlang::expr(dplyr::filter(data.frame(x = 1:3), x > 1)), rlang::env(rlang::global_env()))',
    '  expect_true(inherits(out, "tbl_gpu"))',
    '})'
  ))
  expect_equal(res$ids$status, "pass")
  expect_equal(res$ids$uploads, 1L)
})

test_that("F01 C4: an error snapshot whose only error is a missing method is a failure", {
  skip_if_no_gpu()
  res <- f01x_run_cases(
    f01x_case("missing method", "expect_snapshot(error = TRUE, filter_out(df, x > 1))",
              f01x_ref_error("filter_out(df, x > 1)", "! nope")),
    f01x_case("real error", "expect_snapshot(error = TRUE, filter(df, y > 1))",
              f01x_ref_error("filter(df, y > 1)", "! Problem", head = "Error in `filter()`:"))
  )
  expect_equal(res$ids$status, c("fail", "pass"))
  expect_equal(res$ids$snapshots_relaxed, c(0L, 1L))
  expect_equal(nrow(res$relaxed_snapshots), 1L)
  expect_match(res$relaxed_snapshots$reference, "Problem")
})

test_that("F01 C4 (B1): an error snapshot is credited statement by statement against the reference", {
  skip_if_no_gpu()
  stop_a <- f01x_ref_error('stop("a")', "! a")
  stop_b <- f01x_ref_error('stop("b")', "! b")
  nrow_df <- f01x_ref_output("nrow(df)", "[1] 3")
  res <- f01x_run_cases(
    f01x_case("all agree",
              c("expect_snapshot(error = TRUE, {", '  stop("a")', "  nrow(df)", '  stop("b")', "})"),
              c(stop_a, nrow_df, stop_b)),
    f01x_case("cuplyr rejects what dplyr accepts",
              c("expect_snapshot(error = TRUE, {", '  stop("a")', '  stop("b")', "})"),
              c(stop_a, nrow_df)),
    f01x_case("cuplyr accepts what dplyr rejects",
              c("expect_snapshot(error = TRUE, {", '  stop("a")', "  nrow(df)", "})"),
              c(stop_a, stop_b)),
    f01x_case("no reference block is not credited", 'expect_snapshot(error = TRUE, stop("a"))'),
    f01x_case("second snapshot uses the second block",
              c("expect_snapshot(nrow(df))", 'expect_snapshot(error = TRUE, stop("a"))'),
              c(nrow_df, "", "---", "", stop_a)),
    f01x_case("infrastructure errors are not credited",
              "expect_snapshot(error = TRUE, stop(\"GPU operation 'inner_join' failed: CUDF failure at x\"))",
              f01x_ref_error('stop("x")', "! x"))
  )
  expect_equal(res$ids$status, c("pass", "fail", "fail", "skip", "pass", "fail"))
  expect_equal(res$ids$snapshots_relaxed, c(1L, 0L, 0L, 0L, 1L, 0L))
  # All messages of a credited snapshot are kept for audit.
  expect_equal(res$relaxed_snapshots$cuplyr_message[[1]], "a ; b")
  expect_match(res$ids$message[[6]], "infrastructure")
})

test_that("F01 rewrite (B2): only the verb's own first formal is the table", {
  # A dot argument called `x` is not the table ...
  expect_equal(f01x_wrapped("summarise(tibble(g = 1), x = x + 1)"), 1L)
  expect_equal(f01x_wrapped("tibble(g1 = 1, g2 = 1, x = 1) |> group_by(g1, g2) |> summarise(x = x + 1)"), 1L)
  expect_equal(f01x_wrapped("mutate(df, x = tibble(a = 1))"), 0L)
  # ... the real first argument is, named or not.
  expect_equal(f01x_wrapped("count(x = tibble(a = 1))"), 1L)
  expect_equal(f01x_wrapped("mutate(.data = tibble(a = 1), x = 2)"), 1L)
  expect_equal(f01x_wrapped("left_join(x = tibble(k = 1), y = tibble(k = 1), by = 'k')"), 2L)
  expect_equal(f01x_wrapped("left_join(tibble(k = 1), x = tibble(k = 1))"), 2L)
})

test_that("F01: a control run (upload = FALSE) uploads nothing", {
  skip_if_no_gpu()
  res <- f01x_run(f01x_case("plain", 'expect_false(inherits(df, "tbl_gpu"))')$code, upload = FALSE)
  expect_equal(res$ids$raw_status, "pass")
  expect_equal(res$ids$uploads, 0L)
  expect_equal(res$ids$status, "not_exercised")
})

test_that("F01 C4 (B3/B4): an infrastructure-looking error counts only when the reference of that statement lacks it", {
  skip_if_no_gpu()
  snap_stop <- function(message) sprintf('expect_snapshot(error = TRUE, stop("%s"))', message)
  res <- f01x_run_cases(
    f01x_case("dplyr own unused argument", snap_stop("unused argument (1)"),
              f01x_ref_error("closest(a >= b, 1)", "! unused argument (1)")),
    f01x_case("GPU failure still fails", snap_stop("GPU operation 'filter' failed: CUDF failure at x"),
              f01x_ref_error("filter(df, x)", "! nope")),
    f01x_case("text in another statement does not exempt",
              c("expect_snapshot(error = TRUE, {", '  stop("a")', '  stop("unused argument (1)")', "})"),
              c(f01x_ref_error("f()", "! unused argument (1)"), f01x_ref_error("g()", "! something else"))),
    f01x_case("pick outside a mask is not the reference error",
              snap_stop("Must only be used inside data-masking verbs like `mutate()`."),
              f01x_ref_error("pick()", "! Must supply at least one input to `pick()`.")),
    f01x_case("pick outside a mask is the reference error",
              snap_stop("Must only be used inside data-masking verbs like `mutate()`, `filter()`, and `group_by()`."),
              f01x_ref_error("pick()",
                             "! Must only be used inside data-masking verbs like `mutate()`, `filter()`, and",
                             "  `group_by()`.")),
    f01x_case("unvalidated name", snap_stop("The LHS of `:=` must be a string, not the number 1."),
              f01x_ref_error("count(df, x, name = 1)", "! `name` must be a single string, not the number 1.")),
    f01x_case("wrapped infrastructure error",
              'expect_snapshot(error = TRUE, rlang::abort("Problem", parent = simpleError("CUDF failure at y")))',
              f01x_ref_error("f()", "! Problem"))
  )
  expect_equal(res$ids$status, c("pass", "fail", "fail", "fail", "pass", "fail", "fail"))
  expect_equal(res$ids$snapshots_relaxed, c(1L, 0L, 0L, 0L, 1L, 0L, 0L))
  expect_true(all(grepl("infrastructure", res$ids$message[c(2, 3, 4, 6, 7)])))
  # Same innermost line (the reference's wrapped line is joined): not flagged.
  expect_equal(res$relaxed_snapshots$final_line_differs, c(FALSE, FALSE))
})

test_that("F01 C4 (N1): an uncredited snapshot does not end the test", {
  skip_if_no_gpu()
  uncredited <- 'expect_snapshot(error = TRUE, stop("a"))'
  res <- f01x_run_cases(
    f01x_case("later failure still runs", c(uncredited, "expect_equal(1, 2)")),
    f01x_case("later pass still runs", c(uncredited, "expect_equal(nrow(df), 3L)")),
    f01x_case("only an uncredited snapshot", uncredited),
    list(snaps = c("# unrelated", "", f01x_ref_output("1", "[1] 1"), ""))
  )
  expect_equal(res$ids$status, c("fail", "pass", "skip"))
  expect_equal(res$ids$snapshots_uncredited, c(1L, 1L, 1L))
  expect_equal(res$ids$snapshots_relaxed, c(0L, 0L, 0L))
})

test_that("F01 C4 (N3): a credited snapshot whose innermost error differs is flagged for audit", {
  skip_if_no_gpu()
  res <- f01x_run_cases(
    f01x_case("differs", 'expect_snapshot(error = TRUE, stop("cuplyr wording"))',
              f01x_ref_error("f()", "! dplyr wording")),
    f01x_case("same",
              'expect_snapshot(error = TRUE, rlang::abort("Problem", parent = simpleError("Column `y` not found.")))',
              f01x_ref_error("f()", "i In argument: `y`.", "Caused by error:", "! Column `y` not found.",
                             head = "Error in `f()`:"))
  )
  expect_equal(res$ids$status, c("pass", "pass"))
  expect_equal(res$relaxed_snapshots$final_line_differs, c(TRUE, FALSE))
  rep <- f01x_lib()$conformance_report(list(res))
  expect_true(any(grepl("AUDIT (differs)", rep, fixed = TRUE)))
  expect_true(any(grepl("^1 test\\(s\\) have a check whose final", rep)))
})
