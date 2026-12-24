# #265/#266, review round 2: the flags a translated regex runs with, and the
# compile-time walk over empty paths.
#
# libcudf answers a literal, `^literal` or `literal\Z` with contains(),
# starts_with() or ends_with() (replace() for sub()/gsub() on a literal), but
# only when the program was compiled with DEFAULT flags; otherwise the regex
# engine runs, with working memory per row. So only a pattern with `.` gets
# DOTALL. gpu_regex_fast_path() compiles on the host with the handlers' flags
# and launches no kernel. Nothing here sends a long literal or a pattern with
# many empty paths to the GPU.

p265f_fast <- function(pattern, fn = "grepl") {
  plan <- regex_gpu_plan(pattern, fn, "-")
  expect_true(plan$ok, info = pattern)
  c(gpu_regex_fast_path(plan$pattern, plan$dotall), list(plan_dotall = plan$dotall))
}

# libcudf 26.02 has no regex_program::get_literal_fast_path(); the hook then
# answers kind = NA (#373). Skip with that reason, never on 26.10.
p265f_skip_if_no_fast_path <- function() {
  if (is.na(gpu_regex_fast_path("abc", FALSE)$kind)) {
    skip(paste0("libcudf ", cuplyr_build_versions()[["libcudf"]],
                " has no regex literal fast path (regex_program::get_literal_fast_path)"))
  }
}

test_that("literal patterns keep libcudf's literal fast path", {
  skip_if_no_gpu()
  p265f_skip_if_no_fast_path()
  for (fn in c("grepl", "sub", "gsub")) {
    fp <- p265f_fast("abc", fn)
    expect_identical(fp$kind, "LITERAL_ONLY", info = fn)
    expect_identical(fp$literal, "abc", info = fn)
    expect_false(fp$dotall, info = fn)
  }
  fp <- p265f_fast("^abc")
  expect_identical(fp$kind, "STARTS_WITH")
  expect_identical(fp$literal, "abc")
  # `$` is emitted as `\Z`, which libcudf serves with ends_with()
  fp <- p265f_fast("abc$")
  expect_identical(fp$kind, "ENDS_WITH")
  expect_identical(fp$literal, "abc")
  fp <- p265f_fast("a\\.b")
  expect_identical(fp$kind, "LITERAL_ONLY")
  expect_identical(fp$literal, "a.b")
  fp <- p265f_fast("café")
  expect_identical(fp$kind, "LITERAL_ONLY")
  expect_identical(fp$literal, "café")
  # a long literal (host compile only): the fast path, which DOTALL would lose
  long <- strrep("ab", 35)
  fp <- p265f_fast(long)
  expect_identical(fp$kind, "LITERAL_ONLY")
  expect_identical(gpu_regex_fast_path(long, TRUE)$kind, "NONE")
})

test_that("only a pattern with `.` outside brackets is compiled with DOTALL", {
  skip_if_no_gpu()
  has_fast_path <- !is.na(gpu_regex_fast_path("abc", FALSE)$kind)
  for (fn in c("grepl", "sub", "gsub")) {
    fp <- p265f_fast("a.c", fn)
    expect_true(fp$plan_dotall, info = fn)
    expect_true(fp$dotall, info = fn)
    if (has_fast_path) expect_identical(fp$kind, "NONE", info = fn)
  }
  for (p in c("[.]", "\\.", "a[.]c", "\\d+", "\\w\\s", "x$", "a+b")) {
    expect_false(regex_gpu_plan(p, "grepl")$dotall, info = p)
  }
  for (p in c(".", "^a.*b$", "(x|.)", "[a].")) {
    expect_true(regex_gpu_plan(p, "grepl")$dotall, info = p)
  }
})

test_that("the IR node carries the DOTALL flag the handler reads", {
  skip_if_no_gpu()
  schema <- list(names = "s", types = "STRING")
  last_arg <- function(e) {
    ir <- ir_parse_quo(rlang::new_quosure(e, rlang::current_env()), schema)
    ir$args[[length(ir$args)]]$value
  }
  expect_true(last_arg(quote(grepl("a.c", s))))
  expect_false(last_arg(quote(grepl("abc", s))))
  expect_false(last_arg(quote(grepl("a.c", s, fixed = TRUE))))
  expect_true(last_arg(quote(sub("a.c", "x", s))))
  expect_false(last_arg(quote(gsub("^ab", "x", s))))
  expect_false(last_arg(quote(sub("a.c", "x", s, fixed = TRUE))))
})

test_that("literals and `.` give R's results on the GPU, eager and lazy", {
  skip_if_no_gpu()
  d <- data.frame(s = c("abc", "xabc", "abcx", "a\nc", "a.c", "", NA, "café"),
                  stringsAsFactors = FALSE)
  pipe <- function(t) {
    mutate(t,
      a = grepl("abc", s), b = grepl("^abc", s), c = grepl("abc$", s), e = grepl("a.c", s),
      f = sub("abc", "<>", s), g = gsub("c", "<>", s), h = sub("a.c", "<>", s),
      i = gsub("^a", "<>", s)
    )
  }
  expect_same_as_dplyr(d, pipe)
  expect_same_as_dplyr_lazy(d, pipe)
  fell <- FALSE
  withCallingHandlers(collect(pipe(tbl_gpu(d))), cuplyr_cpu_fallback = function(cnd) fell <<- TRUE)
  expect_false(fell)
})

test_that("a pattern with too many empty paths for libcudf's compile goes to the CPU", {
  skip_if_no_gpu()
  # R side only: libcudf's compile of these takes on the order of 2^40 steps
  for (p in c(strrep("(a?|b?)", 40), strrep("(a|b?)?", 40))) {
    for (fn in c("grepl", "sub", "gsub")) {
      expect_false(regex_gpu_plan(p, fn, "-")$ok, info = paste(fn, substr(p, 1, 14)))
    }
  }
  expect_match(regex_gpu_plan(strrep("(a?|b?)", 40), "grepl")$reason, "paths")
  expect_gt(regex_parse(strrep("(a?|b?)", 40))$paths, regex_max_paths)
  # a chain of optional atoms is linear, alternatives of text constant
  expect_equal(regex_parse(strrep("a?", 40))$paths, 41)
  expect_equal(regex_parse(strrep("(ab|cd)", 40))$paths, 2)
  for (p in c(strrep("a?", 40), strrep("(ab|cd)", 40), "^\\s*[0-9]+(\\.[0-9]+)?\\s*$",
              "\\b\\w+\\b", "(a|b)*c", "a{0,255}", "(\\bx){200}",
              paste(rep("abc", 100), collapse = "|"), "(a?b?c?)x")) {
    expect_true(regex_gpu_plan(p, "grepl")$ok, info = p)
  }
})

test_that("the size reason fits a pattern with no repetition", {
  skip_if_no_gpu()
  p <- paste(rep("abcd", 500), collapse = "|")
  plan <- regex_gpu_plan(p, "grepl")
  expect_false(plan$ok)
  expect_match(plan$reason, "compiled program would exceed 2000 GPU regex instructions", fixed = TRUE)
})

test_that("R is not asked for its verdict after a huge repetition in a declined pattern", {
  skip_if_no_gpu()
  # R rejects both (an unclosed group); after 16 million atoms the parser's own
  # reason stands, before them R's verdict is cheap and comes first
  plan <- regex_gpu_plan("((a{255}){255}){255}\\y(", "grepl")
  expect_false(plan$ok)
  expect_match(plan$reason, "`\\y`", fixed = TRUE)
  plan <- regex_gpu_plan("\\y(a{2}(", "grepl")
  expect_false(plan$ok)
  expect_match(plan$reason, "not a valid regular expression in R")
})
