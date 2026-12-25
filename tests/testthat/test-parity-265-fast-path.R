# #265/#266: the flags a translated regex runs with, and the compile-time walk
# over empty paths.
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

p265f_expect_fast <- function(pattern, kind, literal, fn = "grepl") {
  fp <- p265f_fast(pattern, fn)
  expect_identical(fp$kind, kind, info = paste(fn, pattern))
  expect_identical(fp$literal, literal, info = paste(fn, pattern))
  expect_false(fp$dotall, info = paste(fn, pattern))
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
    p265f_expect_fast("abc", "LITERAL_ONLY", "abc", fn)
  }
  p265f_expect_fast("^abc", "STARTS_WITH", "abc")
  # `$` is emitted as `\Z`, which libcudf serves with ends_with()
  p265f_expect_fast("abc$", "ENDS_WITH", "abc")
  p265f_expect_fast("a\\.b", "LITERAL_ONLY", "a.b")
  p265f_expect_fast("café", "LITERAL_ONLY", "café")
  # a long literal (host compile only): the fast path, which DOTALL would lose
  long <- strrep("ab", 35)
  p265f_expect_fast(long, "LITERAL_ONLY", long)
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
  d <- data.frame(s = c("abc", "xabc", "abcx", "a\nc", "a.c", "", NA, "café"))
  p265_check(d, function(t) {
    mutate(t,
      a = grepl("abc", s), b = grepl("^abc", s), c = grepl("abc$", s), e = grepl("a.c", s),
      f = sub("abc", "<>", s), g = gsub("c", "<>", s), h = sub("a.c", "<>", s),
      i = gsub("^a", "<>", s)
    )
  }, "gpu")
})

test_that("a pattern with too many empty paths for libcudf's compile goes to the CPU", {
  skip_if_no_gpu()
  # R side only: libcudf's compile of these takes on the order of 2^40 steps
  p265_expect_plan(c(strrep("(a?|b?)", 40), strrep("(a|b?)?", 40)), FALSE, c("grepl", "sub", "gsub"))
  p265_expect_plan(strrep("(a?|b?)", 40), FALSE, reason = "paths")
  expect_gt(regex_parse(strrep("(a?|b?)", 40))$paths, regex_max_paths)
  # a chain of optional atoms is linear, alternatives of text constant
  expect_equal(regex_parse(strrep("a?", 40))$paths, 41)
  expect_equal(regex_parse(strrep("(ab|cd)", 40))$paths, 2)
  p265_expect_plan(c(strrep("a?", 40), strrep("(ab|cd)", 40), "^\\s*[0-9]+(\\.[0-9]+)?\\s*$",
                     "\\b\\w+\\b", "(a|b)*c", "a{0,255}", "(\\bx){200}",
                     paste(rep("abc", 100), collapse = "|"), "(a?b?c?)x"), TRUE)
})

test_that("the size reason fits a pattern with no repetition", {
  skip_if_no_gpu()
  p265_expect_plan(paste(rep("abcd", 500), collapse = "|"), FALSE,
                   reason = "compiled program would exceed 2000 GPU regex instructions")
})

test_that("R is not asked for its verdict after a huge repetition in a declined pattern", {
  skip_if_no_gpu()
  # R rejects both (an unclosed group); after 16 million atoms the parser's own
  # reason stands, before them R's verdict is cheap and comes first
  p265_expect_plan("((a{255}){255}){255}\\y(", FALSE, reason = "`\\y`")
  p265_expect_plan("\\y(a{2}(", FALSE, reason = "not a valid regular expression in R")
})
