# #265/#266, review rounds: the size estimate, the reason a pattern is declined
# for, nesting, the locale rule, and the rules for `{,m}` and counted negated
# classes seen end to end. Nothing here sends a large program to the GPU: the
# size rule is tested on the R side only.

p265l_ran <- function(pipeline, x, lazy = FALSE) {
  fell <- FALSE
  got <- withCallingHandlers(
    collect(pipeline(tbl_gpu(data.frame(s = x), lazy = lazy))),
    cuplyr_cpu_fallback = function(cnd) fell <<- TRUE
  )
  list(got = got, fell = fell)
}

p265l_nested <- function(k) paste0(strrep("(", k), "a", strrep(")", k))

test_that("the cost estimate weights each emitted construct", {
  skip_if_no_gpu()
  cost <- function(p) regex_parse(p)$cost
  expect_equal(cost("a"), 1)
  expect_equal(cost("[a-z]"), 1)
  expect_equal(cost("\\W"), 3)          # (?:\W|\n)
  expect_equal(cost("\\b"), 5)          # (?:\b|^|\Z)
  expect_equal(cost("a|b"), 3)
  expect_equal(cost("(ab)"), 4)         # a capture group adds two markers
  expect_equal(cost("a{3}"), 3)
  expect_equal(cost("a{2,4}"), 2 + 2 * 2)
  expect_equal(cost("(ab){3}"), 12)
  # a pattern the R-atom count called 1000 states
  expect_gt(cost("(\\bx\\bx){255}"), regex_max_cost)
  # one \W is 3, two and a group 8, `+` adds two more
  expect_equal(cost("(\\W\\W)+"), 10)
})

test_that("a pattern whose emitted program is large goes to the CPU", {
  skip_if_no_gpu()
  for (fn in c("grepl", "sub", "gsub")) {
    plan <- regex_gpu_plan("(\\bx\\bx){255}", fn, "-")
    expect_false(plan$ok, info = fn)
    expect_match(plan$reason, "instructions", info = fn)
  }
  # (a{64}){64} is 4096 states: it ran, but the cap is well below that
  expect_false(regex_gpu_plan("(a{64}){64}", "grepl")$ok)
  # moderate programs stay
  expect_true(regex_gpu_plan("(\\bx){200}", "grepl")$ok)
  expect_true(regex_gpu_plan("(ab){3}", "grepl")$ok)
  expect_true(regex_gpu_plan(paste(rep("abc", 100), collapse = "|"), "grepl")$ok)
  expect_true(regex_max_cost < 4096)
})

test_that("a pattern R rejects says so, whatever its size", {
  skip_if_no_gpu()
  for (p in c("a{1001}", "a{256}", "(a", "x+*", "(\\W\\W){500}")) {
    plan <- regex_gpu_plan(p, "grepl")
    expect_false(plan$ok, info = p)
    expect_match(plan$reason, "not a valid regular expression in R", info = p)
  }
  # a valid one that is only large says why
  expect_match(regex_gpu_plan("(a{255}){255}", "grepl")$reason, "instructions")
  # a huge nested repetition is declined on the estimate, R is not asked to
  # compile 16 million atoms
  for (p in c("((a{255}){255}){255}", "a{99999999999}")) {
    plan <- regex_gpu_plan(p, "grepl")
    expect_false(plan$ok, info = p)
    expect_match(plan$reason, "instructions", info = p)
  }
  # R raises its own error at the verb, eager and lazy
  d <- data.frame(s = c("a", "b"))
  expect_error(mutate(tbl_gpu(d), y = grepl("a{1001}", s)))
  expect_error(mutate(tbl_gpu(d, lazy = TRUE), y = grepl("a{1001}", s)))
})

test_that("a latin1-marked pattern is converted, not declined as invalid UTF-8", {
  skip_if_no_gpu()
  p <- "caf\xe9"
  Encoding(p) <- "latin1"
  plan <- regex_gpu_plan(p, "grepl")
  expect_true(plan$ok)
  expect_identical(plan$pattern, "café")
  x <- c("café", "cafe", "un café noir", NA)
  r <- p265l_ran(function(t) mutate(t, y = grepl(p, s), z = sub(p, "<>", s)), x)
  expect_false(r$fell)
  expect_identical(r$got$y, grepl(p, x))
  expect_identical(r$got$z, sub(p, "<>", x))
  # bytes and invalid text are still declined, with that reason
  b <- "caf\xe9"
  Encoding(b) <- "bytes"
  expect_match(regex_gpu_plan(b, "grepl")$reason, "not valid UTF-8")
  expect_match(regex_gpu_plan("\xff", "grepl")$reason, "not valid UTF-8")
})

test_that("deeply nested groups are declined, not an 'evaluation nested too deeply' error", {
  skip_if_no_gpu()
  expect_true(regex_gpu_plan(p265l_nested(50L), "grepl")$ok)
  for (k in c(51L, 1250L)) {
    plan <- regex_gpu_plan(p265l_nested(k), "grepl")
    expect_false(plan$ok, info = k)
    expect_match(plan$reason, "nested", info = k)
  }
  x <- c("a", "b", NA)
  p <- p265l_nested(1250L)
  r <- p265l_ran(function(t) mutate(t, y = grepl(p, s)), x)
  expect_true(r$fell)
  expect_identical(r$got$y, grepl(p, x))
  # an unclosed pile of parentheses is R's error, found without recursing
  expect_match(regex_gpu_plan(strrep("(", 100000), "grepl")$reason, "not a valid regular expression")
})

test_that("with a non-UTF-8 locale every regular expression goes to the CPU", {
  skip_if_no_gpu()
  testthat::local_mocked_bindings(regex_utf8_locale = function() FALSE)
  # the translated Unicode classes, and also `\w`, `\b`, `.` and plain text:
  # R reads them by the locale there
  for (p in c("\\s", "\\S+", "a[[:space:]]", "[[:blank:]]x", "[[:cntrl:]]", "[^[:space:]x]",
              "\\d+", "[[:digit:]]", "[[:xdigit:]]", "a\\W", "[a-z]+", "\\w", "\\bx", "a.c",
              "abc", "")) {
    for (fn in c("grepl", "sub", "gsub")) {
      plan <- regex_gpu_plan(p, fn, "-")
      expect_false(plan$ok, info = paste(fn, p))
      expect_match(plan$reason, "locale", info = paste(fn, p))
    }
  }
  # end to end: the CPU gives R's rows; fixed = TRUE stays on the GPU
  x <- c("abc", "aéc", "x", NA)
  r <- p265l_ran(function(t) mutate(t, y = grepl("a.c", s), z = gsub("\\w", "-", s)), x)
  expect_true(r$fell)
  expect_identical(r$got$y, grepl("a.c", x))
  expect_identical(r$got$z, gsub("\\w", "-", x))
  r <- p265l_ran(function(t) mutate(t, y = grepl("a.c", s, fixed = TRUE)), x)
  expect_false(r$fell)
})

test_that("in a UTF-8 locale those classes stay on the GPU", {
  skip_if_no_gpu()
  skip_if_not(isTRUE(l10n_info()[["UTF-8"]]), "needs a UTF-8 locale")
  for (p in c("\\s", "\\S+", "[[:space:]]", "[[:blank:]]", "[[:cntrl:]]")) {
    expect_true(regex_gpu_plan(p, "grepl")$ok, info = p)
  }
})

test_that("an interval with no lower bound gives R's rows, via the CPU", {
  skip_if_no_gpu()
  x <- c("b", "ba", "baa", "baaa", "baaaa")
  for (lazy in c(FALSE, TRUE)) {
    for (p in c("^ba{,1}$", "^ba{,2}$", "^b(a){,2}$")) {
      r <- p265l_ran(function(t) mutate(t, y = grepl(p, s)), x, lazy)
      expect_true(r$fell, info = paste(p, lazy))
      expect_identical(r$got$y, grepl(p, x), info = paste(p, lazy))
    }
    r <- p265l_ran(function(t) mutate(t, z = sub("ba{,2}", "<>", s)), x, lazy)
    expect_true(r$fell)
    expect_identical(r$got$z, sub("ba{,2}", "<>", x))
  }
})

test_that("counted repetitions of negated classes give R's rows, via the CPU", {
  skip_if_no_gpu()
  x <- c("a b", "a\n", "ab", " 1", "é", "x y")
  for (lazy in c(FALSE, TRUE)) {
    for (p in c("\\S{2}", "\\D{2}", "\\W{2}", "[^[:space:]]{2}", "(\\S){2}", "(a\\S){1,2}b")) {
      r <- p265l_ran(function(t) mutate(t, y = grepl(p, s), z = sub(p, "<>", s)), x, lazy)
      expect_true(r$fell, info = paste(p, lazy))
      expect_identical(r$got$y, grepl(p, x), info = paste(p, lazy))
      expect_identical(r$got$z, sub(p, "<>", x), info = paste(p, lazy))
    }
  }
})

test_that("escaped punctuation is the character itself, as in R", {
  skip_if_no_gpu()
  x <- c("a&b", "a,b", "#x", "50%", "it's", "say \"hi\"", "go!", "a;b", "a:b", "k=v", "u@h",
         "~t", "plain", "a b", "é", "", NA)
  for (ch in c("&", ",", "#", "%", "'", "\"", "!", ";", ":", "=", "@", "~")) {
    p <- paste0("\\", ch)
    expect_true(regex_gpu_plan(p, "gsub", "-")$ok, info = ch)
    for (lazy in c(FALSE, TRUE)) {
      r <- p265l_ran(function(t) mutate(t, y = grepl(p, s), z = sub(p, "<>", s), w = gsub(p, "<>", s)),
                     x, lazy)
      expect_false(r$fell, info = paste(ch, lazy))
      expect_identical(r$got$y, grepl(p, x), info = paste(ch, lazy))
      expect_identical(r$got$z, sub(p, "<>", x), info = paste(ch, lazy))
      expect_identical(r$got$w, gsub(p, "<>", x), info = paste(ch, lazy))
    }
  }
  # other escapes of letters or digits stay declined
  for (p in c("\\y", "\\_", "\\<", "\\ ")) expect_false(regex_gpu_plan(p, "grepl")$ok, info = p)
})
