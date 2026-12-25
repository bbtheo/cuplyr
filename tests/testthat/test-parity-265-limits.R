# #265/#266: the size estimate, the reason a pattern is declined for, nesting
# and the locale rule. Nothing here sends a large program to the GPU: the
# size rule is tested on the R side only.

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
  p265_expect_plan("(\\bx\\bx){255}", FALSE, c("grepl", "sub", "gsub"), reason = "instructions")
  # (a{64}){64} is 4096 states: it ran, but the cap is well below that
  p265_expect_plan("(a{64}){64}", FALSE)
  # moderate programs stay
  p265_expect_plan(c("(\\bx){200}", "(ab){3}", paste(rep("abc", 100), collapse = "|")), TRUE)
  expect_true(regex_max_cost < 4096)
})

test_that("a pattern R rejects says so, whatever its size", {
  skip_if_no_gpu()
  p265_expect_plan(c("a{1001}", "a{256}", "(a", "x+*", "(\\W\\W){500}"), FALSE,
                   reason = "not a valid regular expression in R")
  # a valid one that is only large says why. A huge nested repetition is declined
  # on the estimate, R is not asked to compile 16 million atoms.
  p265_expect_plan(c("(a{255}){255}", "((a{255}){255}){255}", "a{99999999999}"), FALSE,
                   reason = "instructions")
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
  p265_check(data.frame(s = c("café", "cafe", "un café noir", NA)),
             function(t) mutate(t, y = grepl(p, s), z = sub(p, "<>", s)), "gpu")
  # bytes and invalid text are still declined, with that reason
  b <- "caf\xe9"
  Encoding(b) <- "bytes"
  for (bad in c(b, "\xff")) {
    expect_match(regex_gpu_plan(bad, "grepl")$reason, "not valid UTF-8")
  }
})

test_that("deeply nested groups are declined, not an 'evaluation nested too deeply' error", {
  skip_if_no_gpu()
  nested <- function(k) paste0(strrep("(", k), "a", strrep(")", k))
  p265_expect_plan(nested(50L), TRUE)
  p265_expect_plan(c(nested(51L), nested(1250L)), FALSE, reason = "nested")
  p <- nested(1250L)
  p265_check(data.frame(s = c("a", "b", NA)), function(t) mutate(t, y = grepl(p, s)), "cpu")
  # an unclosed pile of parentheses is R's error, found without recursing
  expect_match(regex_gpu_plan(strrep("(", 100000), "grepl")$reason, "not a valid regular expression")
})

test_that("with a non-UTF-8 locale every regular expression goes to the CPU", {
  skip_if_no_gpu()
  testthat::local_mocked_bindings(regex_utf8_locale = function() FALSE)
  # the translated Unicode classes, and also `\w`, `\b`, `.` and plain text:
  # R reads them by the locale there
  p265_expect_plan(c("\\s", "\\S+", "a[[:space:]]", "[[:blank:]]x", "[[:cntrl:]]", "[^[:space:]x]",
                     "\\d+", "[[:digit:]]", "[[:xdigit:]]", "a\\W", "[a-z]+", "\\w", "\\bx", "a.c",
                     "abc", ""),
                   FALSE, c("grepl", "sub", "gsub"), reason = "locale")
  # end to end: the CPU gives R's rows; fixed = TRUE stays on the GPU
  d <- data.frame(s = c("abc", "aéc", "x", NA))
  p265_check(d, function(t) mutate(t, y = grepl("a.c", s), z = gsub("\\w", "-", s)), "cpu")
  p265_check(d, function(t) mutate(t, y = grepl("a.c", s, fixed = TRUE)), "gpu")
})

test_that("escaped punctuation is the character itself, as in R", {
  skip_if_no_gpu()
  d <- data.frame(s = c("a&b", "a,b", "#x", "50%", "it's", "say \"hi\"", "go!", "a;b", "a:b", "k=v",
                        "u@h", "~t", "plain", "a b", "é", "", NA))
  for (ch in c("&", ",", "#", "%", "'", "\"", "!", ";", ":", "=", "@", "~")) {
    p <- paste0("\\", ch)
    p265_check(d, function(t) mutate(t, y = grepl(p, s), z = sub(p, "<>", s), w = gsub(p, "<>", s)), "gpu",
               info = ch)
  }
  # other escapes of letters or digits stay declined
  p265_expect_plan(c("\\y", "\\_", "\\<", "\\ "), FALSE)
})
