# #265/#266: where TRE and cuDF disagree about word edges and newlines, and the
# bracket-expression corners of the pattern scanner.
#
# TRE's `\b` holds at both ends of a string next to anything (even on "" and
# "-"), and its `\B` never holds at an end; cuDF's `\b` needs a word character
# on one side, and its `\W` misses a newline.

test_that("`\\b`, `\\B` and `\\W` match R's on a string set with newlines and edges", {
  skip_if_no_gpu()
  d <- data.frame(s = c("", " ", "x", "a b", "-", "a\nb", "\n", "ab", " a", "a ", "_", "é", "a-", "-a",
                        " ab", "ab ", "a1", "1a", "- ", " -", "a_b", "--", NA))
  for (p in c("\\b", "\\ba", "a\\b", "\\b ", " \\b", "^\\b", "\\b$", "\\b-", "-\\b", "\\bab\\b",
              "\\Ba", "a\\B", "\\B\\w+", "\\w\\B\\w", "\\W", "\\W+", "a\\W", "[^a]\\W")) {
    p265_check(d, function(t) mutate(t, y = grepl(!!p, s), z = sub(!!p, "<>", s)),
               info = encodeString(p, quote = '"'))
  }
  # `\B` runs on the GPU only next to a word character
  p265_expect_plan(c("\\Ba", "a\\B", "\\B\\w", "\\w+\\B"), TRUE)
  p265_expect_plan(c("\\B", "\\B-", "-\\B", "a?\\B", "\\B[ab]?"), FALSE)
  p265_check(d, function(t) mutate(t, y = grepl("\\Ba", s)), "gpu")
  p265_check(d, function(t) mutate(t, y = grepl("\\B-", s)), "cpu")
})

test_that("bracket expression corners are ok or sent to the CPU, never guessed", {
  skip_if_no_gpu()
  p265_expect_plan(c("[]]", "[^]]", "[]a]", "[a^]", "[\\]", "[[]", "[a-]", "[-a]", "[^-a]", "[a-c]", "[+-/]",
                     "[à-ÿ]", "[[:digit:]-]", "[a\\-]", "[[:digit:]x.-]"), TRUE)
  p265_expect_plan(c("[a-c-e]", "[[:digit:]-x]", "[z-a]", "[+--]", "[[:]]", "[[::]]", "[[:alpha:]", "[a", "[]",
                     "[[.a.]]", "[[=a=]]", "a{2,1}", "a{0}", "a{}", "a{,}", "a{1", "{1}", "*a", "a**",
                     "a{2}{3}", "a*+", "(?:a)", "()", "(a|)", "a|", "|a", "(a))", "a)"), FALSE)
})

test_that("bracket corners that run on the GPU give R's results", {
  skip_if_no_gpu()
  d <- data.frame(s = c("]", "[", "^", "-", "a", "b", "\\", "d", "5", "x.", "+", "/", ",", "é", NA))
  for (p in c("[]]", "[^]]", "[a^]", "[\\]", "[[]", "[a-]", "[-a]", "[^-a]", "[+-/]", "[a\\-]",
              "[[:digit:]-]", "[[:digit:]x.-]")) {
    p265_check(d, function(t) mutate(t, y = grepl(!!p, s)), "gpu", info = encodeString(p, quote = '"'))
  }
})
