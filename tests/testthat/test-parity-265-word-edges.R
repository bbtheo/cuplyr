# #265/#266: where TRE and cuDF disagree about word edges and newlines, and the
# bracket-expression corners of the pattern scanner.
#
# TRE's `\b` holds at both ends of a string next to anything (even on "" and
# "-"), and its `\B` never holds at an end; cuDF's `\b` needs a word character
# on one side, and its `\W` misses a newline.

p265w_x <- c("", " ", "x", "a b", "-", "a\nb", "\n", "ab", " a", "a ", "_", "é", "a-", "-a",
             " ab", "ab ", "a1", "1a", "- ", " -", "a_b", "--", NA)

p265w_ran_on_gpu <- function(pipeline, lazy) {
  fell <- FALSE
  got <- withCallingHandlers(
    collect(pipeline(tbl_gpu(data.frame(s = p265w_x), lazy = lazy))),
    cuplyr_cpu_fallback = function(cnd) fell <<- TRUE
  )
  list(got = got, fell = fell)
}

test_that("`\\b`, `\\B` and `\\W` match R's on a string set with newlines and edges", {
  skip_if_no_gpu()
  for (p in c("\\b", "\\ba", "a\\b", "\\b ", " \\b", "^\\b", "\\b$", "\\b-", "-\\b", "\\bab\\b",
              "\\Ba", "a\\B", "\\B\\w+", "\\w\\B\\w", "\\W", "\\W+", "a\\W", "[^a]\\W")) {
    for (lazy in c(FALSE, TRUE)) {
      r <- p265w_ran_on_gpu(function(t) mutate(t, y = grepl(!!p, s), z = sub(!!p, "<>", s)), lazy)
      info <- paste(encodeString(p, quote = '"'), if (lazy) "lazy" else "eager")
      expect_identical(r$got$y, grepl(p, p265w_x), info = info)
      if (!r$fell) {
        expect_identical(r$got$z, sub(p, "<>", p265w_x), info = info)
      }
    }
  }
})

test_that("`\\B` runs on the GPU only next to a word character", {
  skip_if_no_gpu()
  for (p in c("\\Ba", "a\\B", "\\B\\w", "\\w+\\B")) {
    expect_true(regex_gpu_plan(p, "grepl")$ok, info = p)
  }
  for (p in c("\\B", "\\B-", "-\\B", "a?\\B", "\\B[ab]?")) {
    plan <- regex_gpu_plan(p, "grepl")
    expect_false(plan$ok, info = p)
    expect_true(nzchar(plan$reason), info = p)
  }
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(p265w_ran_on_gpu(function(t) mutate(t, y = grepl("\\B-", s)), lazy)$fell, TRUE)
    expect_identical(p265w_ran_on_gpu(function(t) mutate(t, y = grepl("\\Ba", s)), lazy)$fell, FALSE)
  }
})

test_that("bracket expression corners are ok or sent to the CPU, never guessed", {
  skip_if_no_gpu()
  ok <- c("[]]", "[^]]", "[]a]", "[a^]", "[\\]", "[[]", "[a-]", "[-a]", "[^-a]", "[a-c]", "[+-/]",
          "[à-ÿ]", "[[:digit:]-]", "[a\\-]", "[[:digit:]x.-]")
  cpu <- c("[a-c-e]", "[[:digit:]-x]", "[z-a]", "[+--]", "[[:]]", "[[::]]", "[[:alpha:]", "[a", "[]",
           "[[.a.]]", "[[=a=]]", "a{2,1}", "a{0}", "a{}", "a{,}", "a{1", "{1}", "*a", "a**", "a{2}{3}",
           "a*+", "(?:a)", "()", "(a|)", "a|", "|a", "(a))", "a)")
  for (p in ok) expect_true(regex_gpu_plan(p, "grepl")$ok, info = p)
  for (p in cpu) {
    plan <- regex_gpu_plan(p, "grepl")
    expect_false(plan$ok, info = p)
    expect_true(is.character(plan$reason) && length(plan$reason) == 1L && nzchar(plan$reason), info = p)
  }
})

test_that("bracket corners that run on the GPU give R's results", {
  skip_if_no_gpu()
  x <- c("]", "[", "^", "-", "a", "b", "\\", "d", "5", "x.", "+", "/", ",", "é", NA)
  for (p in c("[]]", "[^]]", "[a^]", "[\\]", "[[]", "[a-]", "[-a]", "[^-a]", "[+-/]", "[a\\-]",
              "[[:digit:]-]", "[[:digit:]x.-]")) {
    for (lazy in c(FALSE, TRUE)) {
      got <- collect(mutate(tbl_gpu(data.frame(s = x), lazy = lazy), y = grepl(!!p, s)))$y
      expect_identical(got, grepl(p, x), info = paste(encodeString(p, quote = '"'), lazy))
    }
  }
})

test_that("an empty fixed pattern in sub()/gsub() raises R's error", {
  skip_if_no_gpu()
  d <- data.frame(s = c("a", "b"))
  expect_error(mutate(tbl_gpu(d), y = sub("", "-", s, fixed = TRUE)), "zero-length")
  expect_error(mutate(tbl_gpu(d, lazy = TRUE), y = gsub("", "-", s, fixed = TRUE)), "zero-length")
})
