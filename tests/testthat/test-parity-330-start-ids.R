# #330: how regex_shmem_decline() bounds the size of libcudf's compiled program
# (see test-parity-330-shmem.R for the size and the rule).
#
# SAFETY: nothing here runs a regex on the GPU. regex_gpu_plan() and
# regex_parse() are host code, and gpu_regex_fast_path() compiles on the host.

p330s_words <- sprintf("wd%02d", 1:20)
# `\b(wd01|...|wd20)\b` with the last word `extra` letters longer: I = 112 + extra
p330s_keywords <- function(extra) {
  words <- p330s_words
  words[20] <- paste0(words[20], strrep("x", extra))
  paste0("\\b(", paste(words, collapse = "|"), ")\\b")
}
p330s_plain <- function(instructions) paste0("^", strrep("a", instructions - 3L), "$")

p330s_plan_ok <- function(pattern, fn = "grepl") isTRUE(regex_gpu_plan(pattern, fn, if (fn != "grepl") "-")$ok)

# The start ids (the leaves of libcudf's walk over the leading ORs, with the
# terminator) of each pattern's cuDF text, as libcudf's own compile counted them
# on 26.10. regex_parse() gives an upper bound, and exactly these for the shapes
# below.
test_that("the start ids stop at an anchor and at a capture marker", {
  skip_if_no_gpu()
  expected <- c(
    "abc" = 2L,
    "a?b?c" = 4L,
    "a{0,3}b" = 3L,
    "a*b*" = 4L,
    "^a{0,3}" = 2L,
    "^a|b" = 3L,
    # `\b` is `(?:\b|^|\Z)`: three anchors
    "\\b(w01|w02)\\b" = 4L,
    "\\W+x" = 3L,
    # the group's marker is the one leaf
    "(a|b|c)+" = 2L,
    "(a|b|c)*" = 3L,
    "(a|b)?c" = 3L,
    "(a|b|c){1,3}" = 2L,
    # the first copy of a group repeated more than once has no marker: its body
    "(a|b|c){3}" = 4L,
    "(a|b|c){2,}" = 4L,
    "((a|b)|c){2}" = 3L
  )
  got <- vapply(names(expected), function(p) as.integer(regex_parse(p)$starts_hi), 0L)
  expect_identical(unname(got), unname(expected), info = paste(names(expected), collapse = " "))
})

test_that("a keyword list between word edges is declined only for 120 to 123 instructions", {
  skip_if_no_gpu()
  for (extra in c(0L, 3L)) {
    expect_true(p330s_plan_ok(p330s_keywords(extra)), info = extra)
  }
  i <- vapply(c(0L, 7L, 8L, 11L, 12L), function(e) {
    plan <- regex_parse(p330s_keywords(e))
    gpu_regex_fast_path(plan$s, plan$dot)$instructions
  }, 0L)
  expect_identical(i, c(112L, 119L, 120L, 123L, 124L))
  # 1,904 bytes (stays), then 120 to 123 instructions (declined), then 124 (stays)
  ok <- vapply(c(7L, 8L, 11L, 12L), function(e) p330s_plan_ok(p330s_keywords(e)), NA)
  expect_identical(unname(ok), c(TRUE, FALSE, FALSE, TRUE))
  # a plain pattern has the same window
  ok <- vapply(c(119L, 120L, 123L, 124L), function(i) p330s_plan_ok(p330s_plain(i)), NA)
  expect_identical(unname(ok), c(TRUE, FALSE, FALSE, TRUE))
})

test_that("the ranges of a bracket are exact for ASCII and written items otherwise", {
  skip_if_no_gpu()
  bounds <- function(p) unlist(regex_parse(p)[c("classes", "ranges_lo", "ranges_hi")], use.names = FALSE)
  # ASCII: libcudf's merge is the merge by code point
  expect_identical(bounds("[0123456789]"), c(1L, 1L, 1L))
  expect_identical(bounds("[a-cb-dx]"), c(1L, 2L, 2L))
  expect_identical(bounds("\\d"), c(1L, 1L, 1L))
  expect_identical(bounds("[[:xdigit:]]"), c(1L, 3L, 3L))
  # `\s`, `[[:space:]]`: eight runs, written as nine items (U+2028 and U+2029
  # are two characters); libcudf's merge of those two is not counted on
  expect_identical(bounds("\\s"), c(1L, 8L, 9L))
  expect_identical(bounds("\\S"), c(1L, 8L, 9L))
  expect_identical(bounds("[[:space:]]"), c(1L, 8L, 9L))
  # two adjacent non-ASCII characters: one range after libcudf's merge, two items
  expect_identical(bounds("[\u00e0\u00e1]"), c(1L, 1L, 2L))
  # `\W` adds the one range `\n` to the class `\w` shares
  expect_identical(bounds("\\W"), c(1L, 1L, 1L))
  expect_identical(bounds("\\w\\w\\W\\W"), c(2L, 1L, 1L))
})

test_that("libcudf's message is in the reason when it can't compile a pattern", {
  skip_if_no_gpu()
  testthat::local_mocked_bindings(
    gpu_regex_fast_path = function(...) stop("invalid regex pattern: boom at position 3\nsecond line")
  )
  plan <- regex_gpu_plan("a.c", "grepl")
  expect_false(plan$ok)
  expect_match(plan$reason, "libcudf could not compile", fixed = TRUE)
  expect_match(plan$reason, "invalid regex pattern: boom at position 3", fixed = TRUE)
  expect_false(grepl("second line", plan$reason, fixed = TRUE))
})

test_that("the literal exemption holds only for the libcudf releases read", {
  skip_if_no_gpu()
  expect_identical(
    unname(vapply(c("26.02.1", "26.02.0", "26.04.0", "26.10.2", "26.12.0", "27.02.0", "25.12.0", "x", NA),
                  regex_fast_path_release, NA)),
    c(FALSE, FALSE, TRUE, TRUE, TRUE, FALSE, FALSE, FALSE, FALSE))
  # `a{120}` is 121 instructions: a literal, which libcudf 26.10 answers without the kernel
  literal <- strrep("a", 120)
  fp <- gpu_regex_fast_path(literal, FALSE)
  skip_if(is.na(fp$kind), "this libcudf has no regex literal fast path")
  expect_identical(fp$instructions, 121L)
  expect_identical(fp$kind, "LITERAL_ONLY")
  testthat::local_mocked_bindings(regex_fast_path_read = function() TRUE)
  expect_true(regex_gpu_plan(literal, "grepl")$ok)
  expect_true(regex_gpu_plan(literal, "sub", "-")$ok)
  testthat::local_mocked_bindings(regex_fast_path_read = function() FALSE)
  for (fn in c("grepl", "sub", "gsub")) {
    plan <- regex_gpu_plan(literal, fn, if (fn != "grepl") "-")
    expect_false(plan$ok, info = fn)
    expect_match(plan$reason, "2,048", fixed = TRUE, info = fn)
  }
})
