# #330: libcudf's regex kernel copies a compiled program into shared memory
# when it is at most 2,048 bytes, but asks for that shared memory only when it
# is smaller than 2,048 bytes (regexec.cpp compute_shared_memory_size() `<`,
# regex.inl store()/load() `>`). At exactly 2,048 bytes thread 0 writes into a
# buffer of zero bytes. The size is
#   sizeof(reprog_device) + 16 * instructions + 16 * ceiling(start ids / 4)
#   + 16 * classes + 8 * class ranges
# with sizeof(reprog_device) 80 on libcudf 26.02 and 96 on 26.10, and the start
# ids counting the -1 terminator.
#
# Contract: regex_gpu_plan(pattern, fn, replacement) declines (ok = FALSE, a
# reason naming the 2,048-byte size) every pattern whose program can be 2,048
# bytes on 26.02 or 26.10 and that does not take libcudf's literal fast path
# for that function; patterns well away from that size stay on the GPU.
#
# SAFETY: a CUDA memory fault makes the GPU unusable for the process and other
# jobs share it. Nothing here sends a pattern near 2,048 bytes to the GPU: a
# result is collected only after the plan has declined the pattern (so it runs
# on the CPU), or for grepl() when libcudf answers it with a literal fast path
# (no regex kernel). gpu_regex_fast_path() compiles on the host only.

# `^` + k literal characters + `$`: k + 3 instructions (BOL, EOL, END), one
# start id plus the terminator, no class.
p330_plain <- function(instructions) paste0("^", strrep("a", instructions - 3L), "$")

# exactly 2,048 bytes on 26.10 with classes: I = 91, C = L = 20
p330_classes <- paste0("^", strrep("[a-c]", 20), strrep("a", 68), "$")
# exactly 2,048 bytes on 26.10 with `\s` (one class of 8 ranges each): I = 71,
# C = 10, L = 80
p330_spaces <- paste0("^", strrep("\\s", 10), strrep("a", 58), "$")

p330_instructions <- function(pattern) {
  plan <- regex_parse(pattern)
  gpu_regex_fast_path(plan$s, plan$dot)$instructions
}

# one expectation per pattern (so a red run stays under testthat's failure cap)
p330_expect_declined <- function(patterns, fns = c("grepl", "sub", "gsub")) {
  for (pattern in patterns) {
    planned <- character(0)
    for (fn in fns) {
      plan <- regex_gpu_plan(pattern, fn, if (fn != "grepl") "-")
      if (isTRUE(plan$ok) || !grepl("2,048", plan$reason %||% "", fixed = TRUE)) {
        planned <- c(planned, sprintf("%s: %s", fn, plan$reason %||% "planned for the GPU"))
      }
    }
    expect_identical(planned, character(0), info = substr(pattern, 1L, 40L))
  }
}

test_that("the issue's pattern compiles to 121 instructions: 2,048 bytes on libcudf 26.10", {
  skip_if_no_gpu()
  # host compile only, no kernel
  expect_identical(gpu_regex_fast_path(paste0("^", strrep("a", 118), "$"), FALSE)$instructions, 121L)
  # cuplyr's own translation ($ becomes \Z) is the same size
  expect_identical(p330_instructions(p330_plain(121L)), 121L)
  for (i in c(110L, 119L, 120L, 122L, 123L, 130L)) {
    expect_identical(p330_instructions(p330_plain(i)), i, info = i)
  }
  expect_identical(p330_instructions(p330_classes), 91L)
  expect_identical(p330_instructions(p330_spaces), 71L)
})

test_that("a pattern whose program can be 2,048 bytes is declined in every function", {
  skip_if_no_gpu()
  # 2,048 bytes on 26.10 (I = 121) and on 26.02 (I = 122)
  p330_expect_declined(p330_plain(121L))
  p330_expect_declined(p330_plain(122L))
  # classes reach the size with far fewer instructions
  p330_expect_declined(p330_classes)
  p330_expect_declined(p330_spaces)
})

# Each term of the size, pinned by a pattern exactly 2,048 bytes on 26.10:
# nine start leaves (S = 10, three 16-byte blocks of start ids), I = 119
p330_starts <- paste0("a{102}|", paste(letters[2:9], collapse = "|"))
# fifty `\w` share one class with no ranges: I = 120, C = 1, L = 0
p330_word <- paste0("^", strrep("\\w", 50), strrep("a", 67), "$")
# a POSIX class written as nine items that libcudf merges to eight ranges
p330_posix <- paste0("^", strrep("[[:space:]]", 10), strrep("a", 58), "$")
# a keyword list between `\b`s: three start leaves (BOW, BOL, EOL, before the
# capture group), so one block of start ids. Twenty 4-letter words: I = 112,
# 1,904 bytes on 26.10. With one word 9 letters longer: I = 121, 2,048 bytes.
p330_words <- sprintf("wd%02d", 1:20)
p330_keywords <- paste0("\\b(", paste(p330_words, collapse = "|"), ")\\b")
p330_keywords_2048 <- paste0("\\b(", paste(c(p330_words[-20], "wd20abcdefghi"), collapse = "|"), ")\\b")

test_that("every term of the size counts: start ids, shared classes, merged ranges", {
  skip_if_no_gpu()
  expect_identical(p330_instructions(p330_starts), 119L)
  expect_identical(p330_instructions(p330_word), 120L)
  expect_identical(p330_instructions(p330_posix), 71L)
  expect_identical(p330_instructions(p330_keywords), 112L)
  expect_identical(p330_instructions(p330_keywords_2048), 121L)
  p330_expect_declined(p330_starts, "grepl")
  p330_expect_declined(c(p330_word, p330_posix))
  p330_expect_declined(p330_keywords_2048, "grepl")
  # a keyword list well below the size stays on the GPU (plan only)
  p265_expect_plan(p330_keywords, TRUE)
})

test_that("patterns well away from 2,048 bytes stay on the GPU", {
  skip_if_no_gpu()
  p265_expect_plan(c(p330_plain(110L), p330_plain(115L), p330_plain(130L), p330_plain(140L)),
                   TRUE, c("grepl", "sub", "gsub"))
  # the classes example with ten classes fewer, or ten more
  p265_expect_plan(c(paste0("^", strrep("[a-c]", 10), strrep("a", 68), "$"),
                     paste0("^", strrep("[a-c]", 30), strrep("a", 68), "$")),
                   TRUE, c("grepl", "sub", "gsub"))
  # ordinary short patterns
  p265_expect_plan(c("a.c", "^[A-Z][a-z]+, [A-Z]{2} [0-9]{5}$", "\\bfoo\\b", "foo|bar|baz"), TRUE)
})

test_that("a pattern libcudf answers without the regex kernel stays on the GPU", {
  skip_if_no_gpu()
  # libcudf 26.02 has no literal fast path (#373): every pattern runs the kernel there
  if (is.na(gpu_regex_fast_path("abc", FALSE)$kind)) skip("this libcudf has no regex literal fast path")
  starts <- paste0("^", strrep("a", 119))   # 121 instructions, STARTS_WITH
  ends <- paste0(strrep("a", 119), "$")     # 121 instructions, ENDS_WITH
  literal <- strrep("a", 120)               # 121 instructions, LITERAL_ONLY
  expect_identical(p330_instructions(starts), 121L)
  expect_identical(gpu_regex_fast_path(regex_parse(starts)$s, FALSE)$kind, "STARTS_WITH")
  expect_identical(gpu_regex_fast_path(regex_parse(ends)$s, FALSE)$kind, "ENDS_WITH")
  expect_identical(gpu_regex_fast_path(literal, FALSE)$kind, "LITERAL_ONLY")
  p265_expect_plan(c(starts, ends, literal), TRUE, "grepl")
  p265_expect_plan(literal, TRUE, c("sub", "gsub"))
  # replace_re() has only the LITERAL_ONLY fast path: an anchored one runs the kernel
  p330_expect_declined(c(starts, ends), c("sub", "gsub"))
  # contains()/starts_with()/ends_with() run, not the regex kernel
  d <- data.frame(s = c(strrep("a", 125), paste0("b", strrep("a", 119)), "a", NA))
  for (p in c(starts, ends, literal)) {
    if (!isTRUE(regex_gpu_plan(p, "grepl")$ok)) next
    kind <- gpu_regex_fast_path(regex_parse(p)$s, FALSE)$kind
    if (!kind %in% c("LITERAL_ONLY", "STARTS_WITH", "ENDS_WITH")) next
    p265_check(d, function(t) mutate(t, y = grepl(p, s)), "gpu", info = kind)
  }
})

test_that("a declined pattern gives R's result on the CPU, eager and lazy", {
  skip_if_no_gpu()
  long <- strrep("a", 118)
  d <- data.frame(s = c(long, paste0(long, "a"), paste0("x", long), "", NA,
                        strrep("a", 117), paste0(strrep("b", 20), strrep("a", 68))))
  cases <- list(
    list(p = p330_plain(121L), fns = c("grepl", "sub", "gsub")),
    list(p = p330_plain(122L), fns = c("grepl", "sub", "gsub")),
    list(p = p330_classes, fns = c("grepl", "sub", "gsub")),
    list(p = p330_spaces, fns = c("grepl", "sub", "gsub"))
  )
  on_gpu <- character(0)
  for (case in cases) {
    p <- case$p
    for (fn in case$fns) {
      # never collect a pattern the plan would send to the GPU
      plan <- regex_gpu_plan(p, fn, if (fn != "grepl") "<>")
      if (isTRUE(plan$ok)) {
        on_gpu <- c(on_gpu, sprintf("%s(%s)", fn, substr(p, 1L, 30L)))
        next
      }
      pipeline <- switch(fn,
        grepl = function(t) mutate(t, y = grepl(p, s)),
        sub = function(t) mutate(t, y = sub(p, "<>", s)),
        gsub = function(t) mutate(t, y = gsub(p, "<>", s))
      )
      p265_check(d, pipeline, "cpu", info = paste(fn, substr(p, 1L, 30L)))
    }
  }
  # in filter() too
  if (!isTRUE(regex_gpu_plan(p330_plain(121L), "grepl")$ok)) {
    p265_check(d, function(t) filter(t, grepl(p330_plain(121L), s)), "cpu")
  }
  # still planned for the GPU: not collected
  expect_identical(on_gpu, character(0))
})

test_that("the CSV reader's own patterns are far from 2,048 bytes", {
  skip_if_no_gpu()
  # every regex io_csv.cpp compiles; only the decimal mark ([.] or [,]) and the
  # one-character quote vary, so no user input can make one longer. Upper bound
  # of the size: 96 + 16 * (I + 1 + C) + 8 * L, where C counts the brackets and
  # L the characters inside them; each pattern has at most 3 start ids.
  csv <- c(
    "^-?[0-9]+$",
    "^[+-]?(?:[0-9]+[.]?[0-9]*|[.][0-9]+)(?:[eEsSfFdDlL][+-]?[0-9]*)?$",
    "^[+-]?(?:[0-9]+[,]?[0-9]*|[,][0-9]+)(?:[eEsSfFdDlL][+-]?[0-9]*)?$",
    "^[+-]?(?:[iI][nN][fF]|[nN][aA][nN])$",
    "^([+-]?)([0-9]*)(?:[.]([0-9]*))?(?:[eEsSfFdDlL]([+-]?)([0-9]*))?$",
    "^[+-]?[nN][aA][nN]$",
    "^-",
    "^[0-9]{4}[-/][0-9]{2}[-/][0-9]{2}$",
    paste0("^([0-9]{4})-([0-9]{2})-([0-9]{2})(?:[T ]([0-9]{2})(?::([0-9]{2})(?::([0-9]{2})",
           "(?:[.]([0-9]+))?)?)?)?(Z|[+-][0-9]{2}(?::?[0-9]{2})?)?$"),
    "^(?:([+-])([0-9]{2}):?([0-9]{2})?)?$",
    "^[ \\t]+$",
    "\"(\"?)", "\"", "'('?)", "'"
  )
  for (p in csv) {
    i <- gpu_regex_fast_path(p, FALSE)$instructions
    bodies <- regmatches(p, gregexpr("\\[[^]]*\\]", p))[[1L]]
    bound <- 96 + 16 * (i + 1 + length(bodies)) + 8 * sum(nchar(bodies) - 2L)
    expect_lt(bound, 2048 - 256, label = p)
  }
})
