# Acceptance tests for #266 (with #265): grepl(), sub() and gsub() patterns
# give R's rows and strings on a tbl_gpu, or run on the CPU with the fallback
# notice. Each case also pins where it runs, so a later change can't move it
# silently.
#
# Contract (base R's default engine, TRE, POSIX extended syntax):
# - `.` matches a newline; `$` matches only at the end of the string;
# - `\\d` is 0-9 only and `\\s` R's own whitespace set (not U+00A0);
# - POSIX classes match; `[:digit:]`, `[:xdigit:]`, `[:space:]`, `[:blank:]` and
#   `[:cntrl:]` have exact GPU forms and stay on the GPU, the classes with
#   large non-ASCII sets (`[:alpha:]`, `[:punct:]`, ...) run on the CPU;
# - a backslash inside a bracket expression is a literal backslash;
# - `\\<`, `\\>` and back-references in the pattern run on the CPU;
# - sub()/gsub() take the leftmost-longest match: `|`, groups, lazy
#   quantifiers and patterns that can match the empty string run on the CPU,
#   and so does gsub() with `\\b`/`\\B`; grepl() keeps all of them on the GPU;
# - a pattern R rejects raises R's error (wrapped by dplyr) when the verb is
#   called, eager or lazy.

p265p_df <- data.frame(
  s = c("a1", "b", "x y", "end.", NA, "", "tab\there", "\u00e9 \u00fc", "nb\u00a0sp",
        "em\u2003sp", "\u0663", "a\nb", "ab\n", "the cat", "concat", "aa",
        "abcab", "back\\slash", "d", "AbC 12", "\u00c9t\u00e9!", "ctl\001x"),
  g = rep(c(1L, 2L, 3L), length.out = 22L),
  stringsAsFactors = FALSE
)

p265p_where <- function(df, pipeline, lazy) {
  reasons <- character(0)
  withCallingHandlers(
    collect(pipeline(tbl_gpu(df, lazy = lazy))),
    cuplyr_cpu_fallback = function(cnd) {
      reasons <<- c(reasons, if (is.null(cnd$reason)) NA_character_ else cnd$reason)
    }
  )
  list(where = if (length(reasons)) "cpu" else "gpu", reasons = reasons)
}

p265p_expect_ran <- function(pipeline, where, info = NULL, df = p265p_df) {
  for (lazy in c(FALSE, TRUE)) {
    got <- p265p_where(df, pipeline, lazy)
    label <- paste(c(info, if (lazy) "lazy" else "eager"), collapse = " / ")
    expect_identical(got$where, where, info = label)
    if (identical(where, "cpu") && length(got$reasons)) {
      expect_false(any(grepl("not in this form here", got$reasons, fixed = TRUE)),
                   info = paste(label, "/ reason:", paste(got$reasons, collapse = " | ")))
    }
  }
}

p265p_same <- function(pipeline, info = NULL, df = p265p_df) {
  expect_same_as_dplyr(df, pipeline, info = info)
  expect_same_as_dplyr_lazy(df, pipeline, info = info)
}

# One check per pattern in mutate() (grepl, sub, gsub), filter() and grouped
# mutate(): same values as dplyr, and run where `where` says.
p265p_case <- function(pattern, where_grepl, where_sub, where_gsub = where_sub,
                       replacement = "<>") {
  info <- encodeString(pattern, quote = '"')
  p265p_same(function(t) mutate(t, y = grepl(!!pattern, s)), info = paste("grepl", info))
  p265p_same(function(t) filter(t, grepl(!!pattern, s)), info = paste("filter grepl", info))
  p265p_same(function(t) mutate(t, y = sub(!!pattern, !!replacement, s)), info = paste("sub", info))
  p265p_same(function(t) mutate(t, y = gsub(!!pattern, !!replacement, s)), info = paste("gsub", info))
  p265p_same(function(t) t |> group_by(g) |> mutate(y = gsub(!!pattern, !!replacement, s)),
             info = paste("grouped gsub", info))
  p265p_expect_ran(function(t) mutate(t, y = grepl(!!pattern, s)), where_grepl,
                   info = paste("grepl", info))
  p265p_expect_ran(function(t) filter(t, grepl(!!pattern, s)), where_grepl,
                   info = paste("filter grepl", info))
  p265p_expect_ran(function(t) mutate(t, y = sub(!!pattern, !!replacement, s)), where_sub,
                   info = paste("sub", info))
  p265p_expect_ran(function(t) mutate(t, y = gsub(!!pattern, !!replacement, s)), where_gsub,
                   info = paste("gsub", info))
}

# --- the issue's examples --------------------------------------------------

test_that("the issue's examples give dplyr's results", {
  skip_if_no_gpu()
  d <- data.frame(s = c("a1", "b", "x y", "end."))
  p265p_same(df = d, function(t) {
    mutate(t, digit = grepl("[[:digit:]]", s), punct = grepl("[[:punct:]]", s),
           sp = gsub("[[:space:]]", "_", s))
  })
  p265p_same(df = d, function(t) filter(t, grepl("^[[:alpha:]]+$", s)))
  w <- data.frame(s = c("the cat", "concat", "aa"))
  p265p_same(df = w, function(t) {
    mutate(t, start = grepl("\\<cat", s), end = grepl("the\\>", s),
           b = grepl("\\bcat\\b", s), rep = grepl("(a)\\1", s))
  })
  n <- data.frame(s = c("a\nb", "ab\n"))
  p265p_same(df = n, function(t) mutate(t, dot = grepl("a.b", s), end = grepl("b$", s), y = sub("b$", "X", s)))
  a <- data.frame(s = "abcab")
  p265p_same(df = a, function(t) mutate(t, first = sub("a|ab", "X", s), all = gsub("a|ab", "X", s)))
  e <- data.frame(s = c("abc", ""))
  p265p_same(df = e, function(t) mutate(t, first = sub("", "-", s), all = gsub("", "-", s)))
})

# --- POSIX classes ----------------------------------------------------------

test_that("POSIX classes with an exact GPU form match R and stay on the GPU", {
  skip_if_no_gpu()
  for (p in c("[[:digit:]]", "[[:xdigit:]]+", "[[:space:]]", "[[:blank:]]", "[[:cntrl:]]",
              "[^[:digit:]]", "[^[:space:][:digit:]]+", "[[:digit:]x.-]", "^[[:space:]]*$",
              "[[:digit:]][[:space:]]?")) {
    # "^[[:space:]]*$" can match the empty string: sub()/gsub() run on the CPU
    nullable <- grepl(p, "")
    p265p_case(p, where_grepl = "gpu", where_sub = if (nullable) "cpu" else "gpu")
  }
})

test_that("each translated class matches R on every one of its members and neighbours", {
  skip_if_no_gpu()
  cps <- c(0x01:0x7f, 0x80:0xa0, 0x1680, 0x1c, 0x85, 0x2000:0x200b, 0x2028, 0x2029, 0x202f,
           0x205f, 0x3000, 0x0660:0x0669, 0x00b2, 0x00b9, 0x00e9, 0xff10)
  d <- data.frame(s = intToUtf8(cps, multiple = TRUE), stringsAsFactors = FALSE)
  for (k in c("digit", "xdigit", "space", "blank", "cntrl")) {
    pos <- sprintf("[[:%s:]]", k)
    neg <- sprintf("[^[:%s:]]", k)
    p265p_same(df = d, function(t) mutate(t, y = grepl(!!pos, s), n = grepl(!!neg, s)), info = k)
    p265p_expect_ran(df = d, function(t) mutate(t, y = grepl(!!pos, s), n = grepl(!!neg, s)), "gpu",
                     info = k)
  }
})

test_that("POSIX classes with large non-ASCII sets run on the CPU", {
  skip_if_no_gpu()
  for (p in c("[[:alpha:]]", "^[[:alpha:]]+$", "[[:alnum:]]", "[[:upper:]]", "[[:lower:]]",
              "[[:punct:]]", "[[:print:]]", "[[:graph:]]", "[^[:alpha:]]", "[[:alpha:][:digit:]]")) {
    p265p_case(p, where_grepl = "cpu", where_sub = "cpu")
  }
})

test_that("a backslash inside a bracket expression is a literal backslash", {
  skip_if_no_gpu()
  for (p in c("[\\d]", "[\\w]", "[\\s,]", "[^\\]")) {
    p265p_case(p, where_grepl = "gpu", where_sub = "gpu")
  }
})

# --- escapes, newlines, anchors ---------------------------------------------

test_that("\\d is 0-9 and \\s is R's whitespace set, on the GPU", {
  skip_if_no_gpu()
  # superscripts and other-script digits are not \\d in R (the main data
  # leaves them out: R's \\w and the GPU's differ on U+00B2, a known gap)
  dd <- data.frame(s = c("x\u00b2", "\u00b9", "\u0663", "\uff13", "7", NA, "a\nb", "nb\u00a0sp",
                         "\u0085x", "\u2007", "\u202f", "\u001c"))
  for (p in c("\\d", "\\D", "[0-9]\\d*", "\\s", "\\S", "x\\D", "a\\Db")) {
    info <- encodeString(p, quote = '"')
    p265p_same(df = dd, function(t) mutate(t, y = grepl(!!p, s), z = gsub(!!p, "<>", s)), info = info)
    p265p_expect_ran(df = dd, function(t) mutate(t, y = grepl(!!p, s), z = gsub(!!p, "<>", s)), "gpu",
                     info = info)
  }
  for (p in c("\\d", "\\d+", "\\D", "\\s", "\\s+", "\\S+", "^\\S+$")) {
    p265p_case(p, where_grepl = "gpu", where_sub = "gpu")
  }
})

test_that("`.` matches a newline and `$` matches only at the end, on the GPU", {
  skip_if_no_gpu()
  for (p in c("a.b", "b$", "^ab$", "a.", "\\W", "a\\Wb", "^$", "\\n", "b\\n$", "[^x]b$")) {
    p265p_case(p, where_grepl = "gpu", where_sub = if (identical(p, "^$")) "cpu" else "gpu")
  }
  # `.*` over a newline, as in the issue
  p265p_same(function(t) mutate(t, y = sub(".+", "X", s), z = gsub("b.", "X", s)))
  p265p_expect_ran(function(t) mutate(t, y = sub(".+", "X", s), z = gsub("b.", "X", s)), "gpu")
})

test_that("plain patterns stay on the GPU with R's results", {
  skip_if_no_gpu()
  for (p in c("a", "cat", "\\w+", "\\bcat\\b", "a{2}", "a{1,2}", "[a-c]+", "[]a]", "[^]a]",
              "\\.", "end\\.$", "^the", "[|]", "a\\|b", "\\{", "x\\+")) {
    p265p_case(p, where_grepl = "gpu", where_sub = "gpu",
               where_gsub = if (grepl("\\b", p, fixed = TRUE)) "cpu" else "gpu")
  }
})

test_that("escapes R reads as literals but the GPU would not, and {,m}, run on the CPU", {
  skip_if_no_gpu()
  for (p in c("\\A", "\\Z", "b\\Z", "\\y", "\\v")) {
    p265p_case(p, where_grepl = "cpu", where_sub = "cpu")
  }
  # an interval with no lower bound: TRE reads a{,1} as exactly one and a{,2}
  # as a{0,3}, so it runs on the CPU
  p265p_case("a{,2}b", where_grepl = "cpu", where_sub = "cpu")
  v <- data.frame(s = c("b", "ba", "baa", "baaa", "baaaa", NA))
  for (p in c("^ba{,1}$", "^ba{,2}$", "^b(a){,2}$")) {
    p265p_same(df = v, function(t) mutate(t, y = grepl(!!p, s), z = sub(!!gsub("[$^]", "", p), "<>", s)),
               info = p)
    p265p_expect_ran(df = v, function(t) mutate(t, y = grepl(!!p, s)), "cpu", info = p)
  }
})

test_that("counted repetitions of negated classes run on the CPU (R's result depends on other rows)", {
  skip_if_no_gpu()
  # TRE switches to its wide-character matcher when any element is non-ASCII,
  # and that matcher answers "\\S{2}" differently: the result for "a b" depends
  # on whether the column (or the group) holds an accented letter
  dw <- data.frame(s = c("a b", "a\n", "ab", " 1", "\u00e9", "x y"), g = c(1L, 1L, 1L, 2L, 2L, 2L))
  for (p in c("\\S{2}", "\\D{2}", "\\W{2}", "[^[:space:]]{2}", "(\\S){2}")) {
    info <- encodeString(p, quote = '"')
    p265p_same(df = dw, function(t) mutate(t, y = grepl(!!p, s), z = sub(!!p, "<>", s)), info = info)
    p265p_same(df = dw, function(t) t |> group_by(g) |> mutate(y = grepl(!!p, s)), info = info)
    p265p_same(df = dw, function(t) filter(t, grepl(!!p, s)), info = info)
    p265p_expect_ran(df = dw, function(t) mutate(t, y = grepl(!!p, s)), "cpu", info = info)
  }
})

test_that("\\<, \\> and back-references in the pattern run on the CPU", {
  skip_if_no_gpu()
  for (p in c("\\<cat", "the\\>", "\\<c", "(a)\\1", "([a-z])\\1", "(.)(.)\\2\\1")) {
    p265p_case(p, where_grepl = "cpu", where_sub = "cpu")
  }
})

# --- where the match is: sub()/gsub() ---------------------------------------

test_that("alternation: grepl() on the GPU, sub()/gsub() on the CPU", {
  skip_if_no_gpu()
  for (p in c("a|ab", "ab|a", "^\\s+|\\s+$", "cat|concat", "(a|b)c")) {
    p265p_case(p, where_grepl = "gpu", where_sub = "cpu")
  }
})

test_that("groups in sub()/gsub() run on the CPU; grepl() keeps them on the GPU", {
  skip_if_no_gpu()
  # TRE misses the leftmost match of this one: R gives "b<>", not "<>ba"
  b <- data.frame(s = c("bbba", "abbba", "bbbab", NA))
  p265p_same(df = b, function(t) mutate(t, y = sub("(b[ab]a?)a*", "<>", s)))
  for (p in c("(ab)+", "(b[ab]a?)a*", "a?(ab)?b", "(\\w+)@")) {
    p265p_case(p, where_grepl = "gpu", where_sub = "cpu")
  }
})

test_that("lazy quantifiers: grepl() on the GPU, sub()/gsub() on the CPU", {
  skip_if_no_gpu()
  for (p in c("a+?", "b.*?c", "[ab]{1,2}?b")) {
    p265p_case(p, where_grepl = "gpu", where_sub = "cpu")
  }
})

test_that("patterns that can match the empty string run on the CPU in sub()/gsub()", {
  skip_if_no_gpu()
  for (p in c("", "b*", "b?", "x*", "^", "$", "\\b", "a*b?")) {
    p265p_case(p, where_grepl = "gpu", where_sub = "cpu", replacement = "-")
  }
})

test_that("gsub() with \\b or \\B runs on the CPU; sub() and grepl() stay on the GPU", {
  skip_if_no_gpu()
  for (p in c("\\ba", "\\Ba", "\\b\\w", "a\\b", "\\bcat\\b")) {
    p265p_case(p, where_grepl = "gpu", where_sub = "gpu", where_gsub = "cpu")
  }
})

test_that("a quantified group that can match the empty string runs on the CPU", {
  skip_if_no_gpu()
  # cuDF rejects "(b?)*b" (and a larger one overflows its compiler)
  for (p in c("(b?)*b", "(a*)+c", "(x|)+a")) {
    p265p_case(p, where_grepl = "cpu", where_sub = "cpu")
  }
})

# --- errors -----------------------------------------------------------------

p265p_err_at_verb <- function(x, pipeline) {
  tryCatch(
    suppressWarnings(suppressMessages({
      pipeline(x)
      NULL
    })),
    error = function(e) e
  )
}

p265p_same_error <- function(df, pipeline, info = NULL) {
  cpu <- p265p_err_at_verb(tibble::as_tibble(df), pipeline)
  expect_true(inherits(cpu, "error"), info = paste(info, "dplyr itself errors"))
  if (!inherits(cpu, "error")) {
    return(invisible())
  }
  for (lazy in c(FALSE, TRUE)) {
    mode <- paste(c(info, if (lazy) "lazy" else "eager"), collapse = " / ")
    gpu <- p265p_err_at_verb(tbl_gpu(df, lazy = lazy), pipeline)
    expect_true(inherits(gpu, "error"), info = sprintf("GPU side errors at the verb (%s)", mode))
    if (!inherits(gpu, "error")) next
    expect_identical(class(gpu), class(cpu), info = sprintf("class (%s): %s", mode, conditionMessage(gpu)))
    expect_identical(class(gpu$parent), class(cpu$parent), info = sprintf("parent class (%s)", mode))
    expect_identical(conditionMessage(gpu), conditionMessage(cpu), info = sprintf("message (%s)", mode))
  }
  invisible(cpu)
}

test_that("a pattern R rejects raises R's error when the verb is called", {
  skip_if_no_gpu()
  e <- data.frame(s = c("abc", ""), g = c(1L, 2L))
  for (p in c("(a", "[a", "a{2,1}", "x+*", "a**", "\\", "[[:nope:]]")) {
    p265p_same_error(e, function(t) mutate(t, y = grepl(!!p, s)), info = paste("grepl", p))
    p265p_same_error(e, function(t) mutate(t, y = sub(!!p, "-", s)), info = paste("sub", p))
    p265p_same_error(e, function(t) filter(t, grepl(!!p, s)), info = paste("filter", p))
  }
  p265p_same_error(e, function(t) t |> group_by(g) |> mutate(y = gsub("(a", "-", s)), info = "grouped")
  p265p_same_error(e, function(t) mutate(t, y = gsub("", "-", s, fixed = TRUE)), info = "fixed empty gsub")
  p265p_same_error(e, function(t) mutate(t, y = sub("", "-", s, fixed = TRUE)), info = "fixed empty sub")
  # grepl("", fixed = TRUE) is not an error in R: TRUE except NA
  p265p_same(function(t) mutate(t, y = grepl("", s, fixed = TRUE)))
})

test_that("cuplyr.fallback = 'error' raises for a regex that needs the CPU, at the verb", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  for (lazy in c(FALSE, TRUE)) {
    expect_error(mutate(tbl_gpu(p265p_df, lazy = lazy), y = grepl("[[:alpha:]]", s)),
                 class = "cuplyr_error_fallback", info = if (lazy) "lazy" else "eager")
    expect_error(filter(tbl_gpu(p265p_df, lazy = lazy), sub("a|ab", "X", s) == "Xcab"),
                 class = "cuplyr_error_fallback", info = if (lazy) "lazy" else "eager")
  }
})

# --- shapes -----------------------------------------------------------------

test_that("zero-row and all-NA inputs", {
  skip_if_no_gpu()
  d0 <- p265p_df[0, ]
  dna <- data.frame(s = c(NA_character_, NA_character_), g = 1:2)
  for (d in list(d0, dna)) {
    p265p_same(df = d, function(t) {
      mutate(t, a = grepl("[[:digit:]]", s), b = gsub("\\s", "_", s), c = sub("a|b", "X", s),
             e = grepl("a.b$", s))
    })
  }
})

test_that("explain() prints the pattern and the replacement as written", {
  skip_if_no_gpu()
  q <- tbl_gpu(p265p_df, lazy = TRUE) |>
    mutate(y = grepl("\\d+$", s), z = gsub("[[:space:]]", "\\\\", s))
  out <- paste(capture.output(explain(q)), collapse = "\n")
  expect_match(out, 'grepl("\\\\d+$", s)', fixed = TRUE)
  expect_match(out, 'gsub("[[:space:]]", "\\\\\\\\", s)', fixed = TRUE)
})
