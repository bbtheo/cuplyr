# #265/#266: the pattern scanner that decides, from the
# pattern text alone, whether grepl()/sub()/gsub() can run on the GPU.
#
# Contract: `regex_gpu_plan(pattern, fn, replacement = NULL)` (internal),
# `fn` one of "grepl", "sub", "gsub", for fixed = FALSE. It returns a list
# whose `ok` is TRUE when the GPU gives R's result for every input, and FALSE
# (with a one-sentence `reason`) otherwise. It must respect escapes and bracket
# expressions; a false "ok" returns wrong data, a false "not ok" only costs speed.
# The seeded differential tests below compare generated GPU-eligible patterns
# with R on a small alphabet that includes a newline.

p265s_fns <- c("grepl", "sub", "gsub")

test_that("escapes and bracket expressions are read as R reads them", {
  skip_if_no_gpu()
  # literal backslash then 1, not a back-reference; inside a bracket expression
  # nothing is a back-reference
  p265_expect_plan(c("\\\\1", "[\\1]"), TRUE)
  p265_expect_plan(c("a\\\\1", "[|]", "a\\|b", "[(]", "[]|]"), TRUE, "sub")
  # (and a POSIX class inside a larger class)
  p265_expect_plan(c("[|]", "[^]|]", "[[:digit:]x.-]", "[^[:space:][:digit:]]"), TRUE, "gsub")
  p265_expect_plan("[[:punct:]x]", FALSE, "sub")
  p265_expect_plan(c(
    "[a[:alpha:]]",
    # back-references and word anchors
    "(a)\\1", "(a)\\\\\\1", "\\<a", "a\\>",
    # escapes R reads as literals
    "\\A", "\\Z", "\\y", "\\v",
    # collating elements and equivalence classes
    "[[.a.]]", "[[=a=]]",
    "(?i)a"
  ), FALSE)
})

test_that("plain patterns are ok in every function", {
  skip_if_no_gpu()
  p265_expect_plan(c("abc", "\\d+", "\\s+$", "^\\s+", "\\w+", "[0-9]{2,}", "end\\.$",
                     "[[:digit:]]+", "[[:space:]]", "\\.", "x\\+", "\u00e9+", "a.b", "[^x]"),
                   TRUE, p265s_fns)
})

test_that("rules for sub()/gsub() only", {
  skip_if_no_gpu()
  only_grepl <- c("a|ab", "(ab)", "(ab)+", "a+?", "b.*?c", "", "b*", "x?", "^", "$", "^$", "\\b")
  p265_expect_plan(only_grepl, TRUE, "grepl")
  p265_expect_plan(only_grepl, FALSE, c("sub", "gsub"))
  # word boundaries: gsub() only
  boundaries <- c("\\ba", "\\Ba", "a\\b", "\\bcat\\b")
  p265_expect_plan(boundaries, TRUE, "sub")
  p265_expect_plan(boundaries, FALSE, "gsub")
})

test_that("the replacement: back-references need the CPU, escapes don't", {
  skip_if_no_gpu()
  for (r in c("\\1", "<\\9>")) p265_expect_plan("b", FALSE, c("sub", "gsub"), replacement = r)
  for (r in c("\\\\", "\\\\1", "\\x", "$1&")) p265_expect_plan("b", TRUE, c("sub", "gsub"), replacement = r)
})

test_that("patterns that would break cuDF never reach it", {
  skip_if_no_gpu()
  p265_expect_plan(c(
    # a quantified group that can match the empty string: a cuDF error, or a
    # C stack overflow while compiling
    "(b?)*b", "([ab]*[^a]*|b?)*b+",
    # repetitions that expand past the engine's limits (an illegal memory access)
    "(a{255}){255}", "((a{20}){20}){20}",
    # patterns R rejects
    "(a", "\\", "x+*"
  ), FALSE, p265s_fns)
  p265_expect_plan(c("(ab){3}", "a{255}"), TRUE)
})

test_that("an interval with no lower bound runs on the CPU", {
  skip_if_no_gpu()
  # TRE reads a{,1} as exactly one and a{,2} as a{0,3}
  p265_expect_plan(c("a{,2}b", "^ba{,1}$", "b(a){,2}", "[ab]{,3}c"), FALSE, p265s_fns)
})

test_that("counted repetitions of negated classes run on the CPU", {
  skip_if_no_gpu()
  # R's TRE gives a row a different answer when another element of the vector
  # is non-ASCII: grepl("\\S{2}", c("a b", "\u00e9"))[1] is TRUE, alone FALSE
  p265_expect_plan(c("\\S{2}", "\\S{2,}", "x\\S{1,3}", "\\D{2}", "\\W{2}", "[^[:space:]]{2}",
                     "[^[:digit:]x]{2}", "(\\S){2}", "(a\\S){1,2}b"), FALSE, p265s_fns)
  p265_expect_plan(c("\\S+", "[^ ]{2}", "\\w{2}", "\\s{2}", "[^ab]{2,}"), TRUE, p265s_fns)
})

# --- seeded differential tests ------------------------------------------------

p265s_strings <- function() {
  # "\u00e9" switches TRE to its wide-character mode for the whole vector
  chars <- c("a", "b", " ", "1", "\n", "\u00e9")
  out <- ""
  for (n in 1:4) {
    out <- c(out, apply(expand.grid(rep(list(chars), n), stringsAsFactors = FALSE), 1, paste,
                        collapse = ""))
  }
  c(out, NA)
}

p265s_atoms <- c("a", "b", ".", "[ab]", "[^a]", "\\w", "\\s", "\\d", "[[:digit:]]",
                 "[[:space:]]", " ", "\\S", "\\D")
p265s_quants <- c("", "?", "*", "+", "{1,2}", "{2}", "{2,}")
# A counted repetition of these depends on the other rows in R (see "counted
# repetitions of negated classes" above), so it runs on the CPU: the generators
# leave it out.
p265s_counted_cpu <- function(atoms, quants) any(atoms %in% c("\\S", "\\D") & startsWith(quants, "{"))

# Greedy single-character sequences with anchors: the sub()/gsub() class that
# must stay on the GPU. At least one atom is required, so none matches "".
p265s_gen_sub <- function(n) {
  out <- character(0)
  while (length(out) < n) {
    k <- sample(1:4, 1)
    q <- sample(p265s_quants, k, replace = TRUE)
    if (all(q %in% c("?", "*"))) next
    a <- sample(p265s_atoms, k, replace = TRUE)
    if (p265s_counted_cpu(a, q)) next
    p <- paste0(a, q, collapse = "")
    if (runif(1) < 0.25) p <- paste0("^", p)
    if (runif(1) < 0.25) p <- paste0(p, "$")
    out <- unique(c(out, p))
  }
  out
}

# grepl() patterns with groups, alternation and lazy quantifiers; every group
# body and every alternative needs at least one character.
p265s_gen_grepl <- function(n) {
  seq1 <- function() {
    repeat {
      k <- sample(1:3, 1)
      q <- sample(p265s_quants, k, replace = TRUE)
      q[sample(k, 1)] <- sample(c("", "+", "{1,2}"), 1)
      a <- sample(p265s_atoms, k, replace = TRUE)
      if (!p265s_counted_cpu(a, q)) break
    }
    lazy <- q != "" & runif(k) < 0.3
    q[lazy] <- paste0(q[lazy], "?")
    paste0(a, q, collapse = "")
  }
  out <- character(0)
  while (length(out) < n) {
    body <- seq1()
    if (runif(1) < 0.4) body <- paste0(body, "|", seq1())
    gq <- sample(c("", "?", "*", "+", "{1,2}"), 1)
    if (gq == "{1,2}" && grepl("\\\\[SD]", body)) gq <- "+"
    p <- if (runif(1) < 0.5) paste0("(", body, ")", gq) else body
    if (runif(1) < 0.5) p <- paste0(seq1(), p)
    if (runif(1) < 0.2) p <- paste0("^", p)
    if (runif(1) < 0.2) p <- paste0(p, "$")
    out <- unique(c(out, p))
  }
  out
}

# Each call gives R's own result on the GPU, eager and lazy. The calls that
# differ are named in one comparison, so a broad failure stays fast to report.
p265s_expect_like_r <- function(calls) {
  names(calls) <- paste0("c", seq_along(calls))
  d <- data.frame(s = p265s_strings())
  want <- lapply(calls, eval, d)
  for (lazy in c(FALSE, TRUE)) {
    got <- run_notices(function(t) mutate(t, !!!calls), d, lazy)
    expect_length(got$cpu, 0L)
    differ <- calls[!vapply(names(calls), function(nm) identical(got$value[[nm]], want[[nm]]), logical(1))]
    expect_identical(unname(vapply(differ, rlang::expr_text, character(1))), character(),
                     info = sprintf("lazy = %s", lazy))
  }
}

test_that("generated sub()/gsub() patterns match R on the GPU", {
  skip_if_no_gpu()
  pats <- withr::with_seed(265, p265s_gen_sub(120))
  p265s_expect_like_r(c(
    lapply(pats, function(p) rlang::expr(sub(!!p, "<>", s))),
    lapply(pats, function(p) rlang::expr(gsub(!!p, "<>", s)))
  ))
})

test_that("generated grepl() patterns match R on the GPU", {
  skip_if_no_gpu()
  pats <- withr::with_seed(266, p265s_gen_grepl(150))
  p265s_expect_like_r(lapply(pats, function(p) rlang::expr(grepl(!!p, s))))
})
