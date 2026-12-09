# Acceptance tests for #265/#266: the pattern scanner that decides, from the
# pattern text alone, whether grepl()/sub()/gsub() can run on the GPU.
#
# Contract: `regex_gpu_plan(pattern, fn, replacement = NULL)` (internal),
# `fn` one of "grepl", "sub", "gsub", for fixed = FALSE. It returns a list
# whose `ok` is TRUE when the GPU gives R's result for every input, and FALSE
# (with a one-sentence `reason`) otherwise. It must respect escapes and bracket
# expressions; a false "ok" returns wrong data, a false "not ok" only costs speed.
# The seeded differential tests below compare generated GPU-eligible patterns
# with R on a small alphabet that includes a newline.

p265s_plan <- function(pattern, fn = "grepl", replacement = NULL) {
  if (fn == "grepl") regex_gpu_plan(pattern, fn) else regex_gpu_plan(pattern, fn, replacement)
}

p265s_expect_ok <- function(pattern, fn = "grepl", replacement = if (fn != "grepl") "-") {
  plan <- p265s_plan(pattern, fn, replacement)
  expect_true(isTRUE(plan$ok),
              info = sprintf("%s(%s, %s): %s", fn, encodeString(pattern, quote = '"'),
                             encodeString(as.character(replacement %||% ""), quote = '"'),
                             paste(plan$reason, collapse = " ")))
}

p265s_expect_cpu <- function(pattern, fn = "grepl", replacement = if (fn != "grepl") "-") {
  plan <- p265s_plan(pattern, fn, replacement)
  label <- sprintf("%s(%s, %s)", fn, encodeString(pattern, quote = '"'),
                   encodeString(as.character(replacement %||% ""), quote = '"'))
  expect_false(isTRUE(plan$ok), info = label)
  expect_true(is.character(plan$reason) && length(plan$reason) == 1L && nzchar(plan$reason),
              info = paste(label, "has a reason"))
}

test_that("escapes and bracket expressions are read as R reads them", {
  skip_if_no_gpu()
  # literal backslash then 1, not a back-reference
  p265s_expect_ok("\\\\1")
  p265s_expect_ok("a\\\\1", "sub")
  # inside a bracket expression nothing is a back-reference or alternation
  p265s_expect_ok("[\\1]")
  p265s_expect_ok("[|]", "sub")
  p265s_expect_ok("[|]", "gsub")
  p265s_expect_ok("a\\|b", "sub")
  p265s_expect_ok("[(]", "sub")
  p265s_expect_ok("[]|]", "sub")
  p265s_expect_ok("[^]|]", "gsub")
  # a POSIX class inside a larger class
  p265s_expect_ok("[[:digit:]x.-]", "gsub")
  p265s_expect_ok("[^[:space:][:digit:]]", "gsub")
  p265s_expect_cpu("[a[:alpha:]]")
  p265s_expect_cpu("[[:punct:]x]", "sub")
  # back-references and word anchors
  p265s_expect_cpu("(a)\\1")
  p265s_expect_cpu("(a)\\\\\\1")
  p265s_expect_cpu("\\<a")
  p265s_expect_cpu("a\\>")
  # escapes R reads as literals
  p265s_expect_cpu("\\A")
  p265s_expect_cpu("\\Z")
  p265s_expect_cpu("\\y")
  p265s_expect_cpu("\\v")
  # collating elements and equivalence classes
  p265s_expect_cpu("[[.a.]]")
  p265s_expect_cpu("[[=a=]]")
  p265s_expect_cpu("(?i)a")
})

test_that("plain patterns are ok in every function", {
  skip_if_no_gpu()
  for (fn in c("grepl", "sub", "gsub")) {
    for (p in c("abc", "\\d+", "\\s+$", "^\\s+", "\\w+", "[0-9]{2,}", "end\\.$",
                "[[:digit:]]+", "[[:space:]]", "\\.", "x\\+", "\u00e9+", "a.b", "[^x]")) {
      p265s_expect_ok(p, fn)
    }
  }
})

test_that("rules for sub()/gsub() only", {
  skip_if_no_gpu()
  for (p in c("a|ab", "(ab)", "(ab)+", "a+?", "b.*?c", "", "b*", "x?", "^", "$", "^$", "\\b")) {
    p265s_expect_ok(p, "grepl")
    p265s_expect_cpu(p, "sub")
    p265s_expect_cpu(p, "gsub")
  }
  # word boundaries: gsub() only
  for (p in c("\\ba", "\\Ba", "a\\b", "\\bcat\\b")) {
    p265s_expect_ok(p, "sub")
    p265s_expect_cpu(p, "gsub")
  }
})

test_that("the replacement: back-references need the CPU, escapes don't", {
  skip_if_no_gpu()
  for (fn in c("sub", "gsub")) {
    p265s_expect_cpu("b", fn, "\\1")
    p265s_expect_cpu("b", fn, "<\\9>")
    p265s_expect_ok("b", fn, "\\\\")
    p265s_expect_ok("b", fn, "\\\\1")
    p265s_expect_ok("b", fn, "\\x")
    p265s_expect_ok("b", fn, "$1&")
  }
})

test_that("patterns that would break cuDF never reach it", {
  skip_if_no_gpu()
  for (fn in c("grepl", "sub", "gsub")) {
    # a quantified group that can match the empty string: a cuDF error, or a
    # C stack overflow while compiling
    p265s_expect_cpu("(b?)*b", fn)
    p265s_expect_cpu("([ab]*[^a]*|b?)*b+", fn)
    # repetitions that expand past the engine's limits (an illegal memory access)
    p265s_expect_cpu("(a{255}){255}", fn)
    p265s_expect_cpu("((a{20}){20}){20}", fn)
    # patterns R rejects
    p265s_expect_cpu("(a", fn)
    p265s_expect_cpu("\\", fn)
    p265s_expect_cpu("x+*", fn)
  }
  p265s_expect_ok("(ab){3}")
  p265s_expect_ok("a{255}")
})

test_that("an interval with no lower bound runs on the CPU", {
  skip_if_no_gpu()
  # TRE reads a{,1} as exactly one and a{,2} as a{0,3}
  for (fn in c("grepl", "sub", "gsub")) {
    for (p in c("a{,2}b", "^ba{,1}$", "b(a){,2}", "[ab]{,3}c")) p265s_expect_cpu(p, fn)
  }
})

test_that("counted repetitions of negated classes run on the CPU", {
  skip_if_no_gpu()
  # R's TRE gives a row a different answer when another element of the vector
  # is non-ASCII: grepl("\\S{2}", c("a b", "\u00e9"))[1] is TRUE, alone FALSE
  for (fn in c("grepl", "sub", "gsub")) {
    for (p in c("\\S{2}", "\\S{2,}", "x\\S{1,3}", "\\D{2}", "\\W{2}", "[^[:space:]]{2}",
                "[^[:digit:]x]{2}", "(\\S){2}", "(a\\S){1,2}b")) {
      p265s_expect_cpu(p, fn)
    }
    for (p in c("\\S+", "[^ ]{2}", "\\w{2}", "\\s{2}", "[^ab]{2,}")) {
      p265s_expect_ok(p, fn)
    }
  }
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

test_that("generated sub()/gsub() patterns match R on the GPU", {
  skip_if_no_gpu()
  pats <- withr::with_seed(265, p265s_gen_sub(120))
  d <- data.frame(s = p265s_strings(), stringsAsFactors = FALSE)
  exprs <- c(
    stats::setNames(lapply(pats, function(p) rlang::expr(sub(!!p, "<>", s))), paste0("s", seq_along(pats))),
    stats::setNames(lapply(pats, function(p) rlang::expr(gsub(!!p, "<>", s))), paste0("g", seq_along(pats)))
  )
  for (lazy in c(FALSE, TRUE)) {
    fell <- FALSE
    got <- withCallingHandlers(
      collect(mutate(tbl_gpu(d, lazy = lazy), !!!exprs)),
      cuplyr_cpu_fallback = function(cnd) fell <<- TRUE
    )
    expect_false(fell, info = if (lazy) "lazy: nothing fell back" else "eager: nothing fell back")
    # the patterns whose result differs from R's, named (one comparison, so a
    # broad failure stays fast to report)
    differ <- character(0)
    for (i in seq_along(pats)) {
      if (!identical(got[[paste0("s", i)]], sub(pats[[i]], "<>", d$s))) {
        differ <- c(differ, paste("sub", encodeString(pats[[i]], quote = '"')))
      }
      if (!identical(got[[paste0("g", i)]], gsub(pats[[i]], "<>", d$s))) {
        differ <- c(differ, paste("gsub", encodeString(pats[[i]], quote = '"')))
      }
    }
    expect_identical(differ, character(0), info = if (lazy) "lazy" else "eager")
  }
})

test_that("generated grepl() patterns match R on the GPU", {
  skip_if_no_gpu()
  pats <- withr::with_seed(266, p265s_gen_grepl(150))
  d <- data.frame(s = p265s_strings(), stringsAsFactors = FALSE)
  exprs <- stats::setNames(lapply(pats, function(p) rlang::expr(grepl(!!p, s))), paste0("m", seq_along(pats)))
  for (lazy in c(FALSE, TRUE)) {
    fell <- FALSE
    got <- withCallingHandlers(
      collect(mutate(tbl_gpu(d, lazy = lazy), !!!exprs)),
      cuplyr_cpu_fallback = function(cnd) fell <<- TRUE
    )
    expect_false(fell, info = if (lazy) "lazy: nothing fell back" else "eager: nothing fell back")
    differ <- character(0)
    for (i in seq_along(pats)) {
      if (!identical(got[[paste0("m", i)]], grepl(pats[[i]], d$s))) {
        differ <- c(differ, encodeString(pats[[i]], quote = '"'))
      }
    }
    expect_identical(differ, character(0), info = if (lazy) "lazy" else "eager")
  }
})
