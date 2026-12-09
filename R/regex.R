# Regular expressions for grepl()/sub()/gsub() on the GPU (#265, #266).
#
# R's default engine is TRE (POSIX extended syntax, leftmost-longest); cuDF's is
# a leftmost-first, Perl-like engine with its own classes. regex_gpu_plan()
# decides, from the pattern text alone, whether the GPU gives R's result for
# every input, and if so returns the cuDF pattern and the replacement to run.
# Anything it does not recognise is "not ok": the call runs on the CPU, which
# costs speed, never a wrong value. The differences it works around were all
# measured against R on this machine (see "Regular expressions" in
# .claude/reference/architecture.md).

# R's own whitespace set (`\s` and `[:space:]`; U+00A0 is not in it)
regex_space_cps <- c(0x09:0x0D, 0x20, 0x1680, 0x2000:0x2006, 0x2008:0x200A, 0x2028, 0x2029,
                     0x205F, 0x3000)
# `[:blank:]`, `[:cntrl:]`, `[:xdigit:]`, `[:digit:]`: exact code point sets
regex_posix_cps <- list(
  space = regex_space_cps,
  blank = c(0x09, 0x20, 0x1680, 0x2000:0x2006, 0x2008:0x200A, 0x205F, 0x3000),
  cntrl = c(0x01:0x1F, 0x7F:0x9F, 0x2028, 0x2029),
  xdigit = c(0x30:0x39, 0x41:0x46, 0x61:0x66),
  digit = 0x30:0x39
)

# Characters cuDF reads as syntax outside a bracket expression, and inside one.
regex_meta <- c(".", "[", "]", "{", "}", "(", ")", "*", "+", "?", "|", "^", "$", "\\")
regex_class_meta <- c("\\", "]", "[", "^", "-")

# The members of a bracket expression for a set of code points, as runs
# (`a-z`), every character written out literally.
regex_cps_body <- function(cps) {
  cps <- sort(unique(cps))
  breaks <- c(0L, which(diff(cps) != 1L), length(cps))
  runs <- vapply(seq_len(length(breaks) - 1L), function(i) {
    lo <- cps[breaks[i] + 1L]
    hi <- cps[breaks[i + 1L]]
    if (lo == hi) intToUtf8(lo) else if (hi == lo + 1L) intToUtf8(c(lo, hi)) else paste0(intToUtf8(lo), "-", intToUtf8(hi))
  }, "")
  paste(runs, collapse = "")
}

# A parse error the scanner turns into "not ok" with this reason.
regex_stop <- function(reason) {
  stop(structure(class = c("cuplyr_regex_decline", "condition"),
                 list(message = reason, call = NULL)))
}

# Parse `pattern` (a TRE extended regular expression) into the cuDF pattern.
# Returns list(s = <cuDF pattern>, null = <can match ""?>, size = <expanded
# size>, alt/group/lazy/wordb = <what the pattern contains>); calls
# regex_stop() on anything outside the whitelist.
regex_parse <- function(pattern) {
  ch <- strsplit(pattern, "", fixed = TRUE)[[1L]]
  n <- length(ch)
  pos <- 1L
  depth <- 0L
  seen <- new.env(parent = emptyenv())
  seen$alt <- FALSE
  seen$group <- FALSE
  seen$lazy <- FALSE
  seen$wordb <- FALSE
  peek <- function(k = 0L) if (pos + k <= n) ch[pos + k] else NA_character_
  class_esc <- function(c) ifelse(c %in% regex_class_meta, paste0("\\", c), c)
  node <- function(s, null, size, kind = "char", word = FALSE, bneg = FALSE) {
    list(s = s, null = null, size = size, kind = kind, word = word, bneg = bneg)
  }
  space_set <- regex_cps_body(regex_space_cps)

  parse_escape <- function() {
    # the backslash is at `pos`
    if (pos >= n) regex_stop("the pattern ends in a lone backslash")
    c <- ch[pos + 1L]
    pos <<- pos + 2L
    switch(c,
      d = node("[0-9]", FALSE, 1),
      D = node("[^0-9]", FALSE, 1),
      s = node(paste0("[", space_set, "]"), FALSE, 1),
      S = node(paste0("[^", space_set, "]"), FALSE, 1),
      w = node("\\w", FALSE, 1, word = TRUE),
      # cuDF's `\W` misses a newline, and `[^\w]` is wrong there
      W = node("(?:\\W|\\n)", FALSE, 1),
      # TRE's `\b` also holds at both ends of the string, next to anything
      b = {
        seen$wordb <- TRUE
        node("(?:\\b|^|\\Z)", TRUE, 1, kind = "anchor")
      },
      # TRE's `\B` never holds at an end of the string; cuDF's does next to a
      # non-word character. They agree when a word character is the neighbour
      # (checked in parse_seq()).
      B = {
        seen$wordb <- TRUE
        node("\\B", TRUE, 1, kind = "anchor", bneg = TRUE)
      },
      n = node("\\n", FALSE, 1),
      t = node("\\t", FALSE, 1),
      r = node("\\r", FALSE, 1),
      f = node("\\f", FALSE, 1),
      "/" = node("/", FALSE, 1),
      "-" = node("-", FALSE, 1),
      {
        if (c %in% regex_meta) {
          node(paste0("\\", c), FALSE, 1)
        } else if (grepl("^[1-9]$", c)) {
          regex_stop("a back-reference in the pattern, which the GPU engine does not match as R does")
        } else if (c %in% c("<", ">")) {
          regex_stop(sprintf("`\\%s` (a word edge), which the GPU engine does not have", c))
        } else {
          regex_stop(sprintf("`\\%s`, which R and the GPU engine read differently", c))
        }
      }
    )
  }

  parse_bracket <- function() {
    # the `[` is at `pos`
    pos <<- pos + 1L
    neg <- identical(peek(), "^")
    if (neg) pos <<- pos + 1L
    parts <- character(0)
    first <- TRUE
    repeat {
      if (pos > n) regex_stop("a bracket expression with no closing bracket")
      c <- ch[pos]
      if (c == "]" && !first) {
        pos <<- pos + 1L
        break
      }
      first <- FALSE
      if (c == "[" && !is.na(peek(1L)) && peek(1L) %in% c(":", ".", "=")) {
        if (peek(1L) != ":") {
          regex_stop("a collating element or equivalence class in a bracket expression")
        }
        close <- NA_integer_
        j <- pos + 2L
        while (j < n) {
          if (ch[j] == ":" && ch[j + 1L] == "]") {
            close <- j
            break
          }
          j <- j + 1L
        }
        if (is.na(close) || close == pos + 2L) regex_stop("a bracket expression with an unterminated `[:` class")
        name <- paste(ch[seq(pos + 2L, close - 1L)], collapse = "")
        cps <- regex_posix_cps[[name]]
        if (is.null(cps)) {
          regex_stop(sprintf("the POSIX class `[:%s:]`, whose non-ASCII members the GPU engine can't reproduce", name))
        }
        parts <- c(parts, regex_cps_body(cps))
        pos <<- close + 2L
        if (identical(peek(), "-") && !identical(peek(1L), "]")) {
          regex_stop("a range that starts at a POSIX class")
        }
        next
      }
      # one character, maybe the start of a range
      lo <- c
      pos <<- pos + 1L
      if (identical(peek(), "-") && !is.na(peek(1L)) && peek(1L) != "]") {
        hi <- peek(1L)
        if (hi == "-" || (hi == "[" && !is.na(peek(2L)) && peek(2L) %in% c(":", ".", "="))) {
          regex_stop("a range with an unusual end point in a bracket expression")
        }
        if (utf8ToInt(hi) < utf8ToInt(lo)) regex_stop("a bracket range that runs backwards")
        parts <- c(parts, paste0(class_esc(lo), "-", class_esc(hi)))
        pos <<- pos + 2L
      } else {
        if (lo == "-" && !identical(peek(), "]") && length(parts) > 0L) {
          regex_stop("a `-` in the middle of a bracket expression")
        }
        parts <- c(parts, class_esc(lo))
      }
    }
    node(paste0("[", if (neg) "^", paste(parts, collapse = ""), "]"), FALSE, 1)
  }

  # {n}, {n,}, {n,m}, {,m} at `pos`; NULL when not a well-formed interval
  parse_interval <- function() {
    rest <- paste(ch[pos:min(n, pos + 24L)], collapse = "")
    m <- regmatches(rest, regexec("^\\{([0-9]*)(,([0-9]*))?\\}", rest))[[1L]]
    if (length(m) == 0L) return(NULL)
    lo <- m[2L]
    has_comma <- nzchar(m[3L])
    hi <- m[4L]
    if (!nzchar(lo) && (!has_comma || !nzchar(hi))) return(NULL)
    list(len = nchar(m[1L]), lo = if (nzchar(lo)) as.numeric(lo) else 0,
         hi = if (!has_comma) as.numeric(lo) else if (nzchar(hi)) as.numeric(hi) else Inf)
  }

  parse_atom <- function() {
    c <- ch[pos]
    if (c == "(") {
      if (identical(peek(1L), "?")) regex_stop("`(?` syntax, which R does not read as the GPU engine does")
      pos <<- pos + 1L
      depth <<- depth + 1L
      body <- parse_alt()
      if (pos > n || ch[pos] != ")") regex_stop("an unbalanced parenthesis")
      pos <<- pos + 1L
      depth <<- depth - 1L
      seen$group <- TRUE
      return(node(paste0("(", body$s, ")"), body$null, body$size, kind = "group"))
    }
    if (c == "[") {
      parse_bracket()
    } else if (c == "\\") {
      parse_escape()
    } else if (c == ".") {
      pos <<- pos + 1L
      node(".", FALSE, 1)
    } else if (c == "^") {
      pos <<- pos + 1L
      node("^", TRUE, 1, kind = "anchor")
    } else if (c == "$") {
      # cuDF's `$` also matches before a final newline; `\Z` is the end only
      pos <<- pos + 1L
      node("\\Z", TRUE, 1, kind = "anchor")
    } else if (c %in% c("*", "+", "?", "{")) {
      regex_stop("a quantifier with nothing to repeat")
    } else {
      pos <<- pos + 1L
      node(if (c %in% regex_meta) paste0("\\", c) else c, FALSE, 1, word = grepl("^[A-Za-z0-9_]$", c))
    }
  }

  parse_piece <- function() {
    atom <- parse_atom()
    c <- peek()
    q <- NULL
    lo <- hi <- NA_real_
    if (!is.na(c) && c %in% c("*", "+", "?")) {
      q <- c
      pos <<- pos + 1L
      lo <- if (c == "+") 1 else 0
      hi <- if (c == "?") 1 else Inf
    } else if (identical(c, "{")) {
      iv <- parse_interval()
      if (is.null(iv)) regex_stop("a `{` that is not a well-formed interval")
      if (iv$lo > iv$hi) regex_stop("an interval whose lower bound exceeds its upper bound")
      if (iv$hi == 0) regex_stop("an interval of zero repetitions")
      q <- paste0("{", format(iv$lo, scientific = FALSE), if (iv$hi != iv$lo) paste0(",", if (is.finite(iv$hi)) format(iv$hi, scientific = FALSE)), "}")
      pos <<- pos + iv$len
      lo <- iv$lo
      hi <- iv$hi
    }
    if (is.null(q)) return(atom)
    if (identical(atom$kind, "anchor")) regex_stop("a quantifier on an anchor")
    if (identical(atom$kind, "group") && atom$null) {
      regex_stop("a repeated group that can match the empty string, which the GPU engine rejects or mis-compiles")
    }
    lazy <- identical(peek(), "?")
    if (lazy) {
      pos <<- pos + 1L
      seen$lazy <- TRUE
    }
    nxt <- peek()
    if (!is.na(nxt) && (nxt %in% c("*", "+", "?") || (nxt == "{" && !is.null(parse_interval())))) {
      regex_stop("two quantifiers in a row")
    }
    mult <- if (is.finite(hi)) hi else lo + 1
    node(paste0(atom$s, q, if (lazy) "?"), atom$null || lo == 0, atom$size * max(mult, 1),
         word = atom$word && lo >= 1)
  }

  parse_seq <- function() {
    items <- list()
    while (pos <= n && ch[pos] != "|" && !(ch[pos] == ")" && depth > 0L)) {
      if (ch[pos] == ")") regex_stop("an unbalanced parenthesis")
      items[[length(items) + 1L]] <- parse_piece()
    }
    for (i in which(vapply(items, `[[`, NA, "bneg"))) {
      before <- i > 1L && items[[i - 1L]]$word
      after <- i < length(items) && items[[i + 1L]]$word
      if (!before && !after) {
        regex_stop("`\\B` not next to a word character, where TRE and the GPU differ at the ends of the string")
      }
    }
    items
  }

  parse_alt <- function() {
    branches <- list(parse_seq())
    while (pos <= n && ch[pos] == "|") {
      seen$alt <- TRUE
      pos <<- pos + 1L
      branches[[length(branches) + 1L]] <- parse_seq()
    }
    if (length(branches) > 1L && any(lengths(branches) == 0L)) {
      regex_stop("an empty alternative")
    }
    if (n > 0L && length(branches) == 1L && length(branches[[1L]]) == 0L && depth > 0L) {
      regex_stop("an empty group")
    }
    parts <- lapply(branches, function(items) {
      list(s = paste(vapply(items, `[[`, "", "s"), collapse = ""),
           null = all(vapply(items, `[[`, NA, "null")),
           size = sum(vapply(items, `[[`, 0, "size")))
    })
    list(s = paste(vapply(parts, `[[`, "", "s"), collapse = "|"),
         null = any(vapply(parts, `[[`, NA, "null")),
         size = sum(vapply(parts, `[[`, 0, "size")))
  }

  out <- parse_alt()
  if (pos <= n) regex_stop("an unbalanced parenthesis")
  c(out, list(alt = seen$alt, group = seen$group, lazy = seen$lazy, wordb = seen$wordb))
}

# A replacement string with R's escapes resolved: `\c` is `c`, a lone trailing
# backslash is dropped. NULL when it holds a back-reference (`\1`-`\9`).
regex_replacement <- function(replacement) {
  ch <- strsplit(replacement, "", fixed = TRUE)[[1L]]
  out <- character(0)
  i <- 1L
  n <- length(ch)
  while (i <= n) {
    if (ch[i] == "\\") {
      if (i == n) break
      if (grepl("^[1-9]$", ch[i + 1L])) return(NULL)
      out <- c(out, ch[i + 1L])
      i <- i + 2L
    } else {
      out <- c(out, ch[i])
      i <- i + 1L
    }
  }
  paste(out, collapse = "")
}

#' Can this regular expression run on the GPU with R's result?
#'
#' `fn` is `"grepl"`, `"sub"` or `"gsub"`; `fixed = FALSE` only. Returns
#' `list(ok = TRUE, pattern = , replacement = )` (the cuDF pattern, and for
#' `sub()`/`gsub()` the replacement with its escapes resolved), or
#' `list(ok = FALSE, reason = )` with one sentence for the fallback notice.
#' The rules are in the architecture notes ("Regular expressions").
#' @keywords internal
regex_gpu_plan <- function(pattern, fn, replacement = NULL) {
  no <- function(reason) list(ok = FALSE, reason = reason)
  call_text <- sprintf("`%s()`", fn)
  if (!is.character(pattern) || length(pattern) != 1L || is.na(pattern) ||
        Encoding(pattern) %in% c("bytes", "latin1") || !validUTF8(pattern)) {
    return(no(sprintf("%s with a pattern that is not valid UTF-8 text.", call_text)))
  }
  invalid <- function() {
    tryCatch({
      suppressWarnings(grepl(pattern, ""))
      NULL
    }, error = function(e) {
      sprintf("%s with a pattern that is not a valid regular expression in R: R raises the error.", call_text)
    })
  }
  parsed <- tryCatch(regex_parse(pattern), cuplyr_regex_decline = function(e) e)
  if (inherits(parsed, "cuplyr_regex_decline")) {
    # an invalid pattern gets R's own error, from the CPU run
    return(no(invalid() %||% sprintf("%s with %s: not on the GPU.", call_text, conditionMessage(parsed))))
  }
  if (parsed$size > 1000) {
    return(no(sprintf("%s with a pattern whose repetitions expand past 1000 states: the GPU engine fails on those.", call_text)))
  }
  bad <- invalid()
  if (!is.null(bad)) {
    return(no(bad))
  }
  if (fn != "grepl") {
    if (parsed$alt) {
      return(no(sprintf("%s with `|` in the pattern: R takes the longest alternative, the GPU the first.", call_text)))
    }
    if (parsed$group) {
      return(no(sprintf("%s with a group in the pattern: R's match can start later than the leftmost, which the GPU's can't reproduce.", call_text)))
    }
    if (parsed$lazy) {
      return(no(sprintf("%s with a lazy quantifier in the pattern: R's match differs from the GPU's.", call_text)))
    }
    if (parsed$null) {
      return(no(sprintf("%s with a pattern that can match the empty string: R and the GPU place those matches differently.", call_text)))
    }
    if (fn == "gsub" && parsed$wordb) {
      return(no("`gsub()` with `\\b` or `\\B` in the pattern: R restarts the match on the rest of the string, the GPU does not."))
    }
    repl <- regex_replacement(replacement)
    if (is.null(repl)) {
      return(no(sprintf("%s with a back-reference (`\\1` to `\\9`) in the replacement: the GPU has no group substitution here.", call_text)))
    }
    return(list(ok = TRUE, pattern = parsed$s, replacement = repl))
  }
  list(ok = TRUE, pattern = parsed$s, replacement = NULL)
}
