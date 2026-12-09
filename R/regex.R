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
# (glibc's UTF-8 tables; under another LC_CTYPE nothing here holds, see
# regex_utf8_locale())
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
# Punctuation that both engines read as itself after a backslash.
regex_literal_escapes <- c("&", ",", "#", "%", "'", "\"", "!", ";", ":", "=", "@", "~")

# Limits that keep the compiled program well below the size (about 8,000
# instructions) at which libcudf reads out of bounds and the GPU becomes
# unusable; 4,096 was measured to run. `regex_max_cost` bounds the estimate of
# the instructions the emitted pattern compiles to.
regex_max_cost <- 2000
regex_max_depth <- 50L
# libcudf's compile walks every path that reads no character from each OR
# instruction (reprog::check_for_errors(), no memo): a run of optional
# alternatives such as `(a?|b?)(a?|b?)...` doubles the walk per group and hangs
# the verb. `regex_max_paths` bounds those paths from any one OR.
regex_max_paths <- 1000
# Above this estimate R's own compile is not tried to find out why a pattern is
# declined (the CPU run compiles it anyway).
regex_check_limit <- 1e5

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

# The class bodies, built once.
regex_posix_body <- lapply(regex_posix_cps, regex_cps_body)
regex_space_body <- regex_posix_body[["space"]]

# TRUE when R's LC_CTYPE is UTF-8; a function so a test can stand in for it.
regex_utf8_locale <- function() isTRUE(l10n_info()[["UTF-8"]])

# Empty paths, for regex_max_paths. Every parsed piece carries `ep` (paths
# from its start to its end that read nothing), `es` (paths from its start that
# stop at an instruction reading a character inside it), and for the OR
# instructions inside it `oa`/`ob` (the most paths from one of them that stop
# inside the piece / that leave it). libcudf stops its walk at an anchor; one
# counts here as a path through it, which can only overstate.
regex_eps_cap <- function(x) min(x, 1e15)

regex_eps_seq <- function(items) {
  # right to left: `stop`/`pass` count the paths from the start of what follows
  stop <- 0
  pass <- 1
  oa <- 0
  ob <- 0
  for (it in rev(items)) {
    oa <- max(oa, regex_eps_cap(it$oa + it$ob * stop))
    ob <- max(ob, regex_eps_cap(it$ob * pass))
    stop <- regex_eps_cap(it$es + it$ep * stop)
    pass <- regex_eps_cap(it$ep * pass)
  }
  list(ep = pass, es = stop, oa = oa, ob = ob)
}

regex_eps_alt <- function(branches) {
  if (length(branches) == 1L) return(branches[[1L]])
  ep <- regex_eps_cap(sum(vapply(branches, `[[`, 0, "ep")))
  es <- regex_eps_cap(sum(vapply(branches, `[[`, 0, "es")))
  # the first OR of the alternation reaches every branch
  list(ep = ep, es = es,
       oa = max(es, vapply(branches, `[[`, 0, "oa")),
       ob = max(ep, vapply(branches, `[[`, 0, "ob")))
}

# `lo` to `hi` repeats of piece `x`: libcudf unrolls a count into copies, each
# optional one behind an OR (counted here as a flat run, the larger walk), and
# loops `*`/`+` through an OR. Counts above 256 are R errors or over the size
# cap, so the copies stop there.
regex_eps_repeat <- function(x, lo, hi) {
  if (x$ep > 0) {
    # a loop over a body that can read nothing: never admitted
    return(list(ep = 1e15, es = 1e15, oa = 1e15, ob = 1e15))
  }
  opt <- list(ep = 1, es = x$es, oa = max(x$es, x$oa), ob = max(1, x$ob))
  lo <- min(lo, 256)
  items <- rep(list(x), lo)
  if (is.finite(hi)) {
    items <- c(items, rep(list(opt), min(hi, 256) - lo))
  } else {
    # the loop OR after the body leads back into it or on
    star <- list(ep = 1, es = x$es, oa = max(x$es, regex_eps_cap(x$oa + x$ob * x$es)),
                 ob = max(1, x$ob))
    items <- c(items, list(star))
  }
  regex_eps_seq(items)
}

# The estimated instruction count of `lo` to `hi` repeats of a piece costing
# `cost` (cuDF unrolls a counted repetition and adds a split for each optional
# copy); `hi` may be Inf.
regex_repeat_cost <- function(cost, lo, hi) {
  if (is.finite(hi)) {
    lo * cost + (hi - lo) * (cost + 1)
  } else if (lo >= 1) {
    lo * cost + 2
  } else {
    cost + 2
  }
}

# Parse `pattern` (a TRE extended regular expression) into the cuDF pattern.
# Returns list(s = <cuDF pattern>, null = <can match ""?>, cost = <estimated
# instructions of the emitted program>, poison = <a negated class under a
# count>, paths = <most empty paths from one OR>, alt/group/lazy/wordb/dot =
# <what the pattern contains>); calls regex_stop() on anything outside the
# whitelist, with the largest piece cost seen so far as its `cost`.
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
  seen$dot <- FALSE
  seen$cost <- 0
  peek <- function(k = 0L) if (pos + k <= n) ch[pos + k] else NA_character_
  class_esc <- function(x) if (x %in% regex_class_meta) paste0("\\", x) else x
  # `cost`: the instructions the emitted `s` compiles to (about). `poison`:
  # holds a negated class made of a POSIX class (`\S`, `\W`, `\D`,
  # `[^[:digit:]]`...), which TRE reads differently under a count. `eps`: the
  # empty-path counts (regex_eps_seq()); by default one character, or for a
  # zero-width piece one path through it.
  node <- function(s, null, cost, kind = "char", word = FALSE, bneg = FALSE, poison = FALSE,
                   eps = if (null) list(ep = 1, es = 0, oa = 0, ob = 0) else list(ep = 0, es = 1, oa = 0, ob = 0)) {
    seen$cost <- max(seen$cost, cost)
    c(list(s = s, null = null, cost = cost, kind = kind, word = word, bneg = bneg, poison = poison),
      eps)
  }
  # A parse error regex_gpu_plan() turns into "not ok" with this reason; `cost`
  # tells it whether R's own compile of the pattern is cheap enough to ask for
  # its verdict.
  regex_stop <- function(reason) {
    stop(structure(class = c("cuplyr_regex_decline", "condition"),
                   list(message = reason, call = NULL, cost = seen$cost)))
  }

  parse_escape <- function() {
    # the backslash is at `pos`
    if (pos >= n) regex_stop("the pattern ends in a lone backslash")
    esc <- ch[pos + 1L]
    pos <<- pos + 2L
    switch(esc,
      d = node("[0-9]", FALSE, 1),
      D = node("[^0-9]", FALSE, 1, poison = TRUE),
      s = node(paste0("[", regex_space_body, "]"), FALSE, 1),
      S = node(paste0("[^", regex_space_body, "]"), FALSE, 1, poison = TRUE),
      w = node("\\w", FALSE, 1, word = TRUE),
      # cuDF's `\W` misses a newline, and `[^\w]` is wrong there
      W = node("(?:\\W|\\n)", FALSE, 3, poison = TRUE,
               eps = list(ep = 0, es = 2, oa = 2, ob = 0)),
      # TRE's `\b` also holds at both ends of the string, next to anything
      b = {
        seen$wordb <- TRUE
        node("(?:\\b|^|\\Z)", TRUE, 5, kind = "anchor",
             eps = list(ep = 3, es = 0, oa = 0, ob = 3))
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
        if (esc %in% regex_meta) {
          node(paste0("\\", esc), FALSE, 1)
        } else if (esc %in% regex_literal_escapes) {
          node(esc, FALSE, 1)
        } else if (grepl("^[1-9]$", esc)) {
          regex_stop("a back-reference in the pattern, which the GPU engine does not match as R does")
        } else if (esc %in% c("<", ">")) {
          regex_stop(sprintf("`\\%s` (a word edge), which the GPU engine does not have", esc))
        } else {
          regex_stop(sprintf("`\\%s`, which R and the GPU engine read differently", esc))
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
    has_class <- FALSE
    first <- TRUE
    repeat {
      if (pos > n) regex_stop("a bracket expression with no closing bracket")
      cur <- ch[pos]
      if (cur == "]" && !first) {
        pos <<- pos + 1L
        break
      }
      first <- FALSE
      if (cur == "[" && !is.na(peek(1L)) && peek(1L) %in% c(":", ".", "=")) {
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
        body <- regex_posix_body[[name]]
        if (is.null(body)) {
          regex_stop(sprintf("the POSIX class `[:%s:]`, whose non-ASCII members the GPU engine can't reproduce", name))
        }
        parts <- c(parts, body)
        has_class <- TRUE
        pos <<- close + 2L
        if (identical(peek(), "-") && !identical(peek(1L), "]")) {
          regex_stop("a range that starts at a POSIX class")
        }
        next
      }
      # one character, maybe the start of a range
      lo <- cur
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
    node(paste0("[", if (neg) "^", paste(parts, collapse = ""), "]"), FALSE, 1,
         poison = neg && has_class)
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
    list(len = nchar(m[1L]), open_lo = !nzchar(lo), lo = if (nzchar(lo)) as.numeric(lo) else 0,
         hi = if (!has_comma) as.numeric(lo) else if (nzchar(hi)) as.numeric(hi) else Inf)
  }

  parse_atom <- function() {
    cur <- ch[pos]
    if (cur == "(") {
      if (identical(peek(1L), "?")) regex_stop("`(?` syntax, which R does not read as the GPU engine does")
      if (depth >= regex_max_depth) {
        regex_stop(sprintf("groups nested more than %d deep", regex_max_depth))
      }
      pos <<- pos + 1L
      depth <<- depth + 1L
      body <- parse_alt()
      if (pos > n || ch[pos] != ")") regex_stop("an unbalanced parenthesis")
      pos <<- pos + 1L
      depth <<- depth - 1L
      seen$group <- TRUE
      # the capture group's two marker instructions
      return(node(paste0("(", body$s, ")"), body$null, body$cost + 2, kind = "group",
                  poison = body$poison, eps = body[c("ep", "es", "oa", "ob")]))
    }
    if (cur == "[") {
      parse_bracket()
    } else if (cur == "\\") {
      parse_escape()
    } else if (cur == ".") {
      # R's `.` matches a newline: the program runs with DOTALL
      pos <<- pos + 1L
      seen$dot <- TRUE
      node(".", FALSE, 1)
    } else if (cur == "^") {
      pos <<- pos + 1L
      node("^", TRUE, 1, kind = "anchor")
    } else if (cur == "$") {
      # cuDF's `$` also matches before a final newline; `\Z` is the end only
      pos <<- pos + 1L
      node("\\Z", TRUE, 1, kind = "anchor")
    } else if (cur %in% c("*", "+", "?", "{")) {
      regex_stop("a quantifier with nothing to repeat")
    } else {
      pos <<- pos + 1L
      node(if (cur %in% regex_meta) paste0("\\", cur) else cur, FALSE, 1,
           word = grepl("^[A-Za-z0-9_]$", cur))
    }
  }

  parse_piece <- function() {
    atom <- parse_atom()
    nxt <- peek()
    q <- NULL
    lo <- hi <- NA_real_
    counted <- FALSE
    if (!is.na(nxt) && nxt %in% c("*", "+", "?")) {
      q <- nxt
      pos <<- pos + 1L
      lo <- if (nxt == "+") 1 else 0
      hi <- if (nxt == "?") 1 else Inf
    } else if (identical(nxt, "{")) {
      iv <- parse_interval()
      if (is.null(iv)) regex_stop("a `{` that is not a well-formed interval")
      if (iv$open_lo) {
        # TRE reads {,1} as exactly one and {,m} as {0,m+1}
        regex_stop("an interval with no lower bound (`{,m}`), which R reads differently from `{0,m}`")
      }
      if (iv$lo > iv$hi) regex_stop("an interval whose lower bound exceeds its upper bound")
      if (iv$hi == 0) regex_stop("an interval of zero repetitions")
      q <- paste0("{", format(iv$lo, scientific = FALSE),
                  if (iv$hi != iv$lo) paste0(",", if (is.finite(iv$hi)) format(iv$hi, scientific = FALSE)),
                  "}")
      pos <<- pos + iv$len
      lo <- iv$lo
      hi <- iv$hi
      counted <- TRUE
    }
    if (is.null(q)) return(atom)
    if (counted && atom$poison) {
      # TRE, on text with a non-ASCII character anywhere in the vector, repeats a
      # negated POSIX class by a count as "any character": R's own result then
      # depends on the other rows
      regex_stop("a counted repetition of a negated class (`\\S`, `\\W`, `\\D`, `[^[:digit:]]`...), which R matches differently when any text has a non-ASCII character")
    }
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
    node(paste0(atom$s, q, if (lazy) "?"), atom$null || lo == 0,
         regex_repeat_cost(atom$cost, lo, hi), word = atom$word && lo >= 1, poison = atom$poison,
         eps = regex_eps_repeat(atom, lo, hi))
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
      c(list(s = paste(vapply(items, `[[`, "", "s"), collapse = ""),
             null = all(vapply(items, `[[`, NA, "null")),
             cost = sum(vapply(items, `[[`, 0, "cost")),
             poison = any(vapply(items, `[[`, NA, "poison"))),
        regex_eps_seq(items))
    })
    out <- c(list(s = paste(vapply(parts, `[[`, "", "s"), collapse = "|"),
                  null = any(vapply(parts, `[[`, NA, "null")),
                  # one split instruction between neighbouring alternatives
                  cost = sum(vapply(parts, `[[`, 0, "cost")) + length(parts) - 1L,
                  poison = any(vapply(parts, `[[`, NA, "poison"))),
             regex_eps_alt(parts))
    seen$cost <- max(seen$cost, out$cost)
    out
  }

  out <- parse_alt()
  if (pos <= n) regex_stop("an unbalanced parenthesis")
  # from an OR, the walk ends at END after the pattern: one more path
  c(out, list(paths = out$oa + out$ob, alt = seen$alt, group = seen$group, lazy = seen$lazy,
              wordb = seen$wordb, dot = seen$dot))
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
#' `list(ok = TRUE, pattern = , replacement = , dotall = )` (the cuDF
#' pattern, for `sub()`/`gsub()` the replacement with its escapes resolved,
#' and whether the pattern needs `regex_flags::DOTALL`: only one with a `.`
#' does, since any flag turns off libcudf's literal fast path), or
#' `list(ok = FALSE, reason = )` with one sentence for the fallback notice.
#' The rules are in the architecture notes ("Regular expressions").
#' @keywords internal
regex_gpu_plan <- function(pattern, fn, replacement = NULL) {
  no <- function(reason) list(ok = FALSE, reason = reason)
  call_text <- sprintf("`%s()`", fn)
  if (!is.character(pattern) || length(pattern) != 1L || is.na(pattern)) {
    return(no(sprintf("%s with a pattern that is not one string.", call_text)))
  }
  if (!regex_utf8_locale()) {
    # glibc's class tables, `\w`, `\b` and even `.` (one byte or one
    # character) follow LC_CTYPE in R; the GPU always reads UTF-8
    return(no(sprintf("%s with a regular expression while R's locale (LC_CTYPE) is not UTF-8: R reads classes, `\\w`, `\\b` and `.` by that locale, the GPU by UTF-8.", call_text)))
  }
  if (identical(Encoding(pattern), "latin1")) pattern <- enc2utf8(pattern)
  if (identical(Encoding(pattern), "bytes") || !validUTF8(pattern)) {
    return(no(sprintf("%s with a pattern that is not valid UTF-8 text.", call_text)))
  }
  # R's own verdict on the pattern: an error here is what the CPU run raises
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
    # past a huge repetition, R's compile is itself the cost: the reason stays ours
    bad <- if (parsed$cost <= regex_check_limit) invalid()
    return(no(bad %||% sprintf("%s with %s: not on the GPU.", call_text, conditionMessage(parsed))))
  }
  # R's verdict comes before the size rule (a{1001} is an R error, not "too big"),
  # unless the pattern is so large that compiling it here is itself the cost
  if (parsed$cost <= regex_check_limit) {
    bad <- invalid()
    if (!is.null(bad)) return(no(bad))
  }
  if (parsed$cost > regex_max_cost) {
    return(no(sprintf("%s with a pattern whose compiled program would exceed %d GPU regex instructions: the GPU engine fails on very large ones.",
                      call_text, as.integer(regex_max_cost))))
  }
  if (parsed$paths > regex_max_paths) {
    return(no(sprintf("%s with a pattern whose optional parts and alternatives chain into more than %d paths that match nothing: the GPU engine's compiler walks each one.",
                      call_text, as.integer(regex_max_paths))))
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
    return(list(ok = TRUE, pattern = parsed$s, replacement = repl, dotall = parsed$dot))
  }
  list(ok = TRUE, pattern = parsed$s, replacement = NULL, dotall = parsed$dot)
}
