# Judge an R CMD check log: which problems should fail the CI job.
#
#   Rscript .github/scripts/check-log.R <check-dir>/cuplyr.Rcheck/00check.log
#
# R CMD check exits non-zero only on an ERROR, so the workflow reads the log.
# A problem is any ERROR or WARNING, a log that is empty or has no `* DONE`
# line (the check died), and any NOTE that is not one of the allowed NOTEs
# below with only its allowed content. The final `Status:` line is cross-checked:
# an ERROR or WARNING count above zero, or more NOTEs than the log shows
# headers for, means a problem this judge did not read. Base R only; sourcing
# this file defines functions and runs nothing.

# The NOTEs that are allowed, by the name of the check. Each entry is a function
# of the lines of the NOTE body that returns the lines that are NOT allowed.
allowed_notes <- list(
  # A development version has a 4-part version; a release has 3 parts. The
  # maintainer line is always there, and "New submission" is what CRAN prints
  # for a package it has not seen.
  "CRAN incoming feasibility" = function(lines) {
    ok <- grepl("^\\s*$", lines) |
      grepl("^Maintainer: ", lines) |
      grepl("^New submission$", lines) |
      grepl("^Version contains large components \\(.*\\)$", lines)
    lines[!ok]
  },
  # The wrappers' native symbols live in a separately built binding that is
  # loaded at run time; on a machine without it, evaluating each `.Call()`
  # target gives an error, which check reports as a registration problem.
  "foreign function calls" = function(lines) foreign_call_leftovers(lines)
)

# Quotes may be UTF-8 or ASCII depending on the locale; compare as ASCII.
normalize_quotes <- function(x) {
  x <- gsub("‘", "'", x, fixed = TRUE, useBytes = TRUE)
  gsub("’", "'", x, fixed = TRUE, useBytes = TRUE)
}

# The lines of a "foreign function calls" NOTE body that are not part of the
# one allowed shape:
#   Registration problems:
#     Evaluating '.cuplyr_native$`sym`' during check gives error
#   'error message':
#      .Call(.cuplyr_native$`sym`, args,
#          more args)
#   See chapter 'System and foreign language interfaces' in the 'Writing R
#   Extensions' manual.
foreign_call_leftovers <- function(lines) {
  lines <- normalize_quotes(lines)
  bad <- character()
  # start: before the header; idle: between entries; msg: inside an error
  # message; call: the message is done, its .Call() line is due; after: a
  # .Call() is done (another may follow); continued: inside a multi-line call.
  state <- "start"
  depth <- 0L
  parens <- function(x) nchar(gsub("[^(]", "", x)) - nchar(gsub("[^)]", "", x))
  evaluating <- "^\\s*Evaluating '\\.cuplyr_native\\$`[^`]+`' during check gives error$"
  dotcall <- "^\\s*\\.Call\\(\\.cuplyr_native\\$`[^`]+`"
  for (line in lines) {
    if (state == "continued") {
      depth <- depth + parens(line)
      if (depth <= 0L) state <- "after"
      next
    }
    if (grepl("^\\s*$", line)) next
    if (state == "start") {
      if (grepl("^Registration problems:$", line)) state <- "idle" else bad <- c(bad, line)
    } else if (state == "msg") {
      if (grepl("^\\s*(Evaluating |\\.Call\\(|See chapter|Registration)", line)) {
        bad <- c(bad, line)
        state <- "idle"
      } else if (grepl(":$", line)) {
        state <- "call"
      }
    } else if (grepl(evaluating, line)) {
      if (state == "call") bad <- c(bad, "(an entry without its .Call() line)")
      state <- "msg"
    } else if (grepl(dotcall, line)) {
      if (state %in% c("call", "after")) {
        depth <- parens(line)
        state <- if (depth > 0L) "continued" else "after"
      } else {
        bad <- c(bad, line)
      }
    } else if (grepl("^See chapter '[^']*' in the 'Writing R'?$", line) ||
               grepl("^Extensions' manual\\.$", line)) {
      state <- "idle"
    } else {
      bad <- c(bad, line)
    }
  }
  if (state %in% c("msg", "call", "continued")) bad <- c(bad, "(the NOTE ends inside an entry)")
  bad
}

# Split a log into its `* checking ...` sections: name, status and body.
check_log_sections <- function(lines) {
  starts <- grep("^\\* checking ", lines)
  out <- vector("list", length(starts))
  for (k in seq_along(starts)) {
    i <- starts[[k]]
    # The section ends at the next line that starts with `* `.
    nxt <- grep("^\\* ", lines[-seq_len(i)])
    j <- if (length(nxt)) i + nxt[[1L]] - 1L else length(lines)
    head <- lines[[i]]
    m <- regmatches(head, regexec("^\\* checking (.*?) \\.\\.\\.(.*)$", head, perl = TRUE))[[1L]]
    name <- if (length(m)) m[[2L]] else sub("^\\* checking ", "", head)
    rest <- if (length(m)) m[[3L]] else ""
    body <- if (j > i) lines[(i + 1L):j] else character()
    status_re <- "(OK|NOTE|WARNING|ERROR|INFO|SKIPPED)\\s*$"
    status <- NA_character_
    if (grepl(status_re, rest)) {
      status <- sub(paste0("^.*", status_re), "\\1", rest)
    } else {
      # `* checking tests ...` prints its status on a later line: ` [5s/5s] ERROR`.
      st <- grep("^\\s*\\[[^]]*\\]\\s+(OK|NOTE|WARNING|ERROR)\\s*$", body, value = TRUE)
      if (length(st)) status <- sub("^.*\\s(OK|NOTE|WARNING|ERROR)\\s*$", "\\1", st[[length(st)]])
      body <- setdiff(body, st)
    }
    out[[k]] <- list(name = name, status = status, body = body)
  }
  out
}

# The counts on the final `Status:` line: `Status: OK` is all zeros,
# `Status: 1 ERROR, 2 WARNINGs, 3 NOTEs` names the ones that are there.
# NULL when the log has no Status line.
check_log_status_counts <- function(lines) {
  st <- grep("^Status: ", lines, value = TRUE)
  if (!length(st)) return(NULL)
  st <- st[[length(st)]]
  counts <- c(ERROR = 0L, WARNING = 0L, NOTE = 0L)
  for (kind in names(counts)) {
    m <- regmatches(st, regexec(paste0("([0-9]+) ", kind, "s?\\b"), st))[[1L]]
    if (length(m)) counts[[kind]] <- as.integer(m[[2L]])
  }
  counts
}

# One element per problem, each naming its check. Empty means the log passes.
check_log_problems <- function(lines) {
  lines <- sub("\\s+$", "", lines)
  if (!length(lines[nzchar(lines)])) return("the check log is empty")
  problems <- character()
  done <- any(grepl("^\\* DONE", lines))
  if (!done) {
    problems <- c(problems, "the check log has no '* DONE' line: the check did not finish")
  }
  sections <- check_log_sections(lines)
  for (s in sections) {
    if (is.na(s$status)) next
    if (s$status %in% c("ERROR", "WARNING")) {
      problems <- c(problems, sprintf("checking %s: %s", s$name, s$status))
    } else if (s$status == "NOTE") {
      rule <- allowed_notes[[s$name]]
      if (is.null(rule)) {
        problems <- c(problems, sprintf("checking %s: unexpected NOTE: %s", s$name,
                                        paste(trimws(s$body[nzchar(trimws(s$body))]),
                                              collapse = " | ")))
      } else {
        left <- rule(s$body)
        if (length(left)) {
          problems <- c(problems, sprintf("checking %s: NOTE has content that is not allowed: %s",
                                          s$name, paste(trimws(left), collapse = " | ")))
        }
      }
    }
  }
  # The summary line is R's own count. If it counts more than the sections
  # above show, a problem is in the log in a form this judge did not read.
  if (done) {
    counts <- check_log_status_counts(lines)
    if (is.null(counts)) {
      problems <- c(problems, "the check log has no 'Status:' line after '* DONE'")
    } else {
      seen_notes <- sum(vapply(sections, function(s) identical(s$status, "NOTE"), logical(1)))
      if (counts[["ERROR"]] > 0L || counts[["WARNING"]] > 0L) {
        problems <- c(problems, sprintf(
          "the Status line counts %d ERROR(s) and %d WARNING(s)",
          counts[["ERROR"]], counts[["WARNING"]]))
      }
      if (counts[["NOTE"]] > seen_notes) {
        problems <- c(problems, sprintf(
          "the Status line counts %d NOTE(s), the log shows %d: one was not read",
          counts[["NOTE"]], seen_notes))
      }
    }
  }
  problems
}

# The allowed NOTEs a log contains, for the report line.
check_log_allowed_seen <- function(lines) {
  secs <- check_log_sections(sub("\\s+$", "", lines))
  unique(unlist(lapply(secs, function(s) {
    if (identical(s$status, "NOTE") && s$name %in% names(allowed_notes)) s$name
  })))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 1L) {
    cat("usage: check-log.R <path to 00check.log>\n")
    quit(status = 2)
  }
  if (!file.exists(args[[1L]])) {
    cat("check-log: no such file:", args[[1L]], "\n")
    quit(status = 1)
  }
  log <- readLines(args[[1L]], warn = FALSE)
  problems <- check_log_problems(log)
  if (length(problems)) {
    cat("check-log: the check has problems:\n")
    cat(paste0("  - ", problems), sep = "\n")
    quit(status = 1)
  }
  seen <- check_log_allowed_seen(log)
  cat("check-log: OK;", if (length(seen)) {
    paste0("allowed NOTEs seen: ", paste(seen, collapse = ", "))
  } else "no NOTEs", "\n")
}
