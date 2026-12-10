# Warnings of values the parser folds in R, as dplyr reports them (#72).
#
# dplyr evaluates every dot of mutate()/transmute()/filter()/filter_out() (and
# the computed keys of group_by()/count()) itself, collects each warning the
# evaluation raises and signals ONE condition when the verb ends: "There was 1
# warning in `mutate()`.", the first warning in full ("In argument: ...",
# "Caused by warning in `qnorm()`:") and a pointer to `last_dplyr_warnings()` for
# the rest. The native path evaluates a column-free call once, in R, at parse
# time (ir_fold_eval()); in an ungrouped call that is dplyr's evaluation, so the
# warning it raises is dplyr's too. This file is the collector that turns those
# bare warnings into dplyr's one condition.
#
# Lifetime. A verb call that reports its folds opens the collector next to its
# reason collector (fold_warn_begin(), after fallback_reasons_open(); both end
# with the call). The loop that parses the dots arms it (fold_warn_arm(): the
# loop's frame, which holds the index `i` of the dot it is on and its
# `origin`/`provenance`, the way the #30 handlers read it), so only a fold of
# that loop is recorded, never a probe parse or a later re-parse. A warning the
# fold raises is recorded with the dot it came from and muffled, and the verb
# signals the one condition when its native route succeeded
# (fold_warn_signal()). A call that goes to the CPU drops what it collected
# (gpu_fallback() -> fold_warn_drop()): dplyr evaluates the dots again and
# raises its own, except for a dot whose value was inlined into that rerun
# (fold_warn_keep()). A screened call (grouped, `.by`, rowwise, summarise())
# never records: its fold gives the call up for dplyr's per-group warning
# (fallback_mark_screened()).
#
# group_by() builds its computed keys with an inner mutate() call: it hands the
# inner call its own sink (fold_warn_delegate()), signals from there, and names
# itself. count(), add_count() and distinct() do the same for the keys a window
# or aggregate makes it compute that way, and add_count() for the weight's
# mutate() (fold_warn_inner_begin()/_end()).
#
# slice_min() and slice_max() open a collector too but register no dots: dplyr's
# slice() passes its warnings on as they are, so fold_warn_signal_sink() raises
# what they collected as it was (slice_order_screen(), R/slice.R).
#
# What the collector reads from the frame a loop arms it with (fold_warn_arm()):
# `i`, the index of the dot the loop is on, and either `provenance` (mutate()'s
# and transmute()'s parse: `$origin` maps an across()-expanded dot to the user's)
# or `origin` (filter()), or neither (count(), distinct(): `i` is the user's dot).
#
# Nothing here runs when nothing warns but the open/arm/signal calls of a verb.

fold_state <- new.env(parent = emptyenv())
fold_state$delegate <- NULL

# Open the fold collector of the verb call that is running: a fresh one, or the
# sink a verb that builds on this one handed over (then the call does not signal
# it). No reason collector, no fold collector.
# @keywords internal
fold_warn_begin <- function() {
  col <- fallback_reasons$cur
  if (is.null(col)) {
    return(invisible(NULL))
  }
  sink <- fold_state$delegate
  if (is.null(sink)) {
    sink <- new.env(parent = emptyenv())
    sink$items <- list()
    col$fold_owner <- TRUE
    col$fold <- sink
    # (a sink of its own holds nothing yet: `fold_from` reads as 0 where unset)
    return(invisible(NULL))
  }
  fold_state$delegate <- NULL
  col$fold_owner <- FALSE
  col$fold <- sink
  # (what this call collected starts after what the sink held)
  col$fold_from <- length(sink$items)
  invisible(NULL)
}

# `sink` is the collector of the verb that calls mutate() for its computed keys
# (group_by()): the next verb call to open a collector reports into it. Returns
# the sink the caller makes with fold_warn_new_sink().
# @keywords internal
fold_warn_new_sink <- function() {
  sink <- new.env(parent = emptyenv())
  sink$items <- list()
  sink
}

# @keywords internal
fold_warn_delegate <- function(sink) {
  fold_state$delegate <- sink
  invisible(NULL)
}

# A verb that computes its keys (or a weight) with an inner mutate() takes that
# call's folds as its own: the inner call reports into a sink of its own
# (fold_warn_inner_begin()), and the verb moves what it collected into its sink
# (fold_warn_inner_end()), where each is the user's dot it came from, so the verb
# signals one condition under its own name with the user's labels. Returns the
# inner sink, NULL when this call reports no folds. The caller ends it with
# `on.exit(fold_warn_delegate(NULL))`: the inner call that never opens a collector
# leaves the hand-over pending.
# @keywords internal
fold_warn_inner_begin <- function() {
  if (is.null(fallback_reasons$cur$fold)) {
    return(NULL)
  }
  sink <- fold_warn_new_sink()
  fold_warn_delegate(sink)
  sink
}

# `at` maps the inner call's dot index to the verb's (`which(computed)` for the
# computed keys among the verb's dots), or is NULL when the verb signals from the
# inner sink itself (add_count()'s weight): the sink is returned then.
# @keywords internal
fold_warn_inner_end <- function(inner, at = NULL) {
  fold_warn_delegate(NULL)
  if (is.null(inner) || is.null(at)) {
    return(inner)
  }
  sink <- fallback_reasons$cur$fold
  for (it in inner$items) {
    it$dot <- if (is.na(it$dot) || it$dot > length(at)) NA_integer_ else at[[it$dot]]
    it$i <- NA_integer_
    sink$items[[length(sink$items) + 1L]] <- it
  }
  invisible(NULL)
}

# The user's dots of the call: what a recorded dot index is resolved against.
# `labels` are the names to show for them when they are not the dots' own names
# (a computed key the user did not name).
# @keywords internal
fold_warn_dots <- function(user_dots, labels = NULL) {
  sink <- fallback_reasons$cur$fold
  if (!is.null(sink)) {
    sink$user_dots <- user_dots
    sink$labels <- labels
  }
  invisible(NULL)
}

# Arm the collector for the loop whose frame is `frame`.
# @keywords internal
fold_warn_arm <- function(frame) {
  sink <- fallback_reasons$cur$fold
  if (!is.null(sink)) {
    sink$loop <- frame
  }
  invisible(sink)
}

# @keywords internal
fold_warn_disarm <- function() {
  sink <- fallback_reasons$cur$fold
  if (!is.null(sink)) {
    sink$loop <- NULL
  }
  invisible(NULL)
}

# Record the plain warning `w` a fold raised: the dot the armed loop is on (the
# index `i` of its frame, and the user's dot it comes from). `call` replaces the
# condition's call when the fold knows the call it stands for (a pure op
# evaluated on its values: `sqrt(-1)`, which R's own warning would name
# `.Primitive("sqrt")(-1)`).
# @keywords internal
fold_warn_record <- function(sink, w, call = NULL) {
  frame <- sink$loop
  i <- get0("i", frame, inherits = FALSE)
  # (a loop that has `provenance` means it; filter_run() holds `origin`)
  origin <- if (exists("provenance", frame, inherits = FALSE)) {
    .subset2(get("provenance", frame, inherits = FALSE), "origin")
  } else {
    get0("origin", frame, inherits = FALSE)
  }
  dot <- if (length(i) == 1L && !is.na(i)) {
    if (is.null(origin)) i else origin[[i]]
  } else {
    NA_integer_
  }
  if (!is.null(call)) {
    w$call <- call
  }
  sink$items[[length(sink$items) + 1L]] <- list(cnd = w, i = i, dot = dot)
  invisible(NULL)
}

# Split the plain warnings `first` an evaluation raised by the ones a second run of
# the same evaluation raised again (`second`, matched by message, each used once):
# `repeated` are the call's own, which whoever evaluates the call next raises
# again; `once` did not come again, so they came from a value R computes once (a
# promise it forced) and nothing will raise them but us (rule P, see
# ir_fold_eval()). Runs only when something warned.
# @keywords internal
fold_warn_split <- function(first, second) {
  msgs <- vapply(second, conditionMessage, character(1))
  repeated <- list()
  once <- list()
  for (w in first) {
    k <- match(conditionMessage(w), msgs)
    if (is.na(k)) {
      once[[length(once) + 1L]] <- w
    } else {
      repeated[[length(repeated) + 1L]] <- w
      msgs[[k]] <- NA_character_
    }
  }
  list(repeated = repeated, once = once)
}

# The call goes to the CPU: dplyr evaluates the dots again and raises its own
# warnings, so what this call collected is dropped, except the dots whose value
# the rerun gets inlined (fold_warn_keep(): keys of the loop's `i`).
# @keywords internal
fold_warn_drop <- function() {
  col <- fallback_reasons$cur
  sink <- col$fold
  if (is.null(sink)) {
    return(invisible(NULL))
  }
  from <- col$fold_from %||% 0L
  items <- sink$items
  if (length(items) > from) {
    keep <- col$fold_keep
    own <- seq_along(items) > from
    if (length(keep) > 0L) {
      own <- own & !vapply(items, function(it) isTRUE(it$i %in% keep), logical(1))
    }
    sink$items <- items[!own]
  }
  invisible(NULL)
}

# The values of these dots (their index `i` in the loop) are inlined into the
# CPU rerun, which does not evaluate them: their warnings stay.
# @keywords internal
fold_warn_keep <- function(consts) {
  col <- fallback_reasons$cur
  if (!is.null(col$fold) && length(consts) > 0L) {
    col$fold_keep <- suppressWarnings(as.integer(names(consts)))
  }
  invisible(NULL)
}

# Signal dplyr's one condition for what the call collected, named as the verb
# was called (`default`: `mutate`, `group_by`, ..., or what a caller marked).
# Called once the native route succeeded; a call that does not own the sink
# (group_by()'s inner mutate()) leaves it to the owner. `labels` maps a user
# dot index to the name to show (group_by() computed keys name themselves).
# @keywords internal
fold_warn_signal <- function(default, frame = NA_integer_, labels = NULL) {
  col <- fallback_reasons$cur
  sink <- col$fold
  # (nothing collected, the usual call: nothing more to look at)
  if (is.null(sink) || length(sink$items) == 0L || !isTRUE(col$fold_owner)) {
    return(invisible(NULL))
  }
  fold_warn_signal_sink(sink, default, frame, labels)
}

# @keywords internal
fold_warn_signal_sink <- function(sink, default, frame = NA_integer_, labels = NULL) {
  items <- sink$items
  sink$items <- list()
  if (length(items) == 0L) {
    return(invisible(NULL))
  }
  first <- items[[1L]]
  user_dots <- sink$user_dots
  dot <- first$dot
  if (is.null(user_dots) || is.na(dot) || dot > length(user_dots)) {
    # (a dot that can't be named: the warnings as they were)
    for (it in items) {
      rlang::cnd_signal(it$cnd)
    }
    return(invisible(NULL))
  }
  labels <- labels %||% sink$labels
  name <- if (is.null(labels)) names(user_dots)[dot] else labels[[dot]]
  head <- minmax_verb_head(default, frame)
  dplyr_warning_signal(head, length(items), name, rlang::quo_get_expr(user_dots[[dot]]), first$cnd)
}
