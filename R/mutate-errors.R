# dplyr's error context for the dots of mutate(), transmute(), filter() and summarise()
# on the native route.
#
# dplyr evaluates every dot inside `withCallingHandlers(error = )` (mutate_cols()) and
# re-raises what a dot throws as
#
#   abort(c(i = "In argument: `<label>`.", i = "In group 1: `<keys>`."),
#         class = "dplyr:::mutate_error", parent = <the error>, call = <verb>)
#
# The loops over the dots (parse_mutate_dots(), phase "eval", and expand_across_dots(),
# phase "expand") run inside one such handler each, which calls mutate_dot_error().
# Nothing is recorded per call or per dot: the handler reads the loop index from the
# loop's frame, and the user's dots, table and groups from the frame of the verb's
# function (`user_dots`, `.data`, `fallback_data`, `verb_groups`, `by_given`, `rowwise`).
# An error raised anywhere else (lowering, a CPU fallback, `.by`/`.keep`/relocate) is not
# wrapped; dplyr doesn't wrap those either.
#
# Per kind of dot, as in dplyr:
# - a plain dot is evaluated once per group: a group bullet, the error as parent;
# - an unnamed `across()` with no `...` is expanded before the groups run: an error in the
#   expansion (`.cols`, `.fns`) has no group bullet; one that computes a column has it, and
#   an extra layer "Can't compute column `<col>`." (call `across()`) above the error;
# - any other across(), and if_any()/if_all() in mutate(), run per group as functions:
#   always the group bullet; the "Can't compute column" layer (with the call as the user
#   wrote it) only for an error while a column is computed.

# Conditions the loops never wrap: cuplyr's own runtime errors, which are not what the
# user's dot threw.
mutate_error_passthrough <- c(
  "cuplyr_error_gpu", "cuplyr_error_gpu_oom", "cuplyr_error_gpu_fatal", "cuplyr_error_fallback",
  "cuplyr_error_internal", "cuplyr_error_unsupported_class", "cuplyr_error_sum_overflow",
  "cuplyr_error_table_invalid", "cuplyr::TableGoneError"
)

# The `error =` handler of a dot loop, called from a closure defined in the loop's
# function. `i` indexes `provenance`'s expanded dots in the "eval" phase, the user's dots
# in the "expand" phase; `names` are the expanded dots' names. `run` is the frame that
# holds the user's dots, groups and table: by default the caller of the loop's function;
# filter_run() has the loop in its own frame and passes that. Returns (the error goes on)
# unless it can raise dplyr's.
mutate_dot_error <- function(cnd, i, phase, provenance, names, verb, run = NULL) {
  # (filter() reports a `&&` of a column itself)
  if (inherits(cnd, mutate_error_passthrough) ||
      (identical(verb, "filter") && inherits(cnd, "cuplyr_error_short_circuit"))) {
    return(invisible(NULL))
  }
  if (is.null(run)) {
    # the loop's function, then the verb's
    loop <- parent.env(parent.frame())
    run <- rlang::eval_bare(quote(base::parent.frame()), loop)
  }
  # (a rowwise call's native attempt abandons on any error: dplyr gives its own
  # from the rerun; a loop called from elsewhere has no user dots to name)
  user_dots <- get0("user_dots", run, inherits = FALSE)
  if (is.null(user_dots) || isTRUE(get0("rowwise", run, inherits = FALSE))) {
    return(invisible(NULL))
  }
  args <- tryCatch(
    mutate_dot_error_args(cnd, i, phase, provenance, names, verb, run, user_dots),
    error = function(e) NULL
  )
  if (is.null(args)) {
    return(invisible(NULL))
  }
  rlang::abort(
    args$bullets, class = if (verb %in% c("mutate", "transmute")) "dplyr:::mutate_error",
    parent = args$parent, call = verb_error_call(run)
  )
}

# What mutate_dot_error() raises: the bullets and the parent. Anything that
# goes wrong while it is worked out leaves the user's own error as it is.
mutate_dot_error_args <- function(cnd, i, phase, provenance, names, verb, run, user_dots) {
  eval_phase <- identical(phase, "eval")
  origin <- if (eval_phase && !is.null(provenance)) provenance$origin[i] else i
  kind <- if (eval_phase && !is.null(provenance)) provenance$kind[i] else "dot"
  quo <- user_dots[[origin]]
  expr <- rlang::quo_get_expr(quo)
  user_name <- names(user_dots)[origin]
  named <- length(user_name) > 0L && !is.na(user_name) && nzchar(user_name)

  # dplyr expands an unnamed across() without `...` before the groups run
  head <- call_head_name(expr)
  across_dot <- !named && identical(head, "across")
  expands <- across_dot && isTRUE(tryCatch(mutate_error_across_expands(expr), error = function(e) FALSE))
  # (the call of the function the user wrote, for an error it reports itself)
  written <- if (is.call(expr)) as.call(list(expr[[1L]]))

  bullets <- c(i = paste0("In argument: `", mutate_error_label(user_name, expr), "`."))
  # A group is current only while a dot is evaluated, not while an across() is expanded
  # (nor, in filter(), an if_any()/if_all()).
  if (!(identical(phase, "expand") && (expands || identical(verb, "filter")))) {
    group <- tryCatch(mutate_error_group_bullet(run, phase, verb), error = function(e) NULL)
    if (!is.null(group)) {
      bullets <- c(bullets, i = group)
    }
  }

  # An error while a column is computed has the layer of across() / if_any() (one that
  # can't be built leaves the error as the parent, still wrapped)
  parent <- cnd
  if (identical(kind, "dot")) {
    parent <- object_not_found_parent(cnd, expr, rlang::quo_get_env(quo))
  }
  if (eval_phase && kind %in% c("across", "combined") && verb %in% c("mutate", "transmute")) {
    parent <- tryCatch({
      # (the column the expansion stands for; an if_any()'s first one)
      col <- provenance$col[i] %||% if (identical(kind, "across")) names[i]
      if (length(col) == 1L && !is.na(col) && nzchar(col)) {
        rlang::error_cnd(
          message = paste0("Can't compute column `", col, "`."),
          call = if (identical(kind, "across") && expands) call("across") else written,
          parent = cnd
        )
      } else {
        cnd
      }
    }, error = function(e) cnd)
  }
  list(bullets = bullets, parent = parent)
}

# TRUE iff dplyr's expand_across() expands this unnamed across() call.
mutate_error_across_expands <- function(expr) {
  across_expands(as.list(rlang::call_match(expr, across_proto, defaults = FALSE))[-1L])
}

# dplyr's error_label_named(name, expr) of a user dot.
mutate_error_label <- function(name, expr) {
  label <- mutate_error_expr_label(expr)
  if (length(name) == 0L || is.na(name) || !nzchar(name)) label else paste0(name, " = ", label)
}

# dplyr's expr_as_label(): as_label() strips `.data$x` / `.data[["x"]]`, so
# those are deparsed; rlang's infix labelling is off.
mutate_error_expr_label <- function(expr) {
  if (rlang::is_call(expr, c("[[", "$")) && identical(expr[[2L]], quote(.data))) {
    deparse(expr)[[1L]]
  } else {
    rlang::with_options("rlang:::use_as_label_infix" = FALSE, rlang::as_label(expr))
  }
}

# "In group 1: `g = 1`." for the first group the call evaluates, or NULL when it is not
# grouped or has no rows (dplyr: a mask of size 0 is not grouped). A grouped table's first
# group is the first of its sorted keys, `.by`'s is the key of row 1. The table is the one
# before cur_group_id()'s substitution: `fallback_data`, or `.data` while across() is
# still being expanded.
mutate_error_group_bullet <- function(run, phase, verb) {
  by <- isTRUE(get0("by_given", run, inherits = FALSE))
  groups <- if (!identical(verb, "summarise")) {
    get0("verb_groups", run, inherits = FALSE)
  } else if (by) {
    get0("by_cols", run, inherits = FALSE)
  } else {
    .subset2(get0(".data", run, inherits = FALSE), "groups")
  }
  if (length(groups) == 0L) {
    return(NULL)
  }
  data <- get0(if (identical(phase, "eval")) "fallback_data" else ".data", run, inherits = FALSE)
  if (by) {
    first <- tibble::as_tibble(dplyr::collect(dplyr::slice_head(data, n = 1L)))
    if (nrow(first) == 0L) {
      return(NULL)
    }
    keys <- first[1L, groups, drop = FALSE]
  } else {
    gd <- dplyr::group_data(data)
    # (a table with no rows has no current group, also when it has empty groups)
    if (sum(lengths(gd$.rows)) == 0L) {
      return(NULL)
    }
    keys <- gd[1L, setdiff(names(gd), ".rows"), drop = FALSE]
  }
  paste0("In group 1: ", mutate_error_group_details(keys), ".")
}

# dplyr's group_labels_details(): "`a = 1, b = 2`" (cli's code style).
mutate_error_group_details <- function(keys) {
  keys <- vapply(keys, pillar::format_glimpse, character(1))
  labels <- paste0(names(keys), " = ", keys)
  labels <- cli::cli_vec(labels, style = list("vec-last" = ", ", "vec-sep2" = ", "))
  cli::format_inline("{.code {labels}}")
}

# Run `expr`, a CPU route's `dplyr::mutate()`/`dplyr::transmute()` call, so that dplyr
# reports the user's verb call. dplyr names the call dplyr_error_call() finds through a
# `.__dplyr_error_call__.` binding in the frame that called its verb: bound to the frame of
# the mutate.tbl_gpu()/transmute.tbl_gpu() call (an environment, because dplyr's warning
# handler takes a backtrace up to it), dplyr signals its conditions with the call as the
# user wrote it. With no verb frame on the stack (a plan run by collect()), an error that
# names dplyr's verb is signalled again with `verb`'s call.
cpu_verb_call <- function(expr, verb) {
  frame <- cpu_verb_frame()
  if (!is.null(frame)) {
    caller <- parent.frame()
    caller$.__dplyr_error_call__. <- frame
    return(expr)
  }
  withCallingHandlers(expr, error = function(cnd) {
    call <- cnd$call
    if (is.call(call) &&
        (identical(call[[1L]], quote(dplyr::mutate)) || identical(call[[1L]], quote(dplyr::transmute)))) {
      cnd$call <- call(verb)
      rlang::cnd_signal(cnd)
    }
  })
}

# The frame of the innermost mutate.tbl_gpu()/transmute.tbl_gpu() call on the
# stack (of the outermost of a method calling itself, the user's call), or NULL.
# A call evaluated in an environment that is no running frame's (a data mask:
# eval_tidy(), another verb's argument; magrittr's `%>%`) has its own frame
# number as its parent in sys.parents(), so the walk goes on only while the
# parent is a smaller frame number: otherwise it never ends.
cpu_verb_frame <- function() {
  parents <- sys.parents()
  for (k in rev(seq_len(sys.nframe() - 1L))) {
    fn <- sys.function(k)
    if (identical(fn, mutate.tbl_gpu) || identical(fn, transmute.tbl_gpu)) {
      while (parents[k] > 0L && parents[k] < k && identical(sys.function(parents[k]), fn)) {
        k <- parents[k]
      }
      return(sys.frame(k))
    }
  }
  NULL
}
