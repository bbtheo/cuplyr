# The error call and the missing-column errors every verb shares.
#
# dplyr reports an error against the call the user made (`filter()`, `count()`,
# `add_tally()`), found by dplyr_error_call(): start at the verb's frame and follow the
# `.__dplyr_error_call__.` binding of the frame that called it, as often as there is one.
# verb_error_call() is that walk, started at the user-level call (error_entry_frame()), for
# every error cuplyr raises itself; fallback_error_call() makes dplyr's own errors on a CPU
# route report the same. On the success path of a verb only the summarise() dot check, a
# handler around the key parses of count()/distinct() and around group_by()'s mutate(), and
# relocate()'s selection run.

# The number of the running call whose frame is `frame`, 0L when there is none.
frame_number <- function(frame) {
  frames <- sys.frames()
  for (k in rev(seq_along(frames))) {
    if (identical(frames[[k]], frame)) {
      return(k)
    }
  }
  0L
}

# The user-level call that `frame` belongs to, as dplyr reports errors of it: the frame of
# that call, or the call a `.__dplyr_error_call__.` binding up the stack points at. NULL
# when `frame` is not a running call (nothing to report).
verb_error_call <- function(frame = parent.frame()) {
  n <- frame_number(frame)
  if (n == 0L) {
    return(NULL)
  }
  call <- error_entry_frame(n)
  while (is.environment(call)) {
    caller <- rlang::eval_bare(quote(base::parent.frame()), call)
    caller_call <- caller[[".__dplyr_error_call__."]]
    if (is.null(caller_call)) {
      break
    }
    call <- caller_call
  }
  call
}

# The frame of the user-level call that frame `n` (cuplyr code) works for, as its errors
# name it: gpu_entry_frame()'s. While dplyr::bind_rows()/bind_cols() hands a bind to
# cuplyr (vctrs_delegate_dplyr_binder()), the entry is vec_proxy.tbl_gpu(), which vctrs
# called for dplyr: then it is dplyr's binder frame, the innermost one below the entry.
# (The release scope stays with gpu_entry_frame().)
error_entry_frame <- function(n) {
  entry <- gpu_entry_frame(n)
  delegating <- vctrs_state$delegating
  if (length(delegating) > 0L) {
    binder <- NULL
    at <- 0L
    for (key in names(delegating)) {
      k <- frame_number(delegating[[key]])
      if (k > at && k < entry) {
        binder <- delegating[[key]]
        at <- k
      }
    }
    if (!is.null(binder)) {
      return(binder)
    }
  }
  sys.frame(entry)
}

# `expr_fn`, the function a CPU fallback runs dplyr's verb in, with the frame of the user's
# call bound as the `.__dplyr_error_call__.` its frame hands dplyr: dplyr then signals its
# own errors and warnings with the user's call (`slice_max()`, `add_tally()`), not its
# internal one (`dplyr::summarise(.data = tbl, ...)`). `frame` is the frame gpu_fallback()
# was called from.
fallback_error_call <- function(expr_fn, frame) {
  n <- frame_number(frame)
  if (n == 0L || !is.function(expr_fn) || is.primitive(expr_fn)) {
    return(expr_fn)
  }
  bind <- call("<-", quote(.__dplyr_error_call__.), error_entry_frame(n))
  body(expr_fn) <- call("{", bind, body(expr_fn))
  expr_fn
}

# The error rlang raises for `.data$xx` / `.data[["xx"]]` (`expr`, written in `env`) of a
# column that is not among `names`, raised by rlang itself: `expr` is evaluated against the
# pronoun of a mask holding `names`. An internal error if it evaluates anyway.
stop_data_pronoun_missing <- function(expr, env, names, name = NULL) {
  names <- unique(names)
  mask <- stats::setNames(vector("list", length(names)), names)
  cnd <- tryCatch(
    {
      rlang::eval_tidy(rlang::new_quosure(expr, env), data = mask)
      NULL
    },
    error = function(e) e
  )
  if (inherits(cnd, "rlang_error_data_pronoun_not_found")) {
    rlang::cnd_signal(cnd)
  }
  rlang::abort(
    paste0("Column `", name %||% as.character(expr[[3L]]), "` is missing from the data but evaluating `", rlang::expr_text(expr), "` did not fail."),
    class = "cuplyr_error_internal"
  )
}

# R's own "object not found" error, the parent of dplyr's "In argument: ..." of a dot that
# reads a name that is no column and bound nowhere.
object_not_found_error <- function(name) {
  simpleError(paste0("object '", name, "' not found"))
}

# R's error for reading `nm` from `env` where it is an argument the caller left missing,
# raised by evaluating it there. dplyr's mask evaluates the name with no call of its own, so
# neither has this one.
missing_arg_error <- function(nm, env) {
  cnd <- tryCatch(
    {
      eval(as.name(nm), env)
      NULL
    },
    error = function(e) e
  )
  if (is.null(cnd)) {
    rlang::abort(paste0("Reading `", nm, "` was expected to fail, as a missing argument."),
                 class = "cuplyr_error_internal")
  }
  cnd$call <- NULL
  cnd
}

# The error a dot raises for `miss`, what certain_eval_walk() found, looked up in the names
# `scope`.
missing_name_error <- function(miss, scope) {
  if (!is.null(miss$nofun)) {
    simpleError(paste0("could not find function \"", as.character(miss$nofun[[1L]]), "\""), call = miss$nofun)
  } else if (!is.null(miss$missing)) {
    missing_arg_error(miss$name, miss$missing)
  } else if (is.null(miss$pronoun)) {
    object_not_found_error(miss$name)
  } else {
    tryCatch(stop_data_pronoun_missing(miss$pronoun, miss$env, scope, miss$name), error = function(e) e)
  }
}

# The calls the missing-column walk (certain_eval_walk()) goes through, by how R evaluates
# their arguments. A head counts only when it is the function named here, as found from the
# dot's environment (a user's own `mean()` is not); any other call ends the walk with no
# verdict, as it may never read an argument (`if`, `switch()`, `&&`, the `...` of an S3
# generic, a user function) or fail with an error of its own first.
#
# "written": builtins, and the specials log(), round() and signif(). Every argument is
# evaluated, in the order written, before the function runs and before its arity is checked.
# The walk reads them all.
certain_written_heads <- c(
  "+", "-", "*", "/", "^", "%%", "%/%", "==", "!=", "<", ">", "<=", ">=", "&", "|",
  "!", "(", "is.na", "abs", "sqrt", "exp", "log", "round", "signif",
  "sum", "min", "max", "prod", "any", "all"
)

certain_head_rule <- c(
  stats::setNames(rep("written", length(certain_written_heads)), certain_written_heads),
  # "x_first": closures that force the argument matched to `x` before anything else, and may
  # never read the others: mean(), median() and quantile() are `UseMethod()` on `x`, IQR()
  # reaches quantile()'s dispatch, dplyr's first() and last() call nth(), whose first line
  # is `vec_size(x)`. The walk reads `x` only.
  mean = "x_first", median = "x_first", quantile = "x_first", IQR = "x_first",
  first = "x_first", last = "x_first", nth = "x_first",
  # "x_after_literals": closures that read `na.rm` before `x`, so `x` is the first thing that
  # can fail only when every other argument is a number or TRUE/FALSE. The walk reads `x`
  # only, and only then.
  var = "x_after_literals", sd = "x_after_literals", mad = "x_after_literals",
  # dplyr's n() takes no argument and can't fail in a summarise().
  n = "none",
  # "dots": dplyr's n_distinct() looks at the dots without forcing them, then forces them in
  # order; `na.rm` is read after. The walk reads the unnamed arguments when every named one
  # is `na.rm`.
  n_distinct = "dots"
)

# Where the functions above come from (base for the rest).
certain_head_pkg <- c(
  median = "stats", quantile = "stats", IQR = "stats", var = "stats", sd = "stats",
  mad = "stats", first = "dplyr", last = "dplyr", nth = "dplyr", n = "dplyr",
  n_distinct = "dplyr"
)

# Of those, the calls certain to evaluate without an error, to an atomic numeric or logical
# vector, when every argument the walk read is one: the builtin operators and math functions
# (with the arity they take and no argument names; any arguments for the Summary group),
# mean(), median(), var(), sd() and mad() of `x` with at most an `na.rm` that is a number or
# TRUE/FALSE, n(), and n_distinct() of one unnamed vector (two may not recycle). first() and
# last() of `x` alone give a value of x's kind. The others can fail (quantile() on an NA
# without `na.rm`, nth() on its `n`) and never complete.
certain_summary_heads <- c("sum", "min", "max", "prod", "any", "all")
certain_unary_heads <- c("!", "(", "is.na", "abs", "sqrt", "exp")
certain_complete_x_heads <- c("mean", "median", "var", "sd", "mad")
certain_kind_x_heads <- c("first", "last")

# Calls dplyr rewrites before R sees them, and so never looks up (n() for count(wt =), which
# reads it as syntax).
certain_syntax_heads <- c("across", "if_any", "if_all", "pick", "desc", "n")

# A literal argument that `if ()` reads without an error.
certain_flag_literal <- function(a) {
  (is.numeric(a) || is.logical(a)) && length(a) == 1L && !is.na(a)
}

# GPU types a column is an atomic number or logical of, on dplyr's side too.
certain_num_types <- c("BOOL8", "INT8", "INT16", "INT32", "UINT8", "UINT16", "FLOAT32", "FLOAT64")

# The columns of `schema`, split into those that are atomic numbers or logicals (`num`: not
# a factor, a date, a string or an integer64) and the rest (`any`).
certain_schema_kinds <- function(schema) {
  nms <- schema$names
  is_num <- schema$types %in% certain_num_types & !nms %in% names(schema$factor_levels)
  list(num = unique(nms[is_num]), any = unique(nms[!is_num]))
}

# The function a head of certain_head_rule stands for (looked up once a session).
certain_head_fun <- function(h) {
  fun <- certain_head_funs[[h]]
  if (is.null(fun)) {
    pkg <- certain_head_pkg[h]
    fun <- if (is.na(pkg)) get(h, envir = baseenv()) else getExportedValue(pkg, h)
    assign(h, fun, envir = certain_head_funs)
  }
  fun
}
certain_head_funs <- new.env(parent = emptyenv())

# The kind of a value, as certain_eval_walk() counts it: "num" for a number or logical with
# no class, "any" for any other vector, "null" for NULL (a dot of it makes no column),
# "value" for the rest (a function, an environment: no dot result dplyr accepts).
certain_value_kind <- function(v) {
  if (is.null(v)) {
    "null"
  } else if ((is.numeric(v) || is.logical(v)) && !is.object(v)) {
    "num"
  } else if (vctrs::obj_is_vector(v)) {
    "any"
  } else {
    "value"
  }
}

# How the lookup of `nm` from `env` evaluates: "unbound" (R's "object not found"), "missing"
# (an argument the caller left missing), the value's kind (certain_value_kind()), or NULL for
# a binding whose lookup runs code (a promise not yet forced, an active binding), which may
# fail first.
certain_binding_kind <- function(nm, env) {
  while (!identical(env, emptyenv())) {
    if (exists(nm, envir = env, inherits = FALSE)) {
      if (bindingIsActive(nm, env) || isTRUE(rlang::env_binding_are_lazy(env, nm))) {
        return(NULL)
      }
      # (mget() returns a missing argument where get() raises its error)
      v <- mget(nm, envir = env)
      if (identical(v[[1L]], quote(expr = ))) {
        return("missing")
      }
      return(certain_value_kind(v[[1L]]))
    }
    env <- parent.env(env)
  }
  "unbound"
}

# Walk `expr` in R's evaluation order for a name that is certain to be looked up before
# anything else could fail or stop the walk, and that is no column of the data (`num`, `any`,
# from certain_schema_kinds()) and bound nowhere from `env` up, or bound to an argument left
# missing; or for the head of a call that names no function there (R looks a call's function
# up before it evaluates an argument). Nothing is evaluated.
#
# Returns list(hit =, kind =). `hit` is the verdict: list(name =) for a bare name, list(name
# =, missing = <env>) for a missing argument, list(nofun = <call>) for a function that is not
# there, list(pronoun =, env =, name =) for a `.data$xx` that is not there, or NULL. `kind`
# is the certain_value_kind() of `expr` when it certainly evaluates without an error, else
# NULL.
certain_eval_walk <- function(expr, env, num, any) {
  state <- new.env(parent = emptyenv())
  state$hit <- NULL
  # (a lookup R would make that fails here, a promise forced in a function's
  # lookup, say: no verdict)
  kind <- tryCatch(certain_walk(expr, env, num, any, state), error = function(e) {
    state$hit <- NULL
    NULL
  })
  list(hit = state$hit, kind = kind)
}

# The walk of certain_eval_walk() at `e`: returns the kind and records a verdict in
# `state$hit`.
certain_walk <- function(e, env, num, any, state) {
  if (rlang::is_quosure(e)) {
    return(certain_walk(rlang::quo_get_expr(e), rlang::quo_get_env(e), num, any, state))
  }
  if (rlang::is_missing(e)) {
    return(NULL)
  }
  if (is.symbol(e)) {
    nm <- as.character(e)
    if (nm %in% num) {
      return("num")
    }
    if (nm %in% any) {
      return("any")
    }
    # (`...` and `..1` are read through the dots, which may hold anything)
    if (nm %in% c(".data", ".env", "...") || grepl("^\\.\\.[0-9]+$", nm)) {
      return(NULL)
    }
    kind <- certain_binding_kind(nm, env)
    if (identical(kind, "unbound")) {
      state$hit <- list(name = nm)
      return(NULL)
    }
    if (identical(kind, "missing")) {
      state$hit <- list(name = nm, missing = env)
      return(NULL)
    }
    return(kind)
  }
  if (!is.call(e)) {
    if ((is.numeric(e) || is.logical(e)) && length(e) == 1L && !is.object(e)) {
      return("num")
    }
    return(if (is.null(e)) "null" else if (vctrs::obj_is_vector(e)) "any" else "value")
  }
  if (is_data_pronoun_call(e)) {
    nm <- pronoun_call_name(e, env, list(names = c(num, any)))
    if (is.null(nm)) {
      return(NULL)
    }
    if (nm %in% num) {
      return("num")
    }
    if (nm %in% any) {
      return("any")
    }
    state$hit <- list(pronoun = e, env = env, name = nm)
    return(NULL)
  }
  # (`base::sum()` as count(wt =) writes it: the package must be the function's)
  head <- e[[1L]]
  qualified <- rlang::is_call(head, "::", n = 2L) && is.symbol(head[[2L]]) && is.symbol(head[[3L]])
  if (qualified) {
    h <- as.character(head[[3L]])
  } else if (is.symbol(head)) {
    h <- as.character(head)
    fun <- get0(h, envir = env, mode = "function")
    if (is.null(fun)) {
      if (!h %in% certain_syntax_heads) {
        state$hit <- list(nofun = e)
      }
      return(NULL)
    }
  } else {
    return(NULL)
  }
  rule <- unname(certain_head_rule[h])
  if (is.na(rule)) {
    return(NULL)
  }
  if (qualified) {
    pkg <- unname(certain_head_pkg[h])
    if (!identical(as.character(head[[2L]]), if (is.na(pkg)) "base" else pkg)) {
      return(NULL)
    }
  } else if (!identical(fun, certain_head_fun(h))) {
    return(NULL)
  }
  args <- as.list(e)[-1L]
  arg_names <- names(args) %||% rep("", length(args))
  if (identical(rule, "written")) {
    kinds <- character(length(args))
    for (k in seq_along(args)) {
      kind <- certain_walk(args[[k]], env, num, any, state)
      if (is.null(kind)) {
        return(NULL)
      }
      kinds[k] <- kind
    }
    n <- length(args)
    shape <- if (h %in% certain_summary_heads) {
      TRUE
    } else if (any(nzchar(arg_names))) {
      FALSE
    } else if (h %in% c("+", "-", "log", "round", "signif")) {
      n %in% 1:2
    } else if (h %in% certain_unary_heads) {
      n == 1L
    } else {
      n == 2L
    }
    return(if (shape && all(kinds == "num")) "num")
  }
  if (identical(rule, "none")) {
    return(if (length(args) == 0L) "num")
  }
  if (identical(rule, "dots")) {
    unnamed <- arg_names == ""
    if (!any(unnamed) || !all(arg_names %in% c("", "na.rm"))) {
      return(NULL)
    }
    for (a in args[unnamed]) {
      kind <- certain_walk(a, env, num, any, state)
      if (is.null(kind)) {
        return(NULL)
      }
    }
    complete <- sum(unnamed) == 1L && kind %in% c("num", "any") &&
      all(vapply(args[!unnamed], certain_flag_literal, logical(1)))
    return(if (complete) "num")
  }
  # "x_first", "x_after_literals": the argument R matches to `x` (an empty or
  # `...` argument, or a call R can't match, gives no verdict). Each of these
  # functions has `x` first, so one unnamed argument is it.
  if (length(args) == 1L && !nzchar(arg_names)) {
    if (identical(args[[1L]], quote(...))) {
      return(NULL)
    }
    matched <- list(x = args[[1L]])
  } else {
    if (any(vapply(args, function(a) rlang::is_missing(a) || identical(a, quote(...)), logical(1)))) {
      return(NULL)
    }
    matched <- tryCatch(as.list(match.call(certain_head_fun(h), e))[-1L], error = function(err) NULL)
    if (is.null(matched) || !"x" %in% names(matched)) {
      return(NULL)
    }
  }
  others <- matched[names(matched) != "x"]
  flags <- all(vapply(others, certain_flag_literal, logical(1)))
  if (identical(rule, "x_after_literals") && !flags) {
    return(NULL)
  }
  kind <- certain_walk(matched[["x"]], env, num, any, state)
  if (is.null(kind)) {
    return(NULL)
  }
  if (h %in% certain_kind_x_heads) {
    return(if (length(others) == 0L && kind %in% c("num", "any")) kind)
  }
  if (identical(kind, "num") && h %in% certain_complete_x_heads && flags && all(names(others) == "na.rm")) "num"
}

# certain_eval_walk()'s verdict on `expr`, or NULL: arrange()'s check of a key it can't sort
# by natively.
expr_first_certain_missing <- function(expr, env, schema) {
  cols <- certain_schema_kinds(schema)
  certain_eval_walk(expr, env, cols$num, cols$any)$hit
}

# dplyr's error for a summarise() dot that reads a column the data lacks, raised before any
# CPU fallback is decided (a missing column is the user's typo, not a reason to run on the
# CPU): R's `object 'xx' not found` or rlang's `.data$xx` error (or a missing argument's, or
# "could not find function") as the parent of "In argument: `<dot>`.". dplyr evaluates the
# dots in order, each seeing the columns the ones before it make, and reports the first that
# fails. So a dot gives a verdict only for a name it is certain to read first
# (certain_eval_walk()), and only when every dot before it is certain to evaluate to a vector
# and to make a column of a known name: its own, or, unnamed, its label when its value is
# certainly one atomic vector (any other may be a data frame, which dplyr unpacks). The check
# ends at the first dot that is not; anything uncertain leaves the call to the route it
# takes anyway.
# `dots` are the user's quosures, `schema` the input's, `run` summarise_impl()'s frame.
summarise_missing_column_check <- function(dots, schema, run = parent.frame()) {
  # (a dot whose every name is a column, and with no `.data` pronoun, has nothing
  # to report: the common case, settled by one C walk per dot)
  in_names <- schema$names
  reads_other <- vapply(dots, function(quo) {
    vars <- all.vars(rlang::quo_get_expr(quo))
    !all(vars %in% in_names) || ".data" %in% vars
  }, logical(1), USE.NAMES = FALSE)
  if (!any(reads_other)) {
    return(invisible(NULL))
  }
  last <- max(which(reads_other))
  cols <- certain_schema_kinds(schema)
  num <- cols$num
  any <- cols$any
  nms <- names(dots) %||% rep("", length(dots))
  for (i in seq_len(last)) {
    quo <- dots[[i]]
    res <- certain_eval_walk(rlang::quo_get_expr(quo), rlang::quo_get_env(quo), num, any)
    if (!is.null(res$hit)) {
      parent <- missing_name_error(res$hit, c(num, any))
      args <- mutate_dot_error_args(parent, i, "expand", NULL, NULL, "summarise", run, dots)
      rlang::abort(args$bullets, parent = parent, call = verb_error_call(run))
    }
    # (a NULL makes no column: dplyr skips the dot; a value that is no vector is
    # dplyr's error at this dot)
    if (i == last || is.null(res$kind) || identical(res$kind, "value")) {
      break
    }
    if (identical(res$kind, "null")) {
      next
    }
    new <- if (!is.na(nms[[i]]) && nzchar(nms[[i]])) {
      nms[[i]]
    } else if (identical(res$kind, "num")) {
      dot_label(quo)
    }
    if (is.null(new)) {
      break
    }
    num <- setdiff(num, new)
    any <- setdiff(any, new)
    if (identical(res$kind, "num")) num <- c(num, new) else any <- c(any, new)
  }
  invisible(NULL)
}

# dplyr 1.2.1's eval_relocate(): the positions of a relocate() selection, a named integer
# vector of every column. Not tidyselect's own eval_relocate(), whose errors say "Can't
# relocate columns..." where dplyr's say "Can't select columns that don't exist.".
eval_relocate_dplyr <- function(expr, data, before = NULL, after = NULL,
                                before_arg = "before", after_arg = "after",
                                env = rlang::caller_env(), error_call = rlang::caller_env()) {
  sel <- tidyselect::eval_select(expr = expr, data = data, env = env, error_call = error_call)
  # a column renamed several times keeps only its last instance
  sel <- vctrs::vec_slice(sel, which(!duplicated(sel, fromLast = TRUE)))
  n <- length(data)

  before <- rlang::as_quosure(before, env = env)
  after <- rlang::as_quosure(after, env = env)
  has_before <- !rlang::quo_is_null(before)
  has_after <- !rlang::quo_is_null(after)

  if (has_before && has_after) {
    rlang::abort(paste0("Can't supply both `", before_arg, "` and `", after_arg, "`."), call = error_call)
  }
  if (has_before) {
    where <- unname(tidyselect::eval_select(before, data, env = env, error_call = error_call))
    # (an empty `.before` selection puts `sel` first)
    where <- if (length(where) == 0L) 1L else min(where)
  } else if (has_after) {
    where <- unname(tidyselect::eval_select(after, data, env = env, error_call = error_call))
    # (an empty `.after` selection puts `sel` last)
    where <- (if (length(where) == 0L) n else max(where)) + 1L
  } else {
    where <- 1L
  }

  lhs <- rlang::seq2(1L, where - 1L)
  rhs <- rlang::seq2(where, n)
  lhs <- setdiff(lhs, sel)
  rhs <- setdiff(rhs, sel)
  names <- names(data)
  names(lhs) <- names[lhs]
  names(rhs) <- names[rhs]
  vctrs::vec_c(lhs, sel, rhs)
}

# The parent of a dot's "In argument: ..." when the dot raised R's "object 'xx' not found":
# the native parser reads a call's arguments, where R looks the function up first, so a
# function that can't be found from the dot's environment (dplyr not attached, say) is R's
# "could not find function" error when that lookup comes before the missing object in
# evaluation order. Any other error is returned as it is.
object_not_found_parent <- function(cnd, expr, env) {
  if (!identical(class(cnd), c("simpleError", "error", "condition"))) {
    return(cnd)
  }
  m <- regmatches(cnd$message, regexec("^object '(.*)' not found$", cnd$message))[[1L]]
  if (length(m) != 2L) {
    return(cnd)
  }
  unevaluated <- c("function", "~", "quote", "bquote", "expression", "substitute", "::", ":::", "$", "@")
  walk <- function(e) {
    if (rlang::is_quosure(e)) {
      return(NULL)
    }
    if (is.symbol(e)) {
      return(if (identical(as.character(e), m[[2L]])) "object")
    }
    if (!is.call(e)) {
      return(NULL)
    }
    head <- e[[1L]]
    if (is.symbol(head)) {
      h <- as.character(head)
      if (h %in% unevaluated) {
        return(NULL)
      }
      if (!exists(h, envir = env, mode = "function", inherits = TRUE)) {
        return(simpleError(paste0("could not find function \"", h, "\""), call = e))
      }
    } else {
      hit <- walk(head)
      if (!is.null(hit)) {
        return(hit)
      }
    }
    for (a in as.list(e)[-1L]) {
      if (!rlang::is_missing(a)) {
        hit <- walk(a)
        if (!is.null(hit)) {
          return(hit)
        }
      }
    }
    NULL
  }
  hit <- walk(expr)
  if (inherits(hit, "error")) hit else cnd
}

# The error handler of parse_filter_ir(), called from filter_run()'s loop over the dots
# (`handler` is the handler's own environment, whose enclosure is the frame of
# parse_filter_ir()): mutate_dot_error() for the dot the loop is on, read from filter_run()'s
# frame. It is the parser's own tryCatch() that catches the error, so the success path pays
# nothing for it.
filter_dot_error <- function(cnd, handler) {
  run <- rlang::eval_bare(quote(base::parent.frame()), parent.env(handler))
  mutate_dot_error(cnd, run$i, "eval", attr(run$dots, "provenance"), names(run$dots), "filter", run = run)
}

# The error handler of the key parse in count()/add_count()/distinct(): dplyr evaluates
# computed keys in a mutate() of the ungrouped data, so what the parse raises for a key is
# dplyr's `dplyr:::mutate_error` "In argument: `<key>`." (no group bullet), with the error as
# parent and the user's call. cuplyr's own runtime errors, and the parser's signals of a key
# that dplyr evaluates (computed_key_to_cpu), go on as they are.
# `quo` is the key, `name` the user's name for it ("" or NA when unnamed), `frame` the
# verb's frame.
computed_key_error <- function(cnd, quo, name, frame) {
  if (inherits(cnd, c(mutate_error_passthrough, computed_key_to_cpu))) {
    return(invisible(NULL))
  }
  expr <- rlang::quo_get_expr(quo)
  rlang::abort(
    c(i = paste0("In argument: `", mutate_error_label(name, expr), "`.")),
    class = "dplyr:::mutate_error",
    parent = object_not_found_parent(cnd, expr, rlang::quo_get_env(quo)),
    call = verb_error_call(frame)
  )
}

# The parser's errors that mean "dplyr evaluates this key" rather than "the key
# fails": a `&&` of a column, and a vector constant inside a larger expression
# (`x + v`, recycled by dplyr).
computed_key_to_cpu <- c("cuplyr_error_short_circuit", "cuplyr_vector_literal")

# ir_parse_quo() of a computed key of count()/add_count()/distinct(), with an error the key
# raises turned into dplyr's (computed_key_error(), which has the arguments). NULL for a key
# dplyr evaluates (computed_key_to_cpu): the caller hands the call to dplyr.
parse_key_ir <- function(quo, schema, name, frame) {
  tryCatch(
    withCallingHandlers(
      ir_parse_quo(quo, schema),
      error = function(cnd) computed_key_error(cnd, quo, name, frame)
    ),
    cuplyr_error_short_circuit = function(e) NULL,
    cuplyr_vector_literal = function(e) {
      fallback_cause("a vector constant inside a larger expression is recycled by dplyr.")
      NULL
    }
  )
}

# dplyr's error for a grouping dot `quo` of group_by() that is a variable reference (`xx`,
# `.data$xx`) to a column `name` no earlier dot made, when dplyr runs the dots through
# mutate() (some dot is named or computed): "In argument: `<dot>`.", no group bullet, parent
# R's "object not found" or rlang's `.data$xx` error. `cols` are the columns at that point,
# `frame` is group_by()'s frame.
group_by_abort_unbound <- function(quo, name, cols, frame) {
  expr <- rlang::quo_get_expr(quo)
  parent <- if (is.symbol(expr)) {
    object_not_found_error(name)
  } else {
    tryCatch(stop_data_pronoun_missing(expr, rlang::quo_get_env(quo), cols, name), error = function(e) e)
  }
  rlang::abort(
    c(i = paste0("In argument: `", mutate_error_label("", expr), "`.")),
    class = "dplyr:::mutate_error", parent = parent, call = verb_error_call(frame)
  )
}

# The `dplyr:::mutate_error` handler of group_by()'s one mutate() of its computed dots, which
# runs each unnamed one named by its label: the error then reads "In argument: `x + 1 = x +
# 1`.", where dplyr's says "In argument: `x + 1`.". Re-raised with the dot as the user wrote
# it; returns for any other error. `comp_dots` are the named dots the mutate() ran, `unnamed`
# says which of them the user left unnamed, `frame` is group_by()'s frame.
group_by_mutate_error <- function(cnd, comp_dots, unnamed, frame) {
  # A mutate() that went to the CPU raises dplyr's error with the `dplyr::mutate()` call
  # cuplyr's own mutate() frame gives it: dplyr's group_by() reports the user's call.
  call <- cnd$call
  if (rlang::is_call(call, "mutate", ns = "dplyr")) {
    call <- verb_error_call(frame)
  }
  for (j in which(unnamed)) {
    expr <- rlang::quo_get_expr(comp_dots[[j]])
    named <- paste0("In argument: `", mutate_error_label(names(comp_dots)[[j]], expr), "`.")
    if (identical(unname(cnd$message), named)) {
      rlang::abort(
        c(i = paste0("In argument: `", mutate_error_label("", expr), "`."), if (is.character(cnd$body)) cnd$body),
        class = "dplyr:::mutate_error", parent = cnd$parent, call = call
      )
    }
  }
  if (!identical(call, cnd$call)) {
    rlang::abort(
      c(cnd$message, if (is.character(cnd$body)) cnd$body),
      class = "dplyr:::mutate_error", parent = cnd$parent, call = call
    )
  }
  invisible(NULL)
}
