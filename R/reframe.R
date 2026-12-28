# reframe()
#
# dplyr's reframe() returns any number of rows per group. The common shapes are
# native without list-columns, in two steps that mirror dplyr's summarise_cols() /
# summarise_build():
#
#   1. WIDE: every size-k expression is rewritten into k scalar aggregations
#      (`quantile(x, c(.1, .9))` -> `quantile(x, .1)`, `quantile(x, .9)`;
#      `range(x)` -> `min(x)`, `max(x)`), and summarise_impl() computes one row
#      per group (keys, then the scalars).
#   2. LONG: one `ast_reframe` node reshapes that table on the device
#      (ops_reframe.cpp): keys and size-1 results are repeated k times, the k
#      columns of a size-k result are interleaved, literal companions
#      (`prob = c(.25, .5)`) are tiled.
#
# This is only right where the size-k call is an element-wise bundle of scalar
# aggregations (`quantile(x, p)[j] == quantile(x, p[j])`, NA handling, empty-slice
# values and errors included) and summarise() computes every scalar exactly as R
# does, so the plan is a positive allowlist (see "The native allowlist").
# Everything else is dplyr's on the CPU, decided before any GPU work.

# `wide` is TRUE while the wide step of a native reframe() runs (read by
# summarise_impl() and notify_materialization()).
reframe_state <- new.env(parent = emptyenv())

with_reframe_wide <- function(expr) {
  old <- reframe_state$wide
  reframe_state$wide <- TRUE
  on.exit(reframe_state$wide <- old, add = TRUE)
  expr
}

#' Summarise each group to any number of rows
#'
#' [dplyr::reframe()] for a `tbl_gpu`. The result is always ungrouped:
#' `group_by()` keys come out sorted, `.by` keys in first-appearance order, and
#' size-1 results are recycled to each group's size.
#'
#' @section Native shapes:
#' The call runs on the GPU when every expression is named and is one of:
#' * `quantile(x, probs)` (`stats::`) with `probs` a column-free constant in
#'   \[0, 1\], a literal `na.rm`, `type` absent or 7;
#' * `range(x)` (`base::`) with a literal `na.rm`;
#' * `n()`, or `sum()`, `mean()`, `min()`, `max()`, `sd()`, `var()`, `median()`
#'   of one argument with a literal `na.rm`;
#' * a column-free constant vector (`c(0.25, 0.75)`, `"lo"`), recycled.
#'
#' The argument `x` must be an input column, or arithmetic (`+ - * / %% %/%`,
#' `abs()`, `exp()`; `%%` and `%/%` take an integer divisor or a whole-number
#' double literal), comparisons, `& | !` and `is.na()` over integer, double
#' and logical columns and literals, with no window or aggregate call inside.
#' Comparisons, `& | !` and `is.na()` take only integer and logical columns,
#' integer arithmetic on them, and literals.
#' `quantile()` takes integers and doubles, `median()` only doubles; `min()`,
#' `max()` and `range()` also take a bare Date or POSIXct column, and a bare
#' string column under a C collation. Sizes above 1 must agree, and no
#' expression may read an earlier one's result.
#'
#' Anything else runs dplyr's `reframe()` on the CPU (see [cuplyr-fallback]).
#' One divergence remains on the native path: `quantile()` with more than one
#' probability drops its element names (`"10%"`, `"90%"`). The CPU path keeps
#' them, as dplyr does.
#'
#' @param .data A `tbl_gpu`.
#' @param ... Name-value pairs, as in [dplyr::reframe()].
#' @param .by Optional per-operation grouping, as in [dplyr::reframe()].
#' @return An ungrouped `tbl_gpu` (lazy if `.data` is lazy).
#' @export
#' @importFrom dplyr reframe
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' df <- data.frame(g = c("a", "a", "b", "b", "c"), x = c(5, 3, 8, 1, 6), y = 1:5)
#' # reframe() may return any number of rows per group
#' tbl_gpu(df) |>
#'   reframe(range = range(x), .by = g) |>
#'   collect()
reframe.tbl_gpu <- function(.data, ..., .by = NULL) {
  if (!is.null(.subset2(.data, "col_attrs"))) {
    if (col_names_move(.data)) {
      return(rowwise_cpu(.data, "reframe", reason = col_names_reason(.data)))
    }
    # (a key's names on dplyr's rebuilt keys, as for summarise(); `.by` keys are
    # never rebuilt, and `.by` on a grouped table is dplyr's error)
    keys <- summarise_key_names_cols(.data, .subset2(.data, "groups"))
    if (length(keys) > 0L) {
      return(rowwise_cpu(.data, "reframe", reason = key_names_reason(keys)))
    }
  }
  if (is_rowwise_gpu(.data)) {
    return(rowwise_cpu(.data, "reframe"))
  }
  dots <- rlang::enquos(..., .ignore_empty = "all")
  by_quo <- rlang::enquo(.by)
  caller_env <- rlang::caller_env()
  # (the reasons this call's dots record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  cpu <- function(reason) {
    gpu_fallback("reframe", .data, function(tbl) {
      dplyr::reframe(tbl, !!!dots, .by = !!by_quo)
    }, reason = reason)
  }

  # a function of the user's with a native op's name runs in dplyr
  shadowed <- shadow_screen_text(dots)
  if (!is.null(shadowed)) {
    return(cpu(shadowed))
  }

  schema <- current_schema(.data)
  by_given <- !rlang::quo_is_null(by_quo)
  if (by_given && length(.data$groups) > 0L) {
    return(cpu("`.by` on a grouped table is an error dplyr raises itself."))
  }
  if (!reframe_input_is_native(.data, schema)) {
    return(cpu("the input has fixed group keys, no columns or odd column names, which the native reframe() does not take."))
  }
  plan <- reframe_native_plan(dots, schema)
  if (is.null(plan)) {
    # (the dot the plan stopped at, with the reason it or its parse recorded)
    return(cpu(fallback_failed_reason(
      dots, "its expressions are not a native reframe() shape (quantile(), range(), a literal or a reducer)."
    )))
  }

  by_cols <- if (by_given) {
    tryCatch(resolve_by(.data, by_quo, ".by"), error = function(e) NULL)
  } else {
    .data$groups
  }
  if (is.null(by_cols) || (by_given && length(by_cols) == 0L) ||
      any(names(dots) %in% by_cols)) {
    return(cpu("`.by` selects no column, or an output column has the name of a grouping column."))
  }

  # Step 1: the wide table, one row per group. `.groups = "drop"` (or `.by`)
  # gives the ungrouped, key-ordered result reframe() always returns.
  # An INT32 sum() is a double when it leaves R's integer range, which a lazy plan
  # can't say: such a call runs now, eagerly, and its result goes back to lazy.
  run_now <- identical(.data$exec_mode, "lazy") && length(plan$int32_sum) > 0L
  input <- if (run_now) {
    plan_run_now(.data, "reframe", paste0("an integer sum() (result type depends on the data): ",
                                          paste(plan$int32_sum, collapse = ", ")))
  } else {
    .data
  }
  # (a min()/max() warning names the user's dot a wide dot comes from)
  wide <- with_reframe_wide(summarise_impl(
    input, plan$wide_dots, if (by_given) NULL else "drop", by_quo, by_cols, by_given, caller_env,
    minmax_source = list(user_dots = dots, origin = plan$owner, ids = plan$owner,
                         default = "reframe")
  ))

  # The wide table is computed; the reshape below stays pending again.
  if (run_now) {
    wide <- plan_back_to_lazy(wide)
  }

  # Step 2: reshape. With one row per group and nothing to tile, the wide
  # table already is the answer (the names are the user's).
  if (plan$k == 1L && !any(vapply(plan$outputs, function(o) o$kind == "literal", logical(1)))) {
    result <- wide
  } else {
    keys <- lapply(by_cols, function(key) list(name = key, kind = "rep", src = key))
    result <- push_op(wide, ast_reframe(input_node(wide), c(keys, plan$outputs), plan$k,
                                        plan$first_k_name))
  }
  # (a plain data.frame's result is as.data.frame()d by dplyr: no element names)
  if (isTRUE(.subset2(.data, "bare_df"))) result <- col_attrs_drop_names(result)
  result
}

# Can reframe() of this input run natively at all? Fixed group keys and zero-column
# or oddly named tables are the CPU's.
reframe_input_is_native <- function(.data, schema) {
  nms <- schema$names
  is.null(fixed_keys_of(.data)) && length(nms) > 0L && !anyNA(nms) &&
    all(nzchar(nms)) && !anyDuplicated(nms)
}

# Functions a column-free constant (`c(.25, .5)`, `1:3`, `rep("a", 2)`) may
# call: evaluating one once must equal dplyr's evaluation per group.
reframe_constant_fns <- c("c", ":", "+", "-", "*", "/", "(", "rep", "rep_len", "seq",
                          "seq_len", "rev", "as.integer", "as.numeric", "as.double",
                          "as.character", "paste", "paste0")

# Does the call head of `expr` mean `pkg::fn` when evaluated in `env`? A bare
# `range` counts only if the lookup (functions only, like R's) finds base's own, so
# a user's `range <- function(x, ...) ...` is not rewritten.
reframe_head_is <- function(expr, env, pkg, fn) {
  head <- expr[[1]]
  if (is.call(head)) {
    return(length(head) == 3L && identical(head[[1]], as.name("::")) &&
             identical(head[[2]], as.name(pkg)) && identical(head[[3]], as.name(fn)))
  }
  is.symbol(head) && identical(as.character(head), fn) &&
    identical(get0(fn, envir = env, mode = "function", inherits = TRUE),
              getExportedValue(pkg, fn))
}

# Is `expr` a deterministic constant that reads no column? A symbol is one unless
# it names a column; a call only of base's `reframe_constant_fns` (not a masked
# redefinition); an injected atomic vector is a constant.
reframe_is_constant_expr <- function(expr, env, col_names) {
  if (is.symbol(expr)) {
    nm <- as.character(expr)
    return(nzchar(nm) && !nm %in% c(col_names, ".data", ".env"))
  }
  if (is.call(expr)) {
    fn <- call_head_name(expr)
    if (is.null(fn) || !fn %in% reframe_constant_fns || !reframe_head_is(expr, env, "base", fn)) {
      return(FALSE)
    }
    return(all(vapply(as.list(expr)[-1], reframe_is_constant_expr, logical(1), env, col_names)))
  }
  is.atomic(expr) && !is.null(expr)
}

# The value of a constant expression, or NULL when it can't be evaluated or isn't a
# plain atomic logical/integer/double/character vector (no class, names or dim, no
# NaN, at least one element).
reframe_constant_value <- function(expr, env, col_names) {
  if (!reframe_is_constant_expr(expr, env, col_names)) {
    return(NULL)
  }
  value <- tryCatch(rlang::eval_tidy(rlang::new_quosure(expr, env)), error = function(e) NULL)
  if (!is.atomic(value) || is.null(value) || is.object(value) || !is.null(names(value)) ||
      !is.null(dim(value)) ||
      !typeof(value) %in% c("logical", "integer", "double", "character") ||
      length(value) < 1L || (is.double(value) && any(is.nan(value)))) {
    return(NULL)
  }
  value
}

# A literal TRUE/FALSE written in the call, else NULL.
reframe_lgl_literal <- function(expr) {
  if (is.logical(expr) && length(expr) == 1L && !is.na(expr)) expr else NULL
}

# `list(x, probs, na_rm, names)` of a quantile() call the rewrite is exact for, else
# NULL: `probs` a column-free constant in [0, 1] with no NA, literal `na.rm` and
# `names` (a single probability keeps its label), `type` absent or 7.
reframe_parse_quantile <- function(expr, env, col_names) {
  proto <- function(x, probs = c(0, 0.25, 0.5, 0.75, 1), na.rm = FALSE,
                    names = TRUE, type = 7) NULL
  given <- names(expr)
  given <- given[!is.na(given) & nzchar(given)]
  if (!all(given %in% names(formals(proto)))) {
    return(NULL)  # digits=, a partial name, ...
  }
  matched <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(matched)) {
    return(NULL)
  }
  args <- as.list(matched)[-1]
  na_rm <- if (is.null(args[["na.rm"]])) FALSE else reframe_lgl_literal(args[["na.rm"]])
  names <- if (is.null(args[["names"]])) TRUE else reframe_lgl_literal(args[["names"]])
  if (is.null(args[["x"]]) || is.null(na_rm) || is.null(names)) {
    return(NULL)
  }
  if (!is.null(args[["type"]]) && !(is.numeric(args[["type"]]) && length(args[["type"]]) == 1L &&
                               identical(as.double(args[["type"]]), 7))) {
    return(NULL)
  }
  probs <- if (is.null(args[["probs"]])) {
    c(0, 0.25, 0.5, 0.75, 1)
  } else {
    reframe_constant_value(args[["probs"]], env, col_names)
  }
  if (is.null(probs) || !is.numeric(probs) || anyNA(probs) || any(probs < 0 | probs > 1)) {
    return(NULL)
  }
  list(x = args[["x"]], probs = as.double(probs), na_rm = na_rm, names = names)
}

# `list(x, na_rm)` of a `range(x, na.rm =)` call with one data argument (`finite=`
# and the like are not ours), else NULL.
reframe_parse_range <- function(expr) {
  args <- as.list(expr)[-1]
  nms <- names(args) %||% rep("", length(args))
  na_pos <- which(nms == "na.rm")
  rest <- if (length(na_pos) > 0L) nms[-na_pos] else nms
  if (length(na_pos) > 1L || any(rest != "") || length(rest) != 1L) {
    return(NULL)
  }
  na_rm <- if (length(na_pos) == 1L) reframe_lgl_literal(args[[na_pos]]) else FALSE
  if (is.null(na_rm)) {
    return(NULL)
  }
  x <- if (length(na_pos) == 1L) args[-na_pos][[1]] else args[[1]]
  list(x = x, na_rm = na_rm)
}

# --- The native allowlist ------------------------------------------------------
#
# A wide dot is native only in a shape listed here; everything else is dplyr's.
# The list is positive on purpose: "whatever summarise() can parse" would make
# reframe() inherit every divergence of the IR, window and summarise kernels
# (string comparisons in byte order, an integer median() as double, ...) that the
# CPU path doesn't have.
#
# A wide dot is `n()` or one call `fn(arg, na.rm = <TRUE/FALSE literal>)` with
# `fn` in `reframe_agg_ns` (its head resolving to that namespace's function).
# `arg` is a bare input column, or a computed expression over INT32 / FLOAT64 /
# BOOL8 columns and numeric/logical literals calling only `reframe_arg_fns`
# (no window or aggregate call, so no window kernel runs). Its type must be one
# the aggregation takes natively with dplyr's result type
# (reframe_agg_arg_types()).

# Aggregations a wide dot may be, and the namespace each head must resolve to.
reframe_agg_ns <- c(n = "dplyr", sum = "base", mean = "base", min = "base", max = "base",
                    sd = "stats", var = "stats", median = "stats", quantile = "stats")

# Base functions a computed aggregation argument may call. Left out because
# the GPU disagrees with R or isn't checked here: `^` (its R-rules lowering is
# tested for mutate() and summarise() only), sqrt()/log() (R warns "NaNs
# produced"), `%%`/`%/%` with a double divisor column (zero and infinite
# divisors), unary `+` (the IR has none).
reframe_arg_fns <- c("(", "+", "-", "*", "/", "%%", "%/%", "abs", "exp",
                     "==", "!=", "<", "<=", ">", ">=", "&", "|", "!", "is.na")

# The argument types `fn` takes natively. median() of an INT32/BOOL8 is R's middle
# element (integer/logical) for an odd-sized group, so only a double is native;
# quantile() of a logical is dplyr's; a timestamp, or a string (byte order, so only
# under a C collation), only as a bare min()/max() argument.
reframe_agg_arg_types <- function(fn, bare) {
  num <- c("INT32", "FLOAT64", "BOOL8")
  switch(fn,
    quantile = c("INT32", "FLOAT64"),
    median = "FLOAT64",
    sum = , mean = , sd = , var = num,
    min = , max = c(num, if (bare) {
      c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS", if (session_collation_is_c()) "STRING")
    }),
    character()
  )
}

# `list(fn, arg)` of a wide dot in an allowlisted call shape (`arg` NULL for n()),
# else NULL. `verified` dots come from the quantile()/range() rewrite, whose head
# was resolved already (the rewrite writes `quantile`, `min`, `max` bare); the
# user's own dots must resolve here.
reframe_agg_parts <- function(expr, env, verified) {
  fn <- call_head_name(expr)
  if (is.null(fn) || !fn %in% names(reframe_agg_ns) ||
      (!verified && !reframe_head_is(expr, env, reframe_agg_ns[[fn]], fn))) {
    return(NULL)
  }
  args <- as.list(expr)[-1]
  if (identical(fn, "n")) {
    return(if (length(args) == 0L) list(fn = fn, arg = NULL) else NULL)
  }
  nms <- names(args) %||% rep("", length(args))
  named <- nms[nzchar(nms)]
  allowed <- c("na.rm", if (identical(fn, "quantile")) c("probs", "names"))
  if (sum(!nzchar(nms)) != 1L || anyDuplicated(named) > 0L || !all(named %in% allowed)) {
    return(NULL)
  }
  if ("na.rm" %in% named && is.null(reframe_lgl_literal(args[["na.rm"]]))) {
    return(NULL)
  }
  if (identical(fn, "quantile")) {
    p <- args[["probs"]]
    if (!is.numeric(p) || length(p) != 1L || is.na(p) || p < 0 || p > 1) {
      return(NULL)
    }
    if ("names" %in% named && !identical(args[["names"]], FALSE)) {
      return(NULL)
    }
  }
  list(fn = fn, arg = args[[which(!nzchar(nms))]])
}

# `list(type, nan_free, cols)` of an allowlisted computed argument, walked on the R
# expression (`cols`: it reads a column), or NULL when it isn't on the list.
#
# `nan_free`: whether the value can't be NaN. Comparisons, `!`, `&`, `|` and is.na()
# only take operands that can't (INT32/BOOL8 columns, integer arithmetic on them,
# literals). Not needed for correctness (the GPU reads a NaN there as missing, like
# R), it keeps those of a FLOAT64 on the CPU route. (A NaN reaching the aggregation
# itself is fine: gpu_summarise() treats it as missing.)
reframe_arg_info <- function(expr, schema, env) {
  if (is.symbol(expr)) {
    nm <- as.character(expr)
    type <- unname(schema$types[match(nm, schema$names)])
    if (nm %in% c(".data", ".env") || length(type) != 1L || is.na(type) ||
        !type %in% c("INT32", "FLOAT64", "BOOL8")) {
      return(NULL)  # an environment variable, a pronoun, a string/timestamp/factor
    }
    return(list(type = type, nan_free = type != "FLOAT64", cols = TRUE))
  }
  if (is.atomic(expr)) {
    type <- switch(typeof(expr), logical = "BOOL8", integer = "INT32", double = "FLOAT64", NULL)
    if (is.null(type) || length(expr) != 1L || !is.null(attributes(expr)) || is.nan(expr)) {
      return(NULL)
    }
    return(list(type = type, nan_free = TRUE, cols = FALSE))
  }
  fn <- call_head_name(expr)
  if (is.null(fn) || !fn %in% reframe_arg_fns || !reframe_head_is(expr, env, "base", fn)) {
    if (!is.null(fn)) {
      # (a function with no GPU handler at all is said so; a call that reads
      # no column, which mutate() and summarise() fold, is reframe()'s rule)
      shape <- sprintf("`%s()` is not among the functions a reframe() argument calls on the GPU.", fn)
      fallback_cause(if (!expr_has_column_ref(expr, schema)) {
        sprintf("reframe() runs a reducer of columns on the GPU; `%s()` here reads no column, so dplyr evaluates it.", fn)
      } else {
        fallback_no_gpu_text(fn, shape)
      })
    }
    return(NULL)
  }
  args <- as.list(expr)[-1]
  if (length(args) == 0L || (!is.null(names(args)) && any(nzchar(names(args))))) {
    return(NULL)
  }
  info <- lapply(args, reframe_arg_info, schema, env)
  if (any(vapply(info, is.null, logical(1)))) {
    return(NULL)
  }
  types <- vapply(info, function(a) a$type, character(1))
  nan_free <- all(vapply(info, function(a) a$nan_free, logical(1)))
  cols <- any(vapply(info, function(a) a$cols, logical(1)))
  ints <- all(types %in% c("INT32", "BOOL8"))
  out <- function(type, nan_free) list(type = type, nan_free = nan_free, cols = cols)
  unary <- length(args) == 1L
  binary <- length(args) == 2L

  if (fn == "(" && unary) {
    return(info[[1]])
  }
  if (fn == "-" && unary) {
    # R's -TRUE is an integer; the GPU keeps a logical
    return(if (types == "BOOL8") NULL else info[[1]])
  }
  if (fn %in% c("+", "-", "*") && binary) {
    return(if (ints) out("INT32", nan_free) else out("FLOAT64", FALSE))
  }
  if (fn == "/" && binary) {
    return(out("FLOAT64", FALSE))
  }
  if (fn %in% c("%%", "%/%") && binary) {
    if (ints) {
      return(out("INT32", TRUE))
    }
    # An integer by a whole, non-zero double literal within the integer range
    # (`i %% 2`) is exact. A fractional divisor is not: R corrects the floored
    # quotient for the divisor's binary value (`1L %/% 0.1` is 9, while the
    # GPU's floor(x / y) gives 10), so those calls run on the CPU.
    rhs <- args[[2]]
    if (types[[1]] != "FLOAT64" && is.double(rhs) && is.finite(rhs) && rhs != 0 &&
        rhs == trunc(rhs) && abs(rhs) <= .Machine$integer.max) {
      return(out("FLOAT64", TRUE))
    }
    return(NULL)
  }
  if (fn == "abs" && unary) {
    return(out(if (types == "FLOAT64") "FLOAT64" else "INT32", nan_free))
  }
  if (fn == "exp" && unary) {
    return(out("FLOAT64", FALSE))
  }
  if (fn %in% c("==", "!=", "<", "<=", ">", ">=", "&", "|") && binary && nan_free) {
    return(out("BOOL8", TRUE))
  }
  if (fn %in% c("!", "is.na") && unary && nan_free) {
    return(out("BOOL8", TRUE))
  }
  NULL
}

# `list(type, bare)` of an aggregation argument (`bare`: a column), or NULL when it
# isn't allowlisted. A computed argument must read a column (one that reads none is
# dplyr's), parse in the IR, and get from the IR the type R gives it (so the GPU
# result type is dplyr's).
reframe_agg_arg_type <- function(arg, schema, env) {
  if (is.symbol(arg)) {
    nm <- as.character(arg)
    if (!nm %in% schema$names || nm %in% c(".data", ".env")) {
      return(NULL)
    }
    return(list(type = unname(schema$types[match(nm, schema$names)]), bare = TRUE))
  }
  # (a new argument has no cause yet; reframe_arg_info() records one)
  col <- fallback_reasons$cur
  if (!is.null(col)) {
    col$cause <- NULL
  }
  info <- reframe_arg_info(arg, schema, env)
  if (is.null(info) || !info$cols) {
    return(NULL)
  }
  ir <- ir_parse_quo(rlang::new_quosure(arg, env), schema)
  if (is.null(ir) || ir_has_window(ir) ||
      !identical(unname(ir_infer_type(ir, schema)), info$type)) {
    return(NULL)
  }
  list(type = info$type, bare = FALSE)
}

# Is every wide dot an allowlisted aggregation, and one summarise() computes natively
# (summarise_dots_parseable())? Pure schema work, no GPU.
#
# @param verified logical, per dot: produced by the quantile()/range() rewrite
# @return NULL when a dot is off the list, else `list(int32_sum)`: the names of
#   the dots that `sum()` an INT32 argument (bare or computed). Such a sum can
#   leave R's integer range, which a lazy plan can't turn into a double.
reframe_wide_dots_ok <- function(quos, schema, verified) {
  # (the wide dot that is off the list is claimed; the caller re-indexes it)
  no <- function(i, reason = NULL) {
    fallback_dot_failed(i, reason)
    NULL
  }
  tryCatch({
    parts <- vector("list", length(quos))
    for (i in seq_along(quos)) {
      fallback_dot_begin()
      # (via a local: `parts[[i]] <- NULL` would delete the slot)
      part <- reframe_agg_parts(rlang::quo_get_expr(quos[[i]]),
                                rlang::quo_get_env(quos[[i]]), verified[[i]])
      if (is.null(part)) {
        fn <- call_head_name(rlang::quo_get_expr(quos[[i]]))
        return(no(i, if (!is.null(fn) && !fn %in% names(reframe_agg_ns)) {
          sprintf("`%s()` is not among the reducers reframe() runs on the GPU.", fn)
        } else if (!is.null(fn)) {
          sprintf("`%s()` is not on the GPU in this form in reframe().", fn)
        }))
      }
      parts[[i]] <- part
    }
    # The k dots of one quantile() share fn and argument: check each distinct
    # (fn, argument, environment) once.
    keys <- lapply(seq_along(quos), function(i) {
      list(parts[[i]]$fn, parts[[i]]$arg, rlang::quo_get_env(quos[[i]]))
    })
    first <- !duplicated(keys)
    # (match() would compare the environments as text.)
    same_as <- vapply(keys, function(k) {
      which(vapply(keys[first], identical, logical(1), k))[[1]]
    }, integer(1))
    same_as <- vapply(same_as, function(j) which(first)[[j]], integer(1))
    int32_sum <- character()
    for (i in which(first)) {
      if (is.null(parts[[i]]$arg)) {
        next  # n()
      }
      arg <- reframe_agg_arg_type(parts[[i]]$arg, schema, rlang::quo_get_env(quos[[i]]))
      if (is.null(arg)) {
        # (the argument's parse, when it ran, recorded why)
        return(no(i, fallback_cause_take()))
      }
      if (!arg$type %in% reframe_agg_arg_types(parts[[i]]$fn, arg$bare)) {
        return(no(i, sprintf("`%s()` of a %s value is not on the GPU in reframe().", parts[[i]]$fn, arg$type)))
      }
      if (identical(parts[[i]]$fn, "sum") && identical(arg$type, "INT32")) {
        int32_sum <- c(int32_sum, names(quos)[same_as == same_as[[i]]])
      }
    }
    if (!summarise_dots_parseable(quos[first], schema)) {
      # (its claim is for the index among `quos[first]`)
      fallback_failed_remap(which(first))
      return(NULL)
    }
    list(int32_sum = int32_sum)
  }, error = function(e) NULL)
}

# The native plan of a reframe() call, or NULL when dplyr must run it. Touches no
# GPU data (schema only), so the caller can decide before any work.
#
# @return NULL, or `list(wide_dots, outputs, k, int32_sum, owner, first_k_name)`: the
#   named quosures for summarise_impl(), the output columns after the keys in dot
#   order (`list(name, kind = "rep"|"interleave"|"literal", src | value)`), the
#   common size, the names of the wide dots that sum an INT32 argument, the user's
#   dot each wide dot comes from, and the first dot of that size (for dplyr's
#   recycling error on an empty table)
reframe_native_plan <- function(dots, schema) {
  # (the user's dot that is off the native shapes is claimed, with the
  # reason found here or the cause its parse recorded)
  no <- function(i, reason = fallback_cause_take()) {
    fallback_dot_failed(i, reason)
    NULL
  }
  nms <- names(dots)
  if (length(dots) == 0L) {
    return(NULL)
  }
  if (is.null(nms) || anyNA(nms) || any(!nzchar(nms))) {
    return(no(if (is.null(nms)) 1L else which(is.na(nms) | !nzchar(nms))[[1L]],
              "an unnamed expression takes its name from dplyr in reframe()."))
  }
  if (anyDuplicated(nms) > 0L) {
    return(no(anyDuplicated(nms), "two expressions have the same name; dplyr resolves it."))
  }
  col_names <- schema$names
  # Dots that read earlier dots' results are sequential in dplyr (the second
  # `quantile(x, probs)` below sees the `probs` column dot, ...).
  if (summarise_dots_are_sequential(dots)) {
    return(no(NA_integer_, "a later expression reads or redefines the name an earlier one assigns; dplyr evaluates them in sequence."))
  }
  if (dots_need_fallback(dots)) {
    return(NULL)  # (dots_need_fallback() claimed the dot)
  }

  reserved <- c(col_names, nms)
  wide_dots <- list()
  verified <- logical()  # per wide dot: from the rewrite (head already resolved)
  owner <- integer()     # per wide dot: the user's dot it comes from
  outputs <- list()
  sizes <- integer(length(dots))
  for (i in seq_along(dots)) {
    fallback_dot_begin()
    quo <- dots[[i]]
    expr <- rlang::quo_get_expr(quo)
    env <- rlang::quo_get_env(quo)
    name <- nms[[i]]

    lit <- reframe_constant_value(expr, env, col_names)
    if (!is.null(lit)) {
      outputs[[length(outputs) + 1L]] <- list(name = name, kind = "literal", value = lit)
      sizes[[i]] <- length(lit)
      next
    }

    # The call must be the real stats::quantile / base::range, not a function
    # of that name in the caller's environment.
    is_quantile <- is.call(expr) && reframe_head_is(expr, env, "stats", "quantile")
    is_range <- is.call(expr) && reframe_head_is(expr, env, "base", "range")
    if (is_quantile) {
      parsed <- reframe_parse_quantile(expr, env, col_names)
      if (is.null(parsed)) {
        return(no(i, "`quantile()` is on the GPU only with constant `probs`, a literal `na.rm` and `type = 7`."))
      }
      # One probability keeps quantile()'s name (`names =` as given): the wide
      # summarise can be the answer, with it. Two or more lose theirs in the
      # reshape (see above), so their labels are not worked out (names = FALSE).
      no_names <- length(parsed$probs) > 1L || isFALSE(parsed$names)
      calls <- lapply(parsed$probs, function(p) {
        if (no_names) {
          rlang::call2("quantile", parsed$x, probs = p, na.rm = parsed$na_rm, names = FALSE)
        } else {
          rlang::call2("quantile", parsed$x, probs = p, na.rm = parsed$na_rm)
        }
      })
    } else if (is_range) {
      parsed <- reframe_parse_range(expr)
      if (is.null(parsed)) {
        return(no(i, "`range()` is on the GPU only with one argument and a literal `na.rm`."))
      }
      calls <- list(rlang::call2("min", parsed$x, na.rm = parsed$na_rm),
                    rlang::call2("max", parsed$x, na.rm = parsed$na_rm))
    } else {
      # A multi-row call we don't rewrite (another namespace, ...) is dplyr's.
      if (isTRUE(call_head_name(expr) %in% c("quantile", "range"))) {
        return(no(i, sprintf("this `%s()` is not stats::quantile()/base::range(), which dplyr calls.",
                             call_head_name(expr))))
      }
      # Anything else must be an allowlisted scalar aggregation (checked below).
      calls <- list(expr)
    }

    # One call keeps the user's name; the k of a size-k result get temp names.
    k <- length(calls)
    src <- if (k == 1L) name else character(k)
    for (j in seq_len(k)) {
      if (k > 1L) {
        src[[j]] <- unique_temp_name(sprintf(".reframe_%d_%d", i, j), reserved)
        reserved <- c(reserved, src[[j]])
      }
      wide_dots[[src[[j]]]] <- rlang::new_quosure(calls[[j]], env)
      verified[[src[[j]]]] <- is_quantile || is_range
      owner[[src[[j]]]] <- i
    }
    outputs[[length(outputs) + 1L]] <- list(name = name, kind = if (k == 1L) "rep" else "interleave",
                                            src = src)
    sizes[[i]] <- k
  }

  # At least one aggregation to compute; the multi-row sizes must agree (the
  # rest is size 1, which recycles); a size mismatch is dplyr's error.
  big <- unique(sizes[sizes > 1L])
  if (length(wide_dots) == 0L || length(big) > 1L) {
    return(no(NA_integer_, if (length(wide_dots) == 0L) {
      "no expression aggregates anything (only constants)."
    } else {
      "the multi-row expressions have different sizes, which is dplyr's error."
    }))
  }
  wide_quos <- rlang::new_quosures(wide_dots)
  # (the check of the user's dots can't see this one: it never judges dot 1, whose
  # `.data[[k]]` may name anything once it has become several wide dots)
  if (summarise_dots_are_sequential(wide_quos)) {
    return(no(NA_integer_, "a later expression reads or redefines the name an earlier one assigns; dplyr evaluates them in sequence."))
  }
  wide_info <- reframe_wide_dots_ok(wide_quos, schema, unname(verified[names(wide_quos)]))
  if (is.null(wide_info)) {
    # (the claim names a wide dot: the user's dot is its owner)
    fallback_failed_remap(unname(owner[names(wide_quos)]))
    return(NULL)
  }

  k <- if (length(big) == 1L) big else 1L
  list(
    wide_dots = wide_quos,
    outputs = outputs,
    k = as.integer(k),
    int32_sum = wide_info$int32_sum,
    owner = unname(owner[names(wide_quos)]),
    first_k_name = if (k > 1L) nms[[which(sizes > 1L)[[1]]]] else NA_character_
  )
}
