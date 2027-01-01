# Join operations for tbl_gpu

# Does this `join_by()` object have a condition other than `==`, or a filter
# (`closest()`)? The object holds parallel per-condition vectors `condition`,
# `filter`, `x` and `y`; `between()`, `within()` and `overlaps()` each expand to
# two conditions with the filter "none".
join_by_is_non_equi <- function(by) {
  inherits(by, "dplyr_join_by") &&
    (any(by$condition != "==") || any(by$filter != "none"))
}

# The condition operators the native join lowering understands. (`join_by()`
# never produces "!=" itself.)
join_native_non_equi_ops <- c("==", "!=", ">=", ">", "<=", "<")

# Can the join run on the GPU? Every equi join can. A non-equi `join_by()` can
# when it is a rolling join join_by_rolling_native() accepts, or has only known
# operators and compares string columns with string columns only (such a pair is
# compared through INT32 codes, `apply_join_key_casts()`: cudf's AST evaluator
# can't compare strings). check_join_cols_unique() has already checked that the
# columns exist.
join_by_natively_supported <- function(by, x, y) {
  if (!join_by_is_non_equi(by)) {
    return(TRUE)
  }
  if (any(by$filter != "none")) {
    return(join_by_rolling_native(by, x, y))
  }
  if (!all(by$condition %in% join_native_non_equi_ops)) {
    return(FALSE)
  }

  non_equi <- by$condition != "=="
  left_types <- x$schema$types[match(by$x[non_equi], x$schema$names)]
  right_types <- y$schema$types[match(by$y[non_equi], y$schema$names)]
  all((left_types == "STRING") == (right_types == "STRING"))
}

# Why join_by_natively_supported() said no: the reason of the CPU fallback
# notice.
join_by_fallback_reason <- function(by, x, y) {
  if (any(by$filter != "none")) {
    return("this join_by() has a `closest()`, `overlaps()` or `within()` filter outside the native rolling shape (one `closest()` plus `==` conditions on searchable key types).")
  }
  if (!all(by$condition %in% join_native_non_equi_ops)) {
    return(paste0("the join_by() operator ", paste0("`", setdiff(by$condition, join_native_non_equi_ops), "`", collapse = ", "),
                  " is not a GPU join condition."))
  }
  "a non-equi join_by() compares a string column with a column of another type."
}

# Does the join have to read its data to be right (an all-NA check on a logical
# key against a string/Date/POSIXct/factor one), so dplyr's error is the verb's?
# A `vctrs::unspecified()` key is known all-NA and needs none.
join_key_check_reads_data <- function(join_spec) {
  !is.null(join_spec$key_abort) ||
    any(vapply(join_spec$key_casts, function(cast) {
      isTRUE(cast$unspecified) && !isTRUE(cast$marker)
    }, logical(1)))
}

# The reason a join's resolved keys go to the CPU (factor levels that differ, a
# Date against a POSIXct), or NULL.
join_key_fallback_reason <- function(x_schema, y_schema, join_spec) {
  # A logical key against a string/Date/POSIXct/factor key in a non-equi or
  # rolling condition: whether it is "unspecified" (all NA) is a matter of its
  # values, which dplyr decides.
  for (cast in join_spec$key_casts) {
    if (isTRUE(cast$unspecified) &&
        (join_spec$op[cast$idx] != "==" || join_spec$filter[cast$idx] != "none")) {
      return("a logical key in a non-equi join_by() condition is joined to a key of another type only when it is all NA, which dplyr decides.")
    }
  }
  if (join_factor_key_levels_conflict(x_schema, y_schema, join_spec)) {
    return("factor join keys with different levels are combined by dplyr.")
  }
  if (join_date_posixct_needs_cpu(x_schema, y_schema, join_spec)) {
    return("a Date key joined to a POSIXct key is compared by dplyr (local midnight of the zone).")
  }
  NULL
}

# Types `gpu_rolling_join()` can sort and binary-search (plus STRING, whose
# cudf order is bytewise UTF-8, i.e. vctrs' C-locale order).
join_rolling_types <- c("INT32", "FLOAT64", "TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS",
                        "STRING")

# Can this `closest()` join run on `gpu_rolling_join()`? A positive allowlist:
# exactly one condition with a filter, its operator `>=`, `>`, `<=` or `<`, next
# to `==` conditions only; its two columns of one type in `join_rolling_types`,
# or INT32 against FLOAT64 (compared as FLOAT64 through `key_casts`).
join_by_rolling_native <- function(by, x, y) {
  rolling <- which(by$filter != "none")
  if (length(rolling) != 1L || !by$condition[rolling] %in% c(">=", ">", "<=", "<")) {
    return(FALSE)
  }
  if (!all(by$condition[-rolling] == "==")) {
    return(FALSE)
  }
  lt <- unname(x$schema$types[match(by$x[rolling], x$schema$names)])
  rt <- unname(y$schema$types[match(by$y[rolling], y$schema$names)])
  (identical(lt, rt) && lt %in% join_rolling_types) ||
    setequal(c(lt, rt), c("INT32", "FLOAT64"))
}

# The join spec of a `by`: `list(left, right, op, filter)`, parallel character
# vectors with one entry per condition. `filter` is "none", or "max"/"min" for a
# `closest()` condition. `x` and `y` are read only for `by = NULL`.
parse_join_by <- function(by, x, y) {
  if (inherits(by, "dplyr_join_by")) {
    return(list(left = by$x, right = by$y,
                op = by$condition, filter = by$filter))
  }

  if (is.null(by)) {
    by <- intersect(x$schema$names, y$schema$names)
    if (length(by) == 0) {
      stop("No common columns for natural join. Specify `by` argument.",
           call. = FALSE)
    }
  }
  if (!is.character(by)) {
    stop("Invalid `by` specification. Use NULL, character vector, or named vector.",
         call. = FALSE)
  }

  right <- unname(by)
  left <- names(by) %||% right
  left[left == ""] <- right[left == ""]
  list(left = left, right = right,
       op = rep("==", length(by)), filter = rep("none", length(by)))
}

# The `==` conditions of a join spec (the hash keys of a mixed join), and the
# others (the residual condition `gpu_cond_join()` evaluates).
join_equi_spec <- function(spec) {
  is_eq <- spec$op == "=="
  list(left = spec$left[is_eq], right = spec$right[is_eq],
       op = spec$op[is_eq], filter = spec$filter[is_eq])
}

join_cond_spec <- function(spec) {
  is_eq <- spec$op == "=="
  list(left = spec$left[!is_eq], right = spec$right[!is_eq],
       op = spec$op[!is_eq], filter = spec$filter[!is_eq])
}

# The conditions of a non-empty join_cond_spec() as one unbound IR tree, folded
# with `&`. Every column is tagged with its side (0L = x, 1L = y): in a self-join
# both sides have the same names, so ir_bind_join() can't tell them apart by name.
join_cond_ir_from_spec <- function(cond_spec) {
  combined <- NULL
  for (i in seq_along(cond_spec$op)) {
    node <- ir_call(cond_spec$op[i], list(
      ir_col_join(cond_spec$left[i], 0L),
      ir_col_join(cond_spec$right[i], 1L)
    ))
    combined <- if (is.null(combined)) node else ir_call("&", list(combined, node))
  }
  combined
}

# dplyr's checks of the join columns (`join_cols()`, `check_join_vars()`), on the
# raw `by` at the verb call and before routing to the fallback, so eager, lazy
# and fallback joins fail the same way. In dplyr's order: `keep = FALSE` with a
# non-equi condition, then per side (all of x before y) no repeated column, then
# no missing one. A column may be in several non-equi conditions
# (`join_by(a >= lo, a <= hi)`), but not twice among the equi ones, nor in both
# kinds.
# @param y The right table, or `NULL` to leave its columns unchecked
# @param call The verb's frame, reported as the error call
check_join_cols_unique <- function(by, x, keep = NULL, call = rlang::caller_env(), y = NULL) {
  if (is.null(by) || is_cross_by(by) ||
      !(is.character(by) || inherits(by, "dplyr_join_by"))) {
    return(invisible())
  }
  spec <- parse_join_by(by)
  cols <- list(x = spec$left, y = spec$right)
  non_equi <- spec$op != "=="
  if (isFALSE(keep) && any(non_equi)) {
    rlang::abort(
      "Can't set `keep = FALSE` when using an inequality, rolling, or overlap join.",
      call = verb_error_call(call)
    )
  }
  # dplyr's err_vars(): "`a`", "`a` and `b`", "`a`, `b`, and `c`"
  listed <- function(vars) {
    q <- encodeString(vars, quote = "`")
    if (length(q) <= 2L) {
      paste(q, collapse = " and ")
    } else {
      paste0(paste(q[-length(q)], collapse = ", "), ", and ", q[[length(q)]])
    }
  }
  for (side in c("x", "y")) {
    vars <- cols[[side]]
    vars <- c(vars[!non_equi], unique(vars[non_equi]))
    dup <- unique(vars[duplicated(vars)])
    if (length(dup) > 0L) {
      rlang::abort(c(
        sprintf("Join columns in `%s` must be unique.", side),
        x = sprintf("Problem with %s.", listed(dup))
      ), call = verb_error_call(call))
    }
    tbl <- if (side == "x") x else y
    if (!is.null(tbl)) {
      missing <- setdiff(vars, if (is_tbl_gpu(tbl)) current_schema(tbl)$names else names(tbl))
      if (length(missing) > 0L) {
        rlang::abort(c(
          sprintf("Join columns in `%s` must be present in the data.", side),
          x = sprintf("Problem with %s.", listed(missing))
        ), call = verb_error_call(call))
      }
    }
  }
  invisible()
}

# May a mutating join with the default `relationship` warn about many-to-many
# matches? As in dplyr's compute_join_relationship(): only for `==` conditions,
# not for `by = character()`, and only when the verb was called directly.
# Decided at the verb call; a lazy node carries a "no" as `relationship =
# "many-to-many"`, whose check does nothing.
join_may_warn_many_to_many <- function(spec, user_env) {
  length(spec$op) > 0L && all(spec$op == "==") && join_is_direct(user_env)
}

# Port of dplyr's is_direct() (R/join-rows.R): the caller is the global env's
# code, or code of the package under test (testthat clones the namespace, so
# compare namespace names).
join_is_direct <- function(env) {
  if (identical(env, emptyenv())) {
    return(FALSE)
  }
  top <- topenv(env)
  if (identical(top, globalenv())) {
    return(TRUE)
  }
  tested <- Sys.getenv("TESTTHAT_PKG")
  nzchar(tested) && isNamespace(top) && identical(rlang::ns_env_name(top), tested)
}

# Is `by` one of the three spellings dplyr treats as a cross join: `character()`,
# a named `character(0)`, or `list(x = character(), y = character())`?
is_cross_by <- function(by) {
  if (is.character(by) && length(by) == 0L) {
    return(TRUE)
  }
  is.list(by) && !inherits(by, "dplyr_join_by") && length(by) == 2L &&
    is.character(by[["x"]]) && length(by[["x"]]) == 0L &&
    is.character(by[["y"]]) && length(by[["y"]]) == 0L
}

# The empty join spec of a cross join.
join_cross_spec <- function() {
  list(left = character(0), right = character(0), op = character(0),
       filter = character(0))
}

# dplyr's lifecycle warning for `by = character()`. `env` is dplyr's namespace:
# lifecycle takes the package named in "was deprecated in dplyr 1.1.0" from it.
# `user_env` is the frame that called the join verb.
warn_join_cross_by <- function(user_env) {
  lifecycle::deprecate_warn(
    when = "1.1.0",
    what = I("Using `by = character()` to perform a cross join"),
    with = "cross_join()",
    env = asNamespace("dplyr"),
    user_env = user_env,
    id = "dplyr-by-for-cross-join"
  )
}

# The type label dplyr and vctrs print in an incompatible-type error (joins,
# bind_rows(), set operations): vctrs::vec_ptype_full() of a zero-length
# prototype, so `<datetime<UTC>>` and the levels hash of `<factor<4d52a>>` match.
# `tz` is a POSIXct column's zone (`""` is local time). The hash covers the
# levels as stored: tbl_gpu() converts them to UTF-8, so levels that were
# "unknown" or latin1 hash differently from dplyr's label of the original column.
join_key_type_label <- function(type, levels = NULL, tz = "UTC") {
  if (identical(type, "INT64")) {
    return("integer64")  # vctrs' label for bit64::integer64()
  }
  ordered <- isTRUE(attr(levels, "ordered"))
  proto <- switch(type,
    # not factor(): it drops an NA level and stops on duplicated levels, which
    # vctrs keeps (and hashes) in the label
    DICTIONARY32 = structure(
      integer(), levels = as.character(levels),
      class = if (ordered) c("ordered", "factor") else "factor"
    ),
    BOOL8 = logical(),
    INT32 = integer(),
    FLOAT64 = double(),
    STRING = character(),
    TIMESTAMP_DAYS = as.Date(character()),
    TIMESTAMP_SECONDS = ,
    TIMESTAMP_MILLISECONDS = ,
    TIMESTAMP_MICROSECONDS = ,
    TIMESTAMP_NANOSECONDS = as.POSIXct(character(), tz = tz_localize(tz %||% "UTC")),
    NULL
  )
  if (is.null(proto)) {
    return(tolower(type))
  }
  vctrs::vec_ptype_full(proto)
}

abort_join_incompatible_type <- function(x_name, y_name, x_type, y_type,
                                         x_levels = NULL, y_levels = NULL,
                                         x_tz = "UTC", y_tz = "UTC") {
  abort_join(
    c(
      sprintf("Can't join `x$%s` with `y$%s` due to incompatible types.",
              x_name, y_name),
      i = sprintf("`x$%s` is a <%s>.", x_name, join_key_type_label(x_type, x_levels, x_tz)),
      i = sprintf("`y$%s` is a <%s>.", y_name, join_key_type_label(y_type, y_levels, y_tz))
    ),
    class = "dplyr_error_join_incompatible_type"
  )
}

# Types an all-NA logical ("unspecified") key can take from the other side.
join_unspecified_partner_types <- c("STRING", "DICTIONARY32", "TIMESTAMP_DAYS",
                                    "TIMESTAMP_MICROSECONDS")

# Numeric types the join-condition AST evaluator widens by itself
# (src/expr_eval.hpp, `ast_cast_op_for_type()`).
join_ast_numeric_types <- c("INT32", "INT64", "FLOAT64")

# Resolve the common type of every join key pair, equi and non-equi, from the
# schemas alone, so an incompatible pair raises dplyr's error at the verb in
# eager and lazy mode. The rule is resolve_common_col_type() (R/bind.R).
#
# Returns `join_spec`. Pairs of one type (the common case) leave it untouched. A
# pair that needs a cast is recorded in `$key_casts`: `idx` (its position in the
# spec), `type` (the common type), `cast_left`/`cast_right`, the source types and
# a factor side's levels. lower_join() applies the casts, and
# build_join_output_info() reads a merged key's output type from them. Recorded
# apart from equi pairs: a rolling INT32/FLOAT64 pair (it is searched, not
# evaluated) and a non-equi STRING pair (`string_codes`). Other non-equi numeric
# pairs are only validated: the expression evaluator widens its operands itself.
#
# A logical key against a string, factor, Date or POSIXct key is no error yet:
# vctrs gives an all-NA logical the other side's type, and only the data can say
# whether the column is one. The pair is recorded with `unspecified = TRUE`;
# apply_join_key_casts() checks the values, and the verb computes the join at
# once (join_key_check_reads_data()) so that dplyr's error is the verb's.
# `marker` is TRUE for a column known to be all NA (a `vctrs::unspecified()` one,
# named in the tbl's `$unspecified`: `x_unspecified`, `y_unspecified`), which
# needs no check.
#
# dplyr names the first bad pair in `by` order. A pair with no common type after
# an unchecked logical one is therefore stored as `$key_abort` (the arguments of
# its error), raised by the join after the earlier pairs' checks.
resolve_join_key_types <- function(x_schema, y_schema, join_spec,
                                   x_unspecified = NULL, y_unspecified = NULL) {
  lt <- unname(x_schema$types[match(join_spec$left, x_schema$names)])
  rt <- unname(y_schema$types[match(join_spec$right, y_schema$names)])
  mismatch <- which(lt != rt)

  # cudf's AST evaluator can't compare strings, so both sides of a non-equi
  # STRING pair are replaced by INT32 codes of one shared order. A closest()
  # pair is searched on the strings themselves.
  casts <- list()
  for (i in which(lt == "STRING" & rt == "STRING" & join_spec$op != "==" &
                  join_spec$filter == "none")) {
    casts[[length(casts) + 1L]] <- list(
      idx = i, type = "INT32", left_type = "STRING", right_type = "STRING",
      cast_left = TRUE, cast_right = TRUE, string_codes = TRUE
    )
  }
  if (length(mismatch) == 0L) {
    if (length(casts) > 0L) {
      join_spec$key_casts <- casts
    }
    return(join_spec)
  }

  zone_of <- function(schema, types, name) {
    if (identical(types, "TIMESTAMP_MICROSECONDS")) {
      tz_by_position(schema)[[match(name, schema$names)]]
    } else {
      "UTC"
    }
  }
  unchecked <- FALSE # an unspecified pair whose values are not known yet
  for (i in mismatch) {
    fx <- identical(lt[i], "DICTIONARY32")
    fy <- identical(rt[i], "DICTIONARY32")
    lvls_x <- if (fx) x_schema$factor_levels[[join_spec$left[i]]]
    lvls_y <- if (fy) y_schema$factor_levels[[join_spec$right[i]]]
    res <- resolve_common_col_type(lt[i], rt[i], fx, fy, lvls_x, lvls_y)
    if (!isTRUE(res$ok)) {
      other <- if (identical(lt[i], "BOOL8")) rt[i] else if (identical(rt[i], "BOOL8")) lt[i]
      tz_x <- zone_of(x_schema, lt[i], join_spec$left[i])
      tz_y <- zone_of(y_schema, rt[i], join_spec$right[i])
      if (!is.null(other) && unspecified_partner_type(other, if (fx) lvls_x else lvls_y)) {
        left_unspec <- identical(lt[i], "BOOL8")
        marker <- if (left_unspec) join_spec$left[i] %in% x_unspecified
                  else join_spec$right[i] %in% y_unspecified
        casts[[length(casts) + 1L]] <- list(
          idx = i, type = other,
          left_type = lt[i], right_type = rt[i],
          cast_left = left_unspec, cast_right = !left_unspec,
          left_levels = lvls_x, right_levels = lvls_y,
          left_tz = tz_x, right_tz = tz_y,
          unspecified = TRUE, marker = marker
        )
        unchecked <- unchecked || !marker
        next
      }
      args <- list(join_spec$left[i], join_spec$right[i], lt[i], rt[i],
                   lvls_x, lvls_y, tz_x, tz_y)
      if (!unchecked) {
        do.call(abort_join_incompatible_type, args)
      }
      # an earlier pair may fail first: raised after its check
      join_spec$key_abort <- args
      break
    }
    if (join_spec$op[i] != "==" && join_spec$filter[i] == "none" &&
        lt[i] %in% join_ast_numeric_types && rt[i] %in% join_ast_numeric_types) {
      next
    }
    casts[[length(casts) + 1L]] <- list(
      idx = i, type = res$type,
      left_type = lt[i], right_type = rt[i],
      cast_left = !identical(lt[i], res$type),
      cast_right = !identical(rt[i], res$type),
      left_levels = lvls_x, right_levels = lvls_y
    )
  }
  if (length(casts) > 0L) {
    join_spec$key_casts <- casts
  }
  join_spec
}

# Port of dplyr's add_suffixes(): `suffix` is appended to every name of `x` that
# is in `y` or repeated, again and again until all are unique (so `val` becomes
# `val.y.y` when `val.y` is taken). `suffix = ""` leaves `x` alone, even with a
# collision: see join_output_would_collide().
add_suffixes <- function(x, y, suffix) {
  if (length(x) == 0 || identical(suffix, "")) {
    return(x)
  }

  combined <- c(y, x)
  dup <- duplicated(combined)
  while (any(dup)) {
    combined[dup] <- paste0(combined[dup], suffix)
    dup <- duplicated(combined)
  }

  n_y <- length(y)
  combined[seq.int(n_y + 1L, n_y + length(x))]
}

# A join's output columns: `names`, `types`, the side each comes from (`origin`)
# and its name there (`source_names`), `factor_levels`, `tz`, and `cast_keys`
# (merged keys whose two sides had different types). A port of dplyr's
# join_cols().
#
# `keep = TRUE` keeps every column of both sides and suffixes every shared name.
# `keep = FALSE` stands for dplyr's `NULL` default too, which is decided per
# condition, not for the whole join: an `==` condition merges its two key columns
# into the left one under its bare name, and any other condition keeps both of
# its columns, suffixed like the rest. So `join_by(c == d, a >= b)` drops `d` and
# keeps `a` and `b`.
build_join_output_info <- function(left_schema, right_schema, join_spec,
                                   suffix = c(".x", ".y"), keep = FALSE) {
  left_names <- left_schema$names
  right_names <- right_schema$names

  if (isTRUE(keep)) {
    left_out_names <- add_suffixes(left_names, right_names, suffix[1])
    right_out_names <- add_suffixes(right_names, left_names, suffix[2])
    right_keep <- right_names
  } else {
    is_eq <- join_spec$op == "=="
    x_ignore <- join_spec$left[is_eq]
    y_ignore <- join_spec$right[is_eq]

    y_aux <- setdiff(right_names, c(x_ignore, y_ignore))
    x_check <- !left_names %in% x_ignore

    left_out_names <- left_names
    left_out_names[x_check] <- add_suffixes(left_names[x_check],
                                            c(x_ignore, y_aux), suffix[1])

    right_out_all <- add_suffixes(right_names, left_names, suffix[2])
    keep_idx <- !right_names %in% y_ignore
    right_keep <- right_names[keep_idx]
    right_out_names <- right_out_all[keep_idx]
  }

  out_names <- c(left_out_names, right_out_names)
  origin <- c(rep("left", length(left_out_names)), rep("right", length(right_out_names)))
  source_names <- c(left_names, right_keep)

  types <- c(left_schema$types, right_schema$types[match(right_keep, right_names)])
  factor_levels <- join_output_factor_levels(left_schema, right_schema,
                                             out_names, origin, source_names)

  # A merged equi key whose two sides had different types leaves the join as one
  # column of the common type; a factor + character key becomes plain STRING.
  cast_keys <- character(0)
  if (!isTRUE(keep) && !is.null(join_spec$key_casts)) {
    for (cast in join_spec$key_casts) {
      # Non-equi columns keep their own types (matched on cast copies).
      if (join_spec$op[cast$idx] != "==") next
      pos <- match(join_spec$left[cast$idx], left_names)
      types[pos] <- cast$type
      cast_keys <- c(cast_keys, left_out_names[pos])
      if (!identical(cast$type, "DICTIONARY32")) {
        factor_levels[[left_out_names[pos]]] <- NULL
      } else if (isTRUE(cast$unspecified)) {
        # the factor side's levels, whichever side that is
        if (is.null(factor_levels)) factor_levels <- list()
        factor_levels[[left_out_names[pos]]] <- cast$left_levels %||% cast$right_levels
      }
    }
    if (length(factor_levels) == 0) factor_levels <- NULL
  }

  # POSIXct zones: every column keeps its own side's zone; a merged equi key
  # takes vctrs' common tzone of the two sides (a Date side has none).
  zones <- c(tz_by_position(left_schema),
             tz_by_position(right_schema)[match(right_keep, right_names)])
  if (!isTRUE(keep)) {
    for (i in which(is_eq)) {
      lpos <- match(join_spec$left[i], left_names)
      if (!identical(unname(types[lpos]), "TIMESTAMP_MICROSECONDS")) next
      rpos <- match(join_spec$right[i], right_names)
      zones[lpos] <- tz_fold(
        if (identical(unname(left_schema$types[lpos]), "TIMESTAMP_MICROSECONDS")) zones[lpos],
        if (identical(unname(right_schema$types[rpos]), "TIMESTAMP_MICROSECONDS")) {
          tz_by_position(right_schema)[[rpos]]
        }
      ) %||% "UTC"
    }
  }

  list(
    names = out_names,
    types = types,
    origin = origin,
    source_names = source_names,
    factor_levels = factor_levels,
    tz = tz_from_positions(out_names, types, tz_localize(zones)),  # vec_slice(): absent -> ""
    cast_keys = cast_keys
  )
}

# The input schemas' factor levels under the join's output names. A merged equi
# key takes the left side's levels: its two level sets are the same
# (join_factor_key_levels_conflict()).
join_output_factor_levels <- function(left_schema, right_schema, out_names, origin, source_names) {
  factor_levels <- list()
  for (i in seq_along(out_names)) {
    src_schema <- if (identical(origin[i], "left")) left_schema else right_schema
    lvls <- src_schema$factor_levels[[source_names[i]]]
    if (!is.null(lvls)) {
      factor_levels[[out_names[i]]] <- lvls
    }
  }
  if (length(factor_levels) == 0) NULL else factor_levels
}

# Does an equi condition compare two factor columns with different levels? The
# GPU matches their INT32 codes, which mean different labels then, so the whole
# join goes to the CPU.
join_factor_key_levels_conflict <- function(x_schema, y_schema, join_spec) {
  for (i in which(join_spec$op == "==")) {
    lvls_x <- x_schema$factor_levels[[join_spec$left[i]]]
    lvls_y <- y_schema$factor_levels[[join_spec$right[i]]]
    if (!is.null(lvls_x) && !is.null(lvls_y) && !identical(lvls_x, lvls_y)) {
      return(TRUE)
    }
  }
  FALSE
}

# Does a key pair (equi or not) unify a Date with a non-UTC POSIXct? dplyr casts
# such a Date to local midnight of that zone, which moves with DST; the native
# cast is UTC midnight, exact only for a UTC-equivalent zone.
join_date_posixct_needs_cpu <- function(x_schema, y_schema, join_spec) {
  li <- match(join_spec$left, x_schema$names)
  ri <- match(join_spec$right, y_schema$names)
  lt <- unname(x_schema$types[li])
  rt <- unname(y_schema$types[ri])
  pair <- (lt == "TIMESTAMP_DAYS" & rt == "TIMESTAMP_MICROSECONDS") |
    (lt == "TIMESTAMP_MICROSECONDS" & rt == "TIMESTAMP_DAYS")
  if (!any(pair)) {
    return(FALSE)
  }
  zone <- ifelse(lt == "TIMESTAMP_MICROSECONDS",
                 tz_by_position(x_schema)[li], tz_by_position(y_schema)[ri])
  any(pair & !vapply(zone, tz_is_utc, logical(1)))
}

# Would the join's output have a duplicated column name? Only possible with a
# `suffix` element of "" (see add_suffixes()). dplyr then overwrites the earlier
# column with the later one, which leaves one column fewer; the GPU gather can't
# do that, so the callers send the join to the CPU.
join_output_would_collide <- function(left_schema, right_schema, join_spec,
                                      suffix, keep) {
  info <- build_join_output_info(left_schema, right_schema, join_spec,
                                 suffix = suffix, keep = keep)
  anyDuplicated(info$names) > 0
}

build_join_schema <- function(left_schema, right_schema, join_spec,
                              suffix = c(".x", ".y"), keep = FALSE) {
  info <- build_join_output_info(left_schema, right_schema, join_spec,
                                 suffix = suffix, keep = keep)
  info[c("names", "types", "factor_levels", "tz")]
}

estimate_gpu_bytes <- function(nrow, types) {
  bytes_per_type <- c(FLOAT32 = 4, INT32 = 4, INT16 = 2, INT8 = 1, BOOL8 = 1,
                      STRING = 32, TIMESTAMP_DAYS = 4, DICTIONARY32 = 4)[types]
  bytes_per_type[is.na(bytes_per_type)] <- 8

  data_bytes <- sum(nrow * bytes_per_type)
  mask_bytes <- ceiling(nrow / 8) * length(types)

  data_bytes + mask_bytes
}

warn_if_join_too_large <- function(join_type, x, y, join_spec, suffix, keep) {
  dims_x <- tryCatch(base_dim(x), error = function(e) NULL)
  dims_y <- tryCatch(base_dim(y), error = function(e) NULL)
  if (is.null(dims_x) || is.null(dims_y)) {
    return(invisible(NULL))
  }

  n_left <- dims_x[1]
  n_right <- dims_y[1]

  est_rows <- switch(join_type,
    "right" = n_right,
    "inner" = min(n_left, n_right),
    "full" = n_left + n_right,
    "cross" = n_left * n_right,
    n_left
  )

  # semi/anti joins return x's columns only
  schema <- if (join_type %in% c("semi", "anti")) {
    x$schema
  } else {
    build_join_schema(x$schema, y$schema, join_spec,
                      suffix = suffix, keep = keep)
  }
  est_bytes <- estimate_gpu_bytes(est_rows, schema$types)

  # What cuplyr can allocate, not the device's free memory: a memory pool that
  # grew holds pages the device no longer reports as free.
  mem <- gpu_memory_state()
  free_bytes <- gpu_allocatable_bytes(mem)
  if (!isTRUE(mem$available) || is.na(free_bytes)) {
    return(invisible(NULL))
  }

  if (est_bytes > free_bytes * 0.8) {
    warning(
      sprintf(
        "Join output is estimated at ~%.2f GB with only %.2f GB free on GPU. ",
        est_bytes / 1e9,
        free_bytes / 1e9
      ),
      "Many-to-many joins can exceed this estimate; consider filtering or ",
      "calling gpu_gc() before joining.",
      call. = FALSE
    )
  }
}

# The validate_join_*() functions raise dplyr's own text for a bad argument
# value. (dplyr's message for `multiple` does not name the value.)
validate_join_multiple <- function(multiple) {
  if (!is.character(multiple) || length(multiple) != 1) {
    stop("`multiple` must be a string.", call. = FALSE)
  }
  if (!multiple %in% c("all", "any", "first", "last")) {
    stop('`multiple` must be one of "all", "any", "first", or "last".',
         call. = FALSE)
  }
  multiple
}

# `max_length` is 2 for inner_join() (separate values for x and y), 1 otherwise.
validate_join_unmatched <- function(unmatched, max_length = 1L) {
  if (!is.character(unmatched)) {
    stop(sprintf("`unmatched` must be a character vector, not %s.",
                 paste(deparse(unmatched), collapse = " ")), call. = FALSE)
  }
  if (length(unmatched) < 1 || length(unmatched) > max_length) {
    expected <- if (max_length == 1L) "length 1" else paste0("length 1 or ", max_length)
    stop(sprintf("`unmatched` must be %s, not %d.", expected, length(unmatched)),
         call. = FALSE)
  }
  bad <- setdiff(unmatched, c("drop", "error"))
  if (length(bad) > 0) {
    stop(sprintf('`unmatched` must be one of "drop" or "error", not "%s".', bad[1]),
         call. = FALSE)
  }
  unmatched
}

validate_join_relationship <- function(relationship) {
  if (is.null(relationship)) {
    return(relationship)
  }
  if (!is.character(relationship) || length(relationship) != 1) {
    stop("`relationship` must be a string or character vector.", call. = FALSE)
  }
  valid <- c("one-to-one", "one-to-many", "many-to-one", "many-to-many")
  if (!relationship %in% valid) {
    stop(sprintf(
      '`relationship` must be one of "one-to-one", "one-to-many", "many-to-one", or "many-to-many", not "%s".',
      relationship
    ), call. = FALSE)
  }
  relationship
}

validate_join_na_matches <- function(na_matches) {
  if (!is.character(na_matches) || length(na_matches) != 1) {
    stop("`na_matches` must be a string or character vector.", call. = FALSE)
  }
  if (!na_matches %in% c("na", "never")) {
    stop(sprintf('`na_matches` must be one of "na" or "never", not "%s".', na_matches),
         call. = FALSE)
  }
  na_matches
}

# A bad `suffix` value as dplyr's message describes it.
describe_suffix_value <- function(x) {
  if (!is.character(x)) {
    if (length(x) == 1 && is.na(x)) {
      return("`NA`")
    }
    return(sprintf("a %s vector", typeof(x)))
  }
  if (length(x) == 0) {
    return("an empty character vector")
  }
  if (length(x) == 1) {
    return(sprintf('the string "%s"', x))
  }
  "a character vector"
}

# (An element of "" is legal: that side gets no suffix.)
validate_join_suffix <- function(suffix) {
  if (!is.character(suffix) || length(suffix) != 2) {
    rlang::abort(sprintf(
      "`suffix` must be a character vector of length 2, not %s of length %d.",
      describe_suffix_value(suffix), length(suffix)
    ))
  }
  if (anyNA(suffix)) {
    rlang::abort("`suffix` can't be `NA`.")
  }
  suffix
}

# =============================================================================
# The conditions of `multiple =`, `relationship =` and `unmatched =`
#
# dplyr gets them from vctrs::vec_locate_matches(). Here their classes, texts and
# reported rows are rebuilt from `diag`, the first-offender rows join_map_stats()
# (src/ops_join.cpp) finds in the join maps: `left_multi_first`,
# `right_multi_first` and `right_multi_at` (the y row, and the x row at which it
# is met; worked out only when a check will read them), `left_unmatched_first`
# and `right_unmatched_first`. All are 0-based, -1 for none.
#
# The maps are read after the `multiple =` filter, as vctrs resolves `multiple`
# first: the other two see only the matches it kept. "left" is always x and
# "right" always y, for right_join() too.
# =============================================================================

# dplyr's stop_join() and warn_join(). No call is given: lower_join() doesn't
# know the verb's frame.
abort_join <- function(message, class) {
  rlang::abort(message, class = c(class, "dplyr_error_join", "dplyr_error"))
}

warn_join <- function(message, class) {
  rlang::warn(message, class = c(class, "dplyr_warning_join", "dplyr_warning"))
}

# May vctrs split a join's y keys into several nesting containers?
#
# vctrs::vec_locate_matches() (compute_nesting_container_info(), src/match.c)
# orders y's keys into containers of nested ranges whenever more than one key
# column remains from the first condition that is not `==` onward: two
# inequalities (`between()`, `within()`, `overlaps()`), an inequality or a
# `closest()` written before an equality. A row's matches are then visited
# container by container, which the first-offender rule of join_map_stats() (one
# ordering of y's keys) doesn't follow. TRUE is the conservative answer.
join_by_may_split <- function(by) {
  first <- which(by$op != "==" | by$filter != "none")
  length(first) > 0L && length(by$op) - first[[1L]] >= 1L
}

# Does the GPU's diag say a `relationship` is violated in a way whose reported
# row depends on the order vctrs visits the rows in? `many-to-one` doesn't (the
# first x row with more than one match), and `many-to-many` raises nothing.
join_relationship_violated <- function(diag, relationship) {
  switch(relationship %||% "",
    "one-to-one" = diag$left_multi_first >= 0 || diag$right_multi_first >= 0,
    "one-to-many" = diag$right_multi_first >= 0,
    FALSE
  )
}

# The `join_by()` of a join spec. `between()` and the like come back as the
# conditions dplyr expands them to, so vctrs sees what the user's call gave it.
join_by_from_spec <- function(by) {
  conds <- lapply(seq_along(by$op), function(i) {
    cond <- rlang::call2(by$op[[i]],
                         rlang::call2("$", quote(x), rlang::sym(by$left[[i]])),
                         rlang::call2("$", quote(y), rlang::sym(by$right[[i]])))
    if (by$filter[[i]] != "none") cond <- rlang::call2("closest", cond)
    cond
  })
  rlang::inject(dplyr::join_by(!!!conds))
}

# Have dplyr raise the relationship error of a join the GPU found one in, for the
# joins whose reported row depends on vctrs' order: the real verb runs on the key
# columns of the two input tables (`input_ptrs`, `list(left, right)`), and its
# error is raised again here without a call, as the GPU's own are.
#
# Nothing is raised when dplyr finds no violation (with `multiple = "any"` the GPU
# may keep other matches) or fails for another reason: the caller's check then
# raises the GPU's own error, naming the GPU's row.
#
# On this error path only, both inputs' key columns are copied to the host and
# vctrs computes all the matches of the join.
join_relationship_recheck <- function(ast, input_ptrs, relationship) {
  by <- ast$by
  keys <- function(side) {
    plan <- .subset2(ast, side)
    cols <- unique.default(by[[side]])
    schema <- infer_schema_memo(plan)
    ptr <- gpu_select(input_ptrs[[side]], match(cols, schema$names) - 1L)
    collect_frame(new_tbl_gpu(ptr, schema = infer_schema_memo(ast_select(plan, cols))))
  }
  x <- keys("left")
  y <- keys("right")
  verb <- getExportedValue("dplyr", paste0(ast$join_type, "_join"))
  args <- list(x, y, by = join_by_from_spec(by), multiple = ast$multiple,
               na_matches = ast$na_matches, relationship = relationship)
  if (ast$join_type != "full") args$unmatched <- "drop"
  # raised outside tryCatch(), whose `error` handler would catch it again
  e <- tryCatch({
    suppressWarnings(rlang::exec(verb, !!!args))
    NULL
  }, error = function(e) e)
  relationship_classes <- paste0("dplyr_error_join_relationship_",
                                 c("one_to_one", "one_to_many", "many_to_one"))
  # any other failure: the GPU's own error stands
  if (inherits(e, relationship_classes)) {
    abort_join(c(rlang::cnd_header(e), rlang::cnd_body(e)), class = class(e)[[1L]])
  }
  invisible(NULL)
}

# @param i 1-based row of the table `x_name`
stop_join_matches_multiple <- function(i, x_name, y_name, relationship) {
  abort_join(
    c(
      sprintf("Each row in `%s` must match at most 1 row in `%s`.", x_name, y_name),
      i = sprintf("Row %d of `%s` matches multiple rows in `%s`.", i, x_name, y_name)
    ),
    class = paste0("dplyr_error_join_relationship_", gsub("-", "_", relationship, fixed = TRUE))
  )
}

# Raise the error of a violated `relationship`.
#
# "one-to-one" checks both directions, in the order vctrs meets them: it visits
# the x rows in increasing order, and at each one looks first for several matches
# of the x row, then for a y row an earlier x row already matched. So x is
# reported when its first row with several matches is not after the x row at
# which a y row is first matched twice. This is vctrs' order when y's keys fall
# into one nesting container; for the joins where they may not
# (join_by_may_split()), check_nonequi_cardinality() has dplyr raise the error
# first.
check_join_relationship <- function(diag, relationship) {
  x_multi <- diag$left_multi_first
  y_multi <- diag$right_multi_first
  report_x <- x_multi >= 0 && switch(relationship,
    "one-to-one" = y_multi < 0 || x_multi <= diag$right_multi_at,
    "many-to-one" = TRUE,
    FALSE
  )
  if (report_x) {
    stop_join_matches_multiple(x_multi + 1L, "x", "y", relationship)
  }
  if (y_multi >= 0 && relationship %in% c("one-to-one", "one-to-many")) {
    stop_join_matches_multiple(y_multi + 1L, "y", "x", relationship)
  }
  invisible(NULL)
}

# dplyr's many-to-many warning of the default `relationship`: only when both
# directions have a row with several matches.
warn_relationship_many_to_many <- function(left_multi, right_multi_first) {
  if (left_multi < 0 || right_multi_first < 0) return(invisible(NULL))
  warn_join(
    c(
      "Detected an unexpected many-to-many relationship between `x` and `y`.",
      i = sprintf("Row %d of `x` matches multiple rows in `y`.", left_multi + 1L),
      i = sprintf("Row %d of `y` matches multiple rows in `x`.", right_multi_first + 1L),
      i = paste0("If a many-to-many relationship is expected, set `relationship = ",
                '"many-to-many"` to silence this warning.')
    ),
    class = "dplyr_warning_join_relationship_many_to_many"
  )
}

# A validated `unmatched` per side: one value for both, or `c(x, y)`.
resolve_unmatched_sides <- function(unmatched) {
  list(x = unmatched[[1L]], y = unmatched[[length(unmatched)]])
}

# Raise dplyr's conditions for `relationship =` and `unmatched =` from a mutating
# join's `diag` (see above). In dplyr's order: the relationship check first (or,
# with both defaults `relationship = NULL` and `multiple = "all"`, the
# many-to-many warning), then unmatched rows of x, then of y. Unmatched rows are
# an error only where the join would drop them: x's in an inner or right join,
# y's in an inner or left one.
check_join_cardinality <- function(diag, join_type, multiple, relationship, unmatched) {
  if (!is.null(relationship)) {
    check_join_relationship(diag, relationship)
  } else if (identical(multiple, "all")) {
    warn_relationship_many_to_many(diag$left_multi_first, diag$right_multi_first)
  }

  sides <- resolve_unmatched_sides(unmatched)
  left_unmatched <- diag$left_unmatched_first
  if (join_type %in% c("inner", "right") && identical(sides$x, "error") && left_unmatched >= 0) {
    abort_join(
      c(
        "Each row of `x` must have a match in `y`.",
        i = sprintf("Row %d of `x` does not have a match.", left_unmatched + 1L)
      ),
      class = "dplyr_error_join_matches_nothing"
    )
  }
  right_unmatched <- diag$right_unmatched_first
  if (join_type %in% c("inner", "left") && identical(sides$y, "error") && right_unmatched >= 0) {
    abort_join(
      c(
        "Each row of `y` must be matched by `x`.",
        i = sprintf("Row %d of `y` was not matched.", right_unmatched + 1L)
      ),
      class = "dplyr_error_join_matches_remaining"
    )
  }
  invisible(NULL)
}

# Run a join in dplyr on the CPU: `verb_fn(x, y, !!!args)`. `args` holds the
# user's own values (`by`, `keep`, ...), so dplyr's defaults and checks apply.
join_route_to_fallback <- function(verb_name, verb_fn, x, y, args, user_env = NULL, reason) {
  y_plan <- y
  y <- fallback_materialize(y)
  y_tbl <- collect_other_side(y)
  # `by = character()`: dplyr's own deprecation warning would blame the
  # calling package (cuplyr) and add lifecycle's "report the issue" bullets, so
  # warn here with the user's frame and mute the copy dplyr raises inside the
  # fallback -- exactly one warning (nest_join() does the same).
  mute <- !is.null(user_env) && is_cross_by(args$by)
  if (mute) {
    warn_join_cross_by(user_env)
  }
  run <- function(tbl) {
    mute_cross_by_warning(rlang::inject(verb_fn(tbl, y_tbl, !!!args)), mute)
  }
  # dplyr's advisory many-to-many warning (relationship = NULL) fires only for
  # a call it sees as direct (`is_direct(caller_env())`, R/join-rows.R). When
  # the user's call was direct, run dplyr from a frame whose top environment
  # is the global env instead of cuplyr's namespace, so the warning survives
  # the fallback (e.g. `multiple = "warning"` on an equi join).
  if (!is.null(user_env) && join_is_direct(user_env)) {
    environment(run) <- rlang::env(
      globalenv(), verb_fn = verb_fn, y_tbl = y_tbl, args = args, mute = mute,
      mute_cross_by_warning = mute_cross_by_warning
    )
  }
  # (x the same table as y: it runs once)
  gpu_fallback(verb_name, x, run, reason = reason, also = y,
               computed = fallback_same_side(x, y_plan, y))
}

# Evaluate `expr` (lazily, inside the handler), muting dplyr's `by =
# character()` deprecation warning.
mute_cross_by_warning <- function(expr, mute = TRUE) {
  if (!mute) {
    return(expr)
  }
  withCallingHandlers(expr, lifecycle_warning_deprecated = function(w) {
    rlang::cnd_muffle(w)
  })
}

# Shared body of left_join(), inner_join(), full_join() and right_join().
# `unmatched = NULL` means the verb has no such argument (full_join()): it is not
# validated and not forwarded to dplyr, and the node gets "drop".
#
# The `by = character()` warning comes last, so a fallback, which warns by
# itself, never warns twice.
mutating_join <- function(join_type, x, y, by, copy, suffix, keep, na_matches,
                          multiple, unmatched, relationship, user_env) {
  y <- dplyr::auto_copy(x, y, copy = copy)
  check_unique_join_inputs(x, y, call = rlang::caller_env())
  check_join_cols_unique(by, x, keep = keep, call = rlang::caller_env(), y = y)
  verb <- paste0(join_type, "_join")
  verb_fn <- getExportedValue("dplyr", verb)
  fallback_args <- function(reason) {
    args <- list(by = by, suffix = suffix, keep = keep, na_matches = na_matches,
                 multiple = multiple)
    if (!is.null(unmatched)) args$unmatched <- unmatched
    args$relationship <- relationship
    join_route_to_fallback(verb, verb_fn, x, y, args, user_env = user_env, reason = reason)
  }

  # element names follow dplyr's row gathering (`""` for null-extended rows)
  if (join_names_need_cpu(x, y, join_type)) {
    return(fallback_args(join_names_reason(x, y, join_type)))
  }

  # `multiple = "error"`/`"warning"` are undocumented (defunct in dplyr's NEWS)
  # but still reach vctrs and work: dplyr's CPU path is exact for every join
  # shape, so the native code only ever sees all/any/first/last.
  if (is.character(multiple) && length(multiple) == 1 &&
      multiple %in% c("error", "warning")) {
    return(fallback_args("`multiple = \"error\"`/`\"warning\"` is defunct in dplyr but still works; dplyr runs it."))
  }

  if (!join_by_natively_supported(by, x, y)) {
    return(fallback_args(join_by_fallback_reason(by, x, y)))
  }

  suffix <- validate_join_suffix(suffix)
  na_matches <- validate_join_na_matches(na_matches)
  multiple <- validate_join_multiple(multiple)
  if (!is.null(unmatched)) {
    unmatched <- validate_join_unmatched(unmatched,
                                         max_length = if (join_type == "inner") 2L else 1L)
  }
  relationship <- validate_join_relationship(relationship)

  cross_by <- is_cross_by(by)
  join_spec <- if (cross_by) join_cross_spec() else parse_join_by(by, x, y)
  # The default relationship only warns for direct all-equi calls (decided
  # here, where the verb was called, not when a lazy plan finally runs).
  if (is.null(relationship) && !join_may_warn_many_to_many(join_spec, user_env)) {
    relationship <- "many-to-many"
  }
  join_spec <- resolve_join_key_types(x$schema, y$schema, join_spec,
                                      x$unspecified, y$unspecified)

  key_reason <- join_key_fallback_reason(x$schema, y$schema, join_spec)
  if (!is.null(key_reason)) {
    return(fallback_args(key_reason))
  }

  # `by = character()` suffixes every common name whatever `keep` says, which
  # is what an empty spec with keep = TRUE does. A `NULL` is resolved per
  # condition where `keep = FALSE` is (build_join_output_info()).
  keep_resolved <- if (cross_by) TRUE else keep %||% FALSE

  if (join_output_would_collide(x$schema, y$schema, join_spec, suffix, keep_resolved)) {
    return(fallback_args("`suffix` would give two output columns the same name; dplyr resolves the clash."))
  }

  if (cross_by) {
    warn_join_cross_by(user_env)
  }

  push_join(join_type, x, y, join_spec, suffix = suffix, keep = keep_resolved,
            na_matches = na_matches, multiple = multiple,
            unmatched = unmatched %||% "drop", relationship = relationship,
            cross_by = cross_by)
}

# Shared body of semi_join() and anti_join() (see mutating_join()).
filtering_join <- function(join_type, x, y, by, copy, na_matches, user_env) {
  y <- dplyr::auto_copy(x, y, copy = copy)
  check_unique_join_inputs(x, y, call = rlang::caller_env())
  check_join_cols_unique(by, x, call = rlang::caller_env(), y = y)
  verb <- paste0(join_type, "_join")
  verb_fn <- getExportedValue("dplyr", verb)
  fallback_args <- function(reason) {
    join_route_to_fallback(verb, verb_fn, x, y, list(by = by, na_matches = na_matches),
                           user_env = user_env, reason = reason)
  }

  # x's rows are gathered, and so are their names (a constant name stays)
  if (!is.null(.subset2(x, "col_attrs")) && col_names_move(x)) {
    return(fallback_args(join_names_reason(x, NULL, join_type)))
  }

  if (!join_by_natively_supported(by, x, y)) {
    return(fallback_args(join_by_fallback_reason(by, x, y)))
  }

  na_matches <- validate_join_na_matches(na_matches)

  cross_by <- is_cross_by(by)
  join_spec <- if (cross_by) join_cross_spec() else parse_join_by(by, x, y)
  join_spec <- resolve_join_key_types(x$schema, y$schema, join_spec,
                                      x$unspecified, y$unspecified)

  key_reason <- join_key_fallback_reason(x$schema, y$schema, join_spec)
  if (!is.null(key_reason)) {
    return(fallback_args(key_reason))
  }

  if (cross_by) {
    warn_join_cross_by(user_env)
  }

  push_join(join_type, x, y, join_spec, suffix = c(".x", ".y"), keep = FALSE,
            na_matches = na_matches, cross_by = cross_by)
}

#' Mutating joins for `tbl_gpu` (`left_join()`, `inner_join()`, `full_join()`,
#' `right_join()`)
#'
#' Equi and non-equi joins on the GPU, with dplyr's `by=`/`keep=`/
#' `na_matches=`/`multiple=`/`unmatched=`/`relationship=` semantics. Row
#' order, key coalescing, suffixing and every cardinality check follow
#' `dplyr::left_join()` and friends. See "Details" for what runs on the GPU
#' and what runs in dplyr on the CPU.
#'
#' @param x,y `tbl_gpu` objects to join. If `y` is not a `tbl_gpu`, set
#'   `copy = TRUE` to upload it automatically (`tbl_gpu(y)`).
#' @param by Join specification: `NULL` (natural join on every common column
#'   name), an unnamed character vector (`c("a", "b")`, matched by identical
#'   name on both sides), a named character vector (`c("lx" = "ry")`, for
#'   differently-named keys), or a [dplyr::join_by()] spec. Key columns whose
#'   types differ are cast to their common type for matching, as in dplyr
#'   (integer/double/logical, factor/character, Date/POSIXct), and a pair
#'   with no common type raises `dplyr_error_join_incompatible_type` when the
#'   verb is called. `by = character()` (deprecated in dplyr 1.1.0, warns
#'   once) is a cross join with the usual `multiple=`/`relationship=`/
#'   `unmatched=` rules. `join_by()` conditions run on the GPU: equality
#'   (`a`, `a == b`), inequality (`>=`, `>`, `<=`, `<`, and the
#'   `between()`/`within()`/`overlaps()` helpers built from them), one
#'   `closest()` rolling condition next to any number of `==` conditions,
#'   and inequalities between two string columns. Two `closest()`
#'   conditions, `closest()` next to another inequality, and
#'   factor/logical/Date-vs-POSIXct rolling keys run in dplyr on the CPU
#'   (see `options(cuplyr.fallback = )` to be told), with the same result
#'   as dplyr.
#' @param copy Whether to upload a non-`tbl_gpu` `y` via `tbl_gpu()`.
#' @param suffix Length-2 character vector used to disambiguate colliding
#'   non-key column names (default `c(".x", ".y")`). As in dplyr, an
#'   already-taken suffixed name gets suffixed again (`val.y.y`) rather than
#'   silently colliding. A `suffix` with an empty element (`c("", "")`)
#'   that still leaves two columns with the same name runs in dplyr on the
#'   CPU, which gives dplyr's result (the right column replaces the left
#'   one, and the output has one column fewer).
#' @param ... Not used; dplyr itself requires these to be empty.
#' @param keep Whether to keep both sides' join key columns in the output.
#'   `NULL` (the default) resolves per condition, as in dplyr: an equi
#'   condition's key columns coalesce to one (the right-side copy is
#'   dropped), while a non-equi condition's columns are always kept on both
#'   sides (there is no single coalesced value for an inequality). Explicit
#'   `keep = FALSE` is only allowed when every condition is equi (otherwise
#'   it is dplyr's error); explicit `keep = TRUE` keeps and suffixes every
#'   key column on both sides.
#' @param na_matches `"na"` (default): an `NA` key matches another `NA` key,
#'   like `base::merge()`. `"never"`: `NA` keys never match anything,
#'   including another `NA`.
#' @param multiple How to resolve a left/right row matching more than one row
#'   on the other side: `"all"` (default, every match kept), `"any"`,
#'   `"first"`, or `"last"`, all on the GPU (the undocumented `"error"` and
#'   `"warning"` run in dplyr on the CPU). The default `"all"` costs nothing
#'   extra. Under right/full joins a y row that no kept pair uses is listed
#'   once as unmatched.
#' @param unmatched How to handle rows with no match: `"drop"` (default) or
#'   `"error"` (raises dplyr's `dplyr_error_join_matches_nothing`/
#'   `dplyr_error_join_matches_remaining` conditions, including the
#'   offending row number). `full_join()` has no `unmatched=` parameter,
#'   as in dplyr (it never drops a row).
#' @param relationship Optional cardinality assertion: `NULL` (default --
#'   emits dplyr's own many-to-many advisory warning whenever *both* sides
#'   have a genuine duplicate, for equality joins called directly; never for
#'   inequality/overlap joins or indirect calls, as in dplyr), `"one-to-one"`, `"one-to-many"`,
#'   `"many-to-one"`, or `"many-to-many"` (silences the advisory warning).
#'   A violation raises dplyr's `dplyr_error_join_relationship_*`
#'   condition, with its class vector and first-offending-row bullet. For a
#'   `join_by()` with another condition after its first inequality or
#'   `closest()` (`between()`, `within()` and `overlaps()` are two inequalities
#'   each), the GPU finds the violation and dplyr names the row, on the CPU from
#'   the key columns of both inputs.
#'
#'   On a lazy table this error, and that of `unmatched = "error"`, comes when
#'   the plan runs, at `collect()` or `compute()` for example, and not when you
#'   call the join. Some joins still run, and raise it, when you call them, such
#'   as those that run in dplyr on the CPU (see Details) and those with
#'   `by = character()`.
#' @return A `tbl_gpu` with dplyr's own row/column contract for the given
#'   join type. `right_join()`'s row order is x-matched rows (in `x`'s own
#'   order) followed by any unmatched `y` rows appended last.
#'
#' @details
#' ## On the GPU
#' - Equi joins (`join_by(a)`, `by = "col"`, `by = c(a = "b")`): a hash
#'   join, with the rows put in dplyr's order.
#' - Non-equi and mixed `join_by()` conditions (`>=`, `>`, `<=`, `<`, and
#'   their `between()`/`within()`/`overlaps()` forms).
#' - `na_matches=`, `multiple=`, `unmatched=` and `relationship=`, with
#'   dplyr's condition classes and message text.
#' - `join_by(closest(...))` rolling joins: exactly one `closest()`
#'   condition (`>=`, `>`, `<=`, `<`) plus `==` conditions, on integer,
#'   double, Date, POSIXct or string rolling keys. Each row of `x` finds its
#'   closest rows of `y` without building the whole inequality join. Every
#'   y row tied at the closest value is returned, and
#'   `multiple=`/`unmatched=`/`relationship=` act on those matches, as in
#'   dplyr.
#' - A non-equi condition comparing two string columns: strings compare in
#'   byte (C locale) order.
#'
#' ## In dplyr on the CPU
#' These, among others, run in dplyr and the result comes back to the GPU
#' (with a notice under `options(cuplyr.fallback = "warn")`):
#' - Two `closest()` conditions, `closest()` next to another inequality, and
#'   rolling keys that are factors, logicals or a Date against a POSIXct.
#' - A non-equi condition comparing a string with a non-string column.
#' - Factor keys whose levels differ between `x` and `y`.
#' - A `Date` key joined to a `POSIXct` key in a zone other than UTC (dplyr
#'   compares the date as local midnight of that zone).
#' - `suffix = c("", ...)` when it would still produce a genuine duplicate
#'   output column name.
#' - `nest_join()` (not one of the four verbs documented here) always runs
#'   on the CPU: its result holds a list column, which a GPU table can't hold.
#'
#' @name mutating-joins
#' @rdname mutating-joins
#' @export
#' @importFrom dplyr left_join
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' orders <- tbl_gpu(data.frame(id = c(1L, 2L, 3L, 4L), item = c("pen", "ink", "pad", "cap")))
#' prices <- tbl_gpu(data.frame(item = c("pen", "ink", "pad"), price = c(1.5, 4, 2.25)))
#'
#' # every order, with its price where there is one
#' left_join(orders, prices, by = "item") |> collect()
#' # only the orders that have a price
#' inner_join(orders, prices, by = "item") |> collect()
#' # every price, with the orders that match
#' right_join(orders, prices, by = "item") |> collect()
#' # every row of both
#' full_join(orders, prices, by = "item") |> collect()
left_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE,
                              suffix = c(".x", ".y"), ..., keep = NULL,
                              na_matches = "na", multiple = "all",
                              unmatched = "drop", relationship = NULL) {
  rlang::check_dots_empty0(...)
  mutating_join("left", x, y, by, copy, suffix, keep, na_matches, multiple,
                unmatched, relationship, user_env = rlang::caller_env())
}

#' @rdname mutating-joins
#' @export
#' @importFrom dplyr inner_join
inner_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE,
                               suffix = c(".x", ".y"), ..., keep = NULL,
                               na_matches = "na", multiple = "all",
                               unmatched = "drop", relationship = NULL) {
  rlang::check_dots_empty0(...)
  mutating_join("inner", x, y, by, copy, suffix, keep, na_matches, multiple,
                unmatched, relationship, user_env = rlang::caller_env())
}

#' @rdname mutating-joins
#' @export
#' @importFrom dplyr full_join
full_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE,
                              suffix = c(".x", ".y"), ..., keep = NULL,
                              na_matches = "na", multiple = "all",
                              relationship = NULL) {
  rlang::check_dots_empty0(...)
  # full_join() has no `unmatched=` in dplyr (every row, matched or not, is
  # always kept), so passing it lands in `...` and errors, as in dplyr.
  mutating_join("full", x, y, by, copy, suffix, keep, na_matches, multiple,
                unmatched = NULL, relationship, user_env = rlang::caller_env())
}

#' @rdname mutating-joins
#' @export
#' @importFrom dplyr right_join
right_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE,
                               suffix = c(".x", ".y"), ..., keep = NULL,
                               na_matches = "na", multiple = "all",
                               unmatched = "drop", relationship = NULL) {
  rlang::check_dots_empty0(...)
  mutating_join("right", x, y, by, copy, suffix, keep, na_matches, multiple,
                unmatched, relationship, user_env = rlang::caller_env())
}

#' Filtering joins for `tbl_gpu` (`semi_join()`, `anti_join()`)
#'
#' `semi_join()` keeps the rows of `x` that have a match in `y`, and
#' `anti_join()` the rows that have none, as in dplyr. Both run on the GPU.
#' As in dplyr, they take no `suffix`/`keep`/`multiple`/`unmatched`/
#' `relationship` arguments: nothing from `y` is added, so the result has
#' `x`'s columns and a subset of its rows (each kept row once, duplicates of
#' `x` included), and keeps `x`'s `group_by()` grouping.
#'
#' `by` accepts the same forms as the mutating joins (see `?mutating-joins`):
#' `NULL`, a character vector, or a [dplyr::join_by()] spec, including
#' non-equi conditions (`>=`, `>`, `<=`, `<`, `between()`/`within()`/
#' `overlaps()`). A single `closest()` condition runs on the GPU (it asks
#' whether an x row has a closest match), as do non-equi conditions over two
#' string columns; other shapes run in dplyr on the CPU, as for the mutating
#' joins (set `options(cuplyr.fallback = "warn")` to be told when; see
#' [cuplyr-fallback]).
#'
#' @param x,y `tbl_gpu` objects to join. If `y` is not a `tbl_gpu`, set
#'   `copy = TRUE` to upload it automatically.
#' @param by Join specification -- see "Details" above and `?mutating-joins`.
#' @param copy Whether to upload a non-`tbl_gpu` `y` via `tbl_gpu()`.
#' @param ... Not used; dplyr itself requires these to be empty.
#' @param na_matches `"na"` (default, `NA` keys match each other) or
#'   `"never"` (`NA` keys never match anything).
#' @return A `tbl_gpu` with `x`'s own schema, filtered to the rows that
#'   (`semi_join()`) or don't (`anti_join()`) have a match in `y`. `x`'s
#'   `group_by()` grouping is preserved; on a `.drop = FALSE` table every group
#'   of `x` is kept, including the ones the join empties, like dplyr.
#' @name semi-anti-joins
#' @rdname semi-anti-joins
#' @export
#' @importFrom dplyr semi_join
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' orders <- tbl_gpu(data.frame(id = c(1L, 2L, 3L, 4L), item = c("pen", "ink", "pad", "cap")))
#' prices <- tbl_gpu(data.frame(item = c("pen", "ink", "pad"), price = c(1.5, 4, 2.25)))
#'
#' # orders that have a price, with no price column added
#' semi_join(orders, prices, by = "item") |> collect()
#' # orders that have no price
#' anti_join(orders, prices, by = "item") |> collect()
semi_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE, ...,
                              na_matches = "na") {
  rlang::check_dots_empty0(...)
  filtering_join("semi", x, y, by, copy, na_matches, user_env = rlang::caller_env())
}

#' `anti_join()` keeps the rows of `x` with no match in `y`; see
#' `?semi-anti-joins`.
#' @rdname semi-anti-joins
#' @export
#' @importFrom dplyr anti_join
anti_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE, ...,
                              na_matches = "na") {
  rlang::check_dots_empty0(...)
  filtering_join("anti", x, y, by, copy, na_matches, user_env = rlang::caller_env())
}

#' Cross join for `tbl_gpu`
#'
#' `cross_join()` pairs every row of `x` with every row of `y`, on the GPU,
#' as `dplyr::cross_join()` does. As in dplyr, there are no keys, so it takes
#' no `by`/`keep`/`na_matches`/`multiple`/`unmatched`/`relationship`
#' arguments. Also as in dplyr:
#' - All of `x`'s columns come first (in their original order), then all of
#'   `y`'s.
#' - Every column name the two tables share gets both suffixes: two tables
#'   that both have `id` and `val` give `id.x`, `val.x`, `id.y`, `val.y`,
#'   never a bare shared name.
#' - `x`'s grouping columns keep grouping the result, except a grouping
#'   column whose name gets a suffix (`"g"` -> `"g.x"`), which drops out.
#'   `y`'s grouping is ignored.
#' - A 0-row `x` or `y` gives a 0-row result with the merged columns.
#' - `copy = TRUE` with a plain `data.frame` `y` works like every other join.
#' - A side with rows but no columns repeats each row of the other side once
#'   per row it has, and two such tables give a table of
#'   `nrow(x) * nrow(y)` rows and no columns.
#'
#' @param x,y `tbl_gpu` objects. If `y` is not a `tbl_gpu`, set
#'   `copy = TRUE` to upload it automatically.
#' @param ... Not used; dplyr itself requires these to be empty.
#' @param copy Whether to upload a non-`tbl_gpu` `y` via `tbl_gpu()`.
#' @param suffix Length-2 character vector disambiguating every common
#'   column name (every shared name gets both suffixes, since there are no
#'   join keys to coalesce). A `suffix = c("", ...)` that still leaves two
#'   columns with the same name runs in dplyr on the CPU, as for the
#'   mutating joins.
#' @return A `tbl_gpu` with every row of `x` paired with every row of `y`
#'   (`nrow(x) * nrow(y)` rows), columns from `x` first then `y`. `x`'s
#'   `group_by()` grouping is preserved for any group column whose name
#'   survives suffixing unchanged.
#' @export
#' @importFrom dplyr cross_join
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' sizes <- tbl_gpu(data.frame(size = c("S", "M", "L")))
#' colours <- tbl_gpu(data.frame(colour = c("red", "blue")))
#'
#' # every size with every colour: 3 * 2 rows
#' cross_join(sizes, colours) |> collect()
cross_join.tbl_gpu <- function(x, y, ..., copy = FALSE, suffix = c(".x", ".y")) {
  rlang::check_dots_empty0(...)
  y <- dplyr::auto_copy(x, y, copy = copy)
  check_unique_join_inputs(x, y)
  fallback <- function(reason) {
    join_route_to_fallback("cross_join", dplyr::cross_join, x, y, list(suffix = suffix),
                           reason = reason)
  }

  if (join_names_need_cpu(x, y, "cross")) {
    return(fallback(join_names_reason(x, y, "cross")))
  }

  suffix <- validate_join_suffix(suffix)

  # (an empty spec with `keep = TRUE` suffixes every common name)
  join_spec <- join_cross_spec()
  if (join_output_would_collide(x$schema, y$schema, join_spec, suffix, TRUE)) {
    return(fallback("`suffix` would give two output columns the same name; dplyr resolves the clash."))
  }

  push_join("cross", x, y, join_spec, suffix = suffix, keep = TRUE,
           na_matches = "na")
}
