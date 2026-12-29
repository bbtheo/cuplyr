# The slice() family: slice(), slice_head(), slice_tail(), slice_min(),
# slice_max(), slice_sample(), and sample_n(), sample_frac(), head(), tail().
#
# slice_group_mode() classifies a call:
# - "none" (ungrouped): one ast_slice() node. The amount or indices go on the node
#   as given and are resolved in C++ (compute_slice_size(), ops_common.hpp), since
#   a lazy plan's row count is not known earlier.
# - "group_by" and "by": slice_grouped_native(), composed of window, mutate,
#   arrange, filter and select nodes. slice_min()/slice_max() on a key type in
#   `topk_key_types` push one `ast_slice(mode = "rank_grouped")` node instead, with
#   the same rows and order (not with the option `cuplyr.topk_path = "sort"`).
# slice_sample(), sample_n() and sample_frac() have no node: see
# slice_sample_native().
#
# dplyr's rules, for both routes (a grouped call counts rows per group):
# - `n` keeps clamp(floor(n), 0, nrow) rows, a negative `n`
#   clamp(ceiling(nrow + n), 0, nrow); `prop` is `n = prop * nrow`.
# - slice(): 0, NA and out-of-range positions are dropped; no dots is no rows.
# - slice_min()/slice_max(): the rows come in `order_by` order, missing keys (NA
#   and NaN) last in both directions unless `na_rm`. `with_ties = TRUE` cuts by
#   min_rank() and can keep more than `n` rows, `FALSE` cuts by position.
# - Groups come in ascending key order (NA last) after group_by(), and in order of
#   first appearance in the input with `by`.

# How a row verb leaves the GPU before any check: NULL to go on, else a list with
# the fallback notice's `reason` (NULL for a rowwise table).
row_verb_cpu_route <- function(x) {
  if (!is.null(.subset2(x, "col_attrs")) && col_names_move(x)) {
    return(list(reason = col_names_reason(x)))
  }
  if (isTRUE(.subset2(x, "rowwise"))) list(reason = NULL)
}

# The grouping of a call: `list(mode = "none"|"group_by"|"by", group_cols)`.
# `arg_name` ("by" or ".by") and `call` (the verb's frame) are for dplyr's error
# about `by` on a grouped table, which must reach the user.
slice_group_mode <- function(.data, by_quo, arg_name, call = rlang::caller_env()) {
  by_cols <- resolve_by(.data, by_quo, arg_name, call = call)
  if (length(by_cols) > 0) {
    return(list(mode = "by", group_cols = by_cols))
  }
  if (length(.data$groups) > 0) {
    return(list(mode = "group_by", group_cols = .data$groups))
  }
  list(mode = "none", group_cols = character())
}

# `list(amount, is_prop)` from a verb's `n`/`prop` (possibly missing; `n = 1` if
# both are), after dplyr's check_slice_n_prop() rules, with its messages raised
# from `call`. The verbs call it first, before they look at the data, so lazy and
# 0-row tables error at call time like dplyr.
resolve_slice_amount <- function(n, prop, call = rlang::caller_env()) {
  if (missing(n) && missing(prop)) {
    return(list(amount = 1, is_prop = FALSE))
  }
  if (!missing(n) && missing(prop)) {
    n <- slice_constant(n, "n", call)
    if (!rlang::is_integerish(n, n = 1) || is.na(n)) {
      slice_amount_error(list(n = n), call)
    }
    return(list(amount = as.double(n), is_prop = FALSE))
  }
  if (!missing(prop) && missing(n)) {
    prop <- slice_constant(prop, "prop", call)
    if (!is.numeric(prop) || length(prop) != 1 || is.na(prop)) {
      slice_amount_error(list(prop = prop), call)
    }
    return(list(amount = as.double(prop), is_prop = TRUE))
  }
  rlang::abort("Must supply `n` or `prop`, but not both.", call = call)
}

# Raise dplyr's own n=/prop= message from `call`. The text (which describes the
# offending value with rlang's non-exported obj_type_friendly()) is taken from
# dplyr itself: its check runs before it looks at the data, so a zero-row
# stand-in produces exactly the error the user would get.
slice_amount_error <- function(args, call) {
  cnd <- tryCatch(
    rlang::inject(dplyr::slice_head(tibble::tibble(), !!!args)),
    error = function(e) e
  )
  msg <- if (inherits(cnd, "error")) {
    conditionMessage(cnd)
  } else {
    "`n` and `prop` must be a single number."
  }
  rlang::abort(msg, call = call)
}

# dplyr's check_constant(): forcing `x` must not fail.
slice_constant <- function(x, name, call) {
  withCallingHandlers(force(x), error = function(e) {
    rlang::abort(paste0("`", name, "` must be a constant."), parent = e, call = call)
  })
}

# The `n`/`prop` the user gave, as a list for re-calling dplyr (a NULL stays
# NULL so dplyr reports it).
slice_np <- function(n, prop) {
  np <- list()
  if (!missing(n)) np["n"] <- list(n)
  if (!missing(prop)) np["prop"] <- list(prop)
  np
}

# slice()'s dots as one numeric index vector, or an error (the caller then runs
# dplyr) for a dot that is not a plain index computed without the data.
resolve_slice_dots <- function(dots, schema) {
  if (length(dots) == 0) {
    return(numeric(0))
  }

  vals <- lapply(dots, function(d) {
    # a dot can reach the data mask by name (`exists("flag")`)
    if (expr_reaches_mask(rlang::quo_get_expr(d))) {
      stop("slice() index reaches the data mask; dplyr evaluates it.", call. = FALSE)
    }
    # dplyr's mask reads a column before an environment variable of that name
    # (`slice(df, n)` with a column `n`), so a dot that reads one is dplyr's
    if (expr_has_column_ref(rlang::quo_get_expr(d), schema)) {
      stop("slice() index reads a column; dplyr evaluates it.", call. = FALSE)
    }
    # an empty mask, so `.env$n` reads the environment; what the environment
    # cannot resolve (`n()`) raises an error here
    v <- rlang::eval_tidy(d, data = list())
    # dplyr rejects a Period/Duration or integer64 index with its own error
    if (!is.numeric(v) || is_timespan_value(v) || inherits(v, "integer64")) {
      stop("slice() only supports plain numeric index expressions in the ",
           "GPU-native path.", call. = FALSE)
    }
    as.double(v)
  })

  unlist(vals, use.names = FALSE)
}

# The key of slice_min()/slice_max(): `list(order_col, extra_mutate)`. A bare
# column is used directly (`extra_mutate` NULL); any other expression the IR
# parses is a mutate() step under a temp name. NULL when dplyr has to order.
resolve_slice_order <- function(order_quo, schema) {
  ir <- ir_parse_quo(order_quo, schema)
  if (is.null(ir)) {
    fallback_dot_failed(1L)  # (with the cause the parse recorded)
    return(NULL)
  }
  if (ir_factor_rule(ir, schema) == "cpu") {
    fallback_dot_failed(1L, "a factor `order_by` needs its labels, which dplyr orders (the GPU holds codes).")
    return(NULL)
  }

  if (identical(ir$kind, "col")) {
    return(list(extra_mutate = NULL, order_col = ir$name))
  }
  # A window op is only legal after mutate()'s window planning; one in a bare
  # ast_mutate dies at lowering, so dplyr runs it
  if (ir_has_window(ir)) {
    fallback_dot_failed(1L, "a window call in `order_by` is evaluated by dplyr.")
    return(NULL)
  }

  temp_name <- unique_temp_name("..slice_order_by..", schema$names)
  step <- make_mutate_expr(temp_name, ir, schema)
  list(extra_mutate = list(step), order_col = temp_name)
}

# -----------------------------------------------------------------------------
# Grouped and `by` calls
# -----------------------------------------------------------------------------

# slice()'s index vector for the grouped path: `list(vals, negative)`, or NULL for
# dplyr. The grouped path keeps rows by `row_number() %in% vals`, a membership
# test, so it can't reorder or repeat rows: positive indices must be strictly
# increasing. Fractional or mixed-sign indices are dplyr's errors.
classify_slice_indices <- function(raw_indices) {
  vals <- raw_indices[!is.na(raw_indices) & raw_indices != 0]
  negative <- any(vals < 0)
  if (any(vals != floor(vals)) || (negative && any(vals > 0)) ||
      (!negative && any(diff(vals) <= 0))) {
    return(NULL)
  }
  list(vals = as.integer(abs(vals)), negative = negative)
}

# A grouped or `by` slice (`gm`, slice_group_mode()) from existing nodes: sort the
# rows by group (and by key for `mode = "rank"`), number them inside their group,
# keep the ones the verb wants, and drop the temp columns. `mode` is "head" or
# "tail" (with `amt`, resolve_slice_amount()), "index" (`raw_indices`) or "rank"
# (`amt`, `key` from resolve_slice_order() and the last three arguments). NULL,
# before any node is pushed, when dplyr has to run the call.
slice_grouped_native <- function(.data, gm, mode, amt = NULL, raw_indices = NULL,
                                 key = NULL, descending = FALSE, with_ties = FALSE,
                                 na_rm = FALSE) {
  is_index <- identical(mode, "index")
  is_rank <- identical(mode, "rank")
  ties <- is_rank && isTRUE(with_ties)
  if (is_index) {
    positions <- classify_slice_indices(raw_indices)
    if (is.null(positions)) {
      return(NULL)
    }
  }

  orig_names <- current_schema(.data)$names
  temp <- function(stem) unique_temp_name(paste0("..slice_", stem, ".."), orig_names)
  add_columns <- function(tbl, irs) {
    schema <- current_schema(tbl)
    steps <- lapply(names(irs), function(nm) make_mutate_expr(nm, irs[[nm]], schema))
    push_op(tbl, ast_mutate(input_node(tbl), steps))
  }
  add_windows <- function(tbl, specs, group_cols) {
    push_op(tbl, ast_window(input_node(tbl), specs, group_cols))
  }
  result <- .data

  if (is_rank) {
    if (!is.null(key$extra_mutate)) {
      result <- push_op(result, ast_mutate(input_node(result), key$extra_mutate))
    }
    key_col <- key$order_col
    schema <- current_schema(result)
    na_col <- temp("na")
    is_missing <- ir_call("is.na", list(ir_col(key_col)))
    columns <- stats::setNames(list(is_missing), na_col)
    # dplyr ranks NaN as missing, and missing rows keep their row order. cudf
    # sorts NaN and null apart, so a float key is sorted as one constant there.
    sort_col <- key_col
    if (schema$types[[match(key_col, schema$names)]] %in% c("FLOAT32", "FLOAT64")) {
      sort_col <- temp("key")
      columns[[sort_col]] <- ir_call("if_else", list(is_missing, ir_lit_from_r(0), ir_col(key_col)))
    }
    result <- add_columns(result, columns)
  }

  # The group order: the keys, or with `by` each group's first row
  group_order <- gm$group_cols
  if (identical(gm$mode, "by")) {
    rowid_col <- temp("rowid")
    group_order <- temp("first")
    result <- add_windows(result, list(
      window_spec(rowid_col, fn = "row_number", output_type = "INT32")
    ), character())
    result <- add_windows(result, list(
      window_spec(group_order, fn = "min", value_col = rowid_col, output_type = "INT32")
    ), gm$group_cols)
  }
  sort_specs <- lapply(c(group_order, if (is_rank) na_col), function(nm) {
    list(col_name = nm, descending = FALSE)
  })
  if (is_rank) {
    sort_specs <- c(sort_specs, list(list(col_name = sort_col, descending = descending)))
  }
  result <- push_op(result, ast_arrange(input_node(result), sort_specs, groups = character()))

  # The rows are sorted now, so row_number() counts in key order for "rank" too.
  # With ties the rank is min_rank(), NA for a missing key.
  size_col <- temp("gs")
  rn_col <- temp("rn")
  specs <- if (!is_index) {
    list(window_spec(size_col, fn = "n", output_type = "INT32"))
  }
  if (ties) {
    valid_col <- temp("valid")
    rank_col <- temp("mr")
    n_valid_col <- temp("nn")
    result <- add_columns(result, stats::setNames(list(
      ir_call("if_else", list(ir_col(na_col), ir_lit_from_r(0L), ir_lit_from_r(1L)))
    ), valid_col))
    specs <- c(specs, list(
      window_spec(rank_col, fn = "min_rank", value_col = key_col, order_cols = key_col,
                  order_desc = descending, output_type = "INT32"),
      window_spec(n_valid_col, fn = "sum", value_col = valid_col, output_type = "INT32")
    ))
  } else {
    specs <- c(specs, list(window_spec(rn_col, fn = "row_number", output_type = "INT32")))
  }
  result <- add_windows(result, specs, gm$group_cols)

  # The number of rows to keep, per group: compute_slice_size() (C++) as an
  # expression, without its clamp (the comparisons below don't need it)
  if (!is_index) {
    keep_col <- temp("size")
    amount <- ir_lit_from_r(as.double(amt$amount))
    if (isTRUE(amt$is_prop)) {
      amount <- ir_call("*", list(amount, ir_col(size_col)))
    }
    result <- add_columns(result, stats::setNames(list(ir_call("if_else", list(
      ir_call(">=", list(amount, ir_lit_from_r(0))),
      ir_call("floor", list(amount)),
      ir_call("+", list(ir_col(size_col), ir_call("ceil", list(amount))))
    ))), keep_col))
  }

  pred <- switch(mode,
    head = ir_call("<=", list(ir_col(rn_col), ir_col(keep_col))),
    tail = ir_call(">", list(
      ir_col(rn_col), ir_call("-", list(ir_col(size_col), ir_col(keep_col)))
    )),
    index = ir_call("%in%", list(
      ir_col(rn_col), ir_lit_from_r(positions$vals, allow_vector = TRUE)
    )),
    rank = {
      rank <- if (ties) {
        # missing keys share the rank after the last valid one
        ir_call("coalesce", list(
          ir_col(rank_col), ir_call("+", list(ir_col(n_valid_col), ir_lit_from_r(1L)))
        ))
      } else {
        ir_col(rn_col)
      }
      ir_call("<=", list(rank, ir_col(keep_col)))
    }
  )
  if (is_index && positions$negative) {
    pred <- ir_call("!", list(pred))
  }
  if (is_rank && isTRUE(na_rm)) {
    pred <- ir_call("&", list(pred, ir_call("!", list(ir_col(na_col)))))
  }

  pred <- make_predicate(pred, current_schema(result))
  result <- push_op(result, ast_filter(input_node(result), list(pred), grouped = TRUE))
  push_op(result, ast_select(input_node(result), orig_names))
}

# An ungrouped zero-column table has no cudf rows to gather (its row count is
# `$nrow`): `fn`, dplyr's verb, runs on a zero-column tibble of that height and
# only the count is carried over. Pending ops are computed first. NULL for any
# other table, which takes the usual path.
slice_zero_column <- function(.data, fn) {
  if (length(current_schema(.data)$names) > 0L || length(.data$groups) > 0L) {
    return(NULL)
  }
  if (has_pending_ops(.data)) {
    .data <- compute(.data)
  }
  n <- .data[["nrow"]]
  if (is.null(n)) {
    return(NULL)
  }
  kept <- nrow(fn(tibble::new_tibble(list(), nrow = n)))
  copy_frame_meta(
    new_tbl_gpu(ptr = .data$ptr, schema = .data$schema, groups = .data$groups,
                group_drop = .data$group_drop, exec_mode = .data$exec_mode,
                nrow = kept),
    .data
  )
}

#' Select rows by position
#'
#' Keeps rows of a GPU table by integer position, as `dplyr::slice()` does.
#' Constant positions run on the GPU, ungrouped, after `group_by()` and with
#' `.by`. With groups, only a strictly increasing positive index vector or a
#' set of negative indices runs on the GPU (an ungrouped table also takes
#' duplicated and reordered positions; see `...` below). Anything else runs
#' in dplyr on the CPU (see [cuplyr-fallback]): an index expression that
#' needs the data, e.g. one that reads a column or `n()`, or a grouped or
#' `.by` index vector with duplicated or reordered positions.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Integer row positions, e.g. `slice(df, 1:3)`. Duplicates and
#'   reordering are allowed for positive indices when `.data` is ungrouped
#'   and `.by=` isn't supplied (`slice(df, c(3, 1, 1))`); grouped or `.by`
#'   calls run on the GPU only for a strictly increasing, duplicate-free
#'   positive index vector (and on the CPU otherwise); negative
#'   indices drop those rows instead (order/duplicates never matter here,
#'   grouped or not); `0`/`NA` are silently dropped; out-of-range positions
#'   are silently dropped; positive and negative indices cannot be mixed.
#' @param .by Optional grouping columns for this call only, run on the GPU.
#'   As in dplyr, the result has the groups in the order each one first
#'   appears in `.data`, and it is ungrouped. Supplying `.by` when `.data` is
#'   already grouped (via `group_by()`) is an error, as in dplyr.
#' @param .preserve Whether to keep the groups the slice emptied. With `TRUE`,
#'   a `group_by()`-grouped result keeps the input's group keys (empty groups
#'   included) for `group_data()`, `collect()` and `summarise()`, like dplyr
#'   (see [group_by.tbl_gpu()] for what carries them on). On a `.drop = FALSE`
#'   table every group is kept whatever `.preserve` says, as in dplyr (also for
#'   `slice_head()`, `slice_tail()`, `slice_min()` and `slice_max()`).
#'
#' @details
#' ## Row order
#' As in dplyr: ungrouped, the rows come in the order of the positions. After
#' `group_by()` the result comes group by group, in ascending group-key order
#' (an `NA` key last), and each group's rows keep their order. With `.by` the
#' groups come in the order each first appears in `.data`.
#'
#' @return A `tbl_gpu` object with the selected rows.
#'
#' @export
#' @importFrom dplyr slice
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' df <- data.frame(g = c("a", "a", "b", "b", "c"), x = c(5, 3, 8, 1, 6), y = 1:5)
#' gpu_df <- tbl_gpu(df)
#' slice(gpu_df, 2, 4) |> collect()
#' # a negative position drops that row
#' slice(gpu_df, -1) |> collect()
#' # the first row of each group
#' gpu_df |> group_by(g) |> slice(1) |> collect()
slice.tbl_gpu <- function(.data, ..., .by = NULL, .preserve = FALSE) {
  # dplyr's slice.data.frame() starts with this, on the names written in the
  # call; here it covers the native route too, and the CPU route's direct
  # splice hides the names from dplyr's own (the splice rule after
  # pronoun_call_name(), R/ir.R)
  rlang::check_dots_unnamed()
  if (!is.null(route <- row_verb_cpu_route(.data))) {
    return(rowwise_cpu(.data, "slice", reason = route$reason))
  }
  dots <- rlang::enquos(...)
  check_unique_input_names(.data)
  by_quo <- rlang::enquo(.by)
  gm <- slice_group_mode(.data, by_quo, ".by", call = rlang::current_env())

  # .preserve = TRUE, or a `.drop = FALSE` table, on a group_by()-grouped table
  # fixes the input's group keys on the result (see row_slice_prepare()).
  prep <- row_slice_prepare(.data, .preserve, eligible = identical(gm$mode, "group_by"))
  .data <- prep$data

  if (identical(gm$mode, "none")) {
    zero <- slice_zero_column(.data, function(tbl) {
      dplyr::slice(tbl, !!!dots, .preserve = .preserve)
    })
    if (!is.null(zero)) return(zero)
  }

  # a call whose head resolves to a function of the user's rather than the
  # native op is dplyr's to run
  shadowed <- shadow_screen_text(dots)
  idx <- if (is.null(shadowed)) tryCatch(resolve_slice_dots(dots, .data$schema), error = function(e) NULL)
  if (!is.null(idx)) {
    result <- if (identical(gm$mode, "none")) {
      push_op(.data, ast_slice(input_node(.data), mode = "index", raw_indices = idx))
    } else {
      slice_grouped_native(.data, gm, mode = "index", raw_indices = idx)
    }
    if (!is.null(result)) return(row_slice_finish(result, prep))
  }

  result <- gpu_fallback("slice", .data, function(tbl) {
    dplyr::slice(tbl, !!!dots, .by = !!by_quo, .preserve = .preserve)
  }, reason = shadowed %||%
    "the row indices are not constants the GPU can resolve, or this slice has no native grouped form.")
  row_slice_finish(result, prep)
}

# --- Fixed group keys of a row slice ------------------------------------------
#
# dplyr's dplyr_row_slice() keeps a `group_by()`-grouped table's whole group
# structure when `preserve` is TRUE and always when `.drop = FALSE` (it trims
# the emptied groups only for `.drop = TRUE`). Every verb that ends in a row slice
# of such a table (filter(), the slice family, semi_join()/anti_join(),
# dplyr_row_slice()) calls row_slice_prepare() before the slice and
# row_slice_finish() on the result.
#
# Fixed keys are a cost (a later summarise()/count()/tally() downloads the
# observed keys and matches them, reframe()/rows_*() run on the CPU), so they
# are set only when a plain regroup of the result would differ from dplyr's
# group_data(), i.e. when a group can have been lost (row_slice_keys()).

# Is `x` eligible for fixed keys? `preserve` is dplyr's argument, `eligible` FALSE
# for a call that never keeps groups (`by`). An eligible lazy `x` is computed first
# (its keys and null counts need the data), except with `lazy_keys` (filter()) over
# a file scan: running the plan at the verb would read the file whole and give its
# warnings too early, so only the group keys are computed (plan_group_keys()).
# Returns list(data = x, keep, keys = NULL or those of a lazy `x`).
row_slice_prepare <- function(x, preserve = FALSE, eligible = TRUE, lazy_keys = FALSE) {
  keep <- eligible && (isTRUE(preserve) || isFALSE(.subset2(x, "group_drop"))) &&
    length(.subset2(x, "groups")) > 0L && !is_rowwise_gpu(x)
  keys <- NULL
  if (keep && has_pending_ops(x)) {
    if (lazy_keys && plan_has_scan(.subset2(x, "lazy_ops"))) {
      keys <- plan_group_keys(x)
    } else {
      x <- compute(x)
    }
  }
  list(data = x, keep = keep, keys = keys)
}

# `result` with the keys of row_slice_keys() fixed on it, or with its fixed
# keys dropped when none are needed (or its groups are not the input's).
row_slice_finish <- function(result, prep) {
  if (!is_tbl_gpu(result)) return(result)
  keys <- if (prep$keep && identical(result$groups, prep$data$groups)) {
    row_slice_keys(prep$keys %||% prep$data, result)
  }
  if (!is.null(keys)) {
    result$fixed_keys <- keys
  } else if (!is.null(.subset2(result, "fixed_keys"))) {
    result <- drop_fixed_keys(result)
  }
  result
}

# The group keys to fix on `result`, a row slice of `x` (computed, eligible per
# row_slice_prepare(); or the computed distinct keys of a lazy one, which have
# its groups, `.drop`, fixed keys and key nulls), or NULL when `result`'s own
# groups already match dplyr's:
# - keys `x` already has are carried (they are its groups);
# - `.drop = FALSE` with only factor keys and no NA: dplyr's groups are every
#   level combination, which group_data() rebuilds for any subset of rows;
# - an eager `result`: its observed groups are a subset of x's, so equal
#   counts mean the same set and the same group_data(); fewer means a group
#   was lost and x's keys are captured;
# - a lazy `result` cannot say, so x's keys are captured now.
row_slice_keys <- function(x, result) {
  fixed <- fixed_keys_of(x)
  if (!is.null(fixed)) {
    return(fixed)
  }
  group_names <- x$groups
  if (isFALSE(x$group_drop) &&
      all(group_names %in% names(x$schema$factor_levels)) &&
      !any(gpu_null_counts(x$ptr, group_col_index0(x)) > 0L)) {
    return(NULL)
  }
  if (!has_pending_ops(result) &&
      distinct_group_count(result) == distinct_group_count(x)) {
    return(NULL)
  }
  slice_group_keys(x)
}

# The group keys of a grouped `tbl_gpu` (the fixed ones if it has them), as a
# plain tibble in group_data() order.
slice_group_keys <- function(.data) {
  materialized <- if (has_pending_ops(.data)) compute(.data) else .data
  fixed <- fixed_keys_of(materialized)
  if (!is.null(fixed)) {
    return(fixed)
  }
  if (is_rowwise_gpu(materialized) || length(materialized$groups) == 0L) {
    return(slice_group_keys_of(compute_group_data(materialized)))
  }
  group_keys_expanded(materialized)$keys
}

# The group_data() keys of an eager, grouped, non-rowwise `tbl_gpu` with no
# fixed keys, without row indices: the observed keys (one GPU groupby, k rows
# downloaded), then compute_group_data()'s level expansion, under its test
# (`.drop` not TRUE: dplyr's compute_groups() expands for `.drop = NA` too).
# Returns list(keys = <plain tibble>, n_observed = <the number of observed
# groups, i.e. of non-empty ones>).
group_keys_expanded <- function(x) {
  keys_schema <- group_keys_schema(x)
  gd <- group_keys_frame(
    wrap_gpu_call("group_data", gpu_group_keys(x$ptr, group_col_index0(x))),
    keys_schema
  )
  n_observed <- nrow(gd)
  if (!isTRUE(x$group_drop %||% TRUE)) {
    gd$.rows <- vctrs::new_list_of(rep(list(integer()), n_observed), ptype = integer())
    gd <- expand_dropped_groups(gd, x$groups, keys_schema$factor_levels)
  }
  list(keys = slice_group_keys_of(gd), n_observed = n_observed)
}

# The key columns of a group_data() tibble, as a plain tibble.
slice_group_keys_of <- function(gd) {
  keys <- gd[setdiff(names(gd), ".rows")]
  attr(keys, ".drop") <- NULL
  keys
}

#' Select the first rows
#'
#' Keeps the first `n` (or `prop` fraction of) rows of a GPU table, as
#' `dplyr::slice_head()` does. It runs on the GPU, ungrouped, after
#' `group_by()` and with `by`. Grouped results come group by group, as in
#' dplyr: in ascending group-key order (an `NA` key last) after `group_by()`,
#' and in the order each group first appears in `.data` with `by`.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Not used; for extensibility, must be empty.
#' @param n Number of rows to keep. Negative `n` keeps all but the last
#'   `abs(n)` rows. Clamped to `[0, nrow(.data)]` (grouped: `[0,
#'   group_size]`, per group). Default `1` if neither `n` nor `prop` is
#'   supplied.
#' @param prop Proportion of rows to keep (`floor(prop * nrow(.data))`,
#'   clamped like `n`; grouped: `floor(prop * group_size)`, per group).
#'   Exactly one of `n`/`prop` may be supplied.
#' @param by Optional grouping columns for this call only, run on the GPU.
#'   As in dplyr, the result has the groups in the order each one first
#'   appears in `.data`, and it is ungrouped. Supplying `by` when `.data` is
#'   already grouped (via `group_by()`) is an error, as in dplyr.
#'
#' @return A `tbl_gpu` object with the first rows selected.
#'
#' @export
#' @importFrom dplyr slice_head
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' df <- data.frame(g = c("a", "a", "b", "b", "c"), x = c(5, 3, 8, 1, 6), y = 1:5)
#' gpu_df <- tbl_gpu(df)
#' slice_head(gpu_df, n = 2) |> collect()
#' # the first row of each group
#' gpu_df |> group_by(g) |> slice_head(n = 1) |> collect()
slice_head.tbl_gpu <- function(.data, ..., n, prop, by = NULL) {
  if (!is.null(route <- row_verb_cpu_route(.data))) {
    return(rowwise_cpu(.data, "slice_head", reason = route$reason))
  }
  dots <- rlang::enquos(...)
  by_quo <- rlang::enquo(by)
  slice_head_tail("slice_head", .data, n, prop, dots, by_quo,
                  call = rlang::current_env())
}

#' Select the last rows
#'
#' Keeps the last `n` (or `prop` fraction of) rows of a GPU table, as
#' `dplyr::slice_tail()` does. It runs on the GPU, ungrouped, after
#' `group_by()` and with `by`; see [slice_head.tbl_gpu()] for the order of
#' the groups in the result.
#'
#' @inheritParams slice_head.tbl_gpu
#'
#' @return A `tbl_gpu` object with the last rows selected.
#'
#' @export
#' @importFrom dplyr slice_tail
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' df <- data.frame(g = c("a", "a", "b", "b", "c"), x = c(5, 3, 8, 1, 6), y = 1:5)
#' gpu_df <- tbl_gpu(df)
#' slice_tail(gpu_df, n = 2) |> collect()
#' # the last row of each group
#' gpu_df |> group_by(g) |> slice_tail(n = 1) |> collect()
slice_tail.tbl_gpu <- function(.data, ..., n, prop, by = NULL) {
  if (!is.null(route <- row_verb_cpu_route(.data))) {
    return(rowwise_cpu(.data, "slice_tail", reason = route$reason))
  }
  dots <- rlang::enquos(...)
  by_quo <- rlang::enquo(by)
  slice_head_tail("slice_tail", .data, n, prop, dots, by_quo,
                  call = rlang::current_env())
}

# slice_head() and slice_tail() after their methods have captured the arguments.
# `n` and `prop` may be missing; `call` is the method's frame, for the errors.
slice_head_tail <- function(verb, .data, n, prop, dots, by_quo, call) {
  amt <- resolve_slice_amount(n, prop, call = call)
  check_unique_input_names(.data, call = call)
  gm <- slice_group_mode(.data, by_quo, "by", call = call)
  np <- slice_np(n, prop)
  prep <- row_slice_prepare(.data, eligible = identical(gm$mode, "group_by"))
  .data <- prep$data
  ungrouped <- identical(gm$mode, "none")
  mode <- if (identical(verb, "slice_head")) "head" else "tail"
  run_dplyr <- function(tbl) {
    rlang::eval_bare(rlang::call2(verb, quote(tbl), !!!dots, !!!np, by = by_quo, .ns = "dplyr"))
  }

  if (ungrouped) {
    zero <- slice_zero_column(.data, run_dplyr)
    if (!is.null(zero)) return(zero)
  }

  result <- if (length(dots) > 0L) {
    gpu_fallback(verb, .data, run_dplyr, reason = paste0(
      "this ", verb, "() has extra arguments or a grouped shape with no native GPU form."
    ))
  } else if (ungrouped) {
    push_op(.data, ast_slice(input_node(.data), mode = mode,
                             amount = amt$amount, is_prop = amt$is_prop))
  } else {
    slice_grouped_native(.data, gm, mode = mode, amt = amt)
  }
  row_slice_finish(result, prep)
}

#' Select rows with the smallest values of a variable
#'
#' Keeps the `n` (or `prop` fraction of) rows with the smallest `order_by`
#' values, as `dplyr::slice_min()` does. It runs on the GPU, ungrouped,
#' after `group_by()` and with `by`, when `order_by` is a column or an
#' expression [mutate.tbl_gpu()] runs on the GPU; any other `order_by` runs
#' in dplyr on the CPU (see [cuplyr-fallback]). Grouped results come group by
#' group, as for [slice_head.tbl_gpu()]: in ascending group-key order after
#' `group_by()`, and in the order each group first appears in `.data` with
#' `by`.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param order_by Column, or expression of columns, to rank by.
#' @param ... Not used; for extensibility, must be empty.
#' @param n,prop As for [slice_head.tbl_gpu()].
#' @param by Optional grouping columns for this call only, run on the GPU;
#'   see [slice_head.tbl_gpu()]'s `by`.
#' @param with_ties If `TRUE` (the default), ties at the cutoff are all
#'   kept (the result can have more than `n` rows); if `FALSE`, ties are
#'   broken by original row position and the result has exactly `n` rows
#'   (or fewer if `.data` is smaller).
#' @param na_rm If `FALSE` (the default), `NA` values in `order_by` sort
#'   last (for both `slice_min()` and `slice_max()`) and can appear in the
#'   result once `n`/`prop` reaches past the non-`NA` count. If `TRUE`,
#'   `NA` rows are always excluded.
#'
#' @return A `tbl_gpu` object with the selected rows, in ascending
#'   `order_by` order (grouped: ascending `order_by` order within each
#'   group's own block).
#'
#' @export
#' @importFrom dplyr slice_min
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' df <- data.frame(g = c("a", "a", "b", "b", "c"), x = c(5, 3, 8, 1, 6), y = 1:5)
#' gpu_df <- tbl_gpu(df)
#' slice_min(gpu_df, x, n = 2) |> collect()
#' # the smallest x in each group
#' gpu_df |> group_by(g) |> slice_min(x, n = 1) |> collect()
slice_min.tbl_gpu <- function(.data, order_by, ..., n, prop, by = NULL,
                               with_ties = TRUE, na_rm = FALSE) {
  if (!is.null(route <- row_verb_cpu_route(.data))) {
    return(rowwise_cpu(.data, "slice_min", reason = route$reason))
  }
  order_quo <- rlang::enquo(order_by)
  dots <- rlang::enquos(...)
  by_quo <- rlang::enquo(by)
  slice_min_max("slice_min", .data, order_quo, n, prop, dots, by_quo, with_ties, na_rm,
                call = rlang::current_env())
}

#' Select rows with the largest values of a variable
#'
#' Keeps the `n` (or `prop` fraction of) rows with the largest `order_by`
#' values, as `dplyr::slice_max()` does. It works as [slice_min.tbl_gpu()]
#' does (what runs on the GPU, `order_by`, `with_ties`, `na_rm`), except for
#' the ranking direction and the result's row order, which is descending
#' here.
#'
#' @inheritParams slice_min.tbl_gpu
#'
#' @return A `tbl_gpu` object with the selected rows, in descending
#'   `order_by` order.
#'
#' @export
#' @importFrom dplyr slice_max
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' df <- data.frame(g = c("a", "a", "b", "b", "c"), x = c(5, 3, 8, 1, 6), y = 1:5)
#' gpu_df <- tbl_gpu(df)
#' slice_max(gpu_df, x, n = 2) |> collect()
#' # the largest x in each group
#' gpu_df |> group_by(g) |> slice_max(x, n = 1) |> collect()
slice_max.tbl_gpu <- function(.data, order_by, ..., n, prop, by = NULL,
                               with_ties = TRUE, na_rm = FALSE) {
  if (!is.null(route <- row_verb_cpu_route(.data))) {
    return(rowwise_cpu(.data, "slice_max", reason = route$reason))
  }
  order_quo <- rlang::enquo(order_by)
  dots <- rlang::enquos(...)
  by_quo <- rlang::enquo(by)
  slice_min_max("slice_max", .data, order_quo, n, prop, dots, by_quo, with_ties, na_rm,
                call = rlang::current_env())
}

# slice_min() and slice_max() after their methods have captured the arguments (see
# slice_head_tail()).
slice_min_max <- function(verb, .data, order_quo, n, prop, dots, by_quo, with_ties, na_rm, call) {
  amt <- resolve_slice_amount(n, prop, call = call)
  check_unique_input_names(.data, call = call)
  gm <- slice_group_mode(.data, by_quo, "by", call = call)
  np <- slice_np(n, prop)
  prep <- row_slice_prepare(.data, eligible = identical(gm$mode, "group_by"))
  .data <- prep$data
  # (collects the reason the `order_by` parse gives for a CPU fallback)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)

  # dplyr runs an `order_by` whose call head is a function of the user's (a local
  # `abs()`), and one with na.rm in min()/max() next to a column-free call not
  # known to be pure: its parse may be given up after that call was folded
  shadowed <- shadow_screen_text(list(order_quo)) %||%
    narm_screen(list(order_quo), current_schema(.data),
                grouped = !identical(gm$mode, "none"))
  if (length(dots) == 0 && is.null(shadowed)) {
    result <- slice_rank(.data, gm, order_quo, amt, descending = identical(verb, "slice_max"),
                         with_ties = with_ties, na_rm = na_rm)
    if (!is.null(result)) return(row_slice_finish(result, prep))
  }

  result <- gpu_fallback(verb, .data, function(tbl) {
    # (`!!order_quo` stays in the call for the verb's own capture: an inlined
    # quosure would have its raw `.data[[k]]` read in this frame, see the splice
    # rule after pronoun_call_name(), R/ir.R)
    rlang::eval_bare(rlang::call2(
      verb, quote(tbl), order_by = quote(!!order_quo), !!!dots, !!!np, by = by_quo,
      with_ties = quote(with_ties), na_rm = quote(na_rm), .ns = "dplyr"
    ))
  }, reason = shadowed %||% fallback_failed_reason(
    list(order_quo),
    "the order_by expression, its type or the grouping has no native GPU slice_min()/slice_max() form."
  ))
  row_slice_finish(result, prep)
}

# The native slice_min()/slice_max(): one ast_slice() node, or
# slice_grouped_native() for a grouped call whose key type (or the option
# `cuplyr.topk_path = "sort"`) rules the "rank_grouped" kernel out. NULL when
# dplyr has to order (resolve_slice_order()).
slice_rank <- function(.data, gm, order_quo, amt, descending, with_ties, na_rm) {
  key <- tryCatch(resolve_slice_order(order_quo, current_schema(.data)), error = function(e) NULL)
  if (is.null(key)) {
    return(NULL)
  }
  grouped <- !identical(gm$mode, "none")
  input <- input_node(.data)
  if (!is.null(key$extra_mutate)) {
    input <- ast_mutate(input, key$extra_mutate)
  }
  if (grouped) {
    in_schema <- infer_schema_memo(input)
    key_type <- in_schema$types[[match(key$order_col, in_schema$names)]]
    if (identical(cuplyr_opt("topk_path"), "sort") || !(key_type %in% topk_key_types)) {
      return(slice_grouped_native(.data, gm, mode = "rank", amt = amt, key = key,
                                  descending = descending, with_ties = with_ties, na_rm = na_rm))
    }
  }
  push_op(.data, ast_slice(input, mode = if (grouped) "rank_grouped" else "rank",
                           order_col = key$order_col,
                           order_is_temp = !is.null(key$extra_mutate),
                           descending = descending,
                           amount = amt$amount, is_prop = amt$is_prop,
                           with_ties = with_ties, na_rm = na_rm,
                           group_cols = if (grouped) gm$group_cols,
                           by_first = identical(gm$mode, "by")))
}

#' First rows of a GPU table
#'
#' `utils::head()` method for `tbl_gpu`. Keeps the same rows as
#' `utils::head.data.frame()`: implemented as `slice_head(n = floor(n))` on the
#' ungrouped table (see [slice_head.tbl_gpu()]), with the grouping put back
#' on the result.
#'
#' @param x A `tbl_gpu` object.
#' @param n Number of rows to keep (default `6`, matching `utils::head()`).
#'   Negative `n` keeps all but the last `abs(n)` rows. A fractional `n` is
#'   rounded down, as in base. Groups are ignored: the rows are the first `n`
#'   of the whole table, and the result keeps the grouping of `x`.
#' @param ... Not used.
#'
#' @return A `tbl_gpu` object with the first `n` rows.
#'
#' @export
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_cars <- tbl_gpu(data.frame(mpg = c(21, 22.8, 21.4, 18.7, 18.1), cyl = c(6, 4, 6, 8, 6)))
#' head(gpu_cars, 2) |> collect()
#' # a negative n drops rows from the end
#' head(gpu_cars, -3) |> collect()
head.tbl_gpu <- function(x, n = 6L, ...) {
  # base keeps floor(min(n, nrow)) rows for n >= 0 and floor(max(nrow + n, 0))
  # for n < 0, i.e. min(floor(n), nrow) and max(nrow + floor(n), 0): exactly
  # slice_head(n = floor(n)), including +-Inf and floor(-0.5) = -1
  head_tail_ungrouped(x, floor(n), slice_head.tbl_gpu)
}

#' Last rows of a GPU table
#'
#' `utils::tail()` method for `tbl_gpu`. Keeps the same rows as
#' `utils::tail.data.frame()`: implemented as `slice_tail(n = ceiling(n))` on
#' the ungrouped table (see [slice_tail.tbl_gpu()]), with the grouping put
#' back on the result.
#'
#' @param x A `tbl_gpu` object.
#' @param n Number of rows to keep (default `6`, matching `utils::tail()`).
#'   Negative `n` keeps all but the first `abs(n)` rows. A fractional `n` is
#'   rounded up, as in base, so `-1 < n < 0` keeps every row. Groups are
#'   ignored: the rows are the last `n` of the whole table, and the result
#'   keeps the grouping of `x`.
#' @param ... Not used.
#'
#' @return A `tbl_gpu` object with the last `n` rows.
#'
#' @export
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_cars <- tbl_gpu(data.frame(mpg = c(21, 22.8, 21.4, 18.7, 18.1), cyl = c(6, 4, 6, 8, 6)))
#' tail(gpu_cars, 2) |> collect()
#' # a negative n drops rows from the start
#' tail(gpu_cars, -3) |> collect()
tail.tbl_gpu <- function(x, n = 6L, ...) {
  # base keeps length.out = min(n, nrow) rows for n >= 0 and max(nrow + n, 0)
  # for n < 0, and seq.int() rounds length.out up: min(ceiling(n), nrow) and
  # max(nrow + ceiling(n), 0). That is slice_tail(n = ceiling(n)), except that
  # for -1 < n < 0 ceiling(n) is -0 ("drop no rows"), which slice_tail() reads
  # as n = 0; keeping every row is n = Inf there. (n = -0 itself is not < 0,
  # and keeps 0 rows in base too.)
  m <- ceiling(n)
  if (isTRUE(n < 0 && m == 0)) m <- Inf
  head_tail_ungrouped(x, m, slice_tail.tbl_gpu)
}

# head.data.frame()/tail.data.frame() select rows with `[`, which ignores the
# grouping and then regroups the result (`[.grouped_df`): same groups and
# `.drop`, keys recomputed from the rows kept, so slice(.preserve = TRUE)'s
# fixed keys are not carried over. Slice the ungrouped table, then put the
# grouping back as metadata.
#
# slice_head()/slice_tail() refuse duplicated names as dplyr's do, but `[`
# (and so head()/tail()) accepts them: such a table gets the row-only slice
# node directly (it has no groups, group_by() refuses it too).
head_tail_ungrouped <- function(x, n, slicer) {
  if (is_rowwise_gpu(x)) {
    # `[.rowwise_df`: the first/last rows of the table, still rowwise
    return(rowwise_column_order(rowwise_mark(head_tail_ungrouped(ungrouped(x), n, slicer), x$groups)))
  }
  groups <- x$groups
  if (length(groups) == 0L && anyDuplicated(current_schema(x)$names) > 0L) {
    amt <- resolve_slice_amount(n = n)
    mode <- if (identical(slicer, slice_head.tbl_gpu)) "head" else "tail"
    return(push_op(x, ast_slice(input_node(x), mode = mode,
                                amount = amt$amount, is_prop = FALSE)))
  }
  if (length(groups) == 0L) {
    return(slicer(x, n = n))
  }
  drop <- group_by_drop_default(x)
  out <- slicer(group_by.tbl_gpu(x), n = n)
  # head()/tail() go through `[.grouped_df`, which keeps the attributes
  copy_frame_meta(new_tbl_gpu(
    ptr = out$ptr,
    schema = out$schema,
    lazy_ops = out$lazy_ops,
    groups = groups,
    group_drop = drop,
    exec_mode = out$exec_mode,
    nrow = out[["nrow"]],
    unspecified = out[["unspecified"]],
    col_attrs = out[["col_attrs"]]
  ), x, bare = FALSE)
}

# -----------------------------------------------------------------------------
# slice_sample(), sample_n(), sample_frac()
# -----------------------------------------------------------------------------

# dplyr's get_slice_size(allow_outsize = replace) for a table or group of `n` rows:
# with `replace` a non-negative amount is not clamped to `n`, a negative one is.
compute_slice_sample_size <- function(amount, is_prop, n, replace) {
  raw <- if (isTRUE(is_prop)) amount * n else amount

  if (amount >= 0) {
    if (isTRUE(replace)) {
      floor(raw)
    } else {
      max(0, min(floor(raw), n))
    }
  } else {
    max(0, min(ceiling(n + raw), n))
  }
}

# slice_sample() without weights: the row numbers are drawn in R by the
# sample.int() calls dplyr makes, in its order, so the RNG stream and the sample
# are dplyr's; the GPU only gathers them. Pending ops are computed first (the draw
# needs the row counts) and the result is eager. dplyr draws nothing for a size of
# 0. `fallback(tbl, reason)` runs dplyr's slice_sample() on the CPU: for an empty
# group with `replace = TRUE`, sample.int() fails and dplyr raises that after
# drawing the groups before it.
slice_sample_native <- function(.data, gm, amount, is_prop, replace, fallback) {
  materialized <- if (has_pending_ops(.data)) compute(.data) else .data
  groups <- slice_sample_groups(materialized, gm)
  if (any(lengths(groups$rows) == 0L) &&
      compute_slice_sample_size(amount, is_prop, 0L, replace) > 0) {
    return(fallback(materialized, "an empty group still asks for rows with replace = TRUE; sample.int() fails and dplyr reports it."))
  }
  slice_sample_gather(materialized, gm, groups, function(gsize) {
    size <- compute_slice_sample_size(amount, is_prop, gsize, replace)
    if (size == 0L) integer(0) else sample.int(gsize, size, replace = replace)
  })
}

# The groups of `materialized` as `list(rows =, keys =)`: `rows` holds the row
# indices of each group in the order dplyr draws and concatenates them (key order
# after group_by(), first appearance with `by`), an ungrouped table being one group
# of every row; `keys` is the group keys in that order (NULL unless grouped).
# A group_by()-grouped table takes both from compute_group_data(), so the
# empty groups that `.drop = FALSE` and filter()/slice() `.preserve = TRUE`
# keep are listed too: dplyr draws (or fails to draw) from them as well.
slice_sample_groups <- function(materialized, gm) {
  schema <- materialized$schema
  if (identical(gm$mode, "none")) {
    return(list(rows = list(seq_len(gpu_dim_live(materialized$ptr)[1])), keys = NULL))
  }
  if (identical(gm$mode, "group_by")) {
    gd <- compute_group_data(materialized)
    return(list(rows = as.list(gd$.rows), keys = slice_group_keys_of(gd)))
  }
  group_cols <- gm$group_cols

  # only the group columns are downloaded
  key_col_idx <- match(group_cols, schema$names) - 1L
  key_ptr <- wrap_gpu_call("slice_sample", gpu_select(materialized$ptr, key_col_idx))
  key_schema <- list(names = group_cols, types = schema$types[key_col_idx + 1L])
  key_schema$factor_levels <- schema$factor_levels[intersect(group_cols, names(schema$factor_levels))]
  key_tbl <- collect_frame(new_tbl_gpu(ptr = key_ptr, schema = key_schema))
  list(rows = vctrs::vec_group_loc(key_tbl)$loc, keys = NULL)
}

# Draw each group's rows with `draw(group_size)` (the local indices dplyr's
# sample.int() call for that group returns), in group order, and gather them
# on the GPU. The grouping of `materialized` stays on the result, as dplyr's
# slice() leaves it: a `.drop = FALSE` table keeps every group, so when a
# group ends up empty its keys are fixed on the result (see fixed_keys_of());
# a `.drop = TRUE` table loses its empty groups.
slice_sample_gather <- function(materialized, gm, groups, draw) {
  rows_list <- groups$rows
  idx <- vector("list", length(rows_list))
  for (k in seq_along(rows_list)) {
    rows <- rows_list[[k]]
    idx[[k]] <- rows[draw(length(rows))]
  }
  emptied <- any(lengths(idx) == 0L)
  idx <- as.integer(unlist(idx))

  out_groups <- if (identical(gm$mode, "group_by")) gm$group_cols else character()
  group_drop <- if (length(out_groups) > 0L) materialized$group_drop %||% TRUE else TRUE
  # Only the gather is wrapped (and so retried on an OOM): the rows above are
  # drawn once, a second draw would move the RNG and change the sample.
  new_ptr <- wrap_gpu_call("slice_sample", gpu_slice_indices(materialized$ptr, as.double(idx)))
  carry_frame_meta(
    new_tbl_gpu(ptr = new_ptr, schema = materialized$schema, groups = out_groups,
                group_drop = group_drop,
                fixed_keys = if (emptied && isFALSE(group_drop)) groups$keys,
                col_attrs = col_attrs_without_names(materialized[["col_attrs"]])),
    materialized
  )
}

# sample_n() and sample_frac() draw per group, in the same group and output order
# as slice_sample(): `sample.int(n(), size, replace = replace)`, with
# `size = round(n() * size)` for sample_frac(). dplyr runs a call with a `weight`,
# a `size` that is not constant, or a group that makes it raise (from inside
# slice(), after drawing earlier groups).

# The size of sample_n()/sample_frac() when it is a non-negative constant that
# evaluating leaves the RNG untouched, else NULL.
sample_const_size <- function(size_quo, schema) {
  size <- top_n_const(size_quo, rlang::quo_get_env(size_quo), schema)
  if (is.null(size) || size < 0) NULL else size
}

# Shared body of sample_n.tbl_gpu() and sample_frac.tbl_gpu() (`frac`).
# `fallback(tbl)` runs dplyr's verb on the CPU.
sample_rows_impl <- function(tbl, size_quo, replace, weight_quo, env, frac, fallback) {
  verb <- if (frac) "sample_frac" else "sample_n"
  cpu <- function(x, reason) gpu_fallback(verb, x, fallback, reason = reason)
  was_lazy <- identical(tbl$exec_mode, "lazy")

  if (!rlang::quo_is_null(weight_quo) || !(isTRUE(replace) || isFALSE(replace)) ||
      length(current_schema(tbl)$names) == 0L) {
    return(cpu(tbl, "weights, a non-logical `replace` or a table with no columns are sampled by dplyr."))
  }
  size <- sample_const_size(size_quo, current_schema(tbl))
  if (is.null(size)) return(cpu(tbl, "the sample size is not a constant the GPU can resolve without side effects."))

  materialized <- if (has_pending_ops(tbl)) compute(tbl) else tbl
  gm <- list(mode = if (length(materialized$groups) > 0L) "group_by" else "none",
             group_cols = materialized$groups)
  groups <- slice_sample_groups(materialized, gm)
  gsizes <- lengths(groups$rows)
  ok <- if (frac) {
    size <= 1 || replace
  } else {
    # sample.int() cannot draw from an empty group with replacement
    all(size <= gsizes | replace) && !(replace && size > 0 && any(gsizes == 0L))
  }
  if (!ok) {
    res <- cpu(materialized, "the sample is larger than a group without replacement, or draws from an empty group; dplyr handles it.")
    return(if (was_lazy && is_tbl_gpu(res)) as_lazy(res) else res)
  }

  if (!is.null(env)) {
    rlang::inform(if (frac) {
      "`.env` is deprecated and no longer has any effect"
    } else {
      "`sample_n()` argument `.env` is deprecated and no longer has any effect."
    })
  }
  result <- slice_sample_gather(materialized, gm, groups, function(gsize) {
    n_draw <- if (frac) round(gsize * size) else size
    sample.int(gsize, n_draw, replace = replace)
  })
  if (was_lazy) as_lazy(result) else result
}

#' Sample rows by number or fraction
#'
#' `sample_n()` and `sample_frac()` (superseded by [slice_sample()] in dplyr)
#' on a GPU table. Without `weight` they draw row indices on the CPU with the
#' exact `sample.int()` calls dplyr makes, so the same `set.seed()` gives the
#' same rows, and gather them on the GPU like [slice_sample.tbl_gpu()]. A
#' `weight`, a `size` that reads the data (a column, `n()`) or draws random
#' numbers, and any call dplyr would raise an error for (e.g. a `size` larger
#' than a group without `replace`) run in dplyr on the CPU (see [cuplyr-fallback]),
#' where dplyr raises the error and consumes the RNG itself.
#'
#' @param tbl A `tbl_gpu` object.
#' @param size Number of rows (`sample_n()`) or fraction of rows
#'   (`sample_frac()`) to sample, per group.
#' @param replace Whether to sample with replacement.
#' @param weight Sampling weights; always run on the CPU.
#' @param .env Deprecated, as in dplyr.
#' @param ... Passed on to dplyr when the call runs on the CPU.
#' @return A `tbl_gpu` object with the sampled rows, grouped like `tbl`.
#' @name sample_n.tbl_gpu
#' @export
#' @importFrom dplyr sample_n
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_df <- tbl_gpu(data.frame(x = 1:10))
#' set.seed(1)
#' sample_n(gpu_df, 3) |> collect()
#' sample_frac(gpu_df, 0.2) |> collect()
sample_n.tbl_gpu <- function(tbl, size, replace = FALSE, weight = NULL,
                              .env = NULL, ...) {
  if (!is.null(route <- row_verb_cpu_route(tbl))) {
    return(rowwise_cpu(tbl, "sample_n", reason = route$reason))
  }
  size_quo <- rlang::enquo(size)
  weight_quo <- rlang::enquo(weight)
  sample_rows_impl(tbl, size_quo, replace, weight_quo, .env, frac = FALSE, function(t) {
    dplyr::sample_n(t, !!size_quo, replace = replace, weight = !!weight_quo, .env = .env, ...)
  })
}

#' @rdname sample_n.tbl_gpu
#' @export
#' @importFrom dplyr sample_frac
sample_frac.tbl_gpu <- function(tbl, size = 1, replace = FALSE, weight = NULL,
                                 .env = NULL, ...) {
  if (!is.null(route <- row_verb_cpu_route(tbl))) {
    return(rowwise_cpu(tbl, "sample_frac", reason = route$reason))
  }
  size_quo <- rlang::enquo(size)
  weight_quo <- rlang::enquo(weight)
  sample_rows_impl(tbl, size_quo, replace, weight_quo, .env, frac = TRUE, function(t) {
    dplyr::sample_frac(t, !!size_quo, replace = replace, weight = !!weight_quo, .env = .env, ...)
  })
}

#' Sample rows
#'
#' Keeps a random sample of rows of a GPU table, as `dplyr::slice_sample()`
#' does. The row numbers are drawn in R with the same `sample.int()` calls
#' dplyr makes, so the same `set.seed()` gives the same rows as dplyr; the
#' rows are then gathered on the GPU. This works ungrouped, after
#' `group_by()` and with `by`. A lazy table's pending steps run first, since
#' the draw needs the row count. `weight_by` runs in dplyr on the CPU (see
#' [cuplyr-fallback]), since the weights are values of the data.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Not used; for extensibility, must be empty.
#' @param n Number of rows to sample. Default `1` if neither `n` nor
#'   `prop` is supplied. Negative values are clamped like
#'   [slice_head.tbl_gpu()]'s `n`. With `replace = TRUE`, a non-negative
#'   `n`/`prop` is not clamped to the table's (or group's) row count:
#'   oversampling with replacement is allowed and gives a larger result;
#'   without `replace`, oversampling silently clamps (no error).
#' @param prop Proportion of rows to sample (`n = prop * nrow(.data)`,
#'   subject to the same clamp rule as `n`).
#' @param by Optional grouping columns for this call only, run on the GPU.
#'   As in dplyr, the groups are drawn (and appear in the result) in the
#'   order each one first appears in `.data`, and the result is ungrouped.
#'   Supplying `by` when `.data` is already grouped (via `group_by()`) is an
#'   error, as in dplyr.
#' @param weight_by Sampling weights. A call with `weight_by` runs in dplyr
#'   on the CPU.
#' @param replace Whether to sample with replacement.
#'
#' @return A `tbl_gpu` object with the sampled rows.
#'
#' @export
#' @importFrom dplyr slice_sample
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_df <- tbl_gpu(data.frame(x = 1:10))
#' set.seed(1)
#' slice_sample(gpu_df, n = 3) |> collect()
#' slice_sample(gpu_df, prop = 0.2) |> collect()
slice_sample.tbl_gpu <- function(.data, ..., n, prop, by = NULL,
                                  weight_by = NULL, replace = FALSE) {
  if (!is.null(route <- row_verb_cpu_route(.data))) {
    return(rowwise_cpu(.data, "slice_sample", reason = route$reason))
  }
  dots <- rlang::enquos(...)
  by_quo <- rlang::enquo(by)
  weight_quo <- rlang::enquo(weight_by)
  amt <- resolve_slice_amount(n, prop, call = rlang::current_env())
  check_unique_input_names(.data)
  np <- slice_np(n, prop)
  gm <- slice_group_mode(.data, by_quo, "by", call = rlang::current_env())

  # Zero columns: the sample is only a row count, drawn by dplyr itself on a
  # stand-in of that height (same RNG use, see slice_zero_column()).
  if (identical(gm$mode, "none")) {
    zero <- slice_zero_column(.data, function(tbl) {
      # (`!!quote(!!weight_quo)`: as `order_by` in slice_min_max())
      rlang::inject(dplyr::slice_sample(tbl, !!!dots, !!!np, weight_by = !!quote(!!weight_quo),
                                         replace = replace))
    })
    if (!is.null(zero)) return(zero)
  }

  cpu <- function(x, reason) {
    gpu_fallback("slice_sample", x, function(tbl) {
      rlang::inject(dplyr::slice_sample(tbl, !!!dots, !!!np, by = !!by_quo,
                                         weight_by = !!quote(!!weight_quo), replace = replace))
    }, reason = reason)
  }

  if (length(dots) == 0 && rlang::quo_is_null(weight_quo)) {
    was_lazy <- identical(.data$exec_mode, "lazy")
    result <- slice_sample_native(.data, gm, amt$amount, amt$is_prop, replace, cpu)
    if (was_lazy && is_tbl_gpu(result)) result <- as_lazy(result)
    return(result)
  }

  cpu(.data, if (!rlang::quo_is_null(weight_quo)) {
    "`weight_by` samples with probabilities that need the column values on the host."
  } else {
    "slice_sample() with extra arguments is evaluated by dplyr."
  })
}
