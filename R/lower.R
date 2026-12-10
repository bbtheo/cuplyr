# AST Lowering - Convert AST to GPU Operations
#
# This module translates the optimized AST into actual GPU operations
# by calling the C++ functions in the cuplyr package.

#' Lower and execute an AST against a GPU table
#'
#' @param ast Optimized AST root node
#' @param source_ptr External pointer to source GPU table
#' @return External pointer to result GPU table
#' @keywords internal
lower_and_execute <- function(ast, source_ptr) {
  if (is.null(ast)) {
    return(source_ptr)
  }

  switch(.subset2(ast, "type"),
    "source" = if (!is.null(id <- .subset2(ast, "shared"))) {
      lower_shared(id)
    } else if (!is.null(.subset2(ast, "source_ptr"))) {
      .subset2(ast, "source_ptr")
    } else if (!is.null(scan <- .subset2(ast, "scan"))) {
      lower_scan(scan, .subset2(ast, "schema"))
    } else {
      source_ptr
    },
    "select" = lower_select(ast, source_ptr),
    "filter" = lower_filter(ast, source_ptr),
    "mutate" = lower_mutate(ast, source_ptr),
    "arrange" = lower_arrange(ast, source_ptr),
    "summarise" = lower_summarise(ast, source_ptr),
    "join" = lower_join(ast, source_ptr),
    "distinct" = lower_distinct(ast, source_ptr),
    "slice" = lower_slice(ast, source_ptr),
    "rename" = lower_rename(ast, source_ptr),
    "window" = lower_window(ast, source_ptr),
    "reframe" = lower_reframe(ast, source_ptr),
    "barrier" = lower_and_execute(.subset2(ast, "input"), source_ptr),
    stop("Unknown AST node type: ", .subset2(ast, "type"), call. = FALSE)
  )
}

#' Lower select node
#' @keywords internal
lower_select <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(.subset2(ast, "input"), source_ptr)
  input_schema <- infer_schema_memo(.subset2(ast, "input"))
  indices <- (.subset2(ast, "positions") %||% match(.subset2(ast, "columns"), input_schema$names)) - 1L
  gpu_select(input_ptr, indices)
}

#' Lower filter node
#'
#' Every predicate in the node is a `cuplyr_ir` node (see `R/ir.R`,
#' `R/ast.R::make_predicate()`). All of them are folded together with `&`
#' into a single expression -- one filter node is always exactly one fused
#' GPU kernel, regardless of how many predicates it holds, so there is no
#' separate "fused vs sequential" branch to check.
#' @keywords internal
lower_filter <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(.subset2(ast, "input"), source_ptr)
  input_schema <- infer_schema_memo(.subset2(ast, "input"))

  if (length(.subset2(ast, "predicates")) == 0) {
    return(input_ptr)
  }

  combined_ir <- .subset2(ast, "predicates")[[1]]$ir
  for (pred in .subset2(ast, "predicates")[-1]) {
    combined_ir <- ir_call("&", list(combined_ir, pred$ir))
  }

  bound_ir <- ir_bind(combined_ir, input_schema)
  warn_int_overflow(gpu_filter_expr(input_ptr, bound_ir), in_filter = TRUE)
}

# F42: R's integer +, -, * give NA with this warning when the result leaves
# +-.Machine$integer.max. The C++ evaluator nulls those rows and flags the
# result pointer ("int_overflow"); the warning is signalled here, once per
# verb call (lowering runs at the verb when eager, at collect() when lazy).
# Never from C++: options(warn = 2) would longjmp past destructors.
# @keywords internal
warn_int_overflow <- function(ptr, in_filter = FALSE) {
  if (isTRUE(attr(ptr, "int_overflow"))) {
    warning("NAs produced by integer overflow", call. = FALSE)
  }
  # as.POSIXct() of a Date beyond what int64 microseconds hold: NA, as the
  # upload of such a value gives
  if (isTRUE(attr(ptr, "ts_out_of_range"))) {
    rlang::warn(
      paste0("A GPU POSIXct holds int64 microseconds: as.POSIXct() of a Date beyond ",
             "+-106751991 days was replaced with NA."),
      class = c("cuplyr_warning_timestamp_out_of_range", "cuplyr_warning_timestamp_unrepresentable")
    )
  }
  check_rowwise_flags(attr(ptr, "rw_flags"), in_filter)
  ptr
}

# F49: the flags the rowwise horizontal aggregates (rw_agg_*, R/rowwise.R) leave
# on a result pointer, bit by bit (see src/expr_eval.hpp): 1 an integer sum()
# left the integer range (base R returns a double there; a static INT32 schema
# can't, so a lazy table runs such a verb as an eager one, F80, and this flag
# only reaches a plan built some other way, where it fails loudly like F42's
# window sums); 2 an integer min()/max()
# with na.rm = TRUE had an all-NA row (a double +-Inf in base R; only the eager
# path builds that INT32 form, after checking it away first); 4/8 a double
# min()/max() of an all-NA row (or of zero rows) gave +-Inf, with base R's
# warning; 16/32 an integer min()/max() ran on zero rows (dplyr evaluates it
# once on the empty group: +-Inf, a double). The eager path sends a zero-row
# min()/max() to dplyr first, so 16/32 only reach a lazy plan: a column's type
# can't change there, but a filter predicate's can (only base R's warning
# remains, `in_filter`).
# @keywords internal
check_rowwise_flags <- function(flags, in_filter = FALSE) {
  if (is.null(flags)) {
    return(invisible())
  }
  if (bitwAnd(flags, 1L) != 0L) {
    abort_sum_overflow()
  }
  if (bitwAnd(flags, 2L) != 0L) {
    rlang::abort("An integer `min()`/`max()` of an all-NA row is a double.",
                 class = "cuplyr_error_rowwise_retype")
  }
  if (bitwAnd(flags, 48L) != 0L) {
    if (!in_filter) {
      rlang::abort(c("An integer `min()`/`max()` of a zero-row table is a double.",
                     i = "dplyr evaluates it once on the empty group, but a lazy plan has a fixed schema."),
                   class = "cuplyr_error_rowwise_retype")
    }
    flags <- bitwOr(flags, bitwShiftR(bitwAnd(flags, 48L), 2L))
  }
  if (bitwAnd(flags, 4L) != 0L) {
    warning("no non-missing arguments to min; returning Inf", call. = FALSE)
  }
  if (bitwAnd(flags, 8L) != 0L) {
    warning("no non-missing arguments to max; returning -Inf", call. = FALSE)
  }
  invisible()
}

#' Lower mutate node
#'
#' Each expression's IR is bound (`ir_bind()`) against a running
#' index map that mirrors `gpu_mutate_expr()`'s contract (`src/ops_expr.cpp`):
#' expression `i`'s top-level result always lands at ctx index `n_input + i`,
#' so a `col` node referencing an *earlier* expression's output (however many
#' `mutate()` calls it originally came from -- `fuse_mutates()` may have
#' merged several `ast_mutate` nodes into this one) must bind to that
#' *appended* index, never the original input column's position.
#'
#' `index_names`/`index_types` track this: they start as the input schema,
#' and after each expression, any stale (superseded) occurrence of its
#' output name is blanked to `NA` -- so a subsequent `match()` can't find the
#' old position -- before the name is appended at the new slot. This keeps
#' `match(name, index_names)` always returning the single live occurrence,
#' whose 0-based position is exactly the ctx index `gpu_mutate_expr()` will
#' place that expression's result at.
#' @keywords internal
lower_mutate <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(.subset2(ast, "input"), source_ptr)
  input_schema <- infer_schema_memo(.subset2(ast, "input"))
  expressions <- .subset2(ast, "expressions")

  # Vector literals (`y = 1:5`): upload each as a temp column appended to the
  # input, make the expression a copy of it, and drop the temps afterwards.
  n_expr <- length(expressions)
  is_vec <- logical(n_expr)
  is_copy <- logical(n_expr)
  out_names <- character(n_expr)
  out_types <- character(n_expr)
  for (i in seq_len(n_expr)) {
    expr <- .subset2(expressions, i)
    kind <- .subset2(.subset2(expr, "ir"), "kind")
    is_vec[[i]] <- identical(kind, "vec")
    # (a vector literal is replaced by a copy of its temp column below)
    is_copy[[i]] <- identical(kind, "col") || identical(kind, "vec")
    out_names[[i]] <- .subset2(expr, "output_col")
    out_types[[i]] <- .subset2(expr, "output_type")
  }
  vec_idx <- which(is_vec)
  n_input_cols <- length(input_schema$names)
  if (length(vec_idx) > 0) {
    n_rows <- gpu_dim(input_ptr)[[1L]]
    # (a name the input or an output already has would bind in the temp's place)
    tmp_names <- character(length(vec_idx))
    for (k in seq_along(vec_idx)) {
      tmp_names[[k]] <- unique_temp_name(paste0("..vec", k, ".."),
                                         c(input_schema$names, out_names, tmp_names[seq_len(k - 1L)]))
    }
    tmp_cols <- list()
    all_warned <- TRUE
    for (k in seq_along(vec_idx)) {
      vec <- expressions[[vec_idx[k]]]$ir
      if (length(vec$value) != n_rows) {
        mutate_vector_size_error(n_rows, vec)
      }
      # a Date/POSIXct vector nobody warned for keeps the upload's warning (one
      # whose loss wasn't recorded may be lossy)
      unwarned <- if (is.null(vec$loss)) {
        inherits(vec$value, c("Date", "POSIXct"))
      } else {
        vec$loss$lossy && !isTRUE(vec$warned)
      }
      if (unwarned) {
        all_warned <- FALSE
      }
      tmp_cols[[tmp_names[k]]] <- vec$value
      expressions[[vec_idx[k]]]$ir <- ir_col(tmp_names[k])
    }
    # The upload's names only matter for its warnings; the pointer and types are
    # positional.
    names(tmp_cols) <- out_names[vec_idx]
    upload_tbl <- tibble::as_tibble(tmp_cols, .name_repair = "minimal")
    # mutate()/transmute() warned for a lossy Date/POSIXct vector when the call
    # was made (the IR is marked `warned`): muting the upload's warning keeps a
    # lazy plan from repeating it at every run. Nothing is muted when any such
    # vector wasn't warned for, so its warning isn't lost.
    upload <- if (all_warned) {
      withCallingHandlers(
        tbl_gpu(upload_tbl, lazy = FALSE),
        cuplyr_warning_timestamp_unrepresentable = function(w) invokeRestart("muffleWarning"),
        cuplyr_warning_fractional_date = function(w) invokeRestart("muffleWarning")
      )
    } else {
      tbl_gpu(upload_tbl, lazy = FALSE)
    }
    input_ptr <- gpu_bind_cols_impl(list(input_ptr, upload$ptr))
    input_schema$names <- c(input_schema$names, tmp_names)
    input_schema$types <- c(input_schema$types, upload$schema$types)
  }

  index_names <- input_schema$names
  index_types <- input_schema$types
  bound_exprs <- vector("list", length(expressions))

  # (#75) many dots: a name -> index environment (the latest slot of a name
  # wins, as the NA-ing of a replaced name below does) instead of vectors
  # scanned and grown per dot
  pos <- NULL
  if (n_expr >= MUTATE_HASH_MIN && names_hashable(index_names) &&
        names_hashable(vapply(expressions, function(e) e$output_col, ""))) {
    pos <- pos_env_new(index_names, extra = n_expr)
  }
  n_slots <- length(index_names)

  for (i in seq_along(expressions)) {
    expr <- expressions[[i]]

    if (is.null(pos)) {
      lookup_schema <- list(names = index_names, types = index_types)
      bound_exprs[[i]] <- ir_bind(expr$ir, lookup_schema)
    } else {
      bound_exprs[[i]] <- ir_bind(expr$ir, list(names = index_names), pos)
    }

    # (the index map is read by the next expression only)
    if (i < n_expr) {
      if (is.null(pos)) {
        stale <- which(index_names == expr$output_col)
        if (length(stale) > 0) {
          index_names[stale] <- NA_character_
        }
        index_names <- c(index_names, expr$output_col)
        index_types <- c(index_types, expr$output_type)
      } else {
        n_slots <- n_slots + 1L
        assign(expr$output_col, n_slots, envir = pos)
      }
    }
  }

  # A bare factor-column copy is typed DICTIONARY32 (logical); the column
  # that comes out is the INT32 codes. Any other factor-valued expression is
  # sent to the CPU by parse_mutate_dots(); if one gets here anyway, fail
  # rather than return codes with no levels.
  if (any(out_types == "DICTIONARY32")) {
    bad <- out_types == "DICTIONARY32" & !is_copy
    if (any(bad)) {
      stop("Can't compute factor-valued expression `", out_names[bad][1],
           "` on the GPU.", call. = FALSE)
    }
  }
  out_types <- gpu_physical_type(out_types)

  result <- warn_int_overflow(
    gpu_mutate_expr(input_ptr, bound_exprs, out_names, out_types, input_schema$names)
  )
  if (length(vec_idx) > 0) {
    # The temps are input columns, so they kept their slots after the originals.
    temp_slots <- n_input_cols + seq_along(vec_idx) - 1L
    result <- gpu_select(result, set_diff(seq_len(gpu_dim(result)[[2L]]) - 1L, temp_slots))
  }
  result
}

# A vector literal whose length isn't the table's row count: run dplyr itself
# on an empty-column tibble of that height with the original dot, so the error
# (class, "must be size N or 1, not K", the "Inlined constant" variant) is
# dplyr's own.
mutate_vector_size_error <- function(n_rows, vec, verb = "mutate") {
  tb <- tibble::new_tibble(list(), nrow = n_rows)
  cpu_verb_call(rlang::inject(dplyr::mutate(tb, !!vec$name := !!vec$quo)), verb)
  stop("Can't recycle `", vec$name, "` (size ", length(vec$value), ") to size ", n_rows, ".",
       call. = FALSE)
}

#' Lower arrange node
#' @keywords internal
lower_arrange <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(.subset2(ast, "input"), source_ptr)
  input_schema <- infer_schema_memo(.subset2(ast, "input"))

  col_indices <- integer(length(.subset2(ast, "sort_specs")))
  descending <- logical(length(.subset2(ast, "sort_specs")))

  for (i in seq_along(.subset2(ast, "sort_specs"))) {
    spec <- .subset2(ast, "sort_specs")[[i]]
    col_indices[i] <- match(spec$col_name, input_schema$names) - 1L
    descending[i] <- isTRUE(spec$descending)
  }

  # Handle grouped arrange (.by_group = TRUE): dplyr's arrange.grouped_df
  # always prepends the group columns ASCENDING ahead of the user's own sort
  # keys (D8), even if the user's dots already sort by one of those columns
  # (possibly with desc()) -- that user key simply becomes a later, no-op
  # tiebreaker since the ascending group prepend already fully orders it.
  if (length(.subset2(ast, "groups")) > 0) {
    group_indices <- match(.subset2(ast, "groups"), input_schema$names) - 1L
    col_indices <- c(group_indices, col_indices)
    descending <- c(rep(FALSE, length(group_indices)), descending)
  }

  gpu_arrange(input_ptr, col_indices, descending)
}

#' Lower summarise node
#' @keywords internal
lower_summarise <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(.subset2(ast, "input"), source_ptr)
  input_schema <- infer_schema_memo(.subset2(ast, "input"))

  # Build aggregation specs
  group_indices <- if (length(.subset2(ast, "groups")) > 0) {
    match(.subset2(ast, "groups"), input_schema$names) - 1L
  } else {
    integer(0)
  }

  aggs <- .subset2(ast, "aggregations")
  n_aggs <- length(aggs)
  agg_col_indices <- integer(n_aggs)
  agg_fns <- character(n_aggs)
  # Phase 6, task 6.1 (Fix A): per-aggregation na.rm flag, threaded through
  # to gpu_summarise() (src/ops_groupby.cpp) so it knows which aggregations
  # need the extra whole-group-null propagation step (na_rm == FALSE, R's
  # own default) vs. cudf's native null-excluding behavior (na_rm == TRUE).
  na_rm_flags <- logical(n_aggs)
  # Phase 6, task 6.2: per-aggregation extra scalar shape parameter --
  # quantile()'s probability, nth()'s (possibly negative) element
  # position, NA_real_ for every other function -- see make_aggregation()'s
  # own docs.
  agg_extra <- numeric(n_aggs)
  # F07: min()/max() over INT32/FLOAT64 apply base R's empty-group identity
  # (see make_aggregation()'s `identity`).
  identity_flags <- logical(n_aggs)
  agg_names <- character(n_aggs)

  for (i in seq_len(n_aggs)) {
    agg <- .subset2(aggs, i)
    fn <- .subset2(agg, "fn")
    agg_fns[[i]] <- fn
    identity_flags[[i]] <- isTRUE(.subset2(agg, "identity"))
    na_rm_flags[[i]] <- isTRUE(.subset2(agg, "na_rm"))
    extra <- .subset2(agg, "extra")
    agg_extra[[i]] <- if (is.null(extra)) NA_real_ else extra
    agg_names[[i]] <- .subset2(agg, "output_col")
    if (fn == "n") {
      agg_col_indices[[i]] <- 0L  # n() doesn't need a column
    } else {
      agg_col_indices[[i]] <- match(.subset2(agg, "input_col"), input_schema$names) - 1L
    }
  }

  result <- gpu_summarise(input_ptr, group_indices, agg_col_indices, agg_fns,
                          na_rm_flags, agg_extra, identity_flags,
                          .subset2(ast, "group_order") %||% "keys")

  # F124: dplyr warns whenever min()/max() meet an empty group, with one
  # condition for the verb (R/minmax-warn.R).
  hits <- attr(result, "identity_rows")
  if (any(lengths(hits) > 0L)) {
    lower_summarise_hits(ast, aggs, hits, result, input_ptr, input_schema)
  }

  # F41: a Date mean()/median() with a fractional result was floored.
  frac <- attr(result, "ts_fraction")
  if (any(frac)) {
    warn_fractional_dates(agg_names[which(frac)])
  }

  # F34: an integer/logical sum() that left R's integer range came back as
  # FLOAT64 (dplyr returns a double there). A lazy plan declared INT32
  # statically, so it can't absorb that: fail loudly rather than drift.
  if (any(attr(result, "sum_overflow")) && !identical(.subset2(ast, "on_sum_overflow"), "double")) {
    abort_sum_overflow()
  }

  # An aggregate named like a grouping column replaces that key in place.
  out_idx <- summarise_output_index(.subset2(ast, "groups"), agg_names)
  if (!identical(out_idx, seq_along(out_idx))) {
    result <- gpu_select(result, out_idx - 1L)
  }

  result
}

# F124: signal (or, for summarise_with_empty_groups(), collect) the min()/max()
# hits of one gpu_summarise() result. `hits` is its `identity_rows` report;
# `result` still has the keys first and the aggregations in dot order.
# @keywords internal
lower_summarise_hits <- function(ast, aggs, hits, result, input_ptr, input_schema) {
  groups <- .subset2(ast, "groups")
  n_in <- gpu_dim(input_ptr)[[1L]]
  # (the collector of summarise_with_empty_groups() hangs on the call's own
  # ctx, which only its aggregations carry)
  collector <- NULL
  for (i in which(lengths(hits) > 0L)) {
    collector <- .subset2(.subset2(.subset2(.subset2(aggs, i), "dot"), "ctx"), "sink")
    if (!is.null(collector)) break
  }
  if (!is.null(collector)) {
    collector$items[[length(collector$items) + 1L]] <- list(aggs = aggs, hits = hits, n_in = n_in)
    return(invisible())
  }
  # dplyr names the group only for a grouped mask that has rows. The hit rows
  # are rows of `result`, already in dplyr's group order (sorted keys, or first
  # appearance for a `.by` call, #50).
  grouped <- length(groups) > 0L && n_in > 0L
  # (#72: the keys are named by their levels and zones, which the schema the
  # lowering memoized for a step under a pruning select() does not carry: the
  # plan's own is read, here, once a warning is being raised)
  key_schema <- NULL
  key_at <- function(row) {
    if (is.null(key_schema)) {
      key_schema <<- infer_schema_full(.subset2(ast, "input"))
    }
    group_keys_frame(
      gpu_gather_rows(list(gpu_select(result, seq_along(groups) - 1L)), as.numeric(row - 1L)),
      group_keys_schema(list(schema = key_schema, groups = groups))
    )
  }
  minmax_emit(minmax_summarise_records(aggs, hits, key_at, grouped))
}

#' Lower reframe node
#'
#' Reshapes the wide one-row-per-group table to `k` rows per group on the
#' device (`gpu_reframe_expand()`, src/ops_reframe.cpp). A literal output is
#' uploaded as a tiny table and tiled there.
#' @keywords internal
lower_reframe <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(ast$input, source_ptr)
  input_schema <- infer_schema_memo(ast$input)
  k <- ast$k

  # No groups at all (a grouped 0-row input) and a multi-row result: dplyr
  # can't recycle the size-k result to the 0 rows of the keys.
  if (k > 1L && gpu_dim(input_ptr)[[1]] == 0L) {
    vctrs::vec_recycle(seq_len(k), 0L, x_arg = ast$first_k_name)
  }

  lit_ptrs <- list()
  lit_idx <- rep(NA_integer_, length(ast$outputs))
  src <- vector("list", length(ast$outputs))
  for (i in seq_along(ast$outputs)) {
    o <- ast$outputs[[i]]
    if (identical(o$kind, "literal")) {
      lit_ptrs[[length(lit_ptrs) + 1L]] <- tbl_gpu(tibble::tibble(v = o$value), lazy = FALSE)$ptr
      lit_idx[[i]] <- length(lit_ptrs)
      src[[i]] <- integer()
    } else {
      src[[i]] <- match(o$src, input_schema$names) - 1L
    }
  }
  gpu_reframe_expand(input_ptr, src, lit_ptrs, lit_idx, k)
}

# F34/F42: the loud failure for an integer/logical sum() that left R's integer
# range under a static INT32 schema (summarise() and window sums in mutate()).
# @keywords internal
abort_sum_overflow <- function() {
  rlang::abort(
    c("An integer `sum()` overflowed R's integer range.",
      i = "dplyr would return a double here, but a lazy plan has a fixed schema.",
      i = "Use `sum(as.numeric(x))`, or run the pipeline in eager mode."),
    class = "cuplyr_error_sum_overflow"
  )
}

#' Lower distinct node
#'
#' `gpu_distinct()` (`src/ops_distinct.cpp`) always returns every column of
#' its input, deduped on `ast$key_cols` (`cudf::stable_distinct()`, which
#' preserves input row order and keeps the first occurrence of each key --
#' matching dplyr's contract exactly). `ast$key_cols`'s positions in the
#' (already-mutated, if the caller had computed key expressions) input
#' schema are unchanged by the dedup itself, so the same `key_idx` used to
#' build the dedup key can be reused to project down to just those columns,
#' in the caller's requested order, for the `.keep_all = FALSE` case.
#' @keywords internal
lower_distinct <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(ast$input, source_ptr)
  input_schema <- infer_schema_memo(ast$input)

  key_idx <- (ast$key_positions %||% match(ast$key_cols, input_schema$names)) - 1L

  result_ptr <- gpu_distinct(input_ptr, key_idx)

  if (!isTRUE(ast$keep_all)) {
    result_ptr <- gpu_select(result_ptr, key_idx)
  }

  result_ptr
}

#' Lower slice node
#'
#' Dispatches on `ast$mode` to the matching C++ entry point
#' (`src/ops_slice.cpp`). `nrow`-dependent resolution (the `n=`/`prop=`
#' clamp, and `slice()`'s index-vector validation/negative-index handling)
#' happens entirely in C++, since the input's actual row count is only
#' available once `ast$input` has actually been lowered/executed -- it
#' can't be computed from `node_schema()` (which only tracks
#' names/types, not row counts) at R-side parse time, and a lazy AST may
#' not even have a concrete row count until this point in the pipeline
#' runs. See `src/ops_common.hpp::compute_slice_size()`.
#' @keywords internal
lower_slice <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(ast$input, source_ptr)

  switch(ast$mode,
    "head" = gpu_slice_head(input_ptr, ast$amount, ast$is_prop),
    "tail" = gpu_slice_tail(input_ptr, ast$amount, ast$is_prop),
    "index" = gpu_slice_indices(input_ptr, ast$raw_indices),
    # `x[i, ]`: tibble semantics (NA / out-of-range -> all-NA row), resolved
    # against the real row count (unless `[.tbl_gpu` already did), then one
    # NULLIFY gather.
    "bracket" = {
      pos <- if (isTRUE(ast$rows_resolved)) {
        ast$raw_indices
      } else {
        bracket_row_positions(ast$raw_indices, gpu_dim(input_ptr)[1],
                              ast$bracket_arg, ast$bracket_call)
      }
      gpu_gather_rows(list(input_ptr), as.numeric(pos) - 1)
    },
    "rank" = {
      input_schema <- infer_schema_memo(ast$input)
      col_idx <- match(ast$order_col, input_schema$names) - 1L

      result_ptr <- gpu_slice_rank(input_ptr, col_idx, ast$descending, ast$amount,
                                   ast$is_prop, ast$with_ties, ast$na_rm,
                                   cuplyr_opt("topk_path"))
      # which route ran is for the tests; it must not outlive the lowering
      attr(result_ptr, "topk") <- NULL

      if (isTRUE(ast$order_is_temp)) {
        keep_idx <- set_diff(seq_along(input_schema$names) - 1L, col_idx)
        result_ptr <- gpu_select(result_ptr, keep_idx)
      }

      result_ptr
    },
    # F115: grouped slice_min()/slice_max() on a numeric or date key
    "rank_grouped" = {
      input_schema <- infer_schema_memo(ast$input)
      col_idx <- match(ast$order_col, input_schema$names) - 1L
      group_idx <- match(ast$group_cols, input_schema$names) - 1L

      result_ptr <- gpu_slice_rank_grouped(input_ptr, group_idx, col_idx, ast$descending,
                                           ast$amount, ast$is_prop, ast$with_ties,
                                           ast$na_rm, ast$by_first)

      if (isTRUE(ast$order_is_temp)) {
        keep_idx <- set_diff(seq_along(input_schema$names) - 1L, col_idx)
        result_ptr <- gpu_select(result_ptr, keep_idx)
      }

      result_ptr
    },
    stop("Unknown slice mode: ", ast$mode, call. = FALSE)
  )
}

#' Lower rename node
#'
#' Pure schema-only passthrough: column names live entirely in the R-side
#' schema (see `ast_rename()`, `R/ast.R`), never on the underlying GPU
#' table, so there is no GPU call to make here at all -- this simply lowers
#' `ast$input` and returns its pointer unchanged. `push_op()`
#' (`R/execute.R`) is what actually applies the new (renamed) schema to the
#' resulting `tbl_gpu`, via `node_schema()`.
#' @keywords internal
lower_rename <- function(ast, source_ptr) {
  lower_and_execute(ast$input, source_ptr)
}

#' Lower join node
#'
#' The four "mutating" join types (`"left"`/`"inner"`/`"full"`/`"right"`) all
#' share the same C++ calling convention -- `left_key_idx`/`right_key_idx`/
#' `right_drop_idx`/`nulls_equal` -- and their GPU entry points
#' (`gpu_left_join()`/`gpu_inner_join()`/`gpu_full_join()`/`gpu_right_join()`,
#' `src/ops_join.cpp`) all return `list(ptr, diag)`: `ptr` is the result
#' table's external pointer, `diag` is a first-offender diagnostics list
#' consumed by `check_join_cardinality()` below
#' (multiple=/unmatched=/relationship=). `gpu_right_join()` is native and
#' takes exactly the same argument shape as the other three, so no
#' special-casing is needed here beyond the switch itself.
#'
#' Non-equi `join_by()`: `ast$by$op` carries each condition's real operator (not
#' just `"=="`) whenever `join_by_natively_supported()` (R/join.R) let the
#' join reach this AST shape at all -- [join_equi_spec()]/[join_cond_spec()]
#' split it back into an equality-key subset (routed through the same
#' hash-join machinery every equi join uses, via `mixed_join`'s own
#' equality tables) and a residual non-equi subset, folded into one AST
#' condition tree by `join_cond_ir_from_spec()` + [ir_bind_join()] and
#' handed to `gpu_cond_join()` (`src/ops_join.cpp`), which dispatches to
#' `mixed_*`/`conditional_*` cuDF entry points depending on whether any
#' equi keys survived the split. `gpu_cond_join()` reuses the exact same
#' `list(ptr, diag)` / bare-`ptr` return shapes as the equi paths below (see
#' its own C++ comment for the `join_kind == "right"` swapped-role decision),
#' so `check_join_cardinality()` applies identically either way.
#' @keywords internal
lower_join <- function(ast, source_ptr) {
  # A join whose filters the optimizer moved into its inputs checks the
  # unfiltered inputs' keys first (R/optimizer.R `push_down_filters()`).
  if (!is.null(check <- .subset2(ast, "check"))) {
    return(lower_join_checked(ast, check, source_ptr))
  }
  # Each side starts from the table `push_join()` recorded for it (none for a
  # lazy join result, whose own join node holds its pointers, or a lazy parquet
  # read, whose scan reads the file): the fallback for a leaf without a pointer.
  left_ptr <- lower_and_execute(ast$left, .subset2(ast, "left_ptr") %||% source_ptr)
  right_ptr <- lower_and_execute(ast$right, .subset2(ast, "right_ptr") %||% source_ptr)
  lower_join_sides(ast, left_ptr, right_ptr)
}

#' Lower a join node from its lowered inputs
#'
#' The join itself, given the two input tables (`ast$left`/`ast$right` are
#' read for their schemas only).
#' @keywords internal
lower_join_sides <- function(ast, left_ptr, right_ptr) {
  left_schema <- infer_schema_memo(ast$left)
  right_schema <- infer_schema_memo(ast$right)

  if (isTRUE(ast$cross_by)) {
    return(lower_cross_by_join(ast, left_ptr, right_ptr, left_schema, right_schema))
  }

  # na_matches = "na" (the default) matches NA keys against each other
  # (cudf::null_equality::EQUAL); "never" treats every NA key as distinct,
  # so no NA ever matches anything, on either side (::UNEQUAL). See
  # scratchpad/phase7_joins_design.md task J1.
  nulls_equal <- !identical(ast$na_matches, "never")

  mutating_join_types <- c("left", "inner", "full", "right")

  # Key position per spec pair (0-based), then the A3 key-cast plan: when an
  # equi pair's two sides have different (compatible) types,
  # apply_join_key_casts() casts them to the common type -- in place for a
  # merged key, on trailing temporary copies when the original column must
  # survive (keep = TRUE, semi/anti). `temps` is NULL (and nothing below
  # changes) when all key types already match.
  left_pair_idx <- match(ast$by$left, left_schema$names) - 1L
  right_pair_idx <- match(ast$by$right, right_schema$names) - 1L
  # the inputs as given: a relationship error dplyr has to name reads their keys
  input_ptrs <- list(left = left_ptr, right = right_ptr)
  temps <- NULL
  cond_by <- ast$by
  cond_left_schema <- left_schema
  cond_right_schema <- right_schema
  if (!is.null(ast$by$key_casts)) {
    plan <- apply_join_key_casts(ast, left_ptr, right_ptr, left_schema, right_schema,
                                 left_pair_idx, right_pair_idx)
    left_ptr <- plan$left_ptr
    right_ptr <- plan$right_ptr
    left_pair_idx <- plan$left_pair_idx
    right_pair_idx <- plan$right_pair_idx
    temps <- plan$temps
    # Non-equi conditions are bound against the schemas extended with the
    # temporary cast copies (named in cond_by), so both operands already
    # have the common type when the evaluator sees them.
    cond_by <- plan$cond_by
    cond_left_schema <- plan$left_schema
    cond_right_schema <- plan$right_schema
  }
  finish <- function(ptr) {
    if (!is.null(ast$by$key_casts)) check_unspecified_key_result(ast, ptr)
    if (is.null(temps)) ptr else drop_join_key_temps(ptr, temps)
  }

  # Phase 7 J7: at least one condition's operator isn't "==" -- a native
  # non-equi join_by() (join_by_natively_supported() already screened out
  # closest()/rolling filters, unrecognized operators, and STRING columns
  # before this AST node was ever built; see R/join.R). `keep` is NOT
  # unconditionally TRUE here (Phase 7 J7 finding, see
  # resolve_join_keep()/build_join_output_info()'s own docs, R/join.R):
  # dplyr's real `keep = NULL` default drops the right key column (and
  # coalesces) PER CONDITION, only for the genuinely equi (`op == "=="`)
  # entries -- a mixed `join_by(c == d, a >= b)` drops `d` but keeps both
  # `a`/`b`. `right_drop`/coalescing below therefore only ever applies to
  # `equi_spec`'s columns, mirroring gpu_full_join()'s/gpu_right_join()'s
  # own `right_drop`-gated coalescing exactly.
  is_non_equi <- length(ast$by$op) > 0 && any(ast$by$op != "==")
  # the relationship the C++ may need to name a y row for (#263); "" is none
  rel_arg <- ast$relationship %||% ""

  if (is_non_equi) {
    equi_spec <- join_equi_spec(ast$by)
    cond_spec <- join_cond_spec(cond_by)

    is_eq <- ast$by$op == "=="
    equi_left_idx <- left_pair_idx[is_eq]
    equi_right_idx <- right_pair_idx[is_eq]

    right_drop <- if (!isTRUE(ast$keep)) equi_spec$right else character(0)
    right_drop_idx <- if (length(right_drop) > 0) {
      match(right_drop, right_schema$names) - 1L
    } else {
      integer(0)
    }

    # F24: a closest() condition (join_by_rolling_native() let in exactly one,
    # next to == conditions) is a sort + binary search, not an AST join.
    # `cond_by` names the cast copies of the rolling pair (INT32 vs FLOAT64).
    rolling <- which(ast$by$filter != "none")
    if (length(rolling) == 1L) {
      result <- gpu_rolling_join(left_ptr, right_ptr, equi_left_idx, equi_right_idx,
                                 left_pair_idx[rolling], right_pair_idx[rolling],
                                 ast$by$op[rolling], right_drop_idx, ast$join_type,
                                 nulls_equal, ast$multiple, rel_arg)
      if (ast$join_type %in% mutating_join_types) {
        check_nonequi_cardinality(ast, result$diag, input_ptrs)
        return(finish(result$ptr))
      }
      return(finish(result))
    }

    cond_ir <- ir_bind_join(join_cond_ir_from_spec(cond_spec), cond_left_schema,
                            cond_right_schema)

    if (ast$join_type %in% mutating_join_types) {
      result <- gpu_cond_join(left_ptr, right_ptr, equi_left_idx, equi_right_idx,
                              right_drop_idx, cond_ir, ast$join_type, nulls_equal,
                              ast$multiple, rel_arg, right_pair_idx[!is_eq])

      check_nonequi_cardinality(ast, result$diag, input_ptrs)

      return(finish(result$ptr))
    }

    # semi/anti (no multiple=/unmatched=/relationship= in dplyr's own
    # signature for either -- see the equi semi/anti branch below; `keep`
    # is likewise not part of dplyr's semi_join()/anti_join() signature at
    # all, and the output is x's own schema verbatim regardless, so
    # right_drop_idx is computed uniformly above but never consulted by
    # gpu_cond_join()'s semi/anti branch).
    return(finish(gpu_cond_join(left_ptr, right_ptr, equi_left_idx, equi_right_idx,
                                right_drop_idx, cond_ir, ast$join_type, nulls_equal, "all",
                                "", integer(0))))
  }

  left_key_idx <- left_pair_idx
  right_key_idx <- right_pair_idx

  right_drop <- if (!isTRUE(ast$keep)) ast$by$right else character(0)
  right_drop_idx <- if (length(right_drop) > 0) {
    match(right_drop, right_schema$names) - 1L
  } else {
    integer(0)
  }

  if (ast$join_type %in% mutating_join_types) {
    # `multiple=` filtering happens device-side (src/ops_join.cpp
    # build_join_result(), Phase 7 J5) -- passed straight through as a
    # string; "all" (the default) is a zero-cost no-op there. `diag`
    # (join_map_stats(), computed after filtering) is consumed by
    # check_join_cardinality() below to raise dplyr's exact
    # relationship=/unmatched= conditions -- see its own roxygen
    # (R/join.R) for the full precedence rules.
    result <- switch(ast$join_type,
      "left" = gpu_left_join(left_ptr, right_ptr, left_key_idx, right_key_idx,
                             right_drop_idx, nulls_equal, ast$multiple, rel_arg),
      "inner" = gpu_inner_join(left_ptr, right_ptr, left_key_idx, right_key_idx,
                               right_drop_idx, nulls_equal, ast$multiple, rel_arg),
      "full" = gpu_full_join(left_ptr, right_ptr, left_key_idx, right_key_idx,
                             right_drop_idx, nulls_equal, ast$multiple, rel_arg),
      # right (Phase 7 J4): native via cudf::inner_join() for matched pairs
      # plus a filtered_join anti-join for unmatched-y rows, assembled and
      # fed through the same stable-sort/gather/coalesce pipeline every
      # other mutating join uses -- see gpu_right_join()'s own comment
      # (src/ops_join.cpp) for the sentinel/sort-order argument that
      # reproduces dplyr's x-matched-order-then-unmatched-y-tail contract.
      "right" = gpu_right_join(left_ptr, right_ptr, left_key_idx, right_key_idx,
                               right_drop_idx, nulls_equal, ast$multiple, rel_arg)
    )

    check_join_cardinality(result$diag, ast$join_type, ast$multiple,
                           ast$relationship, ast$unmatched)

    return(finish(result$ptr))
  }

  switch(ast$join_type,
    # semi/anti (Phase 7 J2): native via cudf::filtered_join
    # (gpu_semi_anti_join(), src/ops_join.cpp) -- builds the hash table from
    # the right/key table, probes with the left table, sorts the returned
    # (unordered, non-duplicated) left-row index vector ascending before
    # gathering the FULL left table (no right columns at all -- see
    # node_schema.ast_join's semi/anti branch, x's schema verbatim). No
    # diag list here -- semi_join()/anti_join() have no multiple=/unmatched=/
    # relationship= in dplyr's own signatures.
    "semi" = finish(gpu_semi_anti_join(left_ptr, right_ptr, left_key_idx, right_key_idx,
                                       FALSE, nulls_equal)),
    "anti" = finish(gpu_semi_anti_join(left_ptr, right_ptr, left_key_idx, right_key_idx,
                                       TRUE, nulls_equal)),
    # cross (Phase 7 J3): native via cudf::cross_join (gpu_cross_join(),
    # src/ops_join.cpp) -- no keys, no drops; the cartesian product's column
    # order (left's columns, then right's) already matches
    # node_schema.ast_join's regular (non-semi/anti) branch, since
    # cross_join.tbl_gpu() (R/join.R) builds an empty spec + keep = TRUE, and
    # build_join_output_info() with keep = TRUE never drops any right column.
    "cross" = gpu_cross_join(left_ptr, right_ptr),
    stop("Unknown join type: ", ast$join_type, call. = FALSE)
  )
}

#' check_join_cardinality() for a non-equi or rolling join
#'
#' The GPU's first offenders (`join_map_stats()`) are vctrs' for a join whose y
#' keys fall into one nesting container. When they can fall into several
#' (`join_by_may_split()`), vctrs meets a row's matches container by container,
#' each with its own size, which the GPU rule doesn't reproduce. Then, once the
#' GPU has found that a `relationship` is violated, dplyr itself is run on the
#' key columns of the two inputs the join ran on (same rows, so the row numbers
#' agree) and its relationship error is raised (`join_relationship_recheck()`).
#' When dplyr raises none, check_join_cardinality() raises the GPU's own.
#' @param input_ptrs `list(left, right)`: the join's input tables, before any
#'   key cast.
#' @keywords internal
check_nonequi_cardinality <- function(ast, diag, input_ptrs) {
  relationship <- .subset2(ast, "relationship")
  if (join_by_may_split(ast$by) && join_relationship_violated(diag, relationship)) {
    join_relationship_recheck(ast, input_ptrs, relationship)
  }
  check_join_cardinality(diag, ast$join_type, ast$multiple, relationship, ast$unmatched)
}

#' Lower a join whose filters were pushed into its inputs (#112)
#'
#' dplyr checks a join's `relationship` (the many-to-many warning of the default
#' included) and `unmatched = "error"` on the key columns of the inputs it
#' is given, before any filter above the join runs. The optimizer moved such a
#' filter into the inputs and left the user's checks in `ast$check` (`left` /
#' `right`: the key-only plan of an input that received predicates, `NULL` for
#' one that did not; `relationship`, `unmatched`). In dplyr's order: each input
#' without a check plan is lowered (x, then y; the join reuses it), the check
#' runs on the unfiltered keys, then the filtered inputs are lowered and joined.
#' The node's own `relationship`/`unmatched` check nothing any more.
#' @keywords internal
lower_join_checked <- function(ast, check, source_ptr) {
  fallback <- list(left = .subset2(ast, "left_ptr") %||% source_ptr,
                   right = .subset2(ast, "right_ptr") %||% source_ptr)
  ptrs <- list(left = NULL, right = NULL)
  for (side in c("left", "right")) {
    if (is.null(.subset2(check, side))) {
      ptrs[[side]] <- lower_and_execute(.subset2(ast, side), fallback[[side]])
    }
  }
  lower_join_check(ast, check, ptrs, fallback)
  for (side in c("left", "right")) {
    if (!is.null(.subset2(check, side))) {
      ptrs[[side]] <- lower_and_execute(.subset2(ast, side), fallback[[side]])
    }
  }
  lower_join_sides(ast, ptrs$left, ptrs$right)
}

# The path the last join check took: "precheck" (decided without a join of the
# key columns) or "exact" (the key-only join). Read by tests only.
join_check_trace <- new.env(parent = emptyenv())

# Key types whose distinct count stands for "equal as the join sees it". NA and
# NaN count as one value each, which can only report a duplicate the join would
# not see (the exact check then decides). A factor key reaches a GPU join only
# against a factor with the same levels or none known (different levels go to
# dplyr, `join_factor_key_levels_conflict()`) or as a character key's partner
# (decoded to labels by its cast): its INT32 codes, NA a null, are what the
# join compares.
join_precheck_types <- c("BOOL8", "INT32", "INT64", "FLOAT32", "FLOAT64", "STRING",
                         "TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS", "DICTIONARY32")

#' Run a join's check on the unfiltered inputs' keys
#'
#' First a precheck that can only conclude "nothing to report". A multiplicity
#' violation: an x row matches several y rows only if y's key values are not
#' distinct, and a y row matches several x rows only if x's are not (equi join,
#' so a count of distinct keys against the row count decides it without any
#' join). NA and NaN keys count as equal, which can only report a duplicate that
#' vctrs would not see, and that goes to the exact check. `unmatched = "error"`:
#' an anti join of x's keys against y's (x side) or of y's against x's (y side,
#' only for `multiple = "all"`: with first/last/any a y row can be left over
#' while it has an x match) that returns no row leaves nothing unmatched. The
#' anti join matches keys the way the join itself does (the same C++ key views,
#' `na_matches` included), so it never calls a row matched that the exact check
#' would call unmatched.
#' A key pair of two types (`by$key_casts`) is prechecked on the values the join
#' compares: each side's key table is cast to the pairs' common types first
#' (`cast_join_key_side()`, as `apply_join_key_casts()` does for the join). A
#' cast need not keep distinct values distinct (a Date outside a date-time's
#' range is NA, #233), so the uncast keys would not do.
#' Anything the precheck can't rule out (a duplicate key, an unmatched row, a
#' non-equi or rolling join, an all-NA logical key whose values decide its
#' cast, one key column in two pairs next to a cast) runs the same join on the
#' key-only inputs with the user's `relationship`/`unmatched` through
#' `lower_join_sides()`, whose `check_join_cardinality()` raises dplyr's
#' condition (relationship before unmatched, x side before y side); its result
#' is discarded.
#' @param ptrs The tables of the inputs without a check plan
#' @param fallback The pointer each side's leaves fall back to
#' @keywords internal
lower_join_check <- function(ast, check, ptrs, fallback) {
  by <- .subset2(ast, "by")
  keys <- list(left = unique.default(by$left), right = unique.default(by$right))
  key_ptrs <- list(left = NULL, right = NULL)
  # the table of one side's key columns (only), its schema and the row count
  side_keys <- function(side) {
    if (is.null(key_ptrs[[side]])) {
      plan <- .subset2(check, side)
      if (is.null(plan)) {
        schema <- infer_schema_memo(.subset2(ast, side))
        key_ptrs[[side]] <<- gpu_select(ptrs[[side]], match(keys[[side]], schema$names) - 1L)
      } else {
        key_ptrs[[side]] <<- lower_and_execute(plan, fallback[[side]])
      }
    }
    key_ptrs[[side]]
  }
  # The casts the precheck can apply on its own: every pair's key column is a
  # column of its own (column i of a key table is pair i's), and no pair is an
  # all-NA logical key checked on its values or a non-equi string pair.
  casts <- by$key_casts
  castable <- is.null(casts) || (
    is.null(by$key_abort) && anyDuplicated(by$left) == 0L && anyDuplicated(by$right) == 0L &&
      all(vapply(casts, function(cast) {
        !isTRUE(cast$string_codes) && (!isTRUE(cast$unspecified) || isTRUE(cast$marker))
      }, logical(1)))
  )
  cast_ptrs <- list(left = NULL, right = NULL)
  # side_keys() with each pair cast to its common type (the precheck's view)
  cast_keys <- function(side) {
    if (is.null(casts)) return(side_keys(side))
    if (is.null(cast_ptrs[[side]])) {
      ptr <- side_keys(side)
      for (cast in casts) {
        if (isTRUE(cast[[paste0("cast_", side)]])) {
          ptr <- cast_join_key_side(ptr, cast$idx - 1L, side, cast, by)
        }
      }
      cast_ptrs[[side]] <<- ptr
    }
    cast_ptrs[[side]]
  }
  key_types <- function(side) {
    plan <- .subset2(check, side) %||% .subset2(ast, side)
    schema <- infer_schema_memo(plan)
    types <- schema$types[match(keys[[side]], schema$names)]
    for (cast in casts) {
      if (isTRUE(cast[[paste0("cast_", side)]])) types[[cast$idx]] <- cast$type
    }
    types
  }
  # TRUE when the side's key tuples are all distinct (FALSE: may hold a duplicate)
  distinct <- function(side) {
    if (!all(key_types(side) %in% join_precheck_types)) return(FALSE)
    ptr <- cast_keys(side)
    gpu_distinct_key_count(ptr, seq_along(keys[[side]]) - 1L) == gpu_dim(ptr)[[1L]]
  }
  # TRUE when every `probe` row has a match among the `build` rows
  all_matched <- function(probe, build) {
    n_unmatched <- NA_integer_
    probe_ptr <- cast_keys(probe)
    build_ptr <- cast_keys(build)
    # (the anti join's table is released when the step scope closes)
    wrap_gpu_call("join key check", {
      anti <- gpu_semi_anti_join(probe_ptr, build_ptr,
                                 seq_along(keys[[probe]]) - 1L, seq_along(keys[[build]]) - 1L,
                                 TRUE, !identical(.subset2(ast, "na_matches"), "never"))
      n_unmatched <- gpu_dim(anti)[[1L]]
      NULL
    }, reword = FALSE)
    n_unmatched == 0L
  }

  join_type <- .subset2(ast, "join_type")
  relationship <- .subset2(check, "relationship")
  unmatched <- resolve_unmatched_sides(.subset2(check, "unmatched"))
  check_x <- join_type %in% c("inner", "right") && identical(unmatched$x, "error")
  check_y <- join_type %in% c("inner", "left") && identical(unmatched$y, "error")
  # (the keys of an equi join, of one type on both sides once cast)
  equi <- castable && all(by$op == "==") && all(by$filter == "none")
  if (equi) {
    # dplyr checks no relationship of a default join that is not `multiple = "all"`
    ruled_out <- switch(
      relationship %||% (if (identical(.subset2(ast, "multiple"), "all")) "warn" else "none"),
      # (the advisory warning needs both sides to hold a duplicate; y is the
      # cheaper side to look at first, a dimension table as a rule)
      "warn" = distinct("right") || distinct("left"),
      "many-to-one" = distinct("right"),
      "one-to-many" = distinct("left"),
      "one-to-one" = distinct("right") && distinct("left"),
      TRUE
    )
    if (ruled_out && (check_x || check_y)) {
      ruled_out <- anyDuplicated(by$left) == 0L && anyDuplicated(by$right) == 0L &&
        all(key_types("left") %in% join_precheck_types) &&
        all(key_types("right") %in% join_precheck_types) &&
        (!check_y || identical(.subset2(ast, "multiple"), "all")) &&
        (!check_x || all_matched("left", "right")) &&
        (!check_y || all_matched("right", "left"))
    }
    if (ruled_out) {
      join_check_trace$path <- "precheck"
      return(invisible())
    }
  }
  join_check_trace$path <- "exact"

  # the exact check: the join on the key columns, as the user wrote it. Its
  # tables are made in a step scope of their own, released when it closes (no
  # plan is lowered inside it: the shared-plan cache of a run holds none of them).
  node <- ast
  node$check <- NULL
  node$relationship <- relationship
  node$unmatched <- .subset2(check, "unmatched")
  for (side in c("left", "right")) {
    plan <- .subset2(check, side) %||% ast_select(.subset2(ast, side), keys[[side]])
    node[[side]] <- plan
  }
  left_keys <- side_keys("left")
  right_keys <- side_keys("right")
  wrap_gpu_call("join key check", {
    lower_join_sides(node, left_keys, right_keys)
    NULL
  }, reword = FALSE)
  invisible()
}

#' Cast one join key column to its common type
#'
#' A factor key meeting a character key is decoded to its labels with
#' `gpu_decode_factor()` -- never `gpu_cast_column()`, which would only see
#' the physical INT32 codes. Everything else is a numeric/timestamp ladder
#' step handled by `gpu_cast_column()`. The column is replaced in place.
#' @keywords internal
cast_join_key_column <- function(ptr, idx, from_type, to_type, levels) {
  if (identical(from_type, "DICTIONARY32")) {
    if (is.null(levels)) {
      stop("Can't join on a factor column whose levels are unknown: ",
           "its factor metadata was lost earlier in the pipeline, so the ",
           "codes cannot be decoded to labels.", call. = FALSE)
    }
    gpu_decode_factor(ptr, idx, levels)
  } else {
    gpu_cast_column(ptr, idx, to_type)
  }
}

#' Check that a logical join key is all `NA` (#70)
#'
#' dplyr gives a logical key that is all `NA` (vctrs "unspecified") the type of
#' the key it is joined to. Whether the column is one is a matter of its
#' values, so it is checked when the join runs: all null with rows, or a
#' `vctrs::unspecified()` column (`cast$marker`), passes; anything else has no
#' common type and raises the incompatible-type error.
#' `apply_join_key_casts()` checks the pairs in `by` order, each on its
#' source column before any temp copy is made, so the first bad pair is the
#' one named.
#' @keywords internal
check_unspecified_join_key <- function(ptr, idx, cast, by) {
  if (isTRUE(cast$marker)) {
    return(invisible())
  }
  n_rows <- gpu_dim(ptr)[1]
  if (n_rows == 0L || gpu_null_counts(ptr, idx)[[1]] != n_rows) {
    abort_join_incompatible_type(by$left[cast$idx], by$right[cast$idx],
                                 cast$left_type, cast$right_type,
                                 cast$left_levels, cast$right_levels,
                                 cast$left_tz %||% "UTC", cast$right_tz %||% "UTC")
  }
  invisible()
}

#' Cast a checked all-NA logical join key to the other side's type (#70)
#'
#' Replaces the column (see `check_unspecified_join_key()`) in place with a
#' null column of the other side's physical type.
#' @keywords internal
cast_unspecified_join_key <- function(ptr, idx, cast) {
  n_rows <- gpu_dim(ptr)[1]
  n_col <- gpu_dim(ptr)[2]
  bound <- gpu_bind_cols_impl(list(
    ptr, gpu_make_null_column(n_rows, gpu_physical_type(cast$type))
  ))
  order <- seq_len(n_col) - 1L
  order[idx + 1L] <- n_col
  gpu_select(bound, order)
}

# One side of a key-cast pair, cast to the pair's common type.
# @keywords internal
cast_join_key_side <- function(ptr, idx, side, cast, by) {
  if (isTRUE(cast$unspecified)) {
    return(cast_unspecified_join_key(ptr, idx, cast))
  }
  cast_join_key_column(ptr, idx, cast[[paste0(side, "_type")]], cast$type,
                       cast[[paste0(side, "_levels")]])
}

#' After a mutating join: dplyr's error for a merged all-NA x key and no rows
#'
#' `join_mutate()` casts the merged key of x's ORIGINAL (sliced) column to the
#' common type; an empty slice of a plain logical column is no longer
#' unspecified, so dplyr raises `vctrs_error_cast` when the join returns no
#' rows. A `vctrs::unspecified()` key, `keep = TRUE`, a non-equi pair and the
#' unspecified side being y do not.
#' @keywords internal
check_unspecified_key_result <- function(ast, ptr) {
  if (!(ast$join_type %in% c("left", "inner", "full", "right")) || isTRUE(ast$keep)) {
    return(invisible())
  }
  for (cast in ast$by$key_casts) {
    if (!isTRUE(cast$unspecified) || !isTRUE(cast$cast_left) || isTRUE(cast$marker) ||
        ast$by$op[cast$idx] != "==") {
      next
    }
    if (gpu_dim(ptr)[1] == 0L) {
      key <- ast$by$left[cast$idx]
      rlang::abort(
        sprintf("Can't convert `out[merge]$%s` <logical> to match type of `%s` <%s>.",
                key, key,
                join_key_type_label(cast$type, cast$right_levels, cast$right_tz %||% "UTC")),
        class = c("vctrs_error_cast", "vctrs_error_incompatible_type",
                  "vctrs_error_incompatible", "vctrs_error"),
        call = NULL,
        # vctrs' own message is one plain line; cuplyr's cli opt-in would wrap it
        use_cli_format = FALSE
      )
    }
  }
  invisible()
}

#' Apply a join's key-cast plan (`by$key_casts`, see `resolve_join_key_types()`)
#'
#' Merged equi keys (`keep != TRUE`, mutating joins): cast IN PLACE on both
#' sides -- the single output key column has the common type anyway, and
#' right/full coalescing then fills unmatched-y rows from the cast y key.
#'
#' Every other cast pair -- equi keys whose original column must survive
#' (`keep = TRUE`, and semi/anti, whose output is x verbatim) and non-equi
#' conditions (whose columns always keep their own types): match on cast
#' COPIES of just the side(s) that need a cast, appended as trailing temporary
#' columns. Equi pairs repoint the key indices at the copies; a non-equi pair's
#' condition is rewritten to name the copies (`cond_by`, with the schemas
#' extended by them) so the evaluator never sees mismatched operand types.
#' `drop_join_key_temps()` removes the temporaries from the result. (They are
#' dropped after the join rather than via `right_drop` so the C++ side's
#' right/full key coalescing, which is gated on `right_drop`, never touches the
#' surviving originals.)
#'
#' @return `list(left_ptr, right_ptr, left_pair_idx, right_pair_idx, temps,
#'   cond_by, left_schema, right_schema)`; `temps` is `NULL` when every cast
#'   was applied in place.
#' @keywords internal
apply_join_key_casts <- function(ast, left_ptr, right_ptr, left_schema, right_schema,
                                 left_pair_idx, right_pair_idx) {
  in_place <- !isTRUE(ast$keep) && !(ast$join_type %in% c("semi", "anti"))
  n_left <- length(left_schema$names)
  n_right <- length(right_schema$names)

  # Temp names must not collide with ANY column on either side: the condition
  # binder resolves by name, so a user column of the same name would stand in.
  taken <- c(left_schema$names, right_schema$names)
  temp_name <- function(side, k) {
    base <- paste0(".cuplyr_key_", side, k)
    nm <- base
    i <- 0L
    while (nm %in% taken) {
      i <- i + 1L
      nm <- paste0(base, "_", i)
    }
    taken <<- c(taken, nm)
    nm
  }
  left_temp_names <- character()
  right_temp_names <- character()

  left_temps <- list()   # each: list(src = 0-based source column, cast = key_casts entry)
  right_temps <- list()
  code_casts <- list()   # non-equi STRING pairs, handled after the numeric copies
  cond_by <- ast$by
  for (cast in ast$by$key_casts) {
    i <- cast$idx
    # An all-NA logical key's values are checked on its source column before
    # any temp copy is made; `key_casts` holds these pairs in `by` order, so
    # the first bad pair is named whichever side holds it, as in dplyr.
    if (isTRUE(cast$unspecified)) {
      if (cast$cast_left) {
        check_unspecified_join_key(left_ptr, left_pair_idx[i], cast, ast$by)
      } else {
        check_unspecified_join_key(right_ptr, right_pair_idx[i], cast, ast$by)
      }
    }
    if (isTRUE(cast$string_codes)) {
      code_casts[[length(code_casts) + 1L]] <- cast
      next
    }
    if (in_place && ast$by$op[i] == "==") {
      if (cast$cast_left) {
        left_ptr <- cast_join_key_side(left_ptr, left_pair_idx[i], "left", cast, ast$by)
      }
      if (cast$cast_right) {
        right_ptr <- cast_join_key_side(right_ptr, right_pair_idx[i], "right", cast, ast$by)
      }
      next
    }

    if (cast$cast_left) {
      left_temps[[length(left_temps) + 1L]] <- list(src = left_pair_idx[i], cast = cast)
      left_pair_idx[i] <- n_left + length(left_temps) - 1L
      left_temp_names <- c(left_temp_names, temp_name("x", length(left_temps)))
      cond_by$left[i] <- left_temp_names[[length(left_temps)]]
    }
    if (cast$cast_right) {
      right_temps[[length(right_temps) + 1L]] <- list(src = right_pair_idx[i], cast = cast)
      right_pair_idx[i] <- n_right + length(right_temps) - 1L
      right_temp_names <- c(right_temp_names, temp_name("y", length(right_temps)))
      cond_by$right[i] <- right_temp_names[[length(right_temps)]]
    }
  }

  # A later pair with no common type (`resolve_join_key_types()`): raised once
  # every earlier pair's values have been checked.
  if (!is.null(ast$by$key_abort)) {
    do.call(abort_join_incompatible_type, ast$by$key_abort)
  }

  if (length(left_temps) == 0L && length(right_temps) == 0L && length(code_casts) == 0L) {
    return(list(left_ptr = left_ptr, right_ptr = right_ptr,
                left_pair_idx = left_pair_idx, right_pair_idx = right_pair_idx,
                temps = NULL, cond_by = cond_by,
                left_schema = left_schema, right_schema = right_schema))
  }

  # Appends the copies, casts them to the common type, and extends the schema
  # (names/types only: all the condition binder reads).
  append_temps <- function(ptr, schema, temps, n, side, temp_names) {
    if (length(temps) == 0L) return(list(ptr = ptr, schema = schema))
    srcs <- vapply(temps, function(t) as.integer(t$src), integer(1))
    ptr <- gpu_select(ptr, c(seq_len(n) - 1L, srcs))
    for (k in seq_along(temps)) {
      cast <- temps[[k]]$cast
      ptr <- cast_join_key_side(ptr, n + k - 1L, side, cast, ast$by)
    }
    schema$names <- c(schema$names, temp_names)
    schema$types <- c(schema$types, vapply(temps, function(t) t$cast$type, character(1)))
    list(ptr = ptr, schema = schema)
  }
  left <- append_temps(left_ptr, left_schema, left_temps, n_left, "left", left_temp_names)
  right <- append_temps(right_ptr, right_schema, right_temps, n_right, "right", right_temp_names)

  # Non-equi STRING pairs (F24): one INT32 code column per side in a shared
  # order, appended after the numeric copies.
  n_left_temp <- length(left_temps)
  n_right_temp <- length(right_temps)
  for (cast in code_casts) {
    i <- cast$idx
    codes <- gpu_string_codes(left$ptr, left_pair_idx[i], right$ptr, right_pair_idx[i])
    left$ptr <- gpu_bind_cols_impl(list(left$ptr, codes$left))
    right$ptr <- gpu_bind_cols_impl(list(right$ptr, codes$right))
    left_pair_idx[i] <- n_left + n_left_temp
    right_pair_idx[i] <- n_right + n_right_temp
    n_left_temp <- n_left_temp + 1L
    n_right_temp <- n_right_temp + 1L
    cond_by$left[i] <- temp_name("x", n_left_temp)
    cond_by$right[i] <- temp_name("y", n_right_temp)
    left$schema$names <- c(left$schema$names, cond_by$left[i])
    left$schema$types <- c(left$schema$types, "INT32")
    right$schema$names <- c(right$schema$names, cond_by$right[i])
    right$schema$types <- c(right$schema$types, "INT32")
  }

  list(left_ptr = left$ptr, right_ptr = right$ptr,
       left_pair_idx = left_pair_idx, right_pair_idx = right_pair_idx,
       temps = list(n_left = n_left, n_right = n_right,
                    n_left_temp = n_left_temp,
                    n_right_temp = n_right_temp,
                    semi_anti = ast$join_type %in% c("semi", "anti")),
       cond_by = cond_by, left_schema = left$schema, right_schema = right$schema)
}

#' Drop the temporary key copies `apply_join_key_casts()` appended
#'
#' A mutating join's columns are `[left cols, left temps, right cols kept,
#' right temps]`; semi/anti return `[left cols, left temps]`.
#' @keywords internal
drop_join_key_temps <- function(ptr, temps) {
  n_cols <- gpu_dim(ptr)[2]
  left_temp <- temps$n_left + seq_len(temps$n_left_temp) - 1L
  right_temp <- if (temps$semi_anti) integer(0) else {
    n_cols - seq_len(temps$n_right_temp)
  }
  gpu_select(ptr, set_diff(seq_len(n_cols) - 1L, c(left_temp, right_temp)))
}

#' Lower a `by = character()` join
#'
#' dplyr runs its ordinary join machinery with a constant key
#' (`join_rows(cross = TRUE)`), so every x row matches every y row. That is a
#' cartesian product when both sides have rows (`gpu_cross_join()`, x-major),
#' but an empty side behaves like an outer join: left/full keep x with NA y
#' columns, right/full keep y with NA x columns, inner gives 0 rows; semi
#' returns x iff y has rows, anti the opposite. Row counts are only known
#' here, at execution time, so the empty-side cases are decided in R.
#' Deliberately NOT a hash join on a constant key column (a hash build over
#' n identical keys is quadratic).
#'
#' `multiple = "first"/"any"/"last"` keep y's first/last row for each x row;
#' for right/full the other y rows are then unmatched and appended with NA x
#' columns, like dplyr. `relationship`/`unmatched` run through
#' `check_join_cardinality()` on a diag synthesized from the two row counts;
#' the default relationship is `"many-to-many"` (no warning).
#' @keywords internal
lower_cross_by_join <- function(ast, left_ptr, right_ptr, left_schema, right_schema) {
  nx <- gpu_dim(left_ptr)[1]
  ny <- gpu_dim(right_ptr)[1]
  type <- ast$join_type

  if (type %in% c("semi", "anti")) {
    out <- gpu_select(left_ptr, seq_along(left_schema$names) - 1L)
    keep_x <- (ny > 0) == identical(type, "semi")
    return(if (keep_x) out else gpu_slice_head(out, 0, FALSE))
  }

  diag <- list(
    left_multi_first = if (nx > 0 && ny > 1) 0L else -1L,
    right_multi_at = if (ny > 0 && nx > 1) 1L else -1L,
    right_multi_first = if (ny > 0 && nx > 1) 0L else -1L,
    left_unmatched_first = if (nx > 0 && ny == 0) 0L else -1L,
    right_unmatched_first = if (ny > 0 && nx == 0) 0L else -1L
  )
  check_join_cardinality(diag, type, ast$multiple,
                         ast$relationship %||% "many-to-many", ast$unmatched)

  null_cols <- function(schema, n) {
    lapply(seq_along(schema$names), function(i) {
      gpu_make_null_column(n, gpu_physical_type(unname(schema$types[i])))
    })
  }

  if (nx == 0 || ny == 0) {
    if (identical(type, "left") || identical(type, "full")) {
      if (ny == 0 && nx > 0) {
        return(gpu_bind_cols_impl(c(list(left_ptr), null_cols(right_schema, nx))))
      }
    }
    if (identical(type, "right") || identical(type, "full")) {
      if (nx == 0 && ny > 0) {
        return(gpu_bind_cols_impl(c(null_cols(left_schema, ny), list(right_ptr))))
      }
    }
    return(gpu_cross_join(left_ptr, right_ptr))
  }

  pick <- ast$multiple
  if (ny > 1 && pick %in% c("first", "any", "last")) {
    first <- !identical(pick, "last")
    matched_y <- if (first) gpu_slice_head(right_ptr, 1, FALSE) else gpu_slice_tail(right_ptr, 1, FALSE)
    out <- gpu_cross_join(left_ptr, matched_y)
    if (type %in% c("right", "full")) {
      rest_y <- if (first) gpu_slice_tail(right_ptr, ny - 1, FALSE) else gpu_slice_head(right_ptr, ny - 1, FALSE)
      rest <- gpu_bind_cols_impl(c(null_cols(left_schema, ny - 1L), list(rest_y)))
      out <- gpu_bind_rows_aligned(list(out, rest))
    }
    return(out)
  }

  gpu_cross_join(left_ptr, right_ptr)
}

#' Lower window node
#'
#' Binds every spec's `value_col`/`order_cols` (and the node's own
#' `group_cols`) to 0-based indices against `ast$input`'s schema, groups the
#' specs into "frames" keyed by `(order_cols, order_desc)`, and hands ONE
#' `gpu_window()` call (`src/ops_window.cpp`) to the C++ side: the
#' six-step stable-sort / gather / groupby-scan-or-shift / scatter-back
#' algorithm.
#'
#' `out_pos` (each spec's 0-based position among the node's own appended
#' columns) is simply the spec's position in `ast$specs` -- the same order
#' `node_schema.ast_window()` (`R/ast.R`) appends spec output columns in, so
#' the two always agree on where a given spec's result lands in the final
#' schema.
#'
#' Every window kind is lowerable: the "shift"
#' family (`lag()`/`lead()`), the "scan" family (`cumsum()`/`cummax()`/
#' `cummin()`/`cumprod()`, plus bare `row_number()`'s no-order COUNT_ALL
#' form), the "rank" family (`row_number(x)`/`min_rank()`/`dense_rank()`/
#' `percent_rank()`/`cume_dist()`), and the "agg" family
#' (`mean()`/`sum()`/`min()`/`max()`/`n()`/`sd()`/`var()`/`first()`/
#' `last()`/`nth()`) -- see `validate_window_spec()` -- plus the "rolling" family
#' (`roll_mean()`/`roll_sum()`/`roll_min()`/`roll_max()`/`roll_sd()`, but
#' NOT `roll_median()` -- see `window_spec_lowerable()`'s own docs). A spec
#' whose `fn` isn't recognized AT ALL (no registry entry, or a registry
#' entry with a `NULL` `window` field) hits a hard internal error here
#' (never a user-facing message: no verb decomposes an expression into an
#' unrecognized spec, so reaching this function with one is a cuplyr bug,
#' not a user mistake).
#' @keywords internal
lower_window <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(ast$input, source_ptr)
  input_schema <- infer_schema_memo(ast$input)

  specs <- ast$specs
  if (length(specs) == 0) {
    return(input_ptr)
  }

  for (spec in specs) {
    validate_window_spec(spec)
  }

  group_indices <- if (length(ast$group_cols) > 0) {
    match(ast$group_cols, input_schema$names) - 1L
  } else {
    integer(0)
  }

  # Group specs into frames keyed by (order_cols, order_desc), preserving
  # each frame's first-appearance order (irrelevant for correctness --
  # gpu_window() assembles the output purely from each spec's own
  # out_pos -- but keeps `show_query()`/debugging output deterministic).
  frame_keys <- vapply(specs, function(s) {
    # (a separator no column name holds, so `a`,`bA` and `ab`,`A` differ)
    paste(c(s$order_cols, ifelse(s$order_desc, "D", "A")), collapse = "\001")
  }, character(1))
  uniq_keys <- unique(frame_keys)

  frames <- lapply(uniq_keys, function(k) {
    member_idx <- which(frame_keys == k)
    s0 <- specs[[member_idx[1]]]

    order_idx <- if (length(s0$order_cols) > 0) {
      match(s0$order_cols, input_schema$names) - 1L
    } else {
      integer(0)
    }

    cpp_specs <- lapply(member_idx, function(i) {
      build_window_cpp_spec(specs[[i]], i - 1L, input_schema)
    })

    list(order_idx = order_idx, order_desc = s0$order_desc, specs = cpp_specs)
  })

  result <- gpu_window(input_ptr, frames, group_indices)

  # F124: a lazy mutate()/filter() with a min()/max() call that could not know
  # its row count at the verb: dplyr's warning for an empty input, when the plan
  # runs. One whose empty groups a facts query found at the verb (a parquet
  # plan, `always`) fires whatever the input: its count and group are the
  # verb's. (A plan that runs again raises it once: plan_warnings_once().)
  mm_warn <- .subset2(ast, "minmax_warn")
  if (!is.null(mm_warn) && (isTRUE(mm_warn$always) || gpu_dim(input_ptr)[[1L]] == 0L)) {
    minmax_signal_prepared(mm_warn)
  }

  # (#74) min()/max() with na.rm = TRUE over a group with no value left
  narm <- .subset2(ast, "narm_warn")
  if (!is.null(narm)) {
    lower_window_narm_warn(narm, input_ptr, input_schema, ast$group_cols)
  }

  # F42: an integer/logical window sum() that left the integer range came
  # back as FLOAT64 (dplyr returns a double there; `sum_overflow` has one flag
  # per spec). A lazy plan declared INT32 statically, so it can't absorb that:
  # fail loudly rather than drift. An eager verb catches this error and reruns
  # the call (retry_on_sum_overflow()). A spec's own `on_sum_overflow` (set by
  # filter()'s planning for a sum a later stage consumes) overrides the node's.
  overflowed <- attr(result, "sum_overflow")
  if (any(overflowed)) {
    policy <- vapply(specs, function(s) s$on_sum_overflow %||% ast$on_sum_overflow %||% "error",
                     character(1))
    if (any(overflowed & policy != "double")) {
      abort_sum_overflow()
    }
  }
  if (isTRUE(attr(result, "cumsum_overflow"))) {
    warning("integer overflow in 'cumsum'; use 'cumsum(as.numeric(.))'", call. = FALSE)
  }
  # F41: a Date mean()/median() with a fractional result was floored. The spec
  # is named for the user's output column when it is one (`label`, set by
  # plan_mutate_window_batches()), else by its window temp column.
  frac <- attr(result, "ts_fraction")
  if (any(frac)) {
    warn_fractional_dates(vapply(specs[which(frac)], function(s) s$label %||% s$output_col, character(1)))
  }
  result
}

#' Is a window spec lowerable by `src/ops_window.cpp`'s `gpu_window()`?
#'
#' The non-throwing predicate half of `validate_window_spec()` (below),
#' factored out so `mutate()`'s window wiring (`R/mutate.R`,
#' `mutate_window()`) can check every spec a decomposition plan produces
#' *before* pushing any AST node -- a window call whose spec isn't lowerable
#' (an unrecognized `fn`, i.e. a genuine cuplyr bug rather than a
#' user-facing shape) must fall back to `gpu_fallback()` cleanly, never
#' surface `validate_window_spec()`'s internal-error text to a user, and
#' never partially push GPU ops before discovering the need to fall back
#' (never half-lower).
#'
#' Every window `fn` whose registry `window` entry has kind `"shift"`,
#' `"rank"`, `"scan"` or `"agg"` is lowerable (all four have C++ support in
#' `gpu_window()`), and so is every `"rolling"` `fn` except `"roll_median"`
#' (below). Otherwise the predicate is `FALSE`: an `fn` with no registry
#' entry at all, or a registry entry whose `window` field is `NULL` (not a
#' window-class op), should be unreachable (nothing in `R/window.R`'s
#' decomposition machinery produces such a spec) but is checked defensively
#' so a bug surfaces as a clear internal error instead of silently
#' mis-executing.
#'
#' `"roll_median"` is not lowerable: libcudf's `rolling_window()`/
#' `grouped_rolling_window()` have no MEDIAN aggregation (see the
#' file-level comment above `ir_parse_roll_call()`, R/ir.R). So
#' `roll_median()`/`data.table::frollmedian()` mutate() calls go through
#' `mutate_window_fallback()`, the same whole-call CPU re-run as any other
#' unlowerable spec, which calls `R/roll.R`'s `roll_median()` R function.
#'
#' @param spec A `window_spec()` structure (`R/window.R`)
#' @return `TRUE`/`FALSE`
#' @keywords internal
window_spec_lowerable <- function(spec) {
  entry <- ir_call_registry[[spec$fn]]
  kind <- if (!is.null(entry)) entry$window$kind else NULL
  if (identical(kind, "rolling")) {
    return(!identical(spec$fn, "roll_median"))
  }
  identical(kind, "shift") || identical(kind, "rank") ||
    identical(kind, "scan") || identical(kind, "agg")
}

#' Reject any window spec `gpu_window()` doesn't implement
#'
#' See `window_spec_lowerable()`'s docs for the shared predicate this
#' wraps with an internal-error `stop()` call.
#' @keywords internal
validate_window_spec <- function(spec) {
  if (window_spec_lowerable(spec)) {
    return(invisible(TRUE))
  }

  stop("internal: lower_window() received an unrecognized window fn '",
       spec$fn, "'.", call. = FALSE)
}

#' Translate one R-side `window_spec()` into the plain list `gpu_window()`
#' (`src/ops_window.cpp`) expects
#'
#' `default_value`/`default_valid` collapse `window_spec()`'s `default`
#' field (an IR literal node, or `NULL`) into the shape `build_scalar()`
#' (`src/expr_eval.hpp`) already accepts elsewhere: no default supplied,
#' and an explicit `default = NA` (`spec$default$na`), both mean the same
#' thing for `lag()`/`lead()` (an invalid/NA fill scalar of the value
#' column's own type) -- so both collapse to `default_valid = FALSE`,
#' `default_value = NULL`.
#'
#' @param spec A `window_spec()` structure
#' @param out_pos 0-based position of this spec among the whole
#'   `ast_window` node's appended columns
#' @param schema The node input's schema (`list(names=, types=)`)
#' @return A plain list: `list(fn, value_idx, out_type, out_pos, n,
#'   default_value, default_valid, na_rm)`, plus `roll_path` (the internal
#'   `cuplyr.roll_path` switch, see `?roll`) for a rolling spec
#' @keywords internal
build_window_cpp_spec <- function(spec, out_pos, schema) {
  value_idx <- if (is.na(spec$value_col)) {
    NA_integer_
  } else {
    match(spec$value_col, schema$names) - 1L
  }

  default_value <- NULL
  default_valid <- FALSE
  if (!is.null(spec$default) && !isTRUE(spec$default$na)) {
    default_value <- spec$default$value
    default_valid <- TRUE
  }

  out <- list(
    fn = spec$fn,
    value_idx = value_idx,
    out_type = spec$output_type,
    out_pos = as.integer(out_pos),
    n = if (is.na(spec$n)) NA_integer_ else as.integer(spec$n),
    default_value = default_value,
    default_valid = default_valid,
    na_rm = isTRUE(spec$na_rm)
  )
  if (identical(ir_call_registry[[spec$fn]]$window$kind, "rolling")) {
    out$roll_path <- roll_path_option()
  }
  out
}
