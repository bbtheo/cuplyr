# vctrs contract for tbl_gpu
#
# vctrs treats an S3 list with no vec_proxy() method as a scalar, so without this
# file every vctrs-based helper (vec_slice(), vec_c(), dplyr::coalesce(),
# n_distinct(), ...) fails on a whole tbl_gpu.
#
# The proxy is a ROW-HANDLE frame, not the data: one row per table row, `.src`
# (integer id of the source table) and `.row` (1-based row in it). `.row` is R's
# compact seq_len(n) and `.src` a constant ALTREP vector (gpu_handle_src(),
# ops_gather.cpp), so vec_size() is O(1) host work. vctrs slices, combines and
# assigns handle frames with its ordinary data-frame machinery;
# vec_restore.tbl_gpu() decodes the handles and materializes the result with ONE
# GPU gather (gpu_gather_rows()), concatenating the source tables first if the
# handles name several (vec_c(a, b), vec_assign(a, i, b), ...). NA handles become
# all-null rows.
#
# Lifetime of sources. The registry maps id -> source table through WEAK
# references, so by itself it never keeps GPU memory alive, and ids are never
# reused within a session: a handle resolves to the table it was made from, or
# fails loudly (`cuplyr_error_vctrs_dead_source`). That alone is not enough:
# vctrs copies the handle values out of the proxy and often drops the table they
# came from before it restores (casts and NA fills inside vec_c(), a lazy
# table's computed result). So vec_proxy() also PINS the source strongly until
# the vctrs entry point running it returns (vctrs_entry_frame()). Handles kept
# past that call stay valid only while the caller keeps the source table (or,
# for a lazy table, the proxy vector itself, which holds its computed table)
# alive.
#
# Equality and ordering proxies collect: they are per-element over the whole
# table.
#
# A lazy table with pending ops is executed by vec_proxy(); within one vctrs entry
# call the computed table is reused (vctrs_computed()), a later call recomputes.
#
# Binding. vctrs::vec_rbind() / vec_cbind() treat a non-data-frame as one
# row/column and can't be intercepted by S3 dispatch: called directly on a tbl_gpu
# they raise `cuplyr_error_vctrs_bind_unsupported`. Inside dplyr::bind_rows() /
# bind_cols() (and purrr::map_dfr()), vec_proxy.tbl_gpu() recognises the binder
# (vctrs_dplyr_binder()), hands the whole call to cuplyr's own bind on dplyr's
# already-flattened inputs and returns the result from the dplyr frame.
# purrr::list_rbind() / list_cbind() reject a tbl_gpu (is.data.frame() is FALSE)
# before any cuplyr code runs and stay unsupported.

vctrs_max_source_id <- .Machine$integer.max

vctrs_state <- list2env(
  list(
    refs = new.env(parent = emptyenv()),        # id -> entry
    by_addr = new.env(parent = emptyenv()),     # pointer address -> id
    pins = new.env(parent = emptyenv()),        # id -> list(tbl, n)
    memo = new.env(parent = emptyenv()),        # vctrs_computed()'s results
    delegating = new.env(parent = emptyenv()),  # address -> list(binder, proxy) frames being delegated
    next_id = 1,
    n_entries = 0L,
    sweep_at = 256L
  ),
  parent = emptyenv()
)

# Structural identity of a schema for gather purposes: column types and factor
# levels by position (names are irrelevant to the physical gather).
vctrs_schema_sig <- function(schema) {
  list(
    types = unname(as.character(schema$types)),
    levels = levels_by_position(schema)
  )
}

# Drop registry entries whose source table has been garbage collected.
vctrs_sweep <- function() {
  st <- vctrs_state
  for (key in ls(st$refs, all.names = TRUE)) {
    entry <- st$refs[[key]]
    if (is.null(rlang::wref_key(entry$wref)) && is.null(st$pins[[key]])) {
      rm(list = key, envir = st$refs)
      if (identical(st$by_addr[[entry$addr]], entry$id)) {
        rm(list = entry$addr, envir = st$by_addr)
      }
      st$n_entries <- st$n_entries - 1L
    }
  }
  st$sweep_at <- max(256L, 2L * st$n_entries)
  invisible(NULL)
}

vctrs_new_id <- function() {
  st <- vctrs_state
  if (st$n_entries >= st$sweep_at) {
    vctrs_sweep()
  }
  if (st$next_id > vctrs_max_source_id) {
    rlang::abort(
      "Too many tbl_gpu sources registered with vctrs in this session (2^31 - 1).",
      class = "cuplyr_error_vctrs_registry_full"
    )
  }
  id <- st$next_id
  st$next_id <- id + 1
  id
}

# Register a materialized table (non-NULL `ptr`) and return its source id.
vctrs_register_source <- function(tbl) {
  st <- vctrs_state
  ptr <- tbl$ptr
  addr <- rlang::obj_address(ptr)
  sig <- vctrs_schema_sig(tbl$schema)

  id <- st$by_addr[[addr]]
  if (!is.null(id)) {
    entry <- st$refs[[as.character(id)]]
    live <- if (is.null(entry)) NULL else rlang::wref_key(entry$wref)
    if (!is.null(live) && identical(rlang::obj_address(live), addr)) {
      entry$sig <- sig
      st$refs[[as.character(id)]] <- entry
      return(id)
    }
  }

  id <- vctrs_new_id()
  st$refs[[as.character(id)]] <- list(
    id = id, addr = addr, sig = sig, wref = rlang::new_weakref(ptr)
  )
  st$by_addr[[addr]] <- id
  st$n_entries <- st$n_entries + 1L
  id
}

# id -> list(ptr, sig, n) with `ptr` a STRONG reference that is verified to
# still hold a GPU table; aborts if the source is gone. A weak reference can
# still return a key whose finalizer has already released the GPU table (the key
# is cleared one collection later), so liveness is checked on the pointer
# itself, and callers use the returned reference, never the weak one again.
vctrs_lookup_source <- function(id) {
  st <- vctrs_state
  entry <- st$refs[[as.character(id)]]
  ptr <- if (is.null(entry)) NULL else rlang::wref_key(entry$wref)
  dims <- if (is.null(ptr)) NULL else tryCatch(gpu_dim(ptr), error = function(e) NULL)
  if (is.null(dims)) {
    rlang::abort(
      c(
        "A tbl_gpu row handle refers to a table that no longer exists.",
        i = "Keep the source tbl_gpu alive while its vctrs proxy is in use."
      ),
      class = "cuplyr_error_vctrs_dead_source"
    )
  }
  list(ptr = ptr, sig = entry$sig, n = as.double(dims[[1L]]))
}

# --- strong pins scoped to a vctrs call ------------------------------------

# vctrs generics (UseMethod dispatchers). Their frames end as soon as the method
# returns, so they are never the scope a pin should live in.
vctrs_generic_names <- c(
  "vec_proxy", "vec_restore", "vec_cast", "vec_ptype2", "vec_proxy_equal",
  "vec_proxy_compare", "vec_proxy_order", "vec_ptype_abbr", "vec_ptype_full",
  "obj_print_data"
)

# Index (into sys.frames()) of the innermost non-generic vctrs closure on the
# stack below frame `from` (e.g. `vec_c`, `vec_slice`, `list_unchop`), or 0L.
# vctrs' C code calls S3 methods through a throwaway zero-argument closure and
# `vec_*_dispatch()` helpers; those frames end with the method call, so they are
# skipped too.
vctrs_entry_frame <- function(from) {
  if (from <= 1L) {
    return(0L)
  }
  ns <- asNamespace("vctrs")
  generics <- NULL
  for (i in seq.int(from - 1L, 1L)) {
    fn <- sys.function(i)
    env <- environment(fn)
    if (is.null(env) || !identical(topenv(env), ns) || length(formals(fn)) == 0L) {
      next
    }
    head <- sys.call(i)[[1L]]
    if (is.symbol(head) && grepl("dispatch", as.character(head), fixed = TRUE)) {
      next
    }
    if (is.call(head) && length(head) == 3L && is.symbol(head[[3L]]) &&
        grepl("dispatch", as.character(head[[3L]]), fixed = TRUE)) {
      next
    }
    if (is.null(generics)) {
      generics <- lapply(vctrs_generic_names, getExportedValue, ns = "vctrs")
    }
    if (!any(vapply(generics, identical, logical(1), fn))) {
      return(i)
    }
  }
  0L
}

vctrs_unpin <- function(id) {
  st <- vctrs_state
  key <- as.character(id)
  pin <- st$pins[[key]]
  if (is.null(pin)) {
    return(invisible(NULL))
  }
  if (pin$n <= 1L) {
    rm(list = key, envir = st$pins)
  } else {
    pin$n <- pin$n - 1L
    st$pins[[key]] <- pin
  }
  invisible(NULL)
}

# Hold `tbl` strongly until frame `frame` returns, on any exit path.
vctrs_pin_until_exit <- function(id, tbl, frame) {
  st <- vctrs_state
  key <- as.character(id)
  pin <- st$pins[[key]]
  st$pins[[key]] <- list(tbl = tbl, n = if (is.null(pin)) 1L else pin$n + 1L)
  release <- as.call(list(vctrs_unpin, id))
  do.call(base::on.exit, list(release, add = TRUE), envir = frame)
  invisible(NULL)
}

# An all-null table of `n` rows with `schema`'s physical layout.
vctrs_null_table_ptr <- function(schema, n) {
  types <- gpu_physical_type(unname(schema$types))
  if (n == 0L) {
    # a real dictionary (no schema levels) keeps its factor class in the ptype
    real <- unname(schema$types) == "DICTIONARY32" & vapply(levels_by_position(schema), is.null, NA)
    types[real] <- "DICTIONARY32"
  }
  wrap_gpu_call("vctrs", {
    cols <- lapply(seq_along(schema$names), function(i) gpu_make_null_column(n, types[[i]]))
    if (length(cols) == 1L) cols[[1L]] else gpu_bind_cols_impl(cols)
  })
}

# 0-row tibble with the R types a collect() of `x` would produce.
gpu_proto <- function(x) {
  schema <- current_schema(x)
  if (length(schema$names) == 0L) {
    return(tibble::tibble())
  }
  nested <- which(unname(schema$types) %in% c("LIST", "STRUCT"))
  if (length(nested) > 0L) {
    abort_unsupported_gpu_type(schema$names[[nested[[1L]]]], unname(schema$types)[[nested[[1L]]]])
  }
  ptr <- vctrs_null_table_ptr(schema, 0L)
  out <- collect_frame(new_tbl_gpu(ptr = ptr, schema = schema))
  # a table from a plain data.frame has a data.frame ptype
  if (isTRUE(.subset2(x, "bare_df"))) class(out) <- "data.frame"
  out
}

# --- proxy / restore --------------------------------------------------------

#' @exportS3Method vctrs::vec_proxy
vec_proxy.tbl_gpu <- function(x, ...) {
  entry <- vctrs_entry_frame(sys.nframe())
  if (entry > 0L && is_vctrs_bind_entry(sys.function(entry))) {
    vctrs_delegate_dplyr_binder(x, entry)
    rlang::abort(
      c(
        "Can't combine a tbl_gpu with `vec_rbind()`/`vec_cbind()`.",
        i = "Use `dplyr::bind_rows()` / `dplyr::bind_cols()`, which stay on the GPU for a tbl_gpu (see ?`tbl_gpu-rbind`).",
        i = "`purrr::map_dfr()` works too; `purrr::list_rbind()` / `list_cbind()` can't (they reject a tbl_gpu), so use `dplyr::bind_rows(list)` instead of `list_rbind()` and `dplyr::bind_cols(list)` instead of `list_cbind()`."
      ),
      class = "cuplyr_error_vctrs_bind_unsupported"
    )
  }
  if (entry > 0L) {
    vctrs_delegate_dplyr_binder(x, entry)
  }

  m <- if (has_pending_ops(x)) vctrs_computed(x, entry) else x
  if (length(m$schema$names) == 0L) {
    # cudf's row count of a zero-column table is 0 whatever `$nrow` says: the
    # proxy is sized by `$nrow`, and holds no source (a restore gathers
    # nothing).
    n <- .subset2(m, "nrow")
    if (is.null(n)) {
      stop("`vctrs::vec_proxy()` is not supported on a tbl_gpu with no columns ",
           "and an unknown number of rows.", call. = FALSE)
    }
    return(vctrs::new_data_frame(
      list(.src = rep.int(1L, n), .row = seq_len(n)), n = n
    ))
  }
  if (is.null(m$ptr)) {
    rlang::abort("Cannot take the vctrs proxy of a tbl_gpu with no GPU table.")
  }
  n <- gpu_dim_or_gone(m$ptr)[[1L]]
  # (the call is the vctrs function the user called: vec_slice(), vec_c(), ...)
  if (is.na(n)) table_gone_abort(NULL, call = if (entry > 0L) sys.call(entry))
  id <- vctrs_register_source(m)
  if (entry > 0L) {
    vctrs_pin_until_exit(id, m, sys.frame(entry))
  }
  vctrs::new_data_frame(
    list(.src = gpu_handle_src(id, n, m), .row = seq_len(n)),
    n = n
  )
}

# compute() a lazy table for vec_proxy(), once per vctrs entry call: vctrs
# proxies the same input many times within one call, and every pinned recompute
# would hold its own copy of the result until the call returns. The memo lives
# exactly as long as the pins and holds `x$ptr` and `x$lazy_ops`, so their
# addresses can't be reused by other objects while it exists: the same key means
# the same source and the same pending ops.
vctrs_computed <- function(x, entry) {
  if (entry <= 0L) {
    return(compute(x))
  }
  st <- vctrs_state
  frame <- sys.frame(entry)
  key <- paste(
    rlang::obj_address(frame), rlang::obj_address(x$ptr),
    rlang::obj_address(x$lazy_ops), x$exec_mode
  )
  hit <- st$memo[[key]]
  if (!is.null(hit)) {
    return(hit$m)
  }
  # (a plan over a table restored from disk: the error names the vctrs function the user
  # called, not vec_proxy())
  if (plan_table_gone(x)) table_gone_abort(NULL, call = sys.call(entry))
  m <- compute(x)
  st$memo[[key]] <- list(m = m, ptr = x$ptr, ops = x$lazy_ops, frame = frame)
  release <- as.call(list(vctrs_memo_drop, key))
  do.call(base::on.exit, list(release, add = TRUE), envir = frame)
  m
}

vctrs_memo_drop <- function(key) {
  memo <- vctrs_state$memo
  if (exists(key, envir = memo, inherits = FALSE)) {
    rm(list = key, envir = memo)
  }
  invisible(NULL)
}

is_vctrs_bind_entry <- function(fn) {
  ns <- asNamespace("vctrs")
  identical(fn, ns$vec_rbind) || identical(fn, ns$vec_cbind)
}

# --- dplyr::bind_rows() / bind_cols() over tbl_gpu --------------------------

# If this vec_proxy() runs inside dplyr::bind_rows() / bind_cols(), compute the
# bind with cuplyr and return it from the dplyr frame (a non-local return;
# on.exit handlers of the frames in between run). Otherwise return normally.
#
# bind_rows() reaches vctrs first in dataframe_ish() -> vec_is(), bind_cols() in
# vec_cbind(); both after dplyr has flattened `dots` into a local, which is read
# here (re-evaluating `...` would evaluate the arguments twice, and dplyr's
# flattening isn't idempotent).
vctrs_delegate_dplyr_binder <- function(x, entry) {
  found <- vctrs_dplyr_binder(x, entry)
  if (is.null(found)) {
    return(invisible(NULL))
  }
  st <- vctrs_state
  key <- rlang::obj_address(found$env)
  # recursion guard: a proxy taken inside the delegated bind is a normal one
  if (!is.null(st$delegating[[key]])) {
    return(invisible(NULL))
  }
  # (the binder's frame, and that of the vec_proxy() call delegating it: cuplyr's
  # errors raised for that call name the binder, error_entry_frame(). The entry
  # is dropped on the way out, registered before it is stored so an interrupt
  # can't leave it behind.)
  env <- found$env
  on.exit(
    if (exists(key, envir = st$delegating, inherits = FALSE)) rm(list = key, envir = st$delegating),
    add = TRUE
  )
  st$delegating[[key]] <- list(binder = env, proxy = parent.frame())

  dots <- found$dots
  out <- if (found$verb == "bind_rows") {
    bind_rows_flat(dots, dots, get0(".id", env, inherits = FALSE), env)
  } else {
    # dplyr leaves the default choice vector for vec_cbind() to match
    repair <- get0(".name_repair", env, inherits = FALSE)
    if (is.character(repair) && length(repair) > 1L) repair <- repair[[1L]]
    # a tbl_gpu takes only dplyr's four documented strings
    if (!(is.character(repair) && length(repair) == 1L &&
          repair %in% c("unique", "universal", "check_unique", "minimal"))) {
      rlang::abort(
        c(
          "Can't bind a tbl_gpu with this `.name_repair`.",
          i = "`.name_repair` must be one of \"unique\", \"universal\", \"check_unique\" or \"minimal\" for a tbl_gpu."
        ),
        class = "cuplyr_error_bind_unsupported",
        call = env
      )
    }
    bind_cols_flat(dots, dots, repair, env)
  }
  # The frames up to dplyr's unwind without a return value, so the release scope
  # of this call (wrap_gpu_call()) is closed here, keeping `out`.
  gpu_call_scope_settle(sys.nframe(), out)
  rlang::return_from(env, out)
}

# list(verb, env, dots) for the dplyr binder frame that is evaluating `x`, or
# NULL. The binder is reached from vctrs entry frame `entry` through its callers
# (sys.parents(), i.e. lexical callers, so a vctrs call in dplyr's arguments
# does not qualify) that are vctrs wrappers, dplyr closures or base apply loops
# only, and its local `dots` holds `x` as a top-level element.
vctrs_dplyr_binder <- function(x, entry) {
  vns <- asNamespace("vctrs")
  entry_fn <- sys.function(entry)
  rows_entry <- identical(entry_fn, vns$vec_is) || identical(entry_fn, vns$obj_is_vector) ||
    identical(entry_fn, vns$vec_rbind)
  cols_entry <- identical(entry_fn, vns$vec_cbind)
  # the usual case (vec_slice(), vec_c(), ...) stops here, before the namespace
  # and call-stack lookups below
  if (!rows_entry && !cols_entry) {
    return(NULL)
  }
  direct <- is_vctrs_bind_entry(entry_fn)
  dns <- asNamespace("dplyr")
  parents <- sys.parents()
  through_ish <- FALSE
  p <- entry
  # The real chains, from `entry` (vec_is() or obj_is_vector()) up:
  #   unnamed: dataframe_ish(.x) -> bind_rows
  #   named:   FUN (= dataframe_ish) -> vapply -> map_lgl's mold ->
  #            map_lgl(dots, dataframe_ish) -> bind_rows
  for (hop in seq_len(16L)) {
    p <- parents[[p]]
    if (p < 1L) {
      return(NULL)
    }
    fn <- sys.function(p)
    verb <- if (identical(fn, dns$bind_rows)) "bind_rows" else if (identical(fn, dns$bind_cols)) "bind_cols"
    if (!is.null(verb)) {
      if ((verb == "bind_rows") != rows_entry) {
        return(NULL)
      }
      # rows via vec_is need dataframe_ish() on the way: before it dots isn't
      # flattened yet
      if (!direct && !through_ish) {
        return(NULL)
      }
      env <- sys.frame(p)
      dots <- get0("dots", env, inherits = FALSE)
      if (!is.list(dots) || !any(vapply(dots, identical, logical(1), x))) {
        return(NULL)
      }
      return(list(verb = verb, env = env, dots = dots))
    }
    if (direct) {
      return(NULL)
    }
    in_dplyr <- is.function(fn) && !is.null(environment(fn)) &&
      identical(topenv(environment(fn)), dns)
    # The frame running dataframe_ish() is `dataframe_ish(.x)` in one chain and
    # `FUN(X[[i]], ...)` in the other, so its call head alone can't tell. In
    # both, the symbol `dataframe_ish` is the head or an argument of a dplyr
    # frame's call, and of no other dplyr frame's.
    if (in_dplyr && call_names_symbol(sys.call(p), ir_sym_dataframe_ish)) {
      through_ish <- TRUE
    } else if (!(identical(fn, vns$vec_is) || identical(fn, base::vapply) || in_dplyr)) {
      return(NULL)
    }
  }
  NULL
}

ir_sym_dataframe_ish <- as.name("dataframe_ish")

# Is the symbol `sym` the head of `call` or one of its arguments?
call_names_symbol <- function(call, sym) {
  for (i in seq_along(call)) {
    if (identical(call[[i]], sym)) {
      return(TRUE)
    }
  }
  FALSE
}

is_handle_frame <- function(x) {
  is.data.frame(x) && identical(names(x), c(".src", ".row")) &&
    is.integer(x[[1L]]) && is.integer(x[[2L]])
}

restore_from_data <- function(x, to) {
  out <- tbl_gpu(tibble::as_tibble(x), lazy = identical(to$exec_mode, "lazy"))
  out$groups <- intersect(to$groups, out$schema$names)
  out$group_drop <- if (length(out$groups) > 0L) to$group_drop %||% TRUE else TRUE
  # a rowwise `to` stays rowwise: its vars are never real groups
  if (is_rowwise_gpu(to)) out <- set_tbl_gpu_field(out, "rowwise", TRUE)
  copy_frame_meta(out, to)
}

#' @exportS3Method vctrs::vec_restore
vec_restore.tbl_gpu <- function(x, to, ...) {
  if (!is_handle_frame(x)) {
    return(restore_from_data(x, to))
  }

  schema <- current_schema(to)
  if (length(schema$names) == 0L) {
    # no column to gather: only the row count is restored
    n <- length(x[[1L]])
    out <- tbl_gpu(tibble::tibble(.rows = n), lazy = identical(to$exec_mode, "lazy"))
    # a rowwise `to` stays rowwise, with no vars (it has no columns)
    if (is_rowwise_gpu(to)) out <- rowwise_mark(out, character())
    return(copy_frame_meta(out, to))
  }
  schema <- list(
    names = schema$names,
    types = schema$types,
    factor_levels = schema$factor_levels,
    tz = schema$tz
  )
  src <- x[[1L]]
  row <- x[[2L]]
  n <- length(src)

  valid <- !is.na(src) & !is.na(row)
  if (!any(valid)) {
    ptr <- vctrs_null_table_ptr(schema, n)
  } else {
    ids <- unique(src[valid])
    # Strong references for the rest of this function: they, not the weak registry
    # entries, are what the gather below uses.
    sources <- lapply(ids, vctrs_lookup_source)

    want <- vctrs_schema_sig(schema)
    for (s in sources) {
      if (!identical(s$sig, want)) {
        rlang::abort(
          "Internal error: tbl_gpu row handles come from a table whose layout differs from the restore target.",
          class = "cuplyr_error_vctrs_schema_mismatch"
        )
      }
    }

    ptrs <- lapply(sources, function(s) s$ptr)
    sizes <- vapply(sources, function(s) s$n, numeric(1))
    offsets <- c(0, cumsum(sizes))[seq_along(ids)]
    pos <- match(src, ids)
    if (any(row[valid] < 1L | row[valid] > sizes[pos[valid]])) {
      rlang::abort("Internal error: tbl_gpu row handle out of range.")
    }
    gidx <- offsets[pos] + row - 1
    gidx[!valid] <- NA_real_
    ptr <- wrap_gpu_call("vec_restore", gpu_gather_rows(ptrs, gidx))
  }

  copy_frame_meta(new_tbl_gpu(
    ptr = ptr,
    schema = schema,
    groups = to$groups,
    exec_mode = to$exec_mode,
    group_drop = to$group_drop %||% TRUE,
    rowwise = is_rowwise_gpu(to)
  ), to)
}

# --- value-based proxies: per-element over the whole table, so they collect --

collected_frame <- function(x, what) {
  x <- fallback_materialize(x)
  size <- fallback_size(x)
  cuplyr_fallback_notify(
    "vctrs",
    reason = paste0(what, ": vctrs compares and orders whole rows, which the GPU does not do for a tbl_gpu."),
    rows = size$rows, cols = size$cols, bytes = size$bytes
  )
  as.data.frame(collect_frame(x))
}

#' @exportS3Method vctrs::vec_proxy_equal
vec_proxy_equal.tbl_gpu <- function(x, ...) collected_frame(x, "vec_proxy_equal() of a tbl_gpu")

#' @exportS3Method vctrs::vec_proxy_compare
vec_proxy_compare.tbl_gpu <- function(x, ...) collected_frame(x, "vec_proxy_compare() of a tbl_gpu")

#' @exportS3Method vctrs::vec_proxy_order
vec_proxy_order.tbl_gpu <- function(x, ...) collected_frame(x, "vec_proxy_order() of a tbl_gpu")

# --- common type ------------------------------------------------------------
# tbl_gpu plays the role grouped_df plays for tibbles. The result is a 0-row
# tbl_gpu, so combining with a GPU table stays on the GPU.

proto_of <- function(x) {
  if (is_tbl_gpu(x)) {
    gpu_proto(x)
  } else if (inherits(x, "grouped_df")) {
    vctrs::vec_ptype(dplyr::ungroup(x))
  } else {
    vctrs::vec_ptype(x)
  }
}

groups_of <- function(x) {
  if (is_tbl_gpu(x)) {
    x$groups
  } else if (inherits(x, "grouped_df")) {
    dplyr::group_vars(x)
  } else {
    character()
  }
}

ptype2_tbl_gpu <- function(x, y, ..., x_arg = "", y_arg = "", call = rlang::caller_env()) {
  proto <- vctrs::vec_ptype2(
    proto_of(x), proto_of(y), x_arg = x_arg, y_arg = y_arg, call = call
  )
  out <- tbl_gpu(tibble::as_tibble(proto), lazy = is_lazy(x) || is_lazy(y))
  out$groups <- intersect(union(groups_of(x), groups_of(y)), out$schema$names)
  # a rowwise side keeps the result rowwise: its vars are never real groups
  if (is_rowwise_gpu(x) || is_rowwise_gpu(y)) {
    out <- set_tbl_gpu_field(out, "rowwise", TRUE)
  }
  # vctrs' rule: two plain data.frames stay a data.frame
  if (identical(class(proto), "data.frame") && length(out$groups) == 0L && !is_rowwise_gpu(out)) {
    out <- set_tbl_gpu_field(out, "bare_df", TRUE)
  }
  out
}

#' @exportS3Method vctrs::vec_ptype2 tbl_gpu.tbl_gpu
vec_ptype2.tbl_gpu.tbl_gpu <- ptype2_tbl_gpu
#' @exportS3Method vctrs::vec_ptype2 tbl_gpu.tbl_df
vec_ptype2.tbl_gpu.tbl_df <- ptype2_tbl_gpu
#' @exportS3Method vctrs::vec_ptype2 tbl_gpu.data.frame
vec_ptype2.tbl_gpu.data.frame <- ptype2_tbl_gpu
#' @exportS3Method vctrs::vec_ptype2 tbl_gpu.grouped_df
vec_ptype2.tbl_gpu.grouped_df <- ptype2_tbl_gpu
#' @exportS3Method vctrs::vec_ptype2 tbl_df.tbl_gpu
vec_ptype2.tbl_df.tbl_gpu <- ptype2_tbl_gpu
#' @exportS3Method vctrs::vec_ptype2 data.frame.tbl_gpu
vec_ptype2.data.frame.tbl_gpu <- ptype2_tbl_gpu
#' @exportS3Method vctrs::vec_ptype2 grouped_df.tbl_gpu
vec_ptype2.grouped_df.tbl_gpu <- ptype2_tbl_gpu

# --- casting ----------------------------------------------------------------

cast_gpu_to_gpu <- function(x, to, ..., x_arg = "", to_arg = "", call = rlang::caller_env()) {
  sx <- current_schema(x)
  st <- current_schema(to)
  if (identical(unname(sx$names), unname(st$names)) &&
      identical(vctrs_schema_sig(sx), vctrs_schema_sig(st))) {
    # Same layout: no GPU work, only `to`'s grouping metadata.
    x$groups <- to$groups
    x$group_drop <- to$group_drop %||% TRUE
    x <- set_tbl_gpu_field(x, "rowwise", if (is_rowwise_gpu(to)) TRUE)
    # A column is unspecified in the result only if `to` says so too.
    keep_unspec <- intersect(x[["unspecified"]], to[["unspecified"]])
    x[["unspecified"]] <- if (length(keep_unspec) > 0L) keep_unspec
    # vctrs restores to `to`: its class and attributes replace x's
    x <- set_tbl_gpu_field(strip_frame_attrs(x), "bare_df", NULL)
    return(copy_frame_meta(x, to))
  }
  x <- fallback_materialize(x)
  size <- fallback_size(x)
  cuplyr_fallback_notify(
    "vctrs",
    reason = "vec_cast() between tbl_gpu layouts: the two tables differ in column types or names, and vctrs casts them on the host.",
    rows = size$rows, cols = size$cols, bytes = size$bytes
  )
  casted <- vctrs::vec_cast(
    collect_frame(x), gpu_proto(to), x_arg = x_arg, to_arg = to_arg, call = call
  )
  restore_from_data(casted, to)
}

cast_df_to_gpu <- function(x, to, ..., x_arg = "", to_arg = "", call = rlang::caller_env()) {
  if (inherits(x, "grouped_df")) {
    x <- dplyr::ungroup(x)
  }
  casted <- vctrs::vec_cast(
    tibble::as_tibble(x), gpu_proto(to), x_arg = x_arg, to_arg = to_arg, call = call
  )
  restore_from_data(casted, to)
}

cast_gpu_to_df <- function(x, to, ..., x_arg = "", to_arg = "", call = rlang::caller_env()) {
  if (inherits(to, "grouped_df")) {
    to <- dplyr::ungroup(to)
  }
  vctrs::vec_cast(collect_frame(x), to, x_arg = x_arg, to_arg = to_arg, call = call)
}

#' @exportS3Method vctrs::vec_cast tbl_gpu.tbl_gpu
vec_cast.tbl_gpu.tbl_gpu <- cast_gpu_to_gpu
#' @exportS3Method vctrs::vec_cast tbl_gpu.tbl_df
vec_cast.tbl_gpu.tbl_df <- cast_df_to_gpu
#' @exportS3Method vctrs::vec_cast tbl_gpu.data.frame
vec_cast.tbl_gpu.data.frame <- cast_df_to_gpu
#' @exportS3Method vctrs::vec_cast tbl_gpu.grouped_df
vec_cast.tbl_gpu.grouped_df <- cast_df_to_gpu
#' @exportS3Method vctrs::vec_cast tbl_df.tbl_gpu
vec_cast.tbl_df.tbl_gpu <- cast_gpu_to_df
#' @exportS3Method vctrs::vec_cast data.frame.tbl_gpu
vec_cast.data.frame.tbl_gpu <- cast_gpu_to_df
#' @exportS3Method vctrs::vec_cast grouped_df.tbl_gpu
vec_cast.grouped_df.tbl_gpu <- cast_gpu_to_df

# --- length, comparison -----------------------------------------------------

#' @export
length.tbl_gpu <- function(x) {
  length(current_schema(x)$names)
}

# waldo (testthat 3e) compares external pointers by address, so two equal
# tbl_gpu tables never compare equal. Compare a tbl_gpu as its collected frame
# instead (groups and frame attributes included).
#' @exportS3Method waldo::compare_proxy
compare_proxy.tbl_gpu <- function(x, path = "x") {
  collected <- tryCatch(dplyr::collect(x), error = function(e) NULL)
  if (is.null(collected)) {
    return(list(object = x, path = path))
  }
  list(object = collected, path = paste0("collect(", path, ")"))
}
