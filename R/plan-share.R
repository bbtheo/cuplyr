# Plan sharing: a table used more than once in one lazy plan (a self-join) is
# evaluated once. compute_plan() cuts such subtrees out before the optimizer
# runs, optimizes the cut plan and each cut-out definition on its own, and
# lower_shared() runs a definition once and hands its pointer to every
# occurrence. explain() and the eager path never come here.

plan_child_fields <- c("input", "left", "right")

# Does the plan hold a join? If so, one is on the root's `input` chain.
plan_has_join <- function(node) {
  while (!is.null(node)) {
    if (identical(.subset2(node, "type"), "join")) return(TRUE)
    node <- .subset2(node, "input")
  }
  FALSE
}

# Can running this node be shared? Only a source that reads a scan does any work.
plan_node_shareable <- function(node) {
  if (!identical(.subset2(node, "type"), "source")) return(TRUE)
  !is.null(.subset2(node, "scan")) && is.null(.subset2(node, "source_ptr"))
}

# What names a node in the plan: the object and the table the lowering falls back
# to under it. The same node under another fallback is another evaluation.
plan_key <- function(node, ptr) {
  paste0(obj_address(node), "|", if (is.null(ptr)) "none" else obj_address(ptr))
}

# Find the subtrees a plan uses more than once and cut them out. "The same step"
# is the same plan object under the same fallback (a table joined twice); nothing
# is compared by content, so two pipelines written separately are two steps, as
# in dplyr. `fallback`: the pointer the plan's lowering starts with. `exclude`:
# keys of nodes not to share.
# Returns NULL when nothing is shared, else the plan with stub sources (`main`),
# the shared nodes' own cut plans in consumer order (`defs`), the pointer each is
# lowered with (`fallbacks`) and their `keys`.
plan_share <- function(ops, fallback = NULL, exclude = character()) {
  if (!plan_has_join(ops)) return(NULL)

  counts <- new.env(hash = TRUE, parent = emptyenv())     # key -> parent edges
  nodes <- new.env(hash = TRUE, parent = emptyenv())      # key -> node
  fallbacks <- new.env(hash = TRUE, parent = emptyenv())  # key -> list(pointer)
  created <- character()                                  # keys, post-order

  visit <- function(node, ptr) {
    chain <- character()
    repeat {
      type <- .subset2(node, "type")
      if (!plan_node_shareable(node)) break
      key <- plan_key(node, ptr)
      seen <- counts[[key]]
      if (!is.null(seen)) {
        counts[[key]] <- seen + 1L
        break
      }
      counts[[key]] <- 1L
      nodes[[key]] <- node
      fallbacks[[key]] <- list(ptr)
      chain[[length(chain) + 1L]] <- key
      if (identical(type, "join")) {
        visit(.subset2(node, "left"), .subset2(node, "left_ptr") %||% ptr)
        visit(.subset2(node, "right"), .subset2(node, "right_ptr") %||% ptr)
        break
      }
      node <- .subset2(node, "input")
      if (is.null(node)) break
    }
    created <<- c(created, rev(chain))
  }
  visit(ops, fallback)

  shared_key <- created[vapply(created, function(k) counts[[k]] >= 2L, logical(1))]
  shared_key <- shared_key[!shared_key %in% exclude]
  if (length(shared_key) == 0L) return(NULL)

  # `created` is post-order (children first): reversed, a node comes before the
  # nodes it uses
  shared_key <- rev(shared_key)
  stubs <- new.env(hash = TRUE, parent = emptyenv())
  for (id in seq_along(shared_key)) {
    stubs[[shared_key[[id]]]] <- ast_source(infer_schema_memo(nodes[[shared_key[[id]]]]),
                                            shared = id)
  }

  cut <- function(node, ptr, top = FALSE) {
    if (!top) {
      stub <- stubs[[plan_key(node, ptr)]]
      if (!is.null(stub)) return(stub)
    }
    for (f in plan_child_fields) {
      child <- .subset2(node, f)
      if (is.null(child)) next
      child_ptr <- if (identical(f, "input")) ptr else .subset2(node, paste0(f, "_ptr")) %||% ptr
      cut_child <- cut(child, child_ptr)
      if (!is_reference(cut_child, child)) node[[f]] <- cut_child
    }
    node
  }
  list(
    main = cut(ops, fallback),
    defs = lapply(shared_key, function(k) cut(nodes[[k]], fallbacks[[k]][[1L]], top = TRUE)),
    fallbacks = lapply(shared_key, function(k) fallbacks[[k]][[1L]]),
    keys = shared_key
  )
}

# Add what `plan` reads of each shared stub to `need` (a list by id of
# `list(all, cols)`): the columns of the pruning select directly on the stub, or
# everything (as segment_stub_requirement()).
plan_stub_needs <- function(plan, need) {
  is_stub <- function(node) {
    identical(.subset2(node, "type"), "source") && !is.null(.subset2(node, "shared"))
  }
  pending <- list(plan)
  while (length(pending) > 0L) {
    node <- pending[[length(pending)]]
    pending[[length(pending)]] <- NULL
    while (!is.null(node)) {
      if (is_stub(node)) {
        id <- .subset2(node, "shared")
        need[[id]]$all <- TRUE
        break
      }
      input <- .subset2(node, "input")
      if (identical(.subset2(node, "type"), "select") && !is.null(input) && is_stub(input)) {
        id <- .subset2(input, "shared")
        if (isTRUE(.subset2(node, "pruned")) && is.null(.subset2(node, "positions"))) {
          need[[id]]$cols <- opt_union(need[[id]]$cols, .subset2(node, "columns"))
        } else {
          need[[id]]$all <- TRUE
        }
        break
      }
      if (identical(.subset2(node, "type"), "join")) {
        pending[[length(pending) + 1L]] <- .subset2(node, "right")
        node <- .subset2(node, "left")
      } else {
        node <- input
      }
    }
  }
  need
}

# Cut and optimize a plan that uses a subtree more than once (NULL: it doesn't).
# Exception: a shared parquet scan that every use filters with predicates the
# reader takes is not shared, as one read without them would bring every row to
# the device. It is shared after all when its read may round a value
# (scan_read_may_signal()): each read would warn.
plan_share_plan <- function(ops, fallback = NULL) {
  shared <- plan_share(ops, fallback)
  if (is.null(shared)) return(NULL)
  plan <- plan_share_optimize(shared)

  scans <- lapply(shared$defs, function(d) {
    if (identical(.subset2(d, "type"), "source") && !is.null(.subset2(d, "scan"))) d
  })
  filtered <- !vapply(scans, is.null, logical(1))
  if (!any(filtered) || !scan_pushdown_enabled()) return(plan)
  # (the scan of the optimized definition has the columns its uses read)
  for (id in which(filtered)) {
    src <- plan$defs[[id]]
    while (!is.null(.subset2(src, "input"))) src <- .subset2(src, "input")
    if (scan_read_may_signal(.subset2(src, "scan") %||% .subset2(scans[[id]], "scan"))) {
      filtered[[id]] <- FALSE
    }
  }
  for (p in c(list(plan$main), plan$defs)) filtered <- plan_stub_filtered(p, filtered, scans)
  apart <- shared$keys[filtered]
  if (length(apart) == 0L) return(plan)

  # (a scan is a leaf: leaving it out changes no other shared node)
  shared <- plan_share(ops, fallback, exclude = apart)
  if (is.null(shared)) NULL else plan_share_optimize(shared)
}

# `filtered` (a logical by stub id) with FALSE for each shared scan that `plan`
# reads without a filter the reader takes predicates of, directly on its stub or
# on the select on the stub.
plan_stub_filtered <- function(plan, filtered, scans) {
  pushes <- function(filter, scan) {
    if (!identical(.subset2(filter, "type"), "filter")) return(FALSE)
    on_scan <- ast_filter_like(filter, scan, .subset2(filter, "predicates"))
    !is_reference(scan_absorb_filter(on_scan), on_scan)
  }
  # (each entry: a node, its parent and its grandparent)
  pending <- list(list(plan, NULL, NULL))
  while (length(pending) > 0L) {
    item <- pending[[length(pending)]]
    pending[[length(pending)]] <- NULL
    node <- item[[1L]]
    above <- item[[2L]]
    above2 <- item[[3L]]
    while (!is.null(node)) {
      type <- .subset2(node, "type")
      if (identical(type, "source")) {
        id <- .subset2(node, "shared")
        if (!is.null(id) && filtered[[id]]) {
          filter <- if (identical(.subset2(above, "type"), "select")) above2 else above
          if (!pushes(filter, scans[[id]])) filtered[[id]] <- FALSE
        }
        break
      }
      if (identical(type, "join")) {
        pending[[length(pending) + 1L]] <- list(.subset2(node, "right"), node, above)
        next_node <- .subset2(node, "left")
      } else {
        next_node <- .subset2(node, "input")
      }
      above2 <- above
      above <- node
      node <- next_node
    }
  }
  filtered
}

# Optimize a cut plan and its shared definitions, in consumer order: each is told
# what its occurrences in the plans optimized so far read of it.
plan_share_optimize <- function(shared) {
  main <- optimize_ast(shared$main)
  n <- length(shared$defs)
  need <- rep(list(list(all = FALSE, cols = character())), n)
  need <- plan_stub_needs(main, need)
  defs <- vector("list", n)
  for (id in seq_len(n)) {
    required <- if (need[[id]]$all) NULL else need[[id]]$cols
    defs[[id]] <- optimize_with_barriers(shared$defs[[id]], required)
    need <- plan_stub_needs(defs[[id]], need)
  }
  # A definition may deliver fewer columns than its stubs were made with, and the
  # selects on the stubs find columns by position: give the stubs its real output.
  schemas <- lapply(defs, infer_schema_memo)
  list(main = plan_restub(main, schemas), defs = lapply(defs, plan_restub, schemas),
       fallbacks = shared$fallbacks)
}

# `plan` with the schema of every shared stub replaced by `schemas[[id]]`. Nodes
# nothing changes below stay the same object.
plan_restub <- function(node, schemas) {
  if (identical(.subset2(node, "type"), "source")) {
    id <- .subset2(node, "shared")
    if (!is.null(id) && !identical(.subset2(node, "schema"), schemas[[id]])) {
      node$schema <- schemas[[id]]
    }
    return(node)
  }
  for (f in plan_child_fields) {
    child <- .subset2(node, f)
    if (is.null(child)) next
    new_child <- plan_restub(child, schemas)
    if (!is_reference(new_child, child)) node[[f]] <- new_child
  }
  # (a join's check plans read the stubs by position as well)
  check <- .subset2(node, "check")
  if (!is.null(check)) {
    for (side in c("left", "right")) {
      plan <- .subset2(check, side)
      if (is.null(plan)) next
      new_plan <- plan_restub(plan, schemas)
      if (!is_reference(new_plan, plan)) node$check[[side]] <- new_plan
    }
  }
  node
}

# Are `x` and `y` the same pending plan object over the same pointer (their
# groups may differ)? Then running one is running the other.
same_pending_plan <- function(x, y) {
  has_pending_ops(x) && has_pending_ops(y) &&
    is_reference(.subset2(x, "lazy_ops"), .subset2(y, "lazy_ops")) &&
    is_reference(.subset2(x, "ptr"), .subset2(y, "ptr"))
}

# `node`, a plan whose leaves fall back to `ptr`, with every occurrence of
# `target` under the fallback `target_ptr` replaced by `replacement`
plan_replace <- function(node, ptr, target, target_ptr, replacement) {
  done <- new.env(hash = TRUE, parent = emptyenv())  # (a node reached twice)
  walk <- function(node, ptr) {
    if (is_reference(node, target) && is_reference(ptr, target_ptr)) return(replacement)
    key <- plan_key(node, ptr)
    hit <- done[[key]]
    if (!is.null(hit)) return(hit)
    for (f in plan_child_fields) {
      child <- .subset2(node, f)
      if (is.null(child)) next
      child_ptr <- if (identical(f, "input")) ptr else .subset2(node, paste0(f, "_ptr")) %||% ptr
      new_child <- walk(child, child_ptr)
      if (!is_reference(new_child, child)) node[[f]] <- new_child
    }
    done[[key]] <- node
    node
  }
  walk(node, ptr)
}

# The shared definitions of the run being lowered. compute_plan() saves and
# restores it, and makes `ptrs` (the results) fresh for each attempt of the GPU
# step: an out-of-memory retry re-runs it after the first attempt's tables were
# released.
.shared_run <- new.env(parent = emptyenv())

# Lower the definition of shared plan `id`, once per run. Nothing in lowering
# frees or changes an input table, so all consumers can read the one pointer.
lower_shared <- function(id) {
  ptrs <- .shared_run$ptrs
  if (is.null(ptrs)) {
    stop("Internal error: a shared plan was reached outside compute().", call. = FALSE)
  }
  hit <- ptrs[[as.character(id)]]
  if (!is.null(hit)) return(hit)
  ptr <- lower_and_execute(.subset2(.shared_run$defs, id), .subset2(.shared_run$fallbacks, id))
  ptrs[[as.character(id)]] <- ptr
  ptr
}
