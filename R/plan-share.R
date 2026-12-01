# Plan sharing (#110)
#
# A table used more than once in one lazy plan (a self-join, a table joined
# again further up) is evaluated once, as dplyr evaluates a data frame once
# however often it is used afterwards. `compute_plan()` (R/compute.R) cuts such
# subtrees out of the plan before the optimizer runs, optimizes the cut plan and
# each cut-out definition on its own, and the lowering runs a definition the
# first time its stub is reached and hands the same pointer to every other
# occurrence (`lower_shared()`, called from `lower_and_execute()`'s "source"
# case). `explain()`/`show_query()` and the eager path never come here.

# Child fields of an AST node: every non-join node has `input`, a join has
# `left` and `right`.
plan_child_fields <- c("input", "left", "right")

# Does the plan hold a join? Every node reaches its children through `input`
# until a join, so a join anywhere in the plan is on the root's `input` chain.
# @keywords internal
plan_has_join <- function(node) {
  while (!is.null(node)) {
    if (identical(.subset2(node, "type"), "join")) return(TRUE)
    node <- .subset2(node, "input")
  }
  FALSE
}

# Can running this node be shared? A source with a pointer (or none and no
# scan) does no work: lowering returns the pointer it holds.
# @keywords internal
plan_node_shareable <- function(node) {
  if (!identical(.subset2(node, "type"), "source")) return(TRUE)
  !is.null(.subset2(node, "scan")) && is.null(.subset2(node, "source_ptr"))
}

# What names a node in the plan: the object itself and the table the lowering
# falls back to under it (`ptr`, or none). The same node under another fallback
# is another evaluation.
# @keywords internal
plan_key <- function(node, ptr) {
  paste0(obj_address(node), "|", if (is.null(ptr)) "none" else obj_address(ptr))
}

#' Find the subtrees a plan uses more than once and cut them out
#'
#' A table a user joins twice is one plan object that two places of the plan
#' hold (`join_input_node()` gives a side's plan as the table holds it), while
#' two pipelines written separately are two objects, as in dplyr. So "the same
#' step" is the same object and nothing is compared by content. The plan is
#' walked as a DAG carrying the pointer its leaves fall back to (`fallback` at
#' the root; a join side's recorded `left_ptr`/`right_ptr` below a join, when it
#' has one); a node is named by its address and its fallback's, and one reached
#' through two or more parent edges is shared. Its children are walked on the
#' first visit only.
#'
#' @param ops The plan (an AST node)
#' @param fallback The pointer the plan's lowering starts with (`x$ptr`)
#' @param exclude Keys (`keys` of an earlier result) of nodes not to share:
#'   each of their occurrences stays in the plan and runs on its own
#' @return `NULL` when nothing is shared. Otherwise `list(main, defs, fallbacks,
#'   keys)`: the plan with each shared node replaced by a stub source (`shared =
#'   <id>`, holding the node's schema), the shared nodes' own plans (themselves
#'   cut) in consumer order, a definition before the ones it uses; the fallback
#'   pointer each definition is lowered with (`defs[[id]]`, `fallbacks[[id]]`);
#'   and the key naming each shared node.
#' @keywords internal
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
# `list(all, cols)`): the columns of the pruning select directly on the stub
# (`segment_stub_requirement()`'s rule), or everything when the stub is used
# bare.
# @keywords internal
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

#' Cut and optimize a plan that uses a subtree more than once
#'
#' `plan_share()` and `plan_share_optimize()`, with one exception: a shared
#' parquet scan that every one of its uses filters (a filter directly on its
#' stub, or on the select on the stub, in the optimized plans) with a filter
#' the reader takes predicates of is not shared. Each use then reads the file
#' with its own predicates pushed into the read, as it did before plans were
#' shared; one read without predicates would bring every row to the device.
#' When any use reads the scan unfiltered (or with a filter the reader can't
#' take, or with the pushdown off), one read serves them all (never more rows
#' than that use reads alone). So does a scan whose read may round a value
#' (`parquet_scan_may_round()` of the optimized definition's scan, which reads
#' the columns every use needs): each read would warn.
#'
#' @param ops The plan (an AST node)
#' @param fallback The pointer the plan's lowering starts with (`x$ptr`)
#' @return `NULL` when nothing is shared (optimize `ops` as usual), else
#'   `plan_share_optimize()`'s result
#' @keywords internal
plan_share_plan <- function(ops, fallback = NULL) {
  shared <- plan_share(ops, fallback)
  if (is.null(shared)) return(NULL)
  plan <- plan_share_optimize(shared)

  scans <- lapply(shared$defs, function(d) {
    if (identical(.subset2(d, "type"), "source") && !is.null(.subset2(d, "scan"))) d
  })
  filtered <- !vapply(scans, is.null, logical(1))
  if (!any(filtered) || !scan_pushdown_enabled()) return(plan)
  # (the optimized definition is the scan, perhaps under a select, with the
  # columns its uses read)
  for (id in which(filtered)) {
    src <- plan$defs[[id]]
    while (!is.null(.subset2(src, "input"))) src <- .subset2(src, "input")
    if (parquet_scan_may_round(.subset2(src, "scan") %||% .subset2(scans[[id]], "scan"))) {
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

# `filtered` (a logical by stub id) with FALSE for each shared parquet scan
# (`scans[[id]]`, the scan source) that `plan` reads without a filter directly
# on its stub, or on the select on the stub, that would push predicates into the
# read (scan_absorb_filter()). After the cut a plan is a tree: one walk.
# @keywords internal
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

#' Optimize a cut plan and its shared definitions
#'
#' The main plan as usual; then each definition in consumer order, told what its
#' occurrences read of it: the union of the pruning selects on its stub over the
#' optimized main plan and the definitions optimized so far (the barrier rule of
#' `optimize_with_barriers()`, over all occurrences). A stub used without such a
#' select means every column.
#'
#' @param shared `plan_share()`'s result
#' @return `list(main, defs, fallbacks)`: the first two optimized
#' @keywords internal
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
  # A definition optimized under a narrower requirement delivers fewer columns
  # than its stubs were made with, and the selects on the stubs find columns by
  # position in the stub's schema: give every stub its definition's real output.
  schemas <- lapply(defs, infer_schema_memo)
  list(main = plan_restub(main, schemas), defs = lapply(defs, plan_restub, schemas),
       fallbacks = shared$fallbacks)
}

# `plan` with the schema of every shared stub replaced by `schemas[[id]]`
# (nodes on the way to a changed stub are rebuilt; the rest stay the same object)
# @keywords internal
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
  # a join's check plans (R/optimizer.R `join_side_key_plan()`) read the stubs
  # by position as well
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

# Are `x` and `y` the same table for running: the same pending plan object
# over the same base pointer (their metadata, groups say, may differ)? Then
# running one is running the other.
# @keywords internal
same_pending_plan <- function(x, y) {
  has_pending_ops(x) && has_pending_ops(y) &&
    is_reference(.subset2(x, "lazy_ops"), .subset2(y, "lazy_ops")) &&
    is_reference(.subset2(x, "ptr"), .subset2(y, "ptr"))
}

# `node`, a plan whose leaves fall back to `ptr`, with every occurrence of the
# plan object `target` under the fallback `target_ptr` (the same evaluation as
# `plan_share()` names it) replaced by `replacement`. Nodes on the way to a
# replaced one are rebuilt; the rest stay the same object.
# @keywords internal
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

# The definitions, their fallback pointers and result pointers of the run being
# lowered. compute_plan() saves and restores it (nested runs are safe); `ptrs` is
# made fresh for each attempt of the GPU step, because an out-of-memory retry
# re-runs the step after the first attempt's tables were released.
.shared_run <- new.env(parent = emptyenv())

# Lower the definition of shared plan `id` once per run, with the fallback
# pointer `plan_share()` recorded for it (every occurrence has that same one);
# every other occurrence gets the same pointer. Nothing in lowering frees or
# changes an input table, so the consumers can all read it; the cache dies with
# the run.
# @keywords internal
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
