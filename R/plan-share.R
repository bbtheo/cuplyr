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
#' @return `NULL` when nothing is shared. Otherwise `list(main, defs, fallbacks)`:
#'   the plan with each shared node replaced by a stub source (`shared = <id>`,
#'   holding the node's schema), the shared nodes' own plans (themselves cut) in
#'   consumer order, a definition before the ones it uses; and the fallback
#'   pointer each definition is lowered with (`defs[[id]]`, `fallbacks[[id]]`).
#' @keywords internal
plan_share <- function(ops, fallback = NULL) {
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
    fallbacks = lapply(shared_key, function(k) fallbacks[[k]][[1L]])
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
  node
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
