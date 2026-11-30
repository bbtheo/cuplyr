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

#' Find the subtrees a plan uses more than once and cut them out
#'
#' The sides of a join are copies of the plan they were made from
#' (`join_input_node()` attaches each side's pointer to a copy), so the same
#' step is not the same object in both. The plan is hash-consed bottom-up: each
#' node's children are replaced by their canonical representative, then the node
#' is looked up among the earlier nodes with the same cheap key (type, the
#' children's addresses, a leaf's pointer or scan paths) and compared with
#' `identical()`, which stops at pointer equality below. It cannot merge two
#' plans that differ, and two separately written `mutate(b = a + 1L)` stay
#' apart: each expression record holds its own `checked_int` environment cell.
#' A canonical node with two or more parent edges is shared.
#'
#' @param ops The plan (an AST node)
#' @return `NULL` when nothing is shared. Otherwise `list(main, defs)`: the plan
#'   with each shared node replaced by a stub source (`shared = <id>`, holding
#'   the node's schema), and the shared nodes' own plans (themselves cut) in
#'   consumer order, a definition before the ones it uses; `defs[[id]]`.
#' @keywords internal
plan_share <- function(ops) {
  if (!plan_has_join(ops)) return(NULL)

  nodes <- new.env(hash = TRUE, parent = emptyenv())    # address -> canonical node
  parents <- new.env(hash = TRUE, parent = emptyenv())  # address -> parent edges
  buckets <- new.env(hash = TRUE, parent = emptyenv())  # key -> canonical nodes
  created <- character()                                # addresses, post-order

  canon <- function(node) {
    child_key <- ""
    for (f in plan_child_fields) {
      child <- .subset2(node, f)
      if (is.null(child)) next
      canonical <- canon(child)
      if (!is_reference(canonical, child)) node[[f]] <- canonical
      child_key <- paste0(child_key, "|", obj_address(canonical))
    }
    type <- .subset2(node, "type")
    key <- if (identical(type, "source")) {
      ptr <- .subset2(node, "source_ptr")
      scan <- .subset2(node, "scan")
      paste0(type, "|", if (!is.null(ptr)) obj_address(ptr) else paste(scan$paths, collapse = "|"))
    } else {
      paste0(type, child_key)
    }
    bucket <- buckets[[key]]
    for (cand in bucket) {
      if (identical(node, cand)) return(cand)
    }
    buckets[[key]] <- c(bucket, list(node))
    addr <- obj_address(node)
    nodes[[addr]] <- node
    created[[length(created) + 1L]] <<- addr
    for (f in plan_child_fields) {
      child <- .subset2(node, f)
      if (is.null(child)) next
      ca <- obj_address(child)
      parents[[ca]] <- (parents[[ca]] %||% 0L) + 1L
    }
    node
  }
  root <- canon(ops)

  shared_addr <- created[vapply(created, function(a) {
    (parents[[a]] %||% 0L) >= 2L && plan_node_shareable(nodes[[a]])
  }, logical(1))]
  if (length(shared_addr) == 0L) return(NULL)

  # `created` is post-order (children first): reversed, a node comes before the
  # nodes it uses
  shared_addr <- rev(shared_addr)
  stubs <- new.env(hash = TRUE, parent = emptyenv())
  for (id in seq_along(shared_addr)) {
    stub <- ast_source(infer_schema_memo(nodes[[shared_addr[[id]]]]), shared = id)
    stubs[[shared_addr[[id]]]] <- stub
  }

  cut <- function(node, top = FALSE) {
    if (!top) {
      stub <- stubs[[obj_address(node)]]
      if (!is.null(stub)) return(stub)
    }
    for (f in plan_child_fields) {
      child <- .subset2(node, f)
      if (is.null(child)) next
      cut_child <- cut(child)
      if (!is_reference(cut_child, child)) node[[f]] <- cut_child
    }
    node
  }
  list(
    main = cut(root),
    defs = lapply(shared_addr, function(a) cut(nodes[[a]], top = TRUE))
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
#' @return `list(main, defs)`, both optimized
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
  list(main = plan_restub(main, schemas), defs = lapply(defs, plan_restub, schemas))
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

# The definitions and result pointers of the run being lowered. compute_plan()
# saves and restores it (nested runs are safe); `ptrs` is made fresh for each
# attempt of the GPU step, because an out-of-memory retry re-runs the step after
# the first attempt's tables were released.
.shared_run <- new.env(parent = emptyenv())

# Lower the definition of shared plan `id` once per run; every other occurrence
# gets the same pointer. Nothing in lowering frees or changes an input table, so
# the consumers can all read it; the cache dies with the run.
# @keywords internal
lower_shared <- function(id, source_ptr) {
  ptrs <- .shared_run$ptrs
  if (is.null(ptrs)) {
    stop("Internal error: a shared plan was reached outside compute().", call. = FALSE)
  }
  hit <- ptrs[[as.character(id)]]
  if (!is.null(hit)) return(hit)
  ptr <- lower_and_execute(.subset2(.shared_run$defs, id), source_ptr)
  ptrs[[as.character(id)]] <- ptr
  ptr
}
