# Utility functions for cuplyr

# Is bit64 installed? (a function so a test can mock it)
bit64_available <- function() requireNamespace("bit64", quietly = TRUE)

# Type mapping from R to GPU types
gpu_type_from_r <- function(x) {
  if (is.logical(x)) return("BOOL8")
  # Date/POSIXct first: seq.Date() and friends can have integer storage.
  if (inherits(x, "Date")) return("TIMESTAMP_DAYS")
  if (inherits(x, "POSIXct")) return("TIMESTAMP_MICROSECONDS")
  if (is.integer(x)) return("INT32")
  if (is.double(x)) {
    # integer64 is a REALSXP holding int64 bits: an exact INT64 column
    if (inherits(x, "integer64")) return("INT64")
    return("FLOAT64")
  }
  if (is.character(x)) return("STRING")
  if (is.factor(x)) return("DICTIONARY32")
  "UNKNOWN"
}

# Physical GPU storage type for a logical schema type. A factor is stored as plain
# INT32 codes, not as cudf's dictionary column, so "DICTIONARY32" is a logical type
# only. What talks to the actual cudf::column (gpu_cast_column(),
# gpu_make_null_column(), the transfer assertions) must map its type through here:
# the C++ side has no case for "DICTIONARY32". What cares whether a column IS a
# factor (mutate()'s arithmetic guard, the join key type checks, memory accounting)
# must keep the logical type, or a factor passes for a real integer column.
gpu_physical_type <- function(type) {
  if (is.character(type) && length(type) > 0L && !anyNA(type)) {
    # (ifelse() on a character vector, without its general machinery)
    type[which(type == "DICTIONARY32")] <- "INT32"
    return(type)
  }
  ifelse(type == "DICTIONARY32", "INT32", type)
}

# Does the session order strings as the GPU does (bytes)? Only the C and
# POSIX collations; R sorts "a" before "B" under en_US.UTF-8 and C.UTF-8.
session_collation_is_c <- function() {
  Sys.getlocale("LC_COLLATE") %in% c("C", "POSIX")
}

# ---- Release scopes and the OOM retry ---------------------------------------
#
# Every GPU step runs inside wrap_gpu_call(). It gives the step a release scope
# (gpu_scope.cpp), rewords what the GPU layer raised, and retries an
# out-of-memory failure once.
#
# Who owns a table: the user-level call that made it, the innermost cuplyr
# function on the stack whose caller is not cuplyr code (gpu_entry_frame()). A
# verb called from the console, a user function, a data mask (a filter()
# predicate, a join's `y` argument) or another package is a user-level call. A
# cuplyr function that cuplyr code calls, also through a dplyr generic (UseMethod
# gives the method its generic's caller), works for the user-level call around
# it. Base closures that call back (lapply, Map, Reduce) are looked through.
#
# The first step of a user-level call opens that call's scope and registers its
# close on the call's frame (gpu_call_scope_ensure()). The tables each step
# returns go to that scope; when the call returns, those not reachable from its
# return value are released. What a user-level call returns is the user's: no
# enclosing call's scope sees it, so a table user code builds (and maybe caches)
# while a verb evaluates its arguments stays valid. A caller cuplyr can't identify
# (code in a data mask or `eval()` environment) counts as user code, and the table
# is then left to R's GC.
#
# Consequences for code in this package:
# - A step must return the tables it makes, in lists, attributes or a
#   vec_proxy() row-handle vector: a table held only in an environment, a closure
#   or a cache that outlives the call is released when the call returns.
# - A call that hands its value back by a non-local return (rlang::return_from())
#   settles its scope with that value first (gpu_call_scope_settle()); an unwind
#   would otherwise close it with nothing kept.
# - A GPU op outside wrap_gpu_call() is not tracked (left to R's GC) and gets no
#   OOM retry, so every op that creates a table goes through one.
#
# OOM retry: an out-of-memory failure in the OUTERMOST active wrapper frees the attempt's step
# scope, runs gc() + gpu_gc(), and evaluates `expr` once more in the caller's
# frame. So `expr` must be safe to evaluate twice: it reads only its inputs,
# assigns nothing it reads before assigning (tables are immutable), draws no random numbers
# (slice_sample() draws its rows before the wrapped gather) and has no other
# effect a second run would repeat. A second OOM raises `cuplyr_error_gpu_oom`. A
# nested wrapper rethrows an OOM unchanged, so a step is retried at most once.
# Warnings and messages the failed attempt already signalled are muffled when the
# retry repeats them.
#
# Only what the GPU layer raised is reworded: a C++ exception (cudf, RMM,
# Rcpp::stop) or a plain stop(). A condition R code classed on purpose passes
# through unchanged, in every wrap: `dplyr_error_join` (must read exactly as dplyr's),
# `vctrs_error_subscript`, `cuplyr_error_rowwise_retype`, `cuplyr_error_sum_overflow` and
# `cuplyr_summarise_rerun` (caught by class to rerun on the CPU), dplyr's own and
# rlang::abort() errors. `reword = FALSE` passes every error but a
# surviving OOM through as raised (compute()).
gpu_wrap_state <- new.env(parent = emptyenv())
gpu_wrap_state$depth <- 0L

# What runs in frame `p`: 1L cuplyr code, 2L a base closure (looked through),
# 0L anything else (user code, another package, an eval() context). `ns` is
# cuplyr's namespace. The function comes from environment(sys.function(p)), never
# from the parent of the frame's environment: an eval() context is a frame whose
# function is a builtin and whose environment can be any running closure's.
gpu_frame_kind <- function(p, ns, frames = sys.frames(), env = environment(sys.function(p))) {
  repeat {
    # (cuplyr code, a base closure and a closure of the global environment, which
    # is no running call's frame, are decided by the environment alone)
    kind <- gpu_env_kind(env, ns)
    if (kind >= 0L) {
      return(kind)
    }
    # A closure made inside a function (`lapply(x, function(t) ...)`) is the
    # code of the function that made it, if that call is still running. Under
    # load_all() a test's environment also descends from the namespace, so the
    # namespace is only reached through running frames. (`frames` is a promise:
    # the stack is read only when a frame needs the search.)
    q <- gpu_frame_find(env, frames, p)
    if (q == 0L) {
      return(0L)
    }
    p <- q
    env <- environment(sys.function(p))
  }
}

# Frame number of the user-level call that frame `n` (cuplyr code) works for.
gpu_entry_frame <- function(n) {
  ns <- environment(gpu_entry_frame)
  parents <- sys.parents()
  delayedAssign("frames", sys.frames())
  entry <- n
  i <- n
  repeat {
    p <- parents[[i]]
    # 0: called from the global env; i itself: from an environment that is no
    # running frame (a data mask)
    if (p <= 0L || p >= i) {
      return(entry)
    }
    # (cuplyr code and a base closure are told by the environment alone)
    kind <- gpu_env_kind(env <- environment(sys.function(p)), ns)
    if (kind < 0L) {
      q <- gpu_frame_find(env, frames, p)
      kind <- if (q == 0L) 0L else gpu_frame_kind(q, ns, frames)
    }
    if (kind == 0L) {
      return(entry)
    }
    if (kind == 1L) {
      entry <- p
    }
    i <- p
  }
}

# Make sure the user-level call that frame `n` works for has an open call
# scope. Its close is registered on that call's frame before it opens, so an
# interrupt can't leave it open (closing a frame without one is a no-op).
gpu_call_scope_ensure <- function(n) {
  frame <- sys.frame(gpu_entry_frame(n))
  if (!gpu_call_scope_active(frame)) {
    close <- as.call(list(gpu_call_scope_exit, frame, quote(base::returnValue(NULL))))
    do.call(base::on.exit, list(close, add = TRUE), envir = frame)
    gpu_call_scope_open(frame)
  }
  invisible(NULL)
}

# Close, keeping `value`, the call scope of the user-level call that frame `n`
# works for: for a call that is about to return `value` by a non-local return.
gpu_call_scope_settle <- function(n, value) {
  gpu_call_scope_exit(sys.frame(gpu_entry_frame(n)), value)
}

# A condition from the GPU layer, or a bare stop(): the ones this wrapper owns.
gpu_rewordable <- function(e) {
  inherits(e, "C++Error") || identical(class(e), c("simpleError", "error", "condition"))
}

# Only memory errors get the OOM advice and the retry. The message test applies
# only to errors this wrapper owns: an R condition that merely mentions "out of
# memory" is not retried.
is_gpu_oom_error <- function(e) {
  inherits(e, c("std::bad_alloc", "rmm::bad_alloc", "rmm::out_of_memory")) ||
    (gpu_rewordable(e) &&
       grepl("out[_ ]of[_ ]memory|bad_alloc|cudaErrorMemoryAllocation", conditionMessage(e)))
}

# The CUDA errors after which the context stays broken for the rest of the
# process, so that neither a retry nor freeing memory helps: the ones driver_types.h
# (CUDA 13.4) says "must be terminated and relaunched", plus
# cudaErrorECCUncorrectable, which libcudf treats as fatal. libcudf raises the first
# failure as `cudf::fatal_cuda_error`; RMM's allocations then fail as
# `rmm::bad_alloc` with the error's name in the text; the binding's own check_cuda()
# gives cudaGetErrorString() only. So both name and description are matched.
gpu_fatal_cuda_errors <- c(
  cudaErrorIllegalAddress = "an illegal memory access was encountered",
  cudaErrorLaunchFailure = "unspecified launch failure",
  cudaErrorIllegalInstruction = "an illegal instruction was encountered",
  cudaErrorMisalignedAddress = "misaligned address",
  cudaErrorInvalidAddressSpace = "operation not supported on global/shared address space",
  cudaErrorInvalidPc = "invalid program counter",
  cudaErrorHardwareStackError = "hardware stack error",
  cudaErrorAssert = "device-side assert triggered",
  cudaErrorLaunchTimeout = "the launch timed out and was terminated",
  cudaErrorECCUncorrectable = "uncorrectable ECC error encountered",
  cudaErrorContained = "Invalid access of peer GPU memory over nvlink or a hardware error",
  cudaErrorTensorMemoryLeak = "tensor memory not completely freed",
  cudaErrorMpsClientTerminated = "the MPS client has been terminated by the server",
  # (sic: CUDA's own spelling)
  cudaErrorExternalDevice = "an async error has occured in external entity outside of CUDA"
)
gpu_fatal_name_pattern <- paste0("\\b(", paste(names(gpu_fatal_cuda_errors), collapse = "|"), ")\\b")

# What in message `msg` marks a sticky CUDA error: libcudf's "Fatal CUDA error",
# or one of the errors' names, or one of their descriptions. NULL when none.
gpu_fatal_marker <- function(msg) {
  if (grepl("Fatal CUDA error", msg, fixed = TRUE)) {
    return("Fatal CUDA error")
  }
  hit <- regmatches(msg, regexpr(gpu_fatal_name_pattern, msg))
  if (length(hit) == 1L) {
    return(hit)
  }
  for (text in gpu_fatal_cuda_errors) {
    if (grepl(text, msg, fixed = TRUE)) {
      return(text)
    }
  }
  NULL
}

# A sticky CUDA error (see above), from the GPU layer or an allocation failure.
# Checked before is_gpu_oom_error(): a broken context makes every allocation
# fail with a bad_alloc that is not a lack of memory.
is_gpu_fatal_error <- function(e) {
  inherits(e, "cudf::fatal_cuda_error") ||
    ((gpu_rewordable(e) || inherits(e, c("std::bad_alloc", "rmm::bad_alloc"))) &&
       !is.null(gpu_fatal_marker(conditionMessage(e))))
}

# The binding's error for a table whose external pointer has a NULL address, what
# readRDS(), load() and unserialize() leave of a tbl_gpu (gpu_table.hpp).
is_table_gone_error <- function(e) {
  inherits(e, "cuplyr::TableGoneError")
}

# The message of table_gone_abort(): what happened, why, what to do.
table_gone_text <- function() {
  c(
    "The GPU data of this tbl_gpu is gone: it was saved and restored (`saveRDS()`, `save()`, `serialize()`) or sent to another R process.",
    i = "GPU data lives only in the R session that made it, so a tbl_gpu can't be saved or sent to a worker.",
    i = "`collect()` it before saving or sending it, and call `tbl_gpu()` on the data frame where it is needed."
  )
}

# The error every use of such a table raises, with the user's call: that of `frame`,
# a frame of the user's call, or `call` itself.
table_gone_abort <- function(frame = parent.frame(),
                             call = if (!is.null(frame)) verb_error_call(frame)) {
  rlang::abort(
    table_gone_text(),
    class = "cuplyr_error_table_invalid",
    call = call
  )
}

# gpu_dim() of a table's pointer; a NULL address raises the restored-table error with the
# user's call (that of `frame`, or `call`, a promise evaluated only then) instead of the
# binding's. For reads that come before any wrap_gpu_call(): the binding returns NA for
# such a pointer, so a table that is there costs one test and no tryCatch().
gpu_dim_live <- function(ptr, frame = parent.frame(), call = verb_error_call(frame)) {
  d <- gpu_dim_or_gone(ptr)
  if (is.na(.subset(d, 1L))) table_gone_abort(NULL, call = call)
  d
}

# The error table_gone_abort() raises, for print() and glimpse() to show the message
table_gone_condition <- function() {
  tryCatch(table_gone_abort(NULL), error = function(e) e)
}

# Does `e` say that a table's GPU data is gone (raised by the binding, or already
# classed by an inner wrapper)?
is_table_gone <- function(e) {
  is_table_gone_error(e) || inherits(e, "cuplyr_error_table_invalid")
}

# The in-memory tables the plan of `x` reads: its own pointer (what a source node with
# none falls back to) and those its nodes hold (a source's, a join side's). A walk of
# `lazy_ops` in R, no GPU work; a plan over a file holds none.
plan_table_ptrs <- function(x) {
  ptrs <- list()
  add <- function(p) if (inherits(p, "externalptr")) ptrs[[length(ptrs) + 1L]] <<- p
  walk <- function(node) {
    while (inherits(node, "ast_node")) {
      add(.subset2(node, "source_ptr"))
      add(.subset2(node, "left_ptr"))
      add(.subset2(node, "right_ptr"))
      if (identical(.subset2(node, "type"), "join")) {
        walk(.subset2(node, "left"))
        node <- .subset2(node, "right")
      } else {
        node <- .subset2(node, "input")
      }
    }
  }
  add(.subset2(x, "ptr"))
  walk(.subset2(x, "lazy_ops"))
  ptrs
}

# Does the plan of `x` read a table restored from disk (a NULL address)?
plan_table_gone <- function(x) {
  any(vapply(plan_table_ptrs(x), gpu_table_gone, logical(1)))
}

wrap_gpu_call <- function(op_name, expr, reword = TRUE) {
  state <- gpu_wrap_state
  depth <- state$depth
  outermost <- depth == 0L
  # The handler is registered before any state changes, and restores the saved
  # depth instead of decrementing it, so an interrupt anywhere in here can't
  # leave the counter (and with it "outermost") wrong for the session.
  scope <- NULL
  on.exit({
    if (!is.null(scope)) gpu_scope_close(scope, NULL)
    state$depth <- depth
  }, add = TRUE)
  gpu_call_scope_ensure(sys.nframe())
  state$depth <- depth + 1L
  scope <- gpu_scope_open()

  # Warnings/messages of the first attempt (outermost wrapper only), so the
  # retry can muffle the repeats.
  seen <- character()
  err <- tryCatch({
    value <- if (outermost) {
      withCallingHandlers(
        expr,
        warning = function(w) seen[[length(seen) + 1L]] <<- paste(class(w)[[1L]], conditionMessage(w)),
        message = function(m) seen[[length(seen) + 1L]] <<- paste(class(m)[[1L]], conditionMessage(m))
      )
    } else {
      expr
    }
    gpu_scope_close(scope, value)
    scope <- NULL
    return(value)
  }, error = function(e) e)
  gpu_scope_close(scope, NULL)
  scope <- NULL

  # A table restored from disk has no GPU data: its own error, never retried or
  # reworded (the classed error passes the outer wrappers)
  if (is_table_gone_error(err)) {
    table_gone_abort(parent.frame())
  }
  if (inherits(err, "cuplyr_error_table_invalid")) stop(err)
  # A sticky CUDA error is raised at once, by the innermost wrapper (the
  # classed error passes the outer ones): no gc(), no retry
  if (is_gpu_fatal_error(err)) {
    gpu_fatal_abort(op_name, err, parent.frame())
  }
  if (is_gpu_oom_error(err)) {
    if (!outermost) stop(err)
    # (only the retry needs the expression and the caller's frame)
    ex <- substitute(expr)
    env <- parent.frame()
    # Free what the failed attempt left to R's collector, then try once more.
    invisible(gc(full = TRUE))
    try(gpu_gc(aggressive = FALSE), silent = TRUE)
    scope <- gpu_scope_open()
    muffle <- function(c) {
      key <- paste(class(c)[[1L]], conditionMessage(c))
      hit <- match(key, seen)
      if (!is.na(hit)) {
        seen <<- seen[-hit]
        if (inherits(c, "message")) invokeRestart("muffleMessage") else invokeRestart("muffleWarning")
      }
    }
    err <- tryCatch({
      value <- withCallingHandlers(eval(ex, env), warning = muffle, message = muffle)
      gpu_scope_close(scope, value)
      scope <- NULL
      return(value)
    }, error = function(e) e)
    gpu_scope_close(scope, NULL)
    scope <- NULL
    if (is_gpu_fatal_error(err)) {
      gpu_fatal_abort(op_name, err, env)
    }
    if (is_gpu_oom_error(err)) {
      gpu_oom_abort(op_name, err, env)
    }
  }
  if (!reword || !gpu_rewordable(err)) stop(err)
  # Classed so an enclosing wrapper (a multi-step verb around push_op() calls)
  # passes it through instead of wrapping the message twice.
  stop(structure(
    class = c("cuplyr_error_gpu", "simpleError", "error", "condition"),
    list(
      message = paste0("GPU operation '", op_name, "' failed.\n",
                       "Original error: ", conditionMessage(err)),
      call = NULL
    )
  ))
}

# An integer-backed Date/POSIXct (seq.Date(), structure(1L, class = "Date")) with
# double storage, class and tzone kept; anything else as is. The upload dispatches
# on TYPEOF, so this keeps such a column a timestamp on the GPU.
timestamp_as_double <- function(x) {
  if (is.integer(x) && (inherits(x, "Date") || inherits(x, "POSIXct"))) {
    storage.mode(x) <- "double"
  }
  x
}

# union()/setdiff()/intersect() of plain vectors without base's per-call class
# probing (base 4.5+ runs two tryCatch(x[0L]) on every call, and dplyr's generics
# add a dispatch on top): verbs call these dozens of times on short name vectors.
# Same result as base for NULL or a plain atomic vector without dim/class; anything
# else (a factor, a data frame) takes the original call.
is_plain_vector <- function(x) {
  is.null(x) || (is.atomic(x) && is.null(dim(x)) && !is.object(x))
}

set_union <- function(x, y) {
  if (is_plain_vector(x) && is_plain_vector(y)) {
    x <- unique.default(x)
    names(x) <- NULL
    y <- unique.default(y)
    names(y) <- NULL
    return(c(x, y[match(y, x, 0L) == 0L]))
  }
  union(x, y)
}

set_diff <- function(x, y) {
  if (is_plain_vector(x) && is_plain_vector(y)) {
    if (is.null(x)) return(NULL)
    if (length(x) == 0L) {
      names(x) <- NULL
      return(x)
    }
    x <- unique.default(x)
    names(x) <- NULL
    y <- unique.default(y)
    names(y) <- NULL
    return(x[match(x, y, 0L) == 0L])
  }
  setdiff(x, y)
}

set_intersect <- function(x, y) {
  if (is_plain_vector(x) && is_plain_vector(y)) {
    if (is.null(x) || is.null(y)) return(NULL)
    if (length(x) == 0L && typeof(x) == typeof(y)) {
      names(x) <- NULL
      return(x)
    }
    x <- unique.default(x)
    names(x) <- NULL
    y <- unique.default(y)
    names(y) <- NULL
    return(c(x[match(x, y, 0L) > 0L], y[0L]))
  }
  intersect(x, y)
}

# The quosure of an argument nobody gave (mutate()'s `.by`, `.before`, `.after`),
# so a call doesn't pay an enquo() per absent argument.
null_quo <- rlang::new_quosure(NULL, rlang::empty_env())

# rlang::quo_is_null() without the `::` lookup and the S3 round trip: asked on
# every verb call. A quosure's expression is its second element.
quo_is_null_fast <- function(quo) {
  inherits(quo, "quosure") && is.null(.subset2(quo, 2L))
}
