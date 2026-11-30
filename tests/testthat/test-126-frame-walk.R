# The frame walk of wrap_gpu_call() (gpu_entry_frame() / gpu_frame_kind(),
# R/utils.R) must name the same user-level call as F58's original algorithm,
# whatever the stack: the search for a closure's maker is now C++
# (gpu_frame_find()), and this compares the whole walk with the old loop.

# ---- the original algorithm, kept as the reference -------------------------
ref_frame_kind <- function(p, ns, frames = sys.frames(), env = environment(sys.function(p))) {
  repeat {
    if (is.null(env)) {
      return(0L)
    }
    if (identical(env, ns)) {
      return(1L)
    }
    if (identical(env, .BaseNamespaceEnv)) {
      return(2L)
    }
    if (identical(env, .GlobalEnv)) {
      return(0L)
    }
    q <- 0L
    for (j in rev(seq_len(p - 1L))) {
      if (identical(frames[[j]], env)) {
        q <- j
        break
      }
    }
    if (q == 0L) {
      return(0L)
    }
    p <- q
    env <- environment(sys.function(p))
  }
}

ref_entry_frame <- function(n) {
  ns <- asNamespace("cuplyr")
  parents <- sys.parents()
  delayedAssign("frames", sys.frames())
  entry <- n
  i <- n
  repeat {
    p <- parents[[i]]
    if (p <= 0L || p >= i) {
      return(entry)
    }
    env <- environment(sys.function(p))
    kind <- if (identical(env, ns)) {
      1L
    } else if (identical(env, .BaseNamespaceEnv)) {
      2L
    } else {
      ref_frame_kind(p, ns, frames, env)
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

# What both walks answer from the frame that calls it: the entry frame, and the
# kind of every frame below. A probe lives in cuplyr's namespace, like the code
# that calls wrap_gpu_call().
# (a closure of cuplyr's namespace sees none of this file's names, so the
# reference functions are embedded by value)
ns_fn <- function(body, env = asNamespace("cuplyr")) {
  f <- function() NULL
  body(f) <- body
  environment(f) <- env
  f
}
probe <- ns_fn(bquote({
  n <- sys.nframe()
  ns <- asNamespace("cuplyr")
  frames <- sys.frames()
  kinds_new <- vapply(seq_len(n - 1L), function(p) cuplyr:::gpu_frame_kind(p, ns, frames), integer(1))
  kinds_ref <- vapply(seq_len(n - 1L), function(p) .(ref_frame_kind)(p, ns, frames), integer(1))
  list(
    entry_new = cuplyr:::gpu_entry_frame(n),
    entry_ref = .(ref_entry_frame)(n),
    kinds_new = kinds_new, kinds_ref = kinds_ref,
    n = n
  )
}))
# cuplyr code that calls the probe, and cuplyr code one level further out
inner_ns <- ns_fn(bquote(.(probe)()))
outer_ns <- ns_fn(bquote(.(inner_ns)()))
# cuplyr code that calls back through a base closure
lapply_ns <- ns_fn(bquote(lapply(1:2, function(i) .(probe)())[[2L]]))
reduce_ns <- ns_fn(bquote(Reduce(function(a, b) .(probe)(), 1:2)))

expect_same_walk <- function(res) {
  expect_identical(res$entry_new, res$entry_ref)
  expect_identical(res$kinds_new, res$kinds_ref)
  invisible(res)
}

test_that("the C++ frame search finds the highest running frame below p", {
  skip_if_no_binding()
  f <- function() {
    e <- environment()
    g <- function() {
      list(
        found = cuplyr:::gpu_frame_find(e, sys.frames(), sys.nframe()),
        self = cuplyr:::gpu_frame_find(environment(), sys.frames(), sys.nframe()),
        nope = cuplyr:::gpu_frame_find(new.env(), sys.frames(), sys.nframe()),
        first = cuplyr:::gpu_frame_find(e, sys.frames(), 1L)
      )
    }
    list(g(), me = sys.nframe())
  }
  r <- f()
  expect_identical(r[[1]]$found, r$me)
  expect_identical(r[[1]]$self, 0L)   # the search is below p, so frame p itself is not found
  expect_identical(r[[1]]$nope, 0L)
  expect_identical(r[[1]]$first, 0L)
})

test_that("the walk matches the original: top level and test_that", {
  skip_if_no_binding()
  expect_same_walk(probe())
  expect_same_walk(inner_ns())
  expect_same_walk(outer_ns())
  res <- outer_ns()
  # nested cuplyr code works for the outermost cuplyr call
  expect_lt(res$entry_new, res$n - 1L)
})

test_that("the walk matches the original: closures and base closures", {
  skip_if_no_binding()
  # a user closure calling cuplyr code, called by lapply()
  expect_same_walk(lapply(1:2, function(i) inner_ns())[[1L]])
  # a user closure made by a function that is still running
  maker_running <- function() {
    g <- function() inner_ns()
    g()
  }
  expect_same_walk(maker_running())
  res_l <- (function() lapply(1:3, function(i) inner_ns()))()
  for (r in res_l) expect_same_walk(r)
  # a closure whose maker has returned
  make <- function() function() inner_ns()
  returned <- make()
  expect_same_walk(returned())
  expect_same_walk((function() returned())())
  # cuplyr code that calls back through lapply()/Reduce()
  expect_same_walk(lapply_ns())
  expect_same_walk(reduce_ns())
  expect_same_walk((function() lapply_ns())())
  # Map / do.call (base closures in between)
  expect_same_walk(Map(function(a) inner_ns(), 1L)[[1L]])
  expect_same_walk(do.call(inner_ns, list()))
  expect_same_walk(do.call(outer_ns, list()))
})

test_that("the walk matches the original: data masks and eval()", {
  skip_if_no_binding()
  expect_same_walk(eval(quote(inner_ns()), new.env()))
  expect_same_walk(eval(quote(inner_ns()), list(a = 1), environment()))
  mask <- rlang::new_data_mask(rlang::env(a = 1))
  expect_same_walk(rlang::eval_tidy(quote(inner_ns()), mask, env = environment()))
  expect_same_walk(rlang::eval_tidy(rlang::quo(inner_ns()), data = list(a = 1)))
  expect_same_walk(local(inner_ns()))
  expect_same_walk(withCallingHandlers(inner_ns(), warning = function(w) NULL))
  expect_same_walk(tryCatch(outer_ns(), error = function(e) NULL))
  # a verb called inside a data mask of a verb: user code, a new entry
  res <- eval(quote(inner_ns()), list(a = 1))
  expect_same_walk(res)
  # a function evaluated in the frame of its caller
  g <- function() eval(quote(inner_ns()), parent.frame())
  expect_same_walk(g())
  expect_same_walk((function() g())())
})

test_that("the walk matches the original: purrr-style closures", {
  skip_if_no_binding()
  skip_if_not_installed("purrr")
  res <- purrr::map(1:2, function(i) inner_ns())
  for (r in res) expect_same_walk(r)
  res <- purrr::map(1:2, ~ outer_ns())
  for (r in res) expect_same_walk(r)
  expect_same_walk(purrr::reduce(1:2, function(a, b) inner_ns(), .init = NULL))
})

test_that("the walk matches the original: a closure from a loaded namespace's own env", {
  skip_if_no_binding()
  # a closure of the namespace's child (like a test env under load_all())
  child <- new.env(parent = asNamespace("cuplyr"))
  f <- ns_fn(bquote(.(inner_ns)()), child)
  expect_same_walk(f())
  expect_same_walk(lapply(1:2, function(i) f())[[1L]])
  # a closure of the global environment, and of another package's namespace
  g <- ns_fn(bquote(.(inner_ns)()), globalenv())
  expect_same_walk(g())
  h <- ns_fn(bquote(.(inner_ns)()), asNamespace("stats"))
  expect_same_walk(h())
  # deep stack: the maker is far below the closure
  deep <- function(k) if (k == 0L) inner_ns() else deep(k - 1L)
  expect_same_walk(deep(60L))
  mk <- function() {
    cl <- function() deep(30L)
    cl()
  }
  expect_same_walk(mk())
})
