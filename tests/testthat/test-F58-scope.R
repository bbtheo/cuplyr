# F58: release scopes (inst/binding/src/gpu_scope.cpp, R/utils.R). A step scope
# per wrap_gpu_call() records the tables its step creates; a call scope per
# user-level call frees on return what the steps made and the call did not
# return, and never hands what it returns to an enclosing scope.
# test-parity-F58-free.R measures what the verbs free.

use_dplyr("filter", "mutate", "summarise", "arrange", "distinct", "group_by", "group_split",
          "rowwise", "inner_join", "semi_join", "left_join", "compute")

f58_abc <- function() tbl_gpu(data.frame(x = 1:5), lazy = FALSE)

# A fresh table made by a raw GPU op (no wrapper, so it is recorded by
# whatever step scope is innermost).
f58_raw_copy <- function(a) gpu_select(a$ptr, 0L)
f58_raw_values <- function(p) gpu_collect(p, "x")$x

test_that("a released intermediate errors loudly instead of looking empty", {
  skip_if_no_gpu()
  a <- f58_abc()
  id <- gpu_scope_open()
  p <- f58_raw_copy(a)
  gpu_scope_close(id, NULL)
  expect_error(f58_raw_values(p), "released")
  expect_error(gpu_dim(p), "released")
  expect_error(collect(new_tbl_gpu(ptr = p, schema = a$schema)), "released")
  # the input is untouched
  expect_equal(collect(a)$x, 1:5)
})

test_that("a step scope keeps tables reachable from its value: lists, attributes, ALTREP payloads", {
  skip_if_no_gpu()
  a <- f58_abc()
  id <- gpu_scope_open()
  p <- lapply(1:4, function(i) f58_raw_copy(a))
  dropped <- f58_raw_copy(a)
  # one in an attribute (a list_of's ptype), one behind a vec_proxy() row-handle
  # vector (an ALTREP whose payload holds its source table)
  handles <- gpu_handle_src(1L, 5, list(ptr = p[[4]]))
  with_attr <- list()
  attr(with_attr, "first") <- 1L
  attr(with_attr, "ptype") <- list(ptr = p[[3]])
  # a factor with deferred-string levels: a dotted pairlist inside an ALTREP
  lv <- factor(1:3, levels = 1:4)
  gpu_scope_close(id, list(lv, list(p[[1]]), with_attr, list(p[[2]]), handles))
  for (i in 1:4) expect_equal(f58_raw_values(p[[i]]), 1:5, info = i)
  expect_error(f58_raw_values(dropped), "released")
})

test_that("step scopes nest: a kept table moves to the scope below", {
  skip_if_no_gpu()
  a <- f58_abc()
  outer <- gpu_scope_open()
  inner <- gpu_scope_open()
  p <- f58_raw_copy(a)
  gpu_scope_close(inner, p)
  expect_equal(f58_raw_values(p), 1:5)
  gpu_scope_close(outer, NULL)
  expect_error(f58_raw_values(p), "released")
  expect_identical(gpu_scope_depth(), 0L)
})

test_that("a failing wrapped call leaves no scope open", {
  skip_if_no_gpu()
  expect_error(wrap_gpu_call("x", stop("boom")), "boom")
  expect_identical(gpu_scope_depth(), 0L)
  expect_identical(gpu_wrap_state$depth, 0L)
  a <- f58_abc()
  expect_error(left_join(a, a, by = "nope"))
  expect_identical(gpu_scope_depth(), 0L)
})

test_that("an unclosed inner scope is closed with the outer one; an unknown id is a no-op", {
  skip_if_no_gpu()
  a <- f58_abc()
  outer <- gpu_scope_open()
  inner <- gpu_scope_open()  # never closed (as after an interrupt)
  p <- f58_raw_copy(a)
  gpu_scope_close(outer, NULL)
  expect_identical(gpu_scope_depth(), 0L)
  expect_error(f58_raw_values(p), "released")
  expect_no_error(gpu_scope_close(inner, NULL))
  expect_equal(collect(a)$x, 1:5)
})

test_that("a call scope left open above a closing scope stops tracking, releases nothing", {
  skip_if_no_gpu()
  a <- f58_abc()
  outer <- gpu_scope_open()
  # a call scope whose close never ran (its call returned `p` to the user)
  frame <- new.env()
  gpu_call_scope_open(frame)
  step <- gpu_scope_open()
  p <- f58_raw_copy(a)
  gpu_scope_close(step, p)  # p moves to the call scope
  # an interrupted step of a later call, left open above it
  gpu_scope_open()
  dropped <- f58_raw_copy(a)
  gpu_scope_close(outer, NULL)
  expect_identical(gpu_scope_depth(), 0L)
  expect_equal(f58_raw_values(p), 1:5)
  expect_error(f58_raw_values(dropped), "released")
  # its own close, should it run late, is a no-op
  expect_no_error(gpu_call_scope_exit(frame, NULL))
  expect_equal(f58_raw_values(p), 1:5)
})

test_that("a subtree shared many times in a returned value is walked once", {
  skip_if_no_gpu()
  a <- f58_abc()
  id <- gpu_scope_open()
  p <- f58_raw_copy(a)
  dropped <- f58_raw_copy(a)
  # 2^30 paths to `p`: seconds without the visited set, microseconds with it
  shared <- list(p)
  for (i in 1:30) shared <- list(shared, shared)
  elapsed <- system.time(gpu_scope_close(id, shared))[["elapsed"]]
  if (timing_enabled()) expect_lt(elapsed, 1)
  expect_equal(f58_raw_values(p), 1:5)
  expect_error(f58_raw_values(dropped), "released")
})

test_that("a table deep inside a returned value (a long lazy plan) is kept", {
  skip_if_no_gpu()
  a <- f58_abc()
  id <- gpu_scope_open()
  p <- f58_raw_copy(a)
  deep <- list(p)
  for (i in 1:500) deep <- list(deep)
  gpu_scope_close(id, deep)
  expect_equal(f58_raw_values(p), 1:5)
})

test_that("scope ids are doubles that never repeat", {
  skip_if_no_binding()
  id1 <- gpu_scope_open()
  id2 <- gpu_scope_open()
  gpu_scope_close(id1, NULL)
  expect_type(id1, "double")
  expect_gt(id2, id1)
  expect_identical(gpu_scope_depth(), 0L)
})

# --- Ownership: what a user-level call returns is the user's ---

test_that("a verb's result is never freed by a scope around it", {
  skip_if_no_gpu()
  a <- f58_abc()
  # an enclosing step scope (as when user code runs inside a GPU step)
  id <- gpu_scope_open()
  t <- mutate(a, y = x + 1L)
  u <- tbl_gpu(data.frame(x = 6:7), lazy = FALSE)
  gpu_scope_close(id, NULL)
  expect_equal(collect(t)$y, 2:6)
  expect_equal(collect(u)$x, 6:7)
})

test_that("tables user code makes through base callbacks or its own helpers stay valid", {
  skip_if_no_gpu()
  df <- data.frame(k = 1:6, x = c(1, 2, 3, 4, 5, 6))
  a <- tbl_gpu(df, lazy = FALSE)
  la <- tbl_gpu(df, lazy = TRUE)
  # lapply() from user code: each compute() is a user-level call
  outs <- lapply(list(filter(la, x > 2), filter(la, x < 5)), compute)
  invisible(gc(full = TRUE))
  expect_equal(collect(outs[[1]])$x, c(3, 4, 5, 6))
  expect_equal(collect(outs[[2]])$x, c(1, 2, 3, 4))
  # Reduce() with a user function: the step results belong to the user too
  dims <- list(data.frame(k = 1:6, v1 = 6:1), data.frame(k = 2:5, v2 = 1:4))
  join <- function(acc, d) inner_join(acc, d, by = "k")
  expect_collects(Reduce(join, lapply(dims, tbl_gpu, lazy = FALSE), a), Reduce(join, dims, df))
  # a table built by a user function called from mutate() and from a join's
  # `y` argument while the verb runs
  made <- new.env()
  helper <- function(n) {
    made[[as.character(n)]] <- tbl_gpu(data.frame(k = seq_len(n)), lazy = FALSE)
    n
  }
  m <- mutate(a, z = x + helper(3L))
  sj <- semi_join(a, made[[as.character(helper(4L))]], by = "k")
  expect_equal(collect(made[["3"]])$k, 1:3)
  expect_equal(collect(made[["4"]])$k, 1:4)
  expect_equal(collect(m)$z, df$x + 3)
  expect_equal(collect(sj)$k, 1:4)
})

test_that("group_split() keeps the ptype it returns in an attribute", {
  skip_if_no_gpu()
  a <- tbl_gpu(data.frame(g = c(1L, 1L, 2L), x = c(1, 2, 3)), lazy = FALSE)
  parts <- group_split(group_by(a, g))
  ptype <- attr(parts, "ptype")
  invisible(gc(full = TRUE))
  expect_equal(nrow(collect(ptype)), 0L)
  expect_equal(collect(parts[[2]])$x, 3)
})

test_that("vctrs on lazy tables keeps the computed sources it proxies", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 2, 3, 4))
  la <- filter(tbl_gpu(df, lazy = TRUE), x > 1)
  expect_equal(collect(vctrs::vec_c(la, la))$x, c(2, 3, 4, 2, 3, 4))
  expect_equal(collect(vctrs::vec_slice(la, c(3L, 1L)))$x, c(4, 2))
})

# --- wrap_gpu_call() rewords what the GPU layer raised, and nothing else ---

test_that("a condition R code classed on purpose passes through every wrap unchanged", {
  skip_if_no_binding()
  for (cls in c("cuplyr_summarise_rerun", "cuplyr_error_rowwise_retype", "dplyr_error_join",
                "some_future_cuplyr_class")) {
    err <- expect_error(
      wrap_gpu_call("op", rlang::abort("deliberate", class = cls)),
      class = cls
    )
    expect_identical(conditionMessage(err), "deliberate")
    expect_false(inherits(err, "cuplyr_error_gpu"))
  }
  expect_error(
    wrap_gpu_call("outer", wrap_gpu_call("inner", rlang::abort("x", class = "mine"))),
    class = "mine"
  )
})

test_that("C++ exceptions and plain stop() are reworded; the message is kept", {
  skip_if_no_binding()
  cpp <- structure(class = c("cudf::logic_error", "C++Error", "error", "condition"),
                   list(message = "bad column", call = NULL))
  err <- expect_error(wrap_gpu_call("op", stop(cpp)), class = "cuplyr_error_gpu")
  expect_match(conditionMessage(err), "GPU operation 'op' failed", fixed = TRUE)
  expect_match(conditionMessage(err), "bad column", fixed = TRUE)
  err <- expect_error(wrap_gpu_call("op", stop("plain")), class = "cuplyr_error_gpu")
  expect_match(conditionMessage(err), "plain", fixed = TRUE)
})

test_that("an R condition that merely mentions out of memory is not retried", {
  skip_if_no_binding()
  k <- 0L
  expect_error(
    wrap_gpu_call("op", {
      k <- k + 1L
      rlang::abort("the allocator is out of memory", class = "not_a_gpu_error")
    }),
    class = "not_a_gpu_error"
  )
  expect_identical(k, 1L)
})

test_that("summarise() still reruns an integer-overflowing window sum on the CPU", {
  skip_if_no_gpu()
  M <- .Machine$integer.max
  d <- data.frame(g = c(1, 1, 2, 2), x = c(M - 5L, 5L, 1L, 2L))
  # dplyr warns about the integer overflow of the other group; so does the rerun
  whole <- function(t) summarise(t, m = max(x * sum(x)))
  by_g <- function(t) summarise(t, m = max(x * sum(x)), .by = g)
  suppressWarnings(for (lazy in c(FALSE, TRUE)) {
    expect_collects(whole(tbl_gpu(d, lazy = lazy)), whole(d))
    expect_collects(by_g(tbl_gpu(d, lazy = lazy)), by_g(d))
  })
})

test_that("the lazy rowwise retype error keeps its class", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  lazy <- tbl_gpu(tibble::tibble(a = integer(), b = integer()), lazy = TRUE)
  expect_error(collect(mutate(rowwise(lazy), m = max(c(a, b)))),
               class = "cuplyr_error_rowwise_retype")
})

test_that("an OOM that survives the retry is not swallowed by a rowwise CPU rerun", {
  skip_if_no_gpu()
  withr::defer(gpu_oom_inject(0L))
  df <- data.frame(a = 1:20, b = 20:1)
  rw <- rowwise(tbl_gpu(df, lazy = FALSE))
  gpu_oom_inject(3L)
  expect_error(mutate(rw, m = max(c(a, b))), class = "cuplyr_error_gpu_oom")
  gpu_oom_inject(0L)
  expect_collects(mutate(rw, m = max(c(a, b))), mutate(rowwise(df), m = max(c(a, b))))
})

# A warning raised in one node of a plan whose later node runs out of memory:
# the retry runs the first node again, and its warning must not reach the user
# twice. The OOM is armed from the warning handler, so it hits the step that is
# already running.
f58_arm_on_first_warning <- function(f) {
  n_warn <- 0L
  armed <- FALSE
  res <- withCallingHandlers(f(), warning = function(w) {
    n_warn <<- n_warn + 1L
    if (!armed) {
      armed <<- TRUE
      gpu_oom_inject(1L)
    }
    invokeRestart("muffleWarning")
  })
  list(res = res, n_warn = n_warn, remaining = gpu_oom_inject_remaining())
}

test_that("a retried step does not signal its first attempt's warnings again", {
  skip_if_no_gpu()
  withr::defer(gpu_oom_inject(0L))
  df <- data.frame(x = c(4, 3, 2, 1), k = c(1L, 2L, 3L, 4L))
  big <- 2147483647L
  check <- function(x, pipeline) {
    out <- f58_arm_on_first_warning(function() pipeline(x))
    gpu_oom_inject(0L)
    expect_identical(out$remaining, 0L)
    expect_identical(out$n_warn, 1L)
    expect_collects(out$res, suppressWarnings(pipeline(df)))
  }
  # one GPU step (compute()) running a mutate node that overflows, then an
  # arrange node that allocates
  check(tbl_gpu(df, lazy = TRUE), function(d) compute(arrange(mutate(d, y = k * big), x)))
  # an eager multi-step verb: the computed key's step warns, a later step OOMs
  check(tbl_gpu(df, lazy = FALSE), function(d) distinct(d, kk = k * big))
})

test_that("compute() passes lowering errors through unworded, and still retries an OOM", {
  skip_if_no_binding()
  err <- expect_error(wrap_gpu_call("compute", reword = FALSE, stop("lowering said no")))
  expect_identical(class(err), c("simpleError", "error", "condition"))
  expect_identical(conditionMessage(err), "lowering said no")
  k <- 0L
  out <- wrap_gpu_call("compute", reword = FALSE, {
    k <- k + 1L
    if (k == 1L) stop("std::bad_alloc: out_of_memory")
    "ok"
  })
  expect_identical(out, "ok")
  expect_identical(k, 2L)
})

test_that("a fallback notice raised as an error is not worded as a GPU failure", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  a <- tbl_gpu(data.frame(x = 1:4, g = c(1L, 1L, 2L, 2L)), lazy = FALSE)
  err <- expect_error(filter(a, x > mean(vapply(x, function(z) z, numeric(1)))),
                      class = "cuplyr_error_fallback")
  expect_match(conditionMessage(err), "^cuplyr: ")
})
