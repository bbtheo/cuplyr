# F58: the OOM safety net.
# - wrap_gpu_call(), which every eager GPU entry point goes through, retries an
#   out-of-memory failure exactly once, after one gc() + gpu_gc(). A second OOM
#   raises `cuplyr_error_gpu_oom`, which says so and keeps the original text.
# - It retries nothing else and never loops: a nested wrap that already gave up
#   passes its error through, and a warning of the failed attempt is signalled once.
# - gpu_oom_inject(n) makes the next `n` RMM device allocations throw
#   rmm::out_of_memory (0 disarms). One failed attempt consumes one, so after
#   gpu_oom_inject(3) a call that retries once and gives up leaves 1.

use_dplyr("filter", "mutate", "summarise", "group_by", "arrange", "desc", "left_join", "distinct",
          "slice", "slice_sample", "union", "compute", "row_number", "n")

f58_oom_condition <- function() {
  structure(
    class = c("rmm::out_of_memory", "C++Error", "error", "condition"),
    list(message = paste("std::bad_alloc: out_of_memory: RMM failure at: arena.hpp:42:",
                         "Maximum pool size exceeded"),
         call = NULL)
  )
}

# --- wrap_gpu_call(): retry policy (no GPU needed) ---

test_that("a non-OOM error is not retried and keeps its message", {
  skip_if_no_binding()
  k <- 0L
  err <- expect_error(
    wrap_gpu_call("op", {
      k <- k + 1L
      stop("boom: a cudf logic error")
    }),
    "boom: a cudf logic error"
  )
  expect_identical(k, 1L)
  expect_false(inherits(err, "cuplyr_error_gpu_oom"))
})

test_that("an OOM is retried once and the retry's value is returned", {
  skip_if_no_binding()
  k <- 0L
  out <- wrap_gpu_call("op", {
    k <- k + 1L
    if (k == 1L) stop(f58_oom_condition())
    "ok"
  })
  expect_identical(out, "ok")
  expect_identical(k, 2L)
})

test_that("an OOM recognised by its message only (plain error class) is retried", {
  skip_if_no_binding()
  k <- 0L
  out <- wrap_gpu_call("op", {
    k <- k + 1L
    if (k == 1L) stop("std::bad_alloc: cudaErrorMemoryAllocation: out of memory")
    1
  })
  expect_identical(out, 1)
  expect_identical(k, 2L)
})

test_that("a second OOM raises cuplyr_error_gpu_oom after exactly two attempts", {
  skip_if_no_binding()
  k <- 0L
  err <- expect_error(
    wrap_gpu_call("filter", {
      k <- k + 1L
      stop(f58_oom_condition())
    }),
    class = "cuplyr_error_gpu_oom"
  )
  expect_identical(k, 2L)
  msg <- conditionMessage(err)
  expect_match(msg, "retr", ignore.case = TRUE)
  expect_match(msg, "garbage collection|gc\\(\\)|gpu_gc\\(\\)", ignore.case = TRUE)
  expect_match(msg, "Maximum pool size exceeded", fixed = TRUE)
  expect_match(msg, "filter", fixed = TRUE)
})

test_that("garbage is collected before the retry", {
  skip_if_no_binding()
  finalized <- FALSE
  local({
    e <- new.env()
    reg.finalizer(e, function(e) finalized <<- TRUE)
    NULL
  })
  seen_at_retry <- NA
  k <- 0L
  wrap_gpu_call("op", {
    k <- k + 1L
    if (k == 1L) stop(f58_oom_condition())
    seen_at_retry <- finalized
    NULL
  })
  expect_true(seen_at_retry)
})

test_that("a nested wrap that already gave up is not retried again (no loop)", {
  skip_if_no_binding()
  k <- 0L
  expect_error(
    wrap_gpu_call("outer", {
      wrap_gpu_call("inner", {
        k <- k + 1L
        stop(f58_oom_condition())
      })
    }),
    class = "cuplyr_error_gpu_oom"
  )
  expect_identical(k, 2L)
})

test_that("a warning from the failed attempt is not signalled twice", {
  skip_if_no_binding()
  k <- 0L
  n_warn <- 0L
  out <- withCallingHandlers(
    wrap_gpu_call("op", {
      k <- k + 1L
      warning("NAs produced by integer overflow", call. = FALSE)
      if (k == 1L) stop(f58_oom_condition())
      "done"
    }),
    warning = function(w) {
      n_warn <<- n_warn + 1L
      invokeRestart("muffleWarning")
    }
  )
  expect_identical(out, "done")
  expect_identical(k, 2L)
  expect_identical(n_warn, 1L)
})

test_that("passthrough classes are still not reworded or retried", {
  skip_if_no_binding()
  k <- 0L
  expect_error(
    wrap_gpu_call("op", {
      k <- k + 1L
      rlang::abort("overflow", class = "cuplyr_error_sum_overflow")
    }),
    class = "cuplyr_error_sum_overflow"
  )
  expect_identical(k, 1L)
})

# --- End to end, with OOMs injected at the RMM allocator ---

f58_df <- function(n = 2000L) {
  set.seed(58)
  x <- runif(n)
  x[c(5, 50)] <- NA
  data.frame(
    g = sample.int(7L, n, replace = TRUE),
    k = sample.int(50L, n, replace = TRUE),
    x = x,
    s = sprintf("s%02d", sample.int(20L, n, replace = TRUE)),
    stringsAsFactors = FALSE
  )
}

f58_dfy <- function() {
  set.seed(59)
  data.frame(k = 1:40, v = runif(40))
}

f58_disarm <- function(env = parent.frame()) {
  withr::defer(gpu_oom_inject(0L), envir = env)
}

# `call()` absorbs one injected OOM, and raises cuplyr_error_gpu_oom on a
# persistent one after exactly one retry. Returns the first call's value.
f58_expect_retry <- function(call, label) {
  gpu_oom_inject(1L)
  res <- call()
  expect_identical(gpu_oom_inject_remaining(), 0L, label = paste(label, "remaining"))
  gpu_oom_inject(3L)
  expect_error(call(), class = "cuplyr_error_gpu_oom", label = label)
  expect_identical(gpu_oom_inject_remaining(), 1L, label = paste(label, "remaining"))
  gpu_oom_inject(0L)
  res
}

f58_cases <- list(
  filter = function(a, b) filter(a, x > 0.5, g != 3L),
  mutate = function(a, b) mutate(a, y = x * 2 + k),
  mutate_window = function(a, b) {
    mutate(group_by(a, g), r = row_number(), m = x - mean(x, na.rm = TRUE))
  },
  summarise = function(a, b) summarise(group_by(a, g), m = mean(x, na.rm = TRUE), n = n()),
  arrange = function(a, b) arrange(a, g, desc(x)),
  left_join = function(a, b) left_join(a, b, by = "k"),
  distinct = function(a, b) distinct(a, g, k),
  slice = function(a, b) slice(a, c(10:20, 400L)),
  bind_rows = function(a, b) dplyr::bind_rows(a, a)
)

test_that("every eager verb retries an injected OOM once, then raises cuplyr_error_gpu_oom", {
  skip_if_no_gpu()
  f58_disarm()
  df <- f58_df()
  dfy <- f58_dfy()
  a <- tbl_gpu(df, lazy = FALSE)
  b <- tbl_gpu(dfy, lazy = FALSE)
  for (name in names(f58_cases)) {
    verb <- f58_cases[[name]]
    expect_collects(f58_expect_retry(function() verb(a, b), name), verb(df, dfy), info = name)
  }
  # Nothing the user holds was freed or changed by the failed attempts.
  expect_collects(a, df)
  expect_collects(b, dfy)
  expect_collects(filter(a, x > 0.5), filter(df, x > 0.5))
})

test_that("the upload in tbl_gpu() is covered", {
  skip_if_no_gpu()
  f58_disarm()
  df <- f58_df()
  expect_collects(f58_expect_retry(function() tbl_gpu(df, lazy = FALSE), "tbl_gpu()"), df)
})

test_that("compute() of a lazy pipeline is covered, and the lazy input survives", {
  skip_if_no_gpu()
  f58_disarm()
  df <- f58_df()
  dfy <- f58_dfy()
  la <- tbl_gpu(df, lazy = TRUE)
  lb <- tbl_gpu(dfy, lazy = TRUE)
  pipe <- function(x, y) {
    x |> filter(x > 0.2) |> mutate(z = x + k) |> left_join(y, by = "k") |> arrange(z)
  }
  res <- f58_expect_retry(function() compute(pipe(la, lb)), "compute()")
  expect_collects(res, pipe(df, dfy))

  # collect() of the lazy plan runs it too.
  gpu_oom_inject(1L)
  out <- collect(pipe(la, lb))
  gpu_oom_inject(0L)
  expect_equal(tibble::as_tibble(out), tibble::as_tibble(pipe(df, dfy)))

  expect_collects(la, df)
  expect_collects(pipe(la, lb), pipe(df, dfy))
})

test_that("no OOM: injection disarmed means nothing is consumed or retried", {
  skip_if_no_gpu()
  df <- f58_df()
  a <- tbl_gpu(df, lazy = FALSE)
  gpu_oom_inject(0L)
  expect_identical(gpu_oom_inject_remaining(), 0L)
  expect_collects(arrange(a, x), arrange(df, x))
})

test_that("GPU work outside the node pipeline is covered too", {
  skip_if_no_gpu()
  f58_disarm()
  df <- f58_df()
  a <- tbl_gpu(df, lazy = FALSE)

  # slice_sample(): the rows are drawn once, so a retried call returns what the
  # seed gives without an OOM and leaves the RNG where it would have.
  draw <- function() {
    set.seed(7)
    list(rows = slice_sample(a, n = 5), next_draw = runif(1))
  }
  want <- draw()
  got <- f58_expect_retry(draw, "slice_sample()")
  expect_identical(got$next_draw, want$next_draw)
  expect_collects(got$rows, collect(want$rows))

  # A set operation that aligns column types (INT32 with FLOAT64).
  di <- data.frame(x = c(1L, 2L, 700L))
  dd <- data.frame(x = c(2, 3.5))
  bi <- tbl_gpu(di, lazy = FALSE)
  bd <- tbl_gpu(dd, lazy = FALSE)
  expect_collects(f58_expect_retry(function() union(bi, bd), "union()"), union(di, dd))

  # summarise() of a `.drop = FALSE` grouping with an empty group.
  df2 <- data.frame(f = factor(c("a", "a", "c"), levels = c("a", "b", "c")), x = c(1, 2, 5))
  t2 <- tbl_gpu(df2, lazy = FALSE)
  empty_group <- function(d) summarise(group_by(d, f, .drop = FALSE), n = n(), s = sum(x))
  expect_collects(f58_expect_retry(function() empty_group(t2), "summarise()"), empty_group(df2))

  expect_collects(a, df)
})
