# #245: follow-ups after read_csv_gpu() (#226).
#
# 1. A sticky CUDA error (an illegal memory access, a kernel launch failure:
#    the CUDA context stays broken until R restarts) is its own error,
#    `cuplyr_error_gpu_fatal` (also a `cuplyr_error_gpu`, never a
#    `cuplyr_error_gpu_oom`), raised at once without the out-of-memory retry,
#    with a message that says to restart R. No real fault is caused here: the
#    errors are the conditions libcudf and RMM raise after one, signalled by
#    hand or from a mocked GPU step.
# 2. read_csv_gpu(col_names = FALSE, n_max = 0) is a 0 x 0 table, as readr's.
# 3. The end-of-file quote check (csv_check_tail()) scans a file whose last byte
#    is a quote once per file version: its result is kept per path and reused
#    while the file's size and modification time are unchanged. The scan itself
#    is csv_tail_opens_field(), counted here through a mock.

# -----------------------------------------------------------------------------
# Conditions as libcudf, RMM and Rcpp raise them after a sticky CUDA error
# -----------------------------------------------------------------------------

h245_cpp_error <- function(class, msg) {
  structure(class = c(class, "C++Error", "error", "condition"), list(message = msg, call = NULL))
}

# libcudf's check after the faulting kernel
h245_fatal_700 <- function() {
  h245_cpp_error(
    "cudf::fatal_cuda_error",
    paste0("Fatal CUDA error encountered at: /tmp/conda-bld-output/bld/rattler-build_libcudf/work/cpp/include/",
           "cudf/detail/utilities/cuda.hpp:64: 700 cudaErrorIllegalAddress an illegal memory access was encountered")
  )
}

# every allocation afterwards (what tbl_gpu() of a new data frame got in #226)
h245_bad_alloc_700 <- function() {
  h245_cpp_error(
    "rmm::bad_alloc",
    paste0("std::bad_alloc: CUDA error (failed to allocate 12 bytes) at: /tmp/conda-bld-output/bld/",
           "rattler-build_librmm/work/cpp/src/mr/cuda_async_view_memory_resource.cpp:43: ",
           "cudaErrorIllegalAddress an illegal memory access was encountered")
  )
}

h245_launch_719 <- function() {
  h245_cpp_error(
    "cudf::cuda_error",
    "CUDA error encountered at: /src/cudf/cpp/src/x.cu:12: 719 cudaErrorLaunchFailure unspecified launch failure"
  )
}

h245_misaligned_716 <- function() {
  simpleError(
    "CUDA error encountered at: /src/cudf/cpp/src/y.cu:40: 716 cudaErrorMisalignedAddress misaligned address"
  )
}

# a CUDA error that does not break the context
h245_invalid_value <- function() {
  h245_cpp_error(
    "cudf::cuda_error",
    "CUDA error encountered at: /src/cudf/cpp/src/z.cu:7: 1 cudaErrorInvalidValue invalid argument"
  )
}

h245_oom <- function() {
  h245_cpp_error("rmm::out_of_memory", "std::bad_alloc: out_of_memory: RMM failure at: arena.hpp:42: Maximum pool size exceeded")
}

# The checks every sticky-error report must pass: its classes, a message that
# names the CUDA error and says to restart R, and none of the out-of-memory
# advice (freeing tables can't help).
h245_expect_fatal <- function(err, code = "cudaErrorIllegalAddress") {
  expect_s3_class(err, "cuplyr_error_gpu_fatal")
  expect_s3_class(err, "cuplyr_error_gpu")
  expect_false(inherits(err, "cuplyr_error_gpu_oom"))
  expect_false(inherits(err, "cuplyr_error_csv"))
  expect_false(inherits(err, "cuplyr_error_parquet"))
  msg <- conditionMessage(err)
  expect_match(msg, "restart R", ignore.case = TRUE)
  expect_match(msg, code, fixed = TRUE)
  expect_no_match(msg, "ran out of device memory", fixed = TRUE)
  expect_no_match(msg, "gpu_gc()", fixed = TRUE)
}

# Evaluate `expr`, which must fail; returns the error and the number of
# warnings it signalled.
h245_catch <- function(expr) {
  n_warn <- 0L
  err <- withCallingHandlers(
    tryCatch({
      expr
      NULL
    }, error = function(e) e),
    warning = function(w) {
      n_warn <<- n_warn + 1L
      invokeRestart("muffleWarning")
    }
  )
  expect_true(inherits(err, "error"), label = "the call failed")
  list(err = err, warnings = n_warn)
}

# The GPU still works (no mocked error touched the real device).
h245_expect_gpu_alive <- function() {
  expect_identical(nrow(collect(tbl_gpu(data.frame(x = 1:3), lazy = FALSE))), 3L)
}

# -----------------------------------------------------------------------------
# 1. Sticky CUDA errors: wrap_gpu_call()
# -----------------------------------------------------------------------------

test_that("an illegal-address error is cuplyr_error_gpu_fatal at once, not retried as out of memory", {
  skip_if_no_binding()
  # (gpu_gc() is silent on a healthy device: count its calls instead)
  n_gc <- 0L
  local_mocked_bindings(gpu_gc = function(...) {
    n_gc <<- n_gc + 1L
    invisible(NULL)
  })
  for (make in list(h245_fatal_700, h245_bad_alloc_700)) {
    k <- 0L
    got <- h245_catch(wrap_gpu_call("filter", {
      k <- k + 1L
      stop(make())
    }))
    h245_expect_fatal(got$err)
    expect_match(conditionMessage(got$err), "filter", fixed = TRUE)
    # no retry, so no gc()/gpu_gc() before one (whose own failure would warn)
    expect_identical(k, 1L)
    expect_identical(got$warnings, 0L)
  }
  expect_identical(n_gc, 0L)
})

test_that("other sticky CUDA errors are cuplyr_error_gpu_fatal too", {
  skip_if_no_binding()
  k <- 0L
  got <- h245_catch(wrap_gpu_call("op", {
    k <- k + 1L
    stop(h245_launch_719())
  }))
  h245_expect_fatal(got$err, "cudaErrorLaunchFailure")
  expect_identical(k, 1L)

  # a plain error with the same text (the wrapper owns bare stop() errors)
  got <- h245_catch(wrap_gpu_call("op", stop(h245_misaligned_716())))
  h245_expect_fatal(got$err, "cudaErrorMisalignedAddress")
})

test_that("a CUDA error that leaves the context usable is not reported as fatal", {
  skip_if_no_binding()
  k <- 0L
  got <- h245_catch(wrap_gpu_call("op", {
    k <- k + 1L
    stop(h245_invalid_value())
  }))
  expect_s3_class(got$err, "cuplyr_error_gpu")
  expect_false(inherits(got$err, "cuplyr_error_gpu_fatal"))
  expect_false(inherits(got$err, "cuplyr_error_gpu_oom"))
  expect_match(conditionMessage(got$err), "cudaErrorInvalidValue", fixed = TRUE)
  expect_identical(k, 1L)
})

test_that("a real out-of-memory error is still retried once and then cuplyr_error_gpu_oom", {
  skip_if_no_binding()
  k <- 0L
  got <- h245_catch(wrap_gpu_call("op", {
    k <- k + 1L
    stop(h245_oom())
  }))
  expect_s3_class(got$err, "cuplyr_error_gpu_oom")
  expect_false(inherits(got$err, "cuplyr_error_gpu_fatal"))
  expect_identical(k, 2L)
})

test_that("a sticky error in the out-of-memory retry is fatal, not out of memory", {
  skip_if_no_binding()
  k <- 0L
  got <- h245_catch(wrap_gpu_call("op", {
    k <- k + 1L
    if (k == 1L) stop(h245_oom())
    stop(h245_bad_alloc_700())
  }))
  h245_expect_fatal(got$err)
  expect_identical(k, 2L)
})

test_that("a nested wrapper and reword = FALSE pass the fatal error through once", {
  skip_if_no_binding()
  k <- 0L
  got <- h245_catch(wrap_gpu_call("outer", {
    wrap_gpu_call("inner", {
      k <- k + 1L
      stop(h245_fatal_700())
    })
  }))
  h245_expect_fatal(got$err)
  expect_identical(k, 1L)
  # not wrapped a second time by the outer wrapper
  expect_no_match(conditionMessage(got$err), "Original error", fixed = TRUE)
  expect_no_match(conditionMessage(got$err), "outer", fixed = TRUE)

  # compute() wraps with reword = FALSE: a sticky error is still reported as one
  got <- h245_catch(wrap_gpu_call("compute", reword = FALSE, stop(h245_bad_alloc_700())))
  h245_expect_fatal(got$err)
})

# -----------------------------------------------------------------------------
# 1. Sticky CUDA errors: what a user's call raises
# -----------------------------------------------------------------------------

test_that("an eager verb whose GPU step hits a sticky error raises cuplyr_error_gpu_fatal", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1L, 1L, 2L), x = c(1, 2, 3))
  eg <- tbl_gpu(df, lazy = FALSE)
  geg <- group_by(eg, g)
  local({
    local_mocked_bindings(lower_and_execute = function(...) stop(h245_fatal_700()))
    h245_expect_fatal(h245_catch(filter(eg, x > 1))$err)
    h245_expect_fatal(h245_catch(mutate(eg, y = x * 2))$err)
    h245_expect_fatal(h245_catch(summarise(geg, m = mean(x)))$err)
    h245_expect_fatal(h245_catch(arrange(eg, desc(x)))$err)
  })
  h245_expect_gpu_alive()
})

test_that("collect() of a lazy plan that hits a sticky error raises cuplyr_error_gpu_fatal", {
  skip_if_no_gpu()
  lz <- tbl_gpu(data.frame(g = c(1L, 1L, 2L), x = c(1, 2, 3)), lazy = TRUE)
  q <- lz |> filter(x > 1) |> mutate(y = x * 2)
  local({
    local_mocked_bindings(lower_and_execute = function(...) stop(h245_bad_alloc_700()))
    h245_expect_fatal(h245_catch(collect(q))$err)
    h245_expect_fatal(h245_catch(compute(q))$err)
  })
  expect_identical(nrow(collect(q)), 2L)
})

test_that("read_csv_gpu() reports a sticky error as cuplyr_error_gpu_fatal, not as an invalid file", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("a,b", "1,x", "2,y"), f)
  local({
    local_mocked_bindings(gpu_csv_read = function(...) stop(h245_fatal_700()))
    h245_expect_fatal(h245_catch(read_csv_gpu(f, lazy = FALSE))$err)
    h245_expect_fatal(h245_catch(collect(read_csv_gpu(f, lazy = TRUE)))$err)
    # declared types: no guessing parse before the read
    h245_expect_fatal(h245_catch(read_csv_gpu(f, col_types = c(a = "double", b = "character"), lazy = FALSE))$err)
  })
  expect_identical(nrow(collect(read_csv_gpu(f, lazy = FALSE))), 2L)
})

test_that("read_parquet_gpu() reports a sticky error as cuplyr_error_gpu_fatal, not as an invalid file", {
  skip_if_no_gpu()
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(data.frame(a = 1:3, b = c("x", "y", "z")), lazy = FALSE), path)
  local({
    local_mocked_bindings(gpu_parquet_read = function(...) stop(h245_bad_alloc_700()))
    h245_expect_fatal(h245_catch(read_parquet_gpu(path, lazy = FALSE))$err)
    h245_expect_fatal(h245_catch(collect(read_parquet_gpu(path, lazy = TRUE)))$err)
  })
  expect_identical(nrow(collect(read_parquet_gpu(path, lazy = FALSE))), 3L)
})

test_that("cuplyr's own CUDA checks, which name the error only by its text, are fatal too", {
  skip_if_no_gpu()
  # check_cuda() (inst/binding/src/cuda_utils.hpp) words an error with
  # cudaGetErrorString() only: the collect copy of a table made before the fault
  own <- function(what, text) h245_cpp_error("Rcpp::exception", sprintf("CUDA error (%s): %s", what, text))
  eg <- tbl_gpu(data.frame(x = c(1, 2, 3)), lazy = FALSE)
  local({
    local_mocked_bindings(gpu_collect = function(...) stop(own("collect memcpy", "an illegal memory access was encountered")))
    h245_expect_fatal(h245_catch(collect(eg))$err, "illegal memory access")
  })
  local({
    local_mocked_bindings(gpu_collect = function(...) stop(own("collect memcpy", "unspecified launch failure")))
    h245_expect_fatal(h245_catch(collect(eg))$err, "unspecified launch failure")
  })
  # a context-preserving error worded the same way is not fatal
  local({
    local_mocked_bindings(gpu_collect = function(...) stop(own("collect memcpy", "invalid argument")))
    err <- h245_catch(collect(eg))$err
    expect_s3_class(err, "cuplyr_error_gpu")
    expect_false(inherits(err, "cuplyr_error_gpu_fatal"))
  })
  expect_identical(nrow(collect(eg)), 3L)
})

test_that("a rowwise verb whose GPU step hits a sticky error raises it instead of rerunning on the CPU", {
  skip_if_no_gpu()
  rw <- rowwise(tbl_gpu(data.frame(x = c(1, 2, 3), y = c(4, 5, 6)), lazy = FALSE))
  local({
    n <- 0L
    local_mocked_bindings(lower_and_execute = function(...) {
      n <<- n + 1L
      stop(h245_fatal_700())
    })
    h245_expect_fatal(h245_catch(mutate(rw, z = x + y))$err)
    h245_expect_fatal(h245_catch(mutate(rw, z = max(c(x, y))))$err)
    h245_expect_fatal(h245_catch(summarise(rw, z = x + y))$err)
    expect_gt(n, 0L)
  })
  h245_expect_gpu_alive()
})

# -----------------------------------------------------------------------------
# 2. read_csv_gpu(col_names = FALSE, n_max = 0)
# -----------------------------------------------------------------------------

h245_readr <- function(f, ...) {
  x <- as.data.frame(suppressWarnings(suppressMessages(
    readr::read_csv(f, show_col_types = FALSE, progress = FALSE, ...)
  )))
  attr(x, "spec") <- NULL
  attr(x, "problems") <- NULL
  tibble::as_tibble(x)
}

h245_plain <- function(x) {
  x <- as.data.frame(x)
  attr(x, "spec") <- NULL
  attr(x, "problems") <- NULL
  tibble::as_tibble(x)
}

test_that("read_csv_gpu(col_names = FALSE, n_max = 0) is a 0 x 0 table, as readr's", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("1,2", "3,4"), f)
  want <- h245_readr(f, col_names = FALSE, n_max = 0)
  expect_identical(dim(want), c(0L, 0L))
  for (lazy in c(FALSE, TRUE)) {
    x <- read_csv_gpu(f, col_names = FALSE, n_max = 0, lazy = lazy)
    expect_s3_class(x, "tbl_gpu")
    expect_identical(dim(x), c(0L, 0L), label = paste("dim(), lazy =", lazy))
    expect_identical(names(x), character(), label = paste("names(), lazy =", lazy))
    expect_identical(h245_plain(collect(x)), want, label = paste("collect(), lazy =", lazy))
    # the table is usable: a verb on it runs on the GPU table read_csv_gpu() returned
    expect_identical(h245_plain(collect(mutate(x, a = 1))), dplyr::mutate(want, a = 1),
                     label = paste("mutate(), lazy =", lazy))
    expect_identical(h245_plain(collect(dplyr::count(x))), dplyr::count(want),
                     label = paste("count(), lazy =", lazy))
  }
  # with `skip`, and a guess of no rows
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(h245_plain(collect(read_csv_gpu(f, col_names = FALSE, n_max = 0, skip = 1, lazy = lazy))),
                     h245_readr(f, col_names = FALSE, n_max = 0, skip = 1))
    expect_identical(h245_plain(collect(read_csv_gpu(f, col_names = FALSE, n_max = 0, guess_max = 0, lazy = lazy))),
                     h245_readr(f, col_names = FALSE, n_max = 0, guess_max = 0))
  }
})

test_that("n_max = 0 with a header or given names still gives the named columns", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("a,b", "1,x", "3,y"), f)
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(h245_plain(collect(read_csv_gpu(f, n_max = 0, lazy = lazy))), h245_readr(f, n_max = 0))
    expect_identical(h245_plain(collect(read_csv_gpu(f, col_names = c("p", "q"), n_max = 0, lazy = lazy))),
                     h245_readr(f, col_names = c("p", "q"), n_max = 0))
    # and n_max = 1 without a header keeps X1, X2
    expect_identical(h245_plain(collect(read_csv_gpu(f, col_names = FALSE, n_max = 1, lazy = lazy))),
                     h245_readr(f, col_names = FALSE, n_max = 1))
  }
})

# -----------------------------------------------------------------------------
# 3. The end-of-file quote check runs once per file version
# -----------------------------------------------------------------------------

# Count the calls of csv_tail_opens_field() (the scan of a file whose last byte
# is a quote) while `code` runs; the scan itself still runs.
h245_count_scans <- function(code) {
  orig <- csv_tail_opens_field
  n <- 0L
  local_mocked_bindings(csv_tail_opens_field = function(...) {
    n <<- n + 1L
    orig(...)
  })
  force(code)
  n
}

test_that("a file whose last byte is a closing quote is scanned once, not on every read", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- withr::local_tempfile(fileext = ".csv")
  # the last byte is a quote after a delimiter: only a scan tells that it closes `"x,"`
  writeBin(charToRaw('a,b\n1,"x,"'), f)
  want <- h245_readr(f)
  n <- h245_count_scans({
    for (lazy in c(FALSE, TRUE, FALSE, TRUE)) {
      expect_identical(h245_plain(collect(read_csv_gpu(f, lazy = lazy))), want)
    }
    expect_identical(dim(read_csv_gpu(f, lazy = TRUE)), dim(want))
  })
  expect_identical(n, 1L)
})

test_that("the quote check scans again when the file's size or modification time changes", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- withr::local_tempfile(fileext = ".csv")
  writeBin(charToRaw('a,b\n1,"x,"'), f)
  n1 <- h245_count_scans(collect(read_csv_gpu(f, lazy = FALSE)))
  expect_identical(n1, 1L)

  # a new size
  writeBin(charToRaw('a,b\n1,"x,"\n2,"y,"'), f)
  want <- h245_readr(f)
  n2 <- h245_count_scans({
    expect_identical(h245_plain(collect(read_csv_gpu(f, lazy = FALSE))), want)
    expect_identical(h245_plain(collect(read_csv_gpu(f, lazy = TRUE))), want)
  })
  expect_identical(n2, 1L)

  # the same size, another modification time
  writeBin(charToRaw('a,b\n3,"z,"\n4,"w,"'), f)
  Sys.setFileTime(f, file.mtime(f) + 120)
  want <- h245_readr(f)
  n3 <- h245_count_scans(expect_identical(h245_plain(collect(read_csv_gpu(f, lazy = FALSE))), want))
  expect_identical(n3, 1L)
})

test_that("the quote check is not fooled by a same-size rewrite that keeps the modification time", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- withr::local_tempfile(fileext = ".csv")
  t0 <- as.POSIXct("2026-01-01 00:00:00", tz = "UTC")
  # 11 bytes whose last quote opens a field: refused
  writeBin(charToRaw('a,b\n1,x\n2,"'), f)
  Sys.setFileTime(f, t0)
  expect_error(read_csv_gpu(f, lazy = FALSE), class = "cuplyr_error_csv_invalid")
  # 11 bytes whose last quote closes a field, the same modification time (as
  # `cp -p`, `touch -r`, `rsync -t` or an unzip leave it): read
  writeBin(charToRaw('a,b\n1,"xy,"'), f)
  Sys.setFileTime(f, t0)
  expect_identical(file.size(f), 11)
  want <- h245_readr(f)
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(h245_plain(collect(read_csv_gpu(f, lazy = lazy))), want)
  }
})

test_that("the quote check scans again for another delimiter on the same file", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".csv")
  # a lone quote on the last line opens a field whatever the delimiter
  writeBin(charToRaw('a,b\n1,2\n"'), f)
  n <- h245_count_scans({
    expect_error(read_csv_gpu(f, lazy = FALSE), class = "cuplyr_error_csv_invalid")
    expect_error(read_csv_gpu(f, lazy = FALSE), class = "cuplyr_error_csv_invalid")
    expect_error(read_csv_gpu(f, delim = ";", lazy = FALSE), class = "cuplyr_error_csv_invalid")
  })
  expect_identical(n, 2L)
  h245_expect_gpu_alive()
})

test_that("a file ending in an opening quote is refused on every read, and the GPU keeps working", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".csv")
  writeBin(charToRaw('a,b\n1,x\n2,"'), f)
  for (lazy in c(FALSE, TRUE, FALSE)) {
    expect_error(collect(read_csv_gpu(f, lazy = lazy)), class = "cuplyr_error_csv_invalid")
    h245_expect_gpu_alive()
  }
  # fixed in place (another size): read again
  writeBin(charToRaw('a,b\n1,x\n2,"y"'), f)
  expect_identical(nrow(collect(read_csv_gpu(f, lazy = FALSE))), 2L)
})

test_that("a file whose last byte is not a quote is never scanned", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".csv")
  writeBin(charToRaw('a,b\n1,"x,"\n'), f)
  n <- h245_count_scans(collect(read_csv_gpu(f, lazy = FALSE)))
  expect_identical(n, 0L)
})
