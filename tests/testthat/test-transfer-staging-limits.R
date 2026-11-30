# The staging pool when it cannot have its usual four buffers (#8). A host short
# of pinned memory must still transfer: a strings upload holds two buffers at
# once (characters and offsets) and a download holds up to four, so a pool
# capped at one buffer is the harshest case. gpu_transfer_set_max_buffers(n) is
# the internal test hook that caps it (it frees the pool and returns the old cap).
# A host that can't pin even one buffer copies through pageable memory instead;
# gpu_transfer_simulate_failure() makes the pool fail that way on purpose.

p8l_df <- function(n, seed = 1L) {
  set.seed(seed)
  data.frame(
    i = replace(sample.int(1e6, n, replace = TRUE), sample.int(n, 10), NA),
    x = replace(runif(n), sample.int(n, 10), NA),
    l = sample(c(TRUE, FALSE, NA), n, replace = TRUE),
    s = replace(paste0("k", sample.int(3000L, n, replace = TRUE)), sample.int(n, 50), NA),
    long = replace(strrep("abcdefghij", sample.int(8L, n, replace = TRUE)), sample.int(n, 20), NA),
    stringsAsFactors = FALSE
  )
}

test_that("the buffer cap hook validates its argument and restores", {
  skip_if_no_gpu()
  old <- gpu_transfer_set_max_buffers(2)
  on.exit(gpu_transfer_set_max_buffers(old), add = TRUE)
  expect_equal(gpu_transfer_set_max_buffers(1), 2)
  expect_equal(gpu_transfer_set_max_buffers(old), 1)
  expect_error(gpu_transfer_set_max_buffers(0))
  expect_error(gpu_transfer_set_max_buffers(5))
  expect_error(gpu_transfer_set_max_buffers(2.5), "whole number")
  expect_equal(gpu_transfer_set_max_buffers(old), old)
  expect_error(gpu_transfer_set_max_buffers(NA_real_))
  expect_error(gpu_transfer_set_max_buffers("one"))
})

test_that("a pool capped at one buffer still uploads and collects every type", {
  skip_if_no_gpu()
  df <- p8l_df(60000L)
  old_cap <- gpu_transfer_set_max_buffers(1)
  old_chunk <- gpu_transfer_set_chunk_bytes(4096)
  on.exit({
    gpu_transfer_set_chunk_bytes(old_chunk)
    gpu_transfer_set_max_buffers(old_cap)
  }, add = TRUE)

  gt <- tbl_gpu(df, lazy = FALSE)
  info <- gpu_transfer_staging_info()
  expect_identical(info$buffers, 1L)
  expect_identical(as.data.frame(collect(gt)), df)
  expect_identical(gpu_transfer_staging_info()$buffers, 1L)

  # the default chunk size too
  gpu_transfer_set_chunk_bytes(old_chunk)
  gt <- tbl_gpu(df, lazy = FALSE)
  expect_identical(gpu_transfer_staging_info()$buffers, 1L)
  expect_identical(as.data.frame(collect(gt)), df)
})

test_that("a pool capped at two buffers matches the full pool", {
  skip_if_no_gpu()
  df <- p8l_df(60000L, seed = 2L)
  old_cap <- gpu_transfer_set_max_buffers(2)
  old_chunk <- gpu_transfer_set_chunk_bytes(8192)
  on.exit({
    gpu_transfer_set_chunk_bytes(old_chunk)
    gpu_transfer_set_max_buffers(old_cap)
  }, add = TRUE)
  expect_identical(as.data.frame(collect(tbl_gpu(df, lazy = FALSE))), df)
  expect_identical(gpu_transfer_staging_info()$buffers, 2L)
})

test_that("pinned_bytes counts the slack of every buffer", {
  skip_if_no_gpu()
  df <- p8l_df(60000L, seed = 3L)
  old_chunk <- gpu_transfer_set_chunk_bytes(16384)
  on.exit(gpu_transfer_set_chunk_bytes(old_chunk), add = TRUE)
  gt <- tbl_gpu(df, lazy = FALSE)
  info <- gpu_transfer_staging_info()
  expect_gt(info$buffers, 0)
  expect_equal(info$pinned_bytes, info$buffers * (16384 + 16))
})

# Every column type the package uploads (dates, POSIXct with a time zone, both
# factor kinds, integer64), with NA, and two string columns that span chunks.
p8l_types_df <- function(n, seed = 5L) {
  set.seed(seed)
  df <- data.frame(
    i = replace(sample.int(1e6, n, TRUE), sample.int(n, 50), NA),
    x = replace(runif(n), sample.int(n, 50), NA),
    l = sample(c(TRUE, FALSE, NA), n, TRUE),
    d = as.Date("2000-01-01") + replace(sample.int(9000L, n, TRUE), sample.int(n, 50), NA),
    p = as.POSIXct("2010-01-01", tz = "America/New_York") +
      sample.int(1e8, n, TRUE) + sample(c(0, 0.25, 0.5, NA), n, TRUE),
    f = factor(sample(c(month.abb, NA), n, TRUE)),
    o = factor(sample(c("s", "m", "l"), n, TRUE), levels = c("s", "m", "l"), ordered = TRUE),
    s = replace(paste0("k", sample.int(3000L, n, TRUE)), sample.int(n, 99), NA),
    long = replace(strrep("abcdefghij", sample.int(8L, n, TRUE)), sample.int(n, 20), NA),
    stringsAsFactors = FALSE
  )
  if (requireNamespace("bit64", quietly = TRUE)) {
    df$i64 <- bit64::as.integer64(df$i) * 1000000007L
  }
  df
}

p8l_edge_df <- function(n = 30001L) {
  data.frame(
    na = rep(NA_character_, n),
    empty = rep("", n),
    mixed = c(strrep("q", 20000L), rep(c("a", NA, "bb", ""), length.out = n - 1L)),
    stringsAsFactors = FALSE
  )
}

# Column by column, so a slice's row names don't matter; integer64 by value.
p8l_expect_same <- function(got, want, label = "") {
  got <- as.data.frame(got)
  expect_identical(names(got), names(want), info = label)
  for (nm in names(want)) {
    if (inherits(want[[nm]], "integer64")) {
      expect_identical(as.character(got[[nm]]), as.character(want[[nm]]), info = paste(label, nm))
    } else {
      expect_identical(got[[nm]], want[[nm]], info = paste(label, nm))
    }
  }
}

# Round trips eager and lazy, a slice, and verbs that run straight after the
# upload: a CUDA error left behind by the staging code would surface in them.
p8l_check_transfers <- function(df, edge, label) {
  for (lazy in c(FALSE, TRUE)) {
    tag <- paste(label, if (lazy) "lazy" else "eager")
    p8l_expect_same(collect(tbl_gpu(df, lazy = lazy)), df, tag)
    p8l_expect_same(collect(tbl_gpu(edge, lazy = lazy)), edge, paste(tag, "edge"))
  }
  # a slice is the raw collect (no factor or time zone restored): the plain types
  g <- tbl_gpu(df, lazy = FALSE)
  got <- gpu_collect_slice(unclass(g)$ptr, names(df), 4091L, 30017L)
  want <- df[4092:30017, , drop = FALSE]
  for (nm in c("i", "x", "l", "d", "s", "long")) {
    expect_identical(unclass(got[[nm]]), unclass(want[[nm]]), info = paste(label, "slice", nm))
  }
  expect_identical(as.numeric(got$p), as.numeric(want$p), info = paste(label, "slice p"))
  e <- tbl_gpu(edge, lazy = FALSE)
  p8l_expect_same(gpu_collect_slice(unclass(e)$ptr, names(edge), 4091L, 25017L),
                  edge[4092:25017, , drop = FALSE], paste(label, "edge slice"))

  plain <- df[setdiff(names(df), "i64")]
  expect_same_as_dplyr(plain, function(t) mutate(t, y = x + i, d2 = d + 1L, nl = !l))
  expect_same_as_dplyr_lazy(plain, function(t) {
    filter(t, s %in% c("k1", "k2", "k10", "k2999"), !is.na(long))
  })
  expect_same_as_dplyr(plain, function(t) filter(t, long == "abcdefghijabcdefghij" | s == "k7"))
  expect_same_as_dplyr_lazy(plain, function(t) {
    summarise(group_by(t, s), n = n(), sx = sum(x, na.rm = TRUE),
              md = max(d, na.rm = TRUE), .groups = "drop")
  }, arrange_by = "s")
  expect_same_as_dplyr(plain, function(t) count(t, f, long))
}

test_that("a pool capped at one or two buffers transfers every column type", {
  skip_if_no_gpu()
  df <- p8l_types_df(60001L)
  edge <- p8l_edge_df()
  old_cap <- gpu_transfer_set_max_buffers(1)
  old_chunk <- gpu_transfer_set_chunk_bytes(4096)
  on.exit({
    gpu_transfer_set_chunk_bytes(old_chunk)
    gpu_transfer_set_max_buffers(old_cap)
  }, add = TRUE)
  for (cap in c(1, 2)) {
    gpu_transfer_set_max_buffers(cap)
    for (bytes in c(4096, old_chunk)) {
      gpu_transfer_set_chunk_bytes(bytes)
      label <- sprintf("cap %d chunk %d", cap, as.integer(bytes))
      g <- tbl_gpu(df, lazy = FALSE)
      # exactly the cap: the pooled path ran, and it never grew past it
      expect_identical(gpu_transfer_staging_info()$buffers, as.integer(cap), info = label)
      p8l_expect_same(collect(g), df, label)
      p8l_check_transfers(df, edge, label)
      expect_identical(gpu_transfer_staging_info()$buffers, as.integer(cap), info = label)
    }
  }
})

test_that("strings with 64-bit offsets go through a pool capped at one buffer", {
  skip_if_no_gpu()
  # the threshold is read per call; withr puts it back before the next test
  withr::local_envvar(LIBCUDF_LARGE_STRINGS_THRESHOLD = "1")
  set.seed(8)
  n <- 40003L
  x <- replace(paste0("v", sample.int(5000L, n, TRUE), strrep("z", sample(0:40, n, TRUE))),
               sample.int(n, 300), NA)
  df <- data.frame(s = x, k = seq_len(n), stringsAsFactors = FALSE)
  old_cap <- gpu_transfer_set_max_buffers(1)
  old_chunk <- gpu_transfer_set_chunk_bytes(4096)
  on.exit({
    gpu_transfer_set_chunk_bytes(old_chunk)
    gpu_transfer_set_max_buffers(old_cap)
  }, add = TRUE)
  for (bytes in c(4096, old_chunk)) {
    gpu_transfer_set_chunk_bytes(bytes)
    g <- tbl_gpu(df, lazy = FALSE)
    expect_identical(gpu_string_offsets_width(unclass(g)$ptr, 0L), 64L)
    expect_identical(gpu_transfer_staging_info()$buffers, 1L)
    expect_identical(collect(g)$s, x)
    expect_identical(collect(tbl_gpu(df, lazy = TRUE))$s, x)
    expect_identical(gpu_collect_slice(unclass(g)$ptr, c("s", "k"), 4091L, 30017L)$s,
                     x[4092:30017])
    m <- mutate(g, t = paste0(s, "_x"))
    expect_identical(gpu_string_offsets_width(unclass(m)$ptr, 2L), 64L)
    expect_identical(collect(m)$t, paste0(x, "_x"))
    keys <- c("v1", "v2zz", "v4999")
    expect_identical(collect(filter(g, s %in% keys))$k, which(x %in% keys))
  }
})

test_that("the failure hook validates its argument and restores", {
  skip_if_no_gpu()
  old <- gpu_transfer_simulate_failure("pinned")
  on.exit(gpu_transfer_simulate_failure(old), add = TRUE)
  expect_identical(old, "none")
  expect_identical(gpu_transfer_simulate_failure("stream"), "pinned")
  expect_identical(gpu_transfer_simulate_failure("none"), "stream")
  expect_error(gpu_transfer_simulate_failure("x"), "none")
  expect_identical(gpu_transfer_simulate_failure("none"), "none")
})

test_that("with no pinned memory at all, every transfer copies through pageable memory", {
  skip_if_no_gpu()
  df <- p8l_types_df(60001L, seed = 6L)
  edge <- p8l_edge_df()
  old_chunk <- gpu_transfer_set_chunk_bytes(4096)
  on.exit({
    gpu_transfer_simulate_failure("none")
    gpu_transfer_set_chunk_bytes(old_chunk)
  }, add = TRUE)
  # "pinned": every cudaHostAlloc fails (a real CUDA error, which must not be
  # left for libcudf to find); "stream": the pool can't even make its stream
  gpu_transfer_take_cuda_error()   # start clean
  for (what in c("pinned", "stream")) {
    gpu_transfer_simulate_failure(what)
    for (bytes in c(4096, old_chunk)) {
      gpu_transfer_set_chunk_bytes(bytes)
      label <- sprintf("%s failing, chunk %d", what, as.integer(bytes))
      g <- tbl_gpu(df, lazy = FALSE)
      # libcudf links its own CUDA runtime, so only cuplyr's code could trip over
      # an error left behind: there must be none
      expect_identical(gpu_transfer_take_cuda_error(), "cudaSuccess", info = label)
      p8l_expect_same(collect(mutate(g, y = x + i)), transform(df, y = x + i), label)
      p8l_check_transfers(df, edge, label)
      expect_identical(gpu_transfer_take_cuda_error(), "cudaSuccess", info = label)
      info <- gpu_transfer_staging_info()
      expect_identical(info$buffers, 0L, info = label)
      expect_identical(info$pinned_bytes, 0, info = label)
    }
  }
  # back to normal, the pool is used again
  gpu_transfer_simulate_failure("none")
  p8l_expect_same(collect(tbl_gpu(df, lazy = FALSE)), df, "restored")
  expect_gt(gpu_transfer_staging_info()$buffers, 0L)
})

# libcudf allows bytes under a null string row and any index under a null
# dictionary row; collect() must read neither. gpu_test_make_column() builds
# such columns (src/test_fixture_column.cpp).
p8l_fixture_gt <- function(type, values, schema_type) {
  new_tbl_gpu(
    ptr = gpu_test_make_column(type, values, 0L),
    schema = list(names = "x", types = schema_type),
    exec_mode = "eager"
  )
}

test_that("bytes under null string rows are never made into strings, a NUL among them", {
  skip_if_no_gpu()
  set.seed(11)
  old_chunk <- gpu_transfer_set_chunk_bytes(4096)
  on.exit(gpu_transfer_set_chunk_bytes(old_chunk), add = TRUE)
  for (n in c(40L, 20011L)) {
    vals <- sample(c("a", "bb", "", strrep("w", 30), paste0("k", 1:20), NA), n, TRUE)
    vals[c(1L, n)] <- NA
    for (bytes in c(4096, old_chunk)) {
      gpu_transfer_set_chunk_bytes(bytes)
      gt <- p8l_fixture_gt("STRING_NULL_BYTES", vals, "STRING")
      out <- collect(gt)$x
      expect_identical(out, vals)
      expect_identical(gpu_collect_slice(unclass(gt)$ptr, "x", 3L, n - 2L)$x,
                       vals[4:(n - 2L)])
    }
  }
})

test_that("a null dictionary row with an INT32_MAX index collects as NA", {
  skip_if_no_gpu()
  set.seed(12)
  old_chunk <- gpu_transfer_set_chunk_bytes(4096)
  on.exit(gpu_transfer_set_chunk_bytes(old_chunk), add = TRUE)
  for (n in c(40L, 50021L)) {
    vals <- sample(c("b", "a", "c", NA), n, TRUE)
    vals[c(1L, n)] <- NA
    want <- factor(vals, levels = c("a", "b", "c"))
    for (bytes in c(4096, old_chunk)) {
      gpu_transfer_set_chunk_bytes(bytes)
      gt <- p8l_fixture_gt("DICTIONARY32_NULL_INDEX_MAX", vals, "DICTIONARY32")
      expect_identical(collect(gt)$x, want)
    }
  }
})
