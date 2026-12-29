# #410: collect() of a text column whose values repeat makes each distinct
# string once. The column is encoded on the GPU (cudf::dictionary::encode()),
# R makes one string per key, and every row gets the key's string by its code.
#
# The vector must be identical to the one the plain route gives: values, NA,
# "" and encoding marks. The route runs from a row threshold on (a route of the
# sorted-path table, `collect_text`, so gpu_sorted_min_rows() and the suite's
# sorted0 shard reach it) and only when an estimate of the distinct values is at
# most a share of the rows (test hook gpu_collect_text_max_share(); a share >= 1
# forces the route). gpu_sorted_hits()[["collect_text"]] counts the route taken.

# The route at `rows` rows and `share`, until the caller returns.
p410_route <- function(rows = 0L, share = 2, env = parent.frame()) {
  old_rows <- gpu_sorted_min_rows(c(collect_text = as.integer(rows)))
  withr::defer(gpu_sorted_min_rows(old_rows), envir = env)
  old_share <- gpu_collect_text_max_share(share)
  withr::defer(gpu_collect_text_max_share(old_share), envir = env)
  invisible(NULL)
}

# The plain route only, until the caller returns.
p410_route_off <- function(env = parent.frame()) {
  p410_route(.Machine$integer.max, 0.7, env = env)
}

p410_hits <- function() gpu_sorted_hits()[["collect_text"]]

# `code`'s value, and how often it took the route.
p410_count <- function(code) {
  before <- p410_hits()
  value <- force(code)
  list(value = value, hits = p410_hits() - before)
}

# The same text by both routes: values and the encoding of every element.
p410_expect_same_text <- function(got, want, info = NULL) {
  expect_identical(got, want, info = info)
  expect_identical(Encoding(got), Encoding(want), info = info)
}

p410_latin1 <- function() {
  x <- "caf\xe9"
  Encoding(x) <- "latin1"
  x
}

p410_pools <- function() {
  list(
    mixed = c(NA, "", "NA", "caf\u00e9", "\u4e16\u754c", "a", "abcdefgh",
              "abcdefghijklmnop", "abcdefghijklmnopq"),
    all_na = NA_character_,
    one = "x",
    empty = "",
    latin1 = c(p410_latin1(), "caf\u00e9", "b"),
    long = vapply(1:20, function(i) strrep(letters[i %% 26 + 1], 700 + 30 * i), ""),
    huge = c(strrep("q", 3e5), "z", NA),
    common_start = sprintf("%s%04d%s", strrep("a", 20), 1:40, strrep("z", 20))
  )
}

# `n` values drawn from `pool` in a fixed order, every value present.
p410_draw <- function(pool, n) {
  pool[(seq_len(n) * 7L) %% length(pool) + 1L]
}

test_that("the route has a row threshold, a share and a hit counter", {
  skip_if_no_gpu()
  rows <- gpu_sorted_min_rows(NA)
  # the suite's sorted0 shard sets every threshold to 0 before the file runs
  skip_if(all(rows == 0L), "every sorted-route threshold is 0 (the sorted0 shard)")
  expect_true("collect_text" %in% names(rows))
  expect_gt(rows[["collect_text"]], 0)
  share <- gpu_collect_text_max_share(NA)
  expect_true(is.numeric(share) && length(share) == 1L)
  expect_gt(share, 0.3)
  expect_lt(share, 1)
  expect_true("collect_text" %in% names(gpu_sorted_hits()))
  # setting returns the old value, so passing it back restores it
  old <- gpu_collect_text_max_share(0.5)
  expect_identical(gpu_collect_text_max_share(old), 0.5)
  expect_identical(gpu_collect_text_max_share(NA), share)
})

test_that("text through the codes is identical to the input: values, NA, '' and encodings", {
  skip_if_no_gpu()
  p410_route()
  for (k in names(p410_pools())) {
    x <- p410_draw(p410_pools()[[k]], 300L)
    want <- enc2utf8(x)
    for (lazy in c(FALSE, TRUE)) {
      t <- tbl_gpu(data.frame(i = seq_along(x), g = x), lazy = lazy)
      r <- p410_count(collect(t)$g)
      expect_identical(r$hits, 1, info = k)
      p410_expect_same_text(r$value, want, info = paste(k, lazy))
    }
  }
})

test_that("both routes give the same vector, also when every value differs", {
  skip_if_no_gpu()
  x <- c(p410_draw(p410_pools()$mixed, 500L), as.character(1:500), p410_latin1())
  t <- tbl_gpu(data.frame(g = x), lazy = FALSE)
  plain <- local({
    p410_route_off()
    r <- p410_count(collect(t)$g)
    expect_identical(r$hits, 0)
    r$value
  })
  coded <- local({
    p410_route()
    r <- p410_count(collect(t)$g)
    expect_identical(r$hits, 1)
    r$value
  })
  p410_expect_same_text(coded, plain)
  p410_expect_same_text(coded, enc2utf8(x))
  # a wrong estimate costs time, never a value: all distinct, forced through
  u <- tbl_gpu(data.frame(g = sprintf("v%05d", 1:3000)), lazy = FALSE)
  p410_route()
  r <- p410_count(collect(u)$g)
  expect_identical(r$hits, 1)
  expect_identical(r$value, sprintf("v%05d", 1:3000))
})

test_that("the route starts at its row threshold", {
  skip_if_no_gpu()
  p410_route(rows = 500L, share = 2)
  for (n in c(499L, 500L, 501L)) {
    x <- p410_draw(c("a", NA, "b", "", "caf\u00e9"), n)
    t <- tbl_gpu(data.frame(g = x), lazy = FALSE)
    r <- p410_count(collect(t)$g)
    expect_identical(r$hits, if (n < 500L) 0 else 1, info = paste("n", n))
    p410_expect_same_text(r$value, x, info = paste("n", n))
  }
})

test_that("the route runs up to its share of distinct values, and not above it", {
  skip_if_no_gpu()
  p410_route(rows = 0L, share = 0.7)
  n <- 20000L
  for (distinct in c(0.01, 0.5, 0.9, 1)) {
    k <- as.integer(n * distinct)
    x <- sprintf("value-%06d", (seq_len(n) * 7919L) %% k)
    x[seq(1L, n, by = 97L)] <- NA
    t <- tbl_gpu(data.frame(g = x), lazy = FALSE)
    r <- p410_count(collect(t)$g)
    expect_identical(r$hits, if (distinct <= 0.5) 1 else 0, info = paste("distinct", distinct))
    expect_identical(r$value, x, info = paste("distinct", distinct))
  }
  # a share of 0 never takes it, not even for a column with no values at all
  gpu_collect_text_max_share(0)
  for (x in list(rep(c("a", "b"), 1000L), rep(NA_character_, 2000L))) {
    t <- tbl_gpu(data.frame(g = x), lazy = FALSE)
    r <- p410_count(collect(t)$g)
    expect_identical(r$hits, 0)
    expect_identical(r$value, x)
  }
})

test_that("null rows count neither for nor against the route", {
  skip_if_no_gpu()
  p410_route(rows = 0L, share = 0.7)
  n <- 20000L
  has_value <- seq_len(n) %% 5L %in% c(0L, 1L)   # 40 % of the rows, 60 % NA
  # the values never repeat: nothing to gain, so no route
  x <- rep(NA_character_, n)
  x[has_value] <- sprintf("u%06d", seq_len(sum(has_value)))
  t <- tbl_gpu(data.frame(g = x), lazy = FALSE)
  r <- p410_count(collect(t)$g)
  expect_identical(r$hits, 0)
  expect_identical(r$value, x)
  # the values repeat: the route
  x[has_value] <- p410_draw(c("caf\u00e9", "a", ""), sum(has_value))
  t <- tbl_gpu(data.frame(g = x), lazy = FALSE)
  r <- p410_count(collect(t)$g)
  expect_identical(r$hits, 1)
  expect_identical(r$value, x)
  # no values at all: nothing to gain
  x <- rep(NA_character_, n)
  t <- tbl_gpu(data.frame(g = x), lazy = FALSE)
  r <- p410_count(collect(t)$g)
  expect_identical(r$hits, 0)
  expect_identical(r$value, x)
})

test_that("zero rows, sliced views and staging chunks collect their own rows", {
  skip_if_no_gpu()
  p410_route()
  x <- p410_draw(p410_pools()$mixed, 5000L)
  t <- tbl_gpu(data.frame(i = seq_along(x), g = x), lazy = FALSE)
  expect_identical(collect(filter(t, i < 0L))$g, character(0))
  expect_identical(collect(slice(t, 1001:4003))$g, x[1001:4003])
  expect_identical(collect(t, n = 3333)$g, x[1:3333])
  expect_identical(gpu_collect_slice(unclass(t)$ptr, c("i", "g"), 17L, 4321L)$g, x[18:4321])
  # codes cross staging chunks: 5,000 rows of 4-byte codes in 4 KiB chunks
  local_chunk_bytes(4096)
  for (from in c(1L, 2L, 1023L)) {
    r <- p410_count(gpu_collect_slice(unclass(t)$ptr, c("i", "g"), from, 5000L)$g)
    expect_identical(r$value, x[(from + 1L):5000], info = paste("from", from))
  }
  expect_identical(collect(t)$g, x)
})

test_that("every way text comes back to R gives dplyr's result through the route", {
  skip_if_no_gpu()
  p410_route()
  set.seed(410)
  n <- 4000L
  df <- tibble::tibble(
    h = rep_len(1:3, n),
    g = sample(c(p410_pools()$mixed, p410_latin1()), n, TRUE),
    k = sample(c("x", "y", NA), n, TRUE),
    v = seq_len(n) / 7
  )
  pipelines <- list(
    plain = function(d) d,
    filter = function(d) filter(d, h != 2L),
    slice = function(d) slice(d, 101:3500),
    mutate = function(d) mutate(d, g2 = toupper(g), g3 = paste0(k, "_", g)),
    arrange = function(d) arrange(d, g, v),
    distinct = function(d) distinct(d, g, k),
    count = function(d) count(d, g, k),
    summarise = function(d) summarise(group_by(d, g), n = n(), s = sum(v)),
    grouped = function(d) mutate(group_by(d, k), m = max(v))
  )
  for (nm in names(pipelines)) {
    expect_same_as_dplyr(df, pipelines[[nm]], info = nm)
    expect_same_as_dplyr_lazy(df, pipelines[[nm]], info = nm)
  }
  for (lazy in c(FALSE, TRUE)) {
    t <- tbl_gpu(df, lazy = lazy)
    expect_identical(pull(t, g), enc2utf8(df$g))
    expect_identical(pull(filter(t, h == 1L), k), df$k[df$h == 1L])
    gk <- group_keys(group_by(t, g))
    expect_identical(tibble::as_tibble(gk), group_keys(group_by(df, g)))
    chunks <- group_split(group_by(t, h))
    want <- group_split(group_by(df, h))
    expect_length(chunks, length(want))
    for (j in seq_along(want)) {
      expect_identical(tibble::as_tibble(collect(chunks[[j]])), tibble::as_tibble(want[[j]]),
                       info = paste(lazy, j))
    }
  }
})

test_that("print() shows the same text through either route", {
  skip_if_no_gpu()
  x <- p410_draw(p410_pools()$mixed, 60L)
  t <- tbl_gpu(data.frame(g = x), lazy = FALSE)
  plain <- local({
    p410_route_off()
    utils::capture.output(print(t, n = 40))
  })
  p410_route()
  expect_identical(utils::capture.output(print(t, n = 40)), plain)
})

test_that("factor levels never go through the route", {
  skip_if_no_gpu()
  p410_route()
  f <- factor(p410_draw(c("lo", NA, "hi", "mid"), 3000L), levels = c("lo", "mid", "hi", "unused"))
  df <- data.frame(f = f)
  for (lazy in c(FALSE, TRUE)) {
    t <- tbl_gpu(df, lazy = lazy)
    r <- p410_count(collect(t))
    expect_identical(r$hits, 0, info = paste("lazy", lazy))
    expect_identical(r$value$f, f, info = paste("lazy", lazy))
  }
  # a libcudf dictionary column: its keys are the levels, distinct by definition
  vals <- p410_draw(c("lo", NA, "hi", "mid"), 3000L)
  gt <- new_tbl_gpu(
    ptr = gpu_test_make_column("DICTIONARY32", vals, 0L),
    schema = list(names = "x", types = "DICTIONARY32"),
    exec_mode = "eager"
  )
  r <- p410_count(collect(gt)$x)
  expect_identical(r$hits, 0)
  expect_identical(as.character(r$value), vals)
  # a factor next to text: only the text column takes the route
  t <- tbl_gpu(data.frame(f = f, g = as.character(f)), lazy = FALSE)
  r <- p410_count(collect(t))
  expect_identical(r$hits, 1)
  expect_identical(r$value$f, f)
  expect_identical(r$value$g, as.character(f))
})

test_that("bytes under null rows never become strings on the route", {
  skip_if_no_gpu()
  p410_route()
  vals <- p410_draw(c("ab", NA, "c", NA, "ab", ""), 3000L)
  gt <- new_tbl_gpu(
    ptr = gpu_test_make_column("STRING_NULL_BYTES", vals, 0L),
    schema = list(names = "x", types = "STRING"),
    exec_mode = "eager"
  )
  r <- p410_count(collect(gt)$x)
  expect_identical(r$hits, 1)
  expect_identical(r$value, vals)
})

test_that("columns with 64-bit offsets collect through the route", {
  skip_if_no_gpu()
  p410_route()
  df <- tibble::tibble(i = 1:3000, s = p410_draw(p410_pools()$mixed, 3000L))
  g <- tbl_gpu(df, lazy = FALSE)
  withr::local_envvar(LIBCUDF_LARGE_STRINGS_THRESHOLD = "1")
  r <- mutate(g, t = paste0(s, "_x"))
  idx <- match("t", unclass(r)$schema$names) - 1L
  expect_identical(gpu_string_offsets_width(unclass(r)$ptr, idx), 64L)
  got <- p410_count(collect(r))
  expect_identical(got$hits, 2)  # s and t
  expect_identical(tibble::as_tibble(got$value), mutate(df, t = paste0(s, "_x")))
  u <- tbl_gpu(df, lazy = FALSE)
  expect_identical(gpu_string_offsets_width(unclass(u)$ptr, 1L), 64L)
  expect_identical(tibble::as_tibble(collect(u)), df)
})

test_that("a NUL byte gives today's error and leaves nothing on the GPU", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  f <- withr::local_tempfile(fileext = ".parquet")
  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
  DBI::dbExecute(con, sprintf(
    paste(
      "copy (select case when i %% 7 = 1 then chr(98) || chr(0) || chr(120)",
      "when i %% 7 = 3 then chr(97) || chr(0) || chr(121) else chr(99) end as g",
      "from range(700) r(i)) to '%s' (format parquet)"
    ),
    f
  ))
  DBI::dbDisconnect(con, shutdown = TRUE)
  t <- compute(read_parquet_gpu(f))
  plain <- local({
    p410_route_off()
    tryCatch(collect(t), error = function(e) e)
  })
  expect_s3_class(plain, "error")
  p410_route()
  gc()
  before <- gpu_alloc_used_bytes()
  for (j in 1:5) {
    coded <- tryCatch(collect(t), error = function(e) e)
    expect_s3_class(coded, "error")
    expect_identical(class(coded), class(plain))
    expect_identical(conditionMessage(coded), conditionMessage(plain))
  }
  gc()
  expect_identical(gpu_alloc_used_bytes(), before)
})

test_that("out of GPU memory on the route falls back to the plain route", {
  skip_if_no_gpu()
  p410_route()
  x <- p410_draw(c("a", NA, "b", "caf\u00e9"), 3000L)
  t <- tbl_gpu(data.frame(g = x), lazy = FALSE)
  withr::defer(gpu_oom_inject(0L))
  gc()
  before <- gpu_alloc_used_bytes()
  gpu_oom_inject(1L)
  r <- p410_count(collect(t)$g)
  expect_identical(gpu_oom_inject_remaining(), 0L)
  expect_identical(r$hits, 0)
  expect_identical(r$value, x)
  gc()
  expect_identical(gpu_alloc_used_bytes(), before)
})

test_that("the route keeps every R string protected (gctorture)", {
  skip_if_no_gpu()
  p410_route()
  x <- p410_draw(c("alpha", NA, "", "caf\u00e9", "beta", "gamma-delta-epsilon-zeta"), 40L)
  t <- tbl_gpu(data.frame(g = x, h = rev(x)), lazy = FALSE)
  ptr <- unclass(t)$ptr
  before <- p410_hits()
  withr::defer(gctorture(FALSE))
  gctorture(TRUE)
  got <- gpu_collect(ptr, c("g", "h"))
  gctorture(FALSE)
  expect_identical(p410_hits() - before, 2)
  expect_identical(got$g, x)
  expect_identical(got$h, rev(x))
})
