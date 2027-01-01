# #412: head(), tail() and slice() by fixed positions on a lazy parquet table read only the pages,
# or the row groups, that hold their rows.
#
# Nothing a user sees may change apart from the time and the memory: dplyr on the same data is the
# oracle for values, and the read of the whole file for errors.
#
# Hooks these tests rely on:
#   parquet_rows_route(mode): internal. With no argument the setting, with one sets it and returns
#     the old value invisibly.
#       "rule"    (default) pages or row groups, whichever is estimated to be faster
#       "file"    never: the whole file is read and the rows are taken from it, as before
#       "groups"  the row groups that hold the rows, never single pages
#       "pages"   the pages, whatever that costs; row groups where a page can't be read this way
#   parquet_last_read()$route: "file", "groups" or "pages", what the last read did.
#   parquet_last_read()$rows_read: the rows it brought to the GPU.

pr_routes <- c("rule", "file", "groups", "pages")

pr_plain <- function(x) {
  x <- as.data.frame(x)
  x[] <- lapply(x, function(v) if (inherits(v, "integer64")) as.numeric(as.character(v)) else v)
  x
}

# A query's result by one route, and what the read did.
pr_run <- function(g, query, route = "rule") {
  old <- parquet_rows_route(route)
  on.exit(parquet_rows_route(old))
  invisible(parquet_last_read(reset = TRUE))
  data <- pr_plain(collect(query(g)))
  last <- parquet_last_read()
  list(data = data, route = last$route, rows = last$rows_read)
}

# Every query by every route gives what dplyr gives on `d`. `pages`: single pages can be read here.
pr_expect <- function(paths, d, queries, pages = TRUE) {
  g <- read_parquet_gpu(paths, lazy = TRUE)
  for (k in seq_along(queries)) {
    want <- pr_plain(queries[[k]](d))
    for (route in pr_routes) {
      got <- pr_run(g, queries[[k]], route)
      expect_identical(got$data, want, info = paste("query", k, route))
      if (route == "file") expect_identical(got$route, "file", info = paste("query", k))
      if (route == "groups") expect_identical(got$route, "groups", info = paste("query", k))
      if (route == "pages" && pages) {
        expect_identical(got$route, "pages", info = paste("query", k))
      }
    }
  }
}

pr_duck <- function(sql, options = "", envir = parent.frame()) {
  skip_if_not_installed("duckdb")
  path <- withr::local_tempfile(fileext = ".parquet", .local_envir = envir)
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, sprintf("COPY (%s) TO '%s' (FORMAT parquet%s)", sql, path, options))
  path
}

pr_data <- function(n = 12000L) {
  set.seed(412)
  holes <- function(x) replace(x, sample.int(n, n %/% 9L), NA)
  tibble::tibble(
    id = seq_len(n), k = holes(sample.int(40L, n, TRUE)), x = holes(round(rnorm(n), 3)),
    s = holes(sample(c("a", "bb", "", "\u00e9\u4e2d"), n, TRUE)), u = sprintf("row %d", seq_len(n)),
    b = holes(runif(n) < 0.5), day = holes(as.Date("2020-01-01") + seq_len(n) %/% 7L),
    at = as.POSIXct("2024-01-01", tz = "UTC") + seq_len(n), none = NA_integer_
  )
}

pr_positions <- list(
  function(x) head(x, 7), function(x) tail(x, 7), function(x) head(x, 4001), function(x) tail(x, 4001),
  function(x) slice(x, 5), function(x) slice(x, c(1999, 3, 3, 1001, 1000)), function(x) slice(x, 990:1010),
  function(x) slice_head(x, n = 2), function(x) slice_tail(x, n = 2)
)

test_that("files laid out as arrow writes them, every codec", {
  skip_if_no_gpu()
  i <- 0:1999
  d <- data.frame(  # (tibble() would take the new `i` for the columns after it)
    i = i + 1L, l = as.numeric(i + 1L), d = (i + 1) / 4, s = paste("value", i + 1L),
    f = c("", "a", "\u00e9\u4e2d", "NA", "two\nlines")[i %% 5L + 1L], b = i %% 3L == 0L,
    day = as.Date("2020-01-01") + i %% 900L
  )
  d[i %% 7L == 3L, ] <- NA
  d <- tibble::as_tibble(d)
  queries <- pr_positions[c(1, 2, 5, 6, 7, 8, 9)]
  # (gzip_members and zstd_frames_some: pages of several members, which libcudf decompresses in part)
  for (f in c("arrow_layout_snappy", "arrow_layout_none", "arrow_layout_gzip_v2", "arrow_layout_zstd_v2",
              "gzip_members", "gzip_members_some", "gzip_members_v2", "gzip_members_empty_first",
              "zstd_frames_some")) {
    pr_expect(normalizePath(pq_fixture(paste0(f, ".parquet"))), d, queries)
  }
})

test_that("cuplyr's own files, every compression, factors too", {
  skip_if_no_gpu()
  d <- pr_data()
  d$f <- factor(d$s, levels = c("bb", "", "a", "\u00e9\u4e2d", "unused"))
  for (codec in c("snappy", "zstd", "none", "lz4")) {
    f <- withr::local_tempfile(fileext = ".parquet")
    write_parquet_gpu(tbl_gpu(d), f, compression = codec, row_group_size = 5000)
    # (cuplyr has no host decoder for lz4: row groups)
    pr_expect(f, d, pr_positions, pages = codec != "lz4")
  }
})

test_that("DuckDB's files, one page per column and row group", {
  skip_if_no_gpu()
  sql <- "SELECT i::INTEGER AS i, CASE WHEN i % 5 = 2 THEN NULL ELSE i END::BIGINT AS l, i / 7.0::DOUBLE AS x,
            CASE WHEN i % 11 = 0 THEN NULL ELSE 'text ' || i END AS u, 'g' || (i % 20) AS g, i % 3 = 0 AS b,
            DATE '2020-01-01' + (i % 900)::INTEGER AS day
          FROM range(1, 9001) r(i)"
  for (codec in c("snappy", "zstd", "gzip", "uncompressed", "lz4_raw", "brotli")) {
    for (version in c("V1", "V2")) {
      f <- pr_duck(sql, sprintf(", CODEC '%s', PARQUET_VERSION %s, ROW_GROUP_SIZE 4096", codec, version))
      # (DuckDB's V2 files have encodings and brotli/lz4 has no host decoder here: any route will do)
      g <- read_parquet_gpu(f, lazy = TRUE)
      whole <- tryCatch(pr_run(g, identity, "file")$data, error = function(e) NULL)
      if (is.null(whole)) next  # (a codec this libcudf can't read)
      pr_expect(f, tibble::as_tibble(whole), pr_positions[c(1, 2, 3, 5, 6, 7)],
                pages = version == "V1" && !codec %in% c("lz4_raw", "brotli"))
    }
  }
})

test_that("several files, an empty one among them, and rows on both sides of a border", {
  skip_if_no_gpu()
  d <- pr_data()
  f <- withr::local_tempfile(pattern = letters[1:4], fileext = ".parquet")
  cut <- list(1:3000, 3001:3001, integer(), 3002:12000)
  for (k in 1:4) write_parquet_gpu(tbl_gpu(d[cut[[k]], ]), f[[k]], row_group_size = 2000)
  pr_expect(f, d, c(pr_positions, list(function(x) slice(x, 2990:3010), function(x) slice(x, c(3001, 12000, 1)),
                                       function(x) head(x, 3001), function(x) tail(x, 9000))))
})

test_that("only what holds the rows is read", {
  skip_if_no_gpu()
  d <- pr_data()
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 3000)
  g <- read_parquet_gpu(f, lazy = TRUE)
  expect_identical(pr_run(g, function(x) head(x, 7), "pages")$rows, 7)
  expect_identical(pr_run(g, function(x) slice(x, c(9, 9, 11000)), "pages")$rows, 2)
  expect_identical(pr_run(g, function(x) head(x, 7), "groups")$rows, 3000)
  expect_identical(pr_run(g, function(x) tail(x, 3001), "groups")$rows, 6000)
  expect_identical(pr_run(g, function(x) slice(x, c(1, 11999)), "groups")$rows, 6000)
  expect_identical(pr_run(g, function(x) head(x, 7), "file")$rows, 12000)
  # by default a few rows don't cost the file
  for (q in pr_positions[c(1, 2, 5, 8)]) expect_lte(pr_run(g, q)$rows, 3000)
  # only the columns that are needed
  invisible(pr_run(g, function(x) x |> select(u, x) |> head(3)))
  expect_setequal(parquet_last_read()$columns, c("u", "x"))
  withr::local_options(cuplyr.parquet_pushdown = FALSE)
  expect_identical(pr_run(g, function(x) head(x, 7))$route, "file")
})

test_that("positions as dplyr takes them", {
  skip_if_no_gpu()
  d <- pr_data(2500L)
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 1000)
  g <- read_parquet_gpu(f, lazy = TRUE)
  queries <- list(
    function(x) head(x, 0), function(x) tail(x, 0), function(x) head(x, Inf), function(x) tail(x, Inf),
    function(x) head(x, -2495), function(x) tail(x, -2495), function(x) head(x, -2500), function(x) tail(x, -9999),
    function(x) head(x, -Inf), function(x) head(x, 99999), function(x) head(x, 2.9), function(x) tail(x, 2.1),
    function(x) head(x), function(x) tail(x), function(x) slice(x), function(x) slice(x, 0), function(x) slice(x, NA, 2),
    function(x) slice(x, 2501), function(x) slice(x, 2501, 2500, 1e9), function(x) slice(x, 7, 7, 2, 7),
    function(x) slice(x, 2500:1), function(x) slice(x, -1), function(x) slice(x, -(3:2500)),
    function(x) slice_head(x, prop = 0.01), function(x) slice_tail(x, prop = 0.5), function(x) slice_head(x, n = -2400)
  )
  for (k in seq_along(queries)) {
    for (route in pr_routes) {
      expect_identical(pr_run(g, queries[[k]], route)$data, pr_plain(queries[[k]](d)), info = paste("query", k, route))
    }
  }
  # errors are those of the whole read
  said <- function(q, route) {
    old <- parquet_rows_route(route)
    on.exit(parquet_rows_route(old))
    tryCatch(collect(q(g)), error = function(e) conditionMessage(e))
  }
  for (q in list(function(x) slice(x, 1.5), function(x) slice(x, c(-1, 2)), function(x) head(x, "a"))) {
    want <- said(q, "file")
    expect_type(want, "character")
    for (route in pr_routes) expect_identical(said(q, route), want)
  }
})

test_that("a file without rows, and one without the row a position names", {
  skip_if_no_gpu()
  d <- pr_data(50L)[0, ]
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f)
  g <- read_parquet_gpu(f, lazy = TRUE)
  for (q in list(function(x) head(x, 3), function(x) tail(x, 3), function(x) slice(x, 1), function(x) head(x, -1))) {
    for (route in pr_routes) expect_identical(pr_run(g, q, route)$data, pr_plain(q(d)))
  }
})

test_that("below select(), rename() and a row-wise mutate(), and with steps after it", {
  skip_if_no_gpu()
  d <- pr_data()
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 3000)
  pr_expect(f, d, list(
    function(x) x |> select(u, x) |> head(5),
    function(x) x |> rename(z = x) |> select(z, id) |> tail(5),
    function(x) x |> mutate(y = x * 2, long = nchar(u) > 6L) |> slice(c(11000, 4)),
    function(x) x |> select(id, x) |> mutate(x = x + id) |> rename(w = x) |> head(3) |> mutate(v = w / 2),
    function(x) x |> head(4000) |> filter(id %% 2L == 0L) |> summarise(n = n(), top = max(id)),
    function(x) x |> head(500) |> tail(3),
    function(x) x |> tail(100) |> arrange(desc(id)) |> head(2),
    function(x) x |> group_by(k) |> head(4) |> ungroup()
  ))
})

test_that("a step that looks at other rows, or warns by them, sees all of them", {
  skip_if_no_gpu()
  d <- pr_data()
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 3000)
  g <- read_parquet_gpu(f, lazy = TRUE)
  queries <- list(
    function(x) x |> filter(id > 11000L) |> head(3), function(x) x |> filter(x > 0) |> tail(3),
    function(x) x |> filter(row_number() > 11990L) |> head(3),
    function(x) x |> mutate(r = cumsum(id %% 3L)) |> tail(3), function(x) x |> mutate(m = max(id)) |> head(3),
    function(x) x |> mutate(n = n(), r = row_number()) |> slice(11000), function(x) x |> mutate(p = lag(id)) |> slice(9000),
    function(x) x |> arrange(desc(id)) |> head(3), function(x) x |> distinct(k) |> head(3),
    function(x) x |> group_by(b) |> slice_head(n = 1), function(x) x |> slice(1:2, .by = b),
    function(x) x |> group_by(b) |> slice(2) |> ungroup()
  )
  for (k in seq_along(queries)) {
    for (route in c("rule", "pages")) {
      got <- pr_run(g, queries[[k]], route)
      want <- pr_plain(queries[[k]](d))
      expect_equal(got$data[do.call(order, got$data["id" %in% names(got$data)]), , drop = FALSE] |> `rownames<-`(NULL),
                   want[do.call(order, want["id" %in% names(want)]), , drop = FALSE] |> `rownames<-`(NULL),
                   info = paste("query", k, route))
      expect_identical(got$route, "file", info = paste("query", k, route))
    }
  }
  # dplyr evaluates a mutate() on every row, so an overflow in row 12000 warns whatever head() keeps
  big <- tibble::tibble(i = c(1:2999, .Machine$integer.max))
  write_parquet_gpu(tbl_gpu(big), f, row_group_size = 1000)
  g <- read_parquet_gpu(f, lazy = TRUE)
  expect_warning(collect(g |> mutate(j = i + 1L) |> head(2)), "NAs produced by integer overflow")
  # slice_sample() draws from all rows
  set.seed(1)
  expect_identical(nrow(collect(slice_sample(g, n = 5))), 5L)
})

test_that("a column whose read can warn or fail is read whole", {
  skip_if_no_gpu()
  f <- pr_duck("SELECT i::INTEGER AS i, (i / 3.0)::DECIMAL(38, 20) AS d FROM range(1, 5001) r(i)", ", ROW_GROUP_SIZE 2048")
  g <- read_parquet_gpu(f, lazy = TRUE)
  expect_warning(got <- pr_run(g, function(x) head(x, 3)), class = "cuplyr_warning_collect_precision")
  expect_identical(got$route, "file")
  # (without that column nothing can be rounded)
  expect_no_warning(got <- pr_run(g, function(x) x |> select(i) |> head(3), "pages"))
  expect_identical(got$route, "pages")
})

test_that("a file that changed after it was opened is noticed", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".parquet")
  put <- function(x) write_parquet_gpu(tbl_gpu(x), f, row_group_size = 1000)
  queries <- list(function(x) head(x, 2), function(x) tail(x, 2), function(x) slice(x, c(1500, 3)))
  put(tibble::tibble(a = 1:3000, k = "x"))
  first <- read_parquet_gpu(f, lazy = TRUE)
  expect_identical(collect(head(first, 1))$a, 1L)
  # new values of the same types and size: the file is read as it is now, as before
  was <- file.info(f)$mtime
  put(tibble::tibble(a = 5001:8000, k = "x"))
  Sys.setFileTime(f, was)
  for (route in pr_routes) {
    expect_identical(pr_run(first, function(x) head(x, 1), route)$data$a, 5001L)
    expect_identical(pr_run(first, function(x) tail(x, 1), route)$data$a, 8000L)
  }
  # more rows: tail() counts from the end of the file there is
  put(tibble::tibble(a = 1:4500, k = "x"))
  for (route in pr_routes) expect_identical(pr_run(first, function(x) tail(x, 1), route)$data$a, 4500L)
  # other types, and a second table that knows them
  put(tibble::tibble(a = as.double(1:3000), k = 1:3000))
  second <- read_parquet_gpu(f, lazy = TRUE)
  expect_identical(collect(head(second, 1))$k, 1L)
  for (route in pr_routes) {
    for (q in queries) {
      expect_error(pr_run(first, q, route), class = "cuplyr_error_parquet_schema_changed")
    }
  }
  unlink(f)
  for (route in pr_routes) expect_error(pr_run(first, queries[[1]], route), class = "cuplyr_error_parquet")
})

test_that("explain() names the rows a scan is asked for, and only then", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(pr_data(100L)), f)
  g <- read_parquet_gpu(f, lazy = TRUE)
  shown <- function(x) paste(capture.output(explain(x)), collapse = "\n")
  invisible(parquet_last_read(reset = TRUE))
  expect_match(shown(head(g, 3)), "rows needed: first 3", fixed = TRUE)
  expect_match(shown(g |> select(u, x) |> mutate(y = x * 2) |> tail(4)), "rows needed: last 4", fixed = TRUE)
  expect_match(shown(head(g, -3)), "rows needed: all but the last 3", fixed = TRUE)
  expect_match(shown(tail(g, -3)), "rows needed: all but the first 3", fixed = TRUE)
  expect_match(shown(slice(g, c(3, 9))), "rows needed: 2 by position", fixed = TRUE)
  for (q in list(g, filter(g, x > 0) |> head(3), arrange(g, x) |> head(3), slice(g, -1), mutate(g, r = row_number()) |> head(3))) {
    expect_no_match(shown(q), "rows needed", fixed = TRUE)
  }
  withr::with_options(list(cuplyr.parquet_pushdown = FALSE), expect_no_match(shown(head(g, 3)), "rows needed", fixed = TRUE))
  # nothing was read for it
  expect_null(parquet_last_read())
})

test_that("printing a scan reads what it did before", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(data.frame(a = 1:70000 + 0.5)), f)
  g <- read_parquet_gpu(f, lazy = TRUE)
  invisible(parquet_last_read(reset = TRUE))
  invisible(capture.output(print(g)))
  expect_null(parquet_last_read())  # (a row group of more than 65,536 rows isn't read to print it)
})

test_that("nothing stays on the GPU", {
  skip_if_no_gpu()
  d <- pr_data()
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 3000)
  g <- read_parquet_gpu(f, lazy = TRUE)
  used <- function() {
    gc()
    gc()
    gpu_sync()
    gpu_alloc_used_bytes()
  }
  for (route in pr_routes) invisible(pr_run(g, function(x) head(x, 5), route))
  before <- used()
  for (route in pr_routes) for (q in pr_positions) invisible(pr_run(g, q, route))
  expect_identical(used(), before)
})

test_that("the hook takes its four settings and nothing else", {
  expect_identical(parquet_rows_route(), "rule")
  old <- parquet_rows_route("groups")
  expect_identical(old, "rule")
  expect_identical(parquet_rows_route("rule"), "groups")
  expect_error(parquet_rows_route("some"))
})
