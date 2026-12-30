# #411 (items 3 and 4): host threads decompress the column chunks the GPU is slow at, and
# rewrite long or mostly distinct text into pages it reads well.
#
# Nothing a user sees may change apart from the time. So the oracle is libcudf alone (the
# option at 0), and the tests force every column chunk that can go through the host to do so.
#
# Hooks and facts these tests rely on:
#   options(cuplyr.parquet_host_threads = n): the most host threads, a whole number from 0 to
#     16, 4 by default; 0 turns the route off.
#   parquet_host_pages(mode): internal. With no argument the setting, with one sets it and
#     returns the old value invisibly.
#       "rule"     (default) a column chunk goes to the host when that is estimated faster
#       "all"      every chunk with a codec the host has is decompressed there, none rewritten
#       "rewrite"  as "all", and every chunk of a flat text column that can be is rewritten,
#                  uncompressed ones too
#   parquet_last_read()$host_chunks, $host_text: how many column chunks the last read took
#     through the host, and how many of those it rewrote (integers, 0 when none).
#
# The arrow_layout_*.parquet fixtures are laid out as arrow's writer does it: 2,000 rows in
# two row groups, every column optional, a dictionary page that is given up at 3,000 bytes,
# PLAIN pages of 2,500 bytes after it, every seventh row NA. `_v2` has version 2 data pages.

hp_modes <- c("all", "rewrite")
hp_file <- function(name) normalizePath(pq_fixture(paste0(name, ".parquet")))

hp_known <- function(n = 2000L) {
  i <- seq_len(n) - 1L
  x <- data.frame(
    i = i + 1L, l = as.numeric(i + 1L), d = (i + 1) / 4, s = paste("value", i + 1L),
    f = c("", "a", "\u00e9\u4e2d", "NA", "two\nlines")[i %% 5L + 1L], b = i %% 3L == 0L,
    day = as.Date("2020-01-01") + i %% 900L
  )
  x[i %% 7L == 3L, ] <- NA
  x
}

# A read as a plain data frame, INT64 as double, with how many chunks the host took; or the
# error's class and text.
hp_read <- function(paths, mode = "rule", threads = 4, lazy = FALSE, query = identity, ...) {
  withr::local_options(cuplyr.parquet_host_threads = threads)
  old <- parquet_host_pages(mode)
  on.exit(parquet_host_pages(old), add = TRUE)
  invisible(parquet_last_read(reset = TRUE))
  tryCatch({
    out <- as.data.frame(collect(query(read_parquet_gpu(paths, ..., lazy = lazy))))
    last <- parquet_last_read()
    out[] <- lapply(out, function(x) if (inherits(x, "integer64")) as.numeric(as.character(x)) else x)
    list(data = out, chunks = last$host_chunks, text = last$host_text)
  }, error = function(e) list(class = class(e), message = conditionMessage(e)))
}

# The same read by libcudf alone and through the host in every mode, eager and lazy.
hp_expect_same <- function(paths, ..., chunks = TRUE, text = NA) {
  gpu <- hp_read(paths, threads = 0, ...)
  expect_null(gpu$message)
  expect_identical(c(gpu$chunks, gpu$text), c(0L, 0L))
  for (mode in hp_modes) {
    for (lazy in c(FALSE, TRUE)) {
      host <- hp_read(paths, mode, lazy = lazy, ...)
      expect_identical(host$data, gpu$data, info = paste(mode, lazy))
      if (isTRUE(chunks)) expect_gt(host$chunks, 0L)
      if (mode == "all") expect_identical(host$text, 0L)
      if (mode == "rewrite" && isTRUE(text)) expect_gt(host$text, 0L)
    }
  }
  expect_identical(hp_read(paths, "rule", ...)$data, gpu$data)
  invisible(gpu$data)
}

hp_duck <- function(sql, options = "", envir = parent.frame()) {
  skip_if_not_installed("duckdb")
  path <- withr::local_tempfile(fileext = ".parquet", .local_envir = envir)
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, sprintf("COPY (%s) TO '%s' (FORMAT parquet%s)", sql, path, options))
  path
}

test_that("files laid out as arrow writes them give the values that are in them", {
  skip_if_no_gpu()
  want <- hp_known()
  for (f in c("arrow_layout_snappy", "arrow_layout_gzip_v2", "arrow_layout_zstd_v2")) {
    got <- hp_expect_same(hp_file(f), text = TRUE)
    expect_identical(got, want, info = f)
    # 7 columns, 2 row groups; the two text columns are the ones rewritten
    expect_identical(hp_read(hp_file(f), "all")$chunks, 14L, info = f)
    expect_identical(hp_read(hp_file(f), "rewrite")[c("chunks", "text")], list(chunks = 14L, text = 4L), info = f)
  }
  # nothing to decompress: only text is taken, to be rewritten
  none <- hp_file("arrow_layout_none")
  expect_identical(hp_read(none, "all")[c("chunks", "text")], list(chunks = 0L, text = 0L))
  got <- hp_read(none, "rewrite")
  expect_identical(got$data, want)
  expect_identical(got[c("chunks", "text")], list(chunks = 4L, text = 4L))
})

test_that("one thread, more threads than chunks, and the option at 0", {
  skip_if_no_gpu()
  f <- hp_file("arrow_layout_snappy")
  want <- hp_known()
  for (n in c(1, 2, 16)) {
    for (mode in hp_modes) expect_identical(hp_read(f, mode, threads = n)$data, want, info = paste(mode, n))
  }
  off <- hp_read(f, "rewrite", threads = 0)
  expect_identical(off, list(data = want, chunks = 0L, text = 0L))
})

test_that("DuckDB's files read the same, every codec and text of every shape", {
  skip_if_no_gpu()
  sql <- "SELECT i::INTEGER AS i, CASE WHEN i % 5 = 2 THEN NULL ELSE i END::BIGINT AS l,
            CASE WHEN i % 11 = 0 THEN NULL ELSE sqrt(i) END AS x, DATE '2001-01-01' + (i % 4000)::INTEGER AS day,
            TIMESTAMP '2020-01-01' + to_seconds(i) AS t, i % 3 = 0 AS b,
            'u' || i AS uniq, CASE WHEN i % 4 = 1 THEN NULL ELSE 'order ' || i || ' of \u00e9 ' || (i * 7919 % 1000) END AS note,
            CASE WHEN i % 997 = 0 THEN repeat('long ' || i, 400) ELSE '' END AS skew,
            CASE i % 4 WHEN 0 THEN '' WHEN 1 THEN 'NA' WHEN 2 THEN NULL ELSE 'x' END AS few,
            NULL::VARCHAR AS none, '' AS blank
          FROM range(30000) r(i)"
  for (z in c("snappy", "zstd", "gzip", "uncompressed", "lz4_raw")) {
    f <- hp_duck(sql, sprintf(", COMPRESSION %s, ROW_GROUP_SIZE 20480", z))
    got <- hp_expect_same(f, chunks = !z %in% c("uncompressed", "lz4_raw"))
    expect_identical(nrow(got), 30000L, info = z)
    expect_identical(got$uniq, paste0("u", 0:29999), info = z)
    expect_identical(sum(is.na(got$note)), 7500L, info = z)
  }
})

test_that("cuplyr's own files, several files at once and files without rows", {
  skip_if_no_gpu()
  dir <- withr::local_tempdir()
  want <- hp_known()
  p <- file.path(dir, c("a.parquet", "b.parquet", "zero.parquet"))
  write_parquet_gpu(tbl_gpu(want), p[[1L]], row_group_size = 700)
  write_parquet_gpu(tbl_gpu(want[2000:1, ]), p[[2L]], compression = "zstd")
  write_parquet_gpu(tbl_gpu(want[0L, ]), p[[3L]])
  both <- rbind(want, want[2000:1, ])
  rownames(both) <- NULL
  expect_identical(hp_expect_same(p[1:2]), both)
  expect_identical(hp_expect_same(p[c(1L, 3L, 2L)]), both)
  expect_identical(nrow(hp_expect_same(p[[3L]], chunks = NA)), 0L)
})

test_that("a pushed filter, chosen columns and a printed table", {
  skip_if_no_gpu()
  f <- hp_file("arrow_layout_snappy")
  want <- hp_known()
  keep <- which(want$i > 1500L & want$i < 1700L)
  q <- function(x) x |> filter(i > 1500L, i < 1700L) |> select(s, d)
  got <- hp_expect_same(f, query = q)
  expect_identical(got, want[keep, c("s", "d")], ignore_attr = "row.names")
  # only the second row group can match: its three columns
  expect_identical(hp_read(f, "all", lazy = TRUE, query = q)$chunks, 3L)
  expect_identical(hp_expect_same(f, columns = c("f", "i")), want[c("f", "i")])
  shown <- function(mode, threads) {
    withr::local_options(cuplyr.parquet_host_threads = threads)
    old <- parquet_host_pages(mode)
    on.exit(parquet_host_pages(old), add = TRUE)
    g <- read_parquet_gpu(f, lazy = TRUE) |> select(i, s)
    c(utils::capture.output(print(g)), utils::capture.output(explain(g)), utils::capture.output(print(head(g, 3L))))
  }
  expect_identical(shown("rewrite", 4), shown("rule", 0))
})

test_that("text pages larger than the buffers, and more than one page's worth of rows", {
  skip_if_no_gpu()
  # one page of about 6 MB, and one of 60,000 short strings with NAs
  f <- hp_duck("SELECT CASE WHEN i % 9 = 4 THEN NULL ELSE repeat(chr((65 + i % 26)::INTEGER) || i, 50) END AS big
                FROM range(20000) r(i)")
  got <- hp_expect_same(f, text = TRUE)
  expect_identical(got$big[c(1L, 2L, 5L, 20000L)],
                   c(strrep("A0", 50), strrep("B1", 50), NA, strrep(paste0(LETTERS[19999 %% 26 + 1], 19999), 50)))
  f <- hp_duck("SELECT CASE WHEN i % 3 = 0 THEN NULL ELSE 'n' || i END AS s FROM range(60000) r(i)", ", COMPRESSION uncompressed")
  got <- hp_expect_same(f, text = TRUE, chunks = NA)
  expect_identical(got$s, ifelse(0:59999 %% 3 == 0, NA, paste0("n", 0:59999)))
})

test_that("by the rule, distinct text of DuckDB is rewritten and large gzip pages go to the host", {
  skip_if_no_gpu()
  f <- hp_duck("SELECT 'u' || lpad((i * 7919 % 245760)::VARCHAR, 11, '0') AS u FROM range(245760) r(i)")
  got <- hp_read(f)
  expect_gt(got$text, 0L)
  expect_identical(got$data, hp_read(f, threads = 0)$data)
  f <- hp_duck("SELECT i::DOUBLE / 7 AS x FROM range(245760) r(i)", ", COMPRESSION gzip")
  got <- hp_read(f)
  expect_gt(got$chunks, 0L)
  expect_identical(got$data$x, (0:245759) / 7)
})

test_that("a file changed after it was opened is the same error on both routes", {
  skip_if_no_gpu()
  dir <- withr::local_tempdir()
  f <- file.path(dir, "a.parquet")
  msg <- function(mode, threads) {
    withr::local_options(cuplyr.parquet_host_threads = threads)
    old <- parquet_host_pages(mode)
    on.exit(parquet_host_pages(old), add = TRUE)
    file.copy(hp_file("arrow_layout_snappy"), f, overwrite = TRUE)
    g <- read_parquet_gpu(f, lazy = TRUE)
    write_parquet_gpu(tbl_gpu(data.frame(z = 1:3)), f)
    tryCatch({ collect(g); "no error" }, error = conditionMessage)
  }
  want <- msg("rule", 0)
  expect_false(identical(want, "no error"))
  for (mode in hp_modes) expect_identical(msg(mode, 4), want)
})

test_that("the option takes a whole number from 0 to 16", {
  expect_identical(as.numeric(cuplyr_opt("parquet_host_threads")), 4)
  for (bad in list(1.5, -1, 17, "many", NA, c(1, 2))) {
    withr::local_options(cuplyr.parquet_host_threads = bad)
    expect_warning(v <- cuplyr_opt("parquet_host_threads"), "parquet_host_threads")
    expect_identical(as.numeric(v), 4)
  }
})

test_that("text sizes moved from one page to another give no wrong string", {
  skip_if_no_gpu()
  r <- 0:49999
  want <- ifelse(r %% 17L == 0L, NA_character_, paste0("v", r %/% 5000L))
  skip_if(startsWith(as.character(cuplyr_build_versions()[["libcudf"]]), "26.02"), "libcudf 26.02 needs the list of sizes")
  expect_identical(hp_read(hp_file("page_index_sizes_moved"), threads = 0)$data$s, want)
  for (mode in hp_modes) expect_identical(hp_read(hp_file("page_index_sizes_moved"), mode)$data$s, want)
})

test_that("a damaged file that libcudf refuses gives the same error through the host, never rows", {
  skip_if_no_gpu()
  # The first page's header says that its kind (byte 5) or its size (byte 7) is of another type.
  # libcudf judges that before it decompresses anything. With other damage, in the numbers of the
  # header or inside a page, its answer depends on what lies next to the page in memory, and now and
  # then it breaks the GPU for the session: nothing to test against here. The error bits it puts in
  # the message depend on that too. (test-parity-411b-page-headers.R changes the other headers.)
  f <- withr::local_tempfile(fileext = ".parquet")
  answer <- function(...) {
    got <- hp_read(f, ...)
    if (!is.null(got$message)) got$message <- gsub("0x[0-9a-f]+", "", got$message)
    got
  }
  for (name in c("arrow_layout_snappy", "arrow_layout_none", "arrow_layout_gzip_v2", "arrow_layout_zstd_v2")) {
    b <- readBin(hp_file(name), "raw", 1e6)
    expect_identical(b[c(5, 7)], as.raw(c(0x15, 0x15)))
    refused <- 0L
    for (at in c(5, 7)) {
      for (type in setdiff(0:15, 5L)) {
        bad <- b
        bad[at] <- as.raw(0x10 + type)
        writeBin(bad, f)
        want <- answer(threads = 0)
        if (is.null(want$message)) next
        refused <- refused + 1L
        expect_true("cuplyr_error_parquet_invalid" %in% want$class, info = paste(name, at, type))
        for (mode in hp_modes) expect_identical(answer(mode), want, info = paste(name, at, type, mode))
      }
    }
    expect_identical(refused, 30L)
  }
  expect_identical(hp_read(hp_file("arrow_layout_snappy"), "rewrite")$data, hp_known())
})
