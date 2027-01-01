# #412: pages and row groups of the rows that head(), tail() and slice() take from a parquet scan.
#
# test-parity-412-rows.R compares with dplyr and test-parity-412-damage.R has damaged files. Here: pages that no writer at
# hand makes on demand, from files put together byte by byte; row groups left out where a read starts over; the choice
# between the two; and a machine that is short of something. The hooks are described in test-parity-412-rows.R, ph_* are in
# helper-parquet-host.R.

pw_run <- function(paths, query, route = "pages", ...) {
  old <- parquet_rows_route(route)
  on.exit(parquet_rows_route(old))
  invisible(parquet_last_read(reset = TRUE))
  data <- as.data.frame(collect(query(read_parquet_gpu(paths, lazy = TRUE, ...))))
  c(list(data = data), parquet_last_read()[c("route", "rows_read")])
}

# ---- a file of uncompressed pages ----

pw_int <- function(v, type = 5) list(type, ph_number(v))
pw_varint <- function(v) {
  out <- raw()
  while (v >= 128) {
    out <- c(out, as.raw(v %% 128 + 128))
    v <- v %/% 128
  }
  c(out, as.raw(v))
}
pw_bytes <- function(b) list(8, c(pw_varint(length(b)), b))
pw_flag <- function(v) list(if (v) 1 else 2, raw())
# `...`: the fields by their ids, each list(type, bytes). NULL: left out.
pw_struct <- function(...) {
  fields <- Filter(Negate(is.null), list(...))
  ids <- as.integer(names(fields))
  list(12, c(unlist(Map(function(step, f) c(as.raw(16 * step + f[[1L]]), f[[2L]]), diff(c(0L, ids)), fields)), as.raw(0)))
}
pw_list <- function(items) {
  n <- length(items)
  head <- if (n < 15) as.raw(16 * n + items[[1L]][[1L]]) else c(as.raw(240 + items[[1L]][[1L]]), pw_varint(n))
  list(9, c(head, unlist(lapply(items, `[[`, 2L))))
}
pw_le <- function(v) writeBin(as.integer(v), raw(), endian = "little")

# Bits or numbers of up to 8 bits, each a run of its own length.
pw_runs <- function(v) {
  r <- rle(as.integer(v))
  unlist(Map(function(n, x) c(pw_varint(2 * n), as.raw(x)), r$lengths, r$values))
}
# DELTA_BINARY_PACKED for values that change by the same step throughout.
pw_steps <- function(v) {
  step <- if (length(v) > 1L) v[2L] - v[1L] else 0
  blocks <- ceiling((length(v) - 1) / 128)
  c(pw_varint(128), pw_varint(4), pw_varint(length(v)), ph_number(if (length(v)) v[1L] else 0),
    rep(c(ph_number(step), raw(4)), max(blocks, 0)))
}
pw_strings <- function(s) unlist(lapply(s, function(x) c(pw_le(nchar(x, "bytes")), charToRaw(x))))

# Doubles in BYTE_STREAM_SPLIT.
pw_split <- function(v) as.vector(t(matrix(writeBin(as.double(v), raw(), endian = "little"), nrow = 8)))

# A data page: `x` its rows, `values` the bytes of those that aren't NA. `stats`: bytes of a maximum in its header.
pw_page <- function(x, enc, values, v2 = FALSE, stats = NULL, pack = identity, levels = pw_runs(!is.na(x))) {
  if (!v2) levels <- c(pw_le(length(levels)), levels)
  body <- c(levels, values)
  size <- pw_int(length(body))
  unc <- length(body)
  body <- pack(body)  # (not for v2, which doesn't pack the levels)
  packed <- pw_int(length(body))
  stats <- if (!is.null(stats)) pw_struct(`1` = pw_bytes(stats))
  head <- if (v2) {
    pw_struct(`1` = pw_int(3), `2` = size, `3` = size, `8` = pw_struct(
      `1` = pw_int(length(x)), `2` = pw_int(sum(is.na(x))), `3` = pw_int(length(x)), `4` = pw_int(enc),
      `5` = pw_int(length(levels)), `6` = pw_int(0), `7` = pw_flag(FALSE), `8` = stats))
  } else {
    pw_struct(`1` = pw_int(0), `2` = size, `3` = packed, `5` = pw_struct(
      `1` = pw_int(length(x)), `2` = pw_int(enc), `3` = pw_int(3), `4` = pw_int(3), `5` = stats))
  }
  list(bytes = c(head[[2L]], body), rows = length(x), enc = enc, unc = length(head[[2L]]) + unc)
}
pw_gzip <- function(b) {
  to <- withr::local_tempfile()
  con <- gzfile(to, "wb")
  writeBin(b, con)
  close(con)
  readBin(to, raw(), file.size(to))
}
pw_dictionary <- function(values, n, pack = identity) {
  body <- pack(values)
  head <- pw_struct(`1` = pw_int(2), `2` = pw_int(length(values)), `3` = pw_int(length(body)),
                    `7` = pw_struct(`1` = pw_int(n), `2` = pw_int(0)))
  list(bytes = c(head[[2L]], body), rows = 0, enc = 0, unc = length(head[[2L]]) + length(values))
}

# `columns`: a named list of list(type, converted, pages), one row group. `codec`: that of the pages. `named`: does the
# footer name the dictionaries? Else it gives their places as those of the first data pages, as Polars did before
# February 2026 and parquet-mr 1.8.
pw_write <- function(columns, codec = 0, named = TRUE, envir = parent.frame()) {
  path <- withr::local_tempfile(fileext = ".parquet", .local_envir = envir)
  out <- charToRaw("PAR1")
  chunks <- list()
  for (name in names(columns)) {
    col <- columns[[name]]
    at <- length(out)
    bytes <- unlist(lapply(col$pages, `[[`, "bytes"))
    rows <- sum(vapply(col$pages, `[[`, 1, "rows"))
    dictionary <- col$pages[[1L]]$rows == 0
    size <- pw_int(length(bytes), 6)
    unc <- pw_int(sum(vapply(col$pages, function(p) as.double(p$unc %||% length(p$bytes)), 1)), 6)
    chunks[[name]] <- pw_struct(`2` = pw_int(at, 6), `3` = pw_struct(
      `1` = pw_int(col$type), `2` = pw_list(lapply(unique(c(3, vapply(col$pages, `[[`, 1, "enc"))), pw_int)),
      `3` = pw_list(list(pw_bytes(charToRaw(name)))), `4` = pw_int(codec), `5` = pw_int(rows, 6), `6` = unc, `7` = size,
      `9` = pw_int(at + if (dictionary && named) length(col$pages[[1L]]$bytes) else 0, 6),
      `11` = if (dictionary && named) pw_int(at, 6)))
    out <- c(out, bytes)
  }
  schema <- c(
    list(pw_struct(`4` = pw_bytes(charToRaw("schema")), `5` = pw_int(length(columns)))),
    unname(Map(function(name, col) {
      pw_struct(`1` = pw_int(col$type), `3` = pw_int(1), `4` = pw_bytes(charToRaw(name)),
                `6` = if (!is.null(col$converted)) pw_int(col$converted))
    }, names(columns), columns))
  )
  group <- pw_struct(`1` = pw_list(unname(chunks)), `2` = pw_int(length(out), 6), `3` = pw_int(rows, 6))
  foot <- pw_struct(`1` = pw_int(2), `2` = pw_list(schema), `3` = pw_int(rows, 6), `4` = pw_list(list(group)))[[2L]]
  writeBin(c(out, foot, pw_le(length(foot)), charToRaw("PAR1")), path)
  path
}

test_that("every kind of page gives its rows, wherever they are in it", {
  skip_if_no_gpu()
  present <- function(x) x[!is.na(x)]
  gap <- function(x, at) replace(x, at, NA)
  plain <- function(x) writeBin(present(x), raw(), endian = "little")

  steps <- list(gap(1:300 * 7L, c(1, 100, 300)), rep(NA_integer_, 200), 5000L - 1:400)
  texts <- list(rep(c("", "", "ab"), length.out = 300), gap(rep("", 200), c(1, 200)), rep(NA_character_, 400))
  words <- c("one", "", "\u00e9\u4e2d")
  codes <- list(rep(1:3, 100), gap(rep(2:3, each = 100), 101:120))
  other <- sprintf("not in it %d", 1:400)
  flags <- list(rep(c(TRUE, FALSE), c(290, 10)), rep(NA, 200), gap(rep(c(TRUE, FALSE), 200), 399))
  least <- list(gap(1:300, 7), rep(NA_integer_, 200), c(1:399, 8L))
  lengths <- function(x) pw_steps(nchar(present(x), "bytes"))

  f <- pw_write(list(
    steps = list(type = 1, pages = Map(function(x, v2) pw_page(x, 5, pw_steps(present(x)), v2),
                                       list(1:300 * 7L, steps[[2]], steps[[3]]), c(FALSE, TRUE, TRUE))),
    # (strings all of one length in a page, or none)
    empty = list(type = 6, converted = 0, pages = Map(function(x, v2) pw_page(x, 6, lengths(x), v2),
                                                      list(rep("", 300), texts[[2]], texts[[3]]), c(TRUE, FALSE, TRUE))),
    text = list(type = 6, converted = 0, pages = lapply(texts, function(x) pw_page(x, 0, pw_strings(present(x)), stats = raw(3000)))),
    # a dictionary that the writer gives up on
    coded = list(type = 6, converted = 0, pages = c(
      list(pw_dictionary(pw_strings(words), 3)),
      Map(function(x, v2) pw_page(x, 8, c(as.raw(2), pw_runs(present(x) - 1L)), v2), codes, c(FALSE, TRUE)),
      list(pw_page(other, 0, pw_strings(other))))),
    flag = list(type = 0, pages = lapply(flags, function(x) {
      runs <- pw_runs(present(x))
      pw_page(x, 3, c(pw_le(length(runs)), runs), v2 = TRUE)
    })),
    # R's NA as a value, and as a null
    least = list(type = 1, pages = Map(function(x, v2) {
      v <- plain(x)
      if (length(v)) v[5:8] <- as.raw(c(0, 0, 0, 0x80))
      pw_page(x, 0, v, v2, stats = raw(1500))
    }, least, c(TRUE, FALSE, TRUE)))
  ))
  least[[1]][2] <- least[[3]][2] <- NA
  want <- data.frame(
    steps = c(1:300 * 7L, steps[[2]], steps[[3]]), empty = c(rep("", 300), texts[[2]], texts[[3]]), text = unlist(texts),
    coded = c(words[unlist(codes)], other), flag = unlist(flags), least = unlist(least)
  )
  whole <- pw_run(f, identity, "file")$data
  expect_identical(whole, want)
  for (rows in list(1:7, 2, 295:305, 300, 301, c(1, 300, 301, 500, 501, 900), 310:320, 495:510, 890:900, 1:900, seq(3, 900, 13))) {
    for (route in c("pages", "groups", "rule")) {
      got <- pw_run(f, function(x) slice(x, rows), route)
      expect_identical(got$data, `rownames<-`(want[rows, ], NULL), info = paste(route, rows[1]))
      if (route == "pages") expect_identical(got$route, "pages")
    }
  }
})

# The column chunks that go through the host for a BYTE_STREAM_SPLIT page without a value: none where libcudf reads it.
pw_split_chunks <- function(n) {
  if (grepl("^26[.](06|08|10|12)[.]", cuplyr_build_versions()[["libcudf"]])) as.integer(n) else 0L
}

test_that("BYTE_STREAM_SPLIT pages without a value are read, however their levels say so", {
  skip_if_no_gpu()
  none <- function(n) rep(NA_real_, n)
  page <- function(x, ...) pw_page(x, 9, pw_split(x[!is.na(x)]), ...)
  zeros <- function(rows, n) rep(c(pw_varint(2 * rows), as.raw(0)), n)  # `n` runs of `rows` missing ones
  packed <- function(groups) c(pw_varint(2 * groups + 1), raw(groups))
  levels <- list(
    runs = list(1000, zeros(250, 4)), packed = list(1000, packed(125)), padded = list(1001, packed(126)),
    both = list(1000, c(packed(63), zeros(496, 1))), row = list(1, zeros(1, 1)), one = list(3, packed(1)),
    # (of 1,000 rows, levels of 144 bytes are the longest that are looked for)
    most = list(1000, c(zeros(13, 64), zeros(21, 8)))
  )
  for (name in names(levels)) {
    n <- levels[[name]][[1]]
    for (v2 in c(FALSE, TRUE)) {
      x <- list(1:20 / 4, none(n), c(none(9), 2.5), c(-1, none(999)), none(5))
      pages <- list(page(x[[1]]), page(x[[2]], v2, levels = levels[[name]][[2]]), page(x[[3]], v2), page(x[[4]], !v2), page(x[[5]], !v2))
      f <- pw_write(list(x = list(type = 5, pages = pages)))
      for (threads in c(0, 4)) {
        got <- ph_read(f, threads = threads)
        expect_identical(got$data, list(x = unlist(x)), info = paste(name, v2, threads, got$message))
        expect_identical(got$chunks, pw_split_chunks(1))
      }
    }
  }
  # compressed, and the only page
  for (x in list(none(1), none(5000))) {
    f <- pw_write(list(x = list(type = 5, pages = list(page(x, pack = pw_gzip)))), codec = 2)
    expect_identical(ph_read(f, threads = 0)$data, list(x = x))
  }
})

test_that("a few values in a BYTE_STREAM_SPLIT page stay what they are on both sides of the size that is looked for", {
  skip_if_no_gpu()
  # 1,000 rows: up to 148 bytes, of which 4 are the length of the levels and up to 9 the levels. (`none` is what makes the
  # reader look at all.)
  none <- rep(NA_real_, 1000)
  for (values in 14:20) {
    x <- c(rep(NA, 1000 - values), seq_len(values) / 8)
    page <- pw_page(x, 9, pw_split(x[!is.na(x)]))
    f <- pw_write(list(x = list(type = 5, pages = list(page)), none = list(type = 5, pages = list(pw_page(none, 9, raw())))))
    for (threads in c(0, 4)) {
      got <- ph_read(f, threads = threads)
      expect_identical(got$data, list(x = x, none = none), info = paste(values, threads))
      expect_identical(got$chunks, pw_split_chunks(1 + (length(pw_runs(!is.na(x))) + 4 + 8 * values <= 148)), info = values)
    }
  }
})

test_that("a chunk of every kind of page keeps its values beside BYTE_STREAM_SPLIT pages without one", {
  skip_if_no_gpu()
  plain <- function(x) writeBin(x[!is.na(x)], raw(), endian = "little")
  none <- function(n) rep(NA_real_, n)
  dictionary <- c(1.5, -2.25, 1e300)
  codes <- replace(rep(1:3, length.out = 500), c(1, 77, 500), NA)
  x <- list(dictionary[codes], none(300), none(400), c(none(9), 1:90 / 8, NA), none(700), 1:250 / 16)
  text <- replace(sprintf("t%d", 1:2250), c(5, 900:950), NA)
  for (how in c("v1", "v2", "gzip")) {
    v2 <- how == "v2"
    pack <- if (how == "gzip") pw_gzip else identity
    columns <- list(
      x = list(type = 5, pages = list(
        pw_dictionary(plain(dictionary), 3, pack),
        pw_page(x[[1]], 8, c(as.raw(2), pw_runs(codes[!is.na(codes)] - 1L)), v2, pack = pack),
        pw_page(x[[2]], 8, as.raw(2), v2, pack = pack),
        pw_page(x[[3]], 9, raw(), v2, pack = pack),
        pw_page(x[[4]], 9, pw_split(x[[4]][!is.na(x[[4]])]), v2, pack = pack),
        pw_page(x[[5]], 9, raw(), v2, pack = pack, stats = raw(3000)),
        pw_page(x[[6]], 0, plain(x[[6]]), v2, pack = pack))),
      text = list(type = 6, converted = 0, pages = list(pw_page(text, 0, pw_strings(text[!is.na(text)]), v2, pack = pack)))
    )
    for (named in c(TRUE, FALSE)) {
      f <- pw_write(columns, codec = if (how == "gzip") 2 else 0, named = named)
      for (mode in c("rule", "all", "rewrite")) {
        for (threads in c(0, 4)) {
          got <- ph_read(f, mode, threads)
          expect_identical(got$data, list(x = unlist(x), text = text), info = paste(how, named, mode, threads, got$message))
        }
      }
    }
  }
})

test_that("files with such pages are read without an open file, pinned memory or threads", {
  skip_if_no_gpu()
  files <- ph_file(c("split_empty_pages_v1_none", "split_empty_pages_v1_snappy", "duckdb_v2_empty_group"))
  want <- lapply(files, function(f) ph_read(f)$data)
  expect_true(all(lengths(want) > 0))
  withr::defer(gpu_parquet_host_simulate("none"))
  for (what in c("open", "pinned", "threads")) {
    gpu_parquet_host_simulate(what)
    for (k in seq_along(files)) {
      for (mode in c("rule", "all")) {
        for (threads in c(0, 4)) expect_identical(ph_read(files[k], mode, threads)$data, want[[k]], info = paste(what, k, mode, threads))
      }
    }
  }
})

test_that("a read that starts again for such a page ends, whatever else is in the file, and leaves nothing on the GPU", {
  skip_if_no_gpu()
  plain <- function(x) writeBin(x, raw(), endian = "little")
  column <- function(x, enc, values, pack = pw_gzip) list(type = 5, pages = list(pw_page(x, enc, values, pack = pack)))
  none <- rep(NA_real_, 2000)
  x <- 1:2000 / 8
  # pages of two gzip members start a read again too
  members <- function(b) c(pw_gzip(b[1:9000]), pw_gzip(b[-(1:9000)]))
  both <- pw_write(list(none = column(none, 9, raw()), x = column(x, 0, plain(x), members)), codec = 2)
  lz4 <- ph_file("split_empty_pages_v1_lz4")
  invisible(ph_read(both))
  before <- ph_used()
  for (mode in c("rule", "all", "rewrite")) {
    for (threads in c(0, 4)) {
      info <- paste(mode, threads)
      expect_identical(ph_read(both, mode, threads)$data, list(none = none, x = x), info = info)
      expect_identical(ph_read(c(both, both), mode, threads, lazy = TRUE, query = function(t) tail(t, 2001))$data,
                       list(none = rep(NA_real_, 2001), x = c(2000 / 8, x)), info = info)
      expect_identical(ph_used(), before, info = info)
      if (pw_split_chunks(1) == 0L) next
      expect_match(ph_read(lz4, mode, threads, columns = c("f64", "id"))$message, "as in column 'f64'. Leave it out", fixed = TRUE)
      expect_match(ph_read(c(lz4, lz4), mode, threads, columns = c("f64", "id", "i32"))$message,
                   "as in columns 'f64', 'i32'. Leave them out", fixed = TRUE)
      # (beside a file that the host can mend)
      expect_match(ph_read(c(ph_file("split_empty_pages_v1_snappy"), lz4), mode, threads, columns = "f32")$message, "'f32'", fixed = TRUE)
      expect_identical(ph_used(), before, info = info)
    }
  }
})

test_that("row groups are left out also where the read of the others starts over", {
  skip_if_no_gpu()
  set.seed(1)
  n <- 9000L
  d <- data.frame(id = seq_len(n), x = round(rnorm(n), 2), s = sample(c("a", "b", NA), n, TRUE), i = c(NA, 2:n))
  d$f <- factor(sample(c("u", "v"), n, TRUE), levels = c("v", "u"))
  f <- withr::local_tempfile(pattern = c("a", "b", "c"), fileext = ".parquet")
  part <- split(seq_len(n), rep(1:3, c(4000, 1000, 4000)))
  for (k in 1:3) write_parquet_gpu(tbl_gpu(d[part[[k]], ]), f[k], compression = "zstd", row_group_size = 1000)
  rows <- list(1:3, c(3999, 4001, 5000), 4500, c(1, 9000), c(8999, 2500, 2500))
  for (mode in c("rule", "all", "rewrite")) {
    old <- parquet_host_pages(mode)
    for (threads in c(0, 1, 4)) {
      withr::with_options(list(cuplyr.parquet_host_threads = threads), {
        for (r in rows) {
          got <- pw_run(f, function(x) slice(x, r), "groups")
          expect_identical(got$data, `rownames<-`(d[r, ], NULL), info = paste(mode, threads, r[1]))
          expect_identical(got$rows_read, 1000 * length(unique((r - 1) %/% 1000)), info = paste(mode, threads, r[1]))
        }
      })
    }
    parquet_host_pages(old)
  }
  # pages of several gzip members, which start a read again
  many <- rep(ph_file("gzip_members"), 3)
  whole <- pw_run(many, identity, "file")$data
  for (route in c("groups", "pages")) {
    for (threads in c(0, 4)) {
      withr::local_options(cuplyr.parquet_host_threads = threads)
      got <- pw_run(many, function(x) slice(x, c(1, 2500, 2501)), route)
      expect_identical(got$data, `rownames<-`(whole[c(1, 2500, 2501), ], NULL))
    }
  }
})

test_that("a few rows come from pages, most rows don't, and the options have their say", {
  skip_if_no_gpu()
  n <- 400000L
  d <- data.frame(id = seq_len(n), s = sprintf("%070d of many long strings", seq_len(n)))
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, compression = "none", row_group_size = 50000)
  few <- function(x) head(x, 5)
  most <- function(x) head(x, n - 5L)  # (all row groups: that is the file)
  expect_identical(pw_run(f, few, "rule")$route, "pages")
  got <- pw_run(f, most, "rule")
  expect_identical(got$route, "file")
  expect_identical(got$data, d[seq_len(n - 5L), ])
  # nothing is estimated where the host has no part
  withr::with_options(list(cuplyr.parquet_host_threads = 0), {
    for (route in c("rule", "pages")) {
      got <- pw_run(f, few, route)
      expect_identical(got$route, "groups")
      expect_identical(got$rows_read, 50000)
      expect_identical(got$data, d[1:5, ])
    }
  })
  withr::with_options(list(cuplyr.parquet_pushdown = FALSE), {
    for (route in c("rule", "pages", "groups")) {
      got <- pw_run(f, few, route)
      expect_identical(got$route, "file")
      expect_identical(got$data, d[1:5, ])
    }
  })
})

test_that("a factor's codes are those of a whole read, also with many levels", {
  skip_if_no_gpu()
  n <- 30000L
  levels <- rev(sprintf("level \u00e9 %d", 1:20000))
  d <- data.frame(id = seq_len(n), f = factor(levels[(seq_len(n) * 7L) %% 20000L + 1L], levels = levels))
  d$f[c(5, 29990)] <- NA
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 8000)
  for (route in c("pages", "groups", "rule")) {
    expect_identical(pw_run(f, function(x) head(x, 8), route)$data, d[1:8, ], info = route)
    expect_identical(pw_run(f, function(x) tail(x, 12), route)$data, `rownames<-`(tail(d, 12), NULL), info = route)
  }
})

test_that("without an open file, pinned memory or threads of its own the rows are the same", {
  skip_if_no_gpu()
  n <- 300000L
  d <- data.frame(id = seq_len(n), x = seq_len(n) / 3, s = sprintf("text %d", seq_len(n)))
  d$x[seq(2, n, 9)] <- NA
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, compression = "zstd", row_group_size = 40000)
  withr::defer(gpu_parquet_host_simulate("none"))
  for (what in c("open", "pinned", "threads")) {
    gpu_parquet_host_simulate(what)
    for (route in c("rule", "pages", "groups")) {
      got <- pw_run(f, function(x) slice(x, c(1, 150000, 299999)), route)
      expect_identical(got$data, `rownames<-`(d[c(1, 150000, 299999), ], NULL), info = paste(what, route))
      # (without a file of its own there is nothing to read pages from)
      if (route == "pages") expect_identical(got$route, if (what == "open") "groups" else "pages", info = what)
    }
    expect_identical(pw_run(f, function(x) head(x, 250000))$data, d[1:250000, ], info = what)
    if (what == "pinned") expect_identical(gpu_parquet_host_pinned(FALSE), 0)
    gpu_parquet_host_simulate("none")
  }
})

test_that("a GPU without room for the rows is asked again, and then it is that error", {
  skip_if_no_gpu()
  d <- data.frame(id = 1:5000, s = sprintf("text %d", 1:5000))
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f)
  withr::defer(gpu_oom_inject(0L))
  old <- parquet_rows_route("pages")
  withr::defer(parquet_rows_route(old))
  g <- head(read_parquet_gpu(f, lazy = TRUE), 5)
  gpu_oom_inject(1L)
  got <- compute(g)
  expect_identical(gpu_oom_inject_remaining(), 0L)
  expect_identical(parquet_last_read()$route, "pages")
  expect_identical(as.data.frame(collect(got)), d[1:5, ])
  gpu_oom_inject(50L)
  expect_error(compute(g), class = "cuplyr_error_gpu_oom")
  gpu_oom_inject(0L)
  rm(got)
  before <- ph_used()
  expect_identical(as.data.frame(collect(g)), d[1:5, ])
  expect_identical(ph_used(), before)
})

test_that("files that aren't in memory yet give the same", {
  skip_if_no_gpu()
  dir <- ph_disk_dir()
  n <- 200000L
  d <- data.frame(id = seq_len(n), s = sprintf("text %d", seq_len(n)))
  f <- file.path(dir, "cold.parquet")
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 60000)
  withr::defer(gpu_parquet_host_simulate("none"))
  # (with "threads" none starts, so nothing is asked of the disk ahead)
  for (what in c("none", "threads")) {
    gpu_parquet_host_simulate(what)
    for (threads in c(4, 1)) {
      withr::local_options(cuplyr.parquet_host_threads = threads)
      for (rows in list(1:3, c(1, 100000, 200000), 1:190000)) {
        ph_evict(f)
        expect_identical(pw_run(f, function(x) slice(x, rows), "rule")$data, `rownames<-`(d[rows, ], NULL), info = paste(what, threads))
      }
    }
  }
})

test_that("pages of a cold file are asked of the disk ahead, those of a warm one aren't", {
  skip_if_no_gpu()
  f <- file.path(ph_disk_dir(), "cold.parquet")
  n <- 200000L
  d <- data.frame(id = seq_len(n), s = sprintf("text %d", seq_len(n)))
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 60000)
  rows <- c(1, 100000, 200000)
  ahead <- function(cold = TRUE) {
    if (cold && !ph_evict(f)) skip("the file couldn't be dropped from the page cache")
    parquet_footer_counts(reset = TRUE)
    got <- pw_run(f, function(x) slice(x, rows), "pages")
    expect_identical(got$route, "pages")
    expect_identical(got$data, `rownames<-`(d[rows, ], NULL))
    parquet_footer_counts()[["read_ahead"]]
  }
  # (also where one thread decodes: this one only asks)
  for (threads in c(4, 1)) {
    withr::local_options(cuplyr.parquet_host_threads = threads)
    expect_gt(ahead(), 0)
    expect_identical(ahead(cold = FALSE), 0)
  }
  # (an error on the way out ends that thread too)
  withr::defer(gpu_oom_inject(0L))
  gpu_oom_inject(1L)
  expect_gt(ahead(), 0)
  expect_identical(gpu_oom_inject_remaining(), 0L)
  withr::defer(gpu_parquet_host_simulate("none"))
  gpu_parquet_host_simulate("threads")
  expect_identical(ahead(), 0)
})

test_that("many positions, in order or not, give their rows", {
  skip_if_no_gpu()
  n <- 60000L
  d <- data.frame(id = seq_len(n), s = sprintf("text %d", seq_len(n)))
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 10000)
  set.seed(412)
  # (apart from each other; too many of those; one long run; too many to sort; runs with a gap; backwards)
  sets <- list(seq(1, n, 20), seq(1, n, 7), 20001:45000, sample.int(n, 3000), c(9000:9999, NA, 0, 10000:12000, 70000), 12000:11000)
  for (k in seq_along(sets)) {
    want <- as.data.frame(dplyr::slice(d, sets[[k]]))
    for (route in c("rule", "pages", "groups")) {
      got <- pw_run(f, function(x) slice(x, sets[[k]]), route)
      expect_identical(got$data, want, info = paste(k, route))
      if (route == "groups") expect_identical(got$route, if (k == 2) "file" else "groups", info = k)
      if (route == "rule" && k %in% c(2, 4)) expect_identical(got$route, "file", info = k)
    }
  }
  # explain() goes by the same
  g <- read_parquet_gpu(f, lazy = TRUE)
  shown <- function(x) paste(capture.output(explain(x)), collapse = "\n")
  expect_match(shown(slice(g, sets[[1]])), "rows needed: 3,000 by position", fixed = TRUE)
  expect_no_match(shown(slice(g, sets[[2]])), "rows needed")
})

# A query's result, or the class of its error.
pw_try <- function(query, route) {
  old <- parquet_rows_route(route)
  on.exit(parquet_rows_route(old))
  tryCatch(as.data.frame(collect(query())), error = function(e) class(e)[[1L]])
}

pw_mixed <- function(n) {
  set.seed(412)
  d <- data.frame(id = seq_len(n), k = sample.int(50L, n, TRUE), x = round(rnorm(n), 3), s = sprintf("t%d", seq_len(n)),
                  g = sample(c("a", "bb", NA), n, TRUE), day = as.Date("2020-01-01") + seq_len(n) %/% 9L, b = seq_len(n) %% 3L == 0L)
  d$x[c(1, n)] <- NA
  d$k[seq(5, n, 11)] <- NA
  d$f <- factor(d$g, levels = c("bb", "a"))
  d
}

test_that("such a table joins, binds and is used twice like any other", {
  skip_if_no_gpu()
  d <- tibble::as_tibble(pw_mixed(6000L))
  y <- tibble::tibble(k = 1:50, w = k * 2)
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 1000)
  g <- read_parquet_gpu(f, lazy = TRUE)
  gy <- tbl_gpu(y)
  together <- function(x) if (is_tbl_gpu(x)) collapse(x) else x
  queries <- list(
    # the whole scan beside some rows of it, and two parts of it
    left = function(a, y) inner_join(head(a, 40), a, by = "id"),
    right = function(a, y) left_join(select(a, id, x), select(tail(a, 30), id, s), by = "id") |> tail(50),
    both = function(a, y) left_join(head(a, 40), select(slice(a, 20:60), id, k2 = k), by = "id"),
    twice = function(a, y) {
      h <- head(a, 1500)
      inner_join(h, select(h, id, z = x), by = "id") |> tail(3)
    },
    other = function(a, y) inner_join(slice(a, c(5000, 3, 900)), y, by = "k"),
    semi = function(a, y) semi_join(a, head(a, 5), by = "k") |> head(9),
    anti = function(a, y) anti_join(tail(a, 20), slice(a, c(5990, 5999)), by = "id"),
    bind = function(a, y) bind_rows(head(a, 3), tail(a, 2), slice(a, 3000)),
    union = function(a, y) union_all(select(head(a, 3), id), select(tail(a, 3), id)),
    collapse = function(a, y) a |> mutate(z = x * 2) |> together() |> head(4),
    collapsed = function(a, y) a |> together() |> select(id, s) |> together() |> tail(1001),
    position = function(a, y) a |> select(3, 1) |> slice(c(7, 7, 2)),
    swapped = function(a, y) a |> select(v = id, everything()) |> rename(id = s) |> slice(c(5999, 1)),
    relocated = function(a, y) a |> relocate(s, b) |> tail(3),
    constant = function(a, y) a |> mutate(one = 1L) |> select(one) |> head(3),
    chain = function(a, y) a |> tail(3000) |> slice(c(1, 3000)) |> head(1),
    grouped = function(a, y) a |> slice(c(1, 2000:2010)) |> group_by(b) |> summarise(n = n(), top = max(id))
  )
  for (name in names(queries)) {
    want <- as.data.frame(queries[[name]](d, y))
    for (route in c("rule", "file", "pages", "groups")) {
      expect_identical(pw_try(function() queries[[name]](g, gy), route), want, info = paste(name, route))
    }
  }
})

test_that("rows spread over a file are the same by every route", {
  skip_if_no_gpu()
  n <- 24000L
  d <- pw_mixed(n)
  own <- withr::local_tempfile(pattern = c("a", "b"), fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d[1:15000, ]), own[1], compression = "snappy", row_group_size = 7000)
  write_parquet_gpu(tbl_gpu(d[15001:n, ]), own[2], compression = "zstd", row_group_size = 7000)
  spread <- function(m, n) round(seq(1, n, length.out = m))
  set.seed(5)
  sets <- list(spread(5, n), spread(50, n), spread(500, n), spread(5000, n), sort(sample.int(n, 700)),
               c(outer(0:9, seq(1, n, 1700), `+`)), rev(spread(300, n)), rep(spread(40, n), each = 2))
  for (rows in sets) {
    want <- `rownames<-`(d[rows, ], NULL)
    for (route in c("rule", "file", "groups", "pages")) {
      got <- pw_run(own, function(x) slice(x, rows), route)
      expect_identical(got$data, want, info = paste(length(rows), route))
      if (route != "rule") expect_identical(got$route, route, info = length(rows))
      if (route == "pages") expect_identical(got$rows_read, as.numeric(length(unique(rows))), info = length(rows))
    }
  }
})

test_that("rows spread over a file of large pages come from pages", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  # (the choice goes by the footer alone: no time is measured)
  n <- 500000
  f <- withr::local_tempfile(fileext = ".parquet")
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  withr::defer(DBI::dbDisconnect(con, shutdown = TRUE))
  DBI::dbExecute(con, paste0(
    "COPY (SELECT i, (hash(i) % 1000000)::INTEGER AS k, (hash(i + 1) % 1000000) / 7.0 AS x, 'g' || (hash(i + 2) % 500) AS g ",
    "FROM range(1, 500001) r(i)) TO '", f, "' (FORMAT parquet, CODEC 'zstd')"))
  for (m in c(5, 50, 500)) {
    rows <- round(seq(1, n, length.out = m))
    whole <- pw_run(f, function(x) slice(x, rows), "file")$data
    expect_identical(as.numeric(as.character(whole$i)), rows)
    got <- pw_run(f, function(x) slice(x, rows), "rule")
    expect_identical(got$data, whole, info = m)
    expect_identical(got$route, "pages", info = m)
  }
})

test_that("rows spread over a file of many number columns come from the whole file, unless snappy left them as they were", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  # (by the footer and a page header per column, as above: no time is measured)
  n <- 600000
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  withr::defer(DBI::dbDisconnect(con, shutdown = TRUE))
  rows <- round(seq(1, n, length.out = 500))
  # doubles whose first bytes repeat take the CPU long; integers all over their range are copied
  columns <- c(file = "(hash(i + %d) %% 1000000000) / 7.0 AS v%d", pages = "(hash(i + %d) %% 1000000)::INTEGER AS v%d")
  for (route in names(columns)) {
    f <- withr::local_tempfile(fileext = ".parquet")
    values <- paste(sprintf(columns[[route]], 1:12 * 1000003L, 1:12), collapse = ", ")
    DBI::dbExecute(con, sprintf("COPY (SELECT %s FROM range(%d) r(i)) TO '%s' (FORMAT parquet)", values, as.integer(n), f))
    got <- pw_run(f, function(x) slice(x, rows), "rule")
    expect_identical(got$route, route)
    expect_identical(got$data, pw_run(f, function(x) slice(x, rows), if (route == "file") "pages" else "file")$data, info = route)
  }
})

test_that("a page index that doesn't fit is the whole read's error, or the rows are right", {
  skip_if_no_gpu()
  files <- list.files(pq_fixture(""), "^page_index_", full.names = TRUE)
  expect_gt(length(files), 5L)
  refused <- 0L
  # (they hold the same rows)
  sound <- tibble::as_tibble(pw_run(pq_fixture("page_index_full.parquet"), identity, "file")$data)
  for (f in files) {
    g <- read_parquet_gpu(f, lazy = TRUE)
    whole <- pw_try(function() g, "file")
    if (is.character(whole)) {
      expect_identical(whole, "cuplyr_error_parquet_invalid", info = basename(f))
      refused <- refused + 1L
    }
    for (query in list(function(x) head(x, 2), function(x) tail(x, 2), function(x) slice(x, c(700, 20000)))) {
      for (route in c("rule", "pages", "groups")) {
        got <- pw_try(function() query(g), route)
        expect_identical(got, if (is.character(got)) whole else as.data.frame(query(sound)), info = paste(basename(f), route))
      }
    }
  }
  expect_gt(refused, 2L)
})

test_that("a file replaced between the check and the read gives its new rows, or an error", {
  skip_if_no_gpu()
  dir <- withr::local_tempdir()
  f <- file.path(dir, "f.parquet")
  new <- file.path(dir, "new.parquet")
  put <- function(x, to) write_parquet_gpu(tbl_gpu(x), to, row_group_size = 1000)
  base <- tibble::tibble(a = 1:3000, s = sprintf("o%d", a))
  others <- list(
    values = tibble::tibble(a = 10001:13000, s = sprintf("n%d", a)), longer = tibble::tibble(a = 20001:24500, s = sprintf("l%d", a)),
    shorter = tibble::tibble(a = 30001:30010, s = sprintf("s%d", a)), types = tibble::tibble(a = 1:3000 + 0.5, s = 1:3000), gone = NULL
  )
  queries <- list(function(x) head(x, 2), function(x) tail(x, 2), function(x) slice(x, c(2, 1500)))
  asked <- scan_rows_request
  for (kind in names(others)) {
    if (!is.null(others[[kind]])) put(others[[kind]], new)
    for (route in c("rule", "pages", "groups")) {
      for (query in queries) {
        put(base, f)
        g <- read_parquet_gpu(f, lazy = TRUE)
        swapped <- FALSE
        got <- with_mocked_bindings(
          pw_try(function() query(g), route),
          scan_rows_request = function(read, nrow) {
            out <- asked(read, nrow)
            if (kind == "gone") unlink(f) else file.copy(new, f, overwrite = TRUE)
            swapped <<- TRUE
            out
          }
        )
        expect_true(swapped)
        if (kind %in% c("types", "gone")) expect_identical(got, "cuplyr_error_parquet_invalid", info = paste(kind, route))
        else expect_identical(got, as.data.frame(query(others[[kind]])), info = paste(kind, route))
      }
    }
  }
})

test_that("the first rows of a factor of very many levels don't come from pages", {
  skip_if_no_gpu()
  n <- 300000L
  levels <- sprintf("level %d", seq_len(n))
  d <- data.frame(f = factor(rev(levels), levels = levels))
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f)
  got <- pw_run(f, function(x) head(x, 10), "rule")
  expect_false(got$route == "pages")
  expect_identical(got$data, d[1:10, , drop = FALSE])
  # one of few levels does
  d <- data.frame(f = factor(levels[seq_len(n) %% 100L + 1L]))
  write_parquet_gpu(tbl_gpu(d), f)
  got <- pw_run(f, function(x) head(x, 10), "rule")
  expect_identical(got$route, "pages")
  expect_identical(got$data, d[1:10, , drop = FALSE])
})

test_that("pages that turn out larger than the footer suggests are left for the row groups", {
  skip_if_no_gpu()
  set.seed(412)
  x <- round(rnorm(500000), 2)
  # 25 pages, or the first of them and one with all the others' rows: the first page is all that is known of their sizes
  file <- function(ends) {
    pages <- Map(function(from, to) {
      v <- x[from:to]
      pw_page(v, 0, writeBin(v, raw(), endian = "little"), pack = pw_gzip)
    }, c(1, head(ends, -1) + 1), ends)
    pw_write(list(x = list(type = 5, pages = pages)), codec = 2, envir = parent.frame())
  }
  even <- file(seq(20000, 500000, 20000))
  uneven <- file(c(20000, 500000))
  dir <- ph_disk_dir()
  file.copy(c(even, uneven), file.path(dir, c("even", "uneven")))
  query <- function(x) tail(x, 3)
  want <- data.frame(x = tail(x, 3))
  # (with more threads it is the work of all of them that may be done first)
  withr::local_options(cuplyr.parquet_host_threads = 1)
  for (cold in c(FALSE, TRUE)) {
    for (what in c("even", "uneven")) {
      info <- paste(what, cold)
      f <- file.path(dir, what)
      if (cold && !ph_evict(f)) skip("the file couldn't be dropped from the page cache")
      parquet_footer_counts(reset = TRUE)
      got <- pw_run(f, query, "rule")
      expect_identical(got$data, want, info = info)
      expect_identical(got$route == "pages", what == "even", info = info)
      expect_identical(parquet_footer_counts()[["pages_stopped"]] > 0, what == "uneven", info = info)
    }
  }
  # (who asks for pages gets them)
  parquet_footer_counts(reset = TRUE)
  expect_identical(pw_run(uneven, query, "pages"), list(data = want, route = "pages", rows_read = 3))
  expect_identical(parquet_footer_counts()[["pages_stopped"]], 0)
})

test_that("a footer without page counts costs one page header, and one per column only if the pages may do", {
  skip_if_no_gpu()
  # 30 columns of 20,000 rows, in one page each or in ten. (DuckDB 1.x and others leave the counts out too.)
  n <- 20000L
  set.seed(412)
  d <- as.data.frame(lapply(setNames(1:30, sprintf("x%02d", 1:30)), function(j) round(rnorm(n), 2)))
  file <- function(rows) {
    from <- seq(1, n, rows)
    pw_write(lapply(d, function(x) {
      list(type = 5, pages = lapply(from, function(k) {
        v <- x[k:(k + rows - 1)]
        pw_page(v, 0, writeBin(v, raw(), endian = "little"), pack = pw_gzip)
      }))
    }), codec = 2, envir = parent.frame())
  }
  dir <- ph_disk_dir()
  file.copy(c(file(n), file(n / 10)), file.path(dir, c("one", "ten")))
  expect_false(any(startsWith(names(ph_places(readBin(file.path(dir, "ten"), raw(), 1e8))), "page_count")))
  # (one thread: with more of them the pages would do for both)
  withr::local_options(cuplyr.parquet_host_threads = 1)
  for (cold in c(TRUE, FALSE)) {
    for (what in c("one", "ten")) {
      info <- paste(what, cold)
      f <- file.path(dir, what)
      if (cold && !ph_evict(f)) skip("the file couldn't be dropped from the page cache")
      parquet_footer_counts(reset = TRUE)
      got <- pw_run(f, function(x) tail(x, 3), "rule")
      counts <- parquet_footer_counts()
      expect_identical(got$data, `rownames<-`(tail(d, 3), NULL), info = info)
      expect_identical(got$route == "pages", what == "ten", info = info)
      expect_identical(counts[["rows_header"]], if (what == "ten") 30 else 1, info = info)
      # the disk is asked for the other 29 before the next one is waited for (and then for the chunks)
      if (what == "ten") expect_identical(counts[["read_ahead"]] >= 29, cold, info = info)
    }
  }
})

test_that("the page headers of all columns replace what the first one said of them", {
  skip_if_no_gpu()
  # The largest chunk has ten pages and speaks for pages. The others have one each: all of it would have to be read.
  n <- 20000L
  set.seed(412)
  d <- as.data.frame(lapply(setNames(1:30, sprintf("x%02d", 1:30)), function(j) round(rnorm(n), 2)))
  f <- pw_write(Map(function(x, rows) {
    list(type = 5, pages = lapply(seq(1, n, rows), function(k) {
      v <- x[k:(k + rows - 1)]
      pw_page(v, 0, writeBin(v, raw(), endian = "little"), pack = pw_gzip)
    }))
  }, d, c(n / 10, rep(n, 29))), codec = 2)
  withr::local_options(cuplyr.parquet_host_threads = 1)
  parquet_footer_counts(reset = TRUE)
  got <- pw_run(f, function(x) tail(x, 3), "rule")
  expect_identical(got[c("data", "route")], list(data = `rownames<-`(tail(d, 3), NULL), route = "file"))
  # (with the first guess the pages would be read, and given up)
  expect_identical(parquet_footer_counts()[c("rows_header", "pages_stopped")], c(rows_header = 30, pages_stopped = 0))
})

# 30 columns of 80,000 rows with 100 different strings of about `chars` characters, the indices in one page or in ten.
pw_few <- function(n, chars) {
  set.seed(412)
  lapply(setNames(1:30, sprintf("s%02d", 1:30)), function(j) {
    words <- vapply(1:100, function(i) paste(sample(c(letters, 0:9), chars, TRUE), collapse = ""), "")
    list(words = words, codes = sample.int(100L, n, TRUE))
  })
}
pw_few_file <- function(d, rows, named, envir = parent.frame()) {
  pw_write(lapply(d, function(x) {
    list(type = 6, converted = 0, pages = c(
      list(pw_dictionary(pw_strings(x$words), 100, pw_gzip)),
      lapply(seq(1, length(x$codes), rows), function(k) {
        v <- x$codes[k:(k + rows - 1)]
        pw_page(v, 8, c(as.raw(8), pw_varint(rows / 4 + 1), as.raw(v - 1L)), pack = pw_gzip)
      })))
  }), codec = 2, named = named, envir = envir)
}

test_that("where the first page is a dictionary that the footer doesn't name, the page behind it is asked", {
  skip_if_no_gpu()
  n <- 80000L
  dir <- ph_disk_dir()
  queries <- list(head = function(x) head(x, 3), tail = function(x) tail(x, 3), slice = function(x) slice(x, c(1, 80000)))
  withr::local_options(cuplyr.parquet_host_threads = 1)
  for (chars in c(3, 100)) {  # (the longer dictionaries end past the KB that is read with their headers)
    d <- pw_few(n, chars)
    want <- as.data.frame(lapply(d, function(x) x$words[x$codes]))
    for (what in c("one", "ten")) {
      for (named in c(TRUE, FALSE)) {
        f <- file.path(dir, paste(what, named, chars, sep = "_"))
        file.copy(pw_few_file(d, if (what == "one") n else n / 10, named), f)
        places <- ph_places(readBin(f, raw(), 1e8))
        expect_identical(c("dictionary_page_offset", "page_count_1") %in% names(places), c(named, FALSE))
        for (query in names(queries)) for (cold in c(FALSE, TRUE)) {
          info <- paste(chars, what, named, query, cold)
          if (cold && !ph_evict(f)) skip("the file couldn't be dropped from the page cache")
          parquet_footer_counts(reset = TRUE)
          got <- pw_run(f, queries[[query]], "rule")
          counts <- parquet_footer_counts()
          expect_identical(got$data, `rownames<-`(as.data.frame(queries[[query]](want)), NULL), info = info)
          # as with a footer that names it, but for the one header more
          expect_identical(got$route, if (what == "ten") "pages" else "file", info = info)
          expect_identical(counts[["pages_stopped"]], 0, info = info)
          expect_identical(counts[["rows_header"]], (if (what == "ten") 30 else 1) * (if (named) 1 else 2), info = info)
          # the disk is asked for the second places too before one of them is waited for (and then for the chunks, as one)
          if (what == "ten") {
            expect_identical(counts[["read_ahead"]], if (cold) 29 * (if (!named && chars == 100) 2 else 1) + 1 else 0, info = info)
          }
        }
      }
    }
  }
})

test_that("a first page that is a dictionary is only passed if there is a data page behind it", {
  skip_if_no_gpu()
  # Not for libcudf: NULL is what sends a file to it.
  n <- 80000L
  x <- pw_few(n, 3)[[1L]]
  dictionary <- pw_dictionary(pw_strings(x$words), 100, pw_gzip)
  data <- lapply(seq(1, n, n / 10), function(k) {
    pw_page(x$codes[k:(k + n / 10 - 1)], 8, c(as.raw(8), pw_varint(n / 40 + 1), as.raw(x$codes[k:(k + n / 10 - 1)] - 1L)), pack = pw_gzip)
  })
  headers <- function(pages) {
    f <- pw_write(setNames(rep(list(list(type = 6, converted = 0, pages = pages)), 20), sprintf("s%02d", 1:20)), codec = 2, named = FALSE)
    parquet_footer_counts(reset = TRUE)
    got <- gpu_parquet_read_pages(f, list(as.double(n), n - 3, as.double(n)), rep("STRING", 20), vector("list", 20), sprintf("s%02d", 1:20), rep("STRING", 20), 1, FALSE)
    c(read = !is.null(got), parquet_footer_counts()[c("rows_header", "pages_stopped")])
  }
  expect_identical(headers(c(list(dictionary), data)), c(read = 1, rows_header = 40, pages_stopped = 0))
  # two of them
  expect_identical(headers(c(list(dictionary, dictionary), data)), c(read = 0, rows_header = 2, pages_stopped = 0))
  # one that ends where the chunk does, or past it, or that is larger than all of the chunk
  other <- function(comp, unc) {
    out <- dictionary
    out$bytes <- c(pw_struct(`1` = pw_int(2), `2` = pw_int(unc), `3` = pw_int(comp), `7` = pw_struct(`1` = pw_int(100), `2` = pw_int(0)))[[2L]],
                   raw(1000))
    out
  }
  rest <- sum(lengths(lapply(data, `[[`, "bytes")))
  for (bad in list(other(1000 + rest, 2000), other(1001 + rest, 2000), other(2^31 - 1, 2000), other(1000, 2^31 - 1))) {
    expect_identical(headers(c(list(bad), data)), c(read = 0, rows_header = 1, pages_stopped = 0))
  }
})

test_that("a footer that only differs in what it says isn't taken for the one that was checked", {
  skip_if_no_gpu()
  # the same size, the same time and the same places, but the columns have changed theirs
  dir <- withr::local_tempdir()
  f <- file.path(dir, "f.parquet")
  new <- file.path(dir, "new.parquet")
  long <- factor(sprintf("a level with a long name, so that the footer gets long: %d", 1:20000))
  asked <- scan_rows_request
  for (extra in list(NULL, long)) {  # (of a footer past 1 MB only the walk is kept)
    n <- 20000L
    d <- tibble::tibble(a = seq_len(n), b = n + seq_len(n), f = extra)
    other <- d[c("b", "a", names(d)[-(1:2)])]
    names(other)[1:2] <- c("b", "a")
    write_parquet_gpu(tbl_gpu(other), new, compression = "none", row_group_size = 7000)
    for (query in list(function(x) head(x, 2), function(x) slice(x, c(2, 15000)))) {
      for (route in c("rule", "pages")) {
        write_parquet_gpu(tbl_gpu(d), f, compression = "none", row_group_size = 7000)
        expect_identical(file.size(f), file.size(new))
        footer <- readBin(tail(readBin(f, raw(), file.size(f)), 8), integer(), endian = "little")
        expect_identical(footer > 2^20, !is.null(extra))
        time <- file.mtime(f)
        g <- read_parquet_gpu(f, lazy = TRUE)
        expect_identical(pw_try(function() query(g), route), as.data.frame(query(d)))
        got <- with_mocked_bindings(
          pw_try(function() query(g), route),
          scan_rows_request = function(read, nrow) {
            out <- asked(read, nrow)
            file.copy(new, f, overwrite = TRUE)
            Sys.setFileTime(f, time)
            out
          }
        )
        # (by the old footer it would be the values of the other column)
        expect_identical(got, "cuplyr_error_parquet_invalid")
      }
    }
  }
})

test_that("positions become ranges", {
  skip_if_no_gpu()
  ranges <- function(x, apart = 5000, unsorted = 2000) parquet_position_ranges(as.double(x), apart, unsorted)
  expect_identical(ranges(c(1, 2, 3, 7, 9, 10)), list(count = 6, from = c(0, 6, 8), to = c(3, 7, 10)))
  expect_identical(ranges(c(NA, 0, 4, 4, 5, NaN, 6)), list(count = 4, from = 3, to = 6))
  expect_identical(ranges(c(9, 2, 1, 2, 10)), list(count = 5, from = c(0, 8), to = c(2, 10)))
  expect_identical(ranges(numeric()), list(count = 0, from = numeric(), to = numeric()))
  expect_null(ranges(c(1, -2)))
  expect_null(ranges(1.5))
  expect_null(parquet_position_ranges("a", 10, 10))
  # too many apart from each other, too many out of order
  expect_null(ranges(seq(1, 21, 2), apart = 10))
  expect_length(ranges(seq(1, 19, 2), apart = 10)$from, 10)
  expect_null(ranges(3:1, unsorted = 2))
  expect_identical(ranges(1:9, apart = 1), list(count = 9, from = 0, to = 9))
})

test_that("factors of some row groups come as they do for the whole file", {
  skip_if_no_gpu()
  d <- data.frame(id = 1:9000, f = factor(rep(c("u", "v", "w"), 3000), levels = c("w", "v", "u")))
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), f, row_group_size = 1000)
  old <- parquet_dictionary_rows(9000)
  withr::defer(parquet_dictionary_rows(old))
  invisible(pw_run(f, identity, "file"))
  whole <- parquet_last_read()$dictionaries
  # (older ones don't have the option)
  expect_identical(whole, as.integer(package_version(cuplyr_build_versions()[["libcudf"]]) >= "26.10"))
  got <- pw_run(f, function(x) head(x, 2500), "groups")
  expect_identical(got$data, d[1:2500, ])
  expect_identical(got$rows_read, 3000)
  expect_identical(parquet_last_read()$dictionaries, whole)
})
