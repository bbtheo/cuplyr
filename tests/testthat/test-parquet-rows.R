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

# A data page: `x` its rows, `values` the bytes of those that aren't NA. `stats`: bytes of a maximum in its header.
pw_page <- function(x, enc, values, v2 = FALSE, stats = NULL) {
  levels <- pw_runs(!is.na(x))
  if (!v2) levels <- c(pw_le(length(levels)), levels)
  body <- c(levels, values)
  size <- pw_int(length(body))
  stats <- if (!is.null(stats)) pw_struct(`1` = pw_bytes(stats))
  head <- if (v2) {
    pw_struct(`1` = pw_int(3), `2` = size, `3` = size, `8` = pw_struct(
      `1` = pw_int(length(x)), `2` = pw_int(sum(is.na(x))), `3` = pw_int(length(x)), `4` = pw_int(enc),
      `5` = pw_int(length(levels)), `6` = pw_int(0), `7` = pw_flag(FALSE), `8` = stats))
  } else {
    pw_struct(`1` = pw_int(0), `2` = size, `3` = size, `5` = pw_struct(
      `1` = pw_int(length(x)), `2` = pw_int(enc), `3` = pw_int(3), `4` = pw_int(3), `5` = stats))
  }
  list(bytes = c(head[[2L]], body), rows = length(x), enc = enc)
}
pw_dictionary <- function(values, n) {
  size <- pw_int(length(values))
  head <- pw_struct(`1` = pw_int(2), `2` = size, `3` = size, `7` = pw_struct(`1` = pw_int(n), `2` = pw_int(0)))
  list(bytes = c(head[[2L]], values), rows = 0, enc = 0)
}

# `columns`: a named list of list(type, converted, pages), one row group.
pw_write <- function(columns, envir = parent.frame()) {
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
    chunks[[name]] <- pw_struct(`2` = pw_int(at, 6), `3` = pw_struct(
      `1` = pw_int(col$type), `2` = pw_list(lapply(unique(c(3, vapply(col$pages, `[[`, 1, "enc"))), pw_int)),
      `3` = pw_list(list(pw_bytes(charToRaw(name)))), `4` = pw_int(0), `5` = pw_int(rows, 6), `6` = size, `7` = size,
      `9` = pw_int(at + if (dictionary) length(col$pages[[1L]]$bytes) else 0, 6),
      `11` = if (dictionary) pw_int(at, 6)))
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
  for (rows in list(1:3, c(1, 100000, 200000), 1:190000)) {
    ph_evict(f)
    expect_identical(pw_run(f, function(x) slice(x, rows), "rule")$data, `rownames<-`(d[rows, ], NULL))
  }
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
