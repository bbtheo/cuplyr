# #411 (items 1 and 2) and #301: each parquet footer is read once.
#
# cuplyr reads the footers itself (one walk per file, no libcudf call) and hands libcudf's
# reader one parse of them; the INT_MIN check of a read trusts the footer statistics. None
# of that may change what a user sees, apart from the time it takes: these tests compare
# every outcome with the walk on and off, and count the parses.
#
# Internal hooks these tests rely on:
#   parquet_footer_walk(on): with no argument, whether cuplyr walks the footers itself
#     (TRUE by default); with one, sets it and returns the previous value invisibly. FALSE
#     opens every file with libcudf alone, as cuplyr did before (the oracle here).
#   parquet_footer_counts(reset = FALSE): counts since the last reset, a named numeric
#     vector with
#       walk            footers cuplyr's own walk parsed (one per file and walk)
#       libcudf_footer  footers libcudf parsed (one per file: a metadata read, a zero-row
#                       read, or a read that was not handed the parse)
#       probe_read      zero-row reads
#       int_min_reduce  device reductions of the INT_MIN check (one per column, or per
#                       batch of columns checked together)
#       page_index_only times libcudf was handed a file's page index alone where it would
#                       have copied the whole file to host memory to find it (#411, item 2)
#     `reset = TRUE` returns the counts so far and sets them to 0.

fw_counts <- function() parquet_footer_counts()
fw_reset <- function() invisible(parquet_footer_counts(reset = TRUE))

# Run `code` with the walk on and off; the two results.
fw_both <- function(code) {
  code <- substitute(code)
  env <- parent.frame()
  old <- parquet_footer_walk()
  withr::defer(parquet_footer_walk(old))
  parquet_footer_walk(TRUE)
  on <- eval(code, env)
  parquet_footer_walk(FALSE)
  off <- eval(code, env)
  list(on = on, off = off)
}

# What opening `paths` gives: the schema and the scan's facts, or the error's class and text.
fw_open <- function(paths, columns = NULL) {
  tryCatch({
    g <- read_parquet_gpu(paths, columns = columns, lazy = TRUE)
    scan <- bare_scan_of(g)
    list(schema = .subset2(g, "schema"),
         scan = scan[c("paths", "file_names", "file_types", "nrow", "row_groups", "columns",
                       "stats_bad", "meta", "schema")])
  }, error = function(e) list(class = class(e), message = conditionMessage(e)))
}

# A whole read, eager, as a plain data frame (with the warnings it gave as an attribute),
# or the error's class and text.
fw_read <- function(paths, columns = NULL) {
  warned <- list()
  out <- tryCatch(withCallingHandlers(
    as.data.frame(collect(read_parquet_gpu(paths, columns = columns, lazy = FALSE))),
    warning = function(w) {
      warned[[length(warned) + 1L]] <<- list(class = class(w), message = conditionMessage(w))
      invokeRestart("muffleWarning")
    }),
    error = function(e) list(class = class(e), message = conditionMessage(e)))
  if (length(warned) > 0L) attr(out, "warnings") <- warned
  out
}

fw_expect_same <- function(both, info = NULL) {
  expect_identical(both$on, both$off, info = info)
}

# A DuckDB file from a SQL query.
fw_duck <- function(sql, path = tempfile(fileext = ".parquet"), options = "FORMAT parquet",
                    envir = parent.frame()) {
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, sprintf("COPY (%s) TO '%s' (%s)", sql, path, options))
  withr::defer(unlink(path), envir = envir)
  path
}

fw_mixed_sql <- function(n) {
  sprintf(paste(
    "SELECT range::INTEGER AS id, 'grp' || (range %% 37)::VARCHAR AS g,",
    "CASE WHEN range %% 11 = 0 THEN NULL ELSE range * 0.5 END AS x,",
    "(range %% 3 = 0) AS flag, DATE '2020-01-01' + (range %% 400)::INTEGER AS day,",
    "range::BIGINT * 1000000007 AS big, CASE WHEN range %% 5 = 0 THEN NULL ELSE 'u' || range::VARCHAR END AS s",
    "FROM range(%d)"), n)
}

fw_fixtures <- function() {
  normalizePath(c(list.files(test_path("fixtures", "parquet"), full.names = TRUE),
                  list.files(test_path("fixtures", "parquet-bloom"), full.names = TRUE)))
}

# ---------------------------------------------------------------------------------------
# Same answers
# ---------------------------------------------------------------------------------------

test_that("every committed file opens and reads the same with and without the walk", {
  skip_if_no_gpu()
  for (f in fw_fixtures()) {
    fw_expect_same(fw_both(fw_open(f)), info = basename(f))
    fw_expect_same(fw_both(fw_read(f)), info = basename(f))
  }
})

test_that("files from DuckDB and from cuplyr open and read the same with and without the walk", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  duck <- fw_duck(fw_mixed_sql(5000))
  duck_groups <- fw_duck(fw_mixed_sql(5000), options = "FORMAT parquet, ROW_GROUP_SIZE 1000")
  duck_zstd <- fw_duck(fw_mixed_sql(3000), options = "FORMAT parquet, COMPRESSION zstd")
  duck_empty <- fw_duck("SELECT 1::INTEGER AS a, 'x' AS b WHERE false")
  own <- pq_write(tibble::tibble(
    i = c(1L, NA, 3L), d = c(1.5, NaN, NA), s = c("a", NA, ""),
    f = factor(c("lo", "hi", NA), levels = c("lo", "hi", "unused")),
    o = factor(c("b", "a", "b"), levels = c("b", "a"), ordered = TRUE),
    day = as.Date(c("2020-01-01", NA, "1969-12-31")),
    t = as.POSIXct(c(0, 1.5, NA), origin = "1970-01-01", tz = "Europe/Helsinki"),
    l = c(TRUE, NA, FALSE)
  ))
  own_empty <- pq_write(tibble::tibble(i = integer(), s = character()))
  own_groups <- pq_write(tibble::tibble(i = 1:3000, s = as.character(3000:1)), row_group_size = 700L)
  for (f in list(duck, duck_groups, duck_zstd, duck_empty, own, own_empty, own_groups,
                 c(duck, duck_groups), c(own_groups, own_groups))) {
    fw_expect_same(fw_both(fw_open(f)), info = paste(basename(f), collapse = " "))
    fw_expect_same(fw_both(fw_read(f)), info = paste(basename(f), collapse = " "))
  }
  fw_expect_same(fw_both(fw_read(duck, columns = c("s", "id"))))
  fw_expect_same(fw_both(fw_read(own, columns = "t")))
  got <- fw_read(duck)
  expect_identical(nrow(got), 5000L)
  expect_identical(got$id, 0:4999)
  expect_identical(sum(is.na(got$s)), 1000L)
})

test_that("errors keep their class and text with and without the walk", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  d <- withr::local_tempdir()
  good <- fw_duck(fw_mixed_sql(100))
  missing <- file.path(d, "missing.parquet")
  empty <- file.path(d, "empty.parquet")
  file.create(empty)
  text <- file.path(d, "text.parquet")
  writeLines(c("a,b", "1,2"), text)
  b <- readBin(good, "raw", file.size(good))
  n <- length(b)
  truncated <- file.path(d, "truncated.parquet")
  writeBin(b[seq_len(n - 40L)], truncated)
  no_magic <- file.path(d, "no_magic.parquet")
  writeBin(c(b[seq_len(n - 4L)], charToRaw("PAR2")), no_magic)
  too_long <- file.path(d, "too_long.parquet")
  bl <- b
  bl[n - 4L] <- as.raw(0x7f)  # (the footer length's top byte: past the file's start)
  writeBin(bl, too_long)
  other <- fw_duck("SELECT 'a' AS id")
  for (case in list(missing, d, empty, text, truncated, no_magic, too_long,
                    c(good, missing), c(good, other), c(good, good, truncated))) {
    both <- fw_both(fw_open(case))
    expect_false(is.null(both$on$class), info = paste(basename(case), collapse = " "))
    fw_expect_same(both, info = paste(basename(case), collapse = " "))
    fw_expect_same(fw_both(fw_read(case)), info = paste(basename(case), collapse = " "))
  }
  # the classes users catch
  expect_error(read_parquet_gpu(missing), class = "cuplyr_error_parquet_not_found")
  expect_error(read_parquet_gpu(truncated), class = "cuplyr_error_parquet_invalid")
  expect_error(read_parquet_gpu(c(good, other)), class = "cuplyr_error_parquet_schema_mismatch")
  expect_error(read_parquet_gpu(good, columns = "nope"), class = "cuplyr_error_parquet_unknown_column")
})

test_that("damaged footers open as libcudf alone opens them", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  d <- withr::local_tempdir()
  sources <- list(
    duck = fw_duck(fw_mixed_sql(300), options = "FORMAT parquet, ROW_GROUP_SIZE 100"),
    own = pq_write(tibble::tibble(i = 1:300, s = as.character(1:300),
                                  f = factor(rep(c("a", "b", "c"), 100)),
                                  t = as.POSIXct(1:300, origin = "1970-01-01", tz = "UTC")),
                   row_group_size = 100L)
  )
  f <- file.path(d, "damaged.parquet")
  set.seed(411)
  for (nm in names(sources)) {
    b <- readBin(sources[[nm]], "raw", file.size(sources[[nm]]))
    n <- length(b)
    len <- sum(as.integer(b[n - 7:4]) * 256^(0:3))
    from <- n - 8 - len + 1
    for (k in 1:150) {
      x <- b
      at <- sample(seq(from, n - 8), sample.int(3L, 1L))
      x[at] <- as.raw(sample.int(256L, length(at)) - 1L)
      writeBin(x, f)
      fw_expect_same(fw_both(fw_open(f)), info = sprintf("%s, bytes %s", nm, paste(at - from, collapse = ",")))
    }
  }
})

# ---------------------------------------------------------------------------------------
# Fewer parses (#301)
# ---------------------------------------------------------------------------------------

test_that("a footer is walked once at open; a run adds one walk per file to the read's own parse; no zero-row reads", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  withr::defer(parquet_footer_walk(TRUE))
  parquet_footer_walk(TRUE)
  files <- c(fw_duck(fw_mixed_sql(5)), fw_duck(fw_mixed_sql(5)), fw_duck(fw_mixed_sql(5)))

  fw_reset()
  g <- read_parquet_gpu(files, lazy = TRUE)
  n <- fw_counts()
  expect_lte(n[["walk"]], 3)
  expect_identical(n[["libcudf_footer"]], 0)
  expect_identical(n[["probe_read"]], 0)

  for (q in list(function() collect(g), function() collect(g),
                 function() collect(summarise(filter(g, id > 3L), n = n())),
                 function() collect(select(g, s)))) {
    fw_reset()
    q()
    n <- fw_counts()
    expect_identical(n[["probe_read"]], 0)
    expect_identical(n[["libcudf_footer"]], 3)  # the read's own
    expect_lte(n[["walk"]], 3)                  # at most one more per file
  }

  fw_reset()
  x <- read_parquet_gpu(files, lazy = FALSE)
  n <- fw_counts()
  expect_identical(n[["probe_read"]], 0)
  expect_identical(n[["libcudf_footer"]], 3)
  expect_lte(n[["walk"]], 3)
  expect_identical(nrow(collect(x)), 15L)
})

# (#301 asks that `columns =` keep a column libcudf can't set up a read for out of the
# probe. None was found in libcudf 26.10: 21 DuckDB types, nested ones included, all
# open. With no probe read left, `columns =` asks the reader for its columns alone.)
test_that("`columns =` reads without a zero-row read of the whole file", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  withr::defer(parquet_footer_walk(TRUE))
  parquet_footer_walk(TRUE)
  f <- fw_duck("SELECT range::INTEGER AS a, 'x' || range::VARCHAR AS b FROM range(10)")
  fw_reset()
  expect_identical(collect(read_parquet_gpu(f, columns = "a", lazy = FALSE))$a, 0:9)
  expect_identical(fw_counts()[["probe_read"]], 0)
})

test_that("the INT_MIN check is skipped where the statistics rule the value out", {
  skip_if_no_gpu()
  withr::defer(parquet_footer_walk(TRUE))
  parquet_footer_walk(TRUE)
  set.seed(1)
  wide <- tibble::as_tibble(stats::setNames(
    lapply(1:300, function(i) sample.int(1000L, 2000L, TRUE)), sprintf("c%03d", 1:300)))
  wide$c007[c(3, 50)] <- NA
  f <- pq_write(wide, row_group_size = 500L)
  fw_reset()
  got <- collect(read_parquet_gpu(f, lazy = FALSE))
  expect_identical(fw_counts()[["int_min_reduce"]], 0)
  expect_identical(tibble::as_tibble(got), wide)
  fw_reset()
  got <- collect(select(read_parquet_gpu(f, lazy = TRUE), c001, c007))
  expect_identical(fw_counts()[["int_min_reduce"]], 0)
  expect_identical(tibble::as_tibble(got), wide[c("c001", "c007")])
})

test_that("R's NA stored as a plain integer still reads as missing", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  skip_if_not_installed("bit64")
  # INT_MIN and INT64_MIN as values, in one row group of three, with statistics
  sql <- paste(
    "SELECT CASE WHEN range IN (5, 2500) THEN -2147483648 ELSE range END::INTEGER AS i,",
    "range::INTEGER AS j,",
    "CASE WHEN range = 7 THEN -9223372036854775808 ELSE range END::BIGINT AS l,",
    "CASE WHEN range = 2999 THEN NULL ELSE range END::BIGINT AS m",
    "FROM range(3000)")
  for (rg in c(1000, 3000)) {
    f <- fw_duck(sql, options = sprintf("FORMAT parquet, ROW_GROUP_SIZE %d", rg))
    both <- fw_both(fw_read(f))
    fw_expect_same(both, info = rg)
    got <- both$on
    expect_identical(which(is.na(got$i)), c(6L, 2501L))
    expect_false(anyNA(got$j))
    expect_identical(which(is.na(got$l)), 8L)
    expect_identical(which(is.na(got$m)), 3000L)
    g <- read_parquet_gpu(f, lazy = TRUE)
    expect_identical(collect(summarise(filter(g, is.na(i)), n = n()))$n, 2L)
    expect_identical(collect(summarise(filter(g, is.na(l)), n = n()))$n, 1L)
  }
  # the committed file with R's sentinels
  fw_expect_same(fw_both(fw_read(normalizePath(pq_fixture("arrow_r_na_sentinels.parquet")))))
})

test_that("R's NA in several integer columns of one type is found when they are checked together", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  skip_if_not_installed("bit64")
  withr::defer(parquet_footer_walk(TRUE))
  parquet_footer_walk(TRUE)
  sql <- paste(
    "SELECT CASE WHEN range = 3 THEN -2147483648 ELSE range END::INTEGER AS a,",
    "CASE WHEN range = 900 THEN -2147483648 ELSE range END::INTEGER AS b,",
    "CASE WHEN range IN (0, 999) THEN -2147483648 ELSE range END::INTEGER AS c,",
    "range::INTEGER AS clean,",
    "CASE WHEN range = 10 THEN -9223372036854775808 ELSE range END::BIGINT AS d,",
    "CASE WHEN range = 500 THEN -9223372036854775808 ELSE range END::BIGINT AS e,",
    "range::BIGINT AS clean64",
    "FROM range(1000)")
  f <- fw_duck(sql)
  fw_reset()
  got <- fw_read(f)
  # (each sentinel column is reduced at most once alone after its batch)
  expect_lte(fw_counts()[["int_min_reduce"]], 7)
  expect_identical(which(is.na(got$a)), 4L)
  expect_identical(which(is.na(got$b)), 901L)
  expect_identical(which(is.na(got$c)), c(1L, 1000L))
  expect_identical(which(is.na(got$d)), 11L)
  expect_identical(which(is.na(got$e)), 501L)
  expect_false(anyNA(got$clean) || anyNA(got$clean64))
  fw_expect_same(fw_both(fw_read(f)))
  g <- read_parquet_gpu(f, lazy = TRUE)
  expect_identical(collect(summarise(g, n = sum(is.na(a)) + sum(is.na(b)) + sum(is.na(c))))$n, 4L)
})

# ---------------------------------------------------------------------------------------
# A file that changes
# ---------------------------------------------------------------------------------------

test_that("a file rewritten after it was opened is read as it is now, or refused", {
  skip_if_no_gpu()
  withr::defer(parquet_footer_walk(TRUE))
  parquet_footer_walk(TRUE)
  d <- withr::local_tempdir()
  f <- file.path(d, "f.parquet")
  a <- tibble::tibble(x = c(1L, 2L, 3L), y = c(1.5, 2.5, 3.5))
  b <- tibble::tibble(x = c(7L, 8L, 9L), y = c(4.5, 5.5, 6.5))
  write_parquet_gpu(tbl_gpu(a), f, compression = "none")
  size <- file.size(f)
  time <- file.mtime(f)
  Sys.sleep(3.2)  # (older than any "written just now" rule)
  g <- read_parquet_gpu(f, lazy = TRUE)
  for (i in 1:3) expect_identical(tibble::as_tibble(collect(g)), a)

  # rewritten in place to the same size, with its old time stamp
  tmp <- file.path(d, "b.parquet")
  write_parquet_gpu(tbl_gpu(b), tmp, compression = "none")
  expect_identical(file.size(tmp), size)
  con <- file(f, "r+b")
  writeBin(readBin(tmp, "raw", size), con)
  close(con)
  Sys.setFileTime(f, time)
  expect_identical(file.size(f), size)
  for (i in 1:2) expect_identical(tibble::as_tibble(collect(g)), b)
  expect_identical(tibble::as_tibble(collect(read_parquet_gpu(f, lazy = FALSE))), b)

  # another table that opens the file after it changed doesn't hide the change from the first
  c3 <- tibble::tibble(x = c("p", "q"), y = 1:2)
  write_parquet_gpu(tbl_gpu(c3), f)
  g2 <- read_parquet_gpu(f, lazy = TRUE)
  expect_identical(tibble::as_tibble(collect(g2)), c3)
  expect_error(collect(g), "changed after it was opened", class = "cuplyr_error_parquet_schema_changed")
  expect_identical(tibble::as_tibble(collect(g2)), c3)

  # replaced by a rename, then removed
  h <- file.path(d, "h.parquet")
  write_parquet_gpu(tbl_gpu(a), h)
  gh <- read_parquet_gpu(h, lazy = TRUE)
  other <- file.path(d, "other.parquet")
  write_parquet_gpu(tbl_gpu(tibble::tibble(x = 1:2, y = c("a", "b"))), other)
  file.rename(other, h)
  expect_error(collect(gh), "changed after it was opened", class = "cuplyr_error_parquet_schema_changed")
  unlink(h)
  expect_error(collect(gh), class = "cuplyr_error_parquet_not_found")
})

test_that("many files are opened in their own order and a bad one is named", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  d <- withr::local_tempdir()
  f <- file.path(d, sprintf("%02d.parquet", 1:40))
  for (k in seq_along(f)) fw_duck(sprintf("SELECT (range + %d)::INTEGER AS x FROM range(%d)", 1000L * k, k), f[[k]])
  g <- read_parquet_gpu(f, lazy = TRUE)
  expect_identical(bare_scan_of(g)$nrow, sum(as.numeric(seq_along(f))))
  want <- unlist(lapply(seq_along(f), function(k) 1000L * k + seq_len(k) - 1L))
  expect_identical(collect(g)$x, want)
  expect_identical(collect(read_parquet_gpu(f, lazy = FALSE))$x, want)
  fw_duck("SELECT 'a' AS x", f[[27]])
  fw_expect_same(fw_both(fw_open(f)))
  expect_error(read_parquet_gpu(f), "27.parquet", class = "cuplyr_error_parquet_schema_mismatch")
  unlink(f[[9]])
  fw_expect_same(fw_both(fw_open(f)))
  expect_error(read_parquet_gpu(f), "09.parquet", class = "cuplyr_error_parquet_not_found")
})

# ---------------------------------------------------------------------------------------
# The page index (#411, item 2)
# ---------------------------------------------------------------------------------------

# A file with text, no statistics and an offset index but no column index, as arrow writes
# with `write_statistics = FALSE`: 6,000 rows in 3 row groups, `i` INTEGER and `s` text, with
# NAs. The offset indexes lie in bytes 102416 to 102493, just before the footer.
fw_index_file <- function() normalizePath(pq_fixture("text_offset_index_no_stats.parquet"))
fw_index_rows <- function() {
  r <- 0:5999
  data.frame(i = ifelse(r %% 13L == 0L, NA_integer_, r),
             s = ifelse(r %% 17L == 0L, NA_character_,
                        paste0("v", (r * 7919) %% 100003, strrep("x", r %% 9L))))
}
fw_damage_index <- function(how) {
  b <- readBin(fw_index_file(), "raw", file.size(fw_index_file()))
  idx <- 102416:102493
  if (how == "zero") b[idx] <- as.raw(0L)
  if (how == "ff") b[idx] <- as.raw(255L)
  if (how == "flip1") b[idx[[2L]]] <- as.raw(bitwXor(as.integer(b[idx[[2L]]]), 1L))
  if (how == "flip_late") b[idx[[length(idx) - 2L]]] <- as.raw(bitwXor(as.integer(b[idx[[length(idx) - 2L]]]), 16L))
  f <- withr::local_tempfile(fileext = ".parquet", .local_envir = parent.frame())
  writeBin(b, f)
  f
}

test_that("a file with text, a page index and no statistics reads whole, by the index alone", {
  skip_if_no_gpu()
  withr::defer(parquet_footer_walk(TRUE))
  parquet_footer_walk(TRUE)
  f <- fw_index_file()
  want <- fw_index_rows()
  fw_reset()
  expect_identical(fw_read(f), want)
  expect_gte(fw_counts()[["page_index_only"]], 1)
  expect_identical(as.data.frame(collect(read_parquet_gpu(f, lazy = TRUE))), want)
  expect_identical(as.data.frame(collect(read_parquet_gpu(f, columns = "s"))), want["s"])
  expect_identical(as.data.frame(collect(filter(read_parquet_gpu(f), i > 5900L))),
                   want[!is.na(want$i) & want$i > 5900L, , drop = FALSE], ignore_attr = "row.names")
  fw_expect_same(fw_both(fw_open(f)))
  fw_expect_same(fw_both(fw_read(f)))
})

test_that("a page index whose pages don't fit their column chunks is an error at the read, not a broken GPU", {
  skip_if_no_gpu()
  withr::defer(parquet_footer_walk(TRUE))
  for (walk in c(TRUE, FALSE)) {
    parquet_footer_walk(walk)
    # (these broke the GPU for the rest of the session before)
    for (how in c("zero", "ff", "flip_late")) {
      f <- fw_damage_index(how)
      expect_error(collect(read_parquet_gpu(f, lazy = FALSE)), class = "cuplyr_error_parquet_invalid",
                   info = paste(how, walk))
      expect_identical(collect(tbl_gpu(data.frame(a = 1:3)))$a, 1:3, info = paste(how, walk))
    }
  }
  # one that libcudf's parse refuses: the open stays fine and the read fails (it was the open)
  parquet_footer_walk(TRUE)
  f <- fw_damage_index("flip1")
  g <- read_parquet_gpu(f, lazy = TRUE)
  expect_identical(.subset2(g, "schema")$names, c("i", "s"))
  expect_error(collect(g), "Can't read parquet file", class = "cuplyr_error_parquet_invalid")
  parquet_footer_walk(FALSE)
  expect_error(read_parquet_gpu(f, lazy = TRUE), "Can't read parquet file", class = "cuplyr_error_parquet_invalid")
  # and the intact file still reads after all of them
  parquet_footer_walk(TRUE)
  expect_identical(fw_read(fw_index_file()), fw_index_rows())
})

test_that("a damaged page index of a column that isn't read doesn't stop the read", {
  skip_if_no_gpu()
  withr::defer(parquet_footer_walk(TRUE))
  parquet_footer_walk(TRUE)
  b <- readBin(fw_index_file(), "raw", file.size(fw_index_file()))
  # the offset indexes of `i` in each row group (those of `s` lie between them)
  b[c(102416:102426, 102440:102452, 102467:102479)] <- as.raw(0L)
  f <- withr::local_tempfile(fileext = ".parquet")
  writeBin(b, f)
  want <- fw_index_rows()
  expect_identical(as.data.frame(collect(read_parquet_gpu(f, columns = "s", lazy = FALSE))), want["s"])
  expect_identical(as.data.frame(collect(select(read_parquet_gpu(f, lazy = TRUE), s))), want["s"])
  expect_error(collect(read_parquet_gpu(f, lazy = FALSE)), class = "cuplyr_error_parquet_invalid")
  # a column that only a pushed filter uses is read as well
  expect_error(collect(select(filter(read_parquet_gpu(f, lazy = TRUE), i > 5900L), s)),
               class = "cuplyr_error_parquet_invalid")
  expect_identical(collect(tbl_gpu(data.frame(a = 1:3)))$a, 1:3)
})

test_that("lists of a column index that libcudf never looks at don't stop a read", {
  skip_if_no_gpu()
  r <- 0:49999
  want <- data.frame(i = ifelse(r %% 13L == 0L, NA_integer_, r %/% 5000L),
                     s = ifelse(r %% 17L == 0L, NA_character_, paste0("v", r %/% 5000L)))
  for (nm in c("page_index_null_pages_short.parquet", "page_index_min_values_short.parquet")) {
    f <- normalizePath(pq_fixture(nm))
    expect_identical(fw_read(f), want, info = nm)
    expect_identical(as.data.frame(collect(read_parquet_gpu(f, lazy = TRUE))), want, info = nm)
  }
})

test_that("a file with an empty row group and page sizes that don't add up read the right rows", {
  skip_if_no_gpu()
  r <- 0:49999
  want <- data.frame(i = ifelse(r %% 13L == 0L, NA_integer_, r %/% 5000L),
                     s = ifelse(r %% 17L == 0L, NA_character_, paste0("v", r %/% 5000L)))
  # sizes_off, sizes_zero: the text sizes of the pages of `s` in the offset index are wrong by
  # one byte (one string was read wrong, with no error) or 0 (the GPU broke for the session).
  # empty_group: a valid file whose second row group has no rows and no data pages (it crashed).
  for (nm in c("sizes_off", "sizes_zero", "empty_group")) {
    f <- normalizePath(pq_fixture(paste0("page_index_", nm, ".parquet")))
    expect_identical(fw_read(f), want, info = nm)
    expect_identical(fw_read(f, columns = "s"), want["s"], info = nm)
    expect_identical(fw_read(f, columns = "i"), want["i"], info = nm)
    expect_identical(as.data.frame(collect(read_parquet_gpu(f, lazy = TRUE))), want, info = nm)
  }
  expect_identical(collect(tbl_gpu(data.frame(a = 1:3)))$a, 1:3)
})

# Keep this test last: without the check of the columns that aren't read, libcudf runs past the
# end of a list on the host, which ends the R process.
test_that("a page count far too large in a column that isn't read doesn't end R", {
  skip_if_no_gpu()
  src <- normalizePath(pq_fixture("page_index_full.parquet"))
  b <- readBin(src, "raw", file.size(src))
  # the offset index of `i` (33 bytes): 20,000,000 empty page locations instead of 3
  b[1525:1557] <- as.raw(c(0x19, 0xfc, 0x80, 0xda, 0xc4, 0x09, rep(0L, 27L)))
  f <- withr::local_tempfile(fileext = ".parquet")
  writeBin(b, f)
  want <- as.data.frame(collect(read_parquet_gpu(src, columns = "s", lazy = FALSE)))
  expect_identical(nrow(want), 50000L)
  expect_identical(as.data.frame(collect(read_parquet_gpu(f, columns = "s", lazy = FALSE))), want)
  expect_identical(as.data.frame(collect(select(read_parquet_gpu(f, lazy = TRUE), s))), want)
  expect_error(collect(read_parquet_gpu(f, lazy = FALSE)), class = "cuplyr_error_parquet_invalid")
  expect_identical(collect(tbl_gpu(data.frame(a = 1:3)))$a, 1:3)
})
