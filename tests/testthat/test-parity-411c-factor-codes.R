# #411 (item 5): a read whose only text is factors asks libcudf for the file's dictionaries and
# looks up the levels of their keys, instead of making a string per row and joining those.
#
# Nothing a user sees may change apart from time and GPU memory.
#
# parquet_last_read()$dictionaries: how many factor columns the last read got as dictionary codes
# (an integer; 0 for the route that makes the strings). That route stays for a read that has
# - a column of text beside the factors (libcudf's option holds for every text column),
# - a condition pushed into the reader, or a row limit (libcudf then makes the strings first; printing a
#   lazy table reads its first rows only),
# - a factor with a column chunk that is not dictionary coded, by the footer, one that is all NA included
#   (the codes would have to be made on the GPU, which takes more memory and time than the strings),
# - a file that libcudf didn't write, by the footer's `created_by`: other writers' footers don't say whether
#   the pages are of version 2, and a damaged one of those can cost the session its GPU,
# - text that the host threads rewrite because that is faster (#411, item 4): it has no dictionary then, and
#   if one column's text is rewritten, the whole read is one of strings,
# - fewer rows than parquet_dictionary_rows(), 1,000,000 by default: with many factors, many levels or many
#   files the strings are faster there, or
# - libcudf 26.02, which has no such option.
#
# parquet_dictionary_rows(n) is internal: with no argument the limit, with one it sets it and returns the old
# value invisibly. The tests set it to 0, so that small tables take the route.

fc_always <- function(envir = parent.frame()) {
  old <- parquet_dictionary_rows(0)
  withr::defer(parquet_dictionary_rows(old), envir = envir)
}

fc_has_codes <- function() package_version(cuplyr_build_versions()[["libcudf"]]) >= "26.10"
fc_codes <- function(n) if (fc_has_codes()) as.integer(n) else 0L

fc_file <- function(d, ..., envir = parent.frame()) {
  path <- withr::local_tempfile(fileext = ".parquet", .local_envir = envir)
  write_parquet_gpu(tbl_gpu(d), path, ...)
  path
}

# A file DuckDB writes from a query, in which column `f` is a factor with these levels.
fc_duck <- function(sql, levels, options = "", envir = parent.frame()) {
  skip_if_not_installed("duckdb")
  path <- withr::local_tempfile(fileext = ".parquet", .local_envir = envir)
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, sprintf("COPY (%s) TO '%s' (FORMAT parquet, KV_METADATA {'cuplyr.levels.f': '%s'}%s)",
                              sql, path, parquet_encode_netstrings(levels), options))
  path
}

# A cuplyr file of a factor `f` in which the footer's level `from` is changed to `to`, of the same length: the
# rows and the dictionary keep `from`.
fc_relabel <- function(f, from, to, envir = parent.frame()) {
  path <- fc_file(data.frame(f = f), envir = envir)
  bytes <- readBin(path, "raw", file.size(path))
  old <- charToRaw(parquet_encode_netstrings(from))
  at <- grepRaw(old, bytes, fixed = TRUE, all = TRUE)
  stopifnot(length(at) == 1L, nchar(from) == nchar(to))
  bytes[at + seq_along(old) - 1L] <- charToRaw(parquet_encode_netstrings(to))
  writeBin(bytes, path)
  path
}

# The columns of a read, eager and lazy; both have to take `dictionaries` columns as codes.
fc_read <- function(paths, dictionaries, ..., query = identity) {
  got <- lapply(c(FALSE, TRUE), function(lazy) {
    parquet_last_read(reset = TRUE)
    out <- as.list(collect(query(read_parquet_gpu(paths, ..., lazy = lazy))))
    expect_identical(parquet_last_read()$dictionaries, fc_codes(dictionaries), info = paste("lazy", lazy))
    out
  })
  expect_identical(got[[1L]], got[[2L]])
  got[[1L]]
}

fc_cases <- function(n) {
  list(
    plain = factor(rep_len(c("b", "a", "c"), n)),
    na = factor(rep_len(c(NA, "b", "a", "caf\u00e9", "", "NA"), n), levels = c("caf\u00e9", "b", "", "unused", "NA", "a")),
    wide = factor(rep_len(c("\u6771\u4eac", "two\nlines", NA, "a:b,3:c"), n), levels = c("two\nlines", "a:b,3:c", "\u6771\u4eac")),
    ordered = factor(rep_len(letters, n), levels = rev(letters), ordered = TRUE),
    many = factor(sprintf("l%05d", (seq_len(n) * 7919L) %% 900L)),
    one = factor(rep("only", n))
  )
}

test_that("#411: factors come back as written, as codes, from one and several row groups", {
  skip_if_no_gpu()
  fc_always()
  n <- 12000L
  cases <- fc_cases(n)
  for (size in c(1e6, 5000)) {
    for (codec in c("snappy", "zstd", "none")) {
      path <- fc_file(as.data.frame(cases), row_group_size = size, compression = codec)
      expect_identical(fc_read(path, length(cases)), cases, info = paste(size, codec))
    }
    for (k in names(cases)) {
      path <- fc_file(data.frame(f = cases[[k]], i = seq_len(n)), row_group_size = size)
      expect_identical(fc_read(path, 1), list(f = cases[[k]], i = seq_len(n)), info = paste(k, size))
    }
  }
})

test_that("#411: factors without a value, without levels or without rows read right", {
  skip_if_no_gpu()
  fc_always()
  # (how many columns come as codes is the footer's to say here: such chunks may have no dictionary)
  same <- function(d) {
    path <- fc_file(d)
    for (lazy in c(FALSE, TRUE)) expect_identical(as.list(collect(read_parquet_gpu(path, lazy = lazy))), as.list(d))
  }
  same(data.frame(f = factor(rep(NA, 3000), levels = c("u", "v"))))
  same(data.frame(f = factor(rep(NA, 3000))))
  same(data.frame(f = factor(character(), levels = c("a", "b"))))
  same(data.frame(f = factor(character())))
  same(data.frame(f = factor("a"), g = factor(NA, levels = "z")))
  same(data.frame(f = factor(rep(c("x", NA), c(1, 2999))), g = factor(rep(c(NA, "y"), c(2999, 1)))))
})

test_that("#411: files and row groups with different dictionaries read right", {
  skip_if_no_gpu()
  fc_always()
  lv <- c("d", "c", "b", "a")
  parts <- list(c("a", "b"), c("c", NA, "b"), "d", NA, c("b", "a", "d", "c"))
  parts <- lapply(parts, function(v) factor(rep_len(v, 3000), levels = lv))
  whole <- factor(unlist(lapply(parts, as.character)), levels = lv)
  # (a row group without a value has no dictionary: libcudf would have to make one for the whole column)
  expect_identical(fc_read(fc_file(data.frame(f = whole), row_group_size = 3000), 0)$f, whole)
  some <- whole[-(9001:12000)]
  expect_identical(fc_read(fc_file(data.frame(f = some), row_group_size = 3000), 1)$f, some)
  paths <- vapply(parts[c(1, 2, 3, 5)], function(f) fc_file(data.frame(f = f), envir = parent.frame(2)), "")
  expect_identical(fc_read(paths, 1)$f, some)
})

test_that("#411: text beside a factor, a pushed condition and a selection", {
  skip_if_no_gpu()
  fc_always()
  n <- 6000L
  d <- data.frame(f = factor(rep_len(c("x", NA, "y"), n)), s = rep_len(c("text", NA, "", "x"), n), i = seq_len(n),
                  g = factor(rep_len(c("p", "q"), n), levels = c("q", "p", "r")))
  path <- fc_file(d, row_group_size = 2000)
  expect_identical(fc_read(path, 0), as.list(d))
  expect_identical(fc_read(path, 2, columns = c("g", "i", "f")), as.list(d[c("g", "i", "f")]))
  # the plan of a lazy table reads only what it needs
  parquet_last_read(reset = TRUE)
  expect_identical(collect(dplyr::select(read_parquet_gpu(path, lazy = TRUE), f, i))$f, d$f)
  expect_identical(parquet_last_read()$dictionaries, fc_codes(1))
  parquet_last_read(reset = TRUE)
  kept <- collect(dplyr::filter(dplyr::select(read_parquet_gpu(path, lazy = TRUE), f, i), i > 4500L))
  expect_identical(kept$f, d$f[4501:n])
  expect_identical(parquet_last_read()$dictionaries, 0L)
  # verbs see an ordinary factor
  tab <- dplyr::arrange(collect(dplyr::count(read_parquet_gpu(path, columns = c("f", "g"), lazy = FALSE), f, g)), f, g)
  want <- dplyr::count(dplyr::as_tibble(d), f, g)
  expect_identical(as.list(tab), as.list(want))
})

test_that("#411: a factor whose dictionary the writer gave up is read as strings, with the same values", {
  skip_if_no_gpu()
  fc_always()
  n <- 30000L
  f <- factor(sprintf("%s%06d", strrep("long", 12), seq_len(n)))
  path <- fc_file(data.frame(f = f, g = factor(rep_len(c("a", "b"), n))))
  expect_identical(fc_read(path, 0)$f, f)
  expect_identical(fc_read(path, 1, columns = "g")$g, factor(rep_len(c("a", "b"), n)))
  # one file with a dictionary and one without
  h <- factor(rep_len(levels(f)[1:3], 9000L), levels = levels(f))
  expect_identical(fc_read(c(fc_file(data.frame(f = h)), fc_file(data.frame(f = f))), 0)$f,
                   factor(c(as.character(h), as.character(f)), levels = levels(f)))
})

test_that("#411: DuckDB's pages with levels in the footer read right, as strings", {
  skip_if_no_gpu()
  fc_always()
  lv <- sprintf("k%04d", 0:999)
  sql <- "SELECT CASE WHEN i % 11 = 0 THEN NULL ELSE 'k' || lpad(((i * 7919) % 1000)::VARCHAR, 4, '0') END AS f, i::INTEGER AS i FROM range(200000) r(i)"
  i <- 0:199999
  want <- factor(ifelse(i %% 11 == 0, NA, sprintf("k%04d", as.integer((i * 7919) %% 1000))), levels = lv)
  for (o in c("", ", COMPRESSION zstd", ", COMPRESSION gzip", ", COMPRESSION uncompressed", ", PARQUET_VERSION v2")) {
    path <- fc_duck(sql, lv, o)
    for (threads in c(0, 4)) {
      withr::local_options(cuplyr.parquet_host_threads = threads)
      # (libcudf 26.02 can't decode the integers of DuckDB's version 2 files)
      if (grepl("v2", o)) {
        expect_identical(fc_read(path, 0, columns = "f")$f, want, info = paste(o, threads))
      } else {
        expect_identical(fc_read(path, 0), list(f = want, i = as.integer(i)), info = paste(o, threads))
      }
    }
  }
})

test_that("#411: factors whose text the host threads rewrite come as strings, others as codes", {
  skip_if_no_gpu()
  fc_always()
  withr::local_options(cuplyr.parquet_host_threads = 4)
  old <- parquet_host_pages()
  on.exit(parquet_host_pages(old), add = TRUE)
  d <- as.data.frame(fc_cases(12000L))
  path <- fc_file(d)
  parquet_host_pages("rewrite")
  expect_identical(fc_read(path, 0), as.list(d))
  expect_gt(parquet_last_read()$host_text, 0L)
  parquet_host_pages("all")
  expect_identical(fc_read(path, length(d)), as.list(d))
  expect_identical(parquet_last_read()$host_text, 0L)
  expect_gt(parquet_last_read()$host_chunks, 0L)
})

test_that("#411: a value that is no level is the same error, and only when a row that is read has it", {
  skip_if_no_gpu()
  fc_always()
  # 'zz' is in the dictionary of the file but no level; only row 5,000 has it
  path <- fc_relabel(factor(rep(c("a", "zz"), c(4999, 1))), "zz", "qq")
  for (lazy in c(FALSE, TRUE)) {
    err <- expect_error(collect(read_parquet_gpu(path, lazy = lazy)), class = "cuplyr_error_parquet_invalid")
    expect_match(conditionMessage(err), "Column `f` of .* holds a value that is not one of the factor levels")
  }
  # a preview reads the first rows, which are fine
  parquet_last_read(reset = TRUE)
  expect_output(print(read_parquet_gpu(path, lazy = TRUE)), "a")
  expect_identical(parquet_last_read()$dictionaries, 0L)
  # a level that no row has can be any
  f <- factor(rep_len(c("a", NA), 4000), levels = c("a", "zz"))
  expect_identical(fc_read(fc_relabel(f, "zz", "qq"), 1)$f, factor(as.character(f), levels = c("a", "qq")))
  # no level at all
  none <- fc_duck("SELECT 'a' AS f FROM range(3000) r(i)", character())
  expect_error(read_parquet_gpu(none, lazy = FALSE), class = "cuplyr_error_parquet_invalid")
})

test_that("#411: a preview of a factor shows the first rows, by way of strings", {
  skip_if_no_gpu()
  fc_always()
  d <- data.frame(f = factor(rep(c("first", "second"), c(20, 5980)), levels = c("second", "first")))
  path <- fc_file(d)
  parquet_last_read(reset = TRUE)
  out <- utils::capture.output(print(read_parquet_gpu(path, lazy = TRUE)))
  expect_true(any(grepl("first", out)))
  expect_identical(parquet_last_read()$dictionaries, 0L)
})

test_that("#411: a small table is read as strings, a larger one as codes", {
  skip_if_no_gpu()
  expect_identical(parquet_dictionary_rows(), 1e6)
  f <- factor(rep_len(c("b", NA, "a"), 1e6), levels = c("b", "a"))
  expect_identical(fc_read(fc_file(data.frame(f = f)), 1)$f, f)
  expect_identical(fc_read(fc_file(data.frame(f = f), row_group_size = 4e5), 1)$f, f)
  expect_identical(fc_read(fc_file(data.frame(f = f[-1])), 0)$f, f[-1])
  # the rows of all files count
  half <- fc_file(data.frame(f = f[1:500001]))
  expect_identical(fc_read(c(half, half), 1)$f, f[c(1:500001, 1:500001)])
})

test_that("#411: an error in a read as codes leaves nothing on the GPU", {
  skip_if_no_gpu()
  fc_always()
  held <- function(path) {
    gpu_alloc_tracking({
      failed <- tryCatch(is.null(read_parquet_gpu(path, lazy = FALSE)), error = function(e) TRUE)
      gc()
      failed
    })
  }
  bad <- fc_relabel(factor(rep_len(c("a", "a", "zz"), 50000)), "zz", "qq")
  got <- held(bad)
  expect_true(got$value)
  expect_identical(got$held_bytes, 0)

  # out of GPU memory: the read fails or, after the retry, succeeds
  d <- as.data.frame(fc_cases(12000L))
  path <- fc_file(d)
  on.exit(gpu_oom_inject(0L), add = TRUE)
  for (n in c(1L, 5L, 50L)) {
    gpu_oom_inject(n)
    got <- held(path)
    gpu_oom_inject(0L)
    expect_identical(got$held_bytes, 0, info = n)
  }
  expect_identical(fc_read(path, length(d)), as.list(d))
})
