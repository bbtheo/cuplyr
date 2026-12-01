# Records, quotes and blank-looking lines of read_csv_gpu() (#226): the part of the
# reader that runs in R (where the header is, what `skip` counts) and the cases the
# readr comparison of test-parity-226-read-csv.R does not pin: what differs from
# readr on purpose, memory, and the conditions of a read.

csv_text <- function(txt, env = parent.frame()) {
  f <- withr::local_tempfile(fileext = ".csv", .local_envir = env)
  writeBin(charToRaw(enc2utf8(txt)), f)
  f
}

head_of <- function(txt, skip = 0, delim = ",", quote = "\"") {
  csv_head(csv_text(txt), skip, delim, quote)
}

test_that("csv_head() counts records like libcudf: a quote opens a field only as its first byte", {
  # a quoted field with a line end is one record, so skip = 1 skips both lines
  h <- head_of("\"note\nmore\",z\na,b\n1,2\n", skip = 1)
  expect_identical(h$fields, c("a", "b"))
  expect_identical(h$skiprows, 1)
  # a quote in the middle of a field is a plain character
  h <- head_of("a,len 5\" pipe,c\n1,2,3\n")
  expect_identical(h$fields, c("a", "len 5\" pipe", "c"))
  expect_identical(h$skiprows, 0)
  h <- head_of("junk 5\" pipe\nx,y\n1,2\n", skip = 1)
  expect_identical(h$fields, c("x", "y"))
  # a quote after a space is not a quote either: its line end ends the record
  h <- head_of("a, \"b\nc\",d\n1,2\n", skip = 0)
  expect_identical(h$fields, c("a", "\"b"))
  # a doubled quote inside a quoted field, a quoted field holding the delimiter
  h <- head_of("\"he said \"\"x\"\"\",\"p,q\"\n1,2\n")
  expect_identical(h$fields, c("he said \"x\"", "p,q"))
  # spaces outside the quotes are dropped with the quotes, as the data's are
  expect_identical(head_of(" \"a\" , \"b c\" \n1,2\n")$fields, c("a", "b c"))
})

test_that("csv_head() counts a line of only spaces or tabs as blank, and the lines before the header", {
  h <- head_of("   \na,b\n1,2\n")
  expect_identical(h$fields, c("a", "b"))
  expect_identical(h$skiprows, 1)
  h <- head_of("x\n \t \n\n a,b\n1,2\n", skip = 1)
  expect_identical(h$fields, c("a", "b"))
  expect_identical(h$skiprows, 3)
  # skip counts the blank lines it passes
  h <- head_of("x\n\ny\na,b\n", skip = 2)
  expect_identical(h$fields, "y")
  expect_identical(h$skiprows, 2)
  # CRLF, and a byte order mark
  h <- head_of("\r\n  \r\na,b\r\n1,2\r\n")
  expect_identical(h$fields, c("a", "b"))
  expect_identical(h$skiprows, 2)
  expect_null(head_of("  \n\t\n"))
  expect_null(head_of("a\n", skip = 1))
})

test_that("csv_head() with a large skip takes time in the size of the file, not skip x size", {
  plain <- function(n, env = parent.frame()) {
    csv_text(paste0(paste0(1:n, ",", n:1, collapse = "\n"), "\n"), env = env)
  }
  quoted <- function(n, env = parent.frame()) {
    csv_text(paste0(paste0("\"", 1:n, "\",\"x\""), collapse = "\n"), env = env)
  }
  f <- list(n10k = plain(10000), n40k = plain(40000))
  q <- list(n10k = quoted(10000), n40k = quoted(40000))
  h <- csv_head(f$n40k, 30000, ",", "\"")
  expect_identical(h$fields, c("30001", "10000"))
  expect_identical(h$skiprows, 30000)
  # a skip past the integer range is past the end of any file libcudf reads
  expect_null(csv_head(f$n10k, 2^31, ",", "\""))
  h <- csv_head(q$n40k, 30000, ",", "\"")
  expect_identical(h$fields, c("30001", "x"))
  skip_timing_under_check()
  # A skip of 3/4 of the lines, at 4x the lines: linear is ~4x, skip x size ~16x.
  # Quoted lines are tokenized in a loop over the quotes, which is linear too.
  tm <- timing_medians(list(
    plain10k = function() csv_head(f$n10k, 7500, ",", "\""),
    plain40k = function() csv_head(f$n40k, 30000, ",", "\""),
    quoted10k = function() csv_head(q$n10k, 7500, ",", "\""),
    quoted40k = function() csv_head(q$n40k, 30000, ",", "\"")
  ), samples = 5L, warmup = 1L, sync = FALSE, label = "csv_head() skip growth")
  expect_lt(tm[["plain40k"]] / tm[["plain10k"]], 8)
  expect_lt(tm[["quoted40k"]] / tm[["quoted10k"]], 8)
})

test_that("csv_head() finds a record longer than the window it reads first", {
  long <- strrep("x", 5e6)
  h <- head_of(paste0("a,", long, "\n1,2\n"))
  expect_identical(h$fields, c("a", long))
  h <- head_of(paste0(long, "\nh,i\n1,2\n"), skip = 1)
  expect_identical(h$fields, c("h", "i"))
  expect_identical(h$skiprows, 1)
  # the records of the first window are skipped and the next window starts at a record
  many <- paste0(rep(strrep("y", 99), 60000L), collapse = "\n")
  h <- head_of(paste0(many, "\nh,i\n"), skip = 60000)
  expect_identical(h$fields, c("h", "i"))
})

test_that("a compressed file is an error that says so", {
  f <- withr::local_tempfile(fileext = ".csv.gz")
  con <- gzfile(f, "wb")
  writeLines(c("a,b", "1,2"), con)
  close(con)
  err <- tryCatch(csv_head(f, 0, ",", "\""), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_csv")
  expect_match(conditionMessage(err), "gzip-compressed")
  skip_if_no_gpu()
  expect_error(read_csv_gpu(f), class = "cuplyr_error_csv")
})

test_that("quotes with spaces around them read as readr reads them", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_text("a,b,c\n1, \"x\",\" y \"\n2,\"he said \"\"hi\"\"\" ,\" NA \"\n3, \"2\"\"3\" ,z\n4,\"\" ,\"\"\n")
  want <- suppressWarnings(readr::read_csv(f, col_types = readr::cols(.default = "c"), show_col_types = FALSE,
                                           progress = FALSE))
  got <- collect(read_csv_gpu(f, col_types = c(a = "character", b = "character", c = "character")))
  expect_identical(got$b, want$b)
  expect_identical(got$c, want$c)
})

test_that("a quoted header name is trimmed inside its quotes, as readr names it", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_text("\" a \", \"b c\" ,\"\"\"d\"\"\"\n1,2,3\n")
  want <- suppressMessages(readr::read_csv(f, show_col_types = FALSE, progress = FALSE))
  expect_identical(names(collect(read_csv_gpu(f))), names(want))
})

test_that("lines of only spaces are skipped, and n_max counts the rows that are left", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  txt <- "a,b\n1,x\n   \n2,y\n\t\n \n3,z\n4,w\n"
  f <- csv_text(txt)
  for (n in c(1, 2, 3, Inf)) {
    want <- suppressWarnings(readr::read_csv(f, n_max = n, show_col_types = FALSE, progress = FALSE))
    got <- collect(read_csv_gpu(f, n_max = n, lazy = FALSE))
    expect_identical(got$a, want$a, info = paste("n_max", n))
    expect_identical(got$b, want$b, info = paste("n_max", n))
  }
  # a column the file's first columns are not: the lines are found all the same
  want <- suppressWarnings(readr::read_csv(f, col_select = "b", show_col_types = FALSE, progress = FALSE))
  expect_identical(collect(read_csv_gpu(f, columns = "b"))$b, want$b)
  # a file of one column
  g <- csv_text("a\n1\n \n3\n")
  want <- suppressWarnings(readr::read_csv(g, show_col_types = FALSE, progress = FALSE))
  expect_identical(collect(read_csv_gpu(g))$a, want$a)
})

readr_chr <- function(f, ...) {
  suppressWarnings(suppressMessages(readr::read_delim(f, col_types = readr::cols(.default = "c"), trim_ws = TRUE,
                                                      show_col_types = FALSE, progress = FALSE, ...)))
}

# Every way of reading `f` returns readr's rows: eager, lazy, a lazy select() of
# each column alone, count(), dim(), `columns =`.
expect_rows_like_readr <- function(f, delim = ",", n_max = Inf) {
  want <- readr_chr(f, delim = delim, n_max = n_max)
  types <- stats::setNames(as.list(rep("character", ncol(want))), names(want))
  info <- paste("n_max", n_max)
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(read_csv_gpu(f, delim = delim, n_max = n_max, col_types = types, lazy = lazy))
    for (nm in names(want)) expect_identical(got[[nm]], want[[nm]], info = paste(nm, "lazy", lazy, info))
  }
  n <- nrow(want)
  lz <- read_csv_gpu(f, delim = delim, n_max = n_max, col_types = types, lazy = TRUE)
  expect_identical(collect(dplyr::count(lz))$n, n, info = info)
  expect_identical(dim(lz)[[1L]], n, info = info)
  for (nm in names(want)) {
    expect_identical(collect(dplyr::select(lz, dplyr::all_of(nm)))[[nm]], want[[nm]], info = paste(nm, info))
    expect_identical(collect(read_csv_gpu(f, delim = delim, n_max = n_max, columns = nm, col_types = types[nm],
                                          lazy = FALSE))[[nm]],
                     want[[nm]], info = paste(nm, info))
  }
}

test_that("a row of spaces and a delimiter is a row, as in readr, whichever columns are read", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  expect_rows_like_readr(csv_text("a,b\n1,2\n  ,\n3,4\n,\n"))
  expect_rows_like_readr(csv_text("a,b,c\n1,2,3\n  \n\n4,5,6\n  ,,\n1\n\n7,8,9\n"))
  # a value in the second column keeps the row
  expect_rows_like_readr(csv_text("a,b\n1,2\n  ,x\n"))
  # blank lines at the end, after a byte order mark
  expect_rows_like_readr(csv_text("a,b\n1,2\n\n  \n\n"))
  expect_rows_like_readr(csv_text("\xef\xbb\xbfa,b\n  \n1,2\n"))
})

test_that("blank lines are found in CR LF files, from the line alone", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # (a CR LF line end gives libcudf one more empty field; with two columns a third is read past them)
  expect_rows_like_readr(csv_text("a,b,c\r\n1,2,3\r\n  \r\n\r\n4,5,6\r\n  ,\r\n"))
  expect_rows_like_readr(csv_text("a,b\r\n1,2\r\n  \r\n  ,\r\n4,5\r\n"))
  expect_rows_like_readr(csv_text("a,b\r\n1,2\r\n  \r\n4,5\r\n  "))
  expect_rows_like_readr(csv_text("a\r\n1\r\n  \r\n\r\n2\r\n"))
})

test_that("a line of only tabs or spaces in a tab-delimited file is blank, however many columns it has", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  expect_rows_like_readr(csv_text("a\tb\tc\n1\t2\t3\n \t \t\n\t\tx\n4\t5\t6\n"), delim = "\t")
  expect_rows_like_readr(csv_text("a\tb\tc\r\n1\t2\t3\r\n\t\t\r\n4\t5\t6\r\n"), delim = "\t")
  # more columns than one batch: the blank-looking row with a value in column 11 stays, the
  # line of only tabs goes
  header <- paste(letters[1:12], collapse = "\t")
  full <- paste(1:12, collapse = "\t")
  late <- paste(c(rep("", 10), "x", ""), collapse = "\t")
  tabs <- strrep("\t", 11)
  f <- csv_text(paste0(paste(c(header, full, late, tabs, full), collapse = "\n"), "\n"))
  expect_identical(nrow(readr_chr(f, delim = "\t")), 3L)
  expect_rows_like_readr(f, delim = "\t")
  # one column: a line of tabs has an empty first field, `""` is a row
  expect_rows_like_readr(csv_text("a\n1\n\t\n \t \n2\n\"\"\n3\n"), delim = "\t")
})

test_that("a blank last line with no line end after it is a row where readr makes one", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # readr keeps it when it has as many fields as the file has columns
  # (libcudf shows no field after a delimiter that ends the file: `  ,` there is two fields)
  for (txt in c("a\n1\n  ", "a\n1\n\t", "a\r\n1\r\n  ", "a\n1\n\n ", "a,b\n1,2\n  ", "a,b\r\n1,2\r\n  \r\n4,5\r\n  ",
                "a,b\n1,2\n  ,", "a,b,c\n1,2,3\n  ,")) {
    expect_rows_like_readr(csv_text(txt))
  }
  for (txt in c("a\tb\n1\t2\n\t", "a\tb\n1\t2\n \t ", "a\tb\n1\t2\n  ", "a\tb\tc\n1\t2\t3\n\t")) {
    expect_rows_like_readr(csv_text(txt), delim = "\t")
  }
  # a limit that stops before the last line doesn't keep anything
  f <- csv_text("a\n1\n2\n  ")
  expect_identical(collect(read_csv_gpu(f, n_max = 2, lazy = FALSE))$a, c(1, 2))
})

test_that("a short last line with no line end after it is not a row, as in readr", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # readr keeps the line only when it has a field for every column (`w,v,` has three)
  for (txt in c("a,b,c\nx,y,z\nw", "a,b,c\nx,y,z\nw,v", "a,b,c\nx,y,z\nw,v,", "a,b,c\nx,y,z\nw,v,u",
                "a,b\nx,y\nw", "a,b,c\nw\nv\nx", "a,b,c\nw\nx,y,z", "a,b,c\r\nx,y,z\r\nw")) {
    expect_rows_like_readr(csv_text(txt))
  }
  for (txt in c("a\tb\tc\n1\t2\t3\nw", "a\tb\tc\n1\t2\t3\nw\tv\t")) {
    expect_rows_like_readr(csv_text(txt), delim = "\t")
  }
  # n_max as many as the file's lines, or one less
  f <- csv_text("a,b,c\nx,y,z\nw")
  for (n in 1:3) {
    want <- suppressWarnings(readr::read_csv(f, n_max = n, col_types = readr::cols(.default = "c"), progress = FALSE))
    expect_identical(collect(read_csv_gpu(f, n_max = n, lazy = FALSE))$a, want$a, info = n)
  }
})

test_that("n_max that reaches a short last line past a dropped blank line doesn't bring it back", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # one blank line dropped before the last line: the read of n_max + 1 lines ends on it
  for (txt in c("a,b\n1,x\n\n2,y\n3", "a,b\n1,x\n   \n2,y\nw", "a,b,c\nx,y,z\n\nu,v,w\nq,r",
                "a,b\r\n1,x\r\n\r\n2,y\r\n3")) {
    for (n in c(2, 3, 4, Inf)) expect_rows_like_readr(csv_text(txt), n_max = n)
  }
  for (n in c(2, 3, 4, Inf)) expect_rows_like_readr(csv_text("a\tb\n1\tx\n\t\n2\ty\n3"), delim = "\t", n_max = n)
  # a guessed type sees only the rows
  f <- csv_text("a,b\n1,2\n\n3,4\nx")
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(collect(read_csv_gpu(f, n_max = 3, lazy = lazy))$a, c(1, 3), info = lazy)
  }
  # nor does the print preview
  f <- csv_text(paste0("a,b\n", paste0(1:5, ",x", collapse = "\n"), "\n\n", paste0(6:9, ",y", collapse = "\n"), "\nshort"))
  out <- capture.output(print(read_csv_gpu(f, lazy = TRUE)))
  expect_false(any(grepl("NA", out, fixed = TRUE)))
  expect_true(any(grepl("$ a <dbl> 1, 2, 3, 4, 5, 6, 7, 8, 9", out, fixed = TRUE)))
})

test_that("with na = character(), an absent field is empty in guessed and declared columns too", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_text("a,b,c\nx,1,2020-01-01\nw\nv,3,2020-01-02\n")
  want <- suppressWarnings(readr::read_csv(f, na = character(), show_col_types = FALSE, progress = FALSE))
  # the empty fields are not numbers or dates: NA with a warning, as in readr
  expect_warning(got <- collect(read_csv_gpu(f, na = character(), lazy = FALSE)), class = "cuplyr_warning_csv_parse")
  expect_identical(got$a, want$a)
  expect_identical(got$b, want$b)
  expect_equal(got$c, want$c)
  expect_warning(typed <- collect(read_csv_gpu(f, na = character(), col_types = c(b = "integer"), lazy = TRUE)),
                 class = "cuplyr_warning_csv_parse")
  expect_identical(typed$b, c(1L, NA, 3L))
})

test_that("a padded quoted field is unquoted only when every quote inside it is doubled", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # 1, 2: quoted after a space, doubled quotes inside; 3: a value libcudf has unquoted, with
  # quotes in it and a space at its start
  f <- csv_text("a,b\n1, \"x \"\"y\"\" z\" \n2,\t\"a\"\"\"\"b\"\t\n3,\" \"\"a\"\" and \"\"b\"\"\"\n")
  want <- readr_chr(f, delim = ",")
  expect_identical(want$b, c("x \"y\" z", "a\"\"b", "\"a\" and \"b\""))
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(read_csv_gpu(f, col_types = c(a = "character", b = "character"), lazy = lazy))
    expect_identical(got$b, want$b)
  }
})

test_that("a tab-delimited file many batches wide finds its blank lines", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  nc <- 150L
  header <- paste0("c", seq_len(nc))
  full <- paste(seq_len(nc), collapse = "\t")
  late <- paste(c(rep("", nc - 2L), "x", ""), collapse = "\t")  # a value in the last batch
  tabs <- strrep("\t", nc - 1L)
  spaces <- paste(rep(" ", nc), collapse = "\t")
  f <- csv_text(paste0(paste(c(paste(header, collapse = "\t"), full, tabs, late, spaces, full), collapse = "\n"), "\n"))
  want <- readr_chr(f, delim = "\t")
  expect_identical(nrow(want), 3L)
  types <- stats::setNames(as.list(rep("character", nc)), header)
  got <- collect(read_csv_gpu(f, delim = "\t", col_types = types, lazy = FALSE))
  expect_identical(names(got), names(want))
  for (nm in header) expect_identical(got[[nm]], want[[nm]], info = nm)
  lz <- read_csv_gpu(f, delim = "\t", col_types = types, lazy = TRUE)
  expect_identical(collect(dplyr::select(lz, c1))$c1, want$c1)
  expect_identical(collect(dplyr::count(lz))$n, 3L)
})

test_that("a line that is only a quoted blank text is skipped, which readr does not", {
  skip_if_no_gpu()
  # libcudf takes the quotes off `""` and `"  "`: such a line can't be told from a blank one
  f <- csv_text("a,b\n1,2\n\"\"\n\"  \"\n3,4\n")
  expect_identical(collect(read_csv_gpu(f, lazy = FALSE))$a, c(1, 3))
  # (readr: 1, NA, NA, 3.) In a file of one column `""` is a row, as in readr
  g <- csv_text("a\n1\n\n\"\"\n\"  \"\n2\n")
  expect_identical(collect(read_csv_gpu(g, lazy = FALSE))$a, c(1, NA, 2))
})

test_that("a file ending in a quote that opens a field is refused before libcudf reads it", {
  # (no GPU: the check runs in R, and libcudf faults on such a file)
  for (txt in c("a,b\n1,x\n2,\"", "a,b\n1,x\n\"", "\"", "\xef\xbb\xbf\"")) {
    err <- tryCatch(head_of(txt), error = function(e) e)
    expect_s3_class(err, "cuplyr_error_csv_invalid")
  }
  # a quote that closes a field, or follows anything else, is fine
  expect_identical(head_of("a,b\n1,\"x,\"")$fields, c("a", "b"))
  expect_identical(head_of("a,\"b\n,\"")$fields, c("a", "b\n,"))
  expect_identical(head_of("a,b\n1,x\"")$fields, c("a", "b"))
  expect_identical(head_of("a,b\n1, \"")$fields, c("a", "b"))
  # with no quoting, a quote is text
  expect_identical(head_of("a,b\n1,\"", quote = "")$fields, c("a", "b"))
  # the check looks past the first window of the file
  long <- paste0("a,b\n", strrep("1,\"x\ny\"\n", 2e5), "2,\"")
  expect_error(head_of(long), class = "cuplyr_error_csv_invalid")
})

test_that("a lone quote with spaces around it, and stray quotes inside quotes, read as readr reads them", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_text("a,b\n1, \" \n2,\t\"\t\n3, \"x\"y\"\n4, \"\"\"y\"\"\" \n5,\"\"\"z\"\"\"\n")
  want <- readr_chr(f, delim = ",")
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(read_csv_gpu(f, col_types = c(a = "character", b = "character"), lazy = lazy))
    expect_identical(got$b[-3], want$b[-3])
    # a single quote inside quotes after a space: the field is left as it is (readr: xy)
    expect_identical(got$b[[3]], "\"x\"y\"")
  }
  # quoted text inside a quoted field between spaces: the inner quotes go too (readr keeps them)
  g <- csv_text("a,b\n1,\" \"\"x\"\" \"\n")
  expect_identical(collect(read_csv_gpu(g, lazy = FALSE))$b, "x")
  # another quote character, which is special in a regex
  h <- csv_text("a|b\n1| *x**y* \n2| * \n")
  expect_identical(collect(read_csv_gpu(h, delim = "|", quote = "*", lazy = FALSE))$b, c("x*y", NA))
})

test_that("a declared integer reads a lone minus sign as 0, as readr does", {
  skip_if_no_gpu()
  f <- csv_text("a\n-\n1\n -1\n")
  expect_no_warning(got <- collect(read_csv_gpu(f, col_types = c(a = "integer"), lazy = FALSE)))
  expect_identical(got$a, c(0L, 1L, -1L))
})

test_that("a row with more fields than the header keeps the first ones, and an empty file is an error", {
  skip_if_no_gpu()
  f <- csv_text("a,b\n1,x,y\n2,z\n")
  got <- collect(read_csv_gpu(f, lazy = FALSE))
  expect_identical(got$b, c("x", "z"))
  expect_no_warning(read_csv_gpu(f, lazy = FALSE))
  expect_error(read_csv_gpu(csv_text("")), class = "cuplyr_error_csv_invalid")
})

test_that("printing and dim() of a lazy CSV read quietly and convert nothing they don't show", {
  skip_if_no_gpu()
  f <- csv_text("a,b\n1,x\noops,y\n3,z\n")
  lazy <- read_csv_gpu(f, col_types = c(a = "double"), lazy = TRUE)
  expect_no_warning(utils::capture.output(print(lazy)))
  # the row count is read from the text column
  csv_last_read(reset = TRUE)
  expect_no_warning(d <- dim(lazy))
  expect_identical(as.integer(d), c(3L, 2L))
  expect_identical(csv_last_read()$columns, "b")
  # with no text column, the first one is read
  g <- read_csv_gpu(csv_text("a,b\n1,2\n3,4\n"), lazy = TRUE)
  expect_identical(as.integer(dim(g)), c(2L, 2L))
})

test_that("a column is converted in slices that join up", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  n <- 2^20 + 37  # past the 2^20 rows converted at a time
  set.seed(7)
  d <- data.frame(x = round(runif(n, -1e6, 1e6), 5), i = sample.int(2e9, n) - 1e9L, s = "t")
  d$x[c(1, 2^20, 2^20 + 1, n)] <- c(0, 1e-3, NA, 123456.789)
  d$s[2^20 + 1] <- NA
  f <- withr::local_tempfile(fileext = ".csv")
  utils::write.csv(d, f, row.names = FALSE)
  want <- suppressWarnings(readr::read_csv(f, col_types = "ddc", show_col_types = FALSE, progress = FALSE))
  got <- collect(read_csv_gpu(f, col_types = c(x = "double", i = "double", s = "character"), lazy = FALSE))
  expect_identical(got$x, want$x)
  expect_identical(got$i, want$i)
  expect_identical(got$s, want$s)
  # a text that is no number, past the first slice, is counted in the warning
  d$x <- as.character(d$x)
  d$x[n - 1] <- "oops"
  utils::write.csv(d, f, row.names = FALSE)
  w <- tryCatch(read_csv_gpu(f, col_types = c(x = "double"), lazy = FALSE), warning = function(w) w)
  expect_s3_class(w, "cuplyr_warning_csv_parse")
  expect_match(conditionMessage(w), "`x` (1)", fixed = TRUE)
})
