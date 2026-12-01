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
  txt <- paste0(paste0(1:30000, ",", 30000:1, collapse = "\n"), "\n")
  f <- csv_text(txt)
  elapsed <- system.time(h <- csv_head(f, 20000, ",", "\""))[["elapsed"]]
  expect_identical(h$fields, c("20001", "10000"))
  expect_identical(h$skiprows, 20000)
  expect_lt(elapsed, 1)
  # a skip past the integer range is past the end of any file libcudf reads
  expect_null(csv_head(f, 2^31, ",", "\""))
  # quoted lines are tokenized in a loop over the quotes, not over the bytes
  q <- csv_text(paste0(paste0("\"", 1:20000, "\",\"x\""), collapse = "\n"))
  elapsed <- system.time(h <- csv_head(q, 15000, ",", "\""))[["elapsed"]]
  expect_identical(h$fields, c("15001", "x"))
  expect_lt(elapsed, 2)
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

test_that("a row of spaces and delimiters only is skipped, which readr does not", {
  skip_if_no_gpu()
  f <- csv_text("a,b\n1,2\n  ,\n3,4\n,\n")
  got <- collect(read_csv_gpu(f, lazy = FALSE))
  expect_identical(got$a, c(1, 3, NA))
  # (readr gives 1, NA, 3, NA)
  # a value in the second column keeps the row
  g <- csv_text("a,b\n1,2\n  ,x\n")
  expect_identical(collect(read_csv_gpu(g, lazy = FALSE))$b, c("2", "x"))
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
