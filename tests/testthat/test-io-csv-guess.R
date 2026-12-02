# The pieces of read_csv_gpu() that run in R and need no GPU: the header, the
# rows readr samples to guess a type, and the guess itself (a port of vroom's
# guess_type__()), checked against readr.

test_that("gpu_csv_guess_rows() picks vroom's rows: every step-th and always the last", {
  # A C++ function of the binding: it needs the library, not a GPU.
  skip_if_no_binding()
  expect_identical(gpu_csv_guess_rows(0, 1000), numeric())
  expect_identical(gpu_csv_guess_rows(1, 1000), 0)
  expect_identical(gpu_csv_guess_rows(5, 1000), c(0, 1, 2, 3, 4))
  # 3000 rows, guess_max 10: step 300, rows 0, 300, ..., 2400 and the last
  rows <- gpu_csv_guess_rows(3000, 10)
  expect_identical(rows, c(seq(0, 2400, by = 300), 2999))
  expect_length(rows, 10L)
  # one row guessed: the last one
  expect_identical(gpu_csv_guess_rows(50, 1), 49)
  expect_identical(gpu_csv_guess_rows(3000, Inf), as.numeric(0:2999))
})

test_that("csv_first_record() reads the header the way readr names the columns", {
  rec <- function(txt, skip = 0, delim = ",", quote = "\"", raw = NULL) {
    f <- withr::local_tempfile(fileext = ".csv")
    writeBin(raw %||% charToRaw(enc2utf8(txt)), f)
    csv_head(f, skip, delim, quote)$fields
  }
  expect_identical(rec("a,b,c\n1,2,3\n"), c("a", "b", "c"))
  expect_identical(rec("a,b\r\n1,2\r\n"), c("a", "b"))
  expect_identical(rec("a,b"), c("a", "b"))
  expect_identical(rec(" a , b \n"), c("a", "b"))
  expect_identical(rec("\"x, y\",\"he said \"\"hi\"\"\",z\n"), c("x, y", "he said \"hi\"", "z"))
  expect_identical(rec("\"two\nlines\",b\n1,2\n"), c("two\nlines", "b"))
  expect_identical(rec("a,,c\n"), c("a", "", "c"))
  expect_identical(rec("a,b,\n"), c("a", "b", ""))
  expect_identical(rec("junk\nmore junk\nx,y\n1,2\n", skip = 2), c("x", "y"))
  expect_identical(rec("\n\nx,y\n"), c("x", "y"))
  expect_identical(rec("a\tb\n", delim = "\t"), c("a", "b"))
  expect_identical(rec("'x, y',b\n", quote = "'"), c("x, y", "b"))
  expect_identical(rec(NULL, raw = c(as.raw(c(0xef, 0xbb, 0xbf)), charToRaw("a,b\n1,2\n"))), c("a", "b"))
  expect_identical(rec("été,中文\n"), c("été", "中文"))
  expect_null(rec(""))
  expect_null(rec("\n\n"))
  expect_null(rec("a\n", skip = 5))
  # a header longer than the first chunk that is read
  long <- paste0("c", seq_len(40000L), collapse = ",")
  expect_length(rec(paste0(long, "\n1\n")), 40000L)
})

test_that("csv_column_names() names columns as readr does", {
  expect_identical(csv_column_names(c("a", "b"), TRUE, TRUE), c("a", "b"))
  expect_identical(csv_column_names(c("1", "x"), FALSE, TRUE), c("X1", "X2"))
  expect_identical(csv_column_names(c("1", "x"), c("p", "q"), TRUE), c("p", "q"))
  expect_null(csv_column_names(c("1", "x"), c("p"), TRUE))
  expect_identical(csv_column_names(c("a", "a", ""), TRUE, TRUE), c("a...1", "a...2", "...3"))
})

test_that("csv_guess_type() guesses as readr's read_csv() does", {
  skip_if_not_installed("readr")
  # (readr::guess_parser() is not the oracle: read_csv() guesses with vroom's own
  # code.) readr's `number` ("1,000") and `time` (hms) are character in cuplyr, and
  # so is a compact date-time ("20200101T100000"): see ?read_csv_gpu
  readr_guess <- function(x) {
    f <- withr::local_tempfile(fileext = ".csv")
    writeLines(c("x", paste0("\"", x, "\"")), f)
    got <- suppressWarnings(readr::read_csv(f, show_col_types = FALSE, progress = FALSE))$x
    switch(class(got)[[1L]], logical = "logical", numeric = "double", Date = "Date",
           POSIXct = "POSIXct", "character")
  }
  columns <- list(
    c("1", "2.5"), c("T", "F"), c("true", "False"), c("TRUE", "1"), c("1", "T"), c("yes", "no"),
    "007", "0.5", "-007", "00", "0", "1e5", "1d5", "1E-3", c("Inf", "-inf", "NaN", "nan", "+INF"),
    "infinity", "+5", c(".5", "5."), "1e", "1e+", "1.2.3", "1 000", "1,000", "$5", "5%",
    "2020-01-01", c("2020-01-01", "2020/01/01"), "2020-1-5", "2020-13-01", "2020-01-01x",
    "2020-01-01 10:00:00", "2020-01-01T10:00:00Z", "2020-01-01T10:00:00+02:00",
    "2020-01-01T10:00:00+0200", "2020-01-01 10:00", "2020-01-01T10", "2020-01-01 10:00:00.5",
    c("2020-01-01", "2020-01-01 10:00:00"), "2020-02-30 10:00:00", "2020-01-01 25:00:00",
    "2020-01-01 10:00:00z", "2020-01-01  10:00:00", "2020/01/01 10:00:00", "10:00:00", "10:00",
    "2020", "20200101", c("1", "x"), c("a", "b")
  )
  for (x in columns) {
    want <- readr_guess(x)
    # the one difference of this list: readr's `number` (grouping marks) is character here
    if (identical(x, "1,000")) want <- "character"
    expect_identical(csv_guess_type(x), want, info = paste(x, collapse = " | "))
  }
  # missing values are skipped, a column of only missing values is logical
  expect_identical(csv_guess_type(c(NA, "1", "")), "double")
  expect_identical(csv_guess_type(c(NA, NA, "")), "logical")
  expect_identical(csv_guess_type(character()), "character")
  expect_identical(csv_guess_type("1,5", decimal = ","), "double")
  expect_identical(csv_guess_type("1.5", decimal = ","), "character")
})
