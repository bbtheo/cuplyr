# read_csv_gpu() (#226): CSV files parsed by libcudf on the GPU, compared with
# readr::read_csv() on the same file with the same options and declared types.
#
# Every comparison checks the column names, each column's class, its storage
# type (except Date, whose storage R doesn't fix) and its values exactly:
# `identical()` tells NA from NaN and 1 from 1L.

csv_write <- function(txt, env = parent.frame()) {
  f <- withr::local_tempfile(fileext = ".csv", .local_envir = env)
  writeBin(charToRaw(enc2utf8(txt)), f)
  f
}

# A readr result without its spec/problems attributes, as a plain tibble.
csv_plain <- function(x) {
  x <- as.data.frame(x)
  attr(x, "spec") <- NULL
  attr(x, "problems") <- NULL
  tibble::as_tibble(x)
}

csv_readr <- function(f, ...) {
  csv_plain(suppressWarnings(suppressMessages(
    readr::read_csv(f, show_col_types = FALSE, progress = FALSE, ...)
  )))
}

csv_readr_delim <- function(f, ...) {
  csv_plain(suppressWarnings(suppressMessages(
    readr::read_delim(f, show_col_types = FALSE, progress = FALSE, ...)
  )))
}

expect_csv_identical <- function(got, want, label = "") {
  got <- csv_plain(got)
  testthat::expect_identical(names(got), names(want), info = label)
  testthat::expect_identical(nrow(got), nrow(want), info = label)
  testthat::expect_identical(lapply(got, class), lapply(want, class), info = label)
  for (nm in names(want)) {
    g <- got[[nm]]
    w <- want[[nm]]
    info <- paste0(label, " column `", nm, "`")
    if (inherits(w, "Date")) {
      testthat::expect_identical(as.numeric(g), as.numeric(w), info = info)
    } else if (inherits(w, "POSIXct")) {
      testthat::expect_identical(as.numeric(g), as.numeric(w), info = info)
      testthat::expect_identical(attr(g, "tzone"), attr(w, "tzone"), info = info)
    } else {
      testthat::expect_identical(typeof(g), typeof(w), info = info)
      testthat::expect_identical(unclass(g), unclass(w), info = info)
    }
  }
}

# Read `f` eagerly and lazily with the same arguments and compare both with `want`.
expect_csv_both <- function(f, want, ...) {
  eager <- read_csv_gpu(f, ..., lazy = FALSE)
  expect_s3_class(eager, "tbl_gpu")
  expect_identical(eager$exec_mode, "eager")
  expect_csv_identical(collect(eager), want, "eager")

  lazy <- read_csv_gpu(f, ..., lazy = TRUE)
  expect_s3_class(lazy, "tbl_gpu")
  expect_identical(lazy$exec_mode, "lazy")
  expect_csv_identical(collect(lazy), want, "lazy")
}

# -----------------------------------------------------------------------------
# Type guessing, as readr guesses
# -----------------------------------------------------------------------------

test_that("read_csv_gpu() guesses logical, double, character, Date and POSIXct like readr", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write(paste0(
    "lgl,int,dbl,chr,date,dttm\n",
    "TRUE,1,2.5,x,2020-01-01,2020-01-01 10:00:00\n",
    "false,2,-0.125,yy,2021-12-31,2021-06-01 00:00:01\n",
    "T,3,1e5,zzz,1970-01-01,1999-12-31 23:59:59\n",
    "F,-4,-1.5E-3,w,1969-12-31,2000-02-29 12:30:00\n"
  ))
  want <- csv_readr(f)
  # (the readr facts this file is about: an integer column is a double)
  expect_identical(vapply(want, function(x) class(x)[[1L]], ""),
                   c(lgl = "logical", int = "numeric", dbl = "numeric", chr = "character",
                     date = "Date", dttm = "POSIXct"))
  expect_csv_both(f, want)
})

test_that("read_csv_gpu() reads ISO 8601 date-times with T, Z and fractional seconds as UTC", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write(paste0(
    "a,b,c\n",
    "2020-01-01T10:00:00Z,2020-01-01T10:00:00,2020-01-01 10:00:00.5\n",
    "2021-06-01T00:00:01Z,2021-06-01T23:59:59,2021-06-01 00:00:00.25\n"
  ))
  expect_csv_both(f, csv_readr(f))
})

test_that("read_csv_gpu() guesses a column of only missing values as logical", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b,c\nNA,,1\nNA,,2\n")
  want <- csv_readr(f)
  expect_type(want$a, "logical")
  expect_type(want$b, "logical")
  expect_csv_both(f, want)
})

test_that("read_csv_gpu() reads Inf, -Inf and NaN in a double column", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a\n1.5\nInf\n-Inf\nNaN\nNA\n")
  want <- csv_readr(f)
  expect_true(is.nan(want$a[[4L]]))
  expect_true(is.na(want$a[[5L]]) && !is.nan(want$a[[5L]]))
  expect_csv_both(f, want)
})

test_that("read_csv_gpu() parses doubles to the same bits as readr", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  set.seed(226)
  x <- c(0.1, 0.2, 0.3, 1 / 3, 2 / 3, pi, exp(1), 1e-300, 1.7976931348623157e308, 4.9e-324,
         123456789.123456789, -0.000123456789, runif(200, -1e6, 1e6), rnorm(200))
  txt <- paste0("x\n", paste(sprintf("%.17g", x), collapse = "\n"), "\n")
  f <- csv_write(txt)
  want <- csv_readr(f)
  expect_csv_both(f, want)
})

test_that("read_csv_gpu() guesses from the rows readr samples (guess_max)", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # readr (vroom 1.7) guesses from guess_max rows: rows 0, step, 2 * step, ...
  # (step = n %/% guess_max, 0-based) and always the last row. 3000 rows and
  # guess_max = 10: step 300.
  make <- function(bad_row) {
    v <- rep("1", 3000L)
    v[[bad_row + 1L]] <- "abc"
    paste0("a,b\n", paste0(v, ",x", collapse = "\n"), "\n")
  }
  sampled <- csv_write(make(1500L))   # 5 * 300: in the sample, the column is character
  missed <- csv_write(make(1501L))    # not in the sample: double, and "abc" reads as NA
  last <- csv_write(make(2999L))      # the last row is always in the sample
  want_sampled <- csv_readr(sampled, guess_max = 10)
  want_missed <- csv_readr(missed, guess_max = 10)
  expect_type(want_sampled$a, "character")
  expect_type(want_missed$a, "double")
  expect_csv_both(sampled, want_sampled, guess_max = 10)
  expect_csv_both(missed, want_missed, guess_max = 10)
  expect_csv_both(last, csv_readr(last, guess_max = 10), guess_max = 10)
  # the default guess_max (1000) on 3000 rows: step 3
  expect_csv_both(missed, csv_readr(missed))
  expect_csv_both(sampled, csv_readr(sampled))
})

test_that("read_csv_gpu() follows readr's guessing rules for leading zeros and empty columns", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # "007" is not a number to readr; "0.5" is; an empty file body is character
  f <- csv_write("a,b,c\n007,0.5,x\n010,0,y\n")
  expect_csv_both(f, csv_readr(f))
  g <- csv_write("a,b\n1,x\n2,y\n")
  expect_csv_both(g, csv_readr(g, n_max = 0), n_max = 0)
})

# -----------------------------------------------------------------------------
# Missing values and empty strings
# -----------------------------------------------------------------------------

test_that("read_csv_gpu() reads NA and empty fields as missing by default, quoted or not", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write(paste0(
    "num,chr,lgl\n",
    "1,a,TRUE\n",
    "NA,NA,NA\n",
    ",,\n",
    "\"NA\",\"\",\"NA\"\n",
    "4,d,FALSE\n"
  ))
  want <- csv_readr(f)
  expect_csv_both(f, want)
})

test_that("read_csv_gpu(na =) takes the missing-value strings, and not libcudf's defaults", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # strings libcudf (like pandas) would read as missing by default stay strings
  f <- csv_write("a,b,c\n1,x,NULL\n-,missing,n/a\n3,NA,#N/A\n")
  expect_csv_both(f, csv_readr(f, na = c("-", "missing")), na = c("-", "missing"))
  expect_csv_both(f, csv_readr(f))
})

test_that("read_csv_gpu(na = character()) keeps empty strings in a character column", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b\nx,1\n,2\n\"\",3\nNA,4\n")
  want <- csv_readr(f, na = character())
  expect_identical(want$a, c("x", "", "", "NA"))
  expect_csv_both(f, want, na = character())
})

# -----------------------------------------------------------------------------
# Quoting, delimiters, line endings, whitespace
# -----------------------------------------------------------------------------

test_that("read_csv_gpu() reads quoted fields with delimiters, doubled quotes and newlines", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write(paste0(
    "id,text,n\n",
    "1,\"a, b\",10\n",
    "2,\"she said \"\"hi\"\"\",20\n",
    "3,\"line one\nline two\",30\n",
    "4,plain,40\n",
    "5,\"été 中文\",50\n"
  ))
  want <- csv_readr(f)
  expect_identical(want$text[[3L]], "line one\nline two")
  expect_csv_both(f, want)
})

test_that("read_csv_gpu(quote =) takes another quote character", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b\n'x, y',1\n'z',2\n")
  expect_csv_both(f, csv_readr(f, quote = "'"), quote = "'")
})

test_that("read_csv_gpu() reads Windows line endings and skips blank lines", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b\r\n1,x\r\n2,y\r\n")
  expect_csv_both(f, csv_readr(f))
  g <- csv_write("a,b\n1,x\n\n2,y\n")
  expect_csv_both(g, csv_readr(g))
})

test_that("read_csv_gpu() reads a last line without a newline", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b\n1,x\n2,y")
  expect_csv_both(f, csv_readr(f))
})

test_that("read_csv_gpu() trims spaces around unquoted fields, like readr", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b,c\n 1 , x ,2020-01-01\n2,  y,  2020-01-02  \n")
  expect_csv_both(f, csv_readr(f))
})

test_that("read_csv_gpu() reads a quoted field with spaces outside its quotes like readr", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b\n1, \"x\"\n2, \"NA\"\n3,\"y\" \n")
  want <- csv_readr(f)
  expect_identical(want$b, c("x", NA, "y"))
  expect_csv_both(f, want)
  g <- csv_write("a,b\n1, \"2.5\"\n2, \"3\"\n")
  want_g <- csv_readr(g)
  expect_identical(want_g$b, c(2.5, 3))
  expect_csv_both(g, want_g)
})

test_that("read_csv_gpu() skips lines of only spaces, before the header and between rows", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b\n1,x\n   \n2,y\n")
  want <- csv_readr(f)
  expect_identical(nrow(want), 2L)
  expect_csv_both(f, want)
  g <- csv_write("   \na,b\n1,x\n")
  want_g <- csv_readr(g)
  expect_identical(names(want_g), c("a", "b"))
  expect_csv_both(g, want_g)
})

test_that("read_csv_gpu(delim =) reads other delimiters", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a\tb\tc\n1\tx\t2.5\n2\ty\t3.5\n")
  expect_csv_both(f, csv_readr_delim(f, delim = "\t"), delim = "\t")
  g <- csv_write("a|b\n1|x\n2|y\n")
  expect_csv_both(g, csv_readr_delim(g, delim = "|"), delim = "|")
})

test_that("read_csv_gpu(decimal_mark =) reads a comma decimal mark", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a;b;c\n1,5;x;3\n-2,25;y;4\n")
  want <- csv_readr_delim(f, delim = ";", locale = readr::locale(decimal_mark = ","))
  expect_identical(want$a, c(1.5, -2.25))
  expect_csv_both(f, want, delim = ";", decimal_mark = ",")
})

# -----------------------------------------------------------------------------
# Header, skip, n_max
# -----------------------------------------------------------------------------

test_that("read_csv_gpu(col_names = FALSE) names the columns X1, X2, ... like readr", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("1,x,2020-01-01\n2,y,2020-01-02\n")
  want <- csv_readr(f, col_names = FALSE)
  expect_identical(names(want), c("X1", "X2", "X3"))
  expect_csv_both(f, want, col_names = FALSE)
})

test_that("read_csv_gpu(col_names = <names>) reads the first line as data", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("1,x\n2,y\n")
  expect_csv_both(f, csv_readr(f, col_names = c("p", "q")), col_names = c("p", "q"))
})

test_that("read_csv_gpu(skip =) skips lines before the header", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a note\nanother note\na,b\n1,x\n2,y\n")
  expect_csv_both(f, csv_readr(f, skip = 2), skip = 2)
  expect_csv_both(f, csv_readr(f, skip = 3, col_names = FALSE), skip = 3, col_names = FALSE)
})

test_that("read_csv_gpu(skip =) counts a quoted field across lines as one record, and is fast", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("\"note\nmore\",z\na,b\n1,2\n")
  want <- csv_readr(f, skip = 1)
  expect_identical(names(want), c("a", "b"))
  expect_csv_both(f, want, skip = 1)
  # a quote inside an unquoted header field is a plain character. (readr 2.2.0
  # toggles its quote state there while finding the header line and returns 7
  # columns and no rows, though it reads such a quote in a data row as text;
  # cuplyr reads the header the way libcudf and readr read data rows.)
  g <- csv_write("a,len 5\" pipe,c\n1,2,3\n")
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(read_csv_gpu(g, lazy = lazy))
    expect_identical(names(got), c("a", "len 5\" pipe", "c"))
    expect_identical(nrow(got), 1L)
    expect_identical(got$a, 1)
    expect_identical(got[[2L]], 2)
    expect_identical(got$c, 3)
  }
  # skipping many lines doesn't take time quadratic in the lines skipped
  h <- csv_write(paste0(paste0(1:30000, ",", 30000:1, collapse = "\n"), "\n"))
  want_h <- csv_readr(h, skip = 20000, col_names = FALSE)
  elapsed <- system.time(got <- collect(read_csv_gpu(h, skip = 20000, col_names = FALSE, lazy = FALSE)))[["elapsed"]]
  expect_csv_identical(got, want_h, "skip 20000")
  expect_lt(elapsed, 5)
})

test_that("read_csv_gpu(n_max =) reads at most that many data rows", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b\n1,x\n2,y\n3,z\n4,w\n")
  expect_csv_both(f, csv_readr(f, n_max = 2), n_max = 2)
  expect_csv_both(f, csv_readr(f, n_max = 0), n_max = 0)
  expect_csv_both(f, csv_readr(f, n_max = 100), n_max = 100)
  expect_csv_both(f, csv_readr(f, skip = 1, n_max = 2, col_names = FALSE),
                  skip = 1, n_max = 2, col_names = FALSE)
})

test_that("read_csv_gpu() reads a file with a header and no rows", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b,c\n")
  want <- csv_readr(f)
  expect_identical(nrow(want), 0L)
  expect_csv_both(f, want)
  # declared types hold on zero rows
  want_t <- csv_readr(f, col_types = readr::cols(a = readr::col_integer(), b = readr::col_character(),
                                                  c = readr::col_date()))
  expect_csv_both(f, want_t, col_types = c(a = "integer", b = "character", c = "Date"))
})

test_that("read_csv_gpu() repairs duplicate and empty column names like readr", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,a,\n1,2,3\n")
  want <- csv_readr(f)
  expect_identical(names(want), c("a...1", "a...2", "...3"))
  expect_csv_both(f, want)
})

test_that("read_csv_gpu() drops a UTF-8 byte order mark", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- withr::local_tempfile(fileext = ".csv")
  writeBin(c(as.raw(c(0xef, 0xbb, 0xbf)), charToRaw("a,b\n1,x\n")), f)
  want <- csv_readr(f)
  expect_identical(names(want), c("a", "b"))
  expect_csv_both(f, want)
})

# -----------------------------------------------------------------------------
# Declared types
# -----------------------------------------------------------------------------

test_that("read_csv_gpu(col_types =) declares types by R type name; the rest are guessed", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write(paste0(
    "i,d,c,l,dt,ts,g\n",
    "1,1,001,TRUE,2020-01-01,2020-01-01 10:00:00,7\n",
    "2,2.5,002,false,2020-02-29,2020-06-30 23:59:59,8\n",
    "NA,NA,NA,NA,NA,NA,NA\n"
  ))
  want <- csv_readr(f, col_types = readr::cols(
    i = readr::col_integer(), d = readr::col_double(), c = readr::col_character(),
    l = readr::col_logical(), dt = readr::col_date(), ts = readr::col_datetime(),
    g = readr::col_guess()
  ))
  expect_identical(want$c, c("001", "002", NA))
  expect_csv_both(f, want, col_types = c(i = "integer", d = "double", c = "character",
                                         l = "logical", dt = "Date", ts = "POSIXct"))
  # a list works as well as a character vector
  expect_csv_both(f, want, col_types = list(i = "integer", d = "double", c = "character",
                                            l = "logical", dt = "Date", ts = "POSIXct"))
})

test_that("read_csv_gpu() reads integers past 2^31 - 1 as readr does", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b\n2147483647,1\n2147483648,2\n-2147483649,3\n3000000000,4\n9007199254740993,5\n")
  # guessed: a double, as in readr (9007199254740993 rounds to the nearest double)
  expect_csv_both(f, csv_readr(f))
  # declared integer: a value outside R's integer range is NA, as in readr
  want_int <- csv_readr(f, col_types = readr::cols(a = readr::col_integer(), b = readr::col_integer()))
  expect_identical(want_int$a, c(2147483647L, NA, NA, NA, NA))
  expect_csv_both(f, want_int, col_types = c(a = "integer", b = "integer"))
})

test_that("read_csv_gpu(col_types = c(x = 'integer64')) keeps 64-bit integers exact", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  skip_if_not_installed("bit64")
  skip_if_not_installed("vroom")
  f <- csv_write("a,b\n9223372036854775807,x\n-9223372036854775807,y\n9007199254740993,z\nNA,w\n")
  want <- csv_readr(f, col_types = readr::cols(a = vroom::col_big_integer(), b = readr::col_character()))
  expect_s3_class(want$a, "integer64")
  expect_csv_both(f, want, col_types = c(a = "integer64"))
})

test_that("read_csv_gpu() reads a value that doesn't parse as its declared type as NA", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b,c,d\n1,1,TRUE,2020-01-01\nabc,x,maybe,not a date\n3,2.5,FALSE,2020-01-03\n")
  want <- csv_readr(f, col_types = readr::cols(a = readr::col_double(), b = readr::col_integer(),
                                                c = readr::col_logical(), d = readr::col_date()))
  got_cols <- c(a = "double", b = "integer", c = "logical", d = "Date")
  # readr warns about parsing problems; cuplyr may warn too, but the values must match
  eager <- suppressWarnings(collect(read_csv_gpu(f, col_types = got_cols, lazy = FALSE)))
  expect_csv_identical(eager, want, "eager")
  lazy <- suppressWarnings(collect(read_csv_gpu(f, col_types = got_cols, lazy = TRUE)))
  expect_csv_identical(lazy, want, "lazy")
})

test_that("read_csv_gpu() reads logical values as readr does", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # guessed: T/F/t/f/TRUE/... are logical, 1/0 are numbers
  f <- csv_write("a,b,c\nT,TRUE,1\nF,FALSE,0\nt,True,1\nf,false,0\n")
  want <- csv_readr(f)
  expect_type(want$c, "double")
  expect_csv_both(f, want)
  # declared logical: 1/0 are TRUE/FALSE too
  expect_csv_both(f, csv_readr(f, col_types = readr::cols(.default = readr::col_logical())),
                  col_types = c(a = "logical", b = "logical", c = "logical"))
})

test_that("read_csv_gpu() reads strings as character, never factor", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("g\na\nb\na\n")
  got <- collect(read_csv_gpu(f, lazy = FALSE))
  expect_type(got$g, "character")
  expect_csv_both(f, csv_readr(f))
})

# -----------------------------------------------------------------------------
# Column selection, lazy scans, plans
# -----------------------------------------------------------------------------

test_that("read_csv_gpu(columns =) reads only those columns, in the order given", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b,c,d\n1,x,2020-01-01,TRUE\n2,y,2020-01-02,FALSE\n")
  want <- csv_readr(f, col_select = c("d", "b"))
  expect_csv_both(f, want, columns = c("d", "b"))
  # declared types combine with the selection
  want_t <- csv_readr(f, col_select = c("a", "c"),
                      col_types = readr::cols(a = readr::col_integer(), .default = readr::col_guess()))
  expect_csv_both(f, want_t, columns = c("a", "c"), col_types = c(a = "integer"))
})

test_that("a lazy read_csv_gpu() is a scan that verbs build on, and explain() shows it", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a,b,c\n1,x,10\n2,y,20\n3,z,30\n")
  lazy <- read_csv_gpu(f, lazy = TRUE)
  expect_identical(names(lazy), c("a", "b", "c"))
  q <- lazy |> dplyr::filter(a > 1) |> dplyr::mutate(d = c * 2) |> dplyr::select(b, d)
  want <- csv_readr(f) |> dplyr::filter(a > 1) |> dplyr::mutate(d = c * 2) |> dplyr::select(b, d)
  expect_csv_identical(collect(q), want, "lazy pipeline")
  out <- paste(utils::capture.output(dplyr::explain(q)), collapse = "\n")
  expect_match(out, "csv scan", fixed = TRUE)
  expect_match(out, basename(f), fixed = TRUE)
  # a CSV reader can't filter: the filter stays a step of the plan
  expect_false(grepl("reader filter", out, fixed = TRUE))
})

test_that("column pruning from later verbs reaches the CSV reader", {
  skip_if_no_gpu()
  f <- csv_write("a,b,c,d\n1,x,10,TRUE\n2,y,20,FALSE\n")
  csv_last_read(reset = TRUE)
  got <- read_csv_gpu(f, lazy = TRUE) |> dplyr::select(c, a) |> collect()
  expect_identical(names(got), c("c", "a"))
  expect_setequal(csv_last_read()$columns, c("a", "c"))
  csv_last_read(reset = TRUE)
  read_csv_gpu(f, lazy = TRUE) |> dplyr::summarise(s = sum(c)) |> collect()
  expect_identical(csv_last_read()$columns, "c")
  # an eager read reads what it was asked
  csv_last_read(reset = TRUE)
  read_csv_gpu(f, columns = c("b", "d"), lazy = FALSE)
  expect_identical(csv_last_read()$columns, c("b", "d"))
})

test_that("a lazy CSV scan joins, groups and summarises like the readr table", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("k,v\na,1\nb,2\na,3\nc,NA\n")
  g <- csv_write("k,w\na,x\nb,y\n")
  got <- read_csv_gpu(f, lazy = TRUE) |>
    dplyr::left_join(read_csv_gpu(g, lazy = TRUE), by = "k") |>
    dplyr::group_by(k, w) |>
    dplyr::summarise(s = sum(v, na.rm = TRUE), n = dplyr::n(), .groups = "drop") |>
    dplyr::arrange(k) |>
    collect()
  want <- csv_readr(f) |>
    dplyr::left_join(csv_readr(g), by = "k") |>
    dplyr::group_by(k, w) |>
    dplyr::summarise(s = sum(v, na.rm = TRUE), n = dplyr::n(), .groups = "drop") |>
    dplyr::arrange(k)
  expect_csv_identical(got, want, "join/summarise")
})

test_that("printing a lazy CSV scan works and shows its columns", {
  skip_if_no_gpu()
  f <- csv_write("alpha,beta\n1,x\n2,y\n")
  lazy <- read_csv_gpu(f, lazy = TRUE)
  out <- paste(utils::capture.output(print(lazy)), collapse = "\n")
  expect_match(out, "alpha", fixed = TRUE)
  expect_match(out, "beta", fixed = TRUE)
  expect_no_error(utils::capture.output(dplyr::glimpse(lazy)))
  expect_identical(dim(lazy)[[2L]], 2L)
})

test_that("a CSV file changed after a lazy read_csv_gpu() is an error when the plan runs", {
  skip_if_no_gpu()
  f <- csv_write("a,b\n1,x\n2,y\n")
  lazy <- read_csv_gpu(f, lazy = TRUE)
  writeBin(charToRaw("a,z\n1,x\n2,y\n"), f)
  expect_error(collect(lazy), class = "cuplyr_error_csv_schema_changed")
})

# -----------------------------------------------------------------------------
# Malformed and blank-looking input: the session survives, rows don't depend on
# the columns read
# -----------------------------------------------------------------------------

# The GPU still works after a read (a CUDA fault would poison the context).
expect_gpu_alive <- function() {
  expect_identical(nrow(collect(tbl_gpu(data.frame(x = 1:3), lazy = FALSE))), 3L)
}

test_that("read_csv_gpu() reads a lone quote between spaces like readr, and the GPU keeps working", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  cases <- c(
    mid = "a,b\n1, \" \n2,x\n",
    mid_tab = "a,b,c\n1,\t\"\t,z\n2,x,y\n",
    ditto = "item,colour\nshirt,red\nsocks, \"\nhat,blue\n"
  )
  for (nm in names(cases)) {
    f <- csv_write(cases[[nm]])
    expect_csv_both(f, csv_readr(f))
    expect_gpu_alive()
    types <- stats::setNames(as.list(rep("character", ncol(csv_readr(f)))), names(csv_readr(f)))
    want_t <- csv_readr(f, col_types = readr::cols(.default = readr::col_character()))
    expect_csv_both(f, want_t, col_types = types)
    expect_gpu_alive()
  }
})

test_that("a file ending in an opening quote reads like readr or is a classed error, never a GPU fault", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  for (txt in c("a,b\n1,x\n2,\"", "a,b\n1,x\n2,\" ")) {
    f <- csv_write(txt)
    want <- csv_readr(f)
    for (lazy in c(FALSE, TRUE)) {
      res <- tryCatch(collect(read_csv_gpu(f, lazy = lazy)), cuplyr_error_csv_invalid = function(e) e)
      if (!inherits(res, "cuplyr_error_csv_invalid")) {
        expect_csv_identical(res, want, paste("lazy =", lazy))
      }
      expect_gpu_alive()
    }
  }
})

test_that("the rows of a CSV read don't depend on the columns read", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # a row whose first field is spaces and whose data is in a later column
  f <- csv_write("a,b,c,d\n1,2,3,4\n  ,,9,\n5,6,7,8\n")
  want <- csv_readr(f)
  expect_identical(nrow(want), 3L)
  expect_csv_both(f, want)
  expect_csv_both(f, csv_readr(f, col_select = c("a", "b")), columns = c("a", "b"))
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(nrow(collect(read_csv_gpu(f, lazy = lazy) |> dplyr::select(a, b))), 3L)
    expect_identical(collect(read_csv_gpu(f, lazy = lazy) |> dplyr::count())$n, 3L)
    expect_identical(collect(read_csv_gpu(f, lazy = lazy) |> dplyr::count(a))$n, c(1L, 1L, 1L))
    expect_identical(dim(read_csv_gpu(f, lazy = lazy)), c(3L, 4L))
    expect_identical(nrow(collect(read_csv_gpu(f, n_max = 2, lazy = lazy) |> dplyr::select(a))), 2L)
  }
  # a padded report row
  g <- csv_write("region,rep,product,units,sales\nNorth,ann,A,1,10\n     ,   ,B,2,   \nSouth,bo,C,3,30\n")
  want_g <- csv_readr(g)
  expect_csv_both(g, want_g)
  for (lazy in c(FALSE, TRUE)) {
    got <- read_csv_gpu(g, lazy = lazy) |> dplyr::count(region) |> dplyr::arrange(region) |> collect()
    expect_csv_identical(got, want_g |> dplyr::count(region) |> dplyr::arrange(region), paste("count, lazy =", lazy))
    expect_identical(nrow(read_csv_gpu(g, lazy = lazy)), nrow(want_g))
  }
})

test_that("a line of only delimiters and spaces or tabs reads like readr", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write("a\tb\tc\n1\t2\t3\n\t\t\n4\t5\t6\n")
  expect_csv_both(f, csv_readr_delim(f, delim = "\t"), delim = "\t")
  g <- csv_write("a,b\nx,1\n  ,\ny,2\n")
  expect_csv_both(g, csv_readr(g))
  expect_csv_both(g, csv_readr(g, na = character()), na = character())
})

test_that("read_csv_gpu(n_max =) stays fast past many blank-looking lines", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  f <- csv_write(paste0(paste(c("a,b", "1,x", rep("   ", 8000), paste0(2:10, ",y")), collapse = "\n"), "\n"))
  want <- csv_readr(f, n_max = 3)
  elapsed <- system.time(got <- collect(read_csv_gpu(f, n_max = 3, lazy = FALSE)))[["elapsed"]]
  expect_csv_identical(got, want, "n_max 3")
  expect_lt(elapsed, 1)
  lazy <- read_csv_gpu(f, col_types = c(a = "double", b = "character"), lazy = TRUE)
  expect_lt(system.time(utils::capture.output(print(lazy)))[["elapsed"]], 1)
})

test_that("quotes inside values written by write.csv() and write_csv() are kept", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  x <- data.frame(id = 1:5, txt = c('"Yes" ', ' "a" and "b"', '"He said "hi" to me" ', "plain",
                                     '"to be" or not "to be" '))
  f <- withr::local_tempfile(fileext = ".csv")
  utils::write.csv(x, f, row.names = FALSE)
  g <- withr::local_tempfile(fileext = ".csv")
  readr::write_csv(x, g)
  for (path in c(f, g)) {
    want <- csv_readr(path)
    expect_identical(want$txt, c('"Yes"', '"a" and "b"', '"He said "hi" to me"', "plain", '"to be" or not "to be"'))
    for (lazy in c(FALSE, TRUE)) {
      got <- collect(read_csv_gpu(path, lazy = lazy))
      # rows 2-5 as readr; row 1 (a value that starts and ends with a quote and
      # has a space inside the field's quotes) is a documented difference
      expect_identical(got$txt[2:5], want$txt[2:5])
      expect_identical(got$txt[[1L]], "Yes")
      expect_identical(got$id, want$id)
    }
  }
})

test_that("with na = character(), a field a short row doesn't have is an empty string, as in readr", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  types <- c(a = "character", b = "character", c = "character")
  for (eol in c("\n", "\r\n")) {
    f <- csv_write(paste0("a,b,c", eol, "x,y,z", eol, "w", eol))
    want <- csv_readr(f, na = character(), col_types = readr::cols(.default = readr::col_character()))
    expect_identical(want$b, c("y", ""))
    expect_csv_both(f, want, na = character(), col_types = types)
    # with the default na the missing fields are NA
    expect_csv_both(f, csv_readr(f, col_types = readr::cols(.default = readr::col_character())),
                    col_types = types)
  }
})

test_that("n_max doesn't bring back a short last line without a line end", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  types <- c(a = "character", b = "character")
  for (txt in c("a,b\n1,x\n\n2,y\n3", "a,b\n1,x\n   \n2,y\n3", "a,b\r\n1,x\r\n\r\n2,y\r\n3")) {
    f <- csv_write(txt)
    for (n in c(2, 3, 4, Inf)) {
      want <- csv_readr(f, n_max = n, col_types = readr::cols(.default = readr::col_character()))
      expect_csv_both(f, want, n_max = n, col_types = types)
      expect_identical(collect(read_csv_gpu(f, n_max = n, col_types = types, lazy = TRUE) |> dplyr::count())$n,
                       nrow(want))
    }
  }
  g <- csv_write("a,b\n1,2\n\n3,4\nx")
  expect_csv_both(g, csv_readr(g, n_max = 3), n_max = 3)
})

# -----------------------------------------------------------------------------
# Errors
# -----------------------------------------------------------------------------

test_that("read_csv_gpu() raises classed errors for bad input", {
  skip_if_no_gpu()
  f <- csv_write("a,b\n1,x\n")
  missing <- file.path(tempdir(), "cuplyr-226-no-such-file.csv")
  expect_error(read_csv_gpu(missing), class = "cuplyr_error_csv_not_found")
  expect_error(read_csv_gpu(missing, lazy = TRUE), class = "cuplyr_error_csv_not_found")
  expect_error(read_csv_gpu(1), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(c(f, f)), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, columns = "zz"), class = "cuplyr_error_csv_unknown_column")
  expect_error(read_csv_gpu(f, col_types = c(zz = "integer")), class = "cuplyr_error_csv_unknown_column")
  expect_error(read_csv_gpu(f, col_types = c(a = "complex")), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, col_types = c("integer", "character")), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, delim = ",,"), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, decimal_mark = ".."), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, skip = -1), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, n_max = -1), class = "cuplyr_error_csv")
})
