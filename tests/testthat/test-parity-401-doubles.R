# #401: doubles in a CSV file. Most rows take a fast path (libcudf's to_floats(), exact for
# at most 18 digits and a decimal exponent of -28 to 28), the others the exact arithmetic of
# readr's parser. Both must give readr's bits, and so must the border between them. Every
# test here but the last two passes on the code before #401 too: they guard values that
# must not change.

p401d_read <- function(txt, decimal = ".") {
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("x;k", paste0(txt, ";1")), f)
  got <- suppressWarnings(collect(read_csv_gpu(f, delim = ";", decimal_mark = decimal,
                                               col_types = c(x = "double", k = "integer"), lazy = FALSE)))$x
  loc <- readr::locale(decimal_mark = decimal, grouping_mark = if (decimal == ",") "." else ",")
  want <- suppressWarnings(readr::read_delim(f, delim = ";", col_types = "di", locale = loc,
                                             lazy = FALSE, progress = FALSE))$x
  list(got = got, want = want)
}

expect_doubles_like_readr <- function(txt, decimal = ".") {
  r <- p401d_read(txt, decimal)
  same <- mapply(identical, r$got, r$want, MoreArgs = list(num.eq = FALSE))  # (0 is not -0)
  expect_equal(txt[!same], character())
}

p401d_slices <- function(rows, env = parent.frame()) {
  old <- csv_slice_rows(rows)
  withr::defer(csv_slice_rows(old), envir = env)
}

test_that("libcudf's powers of ten are readr's where the fast path relies on them", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # A new libcudf or CUDA may compute exp10() another way: then the fast path's limits
  # (a decimal exponent of -28 to 28) are wrong, and this fails.
  k <- 0:40
  expect_doubles_like_readr(c(paste0("1e", k), paste0("1e-", k), paste0("7.25e", k), paste0("-7.25e-", k),
                              paste0("999999999999999999e", k), paste0("999999999999999999e-", k),
                              paste0("123456789012345678e", k), paste0("0.123456789012345678e-", k)))
})

test_that("the rows on both sides of the fast path's limits have readr's bits", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # 18 digits and 19, a decimal exponent of 28 and 29 (written exponent less the digits
  # after the point), both signs
  d18 <- "123456789012345678"
  d19 <- "1234567890123456789"
  txt <- c(d18, d19, paste0("-", d19), "9999999999999999999", "0.1234567890123456789", "12345678901234567.89",
           paste0(d18, "e", c(10, 11, -28, -29, -46, -47)), paste0("1.5e", c(27:30, -27:-30)),
           paste0("15e", c(27:29, -27:-29)), paste0("0.0015e", c(30:32, -26:-24)),
           "1e28", "1e29", "1e-28", "1e-29", "2.5E+28", "2.5E+29", "-2.5e-0028", "-2.5e-0029",
           "000000000000000000000001.5", "1.500000000000000000000", "0.000000000000000001", "1e0000000000000000001")
  expect_doubles_like_readr(txt)
  expect_doubles_like_readr(chartr(".", ",", txt), decimal = ",")
})

test_that("a long written exponent, zero-padded or not, has readr's value on every path", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # the letter, its case and the mantissa decide the path a row takes: each exponent is
  # written after a mantissa that fits the fast path and after one that does not
  z <- function(k) strrep("0", k)
  exps <- c(paste0("-", z(17), "5"), paste0("+", z(17), "5"), paste0(z(18), "5"), paste0("-", z(20), "40"),
            paste0("-", z(17), "5"), paste0("-", z(16), "5"), "-5", paste0(z(30), "300"), paste0("-", z(30), "300"),
            paste0("+", z(25), "28"), paste0("-", z(25), "29"), "000000000000000000", paste0("-", z(40)))
  mant <- c("1", "1.5", "-7.25", "123456789012345678901", "0.00000000000000000001234")
  txt <- c(outer(mant, paste0(rep(c("e", "E", "d", "D", "s", "f", "l"), each = length(exps)), exps), paste0))
  expect_doubles_like_readr(txt)
  expect_doubles_like_readr(chartr(".", ",", txt), decimal = ",")
})

test_that("doubles of any length and shape have readr's bits", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  withr::local_seed(1)
  n <- 3000
  digits <- function(m) vapply(m, function(k) paste(sample(0:9, k, TRUE), collapse = ""), "")
  num <- paste0(sample(c("", "-", "+"), n, TRUE), digits(sample(1:21, n, TRUE)), sample(c("", "."), n, TRUE))
  point <- endsWith(num, ".")
  num[point] <- paste0(num[point], digits(sample(0:20, sum(point), TRUE)))
  sci <- sample.int(n, n / 2)
  num[sci] <- paste0(num[sci], sample(c("e", "E", "e-", "e+", "s", "D-"), n / 2, TRUE), sample(0:320, n / 2, TRUE))
  zeros <- c("0", "-0", "0.00", "0e+00", "-0.0E5", ".0", "0.0000000000000000000", "0e999", "1e-999")
  small <- c("0.000626453810742332", "6.26453810742332e-04", "-6.26453810742332E-04", "0.00000000000000001",
             "0.000000000000000001", "0.000000000000000000012345")
  other <- c("Inf", "-inf", "+INF", "NaN", "nan", "Infinity", "-infinity", "NA", "", ".", "-.", "e5", ".e5", "-", "1e",
             "1e+", "1e5.5", "1e5e5", "1x", "1.2.3", "1,5", "1.5,2", "1e400", "-1e308", "9e99", "TRUE", "1e-400")
  all <- c(num, zeros, small, other)
  expect_doubles_like_readr(all)
  expect_doubles_like_readr(chartr(".,", ",.", all), decimal = ",")
  expect_doubles_like_readr(other, decimal = ",")
  # a column of one kind only: no row, or every row, takes the slow path
  expect_doubles_like_readr(c("1.5", "2.25"))
  expect_doubles_like_readr(rep("0.12345678901234567890", 3))
  expect_doubles_like_readr(c("NA", "NA"))
})

test_that("the NAs and the warning of a double column stay as they are", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  txt <- c("1.5", "NA", "oops", "1e400", "12345678901234567890123", "1.2.3", "-0", " 2.5 ", "\t-3")
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("x", txt), f)
  w <- expect_warning(got <- collect(read_csv_gpu(f, col_types = c(x = "double"), lazy = FALSE))$x,
                      class = "cuplyr_warning_csv_parse")
  expect_match(conditionMessage(w), "`x` (2)", fixed = TRUE)
  expect_identical(is.na(got), c(FALSE, TRUE, TRUE, FALSE, FALSE, TRUE, FALSE, FALSE, FALSE))
  # (spaces and tabs around a field are trimmed, which readr's read_delim() does not do)
  expect_identical(got[8:9], c(2.5, -3))
  expect_doubles_like_readr(txt[1:7])
  expect_identical(1 / got[[7]], -Inf)
})

test_that("a double column converted in slices joins up, whichever path each slice takes", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  expect_identical(csv_slice_rows(), 2^20)
  p401d_slices(16)
  withr::local_seed(2)
  fast <- sprintf("%.4f", runif(200, -1e4, 1e4))
  slow <- paste0(sprintf("%.17g", runif(200)), "123")  # 20 digits and more
  # slices of fast rows only, of slow rows only, of NAs only, and mixed ones
  txt <- c(fast[1:16], slow[1:16], rep("NA", 16), fast[17:30], slow[17:20], "1e29", fast[31:40],
           rep(c(fast[41:100], slow[21:80]), length.out = 150), "0.5")
  expect_doubles_like_readr(txt)
  # a text that is no number, in a later slice, is counted once
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("x", replace(txt, c(40, 170), c("oops", "1.5x"))), f)
  w <- expect_warning(read_csv_gpu(f, col_types = c(x = "double"), lazy = FALSE),
                      class = "cuplyr_warning_csv_parse")
  expect_match(conditionMessage(w), "`x` (2)", fixed = TRUE)
})

test_that("a written exponent of 19 or more digits reads like any other large exponent", {
  skip_if_no_gpu()
  # The one value that changes with #401: before it the exponent overflowed and
  # 55e17591458947326880999 read as 55. readr is not asked: its exponent is a 32-bit int,
  # undefined past 2^31 (listed under "Differences from readr" in ?read_csv_gpu).
  txt <- c("55e17591458947326880999", "55e1759145894732688", "-55e17591458947326880999",
           "-55e1759145894732688", "55e-17591458947326880999", "55e-1759145894732688")
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("x;k", paste0(txt, ";1")), f)
  got <- collect(read_csv_gpu(f, delim = ";", col_types = c(x = "double", k = "integer"), lazy = FALSE))$x
  expect_identical(got[c(1, 3, 5)], got[c(2, 4, 6)])
  expect_identical(got[1:4], c(Inf, Inf, -Inf, -Inf))
})
