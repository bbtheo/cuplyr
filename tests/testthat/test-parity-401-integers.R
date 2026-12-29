# #401: integer and integer64 columns of read_csv_gpu() get a fast path for ordinary
# integers. The values, the NAs and the count of values too large for the type must stay
# what they were before #401: the expected values below are what that code read (where
# readr differs, the difference is older than #401 and listed in ?read_csv_gpu or kept on
# purpose). These pass on the code before #401 too, except the one that sets the slices.

p401i_texts <- c(
  "5", "+5", "-5", "007", "-007", "+0", "-0", "0", " 12 ", "1e3", "1.0", "1.5", "2147483647", "-2147483647",
  "2147483648", "-2147483648", "9223372036854775807", "-9223372036854775807", "-9223372036854775808",
  "9223372036854775808", "99999999999999999999", "", "NA", "1,000", "0x10", "abc", "12a", "--5", "+-5", "+", "-",
  "00000000000000000000001", "1 2", "\t7"
)

p401i_read <- function(txt, type, quoted = FALSE) {
  f <- withr::local_tempfile(fileext = ".csv")
  q <- if (quoted) "\"" else ""
  writeLines(c("x;k", paste0(q, txt, q, ";1")), f)
  msg <- character()
  got <- withCallingHandlers(
    collect(read_csv_gpu(f, delim = ";", col_types = c(x = type, k = "integer"), lazy = FALSE))$x,
    cuplyr_warning_csv_parse = function(w) {
      msg <<- c(msg, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  list(got = got, msg = msg)
}

test_that("an integer column reads every kind of text as before", {
  skip_if_no_gpu()
  want <- c(5L, NA, -5L, 7L, -7L, NA, 0L, 0L, 12L, NA, NA, NA, 2147483647L, -2147483647L,
            NA, NA, NA, NA, NA, NA, NA, NA, NA, NA, NA, NA, NA, NA, NA, NA, 0L, 1L, NA, 7L)
  for (quoted in c(FALSE, TRUE)) {
    r <- p401i_read(p401i_texts, "integer", quoted)
    expect_identical(r$got, want, info = quoted)
    expect_length(r$msg, 1L)
    expect_match(r$msg, "`x` (20)", fixed = TRUE)
    expect_match(r$msg, "Integers past what the type holds", fixed = TRUE)
  }
  # without a value too large there is no such line
  r <- p401i_read(c("1", "x", "-2147483647"), "integer")
  expect_identical(r$got, c(1L, NA, -2147483647L))
  expect_match(r$msg, "`x` (1)", fixed = TRUE)
  expect_no_match(r$msg, "Integers past", fixed = TRUE)
  # a column of ordinary integers only: no warning at all
  expect_identical(p401i_read(c("1", "-2", "NA", "30"), "integer")$msg, character())
})

test_that("an integer64 column reads every kind of text as before", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  want <- c("5", NA, "-5", "7", "-7", NA, "0", "0", "12", NA, NA, NA, "2147483647", "-2147483647",
            "2147483648", "-2147483648", "9223372036854775807", "-9223372036854775807", NA, NA, NA, NA, NA,
            NA, NA, NA, NA, NA, NA, NA, NA, "1", NA, "7")
  for (quoted in c(FALSE, TRUE)) {
    r <- p401i_read(p401i_texts, "integer64", quoted)
    expect_s3_class(r$got, "integer64")
    expect_identical(as.character(r$got), want, info = quoted)
    expect_length(r$msg, 1L)
    expect_match(r$msg, "`x` (17)", fixed = TRUE)
    expect_match(r$msg, "Integers past what the type holds", fixed = TRUE)
  }
})

test_that("random integers read as readr reads them, in both types", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  skip_if_not_installed("bit64")
  withr::local_seed(4)
  n <- 4000
  digits <- function(m) vapply(m, function(k) paste(sample(0:9, k, TRUE), collapse = ""), "")
  small <- paste0(sample(c("", "-"), n, TRUE), digits(sample(1:9, n, TRUE)))
  big <- paste0(sample(c("", "-"), n, TRUE), digits(sample(1:18, n, TRUE)))
  lead <- paste0(sample(c("", "-"), 200, TRUE), "000", digits(sample(1:6, 200, TRUE)))
  edge <- c("2147483647", "-2147483647", "9223372036854775807", "-9223372036854775807", "0", "-0", "NA")
  for (type in c("integer", "integer64")) {
    txt <- c(if (type == "integer") small else big, lead, edge)
    f <- withr::local_tempfile(fileext = ".csv")
    writeLines(c("x", txt), f)
    got <- suppressWarnings(collect(read_csv_gpu(f, col_types = c(x = type), lazy = FALSE)))$x
    want <- suppressWarnings(readr::read_csv(f, col_types = if (type == "integer") "i" else "I",
                                             progress = FALSE, lazy = FALSE))$x
    expect_identical(as.character(got), as.character(want), info = type)
  }
})

test_that("an integer column converted in slices joins up, and counts its bad and too large values once", {
  skip_if_no_gpu()
  old <- csv_slice_rows(16)
  withr::defer(csv_slice_rows(old))
  withr::local_seed(5)
  ok <- as.character(sample.int(1e6, 100) - 5e5L)
  # slices of ordinary integers only, of NAs only, and slices with a bad or too large value
  txt <- c(ok[1:16], rep("NA", 16), ok[17:30], "2147483648", ok[31:40], "x1", ok[41:60], "-99999999999", ok[61:100])
  for (type in c("integer", "integer64")) {
    r <- p401i_read(txt, type)
    want <- suppressWarnings(as.integer(txt))
    if (type == "integer64") {
      expect_identical(as.character(r$got), ifelse(txt %in% c("NA", "x1"), NA, txt), info = type)
      expect_match(r$msg, "`x` (1)", fixed = TRUE)
      expect_no_match(r$msg, "Integers past", fixed = TRUE)
    } else {
      expect_identical(r$got, want, info = type)
      expect_match(r$msg, "`x` (3)", fixed = TRUE)
      expect_match(r$msg, "Integers past what the type holds", fixed = TRUE)
    }
  }
})
