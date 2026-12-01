# read_csv_gpu() beyond the readr comparison of test-parity-226-read-csv.R: the
# conditions it raises, what it reads and when, previews, and the scan record.

csv_file <- function(txt, env = parent.frame()) {
  f <- withr::local_tempfile(fileext = ".csv", .local_envir = env)
  writeBin(charToRaw(enc2utf8(txt)), f)
  f
}

test_that("a value that is not of its column's type warns with its class and counts", {
  skip_if_no_gpu()
  f <- csv_file("a,b,c\n1,x,2020-01-01\nabc,y,not a date\n3,z,2020-01-03\n4,w,\n")
  expect_warning(
    got <- collect(read_csv_gpu(f, col_types = c(a = "double", c = "Date"), lazy = FALSE)),
    class = "cuplyr_warning_csv_parse"
  )
  expect_identical(got$a, c(1, NA, 3, 4))
  w <- tryCatch(read_csv_gpu(f, col_types = c(a = "double", c = "Date"), lazy = FALSE),
                warning = function(w) w)
  expect_identical(w$columns, c("a", "c"))
  # (the empty last field of `c` is a missing value, not a failure)
  expect_match(conditionMessage(w), "`a` (1)", fixed = TRUE)
  expect_match(conditionMessage(w), "`c` (1)", fixed = TRUE)
  # a file with nothing wrong in it warns about nothing
  g <- csv_file("a,b\n1,x\n,y\nNA,z\n")
  expect_no_warning(read_csv_gpu(g, lazy = FALSE))
})

test_that("an integer past R's range warns and says so", {
  skip_if_no_gpu()
  f <- csv_file("a\n1\n2147483648\n-2147483648\n")
  w <- tryCatch(read_csv_gpu(f, col_types = c(a = "integer"), lazy = FALSE), warning = function(w) w)
  expect_s3_class(w, "cuplyr_warning_csv_parse")
  expect_match(conditionMessage(w), "integer", fixed = TRUE)
  got <- suppressWarnings(collect(read_csv_gpu(f, col_types = c(a = "integer"), lazy = FALSE)))
  expect_identical(got$a, c(1L, NA, NA))
})

test_that("when every column is declared only the header is read at call time", {
  skip_if_no_gpu()
  f <- csv_file("a,b\n1,x\n2,y\n")
  testthat::local_mocked_bindings(csv_guess_columns = function(...) stop("the file was parsed"))
  lazy <- read_csv_gpu(f, col_types = c(a = "integer", b = "character"), lazy = TRUE)
  expect_identical(names(lazy), c("a", "b"))
  # a column that `columns =` leaves out is never guessed either
  expect_no_error(read_csv_gpu(f, columns = "a", col_types = c(a = "double"), lazy = TRUE))
  expect_error(read_csv_gpu(f, lazy = TRUE), "the file was parsed")
})

test_that("a lazy scan reads when the plan runs, and again each time", {
  skip_if_no_gpu()
  f <- csv_file("a,b\n1,x\n2,y\n")
  lazy <- read_csv_gpu(f, lazy = TRUE)
  csv_last_read(reset = TRUE)
  expect_null(csv_last_read())
  expect_identical(nrow(collect(lazy)), 2L)
  expect_identical(csv_last_read()$rows_read, 2L)
  # the data changed, the columns did not: the new data is read, with the old types
  writeBin(charToRaw("a,b\n10,p\n20,q\n30,r\n"), f)
  got <- collect(lazy)
  expect_identical(got$a, c(10, 20, 30))
  expect_identical(csv_last_read()$rows_read, 3L)
})

test_that("an eager read is a table on the GPU and a lazy one is a scan", {
  skip_if_no_gpu()
  f <- csv_file("a,b\n1,x\n2,y\n")
  eager <- read_csv_gpu(f, lazy = FALSE)
  expect_false(is.null(eager$ptr))
  expect_identical(dim(eager), c(2L, 2L))
  lazy <- read_csv_gpu(f, lazy = TRUE)
  expect_null(lazy$ptr)
  expect_identical(lazy$lazy_ops$scan$format, "csv")
  expect_identical(lazy$lazy_ops$scan$predicates, list())
  expect_identical(dim(lazy), c(2L, 2L))
  expect_identical(nrow(lazy), 2L)
})

test_that("a filter on a CSV scan is never given to the reader", {
  skip_if_no_gpu()
  f <- csv_file("a,b\n1,x\n2,y\n3,z\n")
  q <- read_csv_gpu(f, lazy = TRUE) |> dplyr::filter(a > 1)
  plan <- optimize_with_barriers(q$lazy_ops)
  node <- plan
  while (!identical(node$type, "source")) node <- node$input
  expect_identical(node$scan$predicates, list())
  expect_identical(dplyr::collect(q)$a, c(2, 3))
  out <- paste(utils::capture.output(dplyr::explain(q)), collapse = "\n")
  expect_match(out, "csv scan:", fixed = TRUE)
  expect_match(out, "filter(a > 1)", fixed = TRUE)
})

test_that("explain() shows the columns a CSV scan reads", {
  skip_if_no_gpu()
  f <- csv_file("a,b,c\n1,x,2\n")
  out <- paste(utils::capture.output(
    dplyr::explain(read_csv_gpu(f, lazy = TRUE) |> dplyr::select(a, c))), collapse = "\n")
  expect_match(out, "columns read: 2 of 3 (a, c)", fixed = TRUE)
})

test_that("a preview of a lazy CSV scan reads the first rows and does not know the row count", {
  skip_if_no_gpu()
  f <- csv_file(paste0("a,b\n", paste0(seq_len(30), ",x", collapse = "\n"), "\n"))
  lazy <- read_csv_gpu(f, lazy = TRUE)
  out <- paste(utils::capture.output(print(lazy)), collapse = "\n")
  expect_match(out, "??", fixed = TRUE)
  expect_match(out, "A tbl_gpu [lazy]", fixed = TRUE)
  expect_match(out, "10", fixed = TRUE)
  expect_false(grepl("11, 12", out, fixed = TRUE))
  g <- paste(utils::capture.output(dplyr::glimpse(lazy)), collapse = "\n")
  expect_match(g, "Rows: ??", fixed = TRUE)
  # a select/rename of the scan is previewed too
  sel <- paste(utils::capture.output(print(dplyr::rename(lazy, z = a))), collapse = "\n")
  expect_match(sel, "z", fixed = TRUE)
  # any other plan, or a file too big to preview, prints its schema and reads nothing
  csv_last_read(reset = TRUE)
  other <- paste(utils::capture.output(print(dplyr::mutate(lazy, c = a + 1))), collapse = "\n")
  expect_match(other, "not materialized", fixed = TRUE)
  testthat::local_mocked_bindings(csv_preview_ok = function(scan) FALSE)
  big <- paste(utils::capture.output(print(lazy)), collapse = "\n")
  expect_match(big, "not materialized", fixed = TRUE)
  expect_null(csv_last_read())
})

test_that("a directory and a missing file are errors that name the path", {
  skip_if_no_gpu()
  d <- withr::local_tempdir()
  expect_error(read_csv_gpu(d), class = "cuplyr_error_csv_invalid")
  f <- csv_file("a\n1\n")
  lazy <- read_csv_gpu(f, lazy = TRUE)
  unlink(f)
  err <- tryCatch(collect(lazy), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_csv_not_found")
  expect_match(conditionMessage(err), basename(f), fixed = TRUE)
})

test_that("a file with no columns is an error", {
  skip_if_no_gpu()
  expect_error(read_csv_gpu(csv_file("")), class = "cuplyr_error_csv_invalid")
  expect_error(read_csv_gpu(csv_file("a,b\n"), skip = 3), class = "cuplyr_error_csv_invalid")
  expect_error(read_csv_gpu(csv_file("a,b\n1,2\n"), col_names = c("x", "y", "z")), class = "cuplyr_error_csv")
})

test_that("quote = '' reads quote characters as text", {
  skip_if_no_gpu()
  f <- csv_file("a,b\n\"x\",1\n")
  got <- collect(read_csv_gpu(f, quote = "", lazy = FALSE))
  expect_identical(got$a, "\"x\"")
})

test_that("a double column with a comma decimal mark reads like readr's locale", {
  skip_if_no_gpu()
  f <- csv_file("a;b\n1,5;2\n-0,25;3\n")
  got <- collect(read_csv_gpu(f, delim = ";", decimal_mark = ",", lazy = FALSE))
  expect_identical(got$a, c(1.5, -0.25))
  expect_error(read_csv_gpu(f, delim = ",", decimal_mark = ",", lazy = FALSE), class = "cuplyr_error_csv")
})

test_that("integer64 columns come back exact", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  f <- csv_file("a\n9223372036854775807\n-9223372036854775808\n9007199254740993\n")
  got <- suppressWarnings(collect(read_csv_gpu(f, col_types = c(a = "integer64"), lazy = FALSE)))
  expect_s3_class(got$a, "integer64")
  expect_identical(as.character(got$a), c("9223372036854775807", NA, "9007199254740993"))
})

test_that("strings keep their bytes: non-ASCII text, long text and empty strings", {
  skip_if_no_gpu()
  long <- strrep("abc", 1000)
  f <- csv_file(paste0("s,n\nété,1\n中文,2\n", long, ",3\n\"\",4\n"))
  got <- collect(read_csv_gpu(f, col_types = c(s = "character"), lazy = FALSE))
  expect_identical(got$s, c("été", "中文", long, NA))
  h <- csv_file("s,n\n\"\",1\n")
  expect_identical(collect(read_csv_gpu(h, na = character(), col_types = c(s = "character")))$s, "")
})

test_that("a lazy table joined with itself reads the file once per use", {
  skip_if_no_gpu()
  f <- csv_file("k,v\na,1\nb,2\n")
  x <- read_csv_gpu(f, lazy = TRUE)
  got <- x |> dplyr::inner_join(x, by = "k", suffix = c("", "2")) |> dplyr::arrange(k) |> collect()
  expect_identical(got$v2, c(1, 2))
})

test_that("read_csv_gpu() checks its arguments", {
  skip_if_no_gpu()
  f <- csv_file("a,b\n1,x\n")
  expect_error(read_csv_gpu(f, columns = character()), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, columns = c("a", "a")), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, col_names = NA), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, na = NA_character_), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, quote = "ab"), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, guess_max = -1), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, skip = 1.5), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, col_types = list(a = 1)), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, col_types = c(a = "integer", a = "double")), class = "cuplyr_error_csv")
  expect_error(read_csv_gpu(f, delim = ""), class = "cuplyr_error_csv")
  # the message names the argument
  expect_error(read_csv_gpu(f, skip = -1), "`skip`", class = "cuplyr_error_csv")
})
