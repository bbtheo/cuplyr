# #401: how read_csv_gpu() reads a file. An eager read that guesses types parses the file
# once and converts the text of that parse; a lazy table keeps the two parses (the guess at
# the call, the read when the plan runs). A file of up to 4 MB is looked at on the host first,
# which can save the trimming on the GPU. None of this may change a value, a type, a warning or
# an error. The parse counts and the test hooks are new with #401; the rest passes before it.

p401r_counting <- function(env = parent.frame()) {
  n <- new.env()
  n$sample <- 0L
  n$read <- 0L
  sample <- gpu_csv_sample
  read <- gpu_csv_read
  testthat::local_mocked_bindings(
    gpu_csv_sample = function(...) {
      n$sample <- n$sample + 1L
      sample(...)
    },
    gpu_csv_read = function(...) {
      n$read <- n$read + 1L
      read(...)
    },
    .env = env
  )
  n
}

test_that("an eager read that guesses types parses the file once", {
  skip_if_no_gpu()
  f <- csv_file("a,b,c\n1,x,5\nNA,y,abc\n3,\"z,z\",7\n4,w,\n")
  lazy <- function(...) collect(read_csv_gpu(f, ..., lazy = TRUE))
  want <- list(lazy(), lazy(columns = c("b", "a")), suppressWarnings(lazy(col_types = c(c = "double"))),
               lazy(n_max = 2), lazy(n_max = 0), lazy(col_names = FALSE), lazy(skip = 2, col_names = FALSE))
  testthat::local_mocked_bindings(gpu_csv_read = function(...) stop("the file was parsed again"))
  eager <- function(...) collect(read_csv_gpu(f, ..., lazy = FALSE))
  expect_identical(eager(), want[[1L]])
  expect_identical(eager(columns = c("b", "a")), want[[2L]])
  # the declared column is parsed with the guessed ones, and its bad value still warns
  expect_warning(got <- eager(col_types = c(c = "double")), class = "cuplyr_warning_csv_parse")
  expect_identical(got, want[[3L]])
  expect_identical(eager(n_max = 2), want[[4L]])
  expect_identical(eager(n_max = 0), want[[5L]])
  expect_identical(eager(col_names = FALSE), want[[6L]])
  expect_identical(eager(skip = 2, col_names = FALSE), want[[7L]])
})

test_that("a lazy table keeps its two parses, and a declared eager read has one", {
  skip_if_no_gpu()
  f <- csv_file("a,b\n1,x\n2,y\n")
  n <- p401r_counting()
  g <- read_csv_gpu(f, lazy = TRUE)
  expect_identical(c(n$sample, n$read), c(1L, 0L))
  collect(g)
  collect(g)
  expect_identical(c(n$sample, n$read), c(1L, 2L))
  n$sample <- 0L
  n$read <- 0L
  read_csv_gpu(f, col_types = c(a = "integer", b = "character"), lazy = FALSE)
  expect_identical(c(n$sample, n$read), c(0L, 1L))
  n$read <- 0L
  read_csv_gpu(f, lazy = FALSE)
  expect_identical(c(n$sample, n$read), c(1L, 0L))
})

test_that("an out-of-memory error in the conversion is retried from the parse and gives the same table", {
  skip_if_no_gpu()
  withr::defer(gpu_oom_inject(0L))
  f <- csv_file("a,b,c,d\n1,x,2020-01-01T07:08:09Z,1.5\n2,y,2020-01-02,oops\n3,z,NA,2.25\n")
  # (`d` is declared: guessed, its bad value would make it a text column; the others are guessed)
  want <- suppressWarnings(collect(read_csv_gpu(f, col_types = c(d = "double"), lazy = TRUE)))
  convert <- gpu_csv_convert
  calls <- 0L
  testthat::local_mocked_bindings(gpu_csv_convert = function(...) {
    calls <<- calls + 1L
    if (calls == 1L) gpu_oom_inject(1L)
    convert(...)
  })
  n <- p401r_counting()
  w <- 0L
  got <- withCallingHandlers(collect(read_csv_gpu(f, col_types = c(d = "double"), lazy = FALSE)), cuplyr_warning_csv_parse = function(c) {
    w <<- w + 1L
    invokeRestart("muffleWarning")
  })
  expect_identical(gpu_oom_inject_remaining(), 0L)
  expect_identical(calls, 2L)
  expect_identical(n$sample, 2L)
  expect_identical(got, want)
  # the bad double warns once, not once per attempt
  expect_identical(w, 1L)
})

test_that("a file reads the same whether or not it is small enough to be looked at on the host", {
  skip_if_no_gpu()
  # up to 4 MB the bytes are looked at in host memory, which can save the trimming on the
  # GPU: the same rows are read alone, in front of 4.5 MB of others, and with the limit at 0
  expect_identical(csv_small_file_bytes(), 4 * 2^20)
  read <- function(rows, na = c("", "NA"), types = c(a = "character", b = "character", c = "logical")) {
    f <- csv_file(paste0(paste(c("a,b,c", rows), collapse = "\n"), "\n"))
    as.data.frame(collect(suppressWarnings(read_csv_gpu(f, col_types = types, na = na, lazy = FALSE),
                                           classes = "cuplyr_warning_csv_parse")))
  }
  read_off <- function(...) {
    old <- csv_small_file_bytes(0)
    on.exit(csv_small_file_bytes(old))
    read(...)
  }
  plain <- c("x,two words,TRUE", "NA,,0", "\"say \"\"hi\"\"\",\"p,q\",no", "short", ",,", "\"\",y,T")
  padded <- c(" x ,\" y \",TRUE", "q, \"z\" ,F ", "NA, NA ,1", "\ttab\t,\" \", f", "  ", " \" ,5\" pipe,T",
              "\"\"\"Yes\"\" \",v,F", "a\t,b ,  T")
  filler <- rep("plain,filler text,TRUE", 4.5e6 / 23)
  for (rows in list(plain, padded)) {
    for (na in list(c("", "NA"), character(), c("x", "y", "T"))) {
      small <- read(rows, na)
      big <- read(c(rows, filler), na)
      expect_identical(big[seq_len(nrow(small)), ], small)
      expect_identical(nrow(big), nrow(small) + length(filler))
      expect_identical(read_off(rows, na), small)
    }
  }
  # guessed types too
  rows <- c(" 1 ,\" 2020-01-01 \", T", "2.5,2020-01-02,F ", "NA, NA ,")
  guessed <- function(r) as.data.frame(collect(read_csv_gpu(csv_file(paste0(paste(c("a,b,c", r), collapse = "\n"), "\n")),
                                                            lazy = FALSE)))
  small <- guessed(rows)
  old <- csv_small_file_bytes(0)
  withr::defer(csv_small_file_bytes(old))
  expect_identical(guessed(rows), small)
  expect_identical(vapply(small, function(x) class(x)[[1]], ""), c(a = "numeric", b = "Date", c = "logical"))
})

test_that("csv_is_datetime() checks the time and the offset where they are, for every text of a column", {
  x <- c("2020-01-01T10:20:30Z", "2020-01-01 10", "2020-01-01T10+02:00", "2020-01-01T10:20+02:00", "2020-01-01+02:00",
         "2020-01-01T10:20:60.5", "2020-02-30T10:00", "2020-01-01T24:00", "2020-01-01T10:60", "2020-01-01T10:20:61",
         "2020-01-01T", "2020/01/01", "x")
  want <- c(TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, FALSE)
  expect_identical(csv_is_datetime(x), want)
  expect_identical(vapply(x, csv_is_datetime, NA, USE.NAMES = FALSE), want)
  expect_identical(csv_is_datetime(character()), logical())
  # a column is of a type when every value is, not only the first
  expect_identical(csv_guess_type(c("2020-01-01T10:00", "2020-01-01T25:00")), "character")
  expect_identical(csv_guess_type(c("2020-01-01", "2020-01-01T10:00")), "POSIXct")
  expect_identical(csv_guess_type(c("2020-01-01T10:00", "2020-01-01")), "POSIXct")
  expect_identical(csv_guess_type(c("1", "x")), "character")
  expect_identical(csv_guess_type(c("x", "1")), "character")
  expect_identical(csv_guess_type(c("1", "01")), "character")
  expect_identical(csv_guess_type(c("1", "inf", "NaN")), "double")
  expect_identical(csv_guess_type(c("T", "x")), "character")
})

test_that("an eager guessed read of a file with many rows gives the lazy table's values and warnings", {
  skip_if_no_gpu()
  # past the 2^20 rows converted at a time, with types guessed from a sample
  n <- 2^20 + 37
  withr::local_seed(6)
  d <- data.frame(i = seq_len(n), x = round(runif(n, -1e3, 1e3), 3), s = sample(c("a", "b"), n, TRUE),
                  t = format(as.POSIXct("2020-01-01", tz = "UTC") + seq_len(n), "%Y-%m-%dT%H:%M:%SZ"))
  d$x[c(2^20, 2^20 + 2)] <- NA
  f <- withr::local_tempfile(fileext = ".csv")
  data.table::fwrite(d, f)
  lines <- readLines(f)
  lines[n] <- sub(",[^,]*,", ",oops,", lines[n])  # not sampled: a warning at the read
  writeLines(lines, f)
  w <- expect_warning(eager <- collect(read_csv_gpu(f, lazy = FALSE)), class = "cuplyr_warning_csv_parse")
  expect_warning(lazy <- collect(read_csv_gpu(f, lazy = TRUE)), class = "cuplyr_warning_csv_parse")
  expect_identical(eager, lazy)
  expect_match(conditionMessage(w), "`x` (1)", fixed = TRUE)
  expect_identical(vapply(eager, function(x) class(x)[[1]], ""), c(i = "numeric", x = "numeric", s = "character",
                                                                   t = "POSIXct"))
})
