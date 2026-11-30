# Help-page follow-ups (#172).
#
# 1. infer_schema() was exported in 0.2.0, but it reads a table's internal
#    query plan and nothing a user writes produces its argument. It is
#    soft-deprecated (lifecycle): it still works, warns when called directly,
#    and its help page is internal. cuplyr's own code doesn't call it, so the
#    verbs never raise its deprecation warning.
# 2. ?explain links show_query() to the tbl_gpu method's page, which says what
#    the plan printout looks like, not to the re-exports page.
# 3. mean()/median() of a Date or POSIXct column: the help pages say what
#    type comes back and how it is rounded, and these tests pin that
#    behaviour (verified on the GPU with tools/r):
#      - POSIXct -> POSIXct in the column's time zone, on the microseconds
#        since 1970, rounded to a whole microsecond half away from zero
#        (1.5 us -> 2, 2.5 us -> 3, -1.5 us -> -2). dplyr keeps an unrounded
#        double of seconds. The aggregate is a double before that rounding,
#        so it is exact only where a double holds it: the median for dates
#        between 1827 and 2112, the mean not even then (a present-day
#        microsecond count is held to a quarter microsecond, so about one
#        5-row mean in five is a microsecond off, more over a million rows).
#        The behaviour tests use two-row groups at magnitudes where every
#        step is exact; the page text checks pin the caveats.
#      - Date -> Date, floored to a whole day (1.5 -> 1, -1.5 -> -2), with a
#        `cuplyr_warning_fractional_date` warning. dplyr keeps the fraction.
#
# The help-page checks read the source tree (man/, NEWS.md), so they skip
# where it isn't there, through skip_if_no_source_tree() (helper-memory.R).

p172_root <- function() testthat::test_path("..", "..")

p172_read <- function(...) {
  skip_if_no_source_tree()
  f <- file.path(p172_root(), ...)
  skip_if_not(file.exists(f), paste(file.path(...), "not available in this test context"))
  paste(readLines(f, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
}

# --- 1. infer_schema() --------------------------------------------------------

test_that("infer_schema() still gives a plan's schema, with a deprecation warning", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "warning")
  x <- tbl_gpu(data.frame(a = 1:3, b = c("x", "y", "z")), lazy = TRUE) |>
    mutate(c = a * 2) |>
    select(c, b)
  expect_warning(
    s <- infer_schema(.subset2(x, "lazy_ops")),
    class = "lifecycle_warning_deprecated"
  )
  expect_identical(s$names, c("c", "b"))
  expect_identical(unname(s$types), c("FLOAT64", "STRING"))
})

test_that("verbs, collect() and show_query() never raise infer_schema()'s deprecation", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "warning")
  df <- data.frame(g = c(1L, 1L, 2L), x = c(1, 2, 3), y = c("a", "b", "c"))
  y <- data.frame(g = 1:2, z = c(10, 20))
  run <- function(lazy) {
    t <- tbl_gpu(df, lazy = lazy) |>
      mutate(w = x * 2) |>
      filter(w > 1) |>
      left_join(tbl_gpu(y, lazy = lazy), by = "g") |>
      group_by(g) |>
      mutate(m = mean(x)) |>
      summarise(s = sum(w), n = n()) |>
      arrange(g)
    utils::capture.output(show_query(t))
    utils::capture.output(explain(t, optimized = FALSE))
    collect(t)
  }
  expect_no_warning(run(lazy = FALSE), class = "lifecycle_warning_deprecated")
  expect_no_warning(run(lazy = TRUE), class = "lifecycle_warning_deprecated")
})

test_that("no code in R/ calls the deprecated infer_schema()", {
  skip_if_no_source_tree()
  dir <- file.path(p172_root(), "R")
  skip_if_not(dir.exists(dir), "R/ not available in this test context")
  files <- list.files(dir, pattern = "\\.R$", full.names = TRUE)
  expect_gt(length(files), 20L)
  bad <- character()
  for (f in files) {
    lines <- readLines(f, warn = FALSE)
    code <- sub("#.*$", "", lines)
    # a call by name, not inside a string ("infer_schema()" in the warning)
    # and not infer_schema_full()/_memo()/_from()
    hit <- grep("(?<![\\w.\"'`])infer_schema\\(", code, perl = TRUE)
    if (length(hit)) bad <- c(bad, sprintf("%s:%d: %s", basename(f), hit, trimws(lines[hit])))
  }
  expect(length(bad) == 0L,
         paste("calls of the deprecated infer_schema():", paste(bad, collapse = "\n")))
})

test_that("infer_schema()'s help page is internal and says it is deprecated", {
  rd <- p172_read("man", "infer_schema.Rd")
  expect_match(rd, "\\keyword{internal}", fixed = TRUE)
  expect_match(rd, "deprecated", ignore.case = TRUE)
})

test_that("NEWS.md announces the deprecation of infer_schema()", {
  news <- p172_read("NEWS.md")
  dev <- strsplit(news, "\n# cuplyr ", fixed = TRUE)[[1]][[1]]
  expect_match(dev, "# cuplyr (development version)", fixed = TRUE)
  expect_match(dev, "`infer_schema()`", fixed = TRUE)
  expect_match(dev, "(#172)", fixed = TRUE)
})

# --- 2. show_query() link -----------------------------------------------------

test_that("?explain links show_query() to the tbl_gpu method's page", {
  rd <- p172_read("man", "explain.tbl_gpu.Rd")
  expect_match(rd, "\\link[=show_query.tbl_gpu]", fixed = TRUE)
})

test_that("no help page sends show_query() to the re-exports page", {
  skip_if_no_source_tree()
  dir <- file.path(p172_root(), "man")
  skip_if_not(dir.exists(dir), "man/ not available in this test context")
  files <- setdiff(list.files(dir, pattern = "\\.Rd$", full.names = TRUE),
                   file.path(dir, "reexports.Rd"))
  expect_gt(length(files), 20L)
  bad <- Filter(function(f) {
    txt <- readLines(f, warn = FALSE)
    any(grepl("\\link[=show_query]", txt, fixed = TRUE) |
          grepl("\\link{show_query}", txt, fixed = TRUE))
  }, files)
  expect(length(bad) == 0L,
         paste("links to the re-exported show_query():", paste(basename(bad), collapse = ", ")))
})

# --- 3. mean()/median() of Date and POSIXct -----------------------------------

# Microsecond offsets chosen so the half-microsecond means tell
# half-away-from-zero apart from floor, truncation and half-to-even. The
# rounding is of the microseconds since 1970, so group 3 sits before 1970
# (-1e9 s) to give a negative half.
p172_posix_base <- c(1e9, 1e9, 1e9, 1e9, -1e9, -1e9, 1e9, 1e9)
p172_posix_df <- function() {
  us <- c(1, 2, 2, 3, -1, -2, 4, 4)
  tibble::tibble(
    g = c(1L, 1L, 2L, 2L, 3L, 3L, 4L, 4L),
    t = as.POSIXct(p172_posix_base + us * 1e-6, origin = "1970-01-01",
                   tz = "America/New_York")
  )
}
# Microseconds of one value per group (groups 1-4) relative to its base.
p172_us <- function(x) round((as.numeric(x) - c(1e9, 1e9, -1e9, 1e9)) * 1e6)

p172_check_posix <- function(got) {
  for (col in c("m", "md")) {
    v <- got[[col]]
    expect_s3_class(v, "POSIXct")
    expect_identical(attr(v, "tzone"), "America/New_York")
    # 1.5 -> 2, 2.5 -> 3, -1.5 -> -2, 4 -> 4
    expect_identical(p172_us(v), c(2, 3, -2, 4))
  }
}

test_that("mean()/median() of a POSIXct round to a whole microsecond, half away from zero", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- p172_posix_df()
  for (lazy in c(FALSE, TRUE)) {
    expect_no_warning(
      s <- tbl_gpu(df, lazy = lazy) |> group_by(g) |>
        summarise(m = mean(t), md = median(t)) |> arrange(g) |> collect()
    )
    p172_check_posix(s)
    expect_no_warning(
      w <- tbl_gpu(df, lazy = lazy) |> group_by(g) |>
        mutate(m = mean(t), md = median(t)) |> collect()
    )
    first <- !duplicated(w$g)
    p172_check_posix(list(m = w$m[first], md = w$md[first]))
  }
})

p172_date_df <- function() {
  tibble::tibble(
    g = c(1L, 1L, 2L, 2L, 3L, 3L),
    d = as.Date(c(1, 2, -1, -2, 10, 10), origin = "1970-01-01")
  )
}

p172_check_date <- function(got) {
  for (col in c("m", "md")) {
    v <- got[[col]]
    expect_s3_class(v, "Date")
    # 1.5 -> 1, -1.5 -> -2 (floored, not truncated), 10 -> 10
    expect_identical(as.numeric(v), c(1, -2, 10))
  }
}

test_that("mean()/median() of a Date are floored to a whole day, with a warning", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- p172_date_df()
  for (lazy in c(FALSE, TRUE)) {
    expect_warning(
      s <- tbl_gpu(df, lazy = lazy) |> group_by(g) |>
        summarise(m = mean(d), md = median(d)) |> arrange(g) |> collect(),
      class = "cuplyr_warning_fractional_date"
    )
    p172_check_date(s)
    expect_warning(
      w <- tbl_gpu(df, lazy = lazy) |> group_by(g) |>
        mutate(m = mean(d), md = median(d)) |> collect(),
      class = "cuplyr_warning_fractional_date"
    )
    first <- !duplicated(w$g)
    p172_check_date(list(m = w$m[first], md = w$md[first]))
  }
})

test_that("the help pages say what type mean()/median() of a Date or POSIXct give and how they round", {
  for (page in c("summarise.tbl_gpu.Rd", "mutate.tbl_gpu.Rd")) {
    # line breaks are roxygen's wrapping, not part of a phrase
    rd <- gsub("\\s+", " ", p172_read("man", page))
    expect_match(rd, "microsecond", ignore.case = TRUE, info = page)
    expect_match(rd, "half away from zero", ignore.case = TRUE, info = page)
    expect_match(rd, "time zone", ignore.case = TRUE, info = page)
    expect_match(rd, "floored", ignore.case = TRUE, info = page)
    # The mean/median is a double on the microsecond count before it is
    # rounded, so the page says the result can be off (a two-row median in
    # 2128, 15625 us apart, ties to even; a 5-row mean in 2023 of offsets
    # 0, 0, 0, 0, 2 us is +1 us; a mean of 1e7 copies of one current
    # timestamp is off by 10-20 us).
    expect_match(rd, "double precision", ignore.case = TRUE, info = page)
    # ... and that a mean() can be off over a handful of rows, not only big ones
    expect_match(rd, "a few rows", ignore.case = TRUE, info = page)
  }
})
