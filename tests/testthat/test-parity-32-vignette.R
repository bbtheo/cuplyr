# The memory vignette reports the async-vs-pool measurement
# (bench/memory-resource.R) and gives a recommendation that matches it and the
# package default: async costs a few percent more per call on small tables and
# about nothing at real sizes, and gives memory back where the pool never does.

mr32v_read <- function(name) {
  path <- file.path(bench_source_root(), "vignettes", name)
  expect_true(file.exists(path), label = paste(name, "exists"))
  paste(readLines(path, warn = FALSE), collapse = "\n")
}

# The text of the `## <title>` section of `txt` (up to the next `## ` heading).
mr32v_section <- function(txt, title) {
  lines <- strsplit(txt, "\n", fixed = TRUE)[[1]]
  start <- which(lines == paste("##", title))
  expect_length(start, 1L)
  if (length(start) != 1L) return("")
  rest <- lines[-seq_len(start)]
  end <- which(grepl("^## ", rest))
  if (length(end)) rest <- rest[seq_len(end[[1]] - 1L)]
  paste(rest, collapse = "\n")
}

test_that("the shipped vignette and its source both report the new measurement", {
  for (name in c("memory.Rmd.orig", "memory.Rmd")) {
    txt <- mr32v_read(name)
    m <- mr32v_section(txt, "Measured on this machine")
    expect_match(m, "2026-11-29", fixed = TRUE, label = paste(name, "date"))
    expect_match(m, "26.10", fixed = TRUE, label = paste(name, "RAPIDS version"))
    # each workload family of the measurement is reported
    for (s in c("join", "group", "arrange", "parquet", "1,000-row", "peak",
                "gpu_gc()", "async", "pool")) {
      expect_match(m, s, fixed = TRUE, label = paste(name, s))
    }
    # how the numbers were taken: fresh processes, alternating order, spread
    expect_match(m, "fresh", fixed = TRUE, label = paste(name, "fresh processes"))
    expect_match(m, "alternat", fixed = TRUE, label = paste(name, "alternating order"))
    expect_match(m, "median", fixed = TRUE, label = paste(name, "medians"))
    # how to repeat it
    expect_match(m, "bench/memory-resource.R", fixed = TRUE, label = paste(name, "driver"))
    # the multi-stream question is answered
    expect_match(m, "LIBCUDF_USE_DEBUG_STREAM_POOL", fixed = TRUE,
                 label = paste(name, "stream switch"))
  }
})

test_that("the vignette no longer says async is as fast as the pool without the small-table caveat", {
  for (name in c("memory.Rmd.orig", "memory.Rmd")) {
    txt <- mr32v_read(name)
    expect_no_match(txt, "Fast, same as the pool", fixed = TRUE)
    expect_no_match(txt, "It is as fast as\n  the pool and", fixed = TRUE)
    expect_no_match(txt, "It is as fast as the pool and", fixed = TRUE)
    choose <- mr32v_section(txt, "How to choose")
    # the recommendation is the default, with the measured cost on small tables
    expect_match(choose, "Keep the default, `async`", fixed = TRUE, label = name)
    expect_match(choose, "small", fixed = TRUE, label = paste(name, "small tables"))
  }
})

test_that("the default memory resource is still async", {
  withr::local_options(cuplyr.memory_resource = NULL, cuplyr.memory_pool = NULL,
                       cuplyr.pool_initial = NULL, cuplyr.release_threshold = NULL)
  withr::local_envvar(CUPLYR_MEMORY_RESOURCE = NA, CUPLYR_MEMORY_POOL = NA,
                      CUPLYR_POOL_INITIAL = NA, CUPLYR_RELEASE_THRESHOLD = NA)
  cfg <- memory_resource_config()
  expect_identical(cfg$kind, "async")
  expect_true(cfg$enabled)
})

test_that("NEWS points to the new measurement", {
  news <- paste(readLines(file.path(bench_source_root(), "NEWS.md"), warn = FALSE), collapse = "\n")
  dev <- sub("(?s)\n# cuplyr [0-9]+\\.[0-9]+\\.[0-9]+\\s*\n.*$", "", news, perl = TRUE)
  expect_match(dev, "development version", fixed = TRUE)
  expect_match(dev, "(#32)", fixed = TRUE)
  expect_match(dev, "vignette(\"memory\")", fixed = TRUE)
})
