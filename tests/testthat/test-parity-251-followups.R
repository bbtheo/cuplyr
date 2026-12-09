# #251 follow-ups: mapped_outside_cache() (tools/runtime-check's managed step) on a
# library whose file was deleted after it was mapped, which /proc/self/maps
# marks with a trailing " (deleted)". No GPU, no network; source checkout only.

p251f_runtime_check <- function() {
  path <- file.path(testthat::test_path("..", ".."), "tools", "runtime-check")
  if (!file.exists(path)) testthat::skip("not in a source checkout; tools/ is not shipped")
  path
}

# mapped_outside_cache() as the managed.R helper of tools/runtime-check defines it,
# evaluated on its own.
p251f_mapped_outside_cache <- function() {
  lines <- readLines(p251f_runtime_check(), warn = FALSE)
  start <- which(lines == "  cat > \"$out/r/managed.R\" <<'R'")
  expect_length(start, 1L)
  end <- start + which(lines[-seq_len(start)] == "R")[[1L]]
  code <- parse(text = lines[(start + 1L):(end - 1L)], keep.source = FALSE)
  def <- Filter(function(e) {
    is.call(e) && identical(e[[1L]], as.name("<-")) && identical(e[[2L]], as.name("mapped_outside_cache"))
  }, as.list(code))
  expect_length(def, 1L)
  env <- new.env(parent = baseenv())
  eval(def[[1L]], env)
  env$mapped_outside_cache
}

p251f_map_line <- function(path) {
  sprintf("7f0000001000-7f0000002000 r-xp 00000000 103:02 1000001                   %s", path)
}

test_that("mapped_outside_cache() reports a deleted library outside the cache, without the marker", {
  f <- p251f_mapped_outside_cache()
  cache <- "/home/someone/cache/cuplyr"
  libs <- c("libcudf.so", "librmm.so", "cuplyr.so")
  outside <- "/opt/conda/envs/rapids/lib/libcudf.so"
  inside <- file.path(cache, "runtime-v1", "linux-x86_64", "0123456789abcdef", "lib", "librmm.so")
  unrelated <- "/usr/lib/libc.so.6"

  maps <- p251f_map_line(c(paste(outside, "(deleted)"), paste(inside, "(deleted)"), unrelated))
  expect_identical(f(maps, cache, libs), outside)

  # a deleted library inside the cache is not an escape either
  expect_length(f(p251f_map_line(paste(inside, "(deleted)")), cache, libs), 0L)
  # and the marker changes nothing for a live mapping
  expect_identical(f(p251f_map_line(outside), cache, libs), outside)
})
