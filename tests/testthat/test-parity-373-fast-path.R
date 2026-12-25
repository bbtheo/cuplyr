# #373: gpu_regex_fast_path() (the #265 test hook that reports libcudf's
# literal fast path for a compiled regex) builds on every supported libcudf.
# libcudf 26.10 has regex_program::get_literal_fast_path(); 26.02 does not. On
# a release without it the hook still answers, with kind and literal NA, so
# the tests that need it can skip with a reason. On 26.10 it must keep
# answering: a test that starts skipping there fails the suite record.

p373f_libcudf <- function() {
  v <- cuplyr_build_versions()[["libcudf"]]
  if (is.na(v)) NA else numeric_version(v)
}

test_that("#373: gpu_regex_fast_path() answers on every libcudf, NA where the release lacks the fast path", {
  skip_if_no_gpu()
  v <- p373f_libcudf()
  skip_if(is.na(v), "the binding does not know its libcudf version")
  fp <- gpu_regex_fast_path("abc", FALSE)
  expect_type(fp, "list")
  expect_true(all(c("kind", "literal", "dotall", "instructions") %in% names(fp)))
  expect_type(fp$kind, "character")
  expect_length(fp$kind, 1L)
  expect_type(fp$literal, "character")
  expect_length(fp$literal, 1L)
  # what the program reports on every release
  expect_false(fp$dotall)
  expect_true(gpu_regex_fast_path("a.c", TRUE)$dotall)
  expect_gt(fp$instructions, 0)

  if (v >= "26.10") {
    expect_identical(fp$kind, "LITERAL_ONLY")
    expect_identical(fp$literal, "abc")
    expect_identical(gpu_regex_fast_path("^abc", FALSE)$kind, "STARTS_WITH")
    expect_identical(gpu_regex_fast_path("a.c", TRUE)$kind, "NONE")
  } else if (v < "26.04") {
    expect_identical(fp$kind, NA_character_)
    expect_identical(fp$literal, NA_character_)
    expect_identical(gpu_regex_fast_path("a.c", TRUE)$kind, NA_character_)
  }
})
