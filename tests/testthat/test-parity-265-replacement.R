# #265: the replacement of sub()/gsub() (fixed = FALSE) follows R's syntax on a
# tbl_gpu.
#
# Contract (base R, TRE): in the replacement, `\\1` to `\\9` is the text the
# group matched, `\\\\` is one backslash, `\\c` for any other character is `c`,
# and a trailing lone backslash is dropped. With fixed = TRUE the replacement is
# literal. A back-reference may run on the CPU (with the fallback notice); an
# escaped backslash stays on the GPU.

p265r_df <- data.frame(
  x = c("aab", "ab-ab", NA, "", "bab", "b\\b"),
  email = c("ann@example", "bob@site", NA, "", "x@y", "no at"),
  g = c(1L, 1L, 2L, 2L, 3L, 3L)
)

test_that("back-references give R's strings, on the CPU", {
  skip_if_no_gpu()
  # (NA, empty strings, no match)
  p265_check(p265r_df, function(t) mutate(t, y = gsub("(a+)b", "<\\1>", x)), "cpu")
  p265_check(p265r_df, function(t) {
    mutate(t, y = gsub("(a+)b", "<\\1>", x), z = sub("(\\w+)@(\\w+)", "\\2 at \\1", email))
  }, "cpu")
  p265_check(p265r_df, function(t) mutate(t, y = sub("(\\w+)@(\\w+)", "\\2 at \\1", email)), "cpu")
  p265_check(p265r_df, function(t) t |> group_by(g) |> mutate(y = gsub("(a)(b)", "\\2\\1", x), n = nchar(y)))
  # every group 1-9, and a group number with no group in the pattern
  p265_check(p265r_df, function(t) {
    mutate(t,
      nine = sub("(a)(b)?(-)?(a)?(b)?(x)?(y)?(z)?(w)?", "\\9\\8\\7\\6\\5\\4\\3\\2\\1", x),
      none = sub("(b)", "[\\2]", x)
    )
  })
  p265_check(p265r_df, function(t) filter(t, sub("(a+)b", "\\1", x) == "aa"), "cpu")
  p265_check(p265r_df, function(t) t |> group_by(g) |> filter(gsub("(b)", "\\1\\1", x) == "bbabb"))
})

test_that("an escaped backslash in the replacement is one backslash, on the GPU", {
  skip_if_no_gpu()
  p265_check(p265r_df, function(t) {
    mutate(t, y = sub("b", "\\\\", x), z = gsub("b", "\\\\", x), w = gsub("b", "<\\\\>", x))
  }, "gpu")
  p265_check(p265r_df, function(t) t |> group_by(g) |> mutate(y = gsub("a", "\\\\\\\\", x)))
  # "\\\\1" is a literal backslash then 1, not a back-reference
  p265_check(p265r_df, function(t) mutate(t, y = gsub("b", "\\\\1", x)), "gpu")
})

test_that("other escapes in the replacement follow R", {
  skip_if_no_gpu()
  p265_check(p265r_df, function(t) {
    mutate(t,
      esc = gsub("b", "\\x", x),          # \x is x
      zero = sub("b", "\\0", x),          # \0 is 0 (no whole-match reference in TRE)
      trail = sub("b", "B\\", x),         # a trailing backslash is dropped
      dollar = sub("b", "$1&", x)         # $ and & are literal
    )
  })
})

test_that("fixed = TRUE keeps the replacement literal", {
  skip_if_no_gpu()
  p265_check(p265r_df, function(t) {
    mutate(t, y = sub("b", "\\1", x, fixed = TRUE), z = gsub("b", "\\\\", x, fixed = TRUE))
  })
  p265_check(p265r_df, function(t) mutate(t, y = gsub("b", "\\1", x, fixed = TRUE)), "gpu")
})

test_that("zero-row inputs", {
  skip_if_no_gpu()
  p265_check(p265r_df[0, ], function(t) mutate(t, y = gsub("(a)", "\\1\\1", x), z = sub("b", "\\\\", x)))
})

test_that("cuplyr.fallback = 'error' raises for a back-reference, at the verb", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  for (lazy in c(FALSE, TRUE)) {
    expect_error(
      mutate(tbl_gpu(p265r_df, lazy = lazy), y = gsub("(a+)b", "<\\1>", x)),
      class = "cuplyr_error_fallback",
      info = if (lazy) "lazy" else "eager"
    )
  }
})
