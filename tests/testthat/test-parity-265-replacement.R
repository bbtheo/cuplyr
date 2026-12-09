# Acceptance tests for #265: the replacement of sub()/gsub() (fixed = FALSE)
# follows R's syntax on a tbl_gpu.
#
# Contract (base R, TRE): in the replacement, `\\1` to `\\9` is the text the
# group matched, `\\\\` is one backslash, `\\c` for any other character is `c`,
# and a trailing lone backslash is dropped. With fixed = TRUE the replacement is
# literal. A back-reference may run on the CPU (with the fallback notice); an
# escaped backslash stays on the GPU.

p265r_df <- data.frame(
  x = c("aab", "ab-ab", NA, "", "bab", "b\\b"),
  email = c("ann@example", "bob@site", NA, "", "x@y", "no at"),
  g = c(1L, 1L, 2L, 2L, 3L, 3L),
  stringsAsFactors = FALSE
)

# Where `pipeline` ran on a tbl_gpu: "cpu" when a cuplyr_cpu_fallback notice
# was signalled (its reason kept), "gpu" otherwise.
p265r_where <- function(df, pipeline, lazy) {
  reasons <- character(0)
  withCallingHandlers(
    collect(pipeline(tbl_gpu(df, lazy = lazy))),
    cuplyr_cpu_fallback = function(cnd) {
      reasons <<- c(reasons, if (is.null(cnd$reason)) NA_character_ else cnd$reason)
    }
  )
  list(where = if (length(reasons)) "cpu" else "gpu", reasons = reasons)
}

p265r_expect_ran <- function(df, pipeline, where, info = NULL) {
  for (lazy in c(FALSE, TRUE)) {
    got <- p265r_where(df, pipeline, lazy)
    label <- paste(c(info, if (lazy) "lazy" else "eager"), collapse = " / ")
    expect_identical(got$where, where, info = label)
    if (identical(where, "cpu") && length(got$reasons)) {
      # the reason names the regex rule, not the generic shape text
      expect_false(any(grepl("not in this form here", got$reasons, fixed = TRUE)),
                   info = paste(label, "/ reason:", paste(got$reasons, collapse = " | ")))
    }
  }
}

p265r_same <- function(df, pipeline, info = NULL) {
  expect_same_as_dplyr(df, pipeline, info = info)
  expect_same_as_dplyr_lazy(df, pipeline, info = info)
}

test_that("the issue's example: back-references in gsub() and sub() give R's strings", {
  skip_if_no_gpu()
  d <- data.frame(x = c("aab", "ab-ab"), email = c("ann@example", "bob@site"))
  p265r_same(d, function(t) {
    mutate(t, y = gsub("(a+)b", "<\\1>", x), z = sub("(\\w+)@(\\w+)", "\\2 at \\1", email))
  })
})

test_that("back-references with NA, empty strings and no match, ungrouped and grouped", {
  skip_if_no_gpu()
  p265r_same(p265r_df, function(t) {
    mutate(t, y = gsub("(a+)b", "<\\1>", x), z = sub("(\\w+)@(\\w+)", "\\2 at \\1", email))
  })
  p265r_same(p265r_df, function(t) {
    t |> group_by(g) |> mutate(y = gsub("(a)(b)", "\\2\\1", x), n = nchar(y))
  })
  # every group 1-9, and a group number with no group in the pattern
  p265r_same(p265r_df, function(t) {
    mutate(t,
      nine = sub("(a)(b)?(-)?(a)?(b)?(x)?(y)?(z)?(w)?", "\\9\\8\\7\\6\\5\\4\\3\\2\\1", x),
      none = sub("(b)", "[\\2]", x)
    )
  })
})

test_that("back-references in filter() predicates", {
  skip_if_no_gpu()
  p265r_same(p265r_df, function(t) filter(t, sub("(a+)b", "\\1", x) == "aa"))
  p265r_same(p265r_df, function(t) {
    t |> group_by(g) |> filter(gsub("(b)", "\\1\\1", x) == "bbabb")
  })
})

test_that("an escaped backslash in the replacement is one backslash", {
  skip_if_no_gpu()
  p265r_same(p265r_df, function(t) {
    mutate(t, y = sub("b", "\\\\", x), z = gsub("b", "\\\\", x), w = gsub("b", "<\\\\>", x))
  })
  p265r_same(p265r_df, function(t) {
    t |> group_by(g) |> mutate(y = gsub("a", "\\\\\\\\", x))
  })
  # "\\\\1" is a literal backslash then 1, not a back-reference
  p265r_same(p265r_df, function(t) mutate(t, y = gsub("b", "\\\\1", x)))
})

test_that("other escapes in the replacement follow R", {
  skip_if_no_gpu()
  p265r_same(p265r_df, function(t) {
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
  p265r_same(p265r_df, function(t) {
    mutate(t, y = sub("b", "\\1", x, fixed = TRUE), z = gsub("b", "\\\\", x, fixed = TRUE))
  })
})

test_that("zero-row inputs", {
  skip_if_no_gpu()
  d0 <- p265r_df[0, ]
  p265r_same(d0, function(t) mutate(t, y = gsub("(a)", "\\1\\1", x), z = sub("b", "\\\\", x)))
})

test_that("where each replacement runs: back-references on the CPU, escapes on the GPU", {
  skip_if_no_gpu()
  p265r_expect_ran(p265r_df, function(t) mutate(t, y = gsub("(a+)b", "<\\1>", x)), "cpu",
                   info = "gsub back-reference")
  p265r_expect_ran(p265r_df, function(t) mutate(t, y = sub("(\\w+)@(\\w+)", "\\2 at \\1", email)),
                   "cpu", info = "sub back-reference")
  p265r_expect_ran(p265r_df, function(t) filter(t, sub("(a+)b", "\\1", x) == "aa"), "cpu",
                   info = "filter back-reference")
  p265r_expect_ran(p265r_df, function(t) mutate(t, y = sub("b", "\\\\", x), z = gsub("b", "\\\\1", x)),
                   "gpu", info = "escaped backslash")
  p265r_expect_ran(p265r_df, function(t) mutate(t, y = gsub("b", "\\1", x, fixed = TRUE)), "gpu",
                   info = "fixed = TRUE")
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
