# #139: paste0() has no `sep` argument. A named `sep =` (or any other named
# argument except `collapse` and `recycle0`) is one more value to paste, in
# argument order: paste0("a", "b", sep = "-") is "ab-". paste() reads `sep` as
# its separator; any other named argument is a value.

use_dplyr("mutate", "filter", "summarise", "group_by", "first", "last")

p139_df <- function() {
  tibble::tibble(
    a = c("x", NA, "z", "w", ""),
    b = c("1", "2", NA, "4", "5"),
    s = c("-", "+", "-", NA, "*"),
    g = c(1L, 1L, 2L, 2L, 2L)
  )
}

test_that("plain R semantics the tests rely on", {
  expect_identical(paste0("a", "b", sep = "-"), "ab-")
  expect_identical(paste0("x", sep = "-"), "x-")
  expect_identical(paste0(sep = "-", "a", "b"), "-ab")
  expect_identical(paste0("a", x = "b"), "ab")
  expect_identical(paste("a", "b", sep = "-", x = "c"), "a-b-c")
  expect_identical(paste0(NA, sep = "-"), "NA-")
})

# The GPU string kernel handles these: no CPU fallback.
p139_dash <- "-"
p139_no <- FALSE
test_dplyr_cases(
  p139_df(),
  "paste0(sep = ) pastes the value on the end, eager and lazy, on the GPU" =
    function(d) mutate(d, p = paste0(a, b, sep = "-")),
  "paste0(sep = ) is a value wherever it sits among the arguments" = function(d) {
    mutate(d, first = paste0(sep = "-", a, b), middle = paste0(a, sep = "-", b),
           only = paste0(a, sep = "|"))
  },
  "paste0(sep = <column>) pastes that column's values" =
    function(d) mutate(d, p = paste0(a, sep = s), q = paste0(a, b, sep = s)),
  "sep = resolves a value from the calling environment, for paste0() and paste()" =
    function(d) mutate(d, p = paste0(a, b, sep = p139_dash), q = paste(a, b, sep = p139_dash)),
  "paste0() keeps other named arguments as values, in order" = function(d) {
    mutate(d, p = paste0(a, x = b), q = paste0(y = "<", a, z = ">"),
           r = paste0(a, sep = "-", sep2 = b))
  },
  "paste0(sep = ) works in filter(), eager and lazy" =
    function(d) filter(d, paste0(a, sep = "-") == "x-"),
  "paste0(sep = ) works inside %in% in filter()" =
    function(d) filter(d, paste0(a, b, sep = "!") %in% c("x1!", "w4!")),
  "paste0(sep = ) works in grouped mutate()" =
    function(d) mutate(group_by(d, g), p = paste0(a, b, sep = "-")),
  "collapse = NULL stays on the GPU, with sep = as a value" =
    function(d) mutate(d, p = paste0(a, b, sep = "-", collapse = NULL)),
  "recycle0 = FALSE (the default) stays on the GPU" = function(d) {
    mutate(d, q = paste0(a, b, sep = "-", recycle0 = FALSE),
           r = paste(a, b, sep = "-", recycle0 = FALSE), t = paste0(a, recycle0 = p139_no))
  },
  # After `...`, R matches argument names exactly: `col =`, `rec =`, `se =`,
  # `collapsed =` and a second `sep =` given to paste0() are all values.
  "only the exact names collapse and recycle0 (and sep for paste()) are controls" = function(d) {
    mutate(d, p1 = paste0(a, sep = "-", sep = "+"), p2 = paste0(a, col = ",", rec = "!"),
           p3 = paste(a, b, se = "-"), p4 = paste0(a, collapsed = ","),
           p5 = paste(a, sep = "-", sep2 = b))
  },
  "paste() reads sep = as the separator and other names as values" = function(d) {
    mutate(d, p = paste(a, b, sep = "-"), q = paste(sep = "-", a, b),
           r = paste(a, b, sep = "-", x = "c"), t = paste(a, b, sep = ""),
           u = paste(a, b, collapse = NULL, sep = "~"))
  },
  .native = TRUE
)

test_that("paste0(sep = ) turns NA into the string \"NA\", like R", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(NA, "x", NA), b = c("1", NA, NA))
  expect_dplyr_native(df, function(d) {
    mutate(d, p = paste0(a, b, sep = "-"), q = paste0(a, sep = NA_character_),
           r = paste0(a, sep = b))
  })
})

# dplyr's result, on the GPU or not.
test_dplyr_cases(
  p139_df(),
  "paste0()/paste() of a single value give the value, NA as \"NA\"" = function(d) {
    mutate(d, p = paste0(a), q = paste(a), r = paste(a, sep = "-"), t = paste0("k"))
  },
  "paste0() of a single value in filter()" = function(d) filter(d, paste0(a) == "NA"),
  "paste0() of a single value in a grouped summarise()" =
    function(d) summarise(group_by(d, g), p = paste0(first(a))),
  "a column-free paste0(sep = ) gives the pasted constant on every row" =
    function(d) mutate(d, p = paste0("x", sep = "-"), q = paste0("x", "y", sep = "")),
  "paste0(sep = ) works in summarise(), grouped" =
    function(d) summarise(group_by(d, g), p = paste0(first(a), sep = "-")),
  "paste0(sep = ) works in summarise(), ungrouped" =
    function(d) summarise(d, p = paste0(last(a), sep = "-")),
  "paste0(sep =, collapse = ) works in a grouped summarise()" =
    function(d) summarise(group_by(d, g), p = paste0(a, sep = "-", collapse = "+")),
  "paste0(collapse = ) still collapses, with sep = as a value" =
    function(d) mutate(d, p = paste0(a, b, sep = "-", collapse = ",")),
  "recycle0 = is never pasted as a value" =
    function(d) mutate(d, p = paste0(a, b, recycle0 = TRUE)),
  "paste(sep =, collapse = ) collapses with both, like R" =
    function(d) mutate(d, p = paste(a, b, sep = "-", collapse = "+")),
  "paste(sep =, collapse = ) collapses each group in summarise()" =
    function(d) summarise(group_by(d, g), p = paste(a, b, sep = "-", collapse = "+")),
  # R's paste() takes sep[1] when sep is longer than one: in a grouped table
  # that is each group's first value.
  "paste(sep = <column>) uses the first separator, like R" =
    function(d) mutate(d, p = paste(a, b, sep = s)),
  "paste(sep = <column>) uses each group's first separator" =
    function(d) mutate(group_by(d, g), p = paste(a, b, sep = s))
)

test_dplyr_cases(
  p139_df()[0, ],
  "paste0(sep = ) on zero rows gives a zero-row character column" =
    function(d) mutate(d, p = paste0(a, b, sep = "-")),
  "recycle0 = is never pasted as a value, on zero rows" =
    function(d) mutate(d, p = paste0(a, b, recycle0 = TRUE))
)

test_that("recycle0 = with a non-logical value errors like R", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "silent")
  df <- p139_df()
  for (x in list(df, tbl_gpu(df, lazy = FALSE), tbl_gpu(df, lazy = TRUE))) {
    expect_error(collect(mutate(x, p = paste0(a, recycle0 = "x"))), "coercion to boolean")
  }
})

test_that("paste(sep = ) reads a column before an environment variable of that name", {
  skip_if_no_gpu()
  # dplyr's data mask resolves `s` to the column; the GPU must not take the
  # environment's `s` as a constant separator.
  s <- "+"
  df <- tibble::tibble(a = c("x", "y"), b = c("1", "2"), s = c("-", "-"))
  expect_dplyr_both(df, function(d) mutate(d, p = paste(a, b, sep = s)))
  expect_dplyr_both(df, function(d) mutate(d, q = paste0(a, sep = s)))
  expect_dplyr_both(df, function(d) filter(d, paste(a, b, sep = s) == "x-1"))
})

test_that("the plan text of a lazy paste0(sep = ) means the same thing", {
  skip_if_no_gpu()
  q <- mutate(tbl_gpu(p139_df(), lazy = TRUE), p = paste0(a, b, sep = "-"))
  txt <- paste(utils::capture.output(show_query(q)), collapse = "\n")
  expect_false(grepl("sep = \"-\"", txt, fixed = TRUE))
  expect_match(txt, "paste0(a, b, \"-\")", fixed = TRUE)
})
