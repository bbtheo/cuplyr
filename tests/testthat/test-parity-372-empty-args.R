# #372: an empty argument in case_when() and its relatives.
#
# dplyr collects the formulas of case_when(), case_match(), recode_values(),
# replace_values(), replace_when() and the inputs of when_any()/when_all()
# with rlang::list2(), which drops the LAST dot when it is empty and unnamed
# (a trailing comma) and raises "Argument <i> can't be empty." for any other
# empty dot. A formal given empty (`.default = `) is R's missing argument: the
# same as leaving it out. On a tbl_gpu a trailing comma or an empty formal
# must give dplyr's result on the GPU (no CPU fallback), and an empty
# argument dplyr rejects must give dplyr's own error, not an internal one.

case_when <- dplyr::case_when
case_match <- dplyr::case_match
recode_values <- dplyr::recode_values
replace_values <- dplyr::replace_values
replace_when <- dplyr::replace_when
when_any <- dplyr::when_any
when_all <- dplyr::when_all

p372_df <- function() {
  data.frame(
    x = c(1, 2, NA, 3, 2, 1),
    i = c(1L, NA, 3L, 2L, 1L, 2L),
    s = c("p", "q", NA, "r", "p", "q"),
    l = c(TRUE, FALSE, NA, TRUE, FALSE, TRUE),
    f = factor(c("u", "v", NA, "u", "v", "u")),
    g = c("a", "a", "b", "b", "b", "a"),
    stringsAsFactors = FALSE
  )
}

# eager and lazy against dplyr; `native = TRUE` also proves no CPU fallback
p372_both <- function(df, pipeline, native = TRUE, ...) {
  withr::local_options(lifecycle_verbosity = "quiet")
  if (native) {
    withr::local_options(cuplyr.fallback = "error")
  }
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

# dplyr rejects the call: the GPU side, eager and lazy, raises the same error
# (same classes, same message, parent included)
p372_same_error <- function(df, pipeline) {
  withr::local_options(lifecycle_verbosity = "quiet")
  want <- tryCatch({
    pipeline(dplyr::as_tibble(df))
    NULL
  }, error = identity)
  expect_s3_class(want, "error")
  for (lazy in c(FALSE, TRUE)) {
    got <- tryCatch({
      suppressMessages(suppressWarnings(collect(pipeline(tbl_gpu(df, lazy = lazy)))))
      NULL
    }, error = identity)
    label <- if (lazy) "lazy" else "eager"
    expect_s3_class(got, "error")
    if (inherits(got, "error") && inherits(want, "error")) {
      expect_identical(class(got), class(want), info = label)
      expect_identical(conditionMessage(got), conditionMessage(want), info = label)
    }
  }
}

# --- case_when() ------------------------------------------------------------

test_that("a trailing comma in case_when() is ignored, on the GPU", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, )))
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, x < 2 ~ 0, )))
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ "big", is.na(x) ~ "none", )))
  p372_both(df, function(d) mutate(d, y = case_when(i > 1L ~ i, .default = 0L, )))
  p372_both(df, function(d) mutate(d, y = case_when(l ~ x, )))
  p372_both(df, function(d) mutate(d, y = case_when(f == "u" ~ "U", .default = s, )))
  p372_both(df, function(d) transmute(d, y = case_when(x > 1 ~ 2, .default = 0, )))
  # the empty one is the last dot also when `.default` comes after it
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, , .default = 0)))
})

test_that("an empty .default, .ptype, .unmatched or .size in case_when() is left out, on the GPU", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, .default = )))
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ "a", .default = , )))
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, .ptype = )))
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, .unmatched = )))
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, .size = )))
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, .ptype = , .default = 0, )))
})

test_that("case_when() with a trailing comma works in filter() and summarise(), grouped too", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_both(df, function(d) filter(d, case_when(x > 1 ~ TRUE, .default = FALSE, )))
  p372_both(df, function(d) filter(d, case_when(x > 1 ~ TRUE, is.na(x) ~ TRUE, )))
  p372_both(df, function(d) d |> group_by(g) |> filter(case_when(x > 1 ~ TRUE, .default = FALSE, )))
  p372_both(df, function(d) d |> group_by(g) |> mutate(y = case_when(x > mean(x, na.rm = TRUE) ~ "hi", .default = "lo", )))
  p372_both(df, function(d) d |> group_by(g) |> summarise(y = sum(case_when(x > 1 ~ x, .default = 0, ))),
            arrange_by = "g")
  p372_both(df, function(d) d |> summarise(y = max(case_when(x > 1 ~ x, .default = , ), na.rm = TRUE)))
})

test_that("a trailing comma in case_when() on zero rows matches dplyr", {
  skip_if_no_gpu()
  df <- p372_df()[0, ]
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, )))
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ "a", .default = "b", )))
  p372_both(df, function(d) d |> group_by(g) |> summarise(y = sum(case_when(x > 1 ~ x, .default = 0, ))))
})

# --- case_match() / recode_values() -------------------------------------------

test_that("a trailing comma or an empty default in case_match() is ignored, on the GPU", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_both(df, function(d) mutate(d, y = case_match(x, 1 ~ 2, )))
  p372_both(df, function(d) mutate(d, y = case_match(x, 1 ~ 2, .default = )))
  p372_both(df, function(d) mutate(d, y = case_match(x, 1 ~ 2, .default = , )))
  p372_both(df, function(d) mutate(d, y = case_match(x, 1 ~ 2, .ptype = )))
  p372_both(df, function(d) mutate(d, y = case_match(x, c(1, 2) ~ "low", NA ~ "none", .default = "high", )))
  p372_both(df, function(d) mutate(d, y = case_match(s, "p" ~ "P", .default = s, )))
  p372_both(df, function(d) mutate(d, y = case_match(i, 1L ~ 10L, 2L ~ 20L, )))
})

test_that("a trailing comma or an empty control in recode_values() is ignored, on the GPU", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_both(df, function(d) mutate(d, y = recode_values(x, 1 ~ 2, )))
  p372_both(df, function(d) mutate(d, y = recode_values(x, 1 ~ 2, default = )))
  p372_both(df, function(d) mutate(d, y = recode_values(x, 1 ~ 2, default = 0, )))
  p372_both(df, function(d) mutate(d, y = recode_values(x, 1 ~ 2, unmatched = )))
  p372_both(df, function(d) mutate(d, y = recode_values(x, 1 ~ 2, ptype = )))
  p372_both(df, function(d) mutate(d, y = recode_values(x, 1 ~ 2, from = , to = )))
  p372_both(df, function(d) mutate(d, y = recode_values(s, "p" ~ "P", "q" ~ "Q", )))
  p372_both(df, function(d) d |> group_by(g) |> mutate(y = recode_values(x, 1 ~ 10, default = 0, )))
  p372_both(df, function(d) filter(d, recode_values(s, "p" ~ TRUE, default = FALSE, )))
  # the empty one is the last dot when `default` comes after it: dropped
  p372_both(df, function(d) filter(d, recode_values(s, "p" ~ TRUE, , default = FALSE)))
  p372_both(df, function(d) d |> group_by(g) |> summarise(y = sum(recode_values(x, 1 ~ 10, default = 0, ))),
            arrange_by = "g")
})

# --- replace_values() / replace_when() ---------------------------------------

test_that("a trailing comma in replace_values() and replace_when() is ignored, on the GPU", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_both(df, function(d) mutate(d, y = replace_values(x, 1 ~ 2, )))
  p372_both(df, function(d) mutate(d, y = replace_values(x, 1 ~ 2, NA ~ 0, )))
  p372_both(df, function(d) mutate(d, y = replace_values(x, 1 ~ 2, from = )))
  p372_both(df, function(d) mutate(d, y = replace_values(s, "p" ~ "P", )))
  p372_both(df, function(d) mutate(d, y = replace_values(i, NA ~ 0L, )))
  p372_both(df, function(d) mutate(d, y = replace_when(x, x > 1 ~ 2, )))
  p372_both(df, function(d) mutate(d, y = replace_when(x, x > 1 ~ 2, is.na(x) ~ -1, )))
  p372_both(df, function(d) mutate(d, y = replace_when(s, x > 1 ~ "Z", )))
  p372_both(df, function(d) mutate(d, y = replace_when(l, is.na(l) ~ FALSE, )))
  p372_both(df, function(d) filter(d, replace_when(x > 1, is.na(x) ~ TRUE, )))
  p372_both(df, function(d) d |> group_by(g) |> filter(replace_values(x, NA ~ 0, ) > 1))
  p372_both(df, function(d) d |> group_by(g) |> summarise(y = sum(replace_when(x, is.na(x) ~ 0, ))),
            arrange_by = "g")
  # no clause left after the trailing comma: dplyr returns `x` (CPU route allowed)
  p372_both(df, function(d) mutate(d, y = replace_values(x, )), native = FALSE)
  p372_both(df, function(d) mutate(d, y = replace_when(s, )), native = FALSE)
})

# --- when_any() / when_all()---------------------------------------------------

test_that("a trailing comma or an empty control in when_any()/when_all() is ignored, on the GPU", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_both(df, function(d) mutate(d, y = when_any(x > 1, l, )))
  p372_both(df, function(d) mutate(d, y = when_all(x > 1, l, )))
  p372_both(df, function(d) mutate(d, y = when_any(x > 1, l, na_rm = )))
  p372_both(df, function(d) mutate(d, y = when_all(x > 1, l, na_rm = TRUE, )))
  p372_both(df, function(d) mutate(d, y = when_any(x > 1, l, size = )))
  p372_both(df, function(d) filter(d, when_any(x > 2, s == "p", )))
  p372_both(df, function(d) d |> group_by(g) |> summarise(y = sum(when_all(x > 1, l, ))), arrange_by = "g")
})

# --- factors -------------------------------------------------------------------

test_that("a trailing comma with factor results matches dplyr", {
  skip_if_no_gpu()
  df <- p372_df()
  # (a factor value needs dplyr's labels: these may run on the CPU, as they do
  # without the comma; only the result is checked)
  p372_both(df, function(d) mutate(d, y = case_when(x > 1 ~ f, .default = f, )), native = FALSE)
  p372_both(df, function(d) mutate(d, y = replace_when(f, x > 1 ~ "v", )), native = FALSE)
  p372_both(df, function(d) mutate(d, y = replace_values(f, "u" ~ "v", )), native = FALSE)
  p372_both(df, function(d) mutate(d, y = case_match(f, "u" ~ "U", .default = "other", )), native = FALSE)
  p372_both(df, function(d) d |> group_by(g) |> mutate(y = replace_when(f, is.na(f) ~ "u", )), native = FALSE)
})

# --- empty arguments dplyr rejects --------------------------------------------

test_that("an empty argument case_when() rejects gives dplyr's error", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_same_error(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, , )))
  p372_same_error(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, , x < 2 ~ 3)))
  p372_same_error(df, function(d) mutate(d, y = case_when(, x > 1 ~ 2)))
  p372_same_error(df, function(d) mutate(d, y = case_when(,)))
  p372_same_error(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, foo = )))
  p372_same_error(df, function(d) mutate(d, y = case_when(, .default = 0)))
  p372_same_error(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, .default = , .default = 1)))
  p372_same_error(df, function(d) mutate(d, y = case_when(x > 1 ~ 2, .default = 1, .default = )))
  p372_same_error(df, function(d) filter(d, case_when(x > 1 ~ TRUE, , x < 1 ~ TRUE)))
  p372_same_error(df, function(d) d |> group_by(g) |> summarise(y = sum(case_when(x > 1 ~ x, , ))))
})

test_that("an empty argument case_match() or recode_values() rejects gives dplyr's error", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_same_error(df, function(d) mutate(d, y = case_match(x, 1 ~ 2, , 2 ~ 3)))
  p372_same_error(df, function(d) mutate(d, y = case_match(x, 1 ~ 2, , )))
  p372_same_error(df, function(d) mutate(d, y = case_match(, 1 ~ 2)))
  p372_same_error(df, function(d) mutate(d, y = case_match(, x ~ 2)))
  p372_same_error(df, function(d) mutate(d, y = case_match(x, )))
  p372_same_error(df, function(d) mutate(d, y = recode_values(x, 1 ~ 2, , 2 ~ 3)))
  p372_same_error(df, function(d) mutate(d, y = recode_values(, 1 ~ 2)))
  p372_same_error(df, function(d) mutate(d, y = recode_values(x, )))
  p372_same_error(df, function(d) mutate(d, y = recode_values(x, 1 ~ 2, foo = )))
  p372_same_error(df, function(d) mutate(d, y = recode_values(x, 1 ~ 2, default = , default = 0)))
  p372_same_error(df, function(d) filter(d, recode_values(s, "p" ~ TRUE, , "q" ~ FALSE, default = FALSE)))
})

test_that("an empty argument replace_values() or replace_when() rejects gives dplyr's error", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_same_error(df, function(d) mutate(d, y = replace_values(x, 1 ~ 2, , 2 ~ 3)))
  p372_same_error(df, function(d) mutate(d, y = replace_values(x, 1 ~ 2, , )))
  p372_same_error(df, function(d) mutate(d, y = replace_values(, 1 ~ 2)))
  p372_same_error(df, function(d) mutate(d, y = replace_when(x, x > 1 ~ 2, , x < 2 ~ 3)))
  p372_same_error(df, function(d) mutate(d, y = replace_when(x, , x > 1 ~ 2)))
  p372_same_error(df, function(d) mutate(d, y = replace_when(, x > 1 ~ 2)))
  p372_same_error(df, function(d) mutate(d, y = replace_when(x, x > 1 ~ 2, foo = )))
  p372_same_error(df, function(d) d |> group_by(g) |> filter(replace_values(x, NA ~ 0, , ) > 1))
})

test_that("an empty argument when_any()/when_all() rejects gives dplyr's error", {
  skip_if_no_gpu()
  df <- p372_df()
  p372_same_error(df, function(d) mutate(d, y = when_any(x > 1, , l)))
  p372_same_error(df, function(d) mutate(d, y = when_all(x > 1, l, , )))
  p372_same_error(df, function(d) mutate(d, y = when_any(,)))
  p372_same_error(df, function(d) mutate(d, y = when_all(x > 1, na_rm = , na_rm = TRUE)))
})
