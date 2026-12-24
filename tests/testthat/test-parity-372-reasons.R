# #372: the reason a call with an empty or repeated argument goes to the CPU.
#
# dplyr rejects a control given twice (R: "formal argument ... matched by
# multiple actual arguments") and an empty dot that is not the last (rlang:
# "Argument <i> can't be empty."). cuplyr hands those calls to dplyr, and the
# notice must say what sent them there: a repeated control is not an empty
# argument. Controls match by exact name after `...`, so `.def = ` is no
# `.default`.

case_when <- dplyr::case_when
case_match <- dplyr::case_match
recode_values <- dplyr::recode_values
replace_values <- dplyr::replace_values
when_any <- dplyr::when_any

p372r_df <- function() data.frame(x = c(1, 2, NA))

# the fallback notice (cuplyr.fallback = "error") of `pipeline`, eager or lazy,
# with its line breaks folded
p372r_notice <- function(pipeline, lazy) {
  withr::local_options(cuplyr.fallback = "error", lifecycle_verbosity = "quiet")
  err <- tryCatch(
    {
      collect(pipeline(tbl_gpu(p372r_df(), lazy = lazy)))
      NULL
    },
    error = identity
  )
  expect_s3_class(err, "cuplyr_error_fallback")
  gsub("[[:space:]]+", " ", conditionMessage(err))
}

test_that("a control given twice is reported as such, not as an empty argument", {
  skip_if_no_gpu()
  cases <- list(
    list(function(d) mutate(d, y = case_when(x > 1 ~ 2, .default = 0, .default = 1)),
         ".default"),
    list(function(d) mutate(d, y = case_match(x, 1 ~ 2, .default = 0, .default = 1)),
         ".default"),
    list(function(d) mutate(d, y = recode_values(x, 1 ~ 2, default = 0, default = 1)),
         "default"),
    list(function(d) mutate(d, y = replace_values(x, from = 1, from = 2, to = 3)),
         "from"),
    list(function(d) mutate(d, y = when_any(x > 1, x < 2, na_rm = TRUE, na_rm = FALSE)),
         "na_rm")
  )
  for (case in cases) {
    for (lazy in c(FALSE, TRUE)) {
      msg <- p372r_notice(case[[1]], lazy)
      expect_match(msg, paste0("`", case[[2]], "` is given more than once"),
                   fixed = TRUE, info = paste(case[[2]], lazy))
      expect_no_match(msg, "empty argument", info = paste(case[[2]], lazy))
    }
  }
})

test_that("an empty dot in the middle still says an empty argument", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    msg <- p372r_notice(
      function(d) mutate(d, y = case_when(x > 1 ~ 2, , x < 2 ~ 3)), lazy
    )
    expect_match(msg, "empty argument", fixed = TRUE)
    expect_no_match(msg, "more than once")
    # true whether dplyr accepts or rejects the call
    expect_no_match(msg, "dplyr reports it")
  }
})

test_that("controls match by exact name: `.def = ` is not `.default`", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  pipeline <- function(d) mutate(d, y = case_when(x > 1 ~ 2, .def = ))
  want <- tryCatch(pipeline(dplyr::as_tibble(p372r_df())), error = identity)
  expect_s3_class(want, "error")
  for (lazy in c(FALSE, TRUE)) {
    got <- tryCatch(
      suppressMessages(suppressWarnings(
        collect(pipeline(tbl_gpu(p372r_df(), lazy = lazy)))
      )),
      error = identity
    )
    expect_s3_class(got, "error")
    expect_identical(class(got), class(want), info = lazy)
    expect_identical(conditionMessage(got), conditionMessage(want), info = lazy)
  }
})
