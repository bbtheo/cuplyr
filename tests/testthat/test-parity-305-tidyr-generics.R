# #305: tidyr's generics on a tbl_gpu. cuplyr registers a method for every
# tidyr generic that dispatches on the data (tidyr stays in Suggests), and each
# one raises a classed error that says to collect() first, naming the dplyr
# verb that does the same job on the GPU where there is one. Before, dispatch
# failed with "no applicable method" and tidyr::replace_na() returned the table
# unchanged (its default method treated the tbl_gpu as a vector).

p305t_df <- function() {
  tibble::tibble(
    id = 1:4,
    k = c("p", "q", "p", "q"),
    a = c(1, NA, 3, NA),
    b = c(5, 6, NA, 8),
    s = c("x_1", "y_2", "z_3", NA)
  )
}

# Every shape a tbl_gpu comes in: eager and lazy, plain, grouped and rowwise,
# and a lazy one with a pending step (the method must not need the plan run).
p305t_tables <- function() {
  df <- p305t_df()
  list(
    eager = tbl_gpu(df, lazy = FALSE),
    lazy = tbl_gpu(df, lazy = TRUE),
    lazy_pending = dplyr::filter(tbl_gpu(df, lazy = TRUE), id > 0L),
    grouped_eager = dplyr::group_by(tbl_gpu(df, lazy = FALSE), k),
    grouped_lazy = dplyr::group_by(tbl_gpu(df, lazy = TRUE), k),
    rowwise_eager = dplyr::rowwise(tbl_gpu(df, lazy = FALSE), id),
    rowwise_lazy = dplyr::rowwise(tbl_gpu(df, lazy = TRUE), id)
  )
}

# One call per tidyr generic, with the arguments a user would pass. `.t` is
# the table. `deprecated = TRUE` marks the calls tidyr itself warns about.
p305t_calls <- function() {
  list(
    pivot_longer = list(quote(tidyr::pivot_longer(.t, c(a, b)))),
    pivot_wider = list(quote(tidyr::pivot_wider(.t, names_from = k, values_from = a))),
    drop_na = list(quote(tidyr::drop_na(.t)), quote(tidyr::drop_na(.t, a))),
    fill = list(quote(tidyr::fill(.t, a)), quote(tidyr::fill(.t, a, .direction = "up"))),
    replace_na = list(quote(tidyr::replace_na(.t, list(a = 0))),
                      quote(tidyr::replace_na(.t, list(a = 0, b = 9)))),
    unite = list(quote(tidyr::unite(.t, "ab", a, b))),
    separate = list(quote(tidyr::separate(.t, s, into = c("x", "y")))),
    extract = list(quote(tidyr::extract(.t, s, into = "x", regex = "([a-z])"))),
    separate_rows = list(quote(tidyr::separate_rows(.t, s, sep = "_"))),
    complete = list(quote(tidyr::complete(.t, id, k))),
    expand = list(quote(tidyr::expand(.t, id, k))),
    nest = list(quote(tidyr::nest(.t, data = c(a, b)))),
    unnest = list(quote(tidyr::unnest(.t, a))),
    uncount = list(quote(tidyr::uncount(.t, id))),
    gather = list(quote(tidyr::gather(.t, key, value, a, b))),
    spread = list(quote(tidyr::spread(.t, k, a)))
  )
}

p305t_eval <- function(call, gt) {
  eval(call, list(.t = gt), baseenv())
}

test_that("every tidyr verb on a tbl_gpu raises a classed error that says to collect() first", {
  skip_if_no_gpu()
  skip_if_not_installed("tidyr")
  calls <- p305t_calls()
  for (shape in names(p305t_tables())) {
    gt <- p305t_tables()[[shape]]
    for (verb in names(calls)) {
      for (call in calls[[verb]]) {
        label <- paste(shape, deparse(call))
        err <- expect_error(p305t_eval(call, gt), class = "cuplyr_error_unsupported_tidyr",
                            label = label)
        if (is.null(err)) next
        expect_s3_class(err, "cuplyr_error_unsupported_generic")
        msg <- conditionMessage(err)
        # the message opens with the verb itself (not `unnest()` for nest())
        expect_true(startsWith(msg, paste0("`", verb, "()`")), label = label)
        expect_match(msg, "tbl_gpu", fixed = TRUE, label = label)
        expect_match(msg, "collect()", fixed = TRUE, label = label)
        # not R's dispatch error, and no internal class vector
        expect_no_match(msg, "no applicable method", fixed = TRUE)
      }
    }
  }
})

test_that("the tidyr errors raise no warning on the way", {
  skip_if_no_gpu()
  skip_if_not_installed("tidyr")
  gt <- tbl_gpu(p305t_df())
  calls <- p305t_calls()
  for (verb in names(calls)) {
    for (call in calls[[verb]]) {
      expect_no_warning(
        tryCatch(p305t_eval(call, gt), cuplyr_error_unsupported_tidyr = function(e) NULL)
      )
    }
  }
})

test_that("the error names the dplyr verb that does the same job on the GPU", {
  skip_if_no_gpu()
  skip_if_not_installed("tidyr")
  for (gt in p305t_tables()[c("eager", "lazy")]) {
    msg <- conditionMessage(expect_error(tidyr::drop_na(gt, a), class = "cuplyr_error_unsupported_tidyr"))
    expect_match(msg, "filter(", fixed = TRUE)
    expect_match(msg, "is.na(", fixed = TRUE)

    msg <- conditionMessage(expect_error(tidyr::replace_na(gt, list(a = 0)),
                                         class = "cuplyr_error_unsupported_tidyr"))
    expect_match(msg, "mutate()", fixed = TRUE)
    expect_match(msg, "coalesce()", fixed = TRUE)

    msg <- conditionMessage(expect_error(tidyr::unite(gt, "ab", a, b),
                                         class = "cuplyr_error_unsupported_tidyr"))
    expect_match(msg, "mutate()", fixed = TRUE)
    expect_match(msg, "paste()", fixed = TRUE)
  }
})

test_that("the tidyr methods evaluate no argument and run no plan", {
  skip_if_no_gpu()
  skip_if_not_installed("tidyr")
  gt <- p305t_tables()$lazy_pending
  runs <- 0L
  orig <- compute_plan
  local_mocked_bindings(compute_plan = function(...) {
    runs <<- runs + 1L
    orig(...)
  })
  calls <- p305t_calls()
  for (verb in names(calls)) {
    for (call in calls[[verb]]) {
      expect_error(p305t_eval(call, gt), class = "cuplyr_error_unsupported_tidyr")
    }
  }
  # an argument that errors when forced: the method never forces it
  boom <- list(
    quote(tidyr::pivot_longer(.t, stop("evaluated"))),
    quote(tidyr::pivot_wider(.t, names_from = stop("evaluated"))),
    quote(tidyr::replace_na(.t, stop("evaluated"))),
    quote(tidyr::separate(.t, stop("evaluated"), into = stop("evaluated"))),
    quote(tidyr::unite(.t, stop("evaluated"))),
    quote(tidyr::uncount(.t, stop("evaluated"))),
    quote(tidyr::spread(.t, stop("evaluated"), stop("evaluated"))),
    quote(tidyr::fill(.t, a, .direction = stop("evaluated")))
  )
  for (call in boom) {
    expect_error(p305t_eval(call, gt), class = "cuplyr_error_unsupported_tidyr",
                 label = deparse(call))
  }
  expect_identical(runs, 0L)
})

test_that("tidyr::replace_na() on a tbl_gpu no longer returns the table unchanged", {
  skip_if_no_gpu()
  skip_if_not_installed("tidyr")
  for (gt in p305t_tables()) {
    expect_error(tidyr::replace_na(gt, list(a = 0)), class = "cuplyr_error_unsupported_tidyr")
    expect_error(tidyr::replace_na(gt, list(a = 0, b = 9)), class = "cuplyr_error_unsupported_tidyr")
    expect_error(tidyr::replace_na(gt, 0), class = "cuplyr_error_unsupported_tidyr")
  }
})

test_that("collecting first gives tidyr's result, as the error says", {
  skip_if_no_gpu()
  skip_if_not_installed("tidyr")
  df <- p305t_df()
  gt <- tbl_gpu(df)
  expect_identical(tidyr::replace_na(collect(gt), list(a = 0)), tidyr::replace_na(df, list(a = 0)))
  expect_identical(tidyr::drop_na(collect(gt)), tidyr::drop_na(df))
  expect_identical(tidyr::pivot_longer(collect(gt), c(a, b)), tidyr::pivot_longer(df, c(a, b)))
})

test_that("tidyr::replace_na() on a column inside mutate() still runs and matches dplyr", {
  skip_if_no_gpu()
  skip_if_not_installed("tidyr")
  df <- p305t_df()
  pipe <- function(t) dplyr::mutate(t, a = tidyr::replace_na(a, 0), s = tidyr::replace_na(s, "none"))
  expect_same_as_dplyr(df, pipe)
  expect_same_as_dplyr_lazy(df, pipe)
  pipe_across <- function(t) dplyr::mutate(t, dplyr::across(c(a, b), ~ tidyr::replace_na(.x, -1)))
  expect_same_as_dplyr(df, pipe_across)
  expect_same_as_dplyr_lazy(df, pipe_across)
  pipe_grouped <- function(t) {
    dplyr::mutate(dplyr::group_by(t, k), a = tidyr::replace_na(a, 0))
  }
  expect_same_as_dplyr(df, pipe_grouped)
  expect_same_as_dplyr_lazy(df, pipe_grouped)
})

test_that("tidyr's other generics on a tbl_gpu (superseded, legacy, lazyeval) raise the same error", {
  skip_if_no_gpu()
  skip_if_not_installed("tidyr")
  gt <- tbl_gpu(p305t_df())
  # tidyr warns that these are deprecated before it dispatches; the result
  # must still be cuplyr's error, not "no applicable method".
  legacy <- list(
    quote(tidyr::nest_legacy(.t)),
    quote(tidyr::unnest_legacy(.t)),
    quote(tidyr::drop_na_(.t, "a")),
    quote(tidyr::fill_(.t, "a")),
    quote(tidyr::unite_(.t, "ab", c("a", "b"))),
    quote(tidyr::separate_(.t, "s", c("x", "y"))),
    quote(tidyr::extract_(.t, "s", "x", "([a-z])")),
    quote(tidyr::separate_rows_(.t, "s")),
    quote(tidyr::complete_(.t, list(~id))),
    quote(tidyr::expand_(.t, list(~id))),
    quote(tidyr::gather_(.t, "key", "value", c("a", "b"))),
    quote(tidyr::spread_(.t, "k", "a"))
  )
  for (call in legacy) {
    err <- expect_error(suppressWarnings(p305t_eval(call, gt)),
                        class = "cuplyr_error_unsupported_tidyr", label = deparse(call))
    if (is.null(err)) next
    expect_match(conditionMessage(err), "collect()", fixed = TRUE)
  }
})

test_that("every tidyr generic that dispatches on the data has a tbl_gpu method", {
  skip_if_no_gpu()
  skip_if_not_installed("tidyr")
  ns <- asNamespace("tidyr")
  exported <- getNamespaceExports("tidyr")
  generics <- Filter(function(f) {
    fn <- get(f, envir = ns)
    is.function(fn) && any(grepl("UseMethod", deparse(body(fn)), fixed = TRUE))
  }, exported)
  # full_seq() dispatches on a vector; as_tibble() is tibble's, re-exported
  generics <- setdiff(generics, c("full_seq", "as_tibble"))
  expect_true(all(c("pivot_longer", "pivot_wider", "drop_na", "replace_na", "fill",
                    "unite", "separate", "complete", "expand", "nest", "uncount",
                    "gather", "spread") %in% generics))
  for (g in generics) {
    method <- utils::getS3method(g, "tbl_gpu", optional = TRUE, envir = ns)
    expect_true(is.function(method), label = paste0("a registered ", g, ".tbl_gpu() method"))
  }
})

test_that("tidyr stays a suggested package", {
  skip_if_no_gpu()
  expect_false("tidyr" %in% names(getNamespaceImports("cuplyr")))
  desc <- read.dcf(system.file("DESCRIPTION", package = "cuplyr"))
  expect_false(grepl("tidyr", desc[1, "Imports"], fixed = TRUE))
  expect_true(grepl("tidyr", desc[1, "Suggests"], fixed = TRUE))
})

test_that("tidyr functions that are not generics give tidyr's own error, not a result", {
  skip_if_no_gpu()
  # separate_wider_delim() and separate_longer_delim() are tidyr 1.3.0's
  skip_if_not_installed("tidyr", "1.3.0")
  gt <- tbl_gpu(p305t_df())
  # These check is.data.frame() before anything else, so no method can reach
  # them; tidyr's message names the tbl_gpu.
  expect_error(tidyr::separate_wider_delim(gt, s, "_", names = c("x", "y")), "tbl_gpu")
  expect_error(tidyr::separate_longer_delim(gt, s, "_"), "tbl_gpu")
})

test_that("the tidyr methods leave tidyr's behaviour on tibbles alone", {
  skip_if_no_gpu()
  skip_if_not_installed("tidyr")
  df <- p305t_df()
  expect_identical(tidyr::replace_na(df$a, 0), c(1, 0, 3, 0))
  expect_identical(nrow(tidyr::drop_na(df)), 1L)
  expect_identical(ncol(tidyr::pivot_wider(df, names_from = k, values_from = a)), 5L)
})
