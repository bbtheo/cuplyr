# #317, round 2: cuplyr.sorted_min_rows takes exactly one number (or the digits of
# the environment variable). The acceptance file checks the valid values and the
# strings "abc", "-1" and "2.5"; these are the shapes as.numeric() would coerce
# to a threshold by accident: TRUE, a vector, a factor.
#
# No GPU: the option is read through the registry, no binding is loaded.

p317o_clean <- function(env = parent.frame()) {
  withr::local_options(cuplyr.sorted_min_rows = NULL, .local_envir = env)
  withr::local_envvar(CUPLYR_SORTED_MIN_ROWS = NA, .local_envir = env)
  rm(list = ls(cuplyr_opt_state, all.names = TRUE), envir = cuplyr_opt_state)
}

# The option's value and the warning classes raised reading it.
p317o_read <- function(value) {
  warns <- character()
  got <- withCallingHandlers(
    {
      options(cuplyr.sorted_min_rows = value)
      cuplyr_opt("sorted_min_rows")
    },
    warning = function(w) {
      warns <<- c(warns, class(w)[[1]])
      invokeRestart("muffleWarning")
    }
  )
  list(value = got, warns = warns)
}

test_that("#317: cuplyr.sorted_min_rows accepts one whole number, as a number or as digits", {
  p317o_clean()
  for (ok in list(0, 0L, 25, 7L, "0", "250", " 12 ")) {
    rm(list = ls(cuplyr_opt_state, all.names = TRUE), envir = cuplyr_opt_state)
    r <- p317o_read(ok)
    expect_identical(r$warns, character(), info = deparse(ok))
    expect_identical(r$value, as.numeric(trimws(ok)), info = deparse(ok))
  }
})

test_that("#317: cuplyr.sorted_min_rows refuses a logical, a vector or a factor and keeps the defaults", {
  p317o_clean()
  bad <- list(
    TRUE,
    FALSE,
    c(0, 5e6),
    c("0", "7"),
    factor("7"),
    list(3),
    integer(),
    NA_integer_,
    Inf,
    -1,
    2.5,
    "abc"
  )
  for (v in bad) {
    rm(list = ls(cuplyr_opt_state, all.names = TRUE), envir = cuplyr_opt_state)
    r <- p317o_read(v)
    label <- paste(deparse(v), collapse = " ")
    # unset-like values (NA, an empty vector) fall back silently, the rest warns
    unset_like <- length(v) == 0L || (length(v) == 1L && is.na(v))
    expect_true(is.na(r$value), info = label)
    if (!unset_like) {
      expect_identical(r$warns, "cuplyr_warning_invalid_option", info = label)
    }
  }
})
