# F82: the subscript of `.env[[s]]` / `.data[[s]]` is evaluated before the name
# is used. dplyr (rlang 1.2) evaluates `s` in the data mask, so a column named
# like the subscript variable shadows the environment; rlang's capture already
# injects `.data[[s]]` subscripts written in a verb call, so only an injected
# raw expression reaches the parser with a non-literal `.data` subscript.
# Every pipeline below has a decoy: reading `.env$k` instead of `.env[[k]]`
# gives a value that is valid but different.

f82_df <- tibble::tibble(
  s = c("k", "hello", "zz", NA, "zz"),
  x = c(1, 5, 10, NA, 3),
  b = c(2L, 3L, 4L, 5L, 6L),
  g = c(1L, 1L, 2L, 2L, 2L)
)

# what `.env[["hello"]]` and `.env[["lim"]]` are
hello <- "zz"
lim <- 4

# a function the GPU can't run: its dot sends the call to dplyr
twice <- function(v) v * 2

# --- .env[[<symbol>]] ---------------------------------------------------------

test_that("F82: filter() reads .env[[k]] as the variable k names", {
  skip_if_no_gpu()
  k <- "hello"
  expect_dplyr_both(f82_df, function(d) filter(d, s == .env[[k]]))
  expect_dplyr_both(f82_df, function(d) filter(d, s != .env[[k]] | is.na(s)))
  expect_dplyr_both(f82_df, function(d) filter(d, x > 2, s == .env[[k]]))
  expect_dplyr_both(f82_df, function(d) filter_out(d, s == .env[[k]]))
  expect_dplyr_both(f82_df, function(d) filter(group_by(d, g), s == .env[[k]]))
  expect_dplyr_both(f82_df, function(d) filter(d, s == .env[[k]], .by = g))
})

test_that("F82: a column-free filter() predicate reads .env[[k]] correctly", {
  skip_if_no_gpu()
  k <- "hello"
  expect_dplyr_both(f82_df, function(d) filter(d, .env[[k]] == "zz"))
  expect_dplyr_both(f82_df, function(d) filter_out(d, .env[[k]] == "zz"))
})

test_that("F82: mutate() reads .env[[k]] as the variable k names", {
  skip_if_no_gpu()
  k <- "hello"
  nm <- "lim"
  expect_dplyr_both(f82_df, function(d) mutate(d, y = s == .env[[k]]))
  expect_dplyr_both(f82_df, function(d) mutate(d, y = paste0(s, .env[[k]])))
  expect_dplyr_both(f82_df, function(d) mutate(d, y = dplyr::if_else(s == .env[[k]], x, -1)))
  expect_dplyr_both(f82_df, function(d) mutate(d, y = x + .env[[nm]]))
  expect_dplyr_both(f82_df, function(d) mutate(d, y = .env[[k]]))
  expect_dplyr_both(f82_df, function(d) mutate(group_by(d, g), y = s == .env[[k]]))
  expect_dplyr_both(f82_df, function(d) transmute(d, y = x * .env[[nm]]))
})

test_that("F82: summarise() reads .env[[k]] as the variable k names", {
  skip_if_no_gpu()
  k <- "hello"
  nm <- "lim"
  expect_dplyr_both(f82_df, function(d) summarise(d, n = sum(s == .env[[k]], na.rm = TRUE)))
  expect_dplyr_both(f82_df, function(d) summarise(d, m = max(x + .env[[nm]], na.rm = TRUE)))
  expect_dplyr_both(f82_df, function(d) summarise(group_by(d, g), n = sum(s == .env[[k]], na.rm = TRUE)),
                    arrange_by = "g")
})

test_that("F82: arrange() and group_by() read .env[[k]] as the variable k names", {
  skip_if_no_gpu()
  k <- "hello"
  nm <- "lim"
  expect_dplyr_both(f82_df, function(d) arrange(d, desc(s == .env[[k]]), x))
  expect_dplyr_both(f82_df, function(d) arrange(d, abs(x - .env[[nm]])))
  expect_dplyr_both(f82_df, function(d) summarise(group_by(d, z = s == .env[[k]]), n = n()), arrange_by = "z")
  expect_dplyr_both(f82_df, function(d) count(group_by(d, z = x > .env[[nm]])), arrange_by = "z")
})

test_that("F82: a computed .env[[<call>]] subscript is evaluated", {
  skip_if_no_gpu()
  expect_dplyr_both(f82_df, function(d) filter(d, s == .env[[paste0("hel", "lo")]]))
  expect_dplyr_both(f82_df, function(d) filter(d, s == .env[[tolower("HELLO")]]))
  expect_dplyr_both(f82_df, function(d) mutate(d, y = s == .env[[paste0("hel", "lo")]]))
  expect_dplyr_both(f82_df, function(d) mutate(d, y = x + .env[[sprintf("l%sm", "i")]]))
  expect_dplyr_both(f82_df, function(d) summarise(d, n = sum(s == .env[[tolower("HELLO")]], na.rm = TRUE)))
})

test_that("F82: literal .env[['name']] and .env$name still read the environment", {
  skip_if_no_gpu()
  df <- dplyr::mutate(f82_df, lim = c(100, 100, 100, 100, 100))
  expect_dplyr_both(df, function(d) filter(d, x > .env[["lim"]]))
  expect_dplyr_both(df, function(d) filter(d, x > .env$lim))
  expect_dplyr_both(df, function(d) mutate(d, y = x + .env[["lim"]], z = x + lim))
  # the subscript variable is not a column: it reads the environment
  nm <- "lim"
  expect_dplyr_both(df, function(d) mutate(d, y = x + .env[[nm]]))
})

# --- .data[[<symbol>]] --------------------------------------------------------

test_that("F82: .data[[nm]] reads the column nm names, not a column called nm", {
  skip_if_no_gpu()
  df <- dplyr::mutate(f82_df, nm = c(50L, 40L, 30L, 20L, 10L))
  nm <- "b"
  expect_dplyr_both(df, function(d) filter(d, .data[[nm]] > 3))
  expect_dplyr_both(df, function(d) mutate(d, y = .data[[nm]] * 2L))
  expect_dplyr_both(df, function(d) summarise(d, t = sum(.data[[nm]])))
  expect_dplyr_both(df, function(d) summarise(group_by(d, g), t = sum(.data[[nm]])), arrange_by = "g")
  expect_dplyr_both(df, function(d) arrange(d, desc(.data[[nm]])))
  expect_dplyr_both(df, function(d) summarise(group_by(d, .data[[nm]]), n = n()), arrange_by = "b")
  expect_dplyr_both(df, function(d) mutate(d, across(x, ~ .x + .data[[nm]])))
})

test_that("F82: an injected raw .data[[k]] evaluates k before reading the column", {
  skip_if_no_gpu()
  k <- "x"
  expect_dplyr_both(f82_df, function(d) filter(d, !!rlang::new_quosure(quote(.data[[k]] > 2), environment())))
  expect_dplyr_both(f82_df, function(d) mutate(d, z = !!quote(.data[[k]] * 2)))
  expect_dplyr_both(f82_df, function(d) summarise(d, z = sum(!!quote(.data[[k]]), na.rm = TRUE)))
  expect_dplyr_both(f82_df, function(d) arrange(d, !!quote(desc(.data[[k]]))))
})

# --- errors -------------------------------------------------------------------

test_that("F82: an invalid .env subscript gives dplyr's error", {
  skip_if_no_gpu()
  expect_dplyr_error(f82_df, function(d) filter(d, x > .env[[1]]))
  expect_dplyr_error(f82_df, function(d) filter(d, s == .env[[NA_character_]]))
  expect_dplyr_error(f82_df, function(d) mutate(d, y = x + .env[[NA]]))
  expect_dplyr_error(f82_df, function(d) mutate(d, y = .env[[1]]))
  expect_dplyr_error(f82_df, function(d) mutate(d, y = x + .env[[c("a", "b")]]))
  expect_dplyr_error(f82_df, function(d) summarise(d, y = sum(x + .env[[1]])))
  expect_dplyr_error(f82_df, function(d) arrange(d, x + .env[[1]]))
})

test_that("F82: a .env subscript naming a missing variable gives dplyr's error", {
  skip_if_no_gpu()
  zz <- "nope_f82_var"
  expect_dplyr_error(f82_df, function(d) filter(d, x > .env[[zz]]))
  expect_dplyr_error(f82_df, function(d) mutate(d, y = x + .env[[zz]]))
  expect_dplyr_error(f82_df, function(d) mutate(d, y = x + .env[[nope_f82_subscript]]))
  expect_dplyr_error(f82_df, function(d) summarise(d, y = max(x + .env[[zz]])))
})

test_that("F82: a .env subscript that is a column reads the column (dplyr's error)", {
  skip_if_no_gpu()
  # the variable `s` would be a valid name; the column `s` shadows it
  s <- "hello"
  expect_dplyr_error(f82_df, function(d) mutate(d, y = x + .env[[s]]))
  expect_dplyr_error(f82_df, function(d) filter(d, .env[[s]] == "zz"))
  expect_dplyr_error(f82_df, function(d) mutate(d, y = paste0(s, .env[[s]])))
})

test_that("F82: an invalid .data subscript gives dplyr's error", {
  skip_if_no_gpu()
  expect_dplyr_error(f82_df, function(d) mutate(d, y = .data[[1]] + 1))
  expect_dplyr_error(f82_df, function(d) filter(d, .data[[1]] > 0))
  expect_dplyr_error(f82_df, function(d) mutate(d, y = .data[[NA_character_]]))
  # an injected raw subscript that is a column: dplyr reads the column
  s <- "x"
  expect_dplyr_error(f82_df, function(d) mutate(d, y = !!quote(.data[[s]] + 1)))
})

# --- an injected raw .data[[k]] on the CPU route -------------------------------

test_that("F82: an injected raw .data[[k]] works when the call runs in dplyr", {
  skip_if_no_gpu()
  k <- "x"
  expect_dplyr_both(f82_df, function(d) summarise(d, n = n(), z = sum(!!quote(.data[[k]]), na.rm = TRUE)))
  expect_dplyr_both(f82_df, function(d) {
    summarise(d, z = sum(!!quote(.data[[k]]), na.rm = TRUE), w = sum(twice(x), na.rm = TRUE))
  })
  expect_dplyr_both(f82_df, function(d) {
    summarise(group_by(d, g), z = sum(!!quote(.data[[k]]), na.rm = TRUE), w = sum(twice(x), na.rm = TRUE))
  }, arrange_by = "g")
  expect_dplyr_both(f82_df, function(d) transmute(d, z = !!quote(.data[[k]] * 2), w = twice(x)))
  expect_dplyr_both(f82_df, function(d) mutate(d, z = !!quote(.data[[k]] * 2), w = twice(x)))
  expect_dplyr_both(f82_df, function(d) arrange(d, !!quote(twice(.data[[k]]))))
  expect_dplyr_both(f82_df, function(d) summarise(group_by(d, z = !!quote(twice(.data[[k]]))), n = n()),
                    arrange_by = "z")
  expect_dplyr_both(f82_df, function(d) reframe(d, z = !!quote(twice(.data[[k]]))))
  expect_dplyr_both(f82_df, function(d) distinct(d, z = !!quote(twice(.data[[k]]))))
  expect_dplyr_both(f82_df, function(d) count(d, z = !!quote(twice(.data[[k]]))), arrange_by = "z")
  expect_dplyr_both(f82_df, function(d) summarise(group_by(d, z = !!quote(.data[[k]] + 1L)), n = n()),
                    arrange_by = "z")
})

test_that("F82: an injected raw .data[[s]] whose subscript is a column gives dplyr's error on the CPU route", {
  skip_if_no_gpu()
  s <- "x"
  expect_dplyr_error(f82_df, function(d) summarise(d, n = n(), z = sum(!!quote(.data[[s]]))))
  expect_dplyr_error(f82_df, function(d) transmute(d, z = !!quote(.data[[s]] * 2), w = twice(x)))
  expect_dplyr_error(f82_df, function(d) arrange(d, !!quote(twice(.data[[s]]))))
})

test_that("F82: a CPU-route error names the dot as dplyr does", {
  skip_if_no_gpu()
  s <- "x"
  # (`s` is also a column, so the subscript is dplyr's error; its label must
  # not be a rewritten call)
  for (lazy in c(FALSE, TRUE)) {
    # (outside expect_error(), which would inject the `!!` itself)
    got <- tryCatch(
      collect(filter(tbl_gpu(f82_df, lazy = lazy), !!quote(.data[[s]] > 2), twice(x) > 0)),
      error = identity
    )
    expect_s3_class(got, "error")
    expect_match(conditionMessage(got), ".data[[s]] > 2", fixed = TRUE)
  }
})

# --- routes that rebuild the call ----------------------------------------------

test_that("F82: a raw .data[[k]] in count()/tally()/add_count() wt reads the quosure's k", {
  skip_if_no_gpu()
  # a same-named variable outside the pipeline names another column
  k <- "b"
  expect_dplyr_both(f82_df, function(d) { k <- "x"; count(d, wt = !!quote(.data[[k]])) })
  expect_dplyr_both(f82_df, function(d) { k <- "x"; count(d, g, wt = !!quote(.data[[k]])) }, arrange_by = "g")
  expect_dplyr_both(f82_df, function(d) { k <- "x"; count(d, z = twice(g), wt = !!quote(.data[[k]])) },
                    arrange_by = "z")
  expect_dplyr_both(f82_df, function(d) { k <- "x"; tally(group_by(d, g), wt = !!quote(.data[[k]])) },
                    arrange_by = "g")
  expect_dplyr_both(f82_df, function(d) { k <- "x"; add_count(d, g, wt = !!quote(.data[[k]])) })
  expect_dplyr_both(f82_df, function(d) { k <- "x"; add_tally(d, wt = !!quote(.data[[k]])) })
})

test_that("F82: a raw .data[[k]] in slice_min()/slice_max()/slice_sample() reads the quosure's k", {
  skip_if_no_gpu()
  k <- "b"
  expect_dplyr_both(f82_df, function(d) { k <- "x"; slice_min(d, !!quote(twice(.data[[k]])), n = 2) })
  expect_dplyr_both(f82_df, function(d) { k <- "x"; slice_max(d, !!quote(.data[[k]]), n = 2) })
  expect_dplyr_both(f82_df, function(d) { k <- "x"; slice_min(group_by(d, g), !!quote(.data[[k]]), n = 1) })
  df2 <- dplyr::mutate(f82_df, w = c(0, 0, 1, 0, 0), x = c(1, 0, 0, 0, 0))
  # all the weight on one row: the row the weights name is the only one drawn
  expect_dplyr_both(df2, function(d) { k <- "w"; slice_sample(d, n = 1, weight_by = !!quote(.data[[k]])) })
})

test_that("F82: an unnamed raw .data[[k]] dot on the CPU route keeps dplyr's name", {
  skip_if_no_gpu()
  k <- "x"
  # (cuplyr's own "Unnamed mutate expression" warning is not under test here)
  suppressWarnings(expect_dplyr_both(f82_df, function(d) mutate(d, !!quote(.data[[k]] * 2), w = twice(x))))
  suppressWarnings(expect_dplyr_both(f82_df, function(d) transmute(d, !!quote(.data[[k]] * 2), w = twice(x))))
  expect_dplyr_both(f82_df, function(d) summarise(d, n = n(), !!quote(sum(.data[[k]], na.rm = TRUE))))
  expect_dplyr_both(f82_df, function(d) reframe(d, !!quote(twice(.data[[k]]))))
  expect_dplyr_both(f82_df, function(d) distinct(d, !!quote(twice(.data[[k]]))))
  expect_dplyr_both(f82_df, function(d) count(d, !!quote(twice(.data[[k]]))), arrange_by = "twice(.data[[k]])")
  expect_dplyr_both(f82_df, function(d) summarise(group_by(d, !!quote(twice(.data[[k]]))), n = n()),
                    arrange_by = "twice(.data[[k]])")
})

test_that("F82: a raw .data[[k]] in filter()/filter_out()/sample_n()/arrange() reads the quosure's k", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 5, 10, NA, 3), g = c(5L, 4L, 3L, 2L, 1L), w = c(0, 0, 1, 0, 0))
  k <- "g"
  expect_dplyr_both(df, function(d) { k <- "x"; filter(d, !!quote(.data[[k]] > 2), twice(x) > 0) })
  expect_dplyr_both(df, function(d) { k <- "x"; filter_out(d, !!quote(.data[[k]] > 2), twice(x) > 100) })
  expect_dplyr_both(df, function(d) { k <- "w"; sample_n(d, 1, weight = !!quote(.data[[k]])) })
  expect_dplyr_both(df, function(d) { k <- "w"; sample_frac(d, 0.2, weight = !!quote(.data[[k]])) })
  expect_dplyr_both(df, function(d) { k <- "x"; arrange(d, !!quote(twice(.data[[k]]))) })
})

test_that("F82: a raw .data[[k]] count() weight stays native", {
  skip_if_no_gpu()
  k <- "b"
  expect_dplyr_native(f82_df, function(d) { k <- "x"; count(d, wt = !!quote(.data[[k]])) })
  expect_dplyr_native(f82_df, function(d) { k <- "x"; tally(group_by(d, g), wt = !!quote(.data[[k]])) },
                      arrange_by = "g")
})

# --- names written in `...` ---------------------------------------------------
# A CPU route splices the captured dots directly, so dplyr's own checks of the
# names written in `...` run at the cuplyr method's entry instead. dplyr checks
# written names only: a name spliced with `!!!` reaches its capture and is a
# column.

test_that("F82: slice() rejects named `...` like dplyr, native and CPU route", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 2), x = c(1, 2))
  expect_dplyr_error(df, function(d) slice(d, 1, foo = g))
  expect_dplyr_error(df, function(d) slice(d, 1, foo = 1))
  expect_dplyr_error(df, function(d) slice(group_by(d, g), 1, foo = g))
})

test_that("F82: transmute() rejects .keep/.before/.after like dplyr, native and CPU route", {
  skip_if_no_gpu()
  expect_dplyr_error(f82_df, function(d) transmute(d, y = twice(x), .keep = "all"))
  expect_dplyr_error(f82_df, function(d) transmute(d, y = twice(x), .before = x))
  expect_dplyr_error(f82_df, function(d) transmute(d, y = twice(x), .after = x))
  expect_dplyr_error(f82_df, function(d) transmute(d, y = x * 2, .keep = "all"))
  expect_dplyr_error(f82_df, function(d) transmute(d, y = x * 2, .before = x))
})

test_that("F82: group_by()/count()/add_count() reject `add`, `.dots` and `.add` dots as dplyr does", {
  skip_if_no_gpu()
  expect_dplyr_error(f82_df, function(d) group_by(d, add = g))
  expect_dplyr_error(f82_df, function(d) group_by(d, .dots = g))
  expect_dplyr_error(f82_df, function(d) group_by(d, add = g, .dots = x))
  expect_dplyr_error(f82_df, function(d) count(d, add = g))
  expect_dplyr_error(f82_df, function(d) count(d, add = twice(g)))
  expect_dplyr_error(f82_df, function(d) count(d, .dots = g))
  expect_dplyr_error(f82_df, function(d) count(d, .dots = twice(g)))
  expect_dplyr_error(f82_df, function(d) count(group_by(d, g), add = x))
  expect_dplyr_error(f82_df, function(d) add_count(d, add = g))
  expect_dplyr_error(f82_df, function(d) add_count(d, add = twice(g)))
  expect_dplyr_error(f82_df, function(d) add_count(d, .dots = twice(g)))
  # `.add` matches the argument of dplyr's own group_by() call
  expect_dplyr_error(f82_df, function(d) count(d, .add = g))
  expect_dplyr_error(f82_df, function(d) count(d, .add = twice(g)))
  expect_dplyr_error(f82_df, function(d) add_count(d, .add = g))
  expect_dplyr_error(f82_df, function(d) add_count(d, .add = twice(g)))
})

test_that("F82: a dot name spliced with !!! is a column, as in dplyr", {
  skip_if_no_gpu()
  expect_dplyr_both(f82_df, function(d) count(d, !!!list(add = rlang::quo(g))))
  expect_dplyr_both(f82_df, function(d) count(d, !!!list(add = rlang::quo(twice(g)))))
  expect_dplyr_both(f82_df, function(d) count(d, !!!list(.add = rlang::quo(g))))
  expect_dplyr_both(f82_df, function(d) add_count(d, !!!list(add = rlang::quo(twice(g)))))
  expect_dplyr_both(f82_df, function(d) summarise(group_by(d, !!!list(add = rlang::quo(g))), n = dplyr::n()))
  expect_dplyr_both(f82_df, function(d) transmute(d, !!!list(.keep = rlang::quo(x))))
  expect_dplyr_both(f82_df, function(d) transmute(d, !!!list(.before = rlang::quo(twice(x)))))
  expect_dplyr_both(f82_df, function(d) slice(d, !!!list(foo = 2)))
  expect_dplyr_both(f82_df, function(d) slice(d, !!!list(foo = rlang::quo(dplyr::n()))))
})

test_that("F82: transmute(), slice() and count() check names before running a dot", {
  skip_if_no_gpu()
  calls <- 0L
  bump <- function() {
    calls <<- calls + 1L
    calls
  }
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f82_df, lazy = lazy)
    expect_error(transmute(gt, y = bump(), .after = x), "`.after` argument")
    expect_error(slice(gt, bump(), foo = 1), class = "rlib_error_dots_named")
    expect_error(count(gt, z = bump(), add = g), class = "lifecycle_error_deprecated")
  }
  expect_identical(calls, 0L)
})
