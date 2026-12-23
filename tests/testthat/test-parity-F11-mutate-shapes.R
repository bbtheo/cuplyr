# mutate() expression shapes: vector literals, auto-naming, window functions on a scalar,
# `col = NULL`, and NA/NaN literals.

f11_df <- function() {
  tibble::tibble(x = 1:5, g = c(1, 1, 2, 2, 2))
}

# --- Vector literals, recycled like dplyr, native when ungrouped ---

test_that("F11: a length-n vector literal becomes a column on the GPU (eager and lazy)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f11_df()

  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = 1:5))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = c(2.5, NA, 0, -1, 1e10)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = c("a", "b", NA, "d", "e")))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = c(TRUE, NA, FALSE, TRUE, TRUE)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = as.Date("2020-01-01") + 0:4))
  # a later dot can use the uploaded column; replacing an existing column
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = 5:1, z = y + x))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, x = 5:1))
  # inlined constants (`!!`)
  v <- c(10L, 20L, 30L, 40L, 50L)
  expect_dplyr_both(df, function(d) dplyr::mutate(d, out = !!v))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, out = !!quote(1:5)))
  # .keep / .before still work with an uploaded column
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = 1:5, .before = 1))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = 1:5, .keep = "none"))
  # transmute
  expect_dplyr_both(df, function(d) dplyr::transmute(d, y = 1:5, x))
})

test_that("F11: setNames() vector literal keeps its values (names can't live on the GPU)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f11_df()

  for (lazy in c(FALSE, TRUE)) {
    gdf <- tbl_gpu(df, lazy = lazy)
    res <- collect(dplyr::mutate(gdf, y = setNames(1:5, letters[1:5])))
    expect_equal(unname(res$y), 1:5)
    expect_equal(names(res), c("x", "g", "y"))
  }
})

test_that("F11: 0-row input accepts a length-0 vector literal", {
  skip_if_no_gpu()
  df <- f11_df()[0, ]

  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = integer()))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = character()))
})

test_that("F11: a wrong-size vector literal raises dplyr's mutate error", {
  skip_if_no_gpu()
  df <- f11_df()

  for (lazy in c(FALSE, TRUE)) {
    gdf <- tbl_gpu(df, lazy = lazy)
    expect_error(
      collect(dplyr::mutate(gdf, y = 1:3)),
      "`y` must be size 5 or 1, not 3",
      fixed = TRUE, class = "dplyr:::mutate_error"
    )
    expect_error(
      collect(dplyr::mutate(gdf, y = !!(1:3))),
      "Inlined constant `y` must be size 5 or 1, not 3",
      fixed = TRUE, class = "dplyr:::mutate_error"
    )
    expect_error(
      collect(dplyr::transmute(gdf, y = 1:2)),
      class = "dplyr:::mutate_error"
    )
    gdf0 <- tbl_gpu(df[0, ], lazy = lazy)
    expect_error(
      collect(dplyr::mutate(gdf0, y = 1:2)),
      "`y` must be size 0 or 1, not 2",
      fixed = TRUE, class = "dplyr:::mutate_error"
    )
  }
})

test_that("F11: vector literals in grouped and .by mutate follow dplyr's per-group rules", {
  skip_if_no_gpu()
  df6 <- tibble::tibble(g = rep(1:2, each = 3), x = 1:6)

  # a call is evaluated per group: size must be the group size
  expect_dplyr_both(df6, function(d) dplyr::mutate(dplyr::group_by(d, g), y = 1:3))
  expect_dplyr_both(df6, function(d) dplyr::mutate(d, y = 1:3, .by = g))
  # an inlined constant is recycled against the whole table
  v6 <- 6:1
  expect_dplyr_both(df6, function(d) dplyr::mutate(dplyr::group_by(d, g), y = !!v6))

  df <- f11_df()
  for (lazy in c(FALSE, TRUE)) {
    gdf <- dplyr::group_by(tbl_gpu(df, lazy = lazy), g)
    expect_error(collect(dplyr::mutate(gdf, y = 1:5)), class = "dplyr:::mutate_error")
    expect_error(
      collect(dplyr::mutate(tbl_gpu(df, lazy = lazy), y = 1:5, .by = g)),
      class = "dplyr:::mutate_error"
    )
  }
})

test_that("F11: a vector literal nested inside an expression is elementwise", {
  skip_if_no_gpu()
  df <- f11_df()

  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = x + 1:5, z = y * 2))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = dplyr::if_else(x > 2, 1:5, 0L)))
})

test_that("F11: lazy plans keep a vector-literal mutate in place (no reordering across it)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f11_df()

  pipes <- list(
    function(d) dplyr::filter(dplyr::mutate(d, y = 1:5), x > 2),
    function(d) dplyr::filter(dplyr::mutate(d, y = 1:5), g == 2, x != 4),
    function(d) dplyr::mutate(dplyr::filter(d, x > 2), y = 1:3),
    function(d) dplyr::filter(dplyr::mutate(dplyr::mutate(d, a = x * 2), y = 5:1, z = a + y), g == 2),
    function(d) dplyr::mutate(dplyr::mutate(d, y = 1:5), y = y * 10L, w = y + x),
    function(d) dplyr::arrange(dplyr::mutate(d, y = c(3L, 1L, 5L, 2L, 4L)), y),
    function(d) dplyr::select(dplyr::mutate(d, y = 1:5), y),
    function(d) dplyr::summarise(dplyr::mutate(d, y = 1:5), s = sum(y)),
    function(d) dplyr::summarise(dplyr::group_by(dplyr::mutate(d, y = 1:5), g), s = sum(y))
  )
  for (p in pipes) {
    expect_dplyr_both(df, p)
  }
})

# --- `.data` pronoun auto-naming ---

test_that("F11: a bare .data$x / .data[[\"x\"]] dot is named x, without a warning", {
  skip_if_no_gpu()
  df <- f11_df()

  for (lazy in c(FALSE, TRUE)) {
    gdf <- tbl_gpu(df, lazy = lazy)
    expect_no_warning(res <- collect(dplyr::mutate(gdf, .data$x)))
    expect_named(res, c("x", "g"))
    expect_equal(res$x, df$x)
    expect_named(collect(dplyr::mutate(gdf, .data[["x"]])), c("x", "g"))
    expect_named(collect(dplyr::transmute(gdf, .data$x)), "x")
    expect_named(
      collect(dplyr::mutate(dplyr::group_by(gdf, g), .data$x)), c("x", "g")
    )
  }
})

test_that("F11: larger unnamed dots are named like dplyr (as_label)", {
  skip_if_no_gpu()
  df <- f11_df()

  suppressWarnings({
    expect_dplyr_both(df, function(d) dplyr::mutate(d, .data$x + 1))
    expect_dplyr_both(df, function(d) dplyr::mutate(d, .data$x * 2 + .data$g))
    expect_dplyr_both(df, function(d) dplyr::mutate(d, x + 100000000000))
    expect_dplyr_both(df, function(d) dplyr::transmute(d, x + 100000000000))
  })
})

# --- Window functions on a non-column scalar ---

test_that("F11: filter(dplyr::row_number(<scalar>) == k) broadcasts like dplyr (#781)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  z <- data.frame(a = c(1, 2, 3))
  b <- "a"

  expect_dplyr_both(z, function(d) dplyr::filter(d, dplyr::row_number(b) == 2))
  expect_dplyr_both(z, function(d) dplyr::filter(d, dplyr::row_number(b) == 1))
  df <- f11_df()
  expect_dplyr_both(df, function(d) dplyr::filter(dplyr::group_by(d, g), dplyr::row_number(b) == 1))
  expect_dplyr_both(df, function(d) dplyr::filter(dplyr::group_by(d, g), dplyr::min_rank(b) == 2))
})

test_that("F11: window functions over a scalar argument evaluate on the scalar", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f11_df()
  b <- "a"

  expect_dplyr_both(df, function(d) dplyr::mutate(
    d, r = dplyr::row_number(b), m = dplyr::min_rank(b), dr = dplyr::dense_rank(5), p = dplyr::percent_rank(b),
    cd = dplyr::cume_dist(b), nt = dplyr::ntile(b, 2)
  ))
  expect_dplyr_both(df, function(d) dplyr::mutate(
    d, cs = cumsum(2), cm = cummax(3), lg = dplyr::lag(5), ld = dplyr::lead(5), rn = dplyr::row_number(NA)
  ))
  expect_dplyr_both(df, function(d) dplyr::mutate(
    dplyr::group_by(d, g), r = dplyr::row_number(b), cs = cumsum(2), lg = dplyr::lag(5)
  ))
})

test_that("F11: a window call over a constant vector gives the vector result", {
  skip_if_no_gpu()
  df <- f11_df()

  expect_dplyr_both(df, function(d) dplyr::mutate(d, cs = cumsum(1:5)))
})

test_that("F11: window calls that read the data are not folded", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f11_df()

  expect_dplyr_both(df, function(d) dplyr::mutate(
    d, r = dplyr::row_number(), n = dplyr::n(), cs = cumsum(x), lg = dplyr::lag(x)
  ))
  expect_dplyr_both(df, function(d) dplyr::mutate(
    dplyr::group_by(d, g), r = dplyr::row_number(), lg = dplyr::lag(x, default = 0L)
  ))
  expect_dplyr_both(df, function(d) dplyr::filter(d, dplyr::row_number() == 2))
})

# --- `col = NULL` ---

test_that("F11: mutate(col = NULL) drops the column (eager and lazy)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f11_df()

  expect_dplyr_both(df, function(d) dplyr::mutate(d, x = NULL))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, zz = NULL))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, z = 1, z = NULL))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, z = 1, w = z + 1, z = NULL))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, x = NULL, x = 2))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = x + 1, z = y, y = NULL, .keep = "used"))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, x = c()))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::row_number(), x = NULL))

  dff <- tibble::tibble(f = factor(c("b", "a", "b")), x = 1:3)
  expect_dplyr_both(dff, function(d) dplyr::mutate(d, f = NULL))
})

test_that("F11: NULL then re-adding keeps the original location; .before/.after", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df4 <- tibble::tibble(x = 1, y = 2, z = 3, a = 4)

  expect_dplyr_both(df4, function(d) dplyr::mutate(dplyr::group_by(d, z), y = NULL, y = 3, .keep = "all"))
  expect_dplyr_both(df4, function(d) {
    dplyr::mutate(dplyr::group_by(d, z), b = a, y = NULL, y = 3, .keep = "used")
  })
  expect_dplyr_both(df4, function(d) {
    dplyr::mutate(dplyr::group_by(d, z), b = a, y = NULL, y = 3, .keep = "unused")
  })
  expect_dplyr_both(df4, function(d) {
    dplyr::mutate(dplyr::group_by(d, z), y = NULL, y = 3, .keep = "all", .before = x)
  })

  expect_dplyr_both(df4, function(d) dplyr::mutate(d, b = NULL, .before = 1))
  expect_dplyr_both(df4, function(d) dplyr::mutate(d, b = 1, b = NULL, .before = 1))
  expect_dplyr_both(df4, function(d) dplyr::mutate(d, b = NULL, b = 1, .before = 1))
  expect_dplyr_both(df4, function(d) dplyr::mutate(d, b = NULL, c = 1, .after = 2))
})

test_that("F11: NULL with groups and .by", {
  skip_if_no_gpu()
  df <- f11_df()

  withr::with_options(list(cuplyr.fallback = "error"), {
    expect_dplyr_both(df, function(d) dplyr::mutate(dplyr::group_by(d, g), x = NULL))
    expect_dplyr_both(df, function(d) dplyr::mutate(d, x = NULL, .by = g))
    expect_dplyr_both(df, function(d) dplyr::mutate(d, g = NULL, .by = g))
    expect_dplyr_both(df, function(d) dplyr::transmute(d, x = NULL, y = g))
    expect_dplyr_both(df, function(d) dplyr::transmute(dplyr::group_by(d, g), x = NULL))
  })

  # dplyr refuses to drop a grouping column of a grouped data frame
  expect_error(dplyr::mutate(dplyr::group_by(df, g), g = NULL))
  for (lazy in c(FALSE, TRUE)) {
    gdf <- dplyr::group_by(tbl_gpu(df, lazy = lazy), g)
    expect_error(collect(dplyr::mutate(gdf, g = NULL)), "`g`", fixed = TRUE)
  }
})

test_that("F11: a column set to NULL is not visible to later dots", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:2, y = 1:2)

  expect_error(dplyr::mutate(df, y = NULL, a = sum(y)), class = "dplyr:::mutate_error")
  for (lazy in c(FALSE, TRUE)) {
    gdf <- tbl_gpu(df, lazy = lazy)
    expect_error(collect(dplyr::mutate(gdf, y = NULL, a = sum(y))), "'y'|`y`")
    expect_error(collect(dplyr::mutate(dplyr::group_by(gdf, x), y = NULL, a = sum(y))), "'y'|`y`")
  }
})

test_that("F11: NULL drops survive lazy fusion and filter pushdown", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f11_df()

  expect_dplyr_both(df, function(d) {
    dplyr::mutate(dplyr::mutate(dplyr::mutate(d, a = x + 1), x = NULL), b = a * 2)
  })
  expect_dplyr_both(df, function(d) dplyr::filter(dplyr::mutate(d, x = NULL), g == 2))
  expect_dplyr_both(df, function(d) dplyr::filter(dplyr::mutate(d, y = x * 2, x = NULL), y > 4))
  expect_dplyr_both(df, function(d) dplyr::mutate(dplyr::mutate(d, x = NULL), x = g * 3))
})

# --- Column-free dots and scalar arguments ---

test_that("F11: a column-free dot is evaluated exactly once (RNG and side effects)", {
  skip_if_no_gpu()
  df <- f11_df()

  set.seed(1)
  expected <- dplyr::mutate(df, y = runif(1))$y
  expected_next <- runif(1)
  for (lazy in c(FALSE, TRUE)) {
    set.seed(1)
    res <- collect(dplyr::mutate(tbl_gpu(df, lazy = lazy), y = runif(1)))
    expect_equal(res$y, expected)
    expect_equal(runif(1), expected_next)

    set.seed(1)
    res <- collect(dplyr::transmute(tbl_gpu(df, lazy = lazy), y = runif(1)))
    expect_equal(res$y, expected)
    expect_equal(runif(1), expected_next)

    cnt <- 0
    f <- function() {
      cnt <<- cnt + 1
      1
    }
    collect(dplyr::mutate(tbl_gpu(df, lazy = lazy), y = f()))
    expect_equal(cnt, 1)
  }
})

test_that("F11: window calls over .env$ scalars fold even when the name is a column", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  dfb <- tibble::tibble(x = 1:5, b = c(1, 1, 2, 2, 2), k = 5:1)
  b <- "a"
  k <- 2

  expect_dplyr_both(dfb, function(d) dplyr::mutate(d, r = dplyr::row_number(.env$b), cs = cumsum(.env$k)))
  expect_dplyr_both(dfb, function(d) dplyr::mutate(d, r = dplyr::row_number(.env[["b"]])))
  expect_dplyr_both(dfb, function(d) dplyr::filter(d, dplyr::row_number(.env$b) == 2))
  # the column itself is still a real window input
  expect_dplyr_both(dfb, function(d) dplyr::mutate(d, r = dplyr::row_number(b), cs = cumsum(k)))
})

test_that("F11: aggregate functions over a scalar evaluate on the scalar", {
  skip_if_no_gpu()
  df <- f11_df()

  withr::with_options(list(cuplyr.fallback = "error"), {
    expect_dplyr_both(df, function(d) dplyr::mutate(
      d, s = sum(5), m = mean(5), mx = max(5), mn = min(5), md = median(5),
      nd = dplyr::n_distinct(5), fi = dplyr::first(5)
    ))
    expect_dplyr_both(df, function(d) dplyr::mutate(dplyr::group_by(d, g), s = sum(5), m = mean(5)))
    expect_dplyr_both(df, function(d) dplyr::filter(dplyr::group_by(d, g), sum(1) == 1))
  })
  # var()/sd() of one value is NA
  expect_dplyr_both(df, function(d) dplyr::mutate(d, v = var(5), sdv = sd(5)))
})

# cuplyr stores NaN as a missing value on the GPU (the upload path does the
# same), so a folded NaN collects as NA. Known divergence from dplyr's NaN;
# what matters is that it is missing, not 0 or a number.
test_that("F11: a folded NaN is missing (cuplyr's NaN-as-NA rule)", {
  skip_if_no_gpu()
  df <- f11_df()
  b <- "a"

  for (lazy in c(FALSE, TRUE)) {
    res <- collect(dplyr::mutate(tbl_gpu(df, lazy = lazy), p = dplyr::percent_rank(b)))
    expect_true(all(is.na(res$p)))
  }
})

test_that("F11: NULL for a missing column then re-adding it takes dplyr's position", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f11_df()

  expect_dplyr_both(df, function(d) dplyr::mutate(d, a = NULL, b = 1, a = 2))
  expect_dplyr_both(df, function(d) dplyr::transmute(d, a = NULL, b = 1, a = 2))
})

test_that("F11: .before/.after can't name a column dropped in the same call", {
  skip_if_no_gpu()
  df <- f11_df()

  expect_error(dplyr::mutate(df, x = NULL, y = 1, .before = x), "doesn't exist")
  for (lazy in c(FALSE, TRUE)) {
    gdf <- tbl_gpu(df, lazy = lazy)
    expect_error(collect(dplyr::mutate(gdf, x = NULL, y = 1, .before = x)), "doesn't exist")
    expect_error(collect(dplyr::mutate(gdf, x = NULL, y = 1, .after = x)), "doesn't exist")
  }
})

# --- Column-free sub-calls and NaN literals ---

test_that("F11: a column-free sub-call next to n() is evaluated exactly once", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:3)

  set.seed(1)
  expected <- dplyr::mutate(df, y = runif(1) + dplyr::n())$y
  expected_next <- runif(1)
  for (lazy in c(FALSE, TRUE)) {
    set.seed(1)
    res <- collect(dplyr::mutate(tbl_gpu(df, lazy = lazy), y = runif(1) + dplyr::n()))
    expect_equal(res$y, expected)
    expect_equal(runif(1), expected_next)

    cnt <- 0
    f <- function() {
      cnt <<- cnt + 1
      1
    }
    collect(dplyr::mutate(tbl_gpu(df, lazy = lazy), y = f() + dplyr::n()))
    expect_equal(cnt, 1)
  }
})

test_that("F11: comparisons with a NaN literal are NA; a NaN value is missing", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2, NA))

  expect_dplyr_both(df, function(d) dplyr::filter(d, x != NaN))
  expect_dplyr_both(df, function(d) dplyr::filter(d, x == NaN | x > 1))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, eq = x == NaN, ne = x != NaN, gt = x > NaN))
  for (lazy in c(FALSE, TRUE)) {
    res <- collect(dplyr::mutate(tbl_gpu(df, lazy = lazy), ie = dplyr::if_else(x > 1, NaN, x)))
    expect_identical(is.na(res$ie), c(FALSE, TRUE, TRUE))
  }
  # a NaN literal in a value position must behave as missing downstream
  # (is.na(), comparisons, coalesce(), filter row counts), as dplyr's NaN does
  expect_dplyr_both(df, function(d) dplyr::mutate(
    d, r = dplyr::if_else(x > 1, NaN, x), m = is.na(r), m1 = is.na(dplyr::if_else(x > 1, NaN, x)),
    g = r > 0, g1 = dplyr::if_else(x > 1, NaN, x) > 0, c0 = dplyr::coalesce(r, 0)
  ))
  expect_dplyr_both(df, function(d) dplyr::filter(d, !is.na(dplyr::if_else(x > 1, NaN, x))))
  expect_dplyr_both(df, function(d) dplyr::filter(d, !(dplyr::if_else(x > 1, NaN, x) > 0)))
  expect_dplyr_both(df, function(d) dplyr::filter(d, !(dplyr::case_when(x > 1 ~ NaN, .default = x) >= 0)))
})

# --- NA_character_ literals ---

# An NA_character_ scalar literal is a null string on the GPU, not the text "NA".

f11na_df <- function() {
  tibble::tibble(x = 1:5, g = c(1, 1, 2, 2, 2), s = c("p", NA, "q", "r", "s"))
}

test_that("F11-a2: bare NA_character_ in mutate() is missing, not \"NA\"", {
  skip_if_no_gpu()
  df <- f11na_df()

  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = NA_character_))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = NA_character_, n = is.na(y)))
  expect_dplyr_both(df, function(d) dplyr::mutate(dplyr::group_by(d, g), y = NA_character_))
  expect_dplyr_both(df[0, ], function(d) dplyr::mutate(d, y = NA_character_))

  # the collected value is a real NA
  out <- tibble::as_tibble(dplyr::collect(dplyr::mutate(tbl_gpu(df), y = NA_character_)))
  expect_true(all(is.na(out$y)))
  expect_false(any(out$y == "NA", na.rm = TRUE))
})

test_that("F11-a2: NA_character_ as an if_else()/case_when()/coalesce() branch is missing", {
  skip_if_no_gpu()
  df <- f11na_df()

  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = dplyr::if_else(x > 2, "a", NA_character_)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = dplyr::if_else(x > 2, NA_character_, s)))
  expect_dplyr_both(df, function(d) dplyr::mutate(
    d, y = dplyr::case_when(x == 1 ~ "one", x == 2 ~ "two", .default = NA_character_)
  ))
  expect_dplyr_both(df, function(d) dplyr::mutate(
    d, y = dplyr::case_when(x < 3 ~ NA_character_, .default = s)
  ))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = dplyr::coalesce(s, NA_character_)))
  # downstream null semantics: is.na() and filter() see the missing values
  expect_dplyr_both(df, function(d) dplyr::filter(
    dplyr::mutate(d, y = dplyr::if_else(x > 2, "a", NA_character_)), is.na(y)
  ))
  expect_dplyr_both(df, function(d) dplyr::mutate(
    dplyr::group_by(d, g), y = dplyr::if_else(x > 2, "a", NA_character_)
  ))
})

test_that("F11-a2: lag()/lead() of a character scalar fill with NA, not \"NA\"", {
  skip_if_no_gpu()
  df <- f11na_df()
  b <- "a"

  expect_dplyr_both(df, function(d) dplyr::mutate(d, l = dplyr::lag(b), r = dplyr::lead("a")))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, l = dplyr::lag(b, 2), r = dplyr::lead(b, 3)))
  expect_dplyr_both(df, function(d) dplyr::mutate(
    dplyr::group_by(d, g), l = dplyr::lag(b), r = dplyr::lead("a")
  ))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = dplyr::if_else(x > 2, dplyr::lag(b), "z")))
  expect_dplyr_both(df, function(d) dplyr::filter(d, is.na(dplyr::lag(b))))
  expect_dplyr_both(df, function(d) dplyr::summarise(
    dplyr::mutate(d, l = dplyr::lag(b)), k = sum(is.na(l))
  ))
})

test_that("F11-a2: comparing a string column with an NA_character_ literal gives NA (round-1 B7)", {
  skip_if_no_gpu()
  df <- f11na_df()
  b <- "a"

  # folded lag()/lead() of a character scalar, both operand orders
  expect_dplyr_both(df, function(d) dplyr::mutate(
    d, y = s == dplyr::lag(b), z = dplyr::lead("a") != s,
    w = dplyr::if_else(s == dplyr::lag(b), "eq", "ne")
  ))
  expect_dplyr_both(df, function(d) dplyr::filter(d, s != dplyr::lag(b)))
  expect_dplyr_both(df, function(d) dplyr::filter(dplyr::group_by(d, g), s != dplyr::lag(b)))
  # bare NA_character_ literal, every comparison operator and both sides
  expect_dplyr_both(df, function(d) dplyr::filter(d, s != NA_character_))
  expect_dplyr_both(df, function(d) dplyr::filter(dplyr::group_by(d, g), s == NA_character_))
  expect_dplyr_both(df, function(d) dplyr::mutate(
    d, a = NA_character_ == s, b2 = s < NA_character_, c = s >= NA_character_
  ))
  expect_dplyr_both(df, function(d) dplyr::filter(d, s < NA_character_ | x > 4))
  # %in% with a missing string keeps matching missing rows (no regression)
  expect_dplyr_both(df, function(d) dplyr::filter(d, s %in% NA_character_))
  expect_dplyr_both(df, function(d) dplyr::filter(d, s %in% c("p", NA_character_)))
})

test_that("NaN literals under comparison-like ops are NA, as in R", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- tibble::tibble(
    x = c(1, 2, NA), i = c(1L, 2L, NA),
    d = as.Date("2020-01-01") + c(0, 1, NA)
  )
  expect_dplyr_both(df, function(d) {
    dplyr::mutate(d,
      b = dplyr::between(x, 0, NaN),
      nr = dplyr::near(x, NaN),
      cw = dplyr::case_when(x > NaN ~ "a", .default = "z"),
      ie = dplyr::if_else(x == NaN, 1, 2),
      ii = i > NaN,
      dd = d > NaN,
      ar = (x + NaN) > 0,
      ar2 = abs(x * NaN - 1) <= 3,
      v = x + NaN
    )
  })
  expect_same_as_dplyr(df, function(d) dplyr::filter(d, (x - NaN) < 5 | is.na(x)))
  expect_same_as_dplyr_lazy(df, function(d) dplyr::filter(d, dplyr::between(x, NaN, 5)))
})
