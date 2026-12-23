# multiple=/relationship=/unmatched=: check_join_cardinality() (R/join.R) must
# raise dplyr's conditions (class and text), and multiple= must keep dplyr's
# rows.

# The first error or (muffled) warning `expr` signals. No call here gives both.
capture_join_condition <- function(expr) {
  warning_cnd <- NULL
  error_cnd <- tryCatch(
    withCallingHandlers(
      {
        expr
        NULL
      },
      warning = function(w) {
        warning_cnd <<- w
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) e
  )
  if (!is.null(error_cnd)) error_cnd else warning_cnd
}

# The conditions of `join_fn(x, y, ...)` on the GPU and in dplyr.
join_conditions <- function(left_df, right_df, join_fn, ...) {
  list(
    cuplyr = capture_join_condition(
      collect(join_fn(tbl_gpu(left_df), tbl_gpu(right_df), ...))
    ),
    dplyr = capture_join_condition(join_fn(left_df, right_df, ...))
  )
}

# The GPU join signals dplyr's condition: same class vector, same message.
# Both texts are pinned in the snapshot.
expect_join_condition_matches_dplyr <- function(left_df, right_df, join_fn, ...) {
  cnds <- join_conditions(left_df, right_df, join_fn, ...)
  cu_cnd <- cnds$cuplyr
  dp_cnd <- cnds$dplyr

  expect_false(is.null(dp_cnd), info = "dplyr oracle raised no condition -- test fixture is wrong")
  expect_false(is.null(cu_cnd), info = "cuplyr raised no condition")

  expect_identical(class(cu_cnd), class(dp_cnd))
  expect_identical(rlang::cnd_message(cu_cnd), rlang::cnd_message(dp_cnd))

  expect_snapshot({
    cat("dplyr:\n")
    cat(rlang::cnd_message(dp_cnd), "\n")
    cat("cuplyr:\n")
    cat(rlang::cnd_message(cu_cnd), "\n")
  })

  invisible(cnds)
}

expect_no_join_condition <- function(...) {
  cnds <- join_conditions(...)
  expect_null(cnds$dplyr)
  expect_null(cnds$cuplyr)
}

dup_x <- data.frame(a = c(1, 1, 3))
dup_y <- data.frame(a = c(1, 1, 3))
unique_key <- data.frame(a = c(1, 2, 3))
mutating_joins <- list(dplyr::left_join, dplyr::inner_join, dplyr::full_join, dplyr::right_join)

# Many-to-many warning

test_that("many-to-many auto-warning matches dplyr exactly", {
  skip_if_no_gpu()
  expect_join_condition_matches_dplyr(
    data.frame(a = c(9, 9, 1, 1, 2)), data.frame(a = c(9, 3, 1, 1, 1)),
    dplyr::left_join, by = "a"
  )
})

test_that("many-to-many auto-warning fires for every mutating equi join type", {
  skip_if_no_gpu()
  for (join_fn in mutating_joins) {
    cnds <- join_conditions(data.frame(a = c(1, 1, 2)), dup_y, join_fn, by = "a")
    expect_s3_class(cnds$cuplyr, "dplyr_warning_join_relationship_many_to_many")
  }
})

test_that("many-to-many auto-warning does NOT fire when multiple != 'all'", {
  skip_if_no_gpu()
  for (m in c("first", "last", "any")) {
    expect_no_join_condition(data.frame(a = c(1, 1, 2)), dup_y, dplyr::left_join,
                             by = "a", multiple = m)
  }
})

test_that("relationship = 'many-to-many' silences the auto-warning (both dplyr and cuplyr)", {
  skip_if_no_gpu()
  expect_no_join_condition(data.frame(a = c(1, 1, 2)), dup_y, dplyr::left_join,
                           by = "a", relationship = "many-to-many")
})

# relationship= violations

test_that("relationship = 'one-to-one' violation (y-side duplicate) matches dplyr", {
  skip_if_no_gpu()
  expect_join_condition_matches_dplyr(unique_key, dup_y, dplyr::left_join, by = "a",
                                      relationship = "one-to-one")
})

test_that("relationship = 'one-to-one' violation (x-side duplicate) matches dplyr", {
  skip_if_no_gpu()
  expect_join_condition_matches_dplyr(dup_x, unique_key, dplyr::left_join, by = "a",
                                      relationship = "one-to-one")
})

test_that("relationship = 'one-to-one' tie-break (both sides violate at the same row) matches dplyr", {
  skip_if_no_gpu()
  # x row 1 is the first x row with several y matches and y row 1 the first y
  # row with several x matches: vctrs::vec_locate_matches() reports x's
  result <- expect_join_condition_matches_dplyr(
    data.frame(a = c("A", "A", "B", "C")), data.frame(a = c("A", "A", "C", "D")),
    dplyr::left_join, by = "a", relationship = "one-to-one"
  )
  expect_s3_class(result$dplyr, "dplyr_error_join_relationship_one_to_one")
  expect_match(rlang::cnd_message(result$dplyr), "Each row in `x` must match at most 1 row in `y`",
               fixed = TRUE)
})

test_that("relationship = 'one-to-many' violation (x-side duplicate) matches dplyr", {
  skip_if_no_gpu()
  expect_join_condition_matches_dplyr(dup_x, unique_key, dplyr::left_join, by = "a",
                                      relationship = "one-to-many")
})

test_that("relationship = 'one-to-many' allows y-side duplication", {
  skip_if_no_gpu()
  expect_no_join_condition(unique_key, dup_y, dplyr::left_join, by = "a",
                           relationship = "one-to-many")
})

test_that("relationship = 'many-to-one' violation (y-side duplicate) matches dplyr", {
  skip_if_no_gpu()
  expect_join_condition_matches_dplyr(unique_key, dup_y, dplyr::left_join, by = "a",
                                      relationship = "many-to-one")
})

test_that("relationship = 'many-to-one' allows x-side duplication", {
  skip_if_no_gpu()
  expect_no_join_condition(dup_x, unique_key, dplyr::left_join, by = "a",
                           relationship = "many-to-one")
})

# unmatched= violations

test_that("unmatched='error' x-side (matches_nothing) matches dplyr for inner_join()/right_join()", {
  skip_if_no_gpu()
  right_df <- data.frame(a = c(1, 3, 9))
  expect_join_condition_matches_dplyr(unique_key, right_df, dplyr::inner_join, by = "a",
                                      unmatched = c("error", "drop"))
  expect_join_condition_matches_dplyr(unique_key, right_df, dplyr::right_join, by = "a",
                                      unmatched = "error")
})

test_that("unmatched='error' y-side (matches_remaining) matches dplyr for left_join()/inner_join()", {
  skip_if_no_gpu()
  right_df <- data.frame(a = c(1, 3, 9))
  expect_join_condition_matches_dplyr(unique_key, right_df, dplyr::left_join, by = "a",
                                      unmatched = "error")
  expect_join_condition_matches_dplyr(unique_key, right_df, dplyr::inner_join, by = "a",
                                      unmatched = c("drop", "error"))
})

test_that("right_join() never checks y-side unmatched, left_join() never checks x-side unmatched", {
  skip_if_no_gpu()
  # the unmatched row is on the side whose rows the join keeps
  expect_no_join_condition(data.frame(a = c(1, 2)), data.frame(a = c(1, 2, 9)),
                           dplyr::right_join, by = "a", unmatched = "error")
  expect_no_join_condition(data.frame(a = c(1, 2)), data.frame(a = 1),
                           dplyr::left_join, by = "a", unmatched = "error")
})

test_that("full_join() never raises matches_nothing/matches_remaining (no unmatched= at all)", {
  skip_if_no_gpu()
  expect_no_join_condition(data.frame(a = c(1, 2)), data.frame(a = c(1, 9)),
                           dplyr::full_join, by = "a")
})

# Precedence and first-offender rows

test_that("precedence: relationship violation fires before unmatched= violation", {
  skip_if_no_gpu()
  # the third row of each side is unmatched as well
  left_df <- data.frame(a = c(1, 1, 5))
  right_df <- data.frame(a = c(1, 1, 9))
  result <- expect_join_condition_matches_dplyr(
    left_df, right_df, dplyr::left_join, by = "a", relationship = "one-to-one",
    unmatched = "error"
  )
  expect_s3_class(result$dplyr, "dplyr_error_join_relationship_one_to_one")

  result <- expect_join_condition_matches_dplyr(
    left_df, right_df, dplyr::inner_join, by = "a", relationship = "one-to-one",
    unmatched = c("error", "error")
  )
  expect_s3_class(result$dplyr, "dplyr_error_join_relationship_one_to_one")
})

test_that("precedence: x-side unmatched= fires before y-side unmatched= (inner_join)", {
  skip_if_no_gpu()
  result <- expect_join_condition_matches_dplyr(
    unique_key, data.frame(a = c(1, 3, 9)), dplyr::inner_join, by = "a",
    unmatched = c("error", "error")
  )
  expect_s3_class(result$dplyr, "dplyr_error_join_matches_nothing")
  expect_match(rlang::cnd_message(result$dplyr), "Row 2 of `x`", fixed = TRUE)
})

shuffled <- function(df) {
  out <- df[sample(nrow(df)), , drop = FALSE]
  rownames(out) <- NULL
  out
}

test_that("first-offender row numbers stay correct under a shuffled row order", {
  skip_if_no_gpu()
  set.seed(20260730)
  # value 7 is twice in x and once in y; value 11 has no y match
  left_df <- data.frame(a = c(1, 2, 3, 7, 5, 6, 8, 9, 7, 10, 11, 12))
  right_df <- data.frame(a = c(1, 2, 3, 7, 5, 6, 8, 9, 10, 12))
  expect_join_condition_matches_dplyr(left_df, right_df, dplyr::left_join, by = "a",
                                      relationship = "one-to-many")

  # the reported row is a position in the shuffled input
  shuffled_left <- shuffled(left_df)
  shuffled_right <- shuffled(right_df)
  expect_join_condition_matches_dplyr(shuffled_left, shuffled_right, dplyr::left_join,
                                      by = "a", relationship = "one-to-many")
})

test_that("first-offender row numbers stay correct for unmatched= under a shuffled row order", {
  skip_if_no_gpu()
  set.seed(20260731)
  shuffled_left <- shuffled(data.frame(a = 1:15))
  shuffled_right <- shuffled(data.frame(a = c(1:6, 8:15)))
  result <- expect_join_condition_matches_dplyr(
    shuffled_left, shuffled_right, dplyr::inner_join, by = "a",
    unmatched = c("error", "drop")
  )
  expect_s3_class(result$dplyr, "dplyr_error_join_matches_nothing")
})

# multiple= keeps dplyr's rows, in dplyr's order

for (fn in c("left_join", "inner_join", "right_join", "full_join")) {
  test_that(paste0("multiple= 'first'/'last'/'any' match dplyr row-for-row: ", fn, "()"), {
    skip_if_no_gpu()
    join_fn <- getExportedValue("dplyr", fn)
    shuffled_keys <- data.frame(a = c(2, 1, 1, 2, 1), row_y = 1:5)
    y_only_key <- data.frame(a = c(1, 1, 3), row_y = 1:3)
    for (m in c("first", "last", "any")) {
      expect_join_same(data.frame(a = c(1, 2, 3), row_x = 1:3), shuffled_keys, join_fn,
                       by = "a", multiple = m, info = m)
      expect_join_same(data.frame(a = c(1, 2), row_x = 1:2), y_only_key, join_fn,
                       by = "a", multiple = m, info = m)
    }
  })
}

test_that("multiple= 'first'/'last' on full_join()/right_join() reclassify excess matches as unmatched-right rows, not drop them", {
  skip_if_no_gpu()
  # the y row that "first" caps out comes back as an unmatched y row
  left_df <- data.frame(a = c(1, 2), row_x = 1:2)
  right_df <- data.frame(a = c(1, 1, 3), row_y = 1:3)
  full <- expect_join_same(left_df, right_df, dplyr::full_join, by = "a", multiple = "first")
  expect_equal(nrow(full), 4L)
  right <- expect_join_same(left_df, right_df, dplyr::right_join, by = "a", multiple = "first")
  expect_equal(nrow(right), 3L)
})

test_that("right/full joins with multiple= list each unused y row once", {
  skip_if_no_gpu()
  # a capped-out y row comes back only when no kept pair uses it
  x <- data.frame(k = c(1, 1, 2), xv = 1:3)
  y <- data.frame(k = c(1, 1, 1, 2, 2), yv = 1:5)
  a <- data.frame(a = 1:2)
  b <- data.frame(b = c(1, 2, 2, 3), bv = 1:4)
  for (m in c("first", "last", "any")) {
    for (join_fn in list(dplyr::right_join, dplyr::full_join)) {
      expect_same_both_modes(x, function(d) {
        join_fn(d, like_table(d, y), by = "k", multiple = m)
      }, info = m)
      expect_same_both_modes(a, function(d) {
        join_fn(d, like_table(d, b), by = dplyr::join_by(a <= b), multiple = m)
      }, info = m)
    }
  }
})

test_that("multiple = 'error'/'warning' run on the CPU fallback for every join shape", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "silent")
  fell_back <- function(expr) {
    fell <- FALSE
    withCallingHandlers(force(expr), cuplyr_cpu_fallback = function(cnd) fell <<- TRUE)
    fell
  }
  x <- tibble::tibble(a = c(1, 5), xv = 1:2)
  y <- tibble::tibble(b = c(0, 2, 3), yv = 1:3)
  shapes <- list(
    equi = list(tibble::tibble(k = c(2, 1, 1), xv = 1:3),
                tibble::tibble(k = c(1, 1, 2, 2), yv = 1:4), "k"),
    nonequi = list(x, y, dplyr::join_by(a >= b)),
    string = list(tibble::tibble(s = c("b", "z"), xv = 1:2),
                  tibble::tibble(r = c("a", "c", "d"), yv = 1:3), dplyr::join_by(s >= r)),
    rolling = list(tibble::tibble(t = c(5, 9), xv = 1:2),
                   tibble::tibble(ty = c(4, 4, 8), yv = 1:3), dplyr::join_by(closest(t >= ty)))
  )
  for (nm in names(shapes)) {
    shape <- shapes[[nm]]
    for (m in c("error", "warning")) {
      run <- function(x, y) {
        tryCatch(
          suppressWarnings(as.data.frame(collect(
            dplyr::right_join(x, y, by = shape[[3]], multiple = m)
          ))),
          error = function(e) NULL
        )
      }
      expected <- run(shape[[1]], shape[[2]])
      for (lazy in c(FALSE, TRUE)) {
        label <- paste(nm, m, if (lazy) "lazy" else "eager")
        expect_true(
          fell_back(res <- run(tbl_gpu(shape[[1]], lazy = lazy), tbl_gpu(shape[[2]], lazy = lazy))),
          info = label
        )
        expect_equal(res, expected, ignore_attr = TRUE, info = label)
      }
    }
  }
  # A non-equi join under multiple = "warning" keeps every match.
  res <- suppressWarnings(collect(dplyr::inner_join(
    tbl_gpu(x), tbl_gpu(y), by = dplyr::join_by(a >= b), multiple = "warning")))
  expect_equal(nrow(res), 4L)
  # The native values do not fall back.
  withr::local_options(cuplyr.fallback = "error")
  for (m in c("all", "any", "first", "last")) {
    expect_no_error(collect(dplyr::inner_join(
      tbl_gpu(x), tbl_gpu(y), by = dplyr::join_by(a >= b), multiple = m)))
  }
})

test_that("unmatched = 'error' counts y rows that multiple = 'first'/'last' capped out (equi)", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = 1, xv = 1L)
  y <- tibble::tibble(k = c(1, 1), yv = 1:2)
  for (lazy in c(FALSE, TRUE)) {
    for (case in list(list(dplyr::left_join, "first"), list(dplyr::inner_join, "last"),
                      list(dplyr::inner_join, "any"))) {
      run <- function(x, y) {
        tryCatch(
          collect(case[[1]](x, y, by = "k", multiple = case[[2]], unmatched = "error")),
          error = function(e) e
        )
      }
      expected <- run(x, y)
      expect_s3_class(expected, "dplyr_error_join_matches_remaining")
      actual <- run(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy))
      expect_identical(class(actual), class(expected))
      expect_identical(rlang::cnd_message(actual), rlang::cnd_message(expected))
    }
  }
  # nothing capped out: no error
  expect_join_same(data.frame(k = c(1, 2), xv = 1:2), data.frame(k = c(2, 1), yv = 1:2),
                   dplyr::left_join, by = "k", multiple = "first", unmatched = "error")
})

test_that("relationship= still checks the raw match set when multiple= caps matches", {
  skip_if_no_gpu()
  df <- data.frame(k = c(1, 1), v = 1:2)
  for (rel in c("one-to-one", "one-to-many", "many-to-one", "many-to-many")) {
    cnds <- join_conditions(df, df, dplyr::left_join, by = "k", multiple = "first",
                            relationship = rel)
    expect_identical(class(cnds$cuplyr), class(cnds$dplyr), info = rel)
  }
})

# na_matches= and the checks

na_key <- data.frame(a = c(1, NA, NA, 3))
na_key_y <- data.frame(a = c(1, NA, NA, 5))

test_that("na_matches = 'na' (default): NA keys count toward multiplicity/relationship checks", {
  skip_if_no_gpu()
  # the two NA rows of each side match each other: many-to-many
  expect_join_condition_matches_dplyr(na_key, na_key_y, dplyr::left_join, by = "a")
  expect_join_condition_matches_dplyr(na_key, na_key_y, dplyr::left_join, by = "a",
                                      relationship = "one-to-one")
})

test_that("na_matches = 'never': NA keys never match, so they surface as unmatched= violations instead", {
  skip_if_no_gpu()
  expect_no_join_condition(na_key, na_key_y, dplyr::left_join, by = "a", na_matches = "never")
  expect_join_condition_matches_dplyr(na_key, na_key_y, dplyr::left_join, by = "a",
                                      na_matches = "never", unmatched = "error")
})
