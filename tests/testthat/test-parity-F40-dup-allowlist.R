# A tbl_gpu may carry duplicated column names only while it is UNGROUPED (no groups,
# hence no slice(.preserve = TRUE) fixed keys): a name no longer identifies the group
# column. On an ungrouped one the positional paths work
# (test-parity-F40-dup-names.R); everything else errors. A writer that would put
# duplicated names on a grouped table errors at the write, never later:
# - `names<-` on a grouped table: dplyr allows it (names<-.grouped_df), cuplyr
#   refuses with a classed error that names the cause.
# - bind_cols(<grouped>, ..., .name_repair = "minimal"): dplyr raises
#   tibble_error_column_names_must_be_unique at bind_cols() itself.
# Unique-name renames of a grouped table work, eager and lazy.

f40g_df <- function() tibble::tibble(x = c(1, 2), y = c(3, 4), z = c(5, 6))

# A grouped table's data and groups are `ref`'s (dplyr's).
f40g_expect_grouped <- function(got, ref) {
  expect_identical(names(got), names(ref))
  expect_identical(group_vars(got), group_vars(ref))
  out <- collect(got)
  expect_identical(tibble::as_tibble(out), tibble::as_tibble(ref))
  expect_identical(group_vars(out), group_vars(ref))
}

f40g_grouped <- function(lazy) {
  # lazy: a pending op on top, so `names<-` goes through the AST
  g <- tbl_gpu(f40g_df(), lazy = lazy) |> group_by(x)
  if (lazy) g <- filter(g, y > 0)
  g
}

test_that("names<- that duplicates a name on a grouped table errors (review B6)", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g <- f40g_grouped(lazy)
    expect_error({ names(g)[3] <- "x" }, "grouped", class = "cuplyr_error_duplicate_names")
    expect_error({ names(g) <- c("x", "y", "x") }, "grouped", class = "cuplyr_error_duplicate_names")
    expect_error({ names(g) <- c("z", "y", "z") }, "grouped", class = "cuplyr_error_duplicate_names")
    # the failed assignment left g alone
    expect_identical(names(g), c("x", "y", "z"))
    expect_identical(group_vars(g), "x")
  }
  # lazy with no pending ops, and a grouped table whose group column is not first
  g0 <- tbl_gpu(f40g_df(), lazy = TRUE) |> group_by(z)
  expect_error({ names(g0)[1] <- "z" }, "grouped", class = "cuplyr_error_duplicate_names")
})

test_that("the B6 sequence (typo, then fix) keeps the grouping on x", {
  skip_if_no_gpu()
  ref <- f40g_df() |> group_by(x)
  names(ref)[3] <- "b"
  ref_sum <- summarise(ref, n = n())
  for (lazy in c(FALSE, TRUE)) {
    g <- f40g_grouped(lazy)
    try(names(g)[3] <- "x", silent = TRUE)
    names(g)[3] <- "b"
    f40g_expect_grouped(g, ref)
    expect_identical(
      dplyr::arrange(tibble::as_tibble(collect(summarise(g, n = n()))), x),
      dplyr::arrange(tibble::as_tibble(ref_sum), x)
    )
  }
})

test_that("unique-name names<- and rename() on a grouped table still follow dplyr", {
  skip_if_no_gpu()
  ref <- f40g_df() |> group_by(x)
  names(ref) <- c("a", "y", "b")
  for (lazy in c(FALSE, TRUE)) {
    g <- f40g_grouped(lazy)
    names(g) <- c("a", "y", "b")
    f40g_expect_grouped(g, ref)

    g2 <- rename(f40g_grouped(lazy), a = 1)
    expect_identical(group_vars(g2), "a")
    # rename() that would duplicate a name: dplyr's vctrs error
    expect_error(rename(f40g_grouped(lazy), z = y), class = "vctrs_error_names_must_be_unique")
  }
})

test_that("slice(.preserve = TRUE) tables (fixed keys) refuse duplicated names too", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    s <- tbl_gpu(f40g_df(), lazy = lazy) |> group_by(x) |> slice(1, .preserve = TRUE)
    expect_error({ names(s)[2] <- "x" }, "grouped", class = "cuplyr_error_duplicate_names")
  }
})

test_that("bind_cols() of a grouped table with minimal repair errors at bind_cols()", {
  skip_if_no_gpu()
  d <- f40g_df()
  expect_error(dplyr::bind_cols(group_by(d, x), d, .name_repair = "minimal"),
               class = "tibble_error_column_names_must_be_unique")
  for (lazy in c(FALSE, TRUE)) {
    gx <- tbl_gpu(d, lazy = lazy) |> group_by(x)
    expect_error(cuplyr::bind_cols(gx, tbl_gpu(d, lazy = lazy), .name_repair = "minimal"),
                 class = "tibble_error_column_names_must_be_unique")
    expect_error(cuplyr::bind_cols(gx, d, .name_repair = "minimal"),
                 class = "tibble_error_column_names_must_be_unique")
  }
})

test_that("ungrouped duplicated-name tables stay on the allow-list", {
  skip_if_no_gpu()
  d <- f40g_df()
  ref_bind <- dplyr::bind_cols(d, d, .name_repair = "minimal")
  for (lazy in c(FALSE, TRUE)) {
    # bind_cols with minimal repair on ungrouped inputs
    b <- cuplyr::bind_cols(tbl_gpu(d, lazy = lazy), tbl_gpu(d, lazy = lazy), .name_repair = "minimal")
    expect_identical(names(b), names(ref_bind))
    expect_identical(collect(b), ref_bind)
    expect_identical(collect(select(b, 5)), tibble::tibble(y = c(3, 4)))

    # grouped history, then ungroup(), then names<- that duplicates: allowed
    u <- tbl_gpu(d, lazy = lazy) |> group_by(x) |> filter(y > 0) |> ungroup()
    names(u)[3] <- "x"
    expect_identical(group_vars(u), character())
    expect_identical(names(u), c("x", "y", "x"))
    expect_identical(collect(select(u, 3)), tibble::tibble(x = c(5, 6)))
    expect_identical(collect(relocate(u, 3)),
                     tibble::tibble(x = c(5, 6), x = c(1, 2), y = c(3, 4), .name_repair = "minimal"))
    expect_identical(collect(rename(u, b = 3)), tibble::tibble(x = c(1, 2), y = c(3, 4), b = c(5, 6)))
    # and back to unique names, then grouping works by the right column
    names(u)[3] <- "b"
    expect_identical(
      dplyr::arrange(tibble::as_tibble(collect(summarise(group_by(u, b), s = sum(x)))), b),
      tibble::tibble(b = c(5, 6), s = c(1, 2))
    )
    # outside the allow-list: grouping a duplicated-name table errors
    names(u)[3] <- "x"
    expect_error(group_by(u, y), class = "tibble_error_column_names_must_be_unique")
    expect_error(filter(u, y > 0), "duplicate names")
  }
})

test_that("bind_rows(.id = <existing column>) replaces that column like dplyr (review B1)", {
  skip_if_no_gpu()
  d <- f40g_df()
  ref_x <- dplyr::bind_rows(d, d, .id = "x")
  ref_y <- dplyr::bind_rows(d, d, .id = "y")
  ref_gx <- dplyr::bind_rows(group_by(d, x), d, .id = "x")
  ref_gy <- dplyr::bind_rows(group_by(d, y), d, .id = "y")
  for (lazy in c(FALSE, TRUE)) {
    gd <- tbl_gpu(d, lazy = lazy)
    expect_identical(collect(cuplyr::bind_rows(gd, gd, .id = "x")), ref_x)
    expect_identical(collect(cuplyr::bind_rows(gd, gd, .id = "y")), ref_y)

    bx <- cuplyr::bind_rows(group_by(gd, x), gd, .id = "x")
    f40g_expect_grouped(bx, ref_gx)
    expect_identical(group_vars(rename(bx, id = 1)), "id")
    f40g_expect_grouped(cuplyr::bind_rows(group_by(gd, y), gd, .id = "y"), ref_gy)
  }
})

test_that("select() of one column under two names works on a grouped table (review B2)", {
  skip_if_no_gpu()
  d <- f40g_df()
  ref_y <- suppressMessages(select(group_by(d, y), a = x, b = x))
  ref_x <- select(group_by(d, x), a = x, b = x)
  for (lazy in c(FALSE, TRUE)) {
    r_y <- suppressMessages(select(group_by(tbl_gpu(d, lazy = lazy), y), a = x, b = x))
    f40g_expect_grouped(r_y, ref_y)
    f40g_expect_grouped(select(group_by(tbl_gpu(d, lazy = lazy), x), a = x, b = x), ref_x)
  }
})

test_that("grouped select twice keeps slice(.preserve = TRUE) empty groups", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = factor(c("a", "b", "c")), y = c(3, 4, 5))
  ref <- d |> group_by(x) |> slice(0, .preserve = TRUE) |> select(a = x, b = x, y)
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(d, lazy = lazy) |> group_by(x) |> slice(0, .preserve = TRUE)
    r <- select(g, a = x, b = x, y)
    expect_identical(group_vars(r), "a")
    expect_identical(tibble::as_tibble(group_data(r)), tibble::as_tibble(group_data(ref)))
  }
})
