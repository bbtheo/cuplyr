# #263: the host replay of an overflowed double sum() or mean() copies the rows
# of many flagged groups in batches (a group longer than a batch streams), and
# gives base R's value for each, whichever route the groupby took (rows in key
# order or in input order, ordered by a window's perm).

r263_base <- function(v) c(s = sum(v), m = mean(v))

# base R's sum() and mean() of every group of `df`, in group order
r263_per_group <- function(df) {
  parts <- split(df$v, df$g)
  t(vapply(parts, r263_base, c(s = 0, m = 0)))
}

test_that("many flagged groups, rows of the groups interleaved: every group is base R's", {
  skip_if_no_gpu()
  G <- 500L
  # each group's rows overflow in any order the GPU adds them (200 same-sign
  # values in a row), and arrive in rounds: round i holds row i of every group
  one <- c(rep(1.5e308, 200L), rep(-1.5e308, 200L), 7)
  withr::local_seed(263)
  df <- data.frame(g = rep(sample(G), times = length(one)), v = rep(one, each = G))
  want <- r263_per_group(df)
  before <- sum_replay_groups()
  res <- tbl_gpu(df, lazy = FALSE) |> dplyr::group_by(g) |>
    dplyr::summarise(s = sum(v), m = mean(v)) |> dplyr::arrange(g) |> collect()
  expect_identical(res$s, unname(want[, "s"]))
  expect_identical(res$m, unname(want[, "m"]))
  # each group is replayed once for the sum and once for the mean
  expect_identical(sum_replay_groups() - before, 2 * G)
  win <- tbl_gpu(df, lazy = FALSE) |> dplyr::mutate(s = sum(v), m = mean(v), .by = g) |>
    collect()
  expect_identical(win$s, unname(want[as.character(df$g), "s"]))
  expect_identical(win$m, unname(want[as.character(df$g), "m"]))
})

test_that("flagged groups of finite and non-finite values mixed settle each its own way", {
  skip_if_no_gpu()
  big <- 1.5e308
  b8 <- rep(big, 8L)
  vals <- list(
    c(b8, -b8),               # finite: replayed, 0
    c(b8, Inf, -b8),          # Inf
    c(-b8, -Inf, b8),         # -Inf
    c(b8, Inf, -Inf, -b8),    # NaN
    c(b8, NaN, -b8),          # NaN
    c(b8, b8, 1)              # finite values only: Inf
  )
  df <- data.frame(g = rep(seq_along(vals), lengths(vals)), v = unlist(vals))
  want <- r263_per_group(df)
  res <- tbl_gpu(df, lazy = FALSE) |> dplyr::group_by(g) |>
    dplyr::summarise(s = sum(v), m = mean(v)) |> collect()
  expect_identical(res$s, unname(want[, "s"]))
  expect_identical(res$m, unname(want[, "m"]))
  expect_identical(is.nan(res$s), is.nan(unname(want[, "s"])))
})

test_that("mixed flagged groups on the hash route: string keys in no order, an NA key", {
  skip_if_no_gpu()
  withr::local_seed(2631)
  big <- 1.5e308
  b8 <- rep(big, 8L)
  # each kind's plain sum is +-Inf or NaN in whatever order the GPU adds the
  # rows, except `plain`'s
  kinds <- list(
    fin = c(b8, 1),                 # finite values: replayed (sum Inf, mean finite)
    pinf = c(b8, Inf, -b8),         # Inf
    ninf = c(-b8, -Inf, b8),        # -Inf
    both = c(Inf, b8, -Inf, -b8),   # NaN
    nan = c(b8, NaN, -b8),          # NaN
    nanonly = c(NaN, 1),            # NaN, nothing overflows
    plain = c(1, 2)                 # not flagged
  )
  # 40 groups of each kind, keys in no order, rows shuffled; the NA key is a
  # finite group
  G <- 40L
  parts <- list()
  for (kind in names(kinds)) {
    for (j in seq_len(G)) {
      key <- if (kind == "fin" && j == 1L) NA_character_ else sprintf("%s_%03d", kind, j)
      parts[[length(parts) + 1L]] <- data.frame(g = key, v = kinds[[kind]])
    }
  }
  df <- do.call(rbind, parts)
  df <- df[sample(nrow(df)), , drop = FALSE]
  rownames(df) <- NULL
  want <- df |> dplyr::group_by(g) |> dplyr::summarise(s = sum(v), m = mean(v))
  before <- sum_replay_groups()
  res <- tbl_gpu(df, lazy = FALSE) |> dplyr::group_by(g) |>
    dplyr::summarise(s = sum(v), m = mean(v)) |> dplyr::arrange(g) |> collect()
  expect_identical(res$g, want$g)
  expect_identical(res$s, want$s)
  expect_identical(res$m, want$m)
  expect_identical(is.nan(res$s), is.nan(want$s))
  # only the groups of finite values are replayed, once for sum() and once
  # for mean()
  expect_identical(sum_replay_groups() - before, 2 * G)
  win <- tbl_gpu(df, lazy = FALSE) |> dplyr::mutate(s = sum(v), m = mean(v), .by = g) |>
    collect()
  ww <- dplyr::mutate(df, s = sum(v), m = mean(v), .by = g)
  expect_identical(win$s, ww$s)
  expect_identical(win$m, ww$m)
})

test_that("a group longer than a transfer batch streams, ordered or not", {
  skip_if_no_gpu()
  m <- 2^21 + 5
  half <- function(a, b, mid) c(rep(a, m), mid, rep(b, m))
  big <- 1e308
  # one group: input order = row order
  one <- data.frame(g = 1L, v = half(big, -big, 1))
  r1 <- tbl_gpu(one, lazy = FALSE) |> dplyr::summarise(s = sum(v), m = mean(v)) |> collect()
  expect_identical(c(r1$s, r1$m), unname(r263_base(one$v)))
  # two groups interleaved: the hash route orders each group's rows on the device
  df <- data.frame(g = rep(c(2L, 1L), times = 2L * m + 1L),
                   v = as.vector(rbind(half(big, -big, 1), half(-big, big, 2))))
  want <- r263_per_group(df)
  res <- tbl_gpu(df, lazy = FALSE) |> dplyr::group_by(g) |>
    dplyr::summarise(s = sum(v), m = mean(v)) |> dplyr::arrange(g) |> collect()
  expect_identical(res$s, unname(want[, "s"]))
  expect_identical(res$m, unname(want[, "m"]))
})

test_that("flagged groups that fill several batches", {
  skip_if_no_gpu()
  # 3 groups of 1.5M rows: the 4M-row batch holds two of them
  m <- 1500000L
  big <- 1e308
  df <- data.frame(g = rep(1:3, each = m),
                   v = c(rep(c(big, -big), each = m / 2L),
                         rep(c(-big, big), each = m / 2L),
                         c(rep(big, m / 2L), rep(-big, m / 2L - 1L), 5)))
  want <- r263_per_group(df)
  res <- tbl_gpu(df, lazy = FALSE) |> dplyr::group_by(g) |>
    dplyr::summarise(s = sum(v), m = mean(v)) |> collect()
  expect_identical(res$s, unname(want[, "s"]))
  expect_identical(res$m, unname(want[, "m"]))
})
