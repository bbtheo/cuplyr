# mutate() against dplyr, eager and lazy, on columns that carry NAs.
# test-mutate.R has the basic operators, data residency and errors.

oracle_mutate_df <- function() {
  data.frame(
    x = c(5, NA, 3, 8, -2, 1, 9, 4, 6, 2),
    y = c(2, 4, NA, 1, 6, 3, 20, 4, NA, 5),
    z = c(1, 10, 2, 3, 20, 5, NA, 8, 4, 7),
    s = c("banana", "apple", NA, "cherry", "date", NA, "fig", "grape", "honeydew", "kiwi"),
    i = c(1L, 2L, 3L, NA, 5L, 6L, 7L, NA, 9L, 10L),
    flag = c(TRUE, FALSE, NA, TRUE, FALSE, TRUE, NA, FALSE, TRUE, FALSE),
    stringsAsFactors = FALSE
  )
}

test_dplyr_cases(oracle_mutate_df(),
  "mutate() deeply nested arithmetic matches dplyr" =
    function(d) dplyr::mutate(d, w = ((x + y) * z - x / 2) ^ 2),
  "mutate() parenthesized groupings match dplyr" =
    function(d) dplyr::mutate(d, w = (x + (y - (z * 2))) / (x + 1)),
  "mutate() sqrt/exp/floor/ceiling match dplyr" =
    function(d) dplyr::mutate(d, sq = sqrt(z), e = exp(z / 10), fl = floor(x), ce = ceiling(x)),
  "mutate() sin/cos/tan match dplyr" =
    function(d) dplyr::mutate(d, s = sin(x), c = cos(x), t = tan(x)),

  # unary minus, scalar on the left
  "mutate() unary minus (-x) matches dplyr" = function(d) dplyr::mutate(d, w = -x),
  "mutate() unary minus on a sub-expression (-(x+y)) matches dplyr" =
    function(d) dplyr::mutate(d, w = -(x + y)),
  "mutate() x * -2 matches dplyr" = function(d) dplyr::mutate(d, w = x * -2),
  "mutate() scalar-on-left 10 - x matches dplyr" = function(d) dplyr::mutate(d, w = 10 - x),
  "mutate() scalar-on-left 2 / x matches dplyr" = function(d) dplyr::mutate(d, w = 2 / x),
  "mutate() scalar-on-left 3 ^ x matches dplyr" = function(d) dplyr::mutate(d, w = 3 ^ x),

  # NA literals
  "mutate(y = NA) matches dplyr" = function(d) dplyr::mutate(d, y2 = NA),
  "mutate(y = NA_real_) matches dplyr" = function(d) dplyr::mutate(d, y2 = NA_real_),
  "mutate(y = x + NA) matches dplyr" = function(d) dplyr::mutate(d, y2 = x + NA),

  # a later expression sees the columns made or replaced by the earlier ones
  "mutate() multiple dots with cross-references (a, b, c) match dplyr" =
    function(d) dplyr::mutate(d, a = x + 1, b = a * a, c = b - x),
  "mutate() replace-in-place chain (x = x+1, y = x*2) matches dplyr" =
    function(d) dplyr::mutate(d, x = x + 1, y = x * 2),

  # env variables and pronouns
  "mutate() with an env-variable operand matches dplyr" = local({
    bump <- 100
    function(d) dplyr::mutate(d, w = x + bump)
  }),
  "mutate() .data pronoun matches dplyr" = function(d) dplyr::mutate(d, w = .data$x + .data$y),
  "mutate() .env pronoun with a name colliding with a column matches dplyr" = local({
    x <- 1000
    function(d) dplyr::mutate(d, w = x + .env$x)
  }),

  # logical outputs
  "mutate() comparison/logical outputs (big, both) match dplyr" =
    function(d) dplyr::mutate(d, big = x > 5, both = big & (y < 2)),
  "mutate() is.na(x) as an output column matches dplyr" =
    function(d) dplyr::mutate(d, x_missing = is.na(x)),
  "mutate() %in% as an output column matches dplyr" =
    function(d) dplyr::mutate(d, in_set = x %in% c(3, 4, 9)),
  "mutate() %in% with NA in the set as an output column matches dplyr" =
    function(d) dplyr::mutate(d, in_set = x %in% c(3, NA)),
  "mutate() between() as an output column matches dplyr" =
    function(d) dplyr::mutate(d, mid = dplyr::between(x, 2, 6)),

  # strings
  "mutate() string column copy matches dplyr" = function(d) dplyr::mutate(d, s2 = s),
  "mutate() string comparison output column matches dplyr" =
    function(d) dplyr::mutate(d, eq = s == "fig"),

  # groups are kept (the oracle compares group_vars())
  "mutate() on a grouped table preserves group_vars() like dplyr" =
    function(d) d |> dplyr::group_by(flag) |> dplyr::mutate(w = x + y),
  "mutate() on a table grouped by multiple columns preserves group_vars()" =
    function(d) d |> dplyr::group_by(flag, i) |> dplyr::mutate(w = x * 2)
)

test_dplyr_cases(oracle_mutate_df()[0, ],
  "mutate() on a 0-row input matches dplyr" = function(d) dplyr::mutate(d, w = x + y, big = x > 5)
)

test_dplyr_cases(data.frame(x = c(1, 2, 3, 4), all_na = rep(NA_real_, 4)),
  "mutate() all-NA column arithmetic matches dplyr" =
    function(d) dplyr::mutate(d, w = all_na + x, is_missing = is.na(all_na))
)

test_dplyr_cases(data.frame(x = c(1, 4, 8, 16, 100, NA)),
  "mutate() log()/log2()/log10()/log(x,base) match dplyr" =
    function(d) dplyr::mutate(d, l = log(x), l2 = log2(x), l10 = log10(x), lb = log(x, 3))
)

# values that are exact in binary, so half-to-even is the only rule at work
test_dplyr_cases(data.frame(x = c(0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, NA)),
  "mutate() round(x) at .5 boundaries matches dplyr's banker's rounding" =
    function(d) dplyr::mutate(d, r = round(x))
)

test_dplyr_cases(data.frame(x = c(1.005, 2.675, 3.14159, -1.125, NA)),
  "mutate() round(x, 2) matches dplyr" = function(d) dplyr::mutate(d, r = round(x, 2))
)

test_dplyr_cases(data.frame(x = c(-7, 7, -7, 7, -10, 10), y = c(3, 3, -3, -3, 4, -4)),
  "mutate() %% with negative operands matches dplyr's sign semantics" =
    function(d) dplyr::mutate(d, m = x %% y),
  "mutate() %/% with negative operands matches dplyr" = function(d) dplyr::mutate(d, fd = x %/% y)
)

# --- result types ----------------------------------------------------------------

test_dplyr_cases(data.frame(i = c(-7L, 7L, 10L, -10L)),
  "mutate() %% / %/% on integer/double mixes match dplyr" =
    function(d) dplyr::mutate(d, m = i %% 3, fd = i %/% 3, m2 = i %% 3L, fd2 = i %/% 3L)
)

test_dplyr_cases(data.frame(i = 1:10, j = 10:1),
  "mutate() integer preservation through + - * matches dplyr" =
    function(d) dplyr::mutate(d, a = i + j, b = i - j, c = i * j),
  "mutate() promotion through / and ^ matches dplyr" =
    function(d) dplyr::mutate(d, a = i / j, b = i ^ 2L),
  "mutate() unary minus preserves INT32 like dplyr" = function(d) dplyr::mutate(d, w = -i),
  # round(), floor() and ceiling() of an integer are doubles in R
  "mutate() round(int_col) promotes to double like dplyr" =
    function(d) dplyr::mutate(d, r = round(i)),
  "mutate() floor(int_col) promotes to double like dplyr" =
    function(d) dplyr::mutate(d, f = floor(i), c = ceiling(i))
)

test_dplyr_cases(data.frame(i = c(-3L, 5L, -7L, 0L, NA)),
  "mutate() abs(-int) stays integer like dplyr" = function(d) dplyr::mutate(d, a = abs(i))
)

test_dplyr_cases(data.frame(flag = c(TRUE, FALSE, TRUE, NA)),
  "mutate() logical arithmetic (flag + 1L) matches dplyr" =
    function(d) dplyr::mutate(d, s = flag + 1L),
  "mutate() abs(logical) promotes to integer like dplyr" =
    function(d) dplyr::mutate(d, a = abs(flag))
)

test_that("mutate() INT32 arithmetic overflow is NA with a warning, like dplyr", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  # -2^31 is R's NA_integer_, so .Machine$integer.max + 2L must be NA too, not
  # a wrapped -2147483647L
  gpu_df <- tbl_gpu(data.frame(i = c(.Machine$integer.max, .Machine$integer.max, 1L)))

  for (k in 1:2) {
    expect_warning(result <- dplyr::mutate(gpu_df, w = i + !!k), "NAs produced by integer overflow")
    expect_equal(collect(result)$w, c(NA, NA, 1L + k))
  }
})

# --- .keep, .before and .after ---------------------------------------------------

keep_position_df <- function() {
  tibble::tibble(a = 1:4, b = 5:8, c = 9:12, d = 13:16)
}

test_dplyr_cases(keep_position_df(),
  "mutate() .keep='all' (default) keeps every column matches dplyr" =
    list(function(d) dplyr::mutate(d, e = a + b), names = c("a", "b", "c", "d", "e")),
  "mutate() .keep='used' keeps created/modified + input columns matches dplyr" =
    list(function(d) dplyr::mutate(d, e = a + b, .keep = "used"), names = c("a", "b", "e")),
  "mutate() .keep='used' with a column that is BOTH used and modified matches dplyr" =
    list(function(d) dplyr::mutate(d, b = a + b, .keep = "used"), names = c("a", "b")),
  "mutate() .keep='unused' keeps created/modified + unreferenced columns matches dplyr" =
    list(function(d) dplyr::mutate(d, e = a + b, .keep = "unused"), names = c("c", "d", "e")),
  "mutate() .keep='unused' with a column that is BOTH used and modified matches dplyr" =
    list(function(d) dplyr::mutate(d, b = a + b, .keep = "unused"), names = c("b", "c", "d")),
  "mutate() .keep='none' keeps only created/modified columns matches dplyr" =
    list(function(d) dplyr::mutate(d, e = a + b, .keep = "none"), names = "e"),
  "mutate() .keep='none' with a bare column dot keeps that column matches dplyr" =
    list(function(d) dplyr::mutate(d, e = a + b, d, .keep = "none"), names = c("d", "e")),
  "mutate() .keep='none' on a grouped table always retains group columns matches dplyr" = list(
    function(d) d |> dplyr::group_by(a) |> dplyr::mutate(e = b + c, .keep = "none"),
    names = c("a", "e")
  ),
  "mutate() .keep='unused' on a grouped table always retains group columns matches dplyr" = list(
    function(d) d |> dplyr::group_by(a) |> dplyr::mutate(e = b + c, .keep = "unused"),
    names = c("a", "d", "e")
  ),

  # .before/.after move new columns only: a modified one stays where it is
  "mutate() .after positions a new column matches dplyr" =
    list(function(d) dplyr::mutate(d, e = a + 1, .after = b), names = c("a", "b", "e", "c", "d")),
  "mutate() .before positions a new column matches dplyr" =
    list(function(d) dplyr::mutate(d, e = a + 1, .before = b), names = c("a", "e", "b", "c", "d")),
  "mutate() .after does NOT move a modified existing column matches dplyr" =
    list(function(d) dplyr::mutate(d, a = a + 1, .after = c), names = c("a", "b", "c", "d")),
  "mutate() .after moves only NEW columns when mixed with a modification matches dplyr" = list(
    function(d) dplyr::mutate(d, e = a + 1, b = b * 2, .after = c),
    names = c("a", "b", "c", "e", "d")
  ),
  "mutate() .after with multiple new columns moves them together in dot order matches dplyr" = list(
    function(d) dplyr::mutate(d, e = a + 1, f = b + 1, .after = a),
    names = c("a", "e", "f", "b", "c", "d")
  ),
  # positioned first, then filtered by .keep: "e" stays before "c"
  "mutate() .after combined with .keep='used' filters the repositioned list matches dplyr" =
    list(function(d) dplyr::mutate(d, e = c + 1, .after = a, .keep = "used"), names = c("e", "c")),
  "mutate() on a grouped table with .after keeps the group column in place matches dplyr" = list(
    function(d) d |> dplyr::group_by(b) |> dplyr::mutate(e = a + 1, .after = a),
    names = c("a", "e", "b", "c", "d")
  )
)

test_that("mutate() errors when both .before and .after are supplied", {
  skip_if_no_gpu()
  gt <- tbl_gpu(keep_position_df())
  expect_error(
    dplyr::mutate(gt, e = a + 1, .before = b, .after = c),
    "Can't supply both"
  )
})

test_dplyr_cases(keep_position_df(), .native = TRUE,
  "mutate() .by= is GPU-native, no CPU fallback" = function(d) dplyr::mutate(d, e = a + b, .by = a)
)
