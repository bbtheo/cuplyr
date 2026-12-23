# A factor's integer codes never decide a comparison or a logical test, whatever
# expression the factor sits under: the shapes ir_factor_rule() and the parse-time type
# checks send to the CPU, and the native shapes that must stay on the GPU. The rule
# itself is in test-parity-F18-factor-rule.R.

f18g_df <- function() {
  tibble::tibble(
    f = factor(c("1", "2", "10", NA, "2", "1"), levels = c("10", "1", "2")),
    f2 = factor(c("1", "2", "10", NA, "2", "10"), levels = c("10", "1", "2")),
    f3 = factor(c("1", "2", "10", NA, "2", "10"), levels = c("1", "2", "10")),
    o = factor(c("lo", "hi", "mid", NA, "hi", "lo"), levels = c("lo", "mid", "hi"), ordered = TRUE),
    n = c(1L, 2L, 3L, 4L, 2L, 10L),
    s = c("a", "b", NA, "d", "e", "f"),
    g = c("a", "a", "b", "b", "b", "a")
  )
}

test_that("logical operators on a factor warn and give NA like base R", {
  skip_if_no_gpu()
  df <- f18g_df()
  expect_dplyr_warns(df, function(d) dplyr::filter(d, !f), "not meaningful for factors")
  expect_dplyr_warns(df, function(d) dplyr::filter(d, f & TRUE), "not meaningful for factors")
  expect_dplyr_warns(df, function(d) dplyr::filter(d, f | n > 100), "not meaningful for factors")
})

test_that("comparisons on computed factors match dplyr", {
  skip_if_no_gpu()
  df <- f18g_df()
  # factor arithmetic under a comparison: dplyr warns and gives NA
  expect_dplyr_warns(df, function(d) dplyr::mutate(d, y = f - 1 == 0), "not meaningful for factors")
  expect_dplyr_warns(df, function(d) dplyr::mutate(d, y = dplyr::near(f, 1)), "not meaningful for factors")
  # a window over a factor, compared with the factor itself
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = dplyr::lag(f) == f))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = dplyr::consecutive_id(f) == 1))
  expect_dplyr_both(df, function(d) dplyr::filter(d, dplyr::if_else(n > 2, f, f2) == f))
  expect_dplyr_errors(df, function(d) dplyr::filter(d, f == max(f)), "not meaningful for factors")
  # a string function of a factor works on its labels
  expect_dplyr_both(df, function(d) dplyr::filter(d, toupper(f) == "10"))
  expect_dplyr_both(
    df, function(d) dplyr::summarise(dplyr::group_by(d, g), m = sum(dplyr::lag(f) == f, na.rm = TRUE)),
    arrange_by = "g"
  )
})

test_that("factor shapes whose codes are harmless stay on the GPU", {
  skip_if_no_gpu()
  df <- f18g_df()
  expect_dplyr_native(df, function(d) dplyr::filter(d, f == f2))
  expect_dplyr_native(df, function(d) dplyr::filter(d, f != f2 & n > 1))
  expect_dplyr_native(df, function(d) dplyr::filter(d, is.na(f) == TRUE))
  expect_dplyr_native(df, function(d) dplyr::filter(d, !is.na(f) & n > 1))
  expect_dplyr_native(df, function(d) dplyr::filter(d, (f == f2) | is.na(f)))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, y = f == f2, z = is.na(f)))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, h = f))
  expect_dplyr_native(df, function(d) dplyr::summarise(d, k = dplyr::n_distinct(f)))
})

test_that("a window's order_by = -f on a factor warns like dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c("b", "a", "c", "a")), n = c(1L, 2L, 3L, 4L))
  expect_dplyr_warns(
    df, function(d) dplyr::mutate(d, y = dplyr::lag(n, order_by = -f)), "not meaningful for factors"
  )
})

test_that("a window's order_by = desc(f) on a factor stays on the GPU", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c("b", "a", "c", "a")), n = c(1L, 2L, 3L, 4L))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, y = dplyr::lag(n, order_by = dplyr::desc(f))))
})

# --- n_distinct() and first()/max() through .data or parentheses ----------------

test_that("n_distinct() of a factor via pronoun/parentheses matches dplyr, eager and lazy", {
  skip_if_no_gpu()
  df <- f18g_df()
  expect_dplyr_native(df, function(d) dplyr::summarise(d, k = dplyr::n_distinct(.data$f)))
  expect_dplyr_native(df, function(d) dplyr::summarise(d, k = dplyr::n_distinct((f))))
  expect_dplyr_native(df, function(d) dplyr::summarise(d, k = dplyr::n_distinct(.data$o, na.rm = TRUE)))
  grouped <- function(d) dplyr::summarise(dplyr::group_by(d, g), k = dplyr::n_distinct(.data[["f"]]))
  expect_dplyr_native(df, grouped, arrange_by = "g")
})

test_that("pronoun n_distinct() of a factor after a pending lazy op stays lazy-native", {
  skip_if_no_gpu()
  df <- f18g_df()
  withr::local_options(cuplyr.fallback = "error")
  p <- function(d) dplyr::summarise(dplyr::filter(d, g != "z"), k = dplyr::n_distinct(.data$f))
  expect_same_as_dplyr_lazy(df, p)
})

test_that("pronoun first()/max() of a factor still falls back with dplyr's result", {
  skip_if_no_gpu()
  df <- f18g_df()
  expect_same_as_dplyr(df, function(d) dplyr::summarise(d, v = dplyr::first(.data$f)))
  expect_same_as_dplyr(df, function(d) dplyr::summarise(d, v = max(.data$o, na.rm = TRUE)))
})

# --- parse-time type checks -----------------------------------------------------

test_that("type checks raise cuplyr_factor_needs_cpu for a factor operand, cuplyr_type_needs_cpu for uncombinable values", {
  expect_error(ir_unify_types(c("DICTIONARY32", "STRING"), "coalesce"),
               "coalesce\\(\\): can't combine <DICTIONARY32> and <STRING>",
               class = "cuplyr_factor_needs_cpu")
  expect_error(ir_unify_types(c("DICTIONARY32", "INT32"), "if_else"),
               "if_else\\(\\): can't unify types DICTIONARY32, INT32",
               class = "cuplyr_factor_needs_cpu")
  expect_error(infer_mutate_output_type("-", c("DICTIONARY32", "FLOAT64"), NULL),
               "does not support arithmetic on DICTIONARY32 columns",
               class = "cuplyr_factor_needs_cpu")

  # No factor: the values can't be combined and vctrs raises its own error on the CPU
  # (#140); an arithmetic type error without a factor stays plain.
  expect_error(ir_unify_types(c("FLOAT64", "STRING"), "coalesce"), class = "cuplyr_type_needs_cpu")
  expect_error(ir_unify_types(c("BOOL8", "STRING"), "if_else"), class = "cuplyr_type_needs_cpu")
  err <- error_of(infer_mutate_output_type("+", c("STRING", "INT32"), NULL))
  expect_s3_class(err, "error")
  expect_false(inherits(err, "cuplyr_factor_needs_cpu"))
})

test_that("ir_parse_quo() returns NULL when a nested type check trips on a factor", {
  schema <- list(names = c("f", "n"), types = c("DICTIONARY32", "INT32"))
  expect_null(ir_parse_quo(rlang::quo(paste0(coalesce(f, "none"), "!")), schema))
  expect_null(ir_parse_quo(rlang::quo(if_else(n > 2, f - 1, NA)), schema))

  schema2 <- list(names = c("x", "n"), types = c("FLOAT64", "INT32"))
  expect_null(ir_parse_quo(rlang::quo(paste0(coalesce(x, "none"), "!")), schema2))
})

test_that("factor-in-helper dots fall back in every verb that parses expressions", {
  skip_if_no_gpu()
  df <- f18g_df()
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, grepl("^1", dplyr::coalesce(f, "none"))))
  expect_dplyr_both(df, function(d) dplyr::transmute(d, y = nchar(dplyr::coalesce(f, s))))
  expect_dplyr_both(
    df, function(d) dplyr::distinct(d, y = toupper(dplyr::coalesce(f, "z"))), arrange_by = "y"
  )
  expect_dplyr_both(df, function(d) {
    d |>
      dplyr::group_by(y = tolower(dplyr::coalesce(f, "z"))) |>
      dplyr::summarise(m = sum(n))
  }, arrange_by = "y")
  expect_dplyr_both(df, function(d) dplyr::summarise(d, k = sum(nchar(dplyr::coalesce(f, "none")))))
  expect_dplyr_both(df, function(d) dplyr::slice_min(d, nchar(dplyr::coalesce(f, "zzzz")), n = 2))
  expect_dplyr_both(df, function(d) dplyr::arrange(d, nchar(dplyr::coalesce(f, "zzzz")), n))
  expect_dplyr_both(
    df, function(d) dplyr::mutate(d, dplyr::across(f, ~ paste0(dplyr::coalesce(.x, "q"), "!")))
  )
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = dplyr::lag(paste0(dplyr::coalesce(f, "q")))))
})

test_that("a type mismatch without a factor is vctrs' own error", {
  skip_if_no_gpu()
  df <- f18g_df()
  expect_error(dplyr::mutate(tbl_gpu(df), y = paste0(dplyr::coalesce(n, "a"), "!")),
               class = "vctrs_error_incompatible_type")
})

test_that("a mutate factor copy whose source has no recorded levels drops the old entry (R2-N3)", {
  input_schema <- list(
    names = c("f", "g"), types = c("DICTIONARY32", "DICTIONARY32"),
    factor_levels = list(f = c("a", "b"))
  )
  node <- list(type = "mutate", expressions = list(
    list(output_col = "f", output_type = "DICTIONARY32", ir = ir_col("g"))
  ))
  expect_null(propagate_factor_levels(node, input_schema, c("f", "g")))
  expect_null(update_schema_for_expr(input_schema, node$expressions[[1]])$factor_levels)
})

test_that("a column dropped with NULL loses its levels for later dots", {
  skip_if_no_gpu()
  df <- f18g_df()
  expect_dplyr_both(df, function(d) dplyr::mutate(d, f2 = NULL, f2 = n, y = f == f2))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, f2 = f3, f3 = NULL, y = f == f2))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = f == f2, f2 = f3))
})

test_that("string values against a factor x in the other value helpers fall back", {
  skip_if_no_gpu()
  df <- f18g_df()
  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = dplyr::replace_when(f, f == "1" ~ "2")))
  expect_dplyr_both(df, function(d) dplyr::filter(d, dplyr::na_if(f, "1") == "2"))
})

test_that("update_schema_for_expr() maintains factor_levels", {
  sch <- list(names = c("f", "n"), types = c(f = "DICTIONARY32", n = "INT32"),
              factor_levels = list(f = c("a", "b")))
  copy <- update_schema_for_expr(sch, list(output_col = "h", output_type = c(h = "DICTIONARY32"), ir = ir_col("f")))
  expect_identical(copy$factor_levels, list(f = c("a", "b"), h = c("a", "b")))
  repl <- update_schema_for_expr(sch, list(output_col = "f", output_type = c(f = "INT32"), ir = ir_col("n")))
  expect_null(repl$factor_levels)
})
