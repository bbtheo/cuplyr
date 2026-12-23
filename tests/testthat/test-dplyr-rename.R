# rename()/rename_with() and select(new = old) against dplyr. They change the
# schema only, so none of them needs the CPU.

rename_df <- tibble::tibble(
  x = c(1, 2, 3, 4, 5),
  y = c(10, 20, 30, 40, 50),
  g = c(1, 1, 2, 2, 3),
  s = c("a", "b", "c", "d", "e")
)
rename_map <- c(a = "x")

rename_cases <- list(
  "rename(new = old) only changes names, matches dplyr" =
    function(d) dplyr::rename(d, a = x),
  "rename() of multiple columns matches dplyr" =
    function(d) dplyr::rename(d, a = x, b = y),
  "rename() with no dots is a no-op, matches dplyr" =
    function(d) dplyr::rename(d),
  "rename() swap (x = y, y = x) matches dplyr" =
    function(d) dplyr::rename(d, x = y, y = x),
  "rename(all_of(c(new = old))) tidyselect form matches dplyr" =
    function(d) dplyr::rename(d, dplyr::all_of(rename_map)),
  "rename() of a grouped column updates group_vars()" =
    function(d) d |> dplyr::group_by(g) |> dplyr::rename(grp = g),
  "rename_with(toupper) matches dplyr" =
    function(d) dplyr::rename_with(d, toupper),
  "rename_with(toupper, .cols=) matches dplyr" =
    function(d) dplyr::rename_with(d, toupper, .cols = c(x, y)),
  "rename_with() with a lambda matches dplyr" =
    function(d) dplyr::rename_with(d, ~ paste0(.x, "_2")),
  "rename_with() with tidyselect .cols helper matches dplyr" =
    function(d) dplyr::rename_with(d, toupper, .cols = dplyr::starts_with("s")),
  "select(new = old) renames while selecting" =
    function(d) dplyr::select(d, a = x, y),
  "select(everything()) keeps original names" =
    function(d) dplyr::select(d, dplyr::everything()),
  "select() mixing a partial rename with plain selection matches dplyr" =
    function(d) dplyr::select(d, renamed_x = x, y, g),
  "select(new = old) on a grouped column updates group_vars()" =
    function(d) d |> dplyr::group_by(g) |> dplyr::select(grp = g, x)
)
for (nm in names(rename_cases)) test_dplyr_native(nm, rename_df, rename_cases[[nm]])

test_that("rename() and select(new = old) preserve factor levels on the renamed column", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = c(1, 1, 2),
    f = factor(c("lo", "hi", "lo"), levels = c("lo", "hi"))
  )
  expect_dplyr_both(df, function(d) dplyr::rename(d, fac = f))
  expect_dplyr_both(df, function(d) dplyr::select(d, fac = f))
})

test_that("rename()/rename_with() to a name that is already there errors", {
  skip_if_no_gpu()
  gt <- tbl_gpu(rename_df)
  expect_error(dplyr::rename(gt, y = x), "[Nn]ames must be unique")
  expect_error(
    dplyr::rename_with(gt, function(x) rep("dup", length(x)), .cols = c(x, y)),
    "[Nn]ames must be unique"
  )
})
