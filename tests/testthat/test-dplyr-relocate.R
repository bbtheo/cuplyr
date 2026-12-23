# relocate() against dplyr. It never needs the CPU: the reorder is a select, a
# rename changes the schema only.

relocate_df <- tibble::tibble(
  x = c(1, 2, 3, 4, 5),
  y = c(10, 20, 30, 40, 50),
  z = c(100, 200, 300, 400, 500),
  g = c(1, 1, 2, 2, 3)
)

relocate_cases <- list(
  "relocate() with no .before/.after moves columns to the front" =
    function(d) dplyr::relocate(d, z),
  "relocate() of multiple columns preserves their relative order" =
    function(d) dplyr::relocate(d, z, x),
  "relocate(.before=) matches dplyr" =
    function(d) dplyr::relocate(d, z, .before = y),
  "relocate(.after=) matches dplyr" =
    function(d) dplyr::relocate(d, x, .after = y),
  "relocate() with everything() in the selection slot matches dplyr" =
    function(d) dplyr::relocate(d, dplyr::everything(), .after = x),
  "relocate() with a tidyselect helper in .before matches dplyr" =
    function(d) dplyr::relocate(d, z, .before = dplyr::starts_with("y")),
  "relocate() with a tidyselect helper in .after matches dplyr" =
    function(d) dplyr::relocate(d, x, .after = dplyr::starts_with("y")),
  "relocate() with a tidyselect helper in the selection slot matches dplyr" =
    function(d) dplyr::relocate(d, dplyr::starts_with("z")),
  "relocate(new = old) moves to the front" =
    function(d) dplyr::relocate(d, renamed = x),
  "relocate(new = old) renames while relocating" =
    function(d) dplyr::relocate(d, renamed = x, .after = y),
  "relocate() of a group column preserves group_vars() at the new position" =
    function(d) d |> dplyr::group_by(g) |> dplyr::relocate(g, .after = z),
  "relocate(new = old) of a group column updates group_vars() to the new name" =
    function(d) d |> dplyr::group_by(g) |> dplyr::relocate(grp = g, .after = z)
)
for (nm in names(relocate_cases)) test_dplyr_native(nm, relocate_df, relocate_cases[[nm]])

test_that("relocate(.before= and .after=) errors", {
  skip_if_no_gpu()
  expect_error(
    dplyr::relocate(tbl_gpu(relocate_df), z, .before = y, .after = x),
    "before.*after|after.*before"
  )
})
