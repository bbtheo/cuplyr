# F31: data-frame attributes and the bare data.frame class.
#
# dplyr's rule (R/generics.R dplyr_reconstruct(), dplyr_row_slice(),
# dplyr_col_modify()): a verb on an UNGROUPED data frame copies the input's
# attributes onto the result (except names/row.names/class) and keeps its
# class; summarise()/reframe()/tally() drop the attributes but keep a bare
# data.frame class; group_by() keeps the attributes and gives a grouped tibble;
# any verb on a GROUPED data frame (ungroup() included) drops them. Joins take
# x's, binds the first input's. Row names stay out of scope.
#
# On a tbl_gpu the data-frame attributes are the object's own R attributes
# (other than names/class), so `attr(gt, "foo") <- "bar"` and
# `attr(out, "foo")` work as on a data frame; collect() gives them back.

f31_df <- structure(data.frame(g = c(1, 1, 2, 3), x = c(4, 2, 3, 1)), foo = "bar", n = 1:2)
f31_tbl <- structure(tibble::tibble(g = c(1, 1, 2, 3), x = c(4, 2, 3, 1)), foo = "bar")
f31_y <- structure(data.frame(g = c(1, 2, 5), z = c(10, 20, 50)), foo = "ybar", yonly = TRUE)

# User attributes of a data frame (what dplyr_reconstruct() copies) or of a
# tbl_gpu (its R attributes other than names/class).
f31_attrs <- function(x) {
  own <- c("names", "class", if (!is_tbl_gpu(x)) c("row.names", "groups"))
  a <- attributes(x)
  a <- a[setdiff(names(a), own)]
  a[order(names(a))]
}

f31_cols <- function(x) lapply(dplyr::ungroup(x), identity)

# A tbl_gpu against the data frame dplyr gives: attributes on the tbl_gpu, then
# class, attributes and data of the collected result, which is returned.
f31_expect_meta <- function(got, want, info = NULL) {
  expect_true(is_tbl_gpu(got), info = info)
  expect_identical(f31_attrs(got), f31_attrs(want), info = info)
  out <- collect(got)
  expect_identical(class(out), class(want), info = info)
  expect_identical(f31_attrs(out), f31_attrs(want), info = info)
  expect_identical(dplyr::group_vars(out), dplyr::group_vars(want), info = info)
  expect_equal(f31_cols(out), f31_cols(want), info = info)
  invisible(out)
}

# `pipeline` on `df` with dplyr and on the GPU, eager and lazy.
expect_meta_like_dplyr <- function(df, pipeline, info = pipeline_text(pipeline)) {
  want <- pipeline(df)
  for (lazy in c(FALSE, TRUE)) {
    out <- f31_expect_meta(pipeline(tbl_gpu(df, lazy = lazy)), want, sprintf("lazy = %s: %s", lazy, info))
  }
  invisible(out)
}

f31_ungrouped_verbs <- list(
  filter = function(d) dplyr::filter(d, x > 1),
  filter_by = function(d) dplyr::filter(d, x > mean(x), .by = g),
  filter_out = function(d) dplyr::filter_out(d, x > 3),
  mutate = function(d) dplyr::mutate(d, y = x * 2),
  mutate_by = function(d) dplyr::mutate(d, m = mean(x), .by = g),
  transmute = function(d) dplyr::transmute(d, y = x + 1),
  select = function(d) dplyr::select(d, x),
  rename = function(d) dplyr::rename(d, w = x),
  relocate = function(d) dplyr::relocate(d, x),
  arrange = function(d) dplyr::arrange(d, x),
  slice = function(d) dplyr::slice(d, 2:3),
  slice_by = function(d) dplyr::slice(d, dplyr::n(), .by = g),
  slice_head = function(d) dplyr::slice_head(d, n = 2),
  slice_max = function(d) dplyr::slice_max(d, x, n = 2),
  distinct = function(d) dplyr::distinct(d, g),
  count = function(d) dplyr::count(d, g),
  add_count = function(d) dplyr::add_count(d, g),
  summarise = function(d) dplyr::summarise(d, s = sum(x)),
  summarise_by = function(d) dplyr::summarise(d, s = sum(x), .by = g),
  tally = function(d) dplyr::tally(d)
)

test_that("ungrouped verbs keep attributes and class like dplyr", {
  skip_if_no_gpu()
  for (verb in f31_ungrouped_verbs) {
    expect_meta_like_dplyr(f31_df, verb)
    expect_meta_like_dplyr(f31_tbl, verb)
  }
})

test_that("summarise() drops attributes but keeps the bare data.frame class", {
  skip_if_no_gpu()
  out <- expect_meta_like_dplyr(f31_df, function(d) dplyr::summarise(d, n = dplyr::n()))
  expect_identical(class(out), "data.frame")
  expect_null(attr(out, "foo"))
})

test_that("upload and collect round-trip attributes and the bare class", {
  skip_if_no_gpu()
  gt <- tbl_gpu(f31_df)
  expect_identical(attr(gt, "foo"), "bar")
  expect_identical(attr(gt, "n"), 1:2)
  out <- collect(gt)
  expect_identical(class(out), "data.frame")
  expect_identical(f31_attrs(out), f31_attrs(f31_df))
  expect_equal(f31_cols(out), f31_cols(f31_df))

  tb <- collect(tbl_gpu(f31_tbl))
  expect_identical(class(tb), c("tbl_df", "tbl", "data.frame"))
  expect_identical(attr(tb, "foo"), "bar")

  # A plain data.frame without attributes stays plain too.
  plain <- collect(tbl_gpu(data.frame(a = 1:3)))
  expect_identical(class(plain), "data.frame")
  expect_identical(names(attributes(plain))[order(names(attributes(plain)))],
                   c("class", "names", "row.names"))
})

test_that("attributes set on a tbl_gpu with attr<- propagate like dplyr's", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(data.frame(g = c(1, 1, 2), x = c(1, 2, 1)), lazy = lazy)
    attr(gt, "foo") <- "bar"
    expect_identical(attr(dplyr::filter(gt, x > mean(x), .by = g), "foo"), "bar")
    expect_identical(attr(dplyr::mutate(gt, x = mean(x), .by = g), "foo"), "bar")
    expect_identical(attr(dplyr::slice(gt, dplyr::n(), .by = g), "foo"), "bar")
    out <- dplyr::select(gt, x)
    expect_identical(attr(out, "foo"), "bar")
    expect_identical(attr(collect(out), "foo"), "bar")
    out <- dplyr::count(gt, g)
    expect_identical(attr(out, "foo"), "bar")
    expect_identical(class(collect(out)), "data.frame")
  }
})

test_that("group_by() keeps attributes and gives a grouped tibble; grouped verbs drop them", {
  skip_if_no_gpu()
  for (df in list(f31_df, f31_tbl)) {
    expect_meta_like_dplyr(df, function(d) dplyr::group_by(d, g))
    expect_meta_like_dplyr(df, function(d) dplyr::group_by(dplyr::group_by(d, g), x, .add = TRUE))
    expect_meta_like_dplyr(df, function(d) dplyr::group_by(d))
    expect_meta_like_dplyr(df, function(d) dplyr::ungroup(dplyr::group_by(d, g)))
    expect_meta_like_dplyr(df, function(d) dplyr::filter(dplyr::group_by(d, g), x > 1))
    expect_meta_like_dplyr(df, function(d) dplyr::mutate(dplyr::group_by(d, g), y = x))
    expect_meta_like_dplyr(df, function(d) dplyr::arrange(dplyr::group_by(d, g), x))
    expect_meta_like_dplyr(df, function(d) dplyr::summarise(dplyr::group_by(d, g), s = sum(x)))
    expect_meta_like_dplyr(df, function(d) dplyr::count(dplyr::group_by(d, g)))
    expect_meta_like_dplyr(df, function(d) dplyr::ungroup(d))
  }
})

test_that("regrouping a grouped table follows dplyr: partial ungroup keeps, computed or empty group_by drops", {
  skip_if_no_gpu()
  df <- structure(data.frame(g = c(1, 1, 2), h = c(1, 2, 2), x = c(1, 2, 3)), foo = "bar")
  gh <- function(d) dplyr::group_by(d, g, h)
  expect_meta_like_dplyr(df, function(d) dplyr::group_by(gh(d)))
  expect_meta_like_dplyr(df, function(d) dplyr::group_by(gh(d), .add = TRUE))
  expect_meta_like_dplyr(df, function(d) dplyr::ungroup(gh(d), h))
  expect_meta_like_dplyr(df, function(d) dplyr::ungroup(gh(d), g, h))
  expect_meta_like_dplyr(df, function(d) dplyr::ungroup(gh(d)))
  expect_meta_like_dplyr(df, function(d) dplyr::group_by(gh(d), k = x * 2, .add = TRUE))
  expect_meta_like_dplyr(df, function(d) dplyr::group_by(gh(d), x, .add = TRUE))
  expect_meta_like_dplyr(df, function(d) dplyr::group_by(gh(d), x))
  expect_meta_like_dplyr(df, function(d) dplyr::group_by(gh(d), .data$x))
  expect_meta_like_dplyr(df, function(d) dplyr::group_by(gh(d), dplyr::pick(x)))
})

test_that("head() and tail() keep the attributes like dplyr", {
  skip_if_no_gpu()
  expect_meta_like_dplyr(f31_df, function(d) head(dplyr::group_by(d, g), 2))
  expect_meta_like_dplyr(f31_df, function(d) tail(dplyr::group_by(d, g), 2))
  expect_meta_like_dplyr(f31_df, function(d) head(d, 2))
})

test_that("mutating and filtering joins keep x's attributes and class", {
  skip_if_no_gpu()
  joins <- list(
    function(a, b) dplyr::left_join(a, b, by = "g"),
    function(a, b) dplyr::inner_join(a, b, by = "g"),
    function(a, b) dplyr::right_join(a, b, by = "g"),
    function(a, b) dplyr::full_join(a, b, by = "g"),
    function(a, b) dplyr::semi_join(a, b, by = "g"),
    function(a, b) dplyr::anti_join(a, b, by = "g"),
    function(a, b) dplyr::cross_join(a, b)
  )
  for (j in joins) {
    # x is a data.frame with attributes
    expect_meta_like_dplyr(f31_df, function(d) j(d, upload_like(d, f31_y)), pipeline_text(j))
    # x is the data.frame y, the right side a tibble: y's attributes and class win
    expect_meta_like_dplyr(f31_y, function(d) j(d, upload_like(d, f31_tbl)), pipeline_text(j))
  }
  # grouped x: dplyr drops the attributes
  expect_meta_like_dplyr(f31_df, function(d) {
    dplyr::left_join(dplyr::group_by(d, g), upload_like(d, f31_y), by = "g")
  })
})

test_that("nest_join() keeps x's attributes and y's inside the list column", {
  skip_if_no_gpu()
  df1 <- structure(data.frame(x = c(1, 2), y = c(3, 4)), foo = 1)
  df2 <- structure(data.frame(x = c(1, 2), z = c(3, 4)), foo = 2)
  # dplyr names the list column after the `y` expression, so name it here.
  out <- nest_join(tbl_gpu(df1), tbl_gpu(df2), by = "x", name = "df2")
  expect_identical(attr(out, "foo"), 1)
  inner <- if (is_tbl_gpu(out)) collect(out)$df2 else out$df2
  expect_identical(attr(inner[[1]], "foo"), 2)
})

test_that("bind_rows() and bind_cols() take the first input's attributes and class", {
  skip_if_no_gpu()
  d1 <- data.frame(a = 1:4, b = c(1L, 1L, 2L, 2L))
  for (lazy in c(FALSE, TRUE)) {
    up <- function(d) tbl_gpu(d, lazy = lazy)
    f31_expect_meta(bind_rows(up(f31_df), up(f31_y)), dplyr::bind_rows(f31_df, f31_y))
    f31_expect_meta(bind_rows(up(f31_y), up(f31_df)), dplyr::bind_rows(f31_y, f31_df))
    f31_expect_meta(bind_rows(up(f31_tbl), up(f31_df)), dplyr::bind_rows(f31_tbl, f31_df))
    f31_expect_meta(bind_cols(up(d1), up(f31_df)), dplyr::bind_cols(d1, f31_df))
    f31_expect_meta(bind_cols(up(f31_df), up(d1)), dplyr::bind_cols(f31_df, d1))
    f31_expect_meta(bind_cols(up(f31_tbl), up(d1)), dplyr::bind_cols(f31_tbl, d1))
  }
  expect_identical(class(collect(bind_cols(tbl_gpu(f31_df), tbl_gpu(f31_df)))), "data.frame")
})

test_that("compute(), as_lazy() and as_eager() keep attributes and class", {
  skip_if_no_gpu()
  gt <- tbl_gpu(f31_df, lazy = TRUE) |> dplyr::filter(x > 1)
  for (out in list(compute(gt), as_eager(gt), as_lazy(as_eager(gt)))) {
    expect_identical(f31_attrs(out), f31_attrs(f31_df))
    col <- collect(out)
    expect_identical(class(col), "data.frame")
    expect_identical(attr(col, "foo"), "bar")
  }
})

test_that("CPU fallback verbs keep attributes and class as dplyr does", {
  skip_if_no_gpu()
  expect_meta_like_dplyr(f31_df, function(d) dplyr::rows_append(d, upload_like(d, data.frame(g = 9, x = 9))))
})

test_that("zero-row inputs keep attributes and class", {
  skip_if_no_gpu()
  df <- f31_df[0, ]
  attr(df, "foo") <- "bar"
  expect_meta_like_dplyr(df, function(d) dplyr::filter(d, x > 1))
  expect_meta_like_dplyr(df, function(d) dplyr::mutate(d, y = x))
  expect_meta_like_dplyr(df, function(d) dplyr::summarise(d, n = dplyr::n()))
})

test_that("uploading a grouped_df does not store its groups as an attribute", {
  skip_if_no_gpu()
  gdf <- dplyr::group_by(f31_tbl, g)
  gt <- tbl_gpu(gdf)
  expect_null(attr(gt, "groups"))
  expect_identical(attr(gt, "foo"), "bar")
  out <- collect(gt)
  expect_identical(class(out), class(gdf))
  expect_identical(f31_attrs(out), f31_attrs(gdf))
})

test_that("as_tibble() and as.data.frame() treat attributes and class like on the data frame", {
  skip_if_no_gpu()
  # ungrouped tables keep the attributes, grouped ones drop them
  cases <- list(
    list(tbl_gpu(f31_df), f31_df),
    list(dplyr::group_by(tbl_gpu(f31_df), g), dplyr::group_by(f31_df, g))
  )
  for (case in cases) {
    for (convert in list(tibble::as_tibble, as.data.frame)) {
      got <- convert(case[[1]])
      want <- convert(case[[2]])
      expect_identical(f31_attrs(got), f31_attrs(want))
      expect_identical(class(got), class(want))
    }
  }
})

test_that("group_data() of an ungrouped data.frame is a bare data.frame", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    df <- data.frame(x = 1:3)
    gd <- dplyr::group_data(tbl_gpu(df, lazy = lazy))
    expect_identical(class(gd), class(dplyr::group_data(df)))
    expect_equal(gd$.rows, dplyr::group_data(df)$.rows)
    tb <- tibble::tibble(x = 1:3)
    expect_identical(class(dplyr::group_data(tbl_gpu(tb, lazy = lazy))), class(dplyr::group_data(tb)))
    gg <- dplyr::group_by(tbl_gpu(df, lazy = lazy), x)
    expect_identical(class(dplyr::group_data(gg)), class(dplyr::group_data(dplyr::group_by(df, x))))
  }
})

test_that("tbl_sum() reports a tibble with its groups for a grouped table", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 1, 2, 2))
  expect_identical(
    pillar::tbl_sum(dplyr::group_by(tbl_gpu(df), x)),
    pillar::tbl_sum(dplyr::group_by(df, x))
  )
  tb <- tibble::tibble(x = c(1, 1, 2, 2))
  expect_identical(pillar::tbl_sum(tbl_gpu(tb)), pillar::tbl_sum(tb))
  sum_df <- pillar::tbl_sum(tbl_gpu(df))
  expect_identical(names(sum_df), "A data frame")
  expect_identical(unname(sum_df), unname(pillar::tbl_sum(tb)))
  # the group count is formatted
  many <- data.frame(g = 1:1500, v = 1)
  expect_identical(
    pillar::tbl_sum(dplyr::group_by(tbl_gpu(many), g)),
    pillar::tbl_sum(dplyr::group_by(many, g))
  )
})

test_that("with_groups() restores the original class and attributes", {
  skip_if_no_gpu()
  expect_meta_like_dplyr(f31_df, function(d) dplyr::with_groups(d, g, dplyr::mutate, m = mean(x)))
  gf <- dplyr::group_by(tbl_gpu(f31_df), g)
  expect_identical(dplyr::group_vars(dplyr::with_groups(gf, x, dplyr::mutate, m = mean(x))), "g")
})

test_that("vec_cast() takes the target's class and drops the attributes", {
  skip_if_no_gpu()
  df <- data.frame(g = 1:2, v = 3:4)
  tb <- tibble::tibble(g = 1:2, v = 3:4)
  x <- tbl_gpu(structure(df, foo = "bar"))
  for (to in list(tb, dplyr::group_by(tb, g))) {
    res <- vctrs::vec_cast(x, tbl_gpu(to))
    expect_null(.subset2(res, "bare_df"))
    expect_null(attr(res, "foo"))
    expect_identical(class(collect(res)), class(to))
    expect_identical(class(collect(res)), class(vctrs::vec_cast(df, to)))
    expect_identical(dplyr::group_vars(collect(res)), dplyr::group_vars(to))
  }
  # and a bare target keeps the bare class
  expect_identical(class(collect(vctrs::vec_cast(tbl_gpu(tb), tbl_gpu(df)))), "data.frame")
})

test_that("a stale bare_df flag never strips a grouped table's class", {
  skip_if_no_gpu()
  gt <- dplyr::group_by(tbl_gpu(data.frame(g = 1:2, v = 3:4)), g)
  gt <- cuplyr:::set_tbl_gpu_field(gt, "bare_df", TRUE)
  expect_s3_class(collect(gt), "grouped_df")
  expect_s3_class(tibble::as_tibble(gt), "tbl_df")
})
