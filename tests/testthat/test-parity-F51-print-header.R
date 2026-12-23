# print() of a tbl_gpu: tibble's header for the same data, named "A tbl_gpu",
# over a glimpse-style body.
#
# - An eager table, or a lazy one with nothing pending, prints tibble's header
#   for the same tbl_sum(): padding, the x/× symbol, big marks and wrapping
#   are pillar's.
# - A lazy table with pending operations runs the plan once and prints the
#   result under "# A tbl_gpu [lazy]: ..." (more in test-parity-F80-print.R). If
#   the plan fails it prints "?? x k", the grouping, the result's schema, the
#   number of pending operations and the condition message.
# - pillar::tbl_sum() returns dplyr's own values.

f51_df <- function() {
  tibble::tibble(g = c(1, 1, 2), x = c("a", "b", NA))
}

printed <- function(x, ...) utils::capture.output(print(x, ...))

# The leading "#" lines of a print.
f51_header <- function(lines) lines[cumsum(!startsWith(lines, "#")) == 0L]

f51_body <- function(lines) lines[startsWith(lines, "$ ")]

# `gpu` prints the header tibble prints for `tib`. A tibble without a body has
# its footer ("# i ...") right after the header.
f51_expect_header <- function(gpu, tib, ...) {
  want <- tibble_print_as_tbl_gpu(tib, ...)
  want <- want[!grepl("^# (\u2139|i) ", want)]
  expect_identical(f51_header(printed(gpu, ...)), f51_header(want))
}

f51_same_header <- function(df, pipeline, ...) {
  f51_expect_header(pipeline(tbl_gpu(df)), pipeline(df), ...)
}

# Every plan fails from here on: print() must show its failure view of `x`, with
# nothing run. `schema` is the result's named column types, `pending` the number
# of operations and `grouping` the regexp of the grouping line, if there is one.
f51_expect_failure_view <- function(x, schema, pending, grouping = NULL) {
  force(x)
  testthat::local_mocked_bindings(
    lower_and_execute = function(...) stop("f51: plan not run"),
    .package = "cuplyr"
  )
  out <- printed(x)
  columns <- paste0(names(schema), " <", schema, ">", collapse = ", ")
  expect_match(out, "^#")
  expect_false(any(grepl("A tbl_gpu:|GPU tibble|preview unavailable", out)))
  expect_match(out[1], paste0("^# A tbl_gpu \\[lazy\\]: \\?\\? . ", length(schema), "$"))
  expect_match(out, paste0("^# Schema:\\s+", columns, "\\s*$"), all = FALSE)
  expect_match(out, paste0("^# Operations pending:\\s+", pending, "\\s*$"), all = FALSE)
  expect_match(out, "^# Plan failed: f51: plan not run$", all = FALSE)
  grouping_lines <- grep("Groups|Rowwise", out, value = TRUE)
  if (is.null(grouping)) {
    expect_length(grouping_lines, 0L)
  } else {
    expect_match(grouping_lines, paste0("^# ", grouping, "\\s*$"))
    expect_length(grouping_lines, 1L)
  }
}

# ---------------------------------------------------------------------------
# Eager tables
# ---------------------------------------------------------------------------

test_that("an ungrouped tbl_gpu prints '# A tbl_gpu: n x m' like tibble's header", {
  skip_if_no_gpu()
  df <- f51_df()
  out <- printed(tbl_gpu(df))
  expect_identical(out[1], "# A tbl_gpu: 3 x 2")
  f51_same_header(df, identity)
  expect_match(out, "^\\$ g\\s+<dbl> 1, 1, 2", all = FALSE)
  expect_match(out, "^\\$ x\\s+<chr>", all = FALSE)
})

test_that("a bare data.frame upload also prints 'A tbl_gpu', while tbl_sum() keeps 'A data frame'", {
  skip_if_no_gpu()
  df <- as.data.frame(f51_df())
  gpu <- tbl_gpu(df)
  f51_expect_header(gpu, tibble::as_tibble(df))
  expect_identical(names(pillar::tbl_sum(gpu)), "A data frame")
})

test_that("grouped tables keep the '# Groups:' line, formatted like tibble", {
  skip_if_no_gpu()
  df <- f51_df()
  f51_same_header(df, function(d) dplyr::group_by(d, g))
  f51_same_header(df, function(d) dplyr::group_by(d, g, x))
  # NA key forms its own group
  f51_same_header(df, function(d) dplyr::group_by(d, x))
  out <- printed(dplyr::group_by(tbl_gpu(df), g))
  expect_identical(out[1:2], c("# A tbl_gpu: 3 x 2", "# Groups:    g [2]"))
})

test_that("rowwise tables show tibble's '# Rowwise:' line, never Groups", {
  skip_if_no_gpu()
  df <- f51_df()
  f51_same_header(df, function(d) dplyr::rowwise(d, g))
  f51_same_header(df, function(d) dplyr::rowwise(d, g, x))
  f51_same_header(df, function(d) dplyr::rowwise(d))
  expect_no_match(printed(dplyr::rowwise(tbl_gpu(df), g)), "Groups:")
})

test_that("zero rows, zero columns and big row counts format like tibble", {
  skip_if_no_gpu()
  f51_same_header(f51_df()[0, ], identity)
  f51_same_header(tibble::tibble(), identity)
  big <- tibble::tibble(a = seq_len(12345L), k = rep(1:5, length.out = 12345L))
  f51_same_header(big, identity)
  expect_identical(printed(tbl_gpu(big))[1], "# A tbl_gpu: 12,345 x 2")
  f51_same_header(big, function(d) dplyr::group_by(d, a))
  f51_same_header(big, function(d) dplyr::group_by(d, k))
})

# testthat runs with cli.unicode = FALSE (the "x" above); with unicode on,
# pillar writes the multiplication sign and so must the header.
test_that("the header follows pillar's unicode setting", {
  skip_if_no_gpu()
  withr::local_options(cli.unicode = TRUE)
  df <- f51_df()
  expect_identical(printed(tbl_gpu(df))[1], "# A tbl_gpu: 3 \u00d7 2")
  f51_same_header(df, identity)
  f51_same_header(df, function(d) dplyr::group_by(d, g))
})

test_that("print() returns its input invisibly", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(f51_df())
  utils::capture.output(res <- withVisible(print(gpu)))
  expect_false(res$visible)
  expect_identical(res$value, gpu)
})

# ---------------------------------------------------------------------------
# Lazy tables
# ---------------------------------------------------------------------------

test_that("a lazy table with nothing pending prints the eager header", {
  skip_if_no_gpu()
  df <- f51_df()
  f51_expect_header(tbl_gpu(df, lazy = TRUE), df)
  f51_expect_header(dplyr::group_by(tbl_gpu(df, lazy = TRUE), g), dplyr::group_by(df, g))
  # a computed lazy pipeline has nothing pending either
  done <- dplyr::compute(dplyr::filter(tbl_gpu(df, lazy = TRUE), g > 1))
  f51_expect_header(done, dplyr::filter(df, g > 1))
})

test_that("a lazy table prints its computed rows, and its schema and step count when the plan fails", {
  skip_if_no_gpu()
  lz <- tbl_gpu(f51_df(), lazy = TRUE) |>
    dplyr::filter(g > 1) |>
    dplyr::mutate(y = g * 2)
  out <- printed(lz)
  expect_match(out[1], "^# A tbl_gpu \\[lazy\\]: 1 . 3$")
  expect_match(out, "^\\$ y\\s+<dbl> 4", all = FALSE)
  expect_no_match(out, "^# Schema|^# Operations")
  expect_true(has_pending_ops(lz))
  f51_expect_failure_view(lz, c(g = "dbl", x = "chr", y = "dbl"), pending = 2)
})

test_that("a pending lazy join prints its result, and the result's schema when the plan fails", {
  skip_if_no_gpu()
  keys <- tibble::tibble(g = c(1, 2), lab = c("one", "two"))
  lz <- dplyr::left_join(tbl_gpu(f51_df(), lazy = TRUE), tbl_gpu(keys, lazy = TRUE), by = "g")
  out <- printed(lz)
  expect_match(out[1], "^# A tbl_gpu \\[lazy\\]: 3 . 3$")
  expect_match(out, "^\\$ lab\\s+<chr>", all = FALSE)
  f51_expect_failure_view(lz, c(g = "dbl", x = "chr", lab = "chr"), pending = 1)
})

test_that("a grouped lazy table with pending operations prints its groups under a [lazy] header", {
  skip_if_no_gpu()
  df <- f51_df()
  lz <- tbl_gpu(df, lazy = TRUE) |>
    dplyr::mutate(y = g + 1) |>
    dplyr::group_by(g)
  out <- printed(lz)
  expect_match(out[1], "^# A tbl_gpu \\[lazy\\]: 3 . 3$")
  expect_identical(out[2], "# Groups:    g [2]")
  # printing does not change what the pipeline returns
  expect_identical(
    tibble::as_tibble(collect(lz)),
    tibble::as_tibble(dplyr::group_by(dplyr::mutate(df, y = g + 1), g))
  )
  f51_expect_failure_view(lz, c(g = "dbl", x = "chr", y = "dbl"), pending = 1, grouping = "Groups:\\s+g")
})

test_that("a failed lazy plan still shows its group or rowwise vars, nothing run", {
  skip_if_no_gpu()
  lz <- tbl_gpu(tibble::tibble(g = c(1, 1, 2), id = 1:3, x = c(2, 4, 6)), lazy = TRUE)
  lab <- tbl_gpu(tibble::tibble(g = c(1, 2), lab = c("a", "b")), lazy = TRUE)
  schema <- c(g = "dbl", id = "int", x = "dbl")
  plain <- dplyr::filter(lz, x > 0)
  f51_expect_failure_view(plain, schema, pending = 1)
  f51_expect_failure_view(dplyr::group_by(plain, g), schema, pending = 1, grouping = "Groups:\\s+g")
  f51_expect_failure_view(dplyr::rowwise(plain, g, id), schema, pending = 1, grouping = "Rowwise:\\s+g, id")
  joined <- dplyr::left_join(dplyr::group_by(lz, g), lab, by = "g")
  f51_expect_failure_view(joined, c(schema, lab = "chr"), pending = 1, grouping = "Groups:\\s+g")
  # the pending operations of both sides of a join count
  both <- dplyr::left_join(plain, dplyr::mutate(lab, k = g * 2), by = "g") |> dplyr::mutate(z = k + 1)
  f51_expect_failure_view(both, c(schema, lab = "chr", k = "dbl", z = "dbl"), pending = 4)
})

# ---------------------------------------------------------------------------
# tbl_sum() and the number of groups
# ---------------------------------------------------------------------------

test_that("pillar::tbl_sum() still matches dplyr exactly", {
  skip_if_no_gpu()
  df <- f51_df()
  expect_identical(pillar::tbl_sum(tbl_gpu(df)), pillar::tbl_sum(df))
  for (verb in list(dplyr::group_by, dplyr::rowwise)) {
    expect_identical(pillar::tbl_sum(verb(tbl_gpu(df), g)), pillar::tbl_sum(verb(df, g)))
  }
})

# group_data() downloads an n-row permutation and makes one vector per group;
# the header needs only the number of groups. Tables with fixed group keys
# (filter or slice with `.preserve = TRUE`, any filter() of a `.drop = FALSE`
# table) know that number already.
test_that("printing a grouped table does not build group_data()", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(2, 1, 2, NA, NaN), h = c("a", "b", "a", NA, "c"), v = c(0.1, 0.9, 0.2, 0.8, 0.7))
  pipelines <- list(
    function(d) dplyr::group_by(d, g),
    function(d) dplyr::group_by(d, g, h),
    function(d) dplyr::filter(dplyr::group_by(d, g), v > 0.5, .preserve = TRUE),
    function(d) dplyr::slice(dplyr::group_by(d, g), 1, .preserve = TRUE),
    function(d) dplyr::filter(dplyr::group_by(d, g, .drop = FALSE), v > 0.5)
  )
  gpu <- lapply(pipelines, function(p) p(tbl_gpu(df, lazy = FALSE)))
  lazy <- lapply(pipelines[1:2], function(p) p(tbl_gpu(df, lazy = TRUE)))
  testthat::local_mocked_bindings(
    compute_group_data = function(...) stop("print() built group_data()"),
    .package = "cuplyr"
  )
  for (i in seq_along(pipelines)) {
    want <- pipelines[[i]](df)
    f51_expect_header(gpu[[i]], want)
    expect_identical(dplyr::n_groups(gpu[[i]]), dplyr::n_groups(want))
    if (i <= length(lazy)) f51_expect_header(lazy[[i]], want)
  }
})

test_that("cuplyr has no gibble names", {
  expect_false(any(grepl("gibble", ls(asNamespace("cuplyr"), all.names = TRUE), fixed = TRUE)))
})

test_that("the header's group count matches dplyr for NA/NaN keys and .drop = FALSE factors", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = c(2, 1, 2, NA, NaN, NaN),
    f = factor(c("a", "a", NA, "a", "c", "c"), levels = c("a", "b", "c", "d")),
    v = 1:6
  )
  pipelines <- list(
    function(d) dplyr::group_by(d, g),
    function(d) dplyr::group_by(d, f),
    function(d) dplyr::group_by(d, g, f),
    function(d) dplyr::group_by(d, f, .drop = FALSE),
    function(d) dplyr::group_by(d, f, g, .drop = FALSE)
  )
  for (pipeline in pipelines) {
    f51_same_header(df, pipeline)
    expect_identical(pillar::tbl_sum(pipeline(tbl_gpu(df))), pillar::tbl_sum(pipeline(df)))
    expect_identical(dplyr::n_groups(pipeline(tbl_gpu(df))), dplyr::n_groups(pipeline(df)))
  }
})

f51_keys_df <- function() {
  tibble::tibble(
    f = factor(c("a", "a", "b", NA, "b"), levels = c("a", "b", "c")),
    id = c(1, 2, 2, NA, 3),
    v = c(0.1, 0.9, 0.2, 0.7, 0.8)
  )
}

# Fixed keys win over the expansion to a factor key's unused levels.
test_that("count_groups() matches group_data() and dplyr with fixed keys", {
  skip_if_no_gpu()
  df <- f51_keys_df()
  pipelines <- list(
    function(d) dplyr::filter(dplyr::group_by(d, f, .drop = FALSE), v > 0.5),
    function(d) dplyr::filter(dplyr::group_by(d, f, .drop = FALSE), v > 5),
    function(d) dplyr::filter(dplyr::group_by(d, f, id, .drop = FALSE), v > 0.5),
    function(d) dplyr::slice(dplyr::group_by(d, f, .drop = FALSE), 2, .preserve = TRUE),
    function(d) dplyr::filter(dplyr::group_by(d, f), v > 0.5, .preserve = TRUE),
    # no fixed keys: the expanded count
    function(d) dplyr::group_by(d, f, .drop = FALSE)
  )
  for (pipeline in pipelines) {
    gpu <- pipeline(tbl_gpu(df))
    want <- dplyr::n_groups(pipeline(df))
    expect_identical(count_groups(gpu), nrow(compute_group_data(gpu)))
    expect_identical(dplyr::n_groups(gpu), want)
    expect_identical(nrow(dplyr::group_data(gpu)), want)
  }
})

test_that("the fixed-key count is read without a GPU groupby", {
  skip_if_no_gpu()
  df <- f51_keys_df()
  pipeline <- function(d) dplyr::filter(dplyr::group_by(d, id), v > 0.5, .preserve = TRUE)
  gpu <- pipeline(tbl_gpu(df))
  testthat::local_mocked_bindings(
    gpu_group_count = function(...) stop("counted on the GPU"),
    gpu_distinct_key_count = function(...) stop("counted on the GPU"),
    gpu_group_keys = function(...) stop("read the group keys on the GPU"),
    gpu_group_info = function(...) stop("built group info on the GPU"),
    .package = "cuplyr"
  )
  expect_identical(dplyr::n_groups(gpu), dplyr::n_groups(pipeline(df)))
})

# ---------------------------------------------------------------------------
# Width
# ---------------------------------------------------------------------------

# pillar's format_comment() wraps a header at the print width; continuation
# lines start with "#   ".
test_that("long Groups/Rowwise headers wrap like tibble's, and print(width =) is honoured", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    customer_identifier = 1, transaction_category = 2,
    region_of_purchase = 3, payment_method_used = 4
  )
  withr::local_options(width = 80)
  by_all <- function(d) dplyr::group_by(d, dplyr::across(dplyr::everything()))
  f51_same_header(df, by_all)
  header <- f51_header(printed(by_all(tbl_gpu(df))))
  expect_gte(length(header), 3L)
  expect_true(all(nchar(header) <= 80L))
  f51_same_header(df, function(d) dplyr::rowwise(d, dplyr::everything()))
  f51_same_header(df, function(d) dplyr::group_by(d, customer_identifier, transaction_category), width = 40)
})

# The print width is print(width =), then options(pillar.width), then
# getOption("width").
test_that("the header honours options(pillar.width) like tibble", {
  skip_if_no_gpu()
  df <- tibble::tibble(customer_identifier = 1, transaction_category = 2)
  withr::local_options(width = 80, pillar.width = 40)
  by_both <- function(d) dplyr::group_by(d, customer_identifier, transaction_category)
  f51_same_header(df, by_both)
  expect_gte(length(f51_header(printed(by_both(tbl_gpu(df))))), 3L)
  f51_same_header(df, by_both, width = 80)
  # the failure view's grouping line wraps at the same width
  lz <- by_both(dplyr::mutate(tbl_gpu(df, lazy = TRUE), z = 1))
  testthat::local_mocked_bindings(lower_and_execute = function(...) stop("plan not run"), .package = "cuplyr")
  out <- printed(lz)
  grp <- grep("^# Groups:", out)
  expect_length(grp, 1L)
  expect_true(startsWith(out[grp + 1L], "#   "))
})

# The body follows glimpse()'s width rule: an infinite width option
# (pillar.width / tibble.width = Inf, a common setting) does not let its lines
# run past the console; a finite option narrows them.
test_that("the body stays within the console under an infinite width option", {
  skip_if_no_gpu()
  wide <- tibble::as_tibble(stats::setNames(rep(list(strrep("x", 15)), 8), paste0("c", 1:8)))[rep(1, 10), ]
  long_names <- tibble::tibble(customer_identifier = 1, transaction_category = strrep("x", 15))[rep(1, 10), ]
  grouped <- dplyr::group_by(long_names, customer_identifier, transaction_category)
  gpu <- tbl_gpu(wide)
  gpu_grouped <- dplyr::group_by(tbl_gpu(long_names), customer_identifier, transaction_category)
  ellipsis <- "(\u2026|~)$"

  for (opt in c("pillar.width", "tibble.width")) {
    withr::with_options(stats::setNames(list(80, Inf), c("width", opt)), {
      f51_expect_header(gpu, wide)
      f51_expect_header(gpu_grouped, grouped)
      body <- f51_body(printed(gpu))
      body_grouped <- f51_body(printed(gpu_grouped))
      expect_length(body, 8L)
      expect_length(body_grouped, 2L)
      expect_true(all(nchar(c(body, body_grouped)) <= 80L), info = opt)
      expect_match(body_grouped[2], ellipsis, info = opt)
    })
  }

  withr::with_options(list(width = 80, pillar.width = 40), {
    expect_true(all(nchar(f51_body(printed(gpu))) <= 40L))
  })
  # 50, not 40: beside these 20-character names a width of 40 leaves under 10
  # characters for the values, and then the body never truncates
  withr::with_options(list(width = 80, pillar.width = 50), {
    body <- f51_body(printed(gpu_grouped))
    expect_true(all(nchar(body) <= 50L))
    expect_match(body[2], ellipsis)
  })
  # an explicit print(width =) sets the body width too
  expect_true(all(nchar(f51_body(printed(gpu, width = 50))) <= 50L))
})

test_that("print_width() follows pillar's option order", {
  withr::local_options(
    pillar.width = NULL, tibble.width = NULL, dplyr.width = NULL, width = 70
  )
  expect_identical(print_width(), 70L)
  withr::local_options(dplyr.width = 60)
  expect_identical(print_width(), 60)
  withr::local_options(tibble.width = 50)
  expect_identical(print_width(), 50)
  withr::local_options(pillar.width = 40)
  expect_identical(print_width(), 40)
  expect_identical(print_width(90), 90)
})

test_that("body_width() follows glimpse's rule: an infinite option falls back to the console", {
  withr::local_options(
    pillar.width = NULL, tibble.width = NULL, dplyr.width = NULL, width = 70
  )
  expect_identical(body_width(), 70L)
  withr::local_options(tibble.width = Inf)
  expect_identical(body_width(), 70L)
  withr::local_options(tibble.width = 50)
  expect_identical(body_width(), 50)
  # pillar.width wins, and an infinite pillar.width is not overridden by a
  # finite tibble.width (pillar's get_width_glimpse())
  withr::local_options(pillar.width = Inf)
  expect_identical(body_width(), 70L)
  withr::local_options(pillar.width = 40)
  expect_identical(body_width(), 40)
  # an explicit width is taken as given
  expect_identical(body_width(90), 90)
  expect_identical(body_width(Inf), Inf)
})
