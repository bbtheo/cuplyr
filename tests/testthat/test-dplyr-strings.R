# Parity tests for the base-R string functions that run on the GPU in
# filter()/mutate(), with every NA rule. Not a regex conformance suite: arguments
# the GPU doesn't take (non-string paste() arguments, collapse =, ignore.case =,
# non-literal patterns and positions) fall back to the CPU, tested at the end.

test_dplyr_both("toupper()/tolower() match dplyr, including NA propagation",
                tibble::tibble(s = c("Hello World", "foo BAR", NA, "  trim me  ")),
                function(tbl) dplyr::mutate(tbl, u = toupper(s), l = tolower(s)))

test_dplyr_both("nchar() matches dplyr, including NA -> NA (not a length-2 placeholder)",
                tibble::tibble(s = c("Hello World", "foo BAR", NA, "")),
                function(tbl) dplyr::mutate(tbl, n = nchar(s)))

# start < 1 clamps up to 1, stop past the end to the string's length; start
# beyond the string or stop < start is empty.
test_dplyr_both("substr() matches dplyr's exact clamping rules",
                tibble::tibble(s = c("hello", "goodbye", NA, "")),
                function(tbl) {
                  dplyr::mutate(
                    tbl,
                    normal = substr(s, 1, 3),
                    neg_start = substr(s, -2, 3),
                    zero_start = substr(s, 0, 3),
                    past_end = substr(s, 2, 100),
                    start_past_len = substr(s, 10, 20),
                    stop_before_start = substr(s, 5, 2),
                    neg_stop = substr(s, 1, -1)
                  )
                })

test_dplyr_both("trimws() matches dplyr for which = both/left/right",
                tibble::tibble(s = c("  hi  ", "no_space", NA, "\tleading\t")),
                function(tbl) {
                  dplyr::mutate(
                    tbl,
                    both = trimws(s),
                    left = trimws(s, which = "left"),
                    right = trimws(s, which = "right")
                  )
                })

test_dplyr_both("paste0()/paste() match dplyr, including the NA -> literal 'NA' rule",
                tibble::tibble(a = c("foo", "BAR", NA, "banana"), b = c("x", "y", "z", NA)),
                function(tbl) {
                  dplyr::mutate(
                    tbl,
                    p0 = paste0(a, "-", b),
                    p1 = paste(a, b),
                    p2 = paste(a, b, sep = "_")
                  )
                })

test_dplyr_both("grepl() matches dplyr, including NA -> FALSE (not NA)",
                tibble::tibble(a = c("foo", "BAR", NA, "banana")),
                function(tbl) {
                  dplyr::mutate(tbl, hit = grepl("an", a), hit_fixed = grepl("an", a, fixed = TRUE))
                })

test_dplyr_both("grepl() as a filter() predicate matches dplyr",
                tibble::tibble(a = c("foo", "BAR", NA, "banana"), y = c(1, 2, 3, 4)),
                function(tbl) dplyr::filter(tbl, grepl("an", a) & y > 0))

test_dplyr_both("sub()/gsub() match dplyr, including NA propagation and fixed=TRUE",
                tibble::tibble(a = c("banana", NA, "aardvark")),
                function(tbl) {
                  dplyr::mutate(
                    tbl,
                    s1 = sub("a", "X", a),
                    s2 = gsub("a", "X", a),
                    s3 = sub("a", "X", a, fixed = TRUE),
                    s4 = gsub("a", "X", a, fixed = TRUE)
                  )
                })

# startsWith(NA, "a") is NA, where grepl("a", NA) is FALSE.
test_dplyr_both("startsWith()/endsWith() match dplyr, including NA propagation",
                tibble::tibble(a = c("foo", "BAR", NA, "banana")),
                function(tbl) dplyr::mutate(tbl, sw = startsWith(a, "b"), ew = endsWith(a, "a")))

# A string function used as an operand of a libcudf AST: its real type must be
# known there, or libcudf throws "non-matching operand types".
test_that("a string function's result nests correctly inside a comparison/arithmetic AST", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c("foo", "BAR", "banana"), y = c(1, 2, 3))

  expect_same_as_dplyr(df, function(tbl) dplyr::filter(tbl, toupper(a) == "BAR" | y > 2))
  expect_same_as_dplyr(df, function(tbl) dplyr::mutate(tbl, n2 = nchar(a) + 1L))
  expect_same_as_dplyr(df, function(tbl) dplyr::filter(tbl, nchar(a) > 3.5))
})

# cuDF's regex dialect is not R's TRE/PCRE: only what both share is tested.
test_dplyr_both("simple ASCII regex patterns in grepl()/sub()/gsub() match dplyr",
                tibble::tibble(a = c("foo123", "bar", "123baz", "BAZ99")),
                function(tbl) {
                  dplyr::mutate(
                    tbl,
                    has_digit = grepl("[0-9]+", a),
                    starts_digit = grepl("^[0-9]", a),
                    ends_digit = grepl("[0-9]$", a),
                    no_digits = gsub("[0-9]", "", a)
                  )
                })

# --- calls that fall back to the CPU --------------------------------------------

string_fallbacks <- list(
  "substr() with a non-constant start/stop falls back to CPU and matches dplyr" = list(
    tibble::tibble(s = c("hello", "goodbye"), k = c(1, 2)),
    function(d) dplyr::mutate(d, sub = substr(s, k, 3))
  ),
  "trimws(whitespace = ) falls back to CPU and matches dplyr" = list(
    tibble::tibble(s = c("--hi--", "--bye--")),
    function(d) dplyr::mutate(d, t = trimws(s, whitespace = "-"))
  ),
  # paste0("x", 4) is "x4", not "x4.0": the GPU doesn't format numbers
  "paste0() with a non-STRING argument falls back (the 'x4' vs '4.0' trap)" = list(
    tibble::tibble(a = c("x", "y")),
    function(d) dplyr::mutate(d, p = paste0(a, 4))
  ),
  "paste0(collapse = ) falls back to CPU and matches dplyr" = list(
    tibble::tibble(a = c("x", "y", "z")),
    function(d) dplyr::mutate(d, p = paste0(a, collapse = ","))
  ),
  "grepl(ignore.case = TRUE) falls back to CPU and matches dplyr" = list(
    tibble::tibble(a = c("foo", "BAR", "banana")),
    function(d) dplyr::mutate(d, h = grepl("BAN", a, ignore.case = TRUE))
  )
)

for (name in names(string_fallbacks)) {
  test_that(name, {
    skip_if_no_gpu()
    withr::local_options(cuplyr.fallback = "warn")
    df <- string_fallbacks[[name]][[1]]
    pipeline <- string_fallbacks[[name]][[2]]
    expect_warning(result <- pipeline(tbl_gpu(df)), "fell back to CPU evaluation")
    expect_equal(collect(result), pipeline(df))
  })
}

test_that("grepl() with a non-literal (column) pattern falls back to CPU and matches dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c("foo", "BAR", "banana"), pat = c("f", "B", "ban"))
  g <- tbl_gpu(df)

  withr::local_options(cuplyr.fallback = "warn")
  # base R's "argument 'pattern' has length > 1" warning comes up from the dplyr
  # rerun too: muffle that one only
  withCallingHandlers(
    expect_warning(
      result <- dplyr::mutate(g, h = grepl(pat, a)),
      "fell back to CPU evaluation"
    ),
    warning = function(w) {
      if (grepl("length > 1", conditionMessage(w))) invokeRestart("muffleWarning")
    }
  )
  expect_equal(collect(result), suppressWarnings(dplyr::mutate(df, h = grepl(pat, a))))
})
