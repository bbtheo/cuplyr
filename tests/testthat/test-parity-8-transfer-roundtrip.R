# Faster transfers between R and the GPU (#8): round-trip parity.
#
# tbl_gpu() (upload) and collect() (download) stage column data through a small
# pool of pinned host buffers with asynchronous copies. None of that may change
# a single value: every column type, NA, empty and one-row tables, sliced views
# and chunk boundaries must round-trip exactly as dplyr sees the data.
#
# The staging chunk size is set small with the internal hook
# gpu_transfer_set_chunk_bytes() so that modest test data spans many chunks
# (and chunk boundaries fall at row positions that are not multiples of 8).

p8_types_df <- function(n, seed = 1L) {
  set.seed(seed)
  pick <- function(pool) pool[sample.int(length(pool), n, replace = TRUE)]
  dbl <- pick(c(runif(50), -0, 1e300, -1e-300, 5e-324, Inf, -Inf, NaN, NA_real_))
  int <- pick(c(sample.int(1e6, 50), .Machine$integer.max, -.Machine$integer.max, 0L, NA_integer_))
  lgl <- pick(c(TRUE, FALSE, NA))
  chr <- pick(c("alpha", "", "café", "日本語", strrep("z", 300), NA_character_))
  fct <- factor(pick(c("lo", "mid", "hi", NA)), levels = c("lo", "mid", "hi", "unused"))
  ord <- factor(pick(c("s", "m", "l")), levels = c("s", "m", "l"), ordered = TRUE)
  date <- as.Date("2001-02-03") + pick(c(-40000L, -1L, 0L, 1L, 20000L, NA_integer_))
  posix <- as.POSIXct("2020-05-06 07:08:09", tz = "UTC") +
    pick(c(-1e9, -0.5, 0, 0.123456, 3.25, 1e9, 0.0078125, -0.0078125, NA_real_))
  posix_tz <- as.POSIXct("2020-05-06 07:08:09", tz = "America/New_York") +
    pick(c(-3600, 0, 7.5, NA_real_))
  # first and last rows NA where the type allows it: the edges of every chunk
  # pipeline and of the validity bitmap
  if (n > 0) {
    dbl[c(1, n)] <- NA
    int[c(1, n)] <- NA
    lgl[n] <- NA
    chr[1] <- NA
  }
  data.frame(dbl = dbl, int = int, lgl = lgl, chr = chr, fct = fct, ord = ord,
             date = date, posix = posix, posix_tz = posix_tz,
             stringsAsFactors = FALSE)
}

p8_with_i64 <- function(df) {
  set.seed(7)
  n <- nrow(df)
  vals <- bit64::as.integer64(c("9007199254740993", "-9007199254740993", "0", "1",
                                "-9223372036854775807", "9223372036854775807", NA))
  df$i64 <- vals[sample.int(length(vals), n, replace = TRUE)]
  df
}

p8_identity <- function(x) x

# A POSIXct as the GPU holds it: whole microseconds, a half rounded away from
# zero (llround(), not R's round(), which rounds half to even).
p8_micros <- function(x) {
  s <- as.numeric(x) * 1e6
  sign(s) * floor(abs(s) + 0.5) / 1e6
}

# Bit-exact comparison of a collected frame with its source, column by column:
# doubles compare bitwise (-0 vs 0, NaN vs NA), factors by codes and levels,
# POSIXct against the microsecond rounding the GPU type implies.
p8_expect_exact <- function(out, df, label = "") {
  out <- as.data.frame(out)
  expect_identical(names(out), names(df))
  for (nm in names(df)) {
    want <- df[[nm]]
    got <- out[[nm]]
    info <- paste(label, nm)
    if (inherits(want, "POSIXct")) {
      expect_s3_class(got, "POSIXct")
      expect_identical(attr(got, "tzone"), attr(want, "tzone"), info = info)
      expect_identical(as.numeric(got), p8_micros(want), info = info)
    } else if (inherits(want, "integer64")) {
      expect_identical(as.character(got), as.character(want), info = info)
    } else if (is.factor(want)) {
      expect_identical(got, want, info = info)
    } else {
      expect_identical(class(got), class(want), info = info)
      expect_identical(unclass(got), unclass(want), info = info)
      expect_true(identical(unclass(got), unclass(want), num.eq = FALSE),
                  info = paste(info, "(bitwise: -0, NaN and NA kept apart)"))
    }
  }
}

# Run `code` with the staging chunk set to `bytes`, restoring the old size.
p8_with_chunk <- function(bytes, code) {
  old <- gpu_transfer_set_chunk_bytes(bytes)
  on.exit(gpu_transfer_set_chunk_bytes(old), add = TRUE)
  force(code)
}

test_that("every column type round-trips like dplyr, eager and lazy, at edge sizes", {
  skip_if_no_gpu()
  for (n in c(0L, 1L, 7L, 8L, 9L, 63L, 64L, 65L, 1000L)) {
    df <- p8_types_df(n, seed = n)
    expect_same_as_dplyr(df, p8_identity)
    expect_same_as_dplyr_lazy(df, p8_identity)
    p8_expect_exact(collect(tbl_gpu(df, lazy = FALSE)), df, paste("n =", n))
  }
})

test_that("integer64 columns round-trip exactly", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  for (n in c(0L, 1L, 9L, 5000L)) {
    df <- p8_with_i64(p8_types_df(n, seed = 3L))
    out <- collect(tbl_gpu(df, lazy = FALSE))
    expect_s3_class(out$i64, "integer64")
    expect_identical(as.character(out$i64), as.character(df$i64))
    out_lazy <- collect(tbl_gpu(df, lazy = TRUE))
    expect_identical(as.character(out_lazy$i64), as.character(df$i64))
  }
})

test_that("all-NA and no-NA columns round-trip", {
  skip_if_no_gpu()
  n <- 777L
  df <- data.frame(
    dbl_na = rep(NA_real_, n), int_na = rep(NA_integer_, n),
    lgl_na = rep(NA, n), chr_na = rep(NA_character_, n),
    date_na = as.Date(rep(NA_real_, n)),
    posix_na = as.POSIXct(rep(NA_real_, n), tz = "UTC"),
    dbl = seq_len(n) / 3, int = seq_len(n), lgl = rep(c(TRUE, FALSE), length.out = n),
    chr = as.character(seq_len(n)),
    stringsAsFactors = FALSE
  )
  expect_same_as_dplyr(df, p8_identity)
  expect_same_as_dplyr_lazy(df, p8_identity)
})

test_that("columns spanning many small staging chunks round-trip exactly", {
  skip_if_no_gpu()
  df <- p8_types_df(100003L, seed = 11L)
  # One string longer than a whole chunk, next to empty strings.
  df$chr[c(5000L, 5001L, 5002L)] <- c(strrep("long", 5000), "", strrep("é", 3000))
  for (bytes in c(4096, 4096 * 3 + 8, 65536)) {
    p8_with_chunk(bytes, {
      expect_same_as_dplyr(df, p8_identity)
      expect_same_as_dplyr_lazy(df, p8_identity)
      p8_expect_exact(collect(tbl_gpu(df, lazy = FALSE)), df, paste("chunk", bytes))
    })
  }
})

test_that("integer64 spans small staging chunks", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- p8_with_i64(p8_types_df(50001L, seed = 5L))
  p8_with_chunk(4096, {
    out <- collect(tbl_gpu(df, lazy = FALSE))
    expect_identical(as.character(out$i64), as.character(df$i64))
  })
})

test_that("sliced views collect correctly across chunk boundaries", {
  skip_if_no_gpu()
  df <- p8_types_df(30011L, seed = 13L)
  gt <- tbl_gpu(df, lazy = FALSE)
  ptr <- unclass(gt)$ptr
  bounds <- list(c(0L, 30011L), c(3L, 30011L), c(1L, 2L), c(4093L, 4100L),
                 c(5L, 20005L), c(30010L, 30011L), c(17L, 17L))
  p8_with_chunk(4096, {
    for (b in bounds) {
      got <- gpu_collect_slice(ptr, names(df), b[[1]], b[[2]])
      rows <- seq_len(b[[2]] - b[[1]]) + b[[1]]
      want <- df[rows, , drop = FALSE]
      for (nm in c("dbl", "int", "lgl", "chr", "date")) {
        expect_true(identical(unclass(got[[nm]]), unclass(want[[nm]]), num.eq = FALSE),
                    info = paste(nm, b[[1]], b[[2]]))
      }
      expect_identical(as.numeric(got$posix), p8_micros(want$posix),
                       info = paste("posix", b[[1]], b[[2]]))
    }
  })
})

test_that("verbs over a chunked upload match dplyr (the GPU sees the finished copy)", {
  skip_if_no_gpu()
  n <- 400009L
  set.seed(17)
  df <- data.frame(g = sample(c("a", "b", "c", NA), n, replace = TRUE),
                   x = replace(runif(n), sample.int(n, 999), NA),
                   k = sample.int(50L, n, replace = TRUE),
                   d = as.Date("2020-01-01") + sample.int(500L, n, replace = TRUE),
                   stringsAsFactors = FALSE)
  pipe_mut <- function(t) dplyr::mutate(t, y = x * 2 + k, e = d + 1L)
  pipe_sum <- function(t) {
    t |>
      dplyr::group_by(g) |>
      dplyr::summarise(s = sum(x, na.rm = TRUE), n = dplyr::n(), m = max(d), .groups = "drop")
  }
  pipe_filter <- function(t) dplyr::filter(t, k %in% c(3L, 7L, 11L), !is.na(x))
  for (bytes in c(8192, NA)) {
    run <- function() {
      expect_same_as_dplyr(df, pipe_mut)
      expect_same_as_dplyr_lazy(df, pipe_mut)
      expect_same_as_dplyr(df, pipe_sum, arrange_by = "g")
      expect_same_as_dplyr_lazy(df, pipe_sum, arrange_by = "g")
      expect_same_as_dplyr(df, pipe_filter)
      expect_same_as_dplyr_lazy(df, pipe_filter)
    }
    if (is.na(bytes)) run() else p8_with_chunk(bytes, run())
  }
})

test_that("grouped and rowwise data frames upload and collect like dplyr", {
  skip_if_no_gpu()
  df <- p8_types_df(5003L, seed = 19L)
  grouped <- dplyr::group_by(df, fct, lgl)
  rw <- dplyr::rowwise(df, int)
  # The oracle ungroups its input (as_tibble()), so grouped and rowwise uploads
  # are checked directly: same rows, same group structure.
  p8_with_chunk(4096, {
    expect_same_as_dplyr(df, function(t) dplyr::group_by(t, fct, lgl))
    expect_same_as_dplyr_lazy(df, function(t) dplyr::group_by(t, fct, lgl))
    expect_same_as_dplyr(df, function(t) dplyr::group_by(t, ord))
    for (lazy in c(FALSE, TRUE)) {
      out <- collect(tbl_gpu(grouped, lazy = lazy))
      expect_identical(dplyr::group_vars(out), c("fct", "lgl"))
      expect_identical(dplyr::group_data(out), dplyr::group_data(grouped))
      p8_expect_exact(dplyr::ungroup(out), df, paste("grouped, lazy =", lazy))
      out_rw <- collect(tbl_gpu(rw, lazy = lazy))
      expect_s3_class(out_rw, "rowwise_df")
      expect_identical(dplyr::group_vars(out_rw), "int")
      p8_expect_exact(dplyr::ungroup(out_rw), df, paste("rowwise, lazy =", lazy))
    }
  })
})

test_that("vector constants and %in% sets upload through the same layer", {
  skip_if_no_gpu()
  n <- 60001L
  set.seed(23)
  df <- data.frame(x = sample.int(1e5, n, replace = TRUE),
                   s = sample(c(letters, NA), n, replace = TRUE),
                   stringsAsFactors = FALSE)
  set_int <- sample.int(1e5, 20000)
  set_chr <- c("a", "q", "z", NA)
  vec <- replace(runif(n), c(1L, n), NA)
  p8_with_chunk(4096, {
    expect_same_as_dplyr(df, function(t) dplyr::filter(t, x %in% set_int))
    expect_same_as_dplyr_lazy(df, function(t) dplyr::filter(t, x %in% set_int))
    expect_same_as_dplyr(df, function(t) dplyr::filter(t, s %in% set_chr))
    expect_same_as_dplyr(df, function(t) dplyr::mutate(t, v = vec, w = x + v))
    expect_same_as_dplyr_lazy(df, function(t) dplyr::mutate(t, v = vec, w = x + v))
  })
})

test_that("timestamp upload warnings and counts are unchanged under chunked upload", {
  skip_if_no_gpu()
  n <- 20000L
  d <- as.Date("2020-01-01") + seq_len(n)
  d_frac <- d
  d_frac[c(3L, 9000L, n)] <- d_frac[c(3L, 9000L, n)] + 0.5
  d_frac[c(5L, 4100L)] <- as.Date(c(-10.25, -0.5))
  d_inf <- d
  d_inf[c(1L, 4097L, 12345L, n)] <- c(Inf, -Inf, Inf, -Inf)
  p <- as.POSIXct("2020-01-01", tz = "UTC") + seq_len(n)
  p[c(2L, 8191L, 8192L, 8193L, 19999L)] <- 1e300
  df <- data.frame(d_frac = d_frac, d_inf = d_inf, p = p)

  p8_with_chunk(4096, {
    w <- list()
    gt <- withCallingHandlers(
      tbl_gpu(df, lazy = FALSE),
      warning = function(cnd) {
        w[[length(w) + 1L]] <<- cnd
        invokeRestart("muffleWarning")
      }
    )
    classes <- vapply(w, function(cnd) class(cnd)[[1]], character(1))
    expect_setequal(classes, c("cuplyr_warning_fractional_date",
                               "cuplyr_warning_infinite_timestamp",
                               "cuplyr_warning_timestamp_out_of_range"))
    msg <- vapply(w, conditionMessage, character(1))
    expect_true(any(grepl("`d_frac`", msg[classes == "cuplyr_warning_fractional_date"])))
    expect_match(msg[classes == "cuplyr_warning_infinite_timestamp"], "`d_inf` (4 values)", fixed = TRUE)
    expect_match(msg[classes == "cuplyr_warning_timestamp_out_of_range"], "`p` (5 values)", fixed = TRUE)

    out <- collect(gt)
    expect_identical(unclass(out$d_frac), unclass(floor(unclass(d_frac))))
    want_inf <- unclass(d_inf)
    want_inf[!is.finite(want_inf)] <- NA
    expect_identical(unclass(out$d_inf), want_inf)
    want_p <- unclass(p)
    want_p[c(2L, 8191L, 8192L, 8193L, 19999L)] <- NA
    attributes(want_p) <- NULL
    expect_identical(as.numeric(out$p), want_p)
  })
})

test_that("strings in several encodings upload as UTF-8 across chunks", {
  skip_if_no_gpu()
  latin <- "caf\xe9"
  Encoding(latin) <- "latin1"
  n <- 30001L
  x <- rep(c("plain", latin, "naïve", "", NA), length.out = n)
  df <- data.frame(x = x, stringsAsFactors = FALSE)
  p8_with_chunk(4096, {
    out <- collect(tbl_gpu(df, lazy = FALSE))
    expect_identical(enc2utf8(out$x), enc2utf8(x))
    expect_same_as_dplyr(df, function(t) dplyr::filter(t, x == "café"))
  })
})

test_that("head() and print of a large table read the first rows", {
  skip_if_no_gpu()
  df <- p8_types_df(50000L, seed = 29L)
  p8_with_chunk(4096, {
    expect_same_as_dplyr(df, function(t) utils::head(t, 1234))
    expect_same_as_dplyr_lazy(df, function(t) utils::head(t, 9))
    gt <- tbl_gpu(df, lazy = FALSE)
    got <- gpu_head(unclass(gt)$ptr, 4099L, names(df))
    expect_identical(got$chr, df$chr[seq_len(4099L)])
    expect_identical(got$dbl, df$dbl[seq_len(4099L)])
  })
})

test_that("a large multi-column table round-trips with the default staging size", {
  skip_if_no_gpu()
  n <- 3000017L
  set.seed(31)
  df <- data.frame(
    i = replace(sample.int(1e9, n, replace = TRUE), sample.int(n, 1000), NA),
    x = replace(rnorm(n), sample.int(n, 1000), NA),
    l = sample(c(TRUE, FALSE, NA), n, replace = TRUE),
    d = as.Date("1990-01-01") + sample.int(20000L, n, replace = TRUE),
    p = as.POSIXct("2001-01-01", tz = "UTC") + sample.int(1e9, n, replace = TRUE) +
      sample(c(0, 0.25, 0.5, NA), n, replace = TRUE),
    f = factor(sample(c(month.name, NA), n, replace = TRUE)),
    s = sample(c(month.abb, "", NA), n, replace = TRUE),
    stringsAsFactors = FALSE
  )
  p8_expect_exact(collect(tbl_gpu(df, lazy = FALSE)), df, "eager")
  p8_expect_exact(collect(tbl_gpu(df, lazy = TRUE)), df, "lazy")
})

test_that("POSIXct exact halves of a microsecond round away from zero", {
  skip_if_no_gpu()
  x <- .POSIXct(c(0.0078125, -0.0078125, 1.0078125, -1.0078125, 2.5e-6, -2.5e-6, NA), tz = "UTC")
  df <- data.frame(p = rep(x, length.out = 7001L))
  p8_with_chunk(4096, {
    out <- collect(tbl_gpu(df, lazy = FALSE))
    expect_identical(as.numeric(out$p), p8_micros(df$p))
  })
  exact <- .POSIXct(c(0.0078125, -0.0078125, 1.0078125, -1.0078125, NA), tz = "UTC")
  expect_identical(as.numeric(collect(tbl_gpu(data.frame(p = exact)))$p),
                   c(7813, -7813, 1007813, -1007813, NA) / 1e6)
})

test_that("string downloads keep strings that share length and first and last bytes apart", {
  skip_if_no_gpu()
  head8 <- "ABCDEFGH"
  tail8 <- "12345678"
  pool <- c(
    paste0(head8, "x", tail8), paste0(head8, "y", tail8),                      # 17 bytes
    paste0(head8, strrep("m", 985), tail8), paste0(head8, strrep("n", 985), tail8),  # 1001 bytes
    paste0(head8, strrep("m", 492), "q", strrep("m", 492), tail8),             # 1001, one byte apart
    "12345678", "12345679",                                                   # 8 bytes
    "123456789012345", "123456789012346",                                     # 15 bytes
    "1234567890123456", "1234567890123457",                                   # 16 bytes
    "\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9", "\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e8", # 16 bytes UTF-8
    paste0(strrep("\u65e5", 6), "x"), paste0(strrep("\u65e5", 6), "y"),            # 19 bytes
    "", NA
  )
  set.seed(37)
  x <- pool[sample.int(length(pool), 50021L, replace = TRUE)]
  df <- data.frame(x = x, stringsAsFactors = FALSE)
  gt <- tbl_gpu(df, lazy = FALSE)
  ptr <- unclass(gt)$ptr
  for (bytes in c(4096, 12296, 65536, NA)) {
    run <- function() {
      expect_identical(collect(gt)$x, x, info = paste("chunk", bytes))
      got <- gpu_collect_slice(ptr, "x", 4091L, 30017L)$x
      expect_identical(got, x[4092:30017], info = paste("slice, chunk", bytes))
    }
    if (is.na(bytes)) run() else p8_with_chunk(bytes, run())
  }
})

test_that("other libcudf column types collect the same at any chunk size", {
  skip_if_no_gpu()
  n <- 20011L
  set.seed(41)
  ints <- as.character(sample(c(-5e5:5e5), n, replace = TRUE))
  ints[c(1L, 77L, n)] <- NA
  keys <- sample(c("k1", "k2", "k10", NA), n, replace = TRUE)
  cases <- list(
    DICTIONARY32 = keys,
    DICTIONARY32_INT8_INDICES = keys,
    TIMESTAMP_SECONDS = ints,
    TIMESTAMP_MILLISECONDS = ints,
    DURATION_DAYS = ints
  )
  for (type in names(cases)) {
    ptr <- gpu_test_make_column(type, cases[[type]], 0L)
    ref <- gpu_collect(ptr, "x")$x
    ref_slice <- gpu_collect_slice(ptr, "x", 3L, 12291L)$x
    if (startsWith(type, "DICTIONARY")) {
      expect_identical(as.character(ref), cases[[type]], info = type)
    }
    p8_with_chunk(4096, {
      expect_identical(gpu_collect(ptr, "x")$x, ref, info = type)
      expect_identical(gpu_collect_slice(ptr, "x", 3L, 12291L)$x, ref_slice, info = type)
    })
  }
})
