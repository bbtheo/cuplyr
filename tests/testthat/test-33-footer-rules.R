# Rules of the footer pass (#33) beyond the acceptance fixtures: they are run on
# footers built here, with a small thrift-compact writer.

skip_if_no_gpu()

# --- a minimal thrift-compact writer ---------------------------------------
tc_varint <- function(v) {
  out <- raw(0)
  repeat {
    b <- v %% 128
    v <- v %/% 128
    if (v > 0) {
      out <- c(out, as.raw(b + 128))
    } else {
      return(c(out, as.raw(b)))
    }
  }
}
tc_zz <- function(v) tc_varint(if (v >= 0) 2 * v else -2 * v - 1)
# one field header with its (absolute) id; ids here stay small, so one byte
tc_field <- function(id, last, type) as.raw((id - last) * 16 + type)
tc_i32 <- function(id, last, v) c(tc_field(id, last, 5), tc_zz(v))
tc_bin <- function(id, last, x) {
  x <- if (is.character(x)) charToRaw(x) else x
  c(tc_field(id, last, 8), tc_varint(length(x)), x)
}
tc_list <- function(id, last, type, items) {
  n <- length(items)
  hdr <- if (n < 15) as.raw(n * 16 + type) else c(as.raw(0xF0 + type), tc_varint(n))
  c(tc_field(id, last, 9), hdr, unlist(items))
}
stop_b <- as.raw(0)

# SchemaElement: type (1), name (4), num_children (5)
elem_root <- function(n) c(tc_bin(4, 0, "schema"), tc_i32(5, 4, n), stop_b)
elem_leaf <- function(name, type) c(tc_i32(1, 0, type), tc_bin(4, 1, name), stop_b)

i32_bytes <- function(v) writeBin(as.integer(v), raw(), size = 4, endian = "little")
# Statistics: any of max (1), min (2), max_value (5), min_value (6)
stats <- function(max = NULL, min = NULL, max_value = NULL, min_value = NULL) {
  out <- raw(0); last <- 0
  for (f in list(list(1, max), list(2, min), list(5, max_value), list(6, min_value))) {
    if (!is.null(f[[2]])) {
      out <- c(out, tc_bin(f[[1]], last, f[[2]]))
      last <- f[[1]]
    }
  }
  c(out, stop_b)
}
# ColumnChunk with a ColumnMetaData: type (1), path_in_schema (3), statistics (12)
chunk <- function(type, path, st = NULL) {
  paths <- lapply(path, function(p) c(tc_varint(nchar(p)), charToRaw(p)))
  md <- c(tc_i32(1, 0, type), tc_list(3, 1, 8, paths))
  if (!is.null(st)) md <- c(md, tc_field(12, 3, 12), st)
  c(tc_field(3, 0, 12), md, stop_b, stop_b)
}
chunk_no_meta <- c(tc_i32(2, 0, 0), stop_b)  # file_offset only
footer <- function(schema, chunks, orders = NULL) {
  rg <- c(tc_list(1, 0, 12, chunks), stop_b)
  out <- c(tc_list(2, 0, 12, schema), tc_list(4, 2, 12, list(rg)))
  if (!is.null(orders)) out <- c(out, tc_list(7, 4, 12, orders))
  c(out, stop_b)
}

verdict <- function(bytes) parquet_stats_untrusted(bytes)
schema2 <- list(elem_root(2), elem_leaf("a", 1), elem_leaf("b", 1))
ok_stats <- stats(min_value = i32_bytes(1), max_value = i32_bytes(5))

test_that("the builder makes a footer the pass accepts", {
  v <- verdict(footer(schema2, list(chunk(1, "a", ok_stats), chunk(1, "b", ok_stats))))
  expect_true(v$parsed)
  expect_identical(v$columns, character())
})

test_that("a chunk of another physical type than the schema's is untrusted", {
  v <- verdict(footer(schema2, list(chunk(2, "a", ok_stats), chunk(1, "b", ok_stats))))
  expect_true(v$parsed)
  expect_identical(v$columns, "a")
})

test_that("a chunk without meta_data is untrusted", {
  v <- verdict(footer(schema2, list(chunk(1, "a", ok_stats), chunk_no_meta)))
  expect_true(v$parsed)
  expect_identical(v$columns, "b")
})

test_that("a column order other than TYPE_ORDER is untrusted", {
  type_order <- c(tc_field(1, 0, 12), stop_b, stop_b)
  other <- c(tc_field(2, 0, 12), stop_b, stop_b)  # a union member this pass doesn't know
  v <- verdict(footer(schema2, list(chunk(1, "a", ok_stats), chunk(1, "b", ok_stats)),
                      orders = list(type_order, other)))
  expect_true(v$parsed)
  expect_identical(v$columns, "b")
})

test_that("a lower bound above the upper one is untrusted whichever fields hold them", {
  hi <- i32_bytes(10); lo <- i32_bytes(12)
  cases <- list(
    stats(min_value = lo, max_value = hi),
    stats(min = lo, max = hi),
    stats(min_value = lo, max = hi),
    stats(min = lo, max_value = hi)
  )
  for (st in cases) {
    v <- verdict(footer(schema2, list(chunk(1, "a", st), chunk(1, "b", ok_stats))))
    expect_identical(v$columns, "a")
  }
  # min_value wins over a deprecated min, as in the reader
  st <- stats(min = lo, min_value = i32_bytes(3), max = hi)
  expect_identical(verdict(footer(schema2, list(chunk(1, "a", st), chunk(1, "b", ok_stats))))$columns,
                   character())
})

test_that("a chunk whose path is not its schema leaf is not parsed", {
  bad <- verdict(footer(schema2, list(chunk(1, "b", ok_stats), chunk(1, "a", ok_stats))))
  expect_false(bad$parsed)
  expect_identical(bad$columns, character())
  empty <- verdict(footer(schema2, list(chunk(1, character(), ok_stats), chunk(1, "b", ok_stats))))
  expect_false(empty$parsed)
  longer <- verdict(footer(schema2, list(chunk(1, c("x", "a"), ok_stats), chunk(1, "b", ok_stats))))
  expect_false(longer$parsed)
})

test_that("a nested leaf's chunk must carry its full path", {
  nested <- list(elem_root(2),
                 c(tc_bin(4, 0, "g"), tc_i32(5, 4, 1), stop_b), elem_leaf("x", 1),
                 elem_leaf("a", 1))
  good <- verdict(footer(nested, list(chunk(1, c("g", "x"), ok_stats), chunk(1, "a", ok_stats))))
  expect_true(good$parsed)
  short <- verdict(footer(nested, list(chunk(1, "x", ok_stats), chunk(1, "a", ok_stats))))
  expect_false(short$parsed)
})

test_that("a field id past 32767 is not parsed", {
  # after a good footer, unknown bool fields (0xF1: id += 15, no value bytes)
  # walk the id up past an i16
  good <- footer(schema2, list(chunk(1, "a", ok_stats), chunk(1, "b", ok_stats)))
  expect_true(verdict(good)$parsed)
  walked <- c(good[-length(good)], rep(as.raw(0xF1), 100), stop_b)
  expect_true(verdict(walked)$parsed)
  walked <- c(good[-length(good)], rep(as.raw(0xF1), 2200), stop_b)
  expect_false(verdict(walked)$parsed)
})
