# Rules of the footer pass (#33) beyond the acceptance fixtures: they are run on
# footers built here, with a small thrift-compact writer.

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
tc_i64 <- function(id, last, v) c(tc_field(id, last, 6), tc_zz(v))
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
# with a type_length (2), for FIXED_LEN_BYTE_ARRAY
elem_leaf_len <- function(name, type, len) {
  c(tc_i32(1, 0, type), tc_i32(2, 1, len), tc_bin(4, 2, name), stop_b)
}

i32_bytes <- function(v) writeBin(as.integer(v), raw(), size = 4, endian = "little")
# Statistics: any of max (1), min (2), null_count (3), max_value (5), min_value (6)
stats <- function(max = NULL, min = NULL, max_value = NULL, min_value = NULL, null_count = NULL) {
  out <- raw(0); last <- 0
  for (f in list(list(1, max), list(2, min), list(3, null_count), list(5, max_value),
                 list(6, min_value))) {
    if (!is.null(f[[2]])) {
      out <- c(out, if (f[[1]] == 3) tc_i64(3, last, f[[2]]) else tc_bin(f[[1]], last, f[[2]]))
      last <- f[[1]]
    }
  }
  c(out, stop_b)
}
# ColumnChunk with a ColumnMetaData: type (1), path_in_schema (3), num_values (5),
# statistics (12)
chunk <- function(type, path, st = NULL, num_values = NULL) {
  paths <- lapply(path, function(p) c(tc_varint(nchar(p)), charToRaw(p)))
  md <- c(tc_i32(1, 0, type), tc_list(3, 1, 8, paths))
  last <- 3
  if (!is.null(num_values)) {
    md <- c(md, tc_i64(5, 3, num_values))
    last <- 5
  }
  if (!is.null(st)) md <- c(md, tc_field(12, last, 12), st)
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
  skip_if_no_gpu()
  v <- verdict(footer(schema2, list(chunk(1, "a", ok_stats), chunk(1, "b", ok_stats))))
  expect_true(v$parsed)
  expect_identical(v$columns, character())
})

test_that("a chunk of another physical type than the schema's is untrusted", {
  skip_if_no_gpu()
  v <- verdict(footer(schema2, list(chunk(2, "a", ok_stats), chunk(1, "b", ok_stats))))
  expect_true(v$parsed)
  expect_identical(v$columns, "a")
})

test_that("a chunk without meta_data is untrusted", {
  skip_if_no_gpu()
  v <- verdict(footer(schema2, list(chunk(1, "a", ok_stats), chunk_no_meta)))
  expect_true(v$parsed)
  expect_identical(v$columns, "b")
})

test_that("a column order other than TYPE_ORDER is untrusted", {
  skip_if_no_gpu()
  type_order <- c(tc_field(1, 0, 12), stop_b, stop_b)
  other <- c(tc_field(2, 0, 12), stop_b, stop_b)  # a union member this pass doesn't know
  v <- verdict(footer(schema2, list(chunk(1, "a", ok_stats), chunk(1, "b", ok_stats)),
                      orders = list(type_order, other)))
  expect_true(v$parsed)
  expect_identical(v$columns, "b")
})

test_that("a lower bound above the upper one is untrusted whichever fields hold them", {
  skip_if_no_gpu()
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
  # min_value wins over a deprecated min, and max_value over a deprecated max,
  # as in the reader (a deprecated min is not compared with max_value)
  st <- stats(min = lo, min_value = i32_bytes(3), max_value = hi)
  expect_identical(verdict(footer(schema2, list(chunk(1, "a", st), chunk(1, "b", ok_stats))))$columns,
                   character())
  st <- stats(max = hi, max_value = i32_bytes(20), min_value = lo)
  expect_identical(verdict(footer(schema2, list(chunk(1, "a", st), chunk(1, "b", ok_stats))))$columns,
                   character())
  # but the deprecated pair alone inverted is refused, even when the bounds the
  # reader takes now are both current ones
  st <- stats(min = lo, max = hi, min_value = i32_bytes(1), max_value = i32_bytes(20))
  expect_identical(verdict(footer(schema2, list(chunk(1, "a", st), chunk(1, "b", ok_stats))))$columns,
                   "a")
})

test_that("a chunk whose path is not its schema leaf is not parsed", {
  skip_if_no_gpu()
  bad <- verdict(footer(schema2, list(chunk(1, "b", ok_stats), chunk(1, "a", ok_stats))))
  expect_false(bad$parsed)
  expect_identical(bad$columns, character())
  empty <- verdict(footer(schema2, list(chunk(1, character(), ok_stats), chunk(1, "b", ok_stats))))
  expect_false(empty$parsed)
  longer <- verdict(footer(schema2, list(chunk(1, c("x", "a"), ok_stats), chunk(1, "b", ok_stats))))
  expect_false(longer$parsed)
})

test_that("a nested leaf's chunk must carry its full path", {
  skip_if_no_gpu()
  nested <- list(elem_root(2),
                 c(tc_bin(4, 0, "g"), tc_i32(5, 4, 1), stop_b), elem_leaf("x", 1),
                 elem_leaf("a", 1))
  good <- verdict(footer(nested, list(chunk(1, c("g", "x"), ok_stats), chunk(1, "a", ok_stats))))
  expect_true(good$parsed)
  short <- verdict(footer(nested, list(chunk(1, "x", ok_stats), chunk(1, "a", ok_stats))))
  expect_false(short$parsed)
})

test_that("a field id past 32767 is not parsed", {
  skip_if_no_gpu()
  # after a good footer, unknown bool fields (0xF1: id += 15, no value bytes)
  # walk the id up past an i16
  good <- footer(schema2, list(chunk(1, "a", ok_stats), chunk(1, "b", ok_stats)))
  expect_true(verdict(good)$parsed)
  walked <- c(good[-length(good)], rep(as.raw(0xF1), 100), stop_b)
  expect_true(verdict(walked)$parsed)
  walked <- c(good[-length(good)], rep(as.raw(0xF1), 2200), stop_b)
  expect_false(verdict(walked)$parsed)
})

test_that("a null count is checked against the chunk's value count and bounds", {
  skip_if_no_gpu()
  col_a <- function(st, num_values = 3) {
    verdict(footer(schema2, list(chunk(1, "a", st, num_values), chunk(1, "b", ok_stats))))
  }
  with_bounds <- function(nc) stats(min_value = i32_bytes(1), max_value = i32_bytes(5), null_count = nc)
  # sound: no nulls, some nulls, and all null with no bounds
  for (nc in c(0, 1, 2)) expect_identical(col_a(with_bounds(nc))$columns, character(), info = nc)
  expect_identical(col_a(stats(null_count = 3))$columns, character())
  # all null while a bound says there's a value, from either pair or one bound
  expect_identical(col_a(with_bounds(3))$columns, "a")
  expect_identical(col_a(stats(min = i32_bytes(1), null_count = 3))$columns, "a")
  expect_identical(col_a(stats(max_value = i32_bytes(5), null_count = 3))$columns, "a")
  # more nulls than values, or a negative count
  expect_identical(col_a(stats(null_count = 4))$columns, "a")
  expect_identical(col_a(with_bounds(-1))$columns, "a")
  expect_identical(col_a(stats(null_count = -1), num_values = -1)$columns, "a")
  # num_values absent counts as 0, as in the reader: any null is too many
  expect_identical(col_a(stats(null_count = 0), num_values = NULL)$columns, character())
  expect_identical(col_a(stats(null_count = 1), num_values = NULL)$columns, "a")
  # an empty chunk saying 0 of 0 is sound, and no null count says nothing
  expect_identical(col_a(stats(null_count = 0), num_values = 0)$columns, character())
  expect_identical(col_a(ok_stats, num_values = 0)$columns, character())
  # the null count of a BYTE_ARRAY column is checked the same way
  sch <- list(elem_root(2), elem_leaf("a", 6), elem_leaf("b", 1))
  st <- stats(min_value = charToRaw("x"), max_value = charToRaw("y"), null_count = 3)
  v <- verdict(footer(sch, list(chunk(6, "a", st, 3), chunk(1, "b", ok_stats))))
  expect_identical(v$columns, "a")
})

test_that("a null count or value count of the wrong wire type is not parsed", {
  skip_if_no_gpu()
  st <- c(tc_i32(3, 0, 0), stop_b)  # null_count as an i32
  expect_false(verdict(footer(schema2, list(chunk(1, "a", st, 3), chunk(1, "b", ok_stats))))$parsed)
  md <- c(tc_i32(1, 0, 1), tc_list(3, 1, 8, list(c(tc_varint(1), charToRaw("a")))),
          tc_i32(5, 3, 3), stop_b)  # num_values as an i32
  ch <- c(tc_field(3, 0, 12), md, stop_b)
  expect_false(verdict(footer(schema2, list(ch, chunk(1, "b", ok_stats))))$parsed)
})

test_that("FIXED_LEN_BYTE_ARRAY and INT96 statistics must have their type's width", {
  skip_if_no_gpu()
  sch <- list(elem_root(3), elem_leaf_len("f", 7, 16), elem_leaf("t", 3), elem_leaf("b", 1))
  st_f <- function(n) stats(min_value = as.raw(seq_len(n)), max_value = as.raw(seq_len(n)))
  run <- function(f_len, t_len) {
    verdict(footer(sch, list(chunk(7, "f", st_f(f_len)), chunk(3, "t", st_f(t_len)),
                             chunk(1, "b", ok_stats))))$columns
  }
  expect_identical(run(16, 12), character())
  expect_identical(run(15, 12), "f")
  expect_identical(run(16, 8), "t")
  expect_identical(run(0, 13), c("f", "t"))
})
