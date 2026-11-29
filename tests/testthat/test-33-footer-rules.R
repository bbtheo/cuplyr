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
# one field header with its (absolute) id: one byte for a delta of 1 to 15,
# else the type byte and the id
tc_field <- function(id, last, type) {
  if (id > last && id - last <= 15) as.raw((id - last) * 16 + type) else c(as.raw(type), tc_zz(id))
}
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

# --- fields given twice ------------------------------------------------------
# libcudf would keep the last value of a scalar given twice, merge a struct (or a
# list of structs) into the one it already read and replace an optional list.
# The pass models none of it: a field id given twice in one struct is a parse
# failure, whatever the struct.

test_that("a row group listing its chunks twice is not parsed", {
  skip_if_no_gpu()
  chunks <- list(chunk(1, "a", ok_stats), chunk(1, "b", ok_stats))
  # copy 1 says max 0 (below copy 2's min): merged, the bounds are inverted;
  # each copy alone is sound
  first <- list(chunk(1, "a", stats(max_value = i32_bytes(0))), chunk(1, "b", ok_stats))
  second <- list(chunk(1, "a", stats(min_value = i32_bytes(1))), chunk(1, "b", ok_stats))
  rg <- c(tc_list(1, 0, 12, first), tc_list(1, 1, 12, second), stop_b)
  bytes <- c(tc_list(2, 0, 12, schema2), tc_list(4, 2, 12, list(rg)), stop_b)
  v <- verdict(bytes)
  expect_false(v$parsed)
  expect_identical(v$columns, character())
  # the same copy twice too: nothing is modelled
  rg <- c(tc_list(1, 0, 12, chunks), tc_list(1, 1, 12, chunks), stop_b)
  expect_false(verdict(c(tc_list(2, 0, 12, schema2), tc_list(4, 2, 12, list(rg)), stop_b))$parsed)
})

test_that("a chunk with two Statistics, or two of any field it is judged by, is not parsed", {
  skip_if_no_gpu()
  path_a <- tc_list(3, 1, 8, list(c(tc_varint(1), charToRaw("a"))))
  meta <- function(...) c(tc_field(3, 0, 12), ..., stop_b, stop_b)
  with_a <- function(ch) verdict(footer(schema2, list(ch, chunk(1, "b", ok_stats))))
  # the control: one of each
  expect_true(with_a(meta(tc_i32(1, 0, 1), path_a, tc_i64(5, 3, 3),
                          tc_field(12, 5, 12), ok_stats))$parsed)
  # {max_value 10} then {min_value 12}: merged, the bounds would be inverted
  two_stats <- meta(tc_i32(1, 0, 1), path_a, tc_i64(5, 3, 3),
                    tc_field(12, 5, 12), stats(max_value = i32_bytes(10)),
                    tc_field(12, 12, 12), stats(min_value = i32_bytes(12)))
  expect_false(with_a(two_stats)$parsed)
  expect_identical(with_a(two_stats)$columns, character())
  # min_value twice in one Statistics; null_count twice
  st <- c(tc_bin(5, 0, i32_bytes(5)), tc_bin(6, 5, i32_bytes(1)), tc_bin(6, 6, i32_bytes(9)), stop_b)
  expect_false(with_a(meta(tc_i32(1, 0, 1), path_a, tc_field(12, 3, 12), st))$parsed)
  st <- c(tc_i64(3, 0, 0), tc_i64(3, 3, 3), stop_b)
  expect_false(with_a(meta(tc_i32(1, 0, 1), path_a, tc_i64(5, 3, 3), tc_field(12, 5, 12), st))$parsed)
  # type, path_in_schema or num_values twice in a ColumnMetaData
  expect_false(with_a(meta(tc_i32(1, 0, 1), tc_i32(1, 1, 1), path_a))$parsed)
  expect_false(with_a(meta(tc_i32(1, 0, 1), path_a, tc_list(3, 3, 8, list(c(tc_varint(1), charToRaw("a"))))))$parsed)
  expect_false(with_a(meta(tc_i32(1, 0, 1), path_a, tc_i64(5, 3, 3), tc_i64(5, 5, 3)))$parsed)
  # meta_data twice in a ColumnChunk
  md <- c(tc_i32(1, 0, 1), path_a, stop_b)
  ch <- c(tc_field(3, 0, 12), md, tc_field(3, 3, 12), md, stop_b)
  expect_false(with_a(ch)$parsed)
})

test_that("a schema element, or a struct the pass only skips, with a field twice is not parsed", {
  skip_if_no_gpu()
  chunks <- list(chunk(1, "a", ok_stats), chunk(1, "b", ok_stats))
  leaf_type_twice <- c(tc_i32(1, 0, 2), tc_i32(1, 1, 1), tc_bin(4, 1, "a"), stop_b)
  expect_false(verdict(footer(list(elem_root(2), leaf_type_twice, elem_leaf("b", 1)), chunks))$parsed)
  # FileMetaData: schema twice, row_groups twice, column_orders twice
  rg <- c(tc_list(1, 0, 12, chunks), stop_b)
  sch <- tc_list(2, 0, 12, schema2)
  expect_false(verdict(c(sch, tc_list(2, 2, 12, schema2), tc_list(4, 2, 12, list(rg)), stop_b))$parsed)
  expect_false(verdict(c(sch, tc_list(4, 2, 12, list(rg)), tc_list(4, 4, 12, list(rg)), stop_b))$parsed)
  order <- c(tc_field(1, 0, 12), stop_b, stop_b)
  orders <- tc_list(7, 4, 12, list(order, order))
  expect_true(verdict(c(sch, tc_list(4, 2, 12, list(rg)), orders, stop_b))$parsed)
  expect_false(verdict(c(sch, tc_list(4, 2, 12, list(rg)), orders,
                         tc_list(7, 7, 12, list(order, order)), stop_b))$parsed)
  # a KeyValue (key_value_metadata, field 5) with its key twice
  kv <- c(tc_bin(1, 0, "k"), tc_bin(1, 1, "k"), stop_b)
  expect_false(verdict(c(sch, tc_list(4, 2, 12, list(rg)), tc_list(5, 4, 12, list(kv)), stop_b))$parsed)
  # an unknown field id past 63, twice; two different ones are fine
  good <- footer(schema2, chunks)
  body <- good[-length(good)]
  expect_true(verdict(c(body, tc_i32(100, 4, 1), tc_i32(200, 100, 1), stop_b))$parsed)
  expect_false(verdict(c(body, tc_i32(100, 4, 1), tc_i32(100, 100, 1), stop_b))$parsed)
})

test_that("a column order with another union member next to TYPE_ORDER is untrusted", {
  skip_if_no_gpu()
  type_order <- c(tc_field(1, 0, 12), stop_b, stop_b)
  both <- c(tc_field(1, 0, 12), stop_b, tc_field(2, 1, 12), stop_b, stop_b)
  v <- verdict(footer(schema2, list(chunk(1, "a", ok_stats), chunk(1, "b", ok_stats)),
                      orders = list(both, type_order)))
  expect_true(v$parsed)
  expect_identical(v$columns, "a")
})

# --- varints -----------------------------------------------------------------

test_that("a varint past the width of its field is not parsed", {
  skip_if_no_gpu()
  chunks <- list(chunk(1, "a", ok_stats), chunk(1, "b", ok_stats))
  # a physical type of 2^32 + 2: cut to 32 bits it would read as INT32 (1)
  leaf <- c(tc_field(1, 0, 5), tc_varint(2^32 + 2), tc_bin(4, 1, "a"), stop_b)
  expect_false(verdict(footer(list(elem_root(2), leaf, elem_leaf("b", 1)), chunks))$parsed)
  # a negative i32 is fine (zigzag 1 is -1: a type the pass doesn't know)
  leaf <- c(tc_i32(1, 0, -1), tc_bin(4, 1, "a"), stop_b)
  expect_true(verdict(footer(list(elem_root(2), leaf, elem_leaf("b", 1)), chunks))$parsed)
  # a num_values of ten bytes: past 64 bits when the last byte is over 1
  path_a <- tc_list(3, 1, 8, list(c(tc_varint(1), charToRaw("a"))))
  nv <- function(last_byte) {
    md <- c(tc_i32(1, 0, 1), path_a, tc_field(5, 3, 6), rep(as.raw(0xFF), 9), as.raw(last_byte), stop_b)
    verdict(footer(schema2, list(c(tc_field(3, 0, 12), md, stop_b), chunk(1, "b", ok_stats))))
  }
  expect_true(nv(0x01)$parsed)
  expect_false(nv(0x02)$parsed)
})

# --- annotations against the physical type ------------------------------------
# libcudf takes a column's type from its LogicalType (else its ConvertedType)
# without looking at the physical type, and casts the statistics to that type.

lt_struct <- function(member, payload = stop_b) c(tc_field(member, 0, 12), payload, stop_b)
lt_int <- function(bits, signed = TRUE) {
  lt_struct(10, c(tc_field(1, 0, 3), as.raw(bits), tc_field(2, 1, if (signed) 1 else 2), stop_b))
}
lt_unit <- function(units) {  # TimeUnit members: 1 MILLIS, 2 MICROS, 3 NANOS
  out <- raw(0); last <- 0
  for (u in units) {
    out <- c(out, tc_field(u, last, 12), stop_b)
    last <- u
  }
  c(tc_field(1, 0, 1), tc_field(2, 1, 12), out, stop_b, stop_b)
}
lt_date <- lt_struct(6)
lt_time <- function(...) lt_struct(7, lt_unit(c(...)))
lt_ts <- function(...) lt_struct(8, lt_unit(c(...)))
# a leaf with a ConvertedType (6) and/or a LogicalType (10)
elem_ann <- function(name, type, converted = NULL, logical = NULL, len = NULL) {
  out <- tc_i32(1, 0, type); last <- 1
  if (!is.null(len)) {
    out <- c(out, tc_i32(2, 1, len)); last <- 2
  }
  out <- c(out, tc_bin(4, last, name)); last <- 4
  if (!is.null(converted)) {
    out <- c(out, tc_i32(6, last, converted)); last <- 6
  }
  if (!is.null(logical)) out <- c(out, tc_field(10, last, 12), logical)
  c(out, stop_b)
}
ann_verdict <- function(type, converted = NULL, logical = NULL, len = NULL) {
  sch <- list(elem_root(2), elem_ann("a", type, converted, logical, len), elem_leaf("b", 1))
  # no statistics on `a`: only its annotations can make it untrusted
  verdict(footer(sch, list(chunk(type, "a"), chunk(1, "b", ok_stats))))
}

test_that("the annotations the writers use leave a column trusted", {
  skip_if_no_gpu()
  sound <- list(
    list(1, NULL, lt_int(8)), list(1, NULL, lt_int(16)), list(1, NULL, lt_int(32)),
    list(1, NULL, lt_int(32, FALSE)), list(1, NULL, lt_date), list(1, NULL, lt_time(1)),
    list(1, 17, lt_int(32)), list(1, 6, lt_date), list(1, 15, NULL), list(1, 11, NULL),
    list(1, 7, NULL),
    list(2, NULL, lt_int(64)), list(2, NULL, lt_int(64, FALSE)), list(2, NULL, lt_ts(1)),
    list(2, NULL, lt_ts(2)), list(2, NULL, lt_ts(3)), list(2, NULL, lt_time(2)),
    list(2, NULL, lt_time(3)), list(2, 18, lt_int(64)), list(2, 10, lt_ts(2)),
    list(2, 9, NULL), list(2, 8, NULL), list(2, 14, NULL),
    # annotations that don't make an integer, date, time or timestamp column
    list(2, 5, lt_struct(5, c(tc_i32(1, 0, 2), tc_i32(2, 1, 10), stop_b))),
    list(1, 0, lt_struct(1)), list(6, 0, lt_struct(1))
  )
  for (cs in sound) {
    v <- ann_verdict(cs[[1]], cs[[2]], cs[[3]])
    expect_true(v$parsed, info = deparse(cs[1:2]))
    expect_identical(v$columns, character(), info = deparse(cs[1:2]))
  }
})

test_that("an annotation whose width disagrees with the physical type makes the column untrusted", {
  skip_if_no_gpu()
  bad <- list(
    # INT64 read as a narrower integer or as days: its bounds would be cut
    list(2, NULL, lt_int(32)), list(2, NULL, lt_int(16)), list(2, NULL, lt_int(8)),
    list(2, NULL, lt_date), list(2, NULL, lt_time(1)),
    list(2, 17, NULL), list(2, 13, NULL), list(2, 15, NULL), list(2, 6, NULL), list(2, 7, NULL),
    # INT32 read as a 64-bit integer, a timestamp, or a time in micros or nanos
    list(1, NULL, lt_int(64)), list(1, NULL, lt_ts(2)), list(1, NULL, lt_ts(1)),
    list(1, NULL, lt_time(2)), list(1, NULL, lt_time(3)),
    list(1, 18, NULL), list(1, 14, NULL), list(1, 10, NULL), list(1, 9, NULL), list(1, 8, NULL),
    # a sound LogicalType with a ConvertedType that disagrees (both are checked)
    list(2, 17, lt_int(64)), list(1, 18, lt_int(32)),
    # a byte array or INT96 read as an integer, a date or a timestamp
    list(6, NULL, lt_date), list(6, NULL, lt_int(32)), list(3, NULL, lt_ts(3)), list(6, 17, NULL),
    # widths and units that don't exist
    list(1, NULL, lt_int(12)), list(2, NULL, lt_int(0)), list(1, NULL, lt_time()),
    list(1, NULL, lt_time(1, 2)),
    # a union with two members: libcudf takes the last, both are checked
    list(2, NULL, c(tc_field(10, 0, 12), c(tc_field(1, 0, 3), as.raw(64), stop_b),
                    tc_field(6, 10, 12), stop_b, stop_b))
  )
  for (cs in bad) {
    v <- ann_verdict(cs[[1]], cs[[2]], cs[[3]])
    expect_true(v$parsed, info = deparse(cs[1:2]))
    expect_identical(v$columns, "a", info = deparse(cs[1:2]))
  }
  # a FIXED_LEN_BYTE_ARRAY of 4 bytes read as an INT32
  v <- ann_verdict(7, NULL, lt_int(32), len = 4)
  expect_identical(v$columns, "a")
  # a bitWidth of the wrong wire type is not parsed
  v <- ann_verdict(1, NULL, lt_struct(10, c(tc_i32(1, 0, 32), stop_b)))
  expect_false(v$parsed)
})
