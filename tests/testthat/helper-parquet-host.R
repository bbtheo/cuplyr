# What the tests of the host route (#411, #424) share. The hooks are described in
# test-parity-411b-host-pages.R, which, like test-parity-424-gzip-members.R, has helpers of its own.

ph_file <- function(name) normalizePath(pq_fixture(paste0(name, ".parquet")))
ph_bytes <- function(name) readBin(ph_file(name), "raw", 1e6)

# A read with the given mode of parquet_host_pages() and number of threads: `data` (a list of
# columns, INT64 as double), `chunks` and `text`, the column chunks the host made and the ones it
# rewrote. Or the error's `class` and `message`. `query` is applied to the table before collect().
ph_read <- function(paths, mode = "rule", threads = 4, ..., lazy = FALSE, query = identity) {
  withr::local_options(cuplyr.parquet_host_threads = threads)
  old <- parquet_host_pages(mode)
  on.exit(parquet_host_pages(old), add = TRUE)
  invisible(parquet_last_read(reset = TRUE))
  tryCatch({
    x <- as.list(collect(query(read_parquet_gpu(paths, ..., lazy = lazy))))
    x <- lapply(x, function(v) if (inherits(v, "integer64")) as.numeric(as.character(v)) else v)
    last <- parquet_last_read()
    list(data = x, chunks = last$host_chunks, text = last$host_text)
  }, error = function(e) list(class = class(e)[[1L]], message = conditionMessage(e)))
}

# The columns of a read, or the class of its error.
ph_data <- function(...) {
  got <- ph_read(...)
  got$data %||% got$class
}

# Its columns or its error, without the counts: what must not depend on the mode or the threads. (The error
# bits that libcudf puts in some messages do depend on what it read before: they are left out.)
ph_answer <- function(...) {
  got <- ph_read(...)
  if (!is.null(got$message)) got$message <- sub("0x[0-9a-f]+", "", got$message)
  got[setdiff(names(got), c("chunks", "text"))]
}

# A file that DuckDB writes from a query.
ph_duck <- function(sql, options = "", envir = parent.frame()) {
  skip_if_not_installed("duckdb")
  path <- withr::local_tempfile(fileext = ".parquet", .local_envir = envir)
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, sprintf("COPY (%s) TO '%s' (FORMAT parquet%s)", sql, path, options))
  path
}

# The bytes in use on the GPU when nothing is waiting to be freed.
ph_used <- function() {
  gc()
  gc()
  gpu_sync()
  gpu_alloc_used_bytes()
}

# Writes a file out and drops it from the page cache; says whether that worked. (It doesn't in a tmpfs, which many
# machines have at /tmp.)
ph_evict <- function(path) {
  system2("dd", c(paste0("of=", path), "oflag=nocache", "conv=notrunc,fdatasync", "count=0", "status=none"),
          stdin = "/dev/null", stderr = FALSE)
  identical(file_cached_share(path), 0)
}

# A folder, deleted when the test ends, whose files can be made cold.
ph_disk_dir <- function(envir = parent.frame()) {
  skip_if_not(nzchar(Sys.which("dd")), "no dd")
  for (parent in c(tempdir(), "/var/tmp")) {
    if (file.access(parent, 2) != 0) next
    dir <- withr::local_tempdir(tmpdir = parent, .local_envir = envir)
    probe <- file.path(dir, "probe")
    writeBin(as.raw(seq_len(1e5) %% 251L), probe)
    if (ph_evict(probe)) return(dir)
  }
  skip("no folder on a disk: a file can't be dropped from the page cache here")
}

# The fields of the thrift struct (compact protocol) at byte `at` (1-based) of `b`: `type`, and where the value
# begins and ends, by the field's id. The value of a list or struct is parsed on request.
ph_varint <- function(b, at) {
  v <- 0
  k <- 0
  repeat {
    x <- as.integer(b[at + k])
    v <- v + (x %% 128) * 2^(7 * k)
    k <- k + 1
    if (x < 128) break
  }
  c(v, at + k)
}
ph_end <- function(b, at, type) {
  switch(as.character(type),
    `1` = , `2` = at, `3` = at + 1, `4` = , `5` = , `6` = ph_varint(b, at)[2], `7` = at + 8,
    `8` = sum(ph_varint(b, at)), `9` = , `10` = {
      l <- ph_list(b, at)
      l$end
    },
    `12` = {
      s <- ph_struct(b, at)
      s$end
    }, stop("type ", type)
  )
}
ph_struct <- function(b, at) {
  id <- 0
  fields <- list()
  while (b[at] != as.raw(0)) {
    h <- as.integer(b[at])
    at <- at + 1
    if (h %/% 16 > 0) {
      id <- id + h %/% 16
    } else {
      v <- ph_varint(b, at)
      id <- v[1] / 2
      at <- v[2]
    }
    end <- ph_end(b, at, h %% 16)
    fields[[as.character(id)]] <- c(type = h %% 16, from = at, to = end)
    at <- end
  }
  list(fields = fields, end = at + 1)
}
ph_list <- function(b, at) {
  h <- as.integer(b[at])
  n <- h %/% 16
  at <- at + 1
  if (n == 15) {
    v <- ph_varint(b, at)
    n <- v[1]
    at <- v[2]
  }
  items <- numeric()
  for (i in seq_len(n)) {
    items[i] <- at
    at <- ph_end(b, at, if (h %% 16 <= 2) 3 else h %% 16)
  }
  list(items = items, end = at)
}
# An i32 or i64 as a zigzag varint, for whole numbers up to 2^52.
ph_number <- function(v) {
  z <- if (v < 0) -2 * v - 1 else 2 * v
  out <- raw()
  repeat {
    out <- c(out, as.raw(z %% 128 + if (z >= 128) 128 else 0))
    z <- z %/% 128
    if (z == 0) return(out)
  }
}

# The numbers of a file's footer that a read may go by: for column `col` of row group `rg`, a
# named list of the places of their values.
ph_places <- function(b, rg = 1L, col = 1L) {
  n <- length(b)
  foot <- ph_struct(b, n - 7 - sum(as.integer(b[n - 7:4]) * 256^(0:3)))$fields
  group <- ph_struct(b, ph_list(b, foot[["4"]][["from"]])$items[rg])$fields
  chunk <- ph_struct(b, ph_list(b, group[["1"]][["from"]])$items[col])$fields
  meta <- ph_struct(b, chunk[["3"]][["from"]])$fields
  out <- list(
    num_values = meta[["5"]], total_uncompressed_size = meta[["6"]], total_compressed_size = meta[["7"]],
    data_page_offset = meta[["9"]], index_page_offset = meta[["10"]], dictionary_page_offset = meta[["11"]],
    codec = meta[["4"]], file_offset = chunk[["2"]], offset_index_offset = chunk[["4"]],
    offset_index_length = chunk[["5"]], column_index_offset = chunk[["6"]], column_index_length = chunk[["7"]],
    group_rows = group[["3"]], group_bytes = group[["2"]], group_offset = group[["5"]], group_compressed = group[["6"]]
  )
  if (!is.null(meta[["13"]])) {
    for (i in ph_list(b, meta[["13"]][["from"]])$items) {
      out[[paste0("page_count_", i)]] <- ph_struct(b, i)$fields[["3"]]
    }
  }
  Filter(Negate(is.null), out)
}
# `b` with the number at `place` replaced, and the footer's length with it.
ph_set <- function(b, place, value) {
  new <- ph_number(value)
  n <- length(b)
  size <- sum(as.integer(b[n - 7:4]) * 256^(0:3)) + length(new) - (place[["to"]] - place[["from"]])
  c(b[seq_len(place[["from"]] - 1)], new, b[place[["to"]]:(n - 8)], as.raw(size %/% 256^(0:3) %% 256), b[n - 3:0])
}
