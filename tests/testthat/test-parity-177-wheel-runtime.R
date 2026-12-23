# cuplyr built against the PyPI wheel runtime (#177). These tests run only
# when CUPLYR_WHEEL_PREFIX names the prefix the loaded build was configured
# with (tools/binding/fetch-wheels --build, then configure in wheel mode);
# otherwise they skip, so the default build is unaffected.
#
# They check that the binding and every RAPIDS/CUDA library in the process
# come from that prefix, that the CUDA runtime is the wheel's shared
# libcudart.so.13 (a NEEDED entry of the binding, mapped from the prefix and
# from nowhere else), that the driver and cuFile are never bundled or loaded
# from the prefix, and that real pipelines and Parquet I/O run on this GPU
# with the wheel's kernels.

p177_wheel_prefix <- function() {
  prefix <- Sys.getenv("CUPLYR_WHEEL_PREFIX")
  if (!nzchar(prefix)) skip("not a wheel-runtime build (CUPLYR_WHEEL_PREFIX is unset)")
  normalizePath(prefix, mustWork = TRUE)
}

p177_skip_if_no_readelf <- function() {
  skip_if(!nzchar(Sys.which("readelf")), "readelf not available")
}

p177_dynamic <- function(path) {
  system2("readelf", c("-d", shQuote(path)), stdout = TRUE, stderr = TRUE)
}

p177_dyn_field <- function(lines, tag) {
  sub(".*\\[(.*)\\].*", "\\1", grep(paste0("\\(", tag, "\\)"), lines, value = TRUE))
}

p177_mapped_files <- function() {
  maps <- readLines("/proc/self/maps")
  paths <- regmatches(maps, regexpr("/[^ ]+$", maps))
  unique(paths)
}

# Libraries the wheels provide, by file name.
p177_runtime_pattern <- paste0(
  "^lib(cudf|rmm|kvikio|rapids_logger|nvcomp|nvcomp_cpu|nvrtc|nvrtc-builtins|",
  "nvJitLink|cudart|zstd-[0-9a-f]+)\\.so"
)

p177_system_libs <- c(
  "libc.so.6", "libm.so.6", "libdl.so.2", "librt.so.1", "libpthread.so.0",
  "ld-linux-x86-64.so.2", "libstdc++.so.6", "libgcc_s.so.1", "libz.so.1", "libcuda.so.1"
)

p177_sha256 <- function(path) {
  sub(" .*", "", system2("sha256sum", shQuote(path), stdout = TRUE)[[1]])
}

# Work that touches the GPU kernels, nvcomp (compressed Parquet) and kvikio.
p177_exercise <- function() {
  df <- data.frame(g = c("a", "b", "a", NA, "c"), x = c(1.5, NA, 3, 4, 5),
                   n = c(1L, 2L, NA, 4L, 5L), stringsAsFactors = FALSE)
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(df), path, compression = "zstd")
  invisible(collect(read_parquet_gpu(path)))
  invisible(tbl_gpu(df) |> group_by(g) |> summarise(s = sum(x, na.rm = TRUE)) |> collect())
}

test_that("the loaded cuplyr library was linked against the wheel prefix only", {
  skip_if_no_gpu()
  prefix <- p177_wheel_prefix()
  p177_skip_if_no_readelf()
  dll <- getLoadedDLLs()[["cuplyr"]][["path"]]
  dyn <- p177_dynamic(dll)

  rpath <- p177_dyn_field(dyn, "RPATH")
  expect_length(rpath, 1L)
  dirs <- strsplit(rpath, ":", fixed = TRUE)[[1]]
  expect_gt(length(dirs), 0L)
  for (d in dirs) {
    expect_identical(normalizePath(d, mustWork = FALSE), file.path(prefix, "lib"), info = rpath)
  }
  # DT_RPATH, not DT_RUNPATH, so LD_LIBRARY_PATH can't override the prefix.
  expect_length(p177_dyn_field(dyn, "RUNPATH"), 0L)

  needed <- p177_dyn_field(dyn, "NEEDED")
  expect_true("libcudf.so" %in% needed, info = needed)
  # The CUDA runtime is the wheel's shared libcudart.so.13; it finds the
  # driver at run time, so libcuda is never NEEDED.
  expect_true("libcudart.so.13" %in% needed, info = needed)
  expect_false("libcuda.so.1" %in% needed, info = needed)
})

test_that("every RAPIDS and CUDA library in the process comes from the wheel prefix", {
  skip_if_no_gpu()
  prefix <- p177_wheel_prefix()
  p177_exercise()

  mapped <- p177_mapped_files()
  ours <- mapped[grepl(p177_runtime_pattern, basename(mapped))]
  expect_gt(length(ours), 0L)
  for (f in ours) {
    expect_identical(normalizePath(dirname(f)), file.path(prefix, "lib"), info = f)
  }
  for (lib in c("libcudf.so", "librmm.so", "libkvikio.so", "librapids_logger.so",
                "libnvcomp.so.5", "libnvrtc.so.13", "libnvJitLink.so.13",
                "libcudart.so.13")) {
    expect_true(file.path(prefix, "lib", lib) %in% normalizePath(ours), info = lib)
  }
  # The only CUDA runtime is the prefix's (the conda env and the system CUDA
  # toolkit both have one: the loop above refuses theirs), and nothing comes
  # from a conda environment's lib/.
  cudart <- mapped[grepl("^libcudart\\.so", basename(mapped))]
  expect_gt(length(cudart), 0L)
  expect_setequal(normalizePath(cudart), file.path(prefix, "lib", "libcudart.so.13"))
  conda <- Sys.getenv("CONDA_PREFIX")
  if (nzchar(conda)) {
    from_conda <- mapped[startsWith(mapped, paste0(normalizePath(conda), "/"))]
    expect_length(from_conda, 0L)
  }
})

test_that("cuFile is never loaded: kvikio runs in compatibility mode", {
  skip_if_no_gpu()
  p177_wheel_prefix()
  p177_exercise()

  mapped <- p177_mapped_files()
  expect_false(any(grepl("^libcufile", basename(mapped))), info = paste(mapped, collapse = "\n"))
})

test_that("the wheel prefix's libraries are patched, closed and audited", {
  skip_if_no_gpu()
  prefix <- p177_wheel_prefix()
  p177_skip_if_no_readelf()
  lib <- file.path(prefix, "lib")
  files <- list.files(lib)
  sos <- files[grepl("\\.so(\\.|$)", files)]
  expect_gt(length(sos), 0L)

  # The driver and cuFile are never bundled; the CUDA runtime is.
  expect_false(any(grepl("^libcuda\\.so|^libcufile", files)), info = files)
  expect_true("libcudart.so.13" %in% files, info = files)
  for (so in sos) {
    dyn <- p177_dynamic(file.path(lib, so))
    expect_identical(p177_dyn_field(dyn, "RPATH"), "$ORIGIN", info = so)
    expect_length(p177_dyn_field(dyn, "RUNPATH"), 0L)
    needed <- p177_dyn_field(dyn, "NEEDED")
    unresolved <- setdiff(needed, c(sos, p177_system_libs))
    expect_length(unresolved, 0L)
  }

  inv <- utils::read.delim(file.path(prefix, "inventory.tsv"), colClasses = "character")
  expect_setequal(inv$file, file.path("lib", files))
  for (i in seq_len(nrow(inv))) {
    expect_identical(inv$sha256[[i]], p177_sha256(file.path(prefix, inv$file[[i]])),
                     info = inv$file[[i]])
  }
})

test_that("the build reports the pinned libcudf and RMM", {
  skip_if_no_gpu()
  p177_wheel_prefix()

  v <- cuplyr_build_versions()

  expect_identical(v[["libcudf"]], "26.10.2")
  expect_match(v[["rmm"]], "^26\\.10\\.")
})

test_that("grouped pipelines run on this GPU with the wheel's kernels (eager and lazy)", {
  skip_if_no_gpu()
  p177_wheel_prefix()
  df <- data.frame(
    g = c("a", "b", "a", NA, "c", "b", "a"),
    x = c(1.5, NA, 3, 4, 5, -2, 0),
    n = c(1L, 2L, NA, 4L, 5L, 6L, 7L),
    s = c("Foo", "bar", NA, "baz", "QUX", "", "foo"),
    stringsAsFactors = FALSE
  )
  pipeline <- function(d) {
    d |>
      filter(is.na(x) | x > -1) |>
      mutate(y = x * 2 + n, u = toupper(s), k = nchar(s)) |>
      group_by(g) |>
      summarise(total = sum(y, na.rm = TRUE), mean_x = mean(x, na.rm = TRUE),
                rows = n(), longest = max(k, na.rm = TRUE), .groups = "drop") |>
      arrange(g)
  }

  expect_same_as_dplyr(df, pipeline)
  expect_same_as_dplyr_lazy(df, pipeline)
})

test_that("joins, distinct and sorting run on the wheel build (eager and lazy)", {
  skip_if_no_gpu()
  p177_wheel_prefix()
  df <- data.frame(k = c(3L, 1L, 2L, 1L, NA, 3L), v = c(10, 20, 30, 20, 50, 60))

  expect_same_as_dplyr(df, function(d) d |> distinct() |> arrange(k, desc(v)))
  expect_same_as_dplyr_lazy(df, function(d) d |> distinct() |> arrange(k, desc(v)))

  x <- data.frame(k = c(1L, 2L, 3L, NA), a = c("p", "q", "r", "s"), stringsAsFactors = FALSE)
  y <- data.frame(k = c(1L, 3L, 3L, 4L), b = c(TRUE, FALSE, NA, TRUE))
  got <- left_join(tbl_gpu(x), tbl_gpu(y), by = "k") |> arrange(k, b) |> collect()
  want <- dplyr::left_join(x, y, by = "k") |> dplyr::arrange(k, b)
  expect_equal(tibble::as_tibble(got), tibble::as_tibble(want))
})

test_that("an empty table and an all-NA column work on the wheel build", {
  skip_if_no_gpu()
  p177_wheel_prefix()
  empty <- data.frame(g = character(), x = double(), stringsAsFactors = FALSE)
  allna <- data.frame(g = c("a", "a", "b"), x = c(NA_real_, NA_real_, NA_real_),
                      stringsAsFactors = FALSE)
  pipeline <- function(d) {
    d |> group_by(g) |> summarise(s = sum(x, na.rm = TRUE), m = mean(x), .groups = "drop")
  }

  expect_same_as_dplyr(empty, pipeline)
  expect_same_as_dplyr(allna, pipeline)
  expect_same_as_dplyr_lazy(allna, pipeline)
})

test_that("compressed Parquet round-trips through nvcomp and kvikio on the wheel build", {
  skip_if_no_gpu()
  p177_wheel_prefix()
  df <- tibble::tibble(
    i = c(1L, NA, 3L, 4L),
    d = c(0.5, 1.5, NA, -2),
    s = c("x", NA, "zz", ""),
    b = c(TRUE, FALSE, NA, TRUE),
    day = as.Date(c("2024-01-01", NA, "2024-03-01", "2024-12-31"))
  )
  for (codec in c("snappy", "zstd")) {
    path <- withr::local_tempfile(fileext = ".parquet")
    write_parquet_gpu(tbl_gpu(df), path, compression = codec)
    back <- collect(read_parquet_gpu(path))
    expect_equal(tibble::as_tibble(back), df, info = codec)
  }
})
