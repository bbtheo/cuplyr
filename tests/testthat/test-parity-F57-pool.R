# An RMM memory resource is installed at load time, one per process and never
# freed, with truthful reporting.
#
# - At load, unless disabled, cuplyr installs a pool ("pool":
#   rmm pool_memory_resource, or "async": cuda_async_memory_resource) as the
#   current RMM device resource.
# - Off switch, read once at load: options(cuplyr.memory_pool = FALSE) or env
#   CUPLYR_MEMORY_POOL = "0"/"false"/"no"/"off". The option wins when set. Off
#   installs nothing (resource "cuda").
# - Initial size: options(cuplyr.pool_initial = <bytes>) or env
#   CUPLYR_POOL_INITIAL; never more than the card.
# - gpu_memory_state() has the device-level fields plus `resource`,
#   `pool_bytes` (held by the pool from the device) and `pool_used_bytes`
#   (allocated from the pool right now); both NA when resource == "cuda".
# - gpu_gc()$freed_bytes is allocator-level under a pool, and
#   gpu_alloc_tracking() works on top of it.
# - Reloading the package keeps the one resource: new tables are allocated from
#   it, old ones stay readable.
# - The join-size warning compares against what cuplyr can allocate (device free
#   memory plus the unused part of its resource), not device free memory.

# Run `fn(load, helper)` in a fresh R process that has set the options `opts`
# and the environment variables `env` and then loaded this worktree (no compile,
# the library is already built), or the installed package when the tests run
# outside a source tree (cuplyr_child_loader()). `load()` loads the package
# again; a reload is pkgload's, so `load` is NULL outside a source tree, and a
# test whose claim needs one calls skip_if_no_source_tree() first. `fn` travels
# as an argument, so its defining environment goes along only as a serialized
# copy: it uses package functions, its arguments, and gpu_own_device_used_bytes()
# and gpu_own_delta(), which gpu_child_r() puts in the child's global
# environment. `helper` is re-homed to that environment.
f57_child <- function(fn = function(load, helper) helper(), env = character(), opts = list(),
                      helper = f57_state_fn) {
  reloadable <- !is.null(cuplyr_source_root())
  if (reloadable) skip_if_not_installed("pkgload")
  environment(helper) <- globalenv()
  gpu_child_r(
    function(root, load, reloadable, opts, fn, helper) {
      if (length(opts)) options(opts)
      load(root)
      fn(if (reloadable) function() load(root) else NULL, helper)
    },
    args = list(root = normalizePath(testthat::test_path("..", ".."), mustWork = TRUE),
                load = cuplyr_child_loader(), reloadable = reloadable, opts = opts,
                fn = fn, helper = helper),
    env = env
  )
}

f57_state_fn <- function() {
  st <- gpu_memory_state()
  g <- tbl_gpu(data.frame(x = c(1, NA, 3)), lazy = FALSE)
  y <- dplyr::collect(dplyr::mutate(g, y = x * 2))$y
  tr <- gpu_alloc_tracking(tbl_gpu(data.frame(x = runif(1e5)), lazy = FALSE))
  list(
    resource = st$resource,
    pool_bytes = st$pool_bytes,
    pool_used_bytes = st$pool_used_bytes,
    total_bytes = st$total_bytes,
    used_bytes = st$used_bytes,
    y = y,
    held = tr$held_bytes
  )
}

# Upload 1e6 doubles (8,000,000 bytes) and report where they went; `device_used`
# is this process's own device memory (other GPU users don't move it). A `helper`
# of f57_child().
f57_probe <- function() {
  invisible(gc(full = TRUE))
  s0 <- gpu_memory_state()
  own0 <- gpu_own_device_used_bytes()
  g <- tbl_gpu(data.frame(v = runif(1e6)), lazy = FALSE)
  s1 <- gpu_memory_state()
  own1 <- gpu_own_device_used_bytes()
  tr <- gpu_alloc_tracking(tbl_gpu(data.frame(v = runif(1e6)), lazy = FALSE))
  held <- tr$held_bytes
  rm(g)
  freed <- gpu_gc(aggressive = FALSE)$freed_bytes
  rm(tr)
  invisible(gc(full = TRUE))
  list(resource = s1$resource, pool_bytes = s1$pool_bytes,
       pool_used = s1$pool_used_bytes - s0$pool_used_bytes,
       device_used = gpu_own_delta(own0, own1),
       held = held, freed = freed)
}

expect_f57_pooled <- function(st, label) {
  expect_identical(st$resource, "pool", label = paste(label, "resource"))
  # The upload is carved out of the pool, not cudaMalloc'ed next to it.
  expect_gte(st$pool_used, 8e6, label = paste(label, "pool_used delta"))
  expect_lt(st$pool_used, 9e6, label = paste(label, "pool_used delta"))
  expect_lt(st$device_used, 4 * 2^20, label = paste(label, "device-level used delta"))
  expect_gte(st$held, 8e6, label = paste(label, "gpu_alloc_tracking() held"))
  expect_gte(st$freed, 8e6, label = paste(label, "gpu_gc() freed_bytes"))
  expect_lt(st$freed, 9e6, label = paste(label, "gpu_gc() freed_bytes"))
}

f57_mb40 <- 1e6 * 5 * 8

test_that("a pool resource is installed by default and reported by gpu_memory_state()", {
  skip_if_no_gpu()
  st <- gpu_memory_state()

  expect_true(all(c("available", "total_bytes", "free_bytes", "used_bytes",
                    "total_gb", "free_gb", "used_gb") %in% names(st)))
  expect_true(all(c("resource", "pool_bytes", "pool_used_bytes") %in% names(st)))

  expect_true(st$resource %in% c("pool", "async"), info = st$resource)
  expect_type(st$pool_bytes, "double")
  expect_type(st$pool_used_bytes, "double")
  expect_false(is.na(st$pool_bytes))
  expect_false(is.na(st$pool_used_bytes))

  expect_gte(st$pool_used_bytes, 0)
  expect_lte(st$pool_used_bytes, st$pool_bytes)
  expect_lte(st$pool_bytes, st$total_bytes)
  # Device-level "used" includes everything the pool holds from the device.
  expect_gte(st$used_bytes, st$pool_bytes)
  expect_equal(st$used_bytes, st$total_bytes - st$free_bytes)
})

test_that("pool_used_bytes follows allocations and frees", {
  skip_if_no_gpu()
  df <- create_large_test_data(nrow = 1e6, ncol = 5)

  gc_gpu()
  before <- gpu_memory_state()$pool_used_bytes
  g <- tbl_gpu(df, lazy = FALSE)
  during <- gpu_memory_state()$pool_used_bytes
  expect_gte(during - before, f57_mb40)
  expect_lt(during - before, 2 * f57_mb40)

  rm(g)
  gc_gpu()
  after <- gpu_memory_state()$pool_used_bytes
  expect_lt(after - before, 0.1 * f57_mb40)
})

test_that("gpu_gc() reports allocator-level freed bytes under the pool", {
  skip_if_no_gpu()
  df <- create_large_test_data(nrow = 1e6, ncol = 5)
  gc_gpu()

  local({
    g <- tbl_gpu(df, lazy = FALSE)
    expect_data_on_gpu(g)
  })
  res <- gpu_gc(verbose = FALSE)
  # The 40 MB table was garbage when gpu_gc() started and freed by it. Under a
  # pool the device-level free memory doesn't move, so a device-level number
  # would say ~0 here.
  expect_gte(res$freed_bytes, 0.9 * f57_mb40)
  expect_true(res$before$resource %in% c("pool", "async"))

  local({
    g <- tbl_gpu(df, lazy = FALSE)
    NULL
  })
  expect_message(gpu_gc(verbose = TRUE), "freed")
})

test_that("allocation tracking works on top of the pool and restores it", {
  skip_if_no_gpu()
  df <- create_large_test_data(nrow = 1e6, ncol = 5)
  resource <- gpu_memory_state()$resource

  gc_gpu()
  before <- gpu_memory_state()$pool_used_bytes
  tr <- gpu_alloc_tracking(tbl_gpu(df, lazy = FALSE))
  delta <- gpu_memory_state()$pool_used_bytes - before

  expect_gte(tr$held_bytes, f57_mb40)
  # What the tracking window saw went to the pool.
  expect_gte(delta, 0.95 * tr$held_bytes)
  expect_lte(delta, 1.3 * tr$held_bytes)
  expect_identical(gpu_alloc_tracking_active(), 0L)
  expect_identical(gpu_memory_state()$resource, resource)
  expect_equal(as.data.frame(collect(tr$value)), df)
})

test_that("CUPLYR_MEMORY_POOL=0 installs nothing", {
  skip_if_no_gpu()
  out <- f57_child(env = c(CUPLYR_MEMORY_POOL = "0"))
  expect_identical(out$resource, "cuda")
  expect_true(is.na(out$pool_bytes))
  expect_true(is.na(out$pool_used_bytes))
  expect_equal(out$y, c(2, NA, 6))
  expect_gte(out$held, 1e5 * 8)

  out_off <- f57_child(env = c(CUPLYR_MEMORY_POOL = "off"))
  expect_identical(out_off$resource, "cuda")
})

test_that("options(cuplyr.memory_pool = FALSE) disables the pool and wins over the env var", {
  skip_if_no_gpu()
  out <- f57_child(env = c(CUPLYR_MEMORY_POOL = "true"),
                   opts = list(cuplyr.memory_pool = FALSE))
  expect_identical(out$resource, "cuda")
  expect_true(is.na(out$pool_bytes))
  expect_equal(out$y, c(2, NA, 6))

  on <- f57_child(env = c(CUPLYR_MEMORY_POOL = "0"),
                  opts = list(cuplyr.memory_pool = TRUE))
  expect_true(on$resource %in% c("pool", "async"))
})

test_that("the initial pool size is honoured and never exceeds the card", {
  skip_if_no_gpu()
  mib256 <- 256 * 2^20
  out <- f57_child(env = c(CUPLYR_MEMORY_POOL = "true",
                                CUPLYR_POOL_INITIAL = format(mib256, scientific = FALSE)))
  expect_true(out$resource %in% c("pool", "async"))
  if (identical(out$resource, "pool")) {
    expect_gte(out$pool_bytes, mib256)
  }
  expect_lte(out$pool_bytes, out$total_bytes)
  expect_equal(out$y, c(2, NA, 6))

  # A request larger than the card is clamped; loading still works.
  huge <- f57_child(function(load, state) suppressWarnings(state()),
                         env = c(CUPLYR_MEMORY_POOL = "true"),
                         opts = list(cuplyr.pool_initial = 1e15))
  expect_true(huge$resource %in% c("pool", "async"))
  expect_lte(huge$pool_bytes, huge$total_bytes)
  expect_equal(huge$y, c(2, NA, 6))
})

test_that("loading the package twice in one process leaves a working resource", {
  skip_if_no_gpu()
  skip_if_no_source_tree()   # a reload is pkgload's
  out <- f57_child(function(load, state) {
    load()
    res <- state()
    g <- tbl_gpu(data.frame(x = runif(1e5)), lazy = FALSE)
    m <- dplyr::mutate(g, r = cumsum(x))
    rm(g)
    gpu_gc(aggressive = FALSE)
    res$n <- nrow(dplyr::collect(m))
    res
  }, env = c(CUPLYR_MEMORY_POOL = "true"))
  expect_true(out$resource %in% c("pool", "async"))
  expect_equal(out$y, c(2, NA, 6))
  expect_identical(out$n, 100000L)
})

test_that("gpu_allocatable_bytes() adds the unused part of the memory resource", {
  skip_if_no_gpu()
  st <- function(...) c(list(available = TRUE, free_bytes = 100), list(...))
  expect_equal(gpu_allocatable_bytes(st(resource = "pool", pool_bytes = 1000, pool_used_bytes = 300)), 800)
  expect_equal(gpu_allocatable_bytes(st(resource = "async", pool_bytes = 50, pool_used_bytes = 50)), 100)
  # No resource: plain cudaMalloc, device free memory is the answer, as
  # for a state without the fields.
  expect_equal(gpu_allocatable_bytes(st(resource = "cuda", pool_bytes = NA_real_, pool_used_bytes = NA_real_)), 100)
  expect_equal(gpu_allocatable_bytes(st()), 100)
  expect_true(is.na(gpu_allocatable_bytes(list(available = FALSE, free_bytes = NA_real_))))
  # More allocated than held can't happen; it never lowers the answer.
  expect_equal(gpu_allocatable_bytes(st(resource = "pool", pool_bytes = 10, pool_used_bytes = 20)), 100)

  # The real state: never below the device's free memory.
  real <- gpu_memory_state()
  expect_gte(gpu_allocatable_bytes(real), real$free_bytes)
  if (!identical(real$resource, "cuda")) {
    expect_equal(gpu_allocatable_bytes(real),
                 real$free_bytes + real$pool_bytes - real$pool_used_bytes)
  }
})

test_that("the join-size warning reads the memory resource's free pages", {
  skip_if_no_gpu()
  x <- tbl_gpu(data.frame(id = 1:100), lazy = FALSE)
  y <- tbl_gpu(data.frame(k = 1:100), lazy = FALSE)
  # est = 100 * 100 * 8 bytes * 2 columns = 160 kB; the device has 1 byte free
  # but the pool holds 1 GB of unused pages: no warning.
  testthat::local_mocked_bindings(
    gpu_memory_state = function() {
      list(available = TRUE, free_bytes = 1, resource = "pool",
           pool_bytes = 1e9, pool_used_bytes = 0)
    },
    .package = "cuplyr"
  )
  expect_no_warning(dplyr::cross_join(x, y))
})

test_that("a join does not warn about free memory the pool holds (real pool)", {
  skip_if_no_gpu()
  # CUPLYR_POOL_INITIAL is clamped to 90% of the free memory: the pool takes
  # almost all of what the device has, the way a pool that grew in a long
  # session does, and device-level free memory is the rest. A cross join sized
  # at 1.2 x that rest is estimated above 0.8 x the device's free memory and far
  # below what the pool can still serve.
  out <- f57_child(function(load, ...) {
    st <- gpu_memory_state()
    n <- ceiling(sqrt(1.2 * st$free_bytes / 16))
    a <- tbl_gpu(data.frame(p = runif(n)), lazy = FALSE)
    b <- tbl_gpu(data.frame(q = runif(n)), lazy = FALSE)
    warnings <- character()
    res <- withCallingHandlers(
      dplyr::cross_join(a, b),
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    )
    list(resource = st$resource, free = st$free_bytes, pool = st$pool_bytes,
         est = 16 * n * n, rows = nrow(res), warnings = warnings,
         allocatable = gpu_allocatable_bytes(st))
  }, env = c(CUPLYR_MEMORY_POOL = "true", CUPLYR_MEMORY_RESOURCE = "pool",
             CUPLYR_POOL_INITIAL = "1e15"))
  expect_identical(out$resource, "pool")
  # The set-up must really be the bug's: more estimated than 0.8 x device free.
  skip_if(out$est <= 0.8 * out$free, "the pool did not take enough of the card")
  expect_lt(out$est, 0.8 * out$allocatable)
  expect_identical(out$warnings, character())
  expect_equal(out$rows, ceiling(sqrt(1.2 * out$free / 16))^2)
})

test_that("reloading with live tables reuses the memory resource instead of orphaning a pool", {
  skip_if_no_gpu()
  skip_if_no_source_tree()   # every claim here is about a reload
  out <- f57_child(function(load, ...) {
    s0 <- gpu_memory_state()
    own0 <- gpu_own_device_used_bytes()
    # No live table: the one resource is reused, nothing is freed or added.
    load()
    load()
    s_empty <- gpu_memory_state()
    own_empty <- gpu_own_device_used_bytes()

    keep <- list()
    for (i in 1:3) {
      keep[[i]] <- tbl_gpu(data.frame(x = runif(1e5)), lazy = FALSE)
      load()
    }
    s_live <- gpu_memory_state()
    own_live <- gpu_own_device_used_bytes()
    readable <- nrow(dplyr::collect(keep[[1]]))
    last <- dplyr::collect(dplyr::mutate(keep[[3]], y = x * 2))
    rm(keep, last)
    invisible(gc(full = TRUE))
    invisible(gc(full = TRUE))
    s1 <- gpu_memory_state()
    own1 <- gpu_own_device_used_bytes()
    list(s0 = s0, s_empty = s_empty, s_live = s_live, s1 = s1, readable = readable,
         d_empty = gpu_own_delta(own0, own_empty), d_live = gpu_own_delta(own0, own_live),
         d_end = gpu_own_delta(own0, own1))
  }, env = c(CUPLYR_MEMORY_POOL = "true", CUPLYR_MEMORY_RESOURCE = "pool"))

  mib <- 2^20
  expect_identical(out$readable, 100000L)
  expect_identical(out$s1$resource, "pool")
  # What the device holds for this process (its own device memory, which other
  # GPU users don't move) does not grow with each reload...
  expect_lt(out$d_empty, 128 * mib)
  expect_lt(out$d_live, 128 * mib)
  expect_lt(out$d_end, 128 * mib)
  # ... and gpu_memory_state() reports the one resource, with the tables freed.
  expect_gte(out$s1$pool_bytes, 1)
  expect_lt(out$s1$pool_used_bytes - out$s0$pool_used_bytes, 16 * mib)
})

test_that("CUPLYR_MEMORY_RESOURCE=async runs a pipeline and reports its allocations", {
  skip_if_no_gpu()
  out <- f57_child(function(load, ...) {
    df <- data.frame(g = c(1L, 2L, 1L, 2L), x = c(1, 2, 3, 4))
    s0 <- gpu_memory_state()
    g <- tbl_gpu(data.frame(x = runif(1e6)), lazy = FALSE)
    s_live <- gpu_memory_state()
    rm(g)
    invisible(gc(full = TRUE))
    s_freed <- gpu_memory_state()
    res <- tbl_gpu(df, lazy = FALSE) |>
      dplyr::group_by(g) |>
      dplyr::mutate(r = cumsum(x), m = mean(x)) |>
      dplyr::arrange(dplyr::desc(x)) |>
      dplyr::collect()
    # A reload needs the source tree (`load` is NULL without one).
    reloaded <- !is.null(load)
    if (reloaded) load()
    list(resource = s0$resource, s0 = s0, s_live = s_live, s_freed = s_freed,
         res = as.data.frame(res), reloaded = reloaded,
         after_reload = gpu_memory_state()$resource,
         allocatable = gpu_allocatable_bytes(s_live))
  }, env = c(CUPLYR_MEMORY_POOL = "true", CUPLYR_MEMORY_RESOURCE = "async"))
  expect_identical(out$resource, "async")
  df <- data.frame(g = c(1L, 2L, 1L, 2L), x = c(1, 2, 3, 4))
  expected <- as.data.frame(
    dplyr::arrange(dplyr::mutate(dplyr::group_by(df, g), r = cumsum(x), m = mean(x)),
                   dplyr::desc(x))
  )
  expect_equal(out$res, expected, ignore_attr = TRUE)
  expect_gte(out$s_live$pool_used_bytes - out$s0$pool_used_bytes, 8e6)
  expect_lt(out$s_freed$pool_used_bytes - out$s0$pool_used_bytes, 1e6)
  expect_gte(out$allocatable, out$s_live$free_bytes)
  # Under R CMD check (installed package, no source tree) only this needs the
  # reload; the rest of the test runs there too.
  if (out$reloaded) expect_identical(out$after_reload, "async")
})

test_that("mutate() treats a forwarded missing .by/.before/.after as an error, an absent one as absent", {
  skip_if_no_gpu()
  df <- data.frame(x = 1:3)
  gt <- tbl_gpu(df, lazy = FALSE)

  by_fwd <- function(d, by) mutate(d, n = 1, .by = by)
  after_fwd <- function(d, a) mutate(d, n = 1, .after = a)
  before_fwd <- function(d, a) mutate(d, n = 1, .before = a)
  # `.by`'s message differs from dplyr's (resolve_by() in R/execute.R), so
  # only "it is an error" is pinned for it.
  expect_error(by_fwd(df))
  expect_error(by_fwd(gt))
  expect_error(by_fwd(tbl_gpu(df, lazy = TRUE)))
  # `.before`/`.after`: dplyr's own error, class and message.
  for (f in list(after_fwd, before_fwd)) {
    expect_error(f(df), class = "vctrs_error_subscript_oob")
    expect_error(f(gt), class = "vctrs_error_subscript_oob")
    expect_error(f(tbl_gpu(df, lazy = TRUE)), class = "vctrs_error_subscript_oob")
    expect_identical(
      conditionMessage(tryCatch(f(gt), error = identity)),
      conditionMessage(tryCatch(f(df), error = identity))
    )
  }

  # Absent and explicit NULL are both "not given".
  expect_same_as_dplyr(df, function(d) mutate(d, n = 1))
  expect_same_as_dplyr(df, function(d) mutate(d, n = 1, .by = NULL, .before = NULL, .after = NULL))
})

test_that("after any reload, new tables are allocated from the one memory resource", {
  skip_if_no_gpu()
  out <- f57_child(function(load, probe) {
    a <- probe()                               # first load
    # Stages b-d reload, which needs the source tree (`load` is NULL without
    # one): under R CMD check only the first load's stage runs.
    if (is.null(load)) return(list(a = a, reloaded = FALSE))
    load()
    b <- probe()                               # reload, no live table
    x <- tbl_gpu(data.frame(a = runif(1e5)), lazy = FALSE)
    load()
    c <- probe()                               # reload with a live table
    options(cuplyr.memory_pool = FALSE)
    load()
    d <- probe()                               # reload with the switch off
    list(a = a, b = b, c = c, d = d, x = nrow(dplyr::collect(x)), reloaded = TRUE)
  }, env = c(CUPLYR_MEMORY_POOL = "true", CUPLYR_MEMORY_RESOURCE = "pool"), helper = f57_probe)
  expect_f57_pooled(out$a, "a")
  if (out$reloaded) {
    expect_identical(out$x, 100000L)
    for (stage in c("b", "c", "d")) expect_f57_pooled(out[[stage]], stage)
    # One resource: every stage reports the same pool.
    expect_identical(out$d$pool_bytes, out$a$pool_bytes)
  }
})

test_that("pkgload::unload() then load_all() keeps old tables and libcudf working", {
  skip_if_no_gpu()
  skip_if_no_source_tree()   # every claim here is about a reload
  # `first_pool`: whether the first load in the process has the pool. With it
  # off, the second load creates the resource (the binding is the same DLL both
  # times; pkgload::unload() never unloads it).
  run <- function(first_pool) {
    f57_child(function(load, ...) {
      df <- data.frame(g = c(1L, 2L, 1L, 2L, 3L), x = c(5, 1, 4, 2, 3))
      options(cuplyr.memory_pool = TRUE)
      load()
      # Columns allocated by, and finalized through, the copy about to go.
      old <- tbl_gpu(data.frame(v = runif(1e5)), lazy = FALSE)
      old_sorted <- dplyr::arrange(old, v)
      pkgload::unload("cuplyr")
      # Map another library into the address range the unloaded copy left, so
      # the next copy can't land on it and run in its place by accident.
      filler <- file.path(tempdir(), "f57filler.so")
      file.copy(file.path(R.home("library"), "stats", "libs", "stats.so"), filler)
      dyn.load(filler)
      load()
      new <- as.data.frame(tbl_gpu(df, lazy = FALSE) |>
        dplyr::group_by(g) |>
        dplyr::summarise(s = sum(x)) |>
        dplyr::arrange(g) |>
        dplyr::collect())
      n_old <- nrow(dplyr::collect(old_sorted))
      rm(old, old_sorted)
      invisible(gc(full = TRUE))
      invisible(gc(full = TRUE))
      z <- dplyr::collect(dplyr::arrange(tbl_gpu(data.frame(v = runif(1e6)), lazy = FALSE), v))
      list(new = new, n_old = n_old, sorted = !is.unsorted(z$v), n = nrow(z),
           resource = gpu_memory_state()$resource)
    }, env = c(CUPLYR_MEMORY_POOL = if (first_pool) "true" else "0",
               CUPLYR_MEMORY_RESOURCE = "pool"))
  }
  df <- data.frame(g = c(1L, 2L, 1L, 2L, 3L), x = c(5, 1, 4, 2, 3))
  expected <- as.data.frame(dplyr::arrange(
    dplyr::summarise(dplyr::group_by(df, g), s = sum(x)), g))
  for (first_pool in c(TRUE, FALSE)) {
    out <- run(first_pool)
    expect_equal(out$new, expected, ignore_attr = TRUE)
    expect_identical(out$n_old, 100000L)
    expect_true(out$sorted)
    expect_identical(out$n, 1000000L)
    expect_identical(out$resource, "pool")
  }
})
