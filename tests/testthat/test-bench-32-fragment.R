# The "fragment" unit of the memory-resource benchmark
# (bench/memory-resource-lib.R, task "memory") sets up the pattern it claims
# to measure, under both resources, at a small size (frag_mb = 16: six tables
# of 16 MB and six of 48 MB, a 48 MB request).
#
# The pattern: what the resource never handed out is less than the request,
# the dropped tables leave holes that are each smaller than the request but
# together larger. If the set-up drifts (filler that doesn't bring the unused
# space under the request, holes that coalesce), the workload measures nothing.
#
# What each resource then does with the request is the measured result:
# - pool: RMM's pool can't place the request in any free block (the unused tail
#   is under the request, each hole is a third of it, and live 48 MB tables sit
#   between the holes), so it grows, by doubling, at least by the request.
# - async: where CUDA places the blocks isn't visible, so the layout can't be
#   checked; the reading is the reservation, which doesn't grow by the request
#   (the freed memory was reused). That is what the vignette reports.
#
# bench/ is .Rbuildignore'd, so these skip outside a source checkout.

# The fragment readings of one memory child under `config`, as a named vector.
mr32f_fragment <- function(config, frag_mb = 16) {
  # The pool child reserves 1 GiB at load and doubles to 2 GiB at the request,
  # plus its CUDA context.
  skip_unless_bench_child_fits(2.5e9)
  mr <- memory_bench_lib()
  res <- mr$mr_run_child("memory", config, sizes = mr$mr_sizes(frag_mb = frag_mb),
                         root = bench_source_root(), workloads = "fragment", timeout = 600)
  expect_identical(res$resource, config)
  f <- res$fragment
  expect_s3_class(f, "data.frame")
  expect_setequal(f$metric, c("reserved_start_bytes", "reserved_after_tables_bytes",
                              "filler_bytes", "never_used_bytes", "holes_bytes",
                              "each_hole_bytes", "request_bytes",
                              "request_reserved_before_bytes", "request_reserved_after_bytes"))
  b <- stats::setNames(f$bytes, f$metric)
  expect_true(all(is.finite(b)), label = paste(config, "readings are all numbers"))
  b
}

# The set-up both resources share.
mr32f_expect_pattern <- function(b, frag_mb, config) {
  request <- b[["request_bytes"]]
  lbl <- function(x) paste(config, x)
  # the request is one table of 3 * frag_mb
  expect_gte(request, 3 * frag_mb * 1e6)
  expect_lt(request, 3 * frag_mb * 1e6 * 1.01)
  # less than the request was never handed out, so the request can't go there
  expect_lt(b[["never_used_bytes"]], request, label = lbl("never-used space"))
  # six holes, each smaller than the request, together larger
  expect_lt(b[["each_hole_bytes"]], request, label = lbl("each hole"))
  expect_gt(b[["holes_bytes"]], request, label = lbl("the holes together"))
  # the holes are the six dropped frag_mb tables
  expect_gte(b[["holes_bytes"]], 6 * frag_mb * 1e6)
}

test_that("under pool the fragment pattern holds and the pool grows at the request", {
  b <- mr32f_fragment("pool")
  mr32f_expect_pattern(b, 16, "pool")
  grown <- b[["request_reserved_after_bytes"]] - b[["request_reserved_before_bytes"]]
  expect_gte(grown, b[["request_bytes"]])
  # nothing was trimmed: the pool never shrinks
  expect_gte(b[["request_reserved_before_bytes"]], b[["reserved_start_bytes"]])
})

test_that("under async the fragment pattern holds and the reservation doesn't grow by the request", {
  b <- mr32f_fragment("async")
  mr32f_expect_pattern(b, 16, "async")
  grown <- b[["request_reserved_after_bytes"]] - b[["request_reserved_before_bytes"]]
  expect_lt(grown, b[["request_bytes"]])
})
