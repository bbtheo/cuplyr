# Cost of calling a native entry point, three ways (#177; informs #178).
#
#   tools/r 'source("bench/native-call-overhead.R")'
#
# The entry points are small and do no GPU work, so what is timed is the R to
# C++ call itself:
#   wrapper : today's generated wrapper, cuplyr:::name(...), whose body is
#             .Call(`_cuplyr_name`, ...) with a NativeSymbolInfo that
#             useDynLib(.registration = TRUE) created at load time
#   cached  : .Call(sym, ...) with sym fetched once by getNativeSymbolInfo() and
#             kept in an environment behind a small accessor function
#   string  : .Call("_cuplyr_name", ..., PACKAGE = "cuplyr"), looked up by name
#             on every call (what mlverse/cuda.ml does)

dll <- getLoadedDLLs()[["cuplyr"]]
stopifnot(!is.null(dll))
frame <- new.env()

cache <- new.env(parent = emptyenv())
native <- function(name) {
  cache[[name]] %||% (cache[[name]] <- getNativeSymbolInfo(name, PACKAGE = dll))
}
`%||%` <- function(x, y) if (is.null(x)) y else x

variants <- list(
  gpu_alloc_window_count = list(
    wrapper = function() cuplyr:::gpu_alloc_window_count(),
    cached  = function() .Call(native("_cuplyr_gpu_alloc_window_count")),
    string  = function() .Call("_cuplyr_gpu_alloc_window_count", PACKAGE = "cuplyr")
  ),
  gpu_call_scope_active = list(
    wrapper = function() cuplyr:::gpu_call_scope_active(frame),
    cached  = function() .Call(native("_cuplyr_gpu_call_scope_active"), frame),
    string  = function() .Call("_cuplyr_gpu_call_scope_active", frame, PACKAGE = "cuplyr")
  ),
  cuplyr_build_versions = list(
    wrapper = function() cuplyr:::cuplyr_build_versions(),
    cached  = function() .Call(native("_cuplyr_cuplyr_build_versions")),
    string  = function() .Call("_cuplyr_cuplyr_build_versions", PACKAGE = "cuplyr")
  )
)

# median ns per call: 21 batches of n calls each
median_ns <- function(f, n = 2e4) {
  f()
  per_call <- vapply(seq_len(21), function(i) {
    t <- system.time(for (j in seq_len(n)) f(), gcFirst = FALSE)[["elapsed"]]
    t / n * 1e9
  }, numeric(1))
  stats::median(per_call)
}

res <- do.call(rbind, lapply(names(variants), function(entry) {
  v <- variants[[entry]]
  # the three must agree before they are compared
  stopifnot(identical(v$wrapper(), v$cached()), identical(v$wrapper(), v$string()))
  data.frame(entry = entry,
             wrapper_ns = median_ns(v$wrapper),
             cached_ns = median_ns(v$cached),
             string_ns = median_ns(v$string))
}))
res[-1] <- lapply(res[-1], round)
print(res, row.names = FALSE)
