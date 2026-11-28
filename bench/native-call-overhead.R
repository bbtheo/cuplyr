# Cost of calling a native entry point, three ways (#177; informs #178).
#
#   tools/r 'source("bench/native-call-overhead.R")'
#
# The entry points are small and do no GPU work, so what is timed is the R to
# C++ call itself:
#   wrapper : today's generated wrapper, whose body is .Call(`_cuplyr_name`, ...)
#             with the NativeSymbolInfo useDynLib(.registration = TRUE) made at
#             load time
#   cached  : .Call(sym, ...) with sym fetched once by getNativeSymbolInfo() and
#             kept in an environment behind a small accessor function
#   string  : .Call("_cuplyr_name", ..., PACKAGE = "cuplyr"), looked up by name
#             on every call (what mlverse/cuda.ml does)

dll <- getLoadedDLLs()[["cuplyr"]]
stopifnot(!is.null(dll))
frame <- new.env()

# the accessor pattern: symbols looked up once, behind a function
syms <- new.env(parent = emptyenv())
native <- function(name) syms[[name]]
for (nm in c("gpu_alloc_window_count", "gpu_call_scope_active", "cuplyr_build_versions")) {
  syms[[paste0("_cuplyr_", nm)]] <- getNativeSymbolInfo(paste0("_cuplyr_", nm), PACKAGE = dll)
}

# entry -> the call expression of each variant (the wrapper is fetched once, so
# `:::` is not timed)
entries <- list(
  gpu_alloc_window_count = list(
    wrapper = quote(f()),
    cached = quote(.Call(native("_cuplyr_gpu_alloc_window_count"))),
    string = quote(.Call("_cuplyr_gpu_alloc_window_count", PACKAGE = "cuplyr"))
  ),
  gpu_call_scope_active = list(
    wrapper = quote(f(frame)),
    cached = quote(.Call(native("_cuplyr_gpu_call_scope_active"), frame)),
    string = quote(.Call("_cuplyr_gpu_call_scope_active", frame, PACKAGE = "cuplyr"))
  ),
  cuplyr_build_versions = list(
    wrapper = quote(f()),
    cached = quote(.Call(native("_cuplyr_cuplyr_build_versions"))),
    string = quote(.Call("_cuplyr_cuplyr_build_versions", PACKAGE = "cuplyr"))
  )
)

# a byte-compiled loop of n calls of `call`; its median over 21 repeats, in ns/call
median_ns <- function(call, f, n = 1e5) {
  loop <- compiler::cmpfun(eval(bquote(function(n, f, frame, native) for (i in seq_len(n)) .(call))))
  loop(100, f, frame, native)
  per_call <- vapply(seq_len(21), function(i) {
    system.time(loop(n, f, frame, native), gcFirst = FALSE)[["elapsed"]] / n * 1e9
  }, numeric(1))
  stats::median(per_call)
}

res <- do.call(rbind, lapply(names(entries), function(entry) {
  e <- entries[[entry]]
  f <- getFromNamespace(entry, "cuplyr")
  # the three must agree before they are compared
  v <- lapply(e[c("wrapper", "cached", "string")], eval, envir = environment())
  stopifnot(identical(v$wrapper, v$cached), identical(v$wrapper, v$string))
  data.frame(entry = entry,
             wrapper_ns = median_ns(e$wrapper, f),
             cached_ns = median_ns(e$cached, f),
             string_ns = median_ns(e$string, f))
}))
res[-1] <- lapply(res[-1], round)
print(res, row.names = FALSE)
