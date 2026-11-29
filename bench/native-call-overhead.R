# Cost of calling a native entry point, with the wrapper written five ways
# (#177; informs #178, which will generate the wrappers).
#
#   tools/r 'source("bench/native-call-overhead.R")'
#
# The entry points are small and do no GPU work, so what is timed is the R to
# C++ call itself. Every wrapper is an R closure around one .Call(), byte-compiled
# with compiler::cmpfun() (today's wrapper too: load_all() only JIT-compiles it)
# and called from the same byte-compiled loop, so they differ in how the closure
# finds the native symbol; for `accessor` that is a second closure call:
#   today         the wrapper in R/RcppExports.R as generated now:
#                 .Call(`_cuplyr_name`, ...), the NativeSymbolInfo object that
#                 useDynLib(.registration = TRUE) leaves in the namespace
#   today_local   the same body, built the way this script builds the other
#                 variants (its own environment under the namespace, holding the
#                 symbol). A control: its gap to `today` is what that construction
#                 costs, and should be noise
#   accessor      .Call(native("_cuplyr_name"), ...): the wrapper plus a call of
#                 native(), a closure returning the symbol from an environment
#                 filled once by getNativeSymbolInfo() (the design #178 plans)
#   env_dollar    .Call(syms$`_cuplyr_name`, ...): the same environment, read in
#                 the wrapper
#   closure_sym   the symbol captured in the wrapper's closure
#   string        .Call("_cuplyr_name", ..., PACKAGE = "cuplyr"): looked up by name
#                 on every call (what mlverse/cuda.ml does)
#   bare          .Call(sym, ...) straight from the loop: no wrapper, the floor
#
# Repeats are interleaved (every variant is timed once per round, the order
# reversed every other round) and the median per variant is reported. "vs today"
# is ns per call minus today's. Timings come from system.time() over 1e5 calls,
# so they are resolved to about 10 ns; differences below that are noise.

stopifnot(requireNamespace("compiler", quietly = TRUE))
dll <- getLoadedDLLs()[["cuplyr"]]
stopifnot(!is.null(dll))
ns <- asNamespace("cuplyr")
frame <- new.env()

# entry -> TRUE when its wrapper takes one argument (an environment)
entries <- c(gpu_alloc_window_count = FALSE, gpu_call_scope_active = TRUE,
             cuplyr_build_versions = FALSE)
variants <- c("today", "today_local", "accessor", "env_dollar", "closure_sym", "string", "bare")

make_variant <- function(entry, kind) {
  native_name <- paste0("_cuplyr_", entry)
  sym <- getNativeSymbolInfo(native_name, PACKAGE = dll)
  # every variant's closure sits in its own environment under the namespace, holding
  # what the variants might look up (so each lookup is one hop away)
  env <- new.env(parent = ns)
  syms <- new.env(parent = emptyenv())
  assign(native_name, sym, envir = syms)
  assign(native_name, sym, envir = env)
  env$syms <- syms
  env$native <- function(name) syms[[name]]
  env$sym <- sym
  f <- getFromNamespace(entry, "cuplyr")
  args <- lapply(names(formals(f)), as.symbol)
  head <- switch(kind,
    today_local = as.symbol(native_name),
    accessor = call("native", native_name),
    env_dollar = call("$", quote(syms), as.symbol(native_name)),
    closure_sym = quote(sym),
    string = native_name)
  extra <- if (kind == "string") list(PACKAGE = "cuplyr") else list()
  body <- as.call(c(list(quote(.Call), head), args, extra))
  fn <- f
  body(fn) <- body
  environment(fn) <- env
  compiler::cmpfun(fn)
}

# One byte-compiled loop per call shape: n calls of fn(...) or of bare .Call(sym, ...)
make_loop <- function(bare, takes_arg) {
  args <- if (takes_arg) list(quote(frame)) else list()
  call <- if (bare) as.call(c(list(quote(.Call), quote(sym)), args)) else as.call(c(list(quote(fn)), args))
  compiler::cmpfun(eval(bquote(function(n, fn, sym, frame) for (i in seq_len(n)) .(call))))
}

measure <- function(entry, takes_arg, n = 1e5, rounds = 15) {
  wrapped <- variants[variants != "bare"]
  fns <- c(list(today = compiler::cmpfun(getFromNamespace(entry, "cuplyr"))),
           lapply(stats::setNames(nm = wrapped[-1]), make_variant, entry = entry))
  sym <- getNativeSymbolInfo(paste0("_cuplyr_", entry), PACKAGE = dll)
  loop_wrapped <- make_loop(FALSE, takes_arg)
  loop_bare <- make_loop(TRUE, takes_arg)
  run <- function(v) {
    loop <- if (v == "bare") loop_bare else loop_wrapped
    fn <- fns[[v]]
    loop(100, fn, sym, frame)
    system.time(loop(n, fn, sym, frame), gcFirst = FALSE)[["elapsed"]] / n * 1e9
  }

  # all variants must agree before they are compared
  value <- function(v) {
    if (v == "bare") return(if (takes_arg) .Call(sym, frame) else .Call(sym))
    if (takes_arg) fns[[v]](frame) else fns[[v]]()
  }
  vals <- lapply(variants, value)
  stopifnot(all(vapply(vals, identical, logical(1), vals[[1]])))

  samples <- sapply(seq_len(rounds), function(r) {
    order <- if (r %% 2 == 1) variants else rev(variants)
    vapply(order, run, numeric(1))[variants]
  })
  ns_per_call <- apply(samples, 1, stats::median)
  data.frame(entry = entry, variant = variants, ns_per_call = round(unname(ns_per_call)),
             vs_today = round(unname(ns_per_call - ns_per_call[["today"]])),
             row.names = NULL)
}

res <- do.call(rbind, Map(measure, names(entries), entries))
print(res, row.names = FALSE)
