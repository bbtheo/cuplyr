# Package test for the r-cuplyr conda package, run by conda/recipe.yaml with
# `Rscript --vanilla` inside the test environment. It needs no GPU: build
# machines have none. It checks that the package loads from this environment,
# that the binding it loads is the one the package carries (binding/cuplyr.so:
# the loader takes it before anything in the user's cache, so nothing is
# downloaded) and that the compiled library finds libcudf and librmm inside it.

# The environment prefix, from R itself: <prefix>/lib/R.
prefix <- normalizePath(file.path(R.home(), "..", ".."))

# A CUPLYR_BINDING in the builder's environment would be loaded instead.
Sys.unsetenv("CUPLYR_BINDING")

library(cuplyr)

# --vanilla still reads R_LIBS and R_LIBS_USER, so a cuplyr in a library the
# caller points at could be the one loaded. Test the environment's own.
pkg_dir <- normalizePath(find.package("cuplyr"))
if (!startsWith(pkg_dir, paste0(prefix, "/"))) {
  stop("cuplyr was loaded from ", pkg_dir, ", not from the environment ",
       prefix, call. = FALSE)
}

# Loading cuplyr loads the binding; report which one it is.
info <- cuplyr_backend_info()
print(info)
if (!identical(cuplyr_backend_info()$binding_source, "package")) {
  stop("cuplyr's binding comes from ", format(cuplyr_backend_info()$binding_source),
       ", not from the package (binding_source should be \"package\")", call. = FALSE)
}

so <- system.file("binding", "cuplyr.so", package = "cuplyr")
stopifnot(nzchar(so))

ldd <- system2("ldd", shQuote(so), stdout = TRUE, stderr = TRUE)
cat(ldd, sep = "\n")

missing <- grep("not found", ldd, value = TRUE)
if (length(missing)) {
  stop("unresolved libraries:\n", paste(missing, collapse = "\n"),
       call. = FALSE)
}

# Resolved path of one library, or NA when ldd doesn't list it.
resolved <- function(lib) {
  hit <- grep(paste0("^\\s*", lib, "\\.so"), ldd, value = TRUE)
  if (!length(hit)) {
    return(NA_character_)
  }
  sub("^.*=>\\s*(\\S+).*$", "\\1", hit[[1]])
}

for (lib in c("libcudf", "librmm")) {
  path <- resolved(lib)
  if (is.na(path)) {
    stop(lib, " is not a dependency of cuplyr.so", call. = FALSE)
  }
  # the same directory, however it is spelled
  path <- normalizePath(path)
  if (!startsWith(path, paste0(prefix, "/"))) {
    stop(lib, " resolves to ", path, ", outside the environment ", prefix,
         call. = FALSE)
  }
}

cat("cuplyr loads from", prefix, "and libcudf and librmm resolve inside it\n")
