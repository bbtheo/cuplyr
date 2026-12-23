# #166: the package passes R CMD check (0 errors, 0 warnings) on libcudf 26.10.
#
# These tests reproduce individual check findings with the tools:: functions
# R CMD check uses, so each one fails here instead of after a 40-minute check.
# The ones that read the source tree skip under R CMD check, which runs the real
# checks itself; the NAMESPACE ones also run against the installed package.

use_dplyr("arrange", "filter", "group_by", "mutate", "rowwise", "slice_max", "slice_min",
          "summarise", "anti_join", "inner_join", "semi_join")

# The source tree when there is one, else the installed package.
p166_package <- function() cuplyr_source_root() %||% system.file(package = "cuplyr")

# The package's NAMESPACE directives.
p166_ns_info <- function() {
  root <- p166_package()
  parseNamespaceFile(basename(root), dirname(root))
}

# Name -> package for every function the namespace imports (importFrom() and
# whole-package import()).
p166_imported <- function(info) {
  out <- character()
  for (imp in info$imports) {
    if (is.character(imp) && length(imp) == 1L) {
      ex <- getNamespaceExports(imp)
      out[ex] <- imp
    } else {
      pkg <- imp[[1L]]
      nms <- imp[[2L]]
      if (!is.null(names(nms)) && any(nzchar(names(nms)))) nms <- unname(nms)
      out[nms] <- pkg
    }
  }
  out
}

test_that("#166: every S3 method's generic is visible with only the stated imports", {
  # R CMD check loads the namespace with R_DEFAULT_PACKAGES=NULL: then only
  # cuplyr itself, its imports and base are visible when the S3 methods are
  # registered, and `S3method(head, tbl_gpu)` without an import of
  # utils::head fails with "object 'head' not found whilst loading namespace".
  info <- p166_ns_info()
  s3 <- info$S3methods
  imported <- p166_imported(info)
  own <- ls(asNamespace("cuplyr"), all.names = TRUE)
  base <- ls(.BaseNamespaceEnv, all.names = TRUE)
  delayed <- !is.na(s3[, 4L])
  generics <- unique(s3[!delayed, 1L])
  visible <- generics %in% c(own, names(imported), base)
  expect_identical(generics[!visible], character(),
                   label = "S3 generics not visible from the namespace")
})

test_that("#166: utils is a stated dependency whenever the namespace imports from it", {
  info <- p166_ns_info()
  imported <- unique(p166_imported(info))
  desc <- read.dcf(file.path(p166_package(), "DESCRIPTION"), fields = c("Imports", "Depends"))
  stated <- trimws(sub("\\(.*", "", unlist(strsplit(paste(desc[1, ], collapse = ","), ","))))
  stated <- stated[nzchar(stated) & !is.na(stated)]
  expect_true("head" %in% names(p166_imported(info)) &&
                identical(unname(p166_imported(info)["head"]), "utils"),
              label = "NAMESPACE imports utils::head (S3method(head, tbl_gpu))")
  expect_identical(setdiff(imported, c(stated, "base")), character(),
                   label = "packages imported in NAMESPACE but not in DESCRIPTION")
})

test_that("#166: S3 methods have the arguments of their generics (R CMD check rule)", {
  # tools::checkS3methods()'s checkArgs(): the method's arguments before `...`
  # match the generic's by name and position, it has every argument of the
  # generic (or `...`), and its own extra arguments are allowed only when the
  # generic has `...`.
  info <- p166_ns_info()
  s3 <- info$S3methods
  imported <- p166_imported(info)
  ns <- asNamespace("cuplyr")
  ops <- c("+", "-", "*", "/", "^", "%%", "%/%", "&", "|", "!", "==", "!=",
           "<", "<=", ">=", ">")

  generic_fun <- function(g, delayed_pkg) {
    if (!is.na(delayed_pkg)) {
      if (!requireNamespace(delayed_pkg, quietly = TRUE)) return(NULL)
      return(get0(g, envir = asNamespace(delayed_pkg), inherits = FALSE))
    }
    if (exists(g, envir = ns, inherits = FALSE)) return(get(g, envir = ns))
    if (!is.na(imported[g])) return(getExportedValue(imported[[g]], g))
    f <- get0(g, envir = .BaseNamespaceEnv, inherits = FALSE)
    if (is.primitive(f)) {
      f <- get0(g, envir = .GenericArgsEnv, inherits = FALSE) %||%
        get0(g, envir = .ArgsEnv, inherits = FALSE)
    }
    f
  }

  bad <- character()
  for (i in seq_len(nrow(s3))) {
    g <- s3[i, 1L]
    if (g %in% ops) next
    m <- if (is.na(s3[i, 3L])) paste(g, s3[i, 2L], sep = ".") else s3[i, 3L]
    gf <- generic_fun(g, s3[i, 4L])
    mf <- get0(m, envir = ns, inherits = FALSE)
    if (!is.function(gf) || !is.function(mf)) next
    gArgs <- names(formals(gf))
    if (g == "plot") gArgs <- gArgs[-2L]
    ogArgs <- gArgs
    mArgs <- names(formals(mf))
    if (endsWith(m, ".formula")) {
      if (gArgs[1L] != "...") gArgs <- gArgs[-1L]
      mArgs <- mArgs[-1L]
    }
    dotsPos <- which(gArgs == "...")
    ipos <- if (length(dotsPos)) seq_len(dotsPos[1L] - 1L) else seq_along(gArgs)
    dotsPos <- which(mArgs == "...")
    if (length(dotsPos)) ipos <- ipos[seq_len(dotsPos[1L] - 1L)]
    posMatchOK <- identical(gArgs[ipos], mArgs[ipos])
    argMatchOK <- all(gArgs %in% mArgs) || length(dotsPos) > 0L
    margMatchOK <- all(mArgs %in% c("...", gArgs)) || "..." %in% ogArgs
    if (!(posMatchOK && argMatchOK && margMatchOK)) {
      bad <- c(bad, sprintf("%s: generic (%s), method (%s)", m,
                            paste(ogArgs, collapse = ", "),
                            paste(names(formals(mf)), collapse = ", ")))
    }
  }
  expect_identical(bad, character())
})

test_that("#166: rowwise.tbl_gpu() takes `data` like dplyr::rowwise() and still works", {
  skip_if_no_gpu()
  expect_identical(names(formals(cuplyr:::rowwise.tbl_gpu))[1L],
                   names(formals(dplyr::rowwise))[1L])
  df <- tibble::tibble(g = c(1, 1, 2), a = c(1, 2, 3), b = c(4, 5, 6))
  expect_same_as_dplyr(df, function(d) summarise(rowwise(d, g), t = a + b, .groups = "keep"))
  expect_same_as_dplyr(df, function(d) mutate(rowwise(d), t = max(a, b)))
  expect_same_as_dplyr(df, function(d) mutate(rowwise(data = d), t = a - b))
  expect_same_as_dplyr_lazy(df, function(d) mutate(rowwise(d, g), t = min(a, b)))
})

test_that("#166: head() and tail() still dispatch to the tbl_gpu methods", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:10, y = letters[1:10])
  expect_same_as_dplyr(df, function(d) utils::head(d, 3))
  expect_same_as_dplyr(df, function(d) utils::tail(d, 4))
  expect_same_as_dplyr(df, function(d) utils::head(d, -8))
  expect_same_as_dplyr(df[0, ], function(d) utils::head(d, 3))
})

# The check's own functions: each prints nothing when it finds nothing.
p166_checks <- list(
  "the code and the usage sections of the help pages agree" = tools::codoc,
  "help pages link only to topics that exist" = tools:::.check_Rd_xrefs,
  "every package the R code calls with :: is a stated dependency" = tools:::.check_packages_used
)

for (finding in names(p166_checks)) {
  test_that(paste("#166:", finding), {
    skip_if_no_source_tree()
    res <- p166_checks[[finding]](dir = cuplyr_source_root())
    expect_identical(utils::capture.output(print(res)), character())
  })
}

test_that("#166: R code is ASCII outside comments", {
  skip_if_no_source_tree()
  expect_identical(as.character(tools:::.check_package_ASCII_code(cuplyr_source_root())),
                   character())
})

# --- libcudf 26.10 deprecations -------------------------------------------------
#
# Whatever differs between libcudf 26.02 (the minimum) and 26.10 lives in
# inst/binding/src/cuplyr_compat.hpp, or the RMM block of cuplyr_mr.hpp. The real
# criterion is a build with no -Wdeprecated-declarations warnings
# (tools/check-deprecations); this catches a reintroduced call without a compile.

p166_src_files <- function() {
  src <- file.path(cuplyr_source_root(), "inst", "binding", "src")
  files <- list.files(src, pattern = "\\.(cpp|hpp|h|cu|cuh)$", full.names = TRUE)
  files[!basename(files) %in% c("cuplyr_compat.hpp", "cuplyr_mr.hpp", "RcppExports.cpp")]
}

# The file's code with // and /* */ comments and #include lines removed.
p166_code <- function(path) {
  lines <- readLines(path, warn = FALSE)
  lines <- lines[!grepl("^\\s*#\\s*include", lines)]
  txt <- paste(lines, collapse = "\n")
  txt <- gsub("/\\*.*?\\*/", " ", txt, perl = TRUE)
  gsub("//[^\n]*", "", txt, perl = TRUE)
}

# Source files whose code satisfies `is_offender`.
p166_offenders <- function(is_offender) {
  files <- p166_src_files()
  basename(files[vapply(files, function(f) is_offender(p166_code(f)), logical(1))])
}

p166_deprecated <- c(
  "cuda_stream_view" = "\\bcuda_stream_view\\b",
  "apply_boolean_mask()" = "(?<![\\w:])apply_boolean_mask\\s*\\(|cudf::apply_boolean_mask\\b",
  "nans_to_nulls()" = "(?<![\\w:])nans_to_nulls\\s*\\(|cudf::nans_to_nulls\\b",
  "parquet reader columns()" = "\\.columns\\s*\\("
)

for (api in names(p166_deprecated)) {
  test_that(sprintf("#166: no deprecated %s outside the compatibility headers", api), {
    skip_if_no_source_tree()
    offenders <- p166_offenders(function(code) grepl(p166_deprecated[[api]], code, perl = TRUE))
    expect_identical(offenders, character())
  })
}

test_that("#166: no scalar slice_strings() overload outside the compatibility headers", {
  skip_if_no_source_tree()
  offenders <- p166_offenders(function(code) {
    calls <- regmatches(code, gregexpr("slice_strings\\s*\\([^;]*;", code, perl = TRUE))[[1]]
    any(grepl("scalar", calls))
  })
  expect_identical(offenders, character())
})

test_that("#166: NaN-to-NA conversion, filters and substr() still match dplyr", {
  skip_if_no_gpu()
  # What the compatibility headers wrap: nans_to_nulls (grouped aggregation,
  # arrange/slice ordering, min/max), the retention mask (filter, joins,
  # slice_sample/slice_*), and the substr() slice.
  df <- tibble::tibble(
    g = c(1L, 1L, 2L, 2L, 3L, 3L, NA),
    x = c(NaN, 1.5, NA, 2, NaN, 0.5, 4),
    s = c("alpha", "be", NA, "", "gamma", "e", "delta")
  )
  expect_same_as_dplyr(df, function(d) filter(d, x > 1 | is.na(g)))
  expect_same_as_dplyr(df, function(d) filter(d, !is.na(x)))
  expect_same_as_dplyr(df, function(d) {
    summarise(group_by(d, g), m = mean(x, na.rm = TRUE), mx = max(x, na.rm = TRUE),
              n = sum(!is.na(x)))
  }, arrange_by = "g")
  expect_same_as_dplyr(df, function(d) arrange(d, x, g))
  expect_same_as_dplyr(df, function(d) slice_max(d, x, n = 2))
  expect_same_as_dplyr(df, function(d) slice_min(d, x, n = 2, with_ties = FALSE))
  expect_same_as_dplyr(df, function(d) mutate(d, t = substr(s, 2, 4)))
  expect_same_as_dplyr_lazy(df, function(d) {
    d |> filter(!is.na(s)) |> mutate(t = substr(s, 1, 2))
  })
  y <- tibble::tibble(g = c(1L, 3L, NA), w = c("a", "c", "n"))
  other <- function(d) if (inherits(d, "tbl_gpu")) tbl_gpu(y, lazy = is_lazy(d)) else y
  expect_same_as_dplyr(df, function(d) semi_join(d, other(d), by = "g"))
  expect_same_as_dplyr(df, function(d) anti_join(d, other(d), by = "g"))
  expect_same_as_dplyr(df, function(d) inner_join(d, other(d), by = "g"),
                       arrange_by = c("g", "x", "s"))
  expect_same_as_dplyr(df[0, ], function(d) filter(d, x > 1))
})

# --- dplyr's regroup message ----------------------------------------------------
#
# dplyr prints "summarise() has regrouped the output" only when the caller's top
# environment is the global environment, or dplyr.summarise.inform is TRUE.
# testthat::test_check() evaluates the tests in a child of the package namespace,
# so there neither dplyr nor cuplyr prints it.

test_that("#166: the regroup message follows dplyr's caller-environment rule", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(1, 1, 2), b = c(1, 2, 2), x = 1:3)
  call <- quote(dplyr::summarise(dplyr::group_by(d, a, b), m = mean(x)))
  says <- function(d, parent) {
    e <- new.env(parent = parent)
    assign("d", d, envir = e)
    msgs <- character()
    withCallingHandlers(eval(call, e), message = function(m) {
      msgs <<- c(msgs, conditionMessage(m))
      invokeRestart("muffleMessage")
    })
    any(grepl("regrouped", msgs))
  }
  withr::local_options(dplyr.summarise.inform = NULL)
  for (parent in list(globalenv(), asNamespace("cuplyr"))) {
    expect_identical(says(tbl_gpu(df), parent), says(df, parent))
  }
  expect_true(says(tbl_gpu(df), globalenv()))
  withr::local_options(dplyr.summarise.inform = TRUE)
  expect_true(says(tbl_gpu(df), asNamespace("cuplyr")))
  expect_true(says(df, asNamespace("cuplyr")))
})
