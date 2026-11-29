# Issue 137: cuplyr's code reaches no unexported object of another package.
#
# CRAN doesn't accept `:::` into other packages, and treats
# getFromNamespace() / get(<name>, envir = asNamespace(<pkg>)) the same way.
# Each such read can also break without notice when the other package changes
# an internal. The static checks below parse every file in R/ (they need the
# source tree), the behaviour checks pin the code paths that used to read
# dplyr internals against dplyr itself.
#
# What may still spell `:::` in R/:
#   * the string "dplyr:::mutate_error", which is the condition class dplyr
#     itself gives a mutate() error (checked below against dplyr);
#   * the string "rlang:::use_as_label_infix", the rlang option dplyr itself
#     sets around as_label() (dplyr's with_no_rlang_infix_labeling(), R/utils.R);
#   * the operator's own name ":::" and the placeholder `pkg:::fn`, where
#     cuplyr reads a user's `pkg:::fn` call.

p137_allowed_strings <- c(":::", "dplyr:::mutate_error", "rlang:::use_as_label_infix")

p137_r_files <- function() {
  root <- cuplyr_source_root()
  list.files(file.path(root, "R"), pattern = "[.][Rr]$", full.names = TRUE)
}

# Namespace a call like asNamespace("pkg") / getNamespace("pkg") names, or NULL.
p137_ns_literal <- function(x) {
  if (!is.call(x) || length(x) != 2L) return(NULL)
  head <- x[[1L]]
  if (is.call(head) && length(head) == 3L && identical(head[[1L]], as.name("::"))) {
    head <- head[[3L]]
  }
  if (!is.symbol(head) || !as.character(head) %in% c("asNamespace", "getNamespace")) {
    return(NULL)
  }
  if (is.character(x[[2L]]) && length(x[[2L]]) == 1L) x[[2L]] else NULL
}

p137_call_name <- function(x) {
  head <- x[[1L]]
  if (is.call(head) && length(head) == 3L &&
        (identical(head[[1L]], as.name("::")) || identical(head[[1L]], as.name(":::")))) {
    head <- head[[3L]]
  }
  if (is.symbol(head)) as.character(head) else ""
}

# Every object one top-level expression reads from another package's
# namespace: a data frame of pkg, name (NA when the name isn't a literal) and
# how it was read. Variables bound to asNamespace("pkg") anywhere in the
# expression count as that namespace.
p137_namespace_reads <- function(e) {
  binds <- list()
  find_binds <- function(x) {
    if (!is.call(x)) return(invisible())
    if (length(x) == 3L && (identical(x[[1L]], as.name("<-")) || identical(x[[1L]], as.name("="))) &&
          is.symbol(x[[2L]])) {
      pkg <- p137_ns_literal(x[[3L]])
      if (!is.null(pkg)) binds[[as.character(x[[2L]])]] <<- pkg
    }
    for (a in as.list(x)) if (!missing(a)) find_binds(a)
  }
  find_binds(e)
  ns_of <- function(x) {
    pkg <- p137_ns_literal(x)
    if (!is.null(pkg)) return(pkg)
    if (is.symbol(x) && !is.null(binds[[as.character(x)]])) return(binds[[as.character(x)]])
    NULL
  }
  out <- list()
  add <- function(pkg, name, how) {
    out[[length(out) + 1L]] <<- data.frame(pkg = pkg, name = name, how = how)
  }
  walk <- function(x) {
    if (!is.call(x)) return(invisible())
    fn <- p137_call_name(x)
    head <- x[[1L]]
    if (identical(head, as.name(":::"))) {
      add(as.character(x[[2L]]), as.character(x[[3L]]), ":::")
    } else if (fn %in% c("getFromNamespace", "getAnywhere", "fixInNamespace",
                         "assignInNamespace")) {
      args <- as.list(x)[-1L]
      nm <- if (length(args) >= 1L && is.character(args[[1L]])) args[[1L]] else NA_character_
      pkg <- if (length(args) >= 2L && is.character(args[[2L]])) args[[2L]] else "?"
      add(pkg, nm, fn)
    } else if ((identical(head, as.name("$")) || identical(head, as.name("[["))) &&
                 length(x) == 3L && !is.null(ns_of(x[[2L]]))) {
      nm <- x[[3L]]
      nm <- if (is.symbol(nm)) as.character(nm) else if (is.character(nm)) nm else NA_character_
      add(ns_of(x[[2L]]), nm, as.character(head))
    } else if (fn %in% c("get", "get0", "exists", "mget")) {
      args <- as.list(x)[-1L]
      nms <- names(args) %||% rep("", length(args))
      env <- if ("envir" %in% nms) args[["envir"]] else if ("pos" %in% nms) args[["pos"]] else {
        pos <- which(nms == "")
        if (length(pos) >= 2L) args[[pos[[2L]]]]
      }
      pkg <- if (!is.null(env)) ns_of(env)
      if (!is.null(pkg)) {
        first <- if ("x" %in% nms) args[["x"]] else args[[which(nms == "")[[1L]]]]
        add(pkg, if (is.character(first)) first else NA_character_, fn)
      }
    }
    for (a in as.list(x)) if (!missing(a)) walk(a)
  }
  walk(e)
  if (length(out)) do.call(rbind, out) else data.frame(pkg = character(), name = character(), how = character())
}

test_that("no code in R/ calls `:::` into another package", {
  skip_if_no_source_tree()
  bad <- character()
  for (f in p137_r_files()) {
    pd <- utils::getParseData(parse(f, keep.source = TRUE))
    hit <- pd[pd$token == "NS_GET_INT", , drop = FALSE]
    if (nrow(hit)) bad <- c(bad, sprintf("%s:%d", basename(f), hit$line1))
  }
  expect_identical(bad, character(), info = "`:::` operators in R/ code")
})

test_that("R/ reads only exported objects from other packages' namespaces", {
  skip_if_no_source_tree()
  bad <- character()
  for (f in p137_r_files()) {
    for (e in parse(f, keep.source = FALSE)) {
      reads <- p137_namespace_reads(e)
      for (i in seq_len(nrow(reads))) {
        pkg <- reads$pkg[[i]]
        nm <- reads$name[[i]]
        how <- reads$how[[i]]
        ok <- if (how %in% c(":::", "getFromNamespace", "getAnywhere", "fixInNamespace",
                             "assignInNamespace")) {
          FALSE
        } else if (pkg %in% c("base", "cuplyr")) {
          TRUE
        } else {
          !is.na(nm) && nm %in% getNamespaceExports(pkg)
        }
        if (!ok) bad <- c(bad, sprintf("%s: %s(%s, %s)", basename(f), how, pkg, nm))
      }
    }
  }
  expect_identical(unique(bad), character(),
                   info = "reads of unexported (or unverifiable) objects of another namespace")
})

test_that("`:::` appears in R/ only as dplyr's class, rlang's option or the operator's name", {
  skip_if_no_source_tree()
  bad <- character()
  for (f in p137_r_files()) {
    pd <- utils::getParseData(parse(f, keep.source = TRUE))
    pd <- pd[pd$terminal & grepl(":::", pd$text, fixed = TRUE), , drop = FALSE]
    for (i in seq_len(nrow(pd))) {
      tok <- pd$token[[i]]
      txt <- pd$text[[i]]
      ok <- if (tok == "STR_CONST") {
        eval(parse(text = txt)[[1L]]) %in% p137_allowed_strings
      } else if (tok %in% c("SYMBOL", "SYMBOL_SUB")) {
        gsub("`", "", txt, fixed = TRUE) %in% p137_allowed_strings
      } else if (tok == "COMMENT") {
        # comments may name the operator and the `pkg:::fn` form a user writes,
        # and dplyr's class / rlang's option, but no internal of a package
        rest <- txt
        for (s in c(p137_allowed_strings[-1L], "pkg:::")) rest <- gsub(s, "", rest, fixed = TRUE)
        rest <- gsub("`:::`", "", rest, fixed = TRUE)
        !grepl(":::", rest, fixed = TRUE)
      } else {
        FALSE
      }
      if (!ok) bad <- c(bad, sprintf("%s:%d: %s", basename(f), pd$line1[[i]], txt))
    }
  }
  expect_identical(bad, character(), info = "`:::` spelled outside the allowed names")
})

test_that("the class and option names kept with `:::` are dplyr's and rlang's own", {
  e <- tryCatch(dplyr::mutate(tibble::tibble(x = 1), y = stop("boom")), error = identity)
  expect_s3_class(e, "dplyr:::mutate_error")
  e <- tryCatch(dplyr::transmute(tibble::tibble(x = 1), y = stop("boom")), error = identity)
  expect_s3_class(e, "dplyr:::mutate_error")
  # the option rlang::as_label() consults for infix calls: with it FALSE an
  # infix call is labelled without its operands
  long <- quote(aaaaaaaaaaaaaaaaaaaa + bbbbbbbbbbbbbbbbbbbb + cccccccccccccccccccc +
                  dddddddddddddddddddd)
  off <- rlang::with_options("rlang:::use_as_label_infix" = FALSE, rlang::as_label(long))
  on <- rlang::with_options("rlang:::use_as_label_infix" = TRUE, rlang::as_label(long))
  expect_false(identical(off, on))
})

# ---------------------------------------------------------------------------
# The code paths that used to read dplyr internals, against dplyr
# ---------------------------------------------------------------------------

p137_df <- function() {
  data.frame(
    g = c(1L, 1L, 2L, 2L, 2L, 3L),
    x = c(5, 3, NA, 3, 1, 2),
    y = c("a", "b", "c", "d", "e", "f"),
    z = c(10L, 20L, 30L, NA, 50L, 60L),
    stringsAsFactors = FALSE
  )
}

test_that("top_n() and top_frac() match dplyr, eager and lazy, grouped and not", {
  skip_if_no_gpu()
  df <- p137_df()
  pipes <- list(
    function(d) dplyr::top_n(d, 2, x),
    function(d) dplyr::top_n(d, -2, x),
    function(d) dplyr::top_n(d, 2, z),
    function(d) dplyr::top_n(group_by(d, g), 1, x),
    function(d) dplyr::top_n(group_by(d, g), -1, z),
    function(d) dplyr::top_frac(d, 0.5, x),
    function(d) dplyr::top_n(d, 0, x),
    function(d) dplyr::top_n(filter(d, x > 100), 2, x)
  )
  for (p in pipes) {
    expect_same_as_dplyr(df, p)
    expect_same_as_dplyr_lazy(df, p)
  }
})

test_that("filter() with dplyr's top_n_rank() named with `:::` matches dplyr", {
  skip_if_no_gpu()
  df <- p137_df()
  p <- function(d) filter(d, dplyr:::top_n_rank(2, x))
  expect_same_as_dplyr(df, p)
  expect_same_as_dplyr_lazy(df, p)
  p <- function(d) filter(group_by(d, g), dplyr:::top_n_rank(-1, x))
  expect_same_as_dplyr(df, p)
  expect_same_as_dplyr_lazy(df, p)
})

test_that("a user's own top_n_rank() is not taken for dplyr's", {
  skip_if_no_gpu()
  df <- p137_df()
  # not what dplyr's top_n_rank(2, x) keeps (the two largest x)
  top_n_rank <- function(n, wt) wt < n
  p <- function(d) filter(d, top_n_rank(2, x))
  expect_same_as_dplyr(df, p)
  expect_same_as_dplyr_lazy(df, p)
  p <- function(d) filter(group_by(d, g), top_n_rank(35L, z))
  expect_same_as_dplyr(df, p)
  expect_same_as_dplyr_lazy(df, p)
})

test_that("the _if() colwise verbs match dplyr, eager and lazy", {
  skip_if_no_gpu()
  df <- p137_df()
  pipes <- list(
    function(d) dplyr::mutate_if(d, is.numeric, ~ .x * 2),
    function(d) dplyr::mutate_if(group_by(d, g), is.numeric, ~ .x + 1),
    function(d) dplyr::select_if(d, is.character),
    function(d) dplyr::select_if(d, function(v) is.numeric(v) && !anyNA(v)),
    function(d) dplyr::summarise_if(group_by(d, g), is.numeric, ~ sum(.x, na.rm = TRUE)),
    function(d) dplyr::filter_if(d, is.double, dplyr::all_vars(!is.na(.))),
    function(d) dplyr::transmute_if(d, ~ is.numeric(.x) && mean(.x, na.rm = TRUE) > 5, ~ .x / 2),
    function(d) dplyr::mutate_if(filter(d, x > 100), is.numeric, ~ .x * 2)
  )
  for (p in pipes) {
    expect_same_as_dplyr(df, p)
    expect_same_as_dplyr_lazy(df, p)
  }
})

test_that("tbl_ptype() outside dplyr's colwise helper returns the table unchanged", {
  skip_if_no_gpu()
  gdf <- tbl_gpu(p137_df())
  expect_identical(dplyr::tbl_ptype(gdf), gdf)
  # a function of the user's own that happens to share the helper's name
  tbl_if_vars <- function(.tbl, .p, .env) dplyr::tbl_ptype(.tbl)
  expect_identical(tbl_if_vars(gdf, is.numeric, globalenv()), gdf)
  lazy <- tbl_gpu(p137_df(), lazy = TRUE)
  expect_identical(dplyr::tbl_ptype(lazy), lazy)
})

test_that("mutate(), transmute() and group_by() errors keep dplyr's class and message", {
  skip_if_no_gpu()
  df <- p137_df()
  for (lazy in c(FALSE, TRUE)) {
    gdf <- tbl_gpu(df, lazy = lazy)
    for (verb in list(dplyr::mutate, dplyr::transmute)) {
      want <- tryCatch(verb(df, w = stop("boom")), error = identity)
      got <- tryCatch(collect(verb(gdf, w = stop("boom"))), error = identity)
      expect_s3_class(got, "dplyr:::mutate_error")
      expect_identical(class(got), class(want))
      expect_identical(conditionMessage(got), conditionMessage(want))
    }
    want <- tryCatch(group_by(df, w = stop("boom")), error = identity)
    got <- tryCatch(collect(group_by(gdf, w = stop("boom"))), error = identity)
    expect_identical(class(got), class(want))
    expect_identical(conditionMessage(got), conditionMessage(want))
  }
})

test_that("joins, including the ones dplyr runs for cuplyr, match dplyr", {
  skip_if_no_gpu()
  x <- data.frame(k = c(1L, 2L, 3L, NA), a = c("p", "q", "r", "s"), a.x = 1:4)
  y <- data.frame(k = c(1L, 3L, 3L, NA), a = c("P", "R", "R2", "S"))
  ys <- tbl_gpu(y)
  pipes <- list(
    function(d) inner_join(d, y, by = "k", copy = TRUE),
    function(d) left_join(d, y, by = "k", copy = TRUE),
    function(d) semi_join(d, y, by = "k", copy = TRUE),
    function(d) anti_join(d, y, by = "k", copy = TRUE),
    # `a.x` already exists, so the default suffix would clash: dplyr runs it
    function(d) left_join(d, y, by = "k", copy = TRUE, suffix = c(".x", ".y")),
    function(d) full_join(d, y, by = "k", copy = TRUE, na_matches = "never")
  )
  for (p in pipes) {
    expect_same_as_dplyr(x, p, arrange_by = c("k", "a.x"))
    expect_same_as_dplyr_lazy(x, p, arrange_by = c("k", "a.x"))
  }
  expect_equal(
    tibble::as_tibble(collect(inner_join(tbl_gpu(x), ys, by = "k"))) |> dplyr::arrange(k, a.x),
    tibble::as_tibble(inner_join(x, y, by = "k")) |> dplyr::arrange(k, a.x)
  )
})

# dplyr's bind_rows() reaches cuplyr's bind through vctrs; with named inputs
# the chain runs dplyr's internal dataframe_ish() through map_lgl()/vapply, so
# the frame's call is `FUN(...)` rather than `dataframe_ish(...)`.
test_that("named inputs to dplyr::bind_rows() and map_dfr() still go to cuplyr's bind", {
  skip_if_no_gpu()
  g1 <- tbl_gpu(data.frame(x = 1:3))
  # a tbl_gpu can't be packed into a data frame column, as dplyr would do
  expect_error(dplyr::bind_rows(a = g1, b = 1), class = "cuplyr_error_bind_unsupported")
  expect_error(dplyr::bind_rows(list(a = g1, b = 1:3)), class = "cuplyr_error_bind_unsupported")
  skip_if_not_installed("purrr")
  expect_error(
    purrr::map_dfr(list(a = 1, b = 2), function(i) if (i == 1) g1 else 7),
    class = "cuplyr_error_bind_unsupported"
  )
})

test_that("named dplyr::bind_rows() and map_dfr() compute each lazy input once", {
  skip_if_no_gpu()
  mk <- function(cut) dplyr::filter(tbl_gpu(data.frame(x = 1:10), lazy = TRUE), x > cut)
  lz1 <- mk(2L)
  lz2 <- mk(5L)
  # compute() runs the optimizer once per lazy pipeline (test-bind-computes.R)
  n <- 0L
  orig <- optimize_ast
  local_mocked_bindings(optimize_ast = function(...) {
    n <<- n + 1L
    orig(...)
  })
  want <- c(3:10, 6:10)
  n <- 0L
  out <- dplyr::bind_rows(a = lz1, b = lz2, .id = "id")
  expect_identical(n, 2L)
  expect_identical(collect(out)$x, want)
  expect_identical(collect(out)$id, rep(c("a", "b"), c(8L, 5L)))
  n <- 0L
  out <- dplyr::bind_rows(list(a = lz1, b = lz2), .id = "id")
  expect_identical(n, 2L)
  expect_identical(collect(out)$x, want)
  skip_if_not_installed("purrr")
  n <- 0L
  out <- purrr::map_dfr(list(a = lz1, b = lz2), identity, .id = "id")
  expect_identical(n, 2L)
  expect_identical(collect(out)$x, want)
})

test_that("only dplyr's own top_n_rank() is rewritten, not another dplyr function bound to that name", {
  skip_if_no_gpu()
  df <- p137_df()
  top_n_rank <- dplyr::cume_dist
  want <- tryCatch(filter(df, top_n_rank(2, x)), error = identity)
  expect_s3_class(want, "error")
  for (lazy in c(FALSE, TRUE)) {
    got <- tryCatch(collect(filter(tbl_gpu(df, lazy = lazy), top_n_rank(2, x))), error = identity)
    expect_s3_class(got, "error")
    expect_identical(conditionMessage(got), conditionMessage(want))
  }
})

test_that("with_groups(), dplyr's other caller of tbl_ptype(), matches dplyr", {
  skip_if_no_gpu()
  df <- p137_df()
  p <- function(d) dplyr::with_groups(d, g, dplyr::mutate, m = mean(z, na.rm = TRUE))
  expect_same_as_dplyr(df, p)
  expect_same_as_dplyr_lazy(df, p)
  p <- function(d) dplyr::with_groups(dplyr::group_by(d, g), NULL, dplyr::summarise, n = dplyr::n())
  expect_same_as_dplyr(df, p)
  expect_same_as_dplyr_lazy(df, p)
})
