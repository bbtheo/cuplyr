# The documentation pass of #307: the help pages, the pkgdown reference index,
# the package page and two vignettes say what the package does, and every
# example runs. The checks read the source tree (man/, _pkgdown.yml,
# vignettes/), so they skip where it isn't there (an installed package under
# R CMD check), through skip_if_no_source_tree() (helper-memory.R).

p307_root <- function() cuplyr_source_root()

p307_read <- function(...) {
  paste(readLines(file.path(p307_root(), ...), warn = FALSE, encoding = "UTF-8"),
        collapse = "\n")
}

# One entry per Rd file of man/ (named by the file): its name, aliases, keywords and whether it
# has \usage, \value and \examples sections.
p307_pages <- function() {
  files <- list.files(file.path(p307_root(), "man"), pattern = "[.]Rd$", full.names = TRUE)
  pages <- lapply(files, function(f) {
    rd <- tools::parse_Rd(f)
    tags <- vapply(rd, function(s) attr(s, "Rd_tag") %||% "", "")
    text_of <- function(tag) {
      vapply(rd[tags == tag], function(s) paste(unlist(s), collapse = ""), "")
    }
    list(
      file = basename(f),
      name = text_of("\\name"),
      aliases = text_of("\\alias"),
      keywords = trimws(text_of("\\keyword")),
      has_usage = any(tags == "\\usage"),
      has_value = any(tags == "\\value"),
      has_examples = any(tags == "\\examples"),
      docType = trimws(text_of("\\docType")),
      text = paste(readLines(f, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
    )
  })
  # keyed by file name: `dimnames<-.tbl_gpu` is in dimnames-set-.tbl_gpu.Rd
  stats::setNames(pages, sub("[.]Rd$", "", vapply(pages, `[[`, "", "file")))
}

p307_internal <- function(p) "internal" %in% p$keywords
p307_defunct <- function(p) grepl("(defunct)", p$text, fixed = TRUE)

# --- internal pages -----------------------------------------------------------------

test_that("only the re-exports page and the deprecated infer_schema() stay internal", {
  skip_if_no_source_tree()
  pages <- p307_pages()
  internal <- names(Filter(p307_internal, pages))
  expect_setequal(internal, c("reexports", "infer_schema"))
})

test_that("the helper pages of dplyr's extension generics are gone, the user pages are public", {
  skip_if_no_source_tree()
  pages <- p307_pages()
  gone <- c("dplyr_col_modify.tbl_gpu", "dplyr_reconstruct.tbl_gpu", "dplyr_row_slice.tbl_gpu",
            "group_by_drop_default.tbl_gpu", "tbl_ptype.tbl_gpu", "tbl_vars.tbl_gpu")
  expect_identical(intersect(gone, names(pages)), character())
  for (nm in c("rows-tbl_gpu", "fallback-verbs", "group-data")) {
    expect_true(nm %in% names(pages), info = nm)
    expect_false(p307_internal(pages[[nm]]), info = nm)
  }
})

test_that("dropping the internal pages leaves the methods registered", {
  skip_if_no_source_tree()
  ns <- readLines(file.path(p307_root(), "NAMESPACE"), warn = FALSE)
  for (m in c("S3method(dplyr::dplyr_col_modify,tbl_gpu)", "S3method(dplyr::dplyr_reconstruct,tbl_gpu)",
              "S3method(dplyr::dplyr_row_slice,tbl_gpu)", "S3method(dplyr::tbl_ptype,tbl_gpu)",
              "S3method(dplyr::tbl_vars,tbl_gpu)")) {
    hit <- grepl(m, ns, fixed = TRUE) | grepl(sub("dplyr::", "", m, fixed = TRUE), ns, fixed = TRUE)
    expect_true(any(hit), info = m)
  }
})

# --- what R CMD check --as-cran and CRAN's reviewers ask for ------------------------

test_that("every public page of a function says what it returns", {
  skip_if_no_source_tree()
  pages <- Filter(function(p) !p307_internal(p) && p$has_usage, p307_pages())
  missing <- names(Filter(function(p) !p$has_value, pages))
  expect_identical(missing, character())
})

test_that("the three pages made public say what they return", {
  skip_if_no_source_tree()
  pages <- p307_pages()
  for (nm in c("rows-tbl_gpu", "fallback-verbs", "group-data")) {
    expect_true(isTRUE(pages[[nm]]$has_value), info = nm)
  }
})

test_that("every cross-reference in man/ resolves", {
  skip_if_no_source_tree()
  bad <- tools:::.check_Rd_xrefs(dir = p307_root())
  expect_identical(length(unlist(bad)), 0L, info = paste(utils::capture.output(print(bad)), collapse = "\n"))
})

test_that("every public page documents all the arguments in its usage (the usage-section check)", {
  skip_if_no_source_tree()
  res <- tools::checkDocFiles(dir = p307_root())
  expect_identical(length(res), 0L, info = paste(utils::capture.output(print(res)), collapse = "\n"))
})

# --- examples -----------------------------------------------------------------------

# The pages that need no example besides the defunct functions (they only
# raise an error) and the package page: none.
p307_no_example <- character()

test_that("every public page that documents a function has an example", {
  skip_if_no_source_tree()
  pages <- Filter(function(p) !p307_internal(p) && p$has_usage && !p307_defunct(p) &&
                    !identical(p$docType, "package"), p307_pages())
  missing <- setdiff(names(Filter(function(p) !p$has_examples, pages)), p307_no_example)
  expect_identical(missing, character())
})

test_that("the pages the issue lists first have examples: explain() and the joins", {
  skip_if_no_source_tree()
  pages <- p307_pages()
  for (nm in c("roll", "explain.tbl_gpu", "mutating-joins", "semi-anti-joins", "cross_join.tbl_gpu",
               "set-ops")) {
    expect_true(isTRUE(pages[[nm]]$has_examples), info = nm)
  }
})

test_that("the new examples run only with a GPU, through @examplesIf has_gpu()", {
  skip_if_no_source_tree()
  pages <- p307_pages()
  new <- c("collapse.tbl_gpu", "cross_join.tbl_gpu", "dimnames-set-.tbl_gpu", "dimnames.tbl_gpu",
           "explain.tbl_gpu", "filter_out.tbl_gpu", "group_split.tbl_gpu", "group_trim.tbl_gpu",
           "has_pending_ops", "head.tbl_gpu", "mutating-joins", "names-set-.tbl_gpu", "names.tbl_gpu",
           "na.omit.tbl_gpu", "print.tbl_gpu", "reframe.tbl_gpu", "rowwise.tbl_gpu",
           "same_src.tbl_gpu", "sample_n.tbl_gpu", "semi-anti-joins", "set-ops", "slice_head.tbl_gpu",
           "slice_max.tbl_gpu", "slice_min.tbl_gpu", "slice_sample.tbl_gpu", "slice_tail.tbl_gpu",
           "slice.tbl_gpu", "sub-.tbl_gpu", "summary.tbl_gpu", "tail.tbl_gpu", "tbl_gpu-coerce",
           "tbl_sum.tbl_gpu", "unique.tbl_gpu", "roll", "tbl_gpu-rbind")
  for (nm in new) {
    expect_true(nm %in% names(pages), info = nm)
    expect_match(pages[[nm]]$text, "\\dontshow{if (has_gpu())", fixed = TRUE, info = nm)
  }
})

test_that("every help-page example runs on the GPU and writes only to tempfile()", {
  skip_if_no_gpu()
  skip_if_no_source_tree()
  root <- p307_root()
  res <- gpu_child_r(
    function(root) {
      # Only the NAMESPACE exports are visible, as under R CMD check, example()
      # and pkgdown: dplyr's imports (collect(), filter()) are not, so an
      # example has to attach dplyr itself.
      suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE,
                                         export_all = FALSE, helpers = FALSE,
                                         attach_testthat = FALSE))
      rds <- list.files(file.path(root, "man"), pattern = "[.]Rd$", full.names = TRUE)
      attached <- search()
      clean_start <- !"package:dplyr" %in% attached && !exists("collect", mode = "function")
      failed <- character()
      warned <- character()
      wrote <- character()
      n <- 0L
      for (rd in rds) {
        ex <- tempfile(fileext = ".R")
        tools::Rd2ex(rd, ex, commentDontrun = TRUE, commentDonttest = FALSE)
        if (!file.exists(ex)) next
        n <- n + 1L
        wd <- tempfile("p307-wd-")
        dir.create(wd)
        old <- setwd(wd)
        env <- new.env(parent = globalenv())
        out <- tryCatch({
          utils::capture.output(suppressMessages(withCallingHandlers(
            source(ex, local = env, echo = FALSE),
            warning = function(w) {
              warned <<- c(warned, paste0(basename(rd), ": ", conditionMessage(w)))
              invokeRestart("muffleWarning")
            }
          )))
          "ok"
        }, error = function(e) conditionMessage(e))
        setwd(old)
        # each example attaches what it uses (library(dplyr)), as under R CMD check
        for (pkg in rev(setdiff(search(), attached))) {
          if (startsWith(pkg, "package:")) detach(pkg, character.only = TRUE)
        }
        if (!identical(out, "ok")) failed <- c(failed, paste0(basename(rd), ": ", out))
        left <- list.files(wd, all.files = TRUE, no.. = TRUE, recursive = TRUE)
        if (length(left) > 0L) wrote <- c(wrote, paste0(basename(rd), ": ", paste(left, collapse = ", ")))
      }
      list(n = n, failed = failed, warned = warned, wrote = wrote, has_gpu = has_gpu(), clean_start = clean_start)
    },
    args = list(root = root),
    timeout = 900
  )
  expect_true(res$has_gpu)
  expect_true(res$clean_start)
  expect_gte(res$n, 70L)
  expect_identical(res$failed, character())
  # an example that warns would show the warning to a reader of the page
  expect_identical(res$warned, character())
  expect_identical(res$wrote, character())
})

# --- the package page ---------------------------------------------------------------

test_that("?cuplyr is the package page, and it lists the entry points", {
  skip_if_no_source_tree()
  pages <- p307_pages()
  pkg <- Filter(function(p) identical(p$docType, "package"), pages)
  expect_length(pkg, 1L)
  pkg <- pkg[[1L]]
  expect_true(all(c("cuplyr", "cuplyr-package") %in% pkg$aliases))
  for (topic in c("tbl_gpu", "collect.tbl_gpu", "compute.tbl_gpu", "show_query.tbl_gpu",
                  "explain.tbl_gpu", "gpu_memory_state", "has_gpu")) {
    expect_match(pkg$text, paste0("\\link{", topic, "}"), fixed = TRUE, info = topic)
  }
  # it explains the naming: ?filter opens dplyr's page, ?filter.tbl_gpu cuplyr's
  expect_match(pkg$text, "filter.tbl_gpu", fixed = TRUE)
  expect_match(pkg$text, "\\.tbl_gpu")
  # vignettes it points to
  expect_match(pkg$text, "getting-started", fixed = TRUE)
})

# --- the pkgdown reference index ---------------------------------------------------

p307_reference <- function() {
  skip_if_not_installed("yaml")
  cfg <- yaml::read_yaml(file.path(p307_root(), "_pkgdown.yml"))
  cfg$reference
}

test_that("_pkgdown.yml has a sectioned reference index with a Deprecated section", {
  skip_if_no_source_tree()
  ref <- p307_reference()
  expect_true(is.list(ref) && length(ref) >= 5L)
  titles <- vapply(ref, function(s) s$title %||% "", "")
  expect_true(all(nzchar(titles)))
  expect_true(any(grepl("Deprecated", titles, fixed = TRUE)))
  dep <- unlist(ref[[which(grepl("Deprecated", titles, fixed = TRUE))[1L]]]$contents)
  expect_true(all(c("install_cuplyr", "detect_environment", "diagnose_loader") %in% dep))
})

test_that("every public topic is in exactly one section of the reference index, by name", {
  skip_if_no_source_tree()
  ref <- p307_reference()
  pages <- Filter(Negate(p307_internal), p307_pages())
  entries <- unlist(lapply(ref, function(s) unlist(s$contents)))
  # plain topic names, no selectors such as starts_with()
  expect_identical(entries[grepl("(", entries, fixed = TRUE)], character())
  # every entry names a public page (by its name or an alias)
  owner <- vapply(entries, function(e) {
    hit <- names(Filter(function(p) e %in% c(p$name, p$aliases), pages))
    if (length(hit) == 1L) hit else NA_character_
  }, "")
  expect_identical(entries[is.na(owner)], character())
  counts <- table(factor(owner, levels = names(pages)))
  expect_identical(names(counts)[counts != 1L], character())
})

test_that("the reference index names no topic of the removed bind_rows()/bind_cols() exports", {
  skip_if_no_source_tree()
  entries <- unlist(lapply(p307_reference(), function(s) unlist(s$contents)))
  expect_identical(intersect(entries, c("bind_rows", "bind_cols")), character())
})

test_that("pkgdown accepts the configuration without building the site", {
  skip_if_no_source_tree()
  skip_if_not_installed("pkgdown")
  expect_no_error(suppressMessages(pkgdown::check_pkgdown(p307_root())))
})

# --- ?select.tbl_gpu ----------------------------------------------------------------

test_that("?select.tbl_gpu says select(), rename() and relocate() share the input's columns", {
  skip_if_no_source_tree()
  pages <- p307_pages()
  sel <- pages[["select.tbl_gpu"]]$text
  expect_false(grepl("copying column data", sel, fixed = TRUE))
  expect_match(sel, "share", fixed = TRUE)
  for (nm in c("rename.tbl_gpu", "relocate.tbl_gpu")) {
    expect_match(pages[[nm]]$text, "share", fixed = TRUE, info = nm)
  }
})

# --- the vignettes ------------------------------------------------------------------

p307_vignette_files <- function(stem) {
  file.path("vignettes", paste0(stem, c(".Rmd.orig", ".Rmd")))
}

test_that("vignette('getting-started') lists factor as DICTIONARY32 and has an integer64 row", {
  skip_if_no_source_tree()
  for (f in p307_vignette_files("getting-started")) {
    lines <- strsplit(p307_read(f), "\n", fixed = TRUE)[[1L]]
    factor_row <- grep("^\\| `factor` \\|", lines, value = TRUE)
    expect_length(factor_row, 1L)
    expect_match(factor_row, "| DICTIONARY32 |", fixed = TRUE, info = f)
    int64_row <- grep("^\\| `integer64` \\|", lines, value = TRUE)
    expect_length(int64_row, 1L)
    expect_match(int64_row, "| INT64 |", fixed = TRUE, info = f)
    expect_match(int64_row, "bit64::integer64", fixed = TRUE, info = f)
  }
})

test_that("vignette('memory') says the resource is picked at the first GPU call, and what the reservation means for sharing", {
  skip_if_no_source_tree()
  for (f in p307_vignette_files("memory")) {
    txt <- p307_read(f)
    expect_false(grepl("When it loads, cuplyr installs", txt, fixed = TRUE), info = f)
    lines <- strsplit(txt, "\n", fixed = TRUE)[[1L]]
    async_row <- grep("^\\| `\"async\"` \\(default\\) \\|", lines, value = TRUE)
    expect_length(async_row, 1L)
    cells <- trimws(strsplit(async_row, "|", fixed = TRUE)[[1L]])
    sharing <- cells[length(cells)]
    expect_false(identical(sharing, "Good, `gpu_gc()` hands back what you dropped"), info = f)
    expect_match(sharing, "library(cuplyr)", fixed = TRUE, info = f)
    expect_match(sharing, "gpu_gc()", fixed = TRUE, info = f)
    expect_match(sharing, "1 GiB", fixed = TRUE, info = f)
  }
})
