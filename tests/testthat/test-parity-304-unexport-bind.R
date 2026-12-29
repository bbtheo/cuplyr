# #304: cuplyr no longer exports bind_rows() / bind_cols(). dplyr's functions
# bind a tbl_gpu on the GPU (vec_proxy.tbl_gpu(), R/vctrs.R), and on plain data
# frames they are dplyr's alone. ?roll states the clash with RcppRoll.
#
# Under load_all() every namespace object is visible, so the exports are read
# from NAMESPACE, and the bare names in the tests must be dplyr's.

p304_root <- function() {
  root <- cuplyr_source_root()
  if (is.null(root)) testthat::skip("needs the package source tree")
  root
}

p304_read <- function(...) {
  paste(readLines(file.path(p304_root(), ...), warn = FALSE, encoding = "UTF-8"),
        collapse = "\n")
}

p304_d1 <- tibble::tibble(a = 1:3, g = c("x", "y", "x"), v = c(1.5, NA, 3))
p304_d2 <- tibble::tibble(a = 4:5, g = c("z", "x"), v = c(NA, 2.5))

test_that("NAMESPACE no longer exports bind_rows() or bind_cols()", {
  root <- p304_root()
  ns <- parseNamespaceFile(basename(root), dirname(root))
  expect_false("bind_rows" %in% ns$exports)
  expect_false("bind_cols" %in% ns$exports)
  # base rbind()/cbind() on a tbl_gpu still have their methods
  s3 <- paste(ns$S3methods[, 1], ns$S3methods[, 2])
  expect_true("rbind tbl_gpu" %in% s3)
  expect_true("cbind tbl_gpu" %in% s3)
})

test_that("the namespace has no bind_rows() or bind_cols() of its own", {
  ns <- asNamespace("cuplyr")
  expect_false(exists("bind_rows", envir = ns, inherits = FALSE))
  expect_false(exists("bind_cols", envir = ns, inherits = FALSE))
})

test_that("bare bind_rows() and bind_cols() in the tests are dplyr's", {
  expect_identical(bind_rows, dplyr::bind_rows)
  expect_identical(bind_cols, dplyr::bind_cols)
})

test_that("bind_cols() on plain data frames accepts every .name_repair dplyr accepts", {
  d1 <- data.frame(a = 1:2)
  d2 <- data.frame(a = 3:4)
  repairs <- list(
    "unique_quiet", "universal_quiet", make.unique,
    ~ paste0(.x, "_", seq_along(.x))
  )
  for (r in repairs) {
    expect_identical(
      bind_cols(d1, d2, .name_repair = r),
      dplyr::bind_cols(d1, d2, .name_repair = r)
    )
  }
  expect_identical(
    names(bind_cols(d1, d2, .name_repair = "unique_quiet")),
    c("a...1", "a...2")
  )
})

test_that("bind_rows() on plain data frames is dplyr's", {
  expect_identical(bind_rows(p304_d1, p304_d2, .id = "src"),
                   dplyr::bind_rows(p304_d1, p304_d2, .id = "src"))
  expect_identical(bind_rows(list(a = p304_d1, b = p304_d2), .id = "src"),
                   dplyr::bind_rows(list(a = p304_d1, b = p304_d2), .id = "src"))
  expect_identical(bind_rows(), dplyr::bind_rows())
})

test_that("dplyr::bind_rows() binds a tbl_gpu on the GPU, eager and lazy", {
  skip_if_no_gpu()
  expect_true(is_tbl_gpu(dplyr::bind_rows(tbl_gpu(p304_d1, lazy = FALSE), p304_d2)))
  expect_true(is_tbl_gpu(dplyr::bind_rows(p304_d2, tbl_gpu(p304_d1, lazy = TRUE))))

  pipes <- list(
    function(d) dplyr::bind_rows(d, p304_d2),
    function(d) dplyr::bind_rows(p304_d2, d),
    function(d) dplyr::bind_rows(a = d, b = p304_d2, .id = "src"),
    function(d) dplyr::bind_rows(list(d, NULL, p304_d2)),
    function(d) dplyr::bind_rows(dplyr::group_by(d, g), p304_d2),
    function(d) dplyr::bind_rows(dplyr::filter(d, a > 10), p304_d2)
  )
  for (i in seq_along(pipes)) {
    expect_same_as_dplyr(p304_d1, pipes[[i]], info = paste("rows", i))
    expect_same_as_dplyr_lazy(p304_d1, pipes[[i]], info = paste("rows", i))
  }
})

test_that("dplyr::bind_cols() binds a tbl_gpu on the GPU, eager and lazy", {
  skip_if_no_gpu()
  other <- tibble::tibble(b = c(TRUE, FALSE, NA), a = 7:9)
  expect_true(is_tbl_gpu(suppressMessages(
    dplyr::bind_cols(tbl_gpu(p304_d1, lazy = FALSE), other)
  )))

  pipes <- list(
    function(d) suppressMessages(dplyr::bind_cols(d, other)),
    function(d) dplyr::bind_cols(d, tibble::tibble(b = 1:3), .name_repair = "minimal"),
    function(d) dplyr::bind_cols(d, w = 3:1),
    function(d) suppressMessages(dplyr::bind_cols(d, other, .name_repair = "universal")),
    function(d) dplyr::bind_cols(dplyr::group_by(d, g), tibble::tibble(z = 1:3))
  )
  for (i in seq_along(pipes)) {
    expect_same_as_dplyr(p304_d1, pipes[[i]], info = paste("cols", i))
    expect_same_as_dplyr_lazy(p304_d1, pipes[[i]], info = paste("cols", i))
  }
  expect_error(
    dplyr::bind_cols(tbl_gpu(p304_d1, lazy = FALSE), other, .name_repair = "check_unique"),
    class = "vctrs_error_names_must_be_unique"
  )
})

test_that("a .name_repair a tbl_gpu can't take is still a classed error through dplyr", {
  skip_if_no_gpu()
  g1 <- tbl_gpu(p304_d1, lazy = FALSE)
  for (r in list("unique_quiet", make.unique)) {
    expect_error(dplyr::bind_cols(g1, p304_d1, .name_repair = r),
                 class = "cuplyr_error_bind_unsupported")
  }
})

test_that("rbind() and cbind() on a tbl_gpu still bind on the GPU", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g1 <- tbl_gpu(p304_d1, lazy = lazy)
    r <- rbind(g1, p304_d2)
    expect_true(is_tbl_gpu(r))
    expect_identical(tibble::as_tibble(collect(r)), dplyr::bind_rows(p304_d1, p304_d2))

    rg <- rbind(dplyr::group_by(g1, g), tbl_gpu(p304_d2, lazy = lazy))
    expect_identical(dplyr::group_vars(rg), "g")
    expect_identical(collect(rg), dplyr::bind_rows(dplyr::group_by(p304_d1, g), p304_d2))

    c1 <- NULL
    expect_message(c1 <- cbind(g1, p304_d1), "New names")
    expect_true(is_tbl_gpu(c1))
    expect_identical(tibble::as_tibble(collect(c1)),
                     suppressMessages(dplyr::bind_cols(p304_d1, p304_d1)))

    c2 <- cbind(g1, w = 3:1)
    expect_identical(tibble::as_tibble(collect(c2)), dplyr::bind_cols(p304_d1, w = 3:1))
  }
})

test_that("the vec_rbind() error points to dplyr's binders, not cuplyr's", {
  skip_if_no_gpu()
  g1 <- tbl_gpu(p304_d1, lazy = FALSE)
  err <- expect_error(vctrs::vec_rbind(g1, g1),
                      class = "cuplyr_error_vctrs_bind_unsupported")
  msg <- conditionMessage(err)
  expect_false(grepl("cuplyr::bind_", msg, fixed = TRUE))
  expect_match(msg, "dplyr::bind_rows()", fixed = TRUE)
})

test_that("no message, doc or vignette names cuplyr::bind_rows() / cuplyr::bind_cols()", {
  root <- p304_root()
  files <- c(
    list.files(file.path(root, "R"), pattern = "\\.R$", full.names = TRUE),
    list.files(file.path(root, "inst", "binding", "src"), pattern = "\\.(cpp|hpp|h)$",
               full.names = TRUE),
    list.files(file.path(root, "man"), pattern = "\\.Rd$", full.names = TRUE),
    list.files(file.path(root, "vignettes"), pattern = "\\.Rmd(\\.orig)?$", full.names = TRUE),
    file.path(root, c("README.md", "README.Rmd"))
  )
  files <- files[file.exists(files)]
  hits <- character()
  for (f in files) {
    txt <- readLines(f, warn = FALSE, encoding = "UTF-8")
    bad <- grep("cuplyr::bind_(rows|cols)", txt)
    if (length(bad)) hits <- c(hits, paste0(basename(f), ":", bad))
  }
  expect_identical(hits, character())
})

test_that("the vignettes no longer print bind_rows/bind_cols as masked by cuplyr", {
  root <- p304_root()
  for (f in list.files(file.path(root, "vignettes"), pattern = "\\.Rmd$", full.names = TRUE)) {
    txt <- paste(readLines(f, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
    expect_false(grepl("masked from 'package:cuplyr'", txt, fixed = TRUE), info = basename(f))
  }
})

test_that("?bind_rows and ?bind_cols are dplyr's; binding a tbl_gpu has its own page", {
  root <- p304_root()
  rds <- list.files(file.path(root, "man"), pattern = "\\.Rd$", full.names = TRUE)
  txt <- vapply(rds, function(f) paste(readLines(f, warn = FALSE, encoding = "UTF-8"),
                                       collapse = "\n"), character(1))
  expect_false(any(grepl("\\alias{bind_rows}", txt, fixed = TRUE)))
  expect_false(any(grepl("\\alias{bind_cols}", txt, fixed = TRUE)))
  page <- txt[grepl("\\alias{rbind.tbl_gpu}", txt, fixed = TRUE)]
  expect_length(page, 1L)
  # what a user needs to know about binding a tbl_gpu stays findable there
  expect_match(page, "dplyr::bind_rows()", fixed = TRUE)
  expect_match(page, "dplyr::bind_cols()", fixed = TRUE)
  expect_match(page, "list_rbind()", fixed = TRUE)
  expect_match(page, ".name_repair", fixed = TRUE)
  expect_match(page, "list column", fixed = TRUE)
  expect_match(page, "NA", fixed = TRUE)
})

test_that("?roll states the clash with RcppRoll", {
  rd <- p304_read("man", "roll.Rd")
  expect_match(rd, "RcppRoll", fixed = TRUE)
  expect_match(rd, "cuplyr::roll_mean()", fixed = TRUE)
  expect_match(rd, "center", fixed = TRUE)
})

test_that("NEWS has a breaking-change bullet for the unexported binders", {
  news <- readLines(file.path(p304_root(), "NEWS.md"), warn = FALSE, encoding = "UTF-8")
  heads <- grep("^# ", news)
  dev <- paste(news[(heads[[1]] + 1L):(heads[[2]] - 1L)], collapse = "\n")
  expect_match(dev, "(#304)", fixed = TRUE)
  expect_match(dev, "cuplyr::bind_rows()", fixed = TRUE)
  expect_match(dev, "dplyr::bind_rows()", fixed = TRUE)
  expect_match(dev, "[Bb]reaking")
})
