# #310, round 2: the libR.so explanation says what the failing binding is, so the
# way out it gives is one the loader follows.
#   1. a CUPLYR_BINDING (or the package's own binding) that fails on libR.so names
#      that source: cuplyr_install(source = TRUE) is not used while it is set;
#   2. a source build is not "the prebuilt binding", and its way out is the rebuild;
#   3. the original dlopen text is kept, by the loader and by the install's test-load.
# Nothing is installed: a load failure is a dlopen message handed to
# cuplyr_load_failure() or a mocked dyn.load() in a child process (helper-parity-180.R),
# an install a fake one (helper-parity-179.R).

m310m_dlopen_libr <- function(path = "/x/lib/cuplyr.so") {
  sprintf(paste0("unable to load shared object '%s':\n",
                 "  libR.so: cannot open shared object file: No such file or directory"), path)
}

# The platform error cuplyr_load_failure() raises for a libR.so dlopen failure of
# `res` (a load failure is sticky: the session's state is put back).
m310m_loader_error <- function(res, text = m310m_dlopen_libr(), env = parent.frame()) {
  saved <- list(error = .cuplyr_binding$error, failure = .cuplyr_binding$failure)
  withr::defer({
    .cuplyr_binding$error <- saved$error
    .cuplyr_binding$failure <- saved$failure
  }, envir = env)
  err <- tryCatch(cuplyr_load_failure(res, "/x/lib/cuplyr.so", text), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_backend_platform")
  conditionMessage(err)
}

# --- 1. a binding named by CUPLYR_BINDING, or the package's own ----------------------------

test_that("a CUPLYR_BINDING that fails on libR.so says to unset it, which the loader needs", {
  msg <- m310m_loader_error(list(source = "CUPLYR_BINDING"))

  expect_match(msg, "CUPLYR_BINDING", fixed = TRUE)
  expect_match(msg, "Unset CUPLYR_BINDING", fixed = TRUE)
  expect_match(msg, "cuplyr_install(source = TRUE", fixed = TRUE)
  expect_match(msg, "--enable-R-shlib", fixed = TRUE)
  expect_no_match(msg, "prebuilt", fixed = TRUE)
})

test_that("the loader names CUPLYR_BINDING when the file it loads fails on libR.so", {
  so <- p180_fake_binding()
  res <- p180_run(m = p180_managed(), env = c(CUPLYR_BINDING = so), mocks = list(
    cuplyr_dyn_load = function(path, ...) {
      stop(sprintf(paste0("unable to load shared object '%s':\n",
                          "  libR.so: cannot open shared object file: No such file or directory"),
                   path), call. = FALSE)
    }
  ))

  p180_expect_refused(res, "cuplyr_error_backend_platform",
                      "libR.so", "CUPLYR_BINDING", "Unset CUPLYR_BINDING", "--enable-R-shlib")
})

test_that("the binding that comes with the package is named, and a source build is said not to replace it", {
  msg <- m310m_loader_error(list(source = "package"))

  expect_match(msg, "installed cuplyr package", fixed = TRUE)
  expect_match(msg, "before a source build", fixed = TRUE)
  expect_match(msg, "--enable-R-shlib", fixed = TRUE)
  expect_no_match(msg, "prebuilt", fixed = TRUE)
  expect_no_match(msg, "CUPLYR_BINDING", fixed = TRUE)
})

# --- 2. a source build ----------------------------------------------------------------------

test_that("a source build that fails on libR.so is not called prebuilt, and its way out is the rebuild", {
  msg <- m310m_loader_error(list(source = "source", prefix = "/opt/rapids"))

  expect_match(msg, "source build", fixed = TRUE)
  expect_match(msg, "cuplyr_install(source = TRUE, reinstall = TRUE)", fixed = TRUE)
  expect_match(msg, "--enable-R-shlib", fixed = TRUE)
  expect_no_match(msg, "prebuilt", fixed = TRUE)
  expect_no_match(msg, "prefix = ...", fixed = TRUE)
})

test_that("the downloaded binding still is the prebuilt one, with the first build as the way out", {
  for (res in list(list(source = "managed", lock = list(min_driver = NA_character_, cuda = NA_character_),
                        runtime = "/x"),
                   list(source = NA_character_))) {
    msg <- m310m_loader_error(res)
    expect_match(msg, "the prebuilt binding links to libR.so", fixed = TRUE)
    expect_match(msg, "cuplyr_install(source = TRUE, prefix = ...)", fixed = TRUE)
    expect_no_match(msg, "reinstall = TRUE", fixed = TRUE)
  }
})

# --- 3. the original text is kept -----------------------------------------------------------

test_that("the loader's message keeps the dlopen text, for every source", {
  text <- paste0(m310m_dlopen_libr("/x/lib/cuplyr.so"), " (m310m marker)")
  for (res in list(list(source = "CUPLYR_BINDING"), list(source = "package"),
                   list(source = "source", prefix = "/opt/rapids"),
                   list(source = "managed", lock = list(min_driver = NA_character_, cuda = NA_character_),
                        runtime = "/x"))) {
    msg <- m310m_loader_error(res, text)
    expect_match(msg, text, fixed = TRUE, info = res$source)
  }
})

test_that("the install's test-load error keeps the child's message next to the explanation", {
  fx <- p179_start()
  marker <- paste0(m310m_dlopen_libr("/cache/bindings-v1/x/lib/cuplyr.so"), " (m310m marker)")
  local_mocked_bindings(
    cuplyr_r_shared_library = function(...) TRUE,
    cuplyr_child_load = function(libs, binding = NULL) {
      if (is.null(binding)) list(ok = TRUE, message = "", routines = NULL)
      else list(ok = FALSE, message = marker, routines = NULL)
    }
  )

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
  msg <- character()
  while (!is.null(err)) {
    msg <- c(msg, conditionMessage(err))
    err <- err$parent
  }
  msg <- paste(msg, collapse = "\n")

  # (the message is laid out as one bullet: its line breaks are gone)
  expect_match(msg, "/cache/bindings-v1/x/lib/cuplyr.so", fixed = TRUE)
  expect_match(msg, "No such file or directory (m310m marker)", fixed = TRUE)
  expect_match(msg, "--enable-R-shlib", fixed = TRUE)
  expect_match(msg, "cuplyr_install(source = TRUE", fixed = TRUE)
})
