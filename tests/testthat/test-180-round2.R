# #180, round 2: a file that can't be opened, the no-driver refusal after the
# binding loaded (and the libcudf pin that comes before it), what diagnostics()
# says of `binding_source`, and the redaction of user names and a symlinked HOME.
# No GPU needed for the first, second and fourth groups.

test_that("an ELF file that can't be opened is one error naming the file, and no warning", {
  f <- withr::local_tempfile(fileext = ".so")
  writeLines("x", f)
  Sys.chmod(f, "000")
  skip_if(file.access(f, 4L) == 0L, "a mode-000 file is readable here (running as root)")

  err <- NULL
  expect_no_warning(err <- tryCatch(cuplyr_elf_dynamic(f), error = function(e) e))
  expect_s3_class(err, "error")
  expect_match(conditionMessage(err), f, fixed = TRUE)
  expect_match(conditionMessage(err), "Permission denied", fixed = TRUE)
  # the libcudf lookup treats it as "unknown", silently
  expect_no_warning(expect_null(cuplyr_binding_libcudf_file(f)))
  # a file that isn't there is still the old error
  expect_error(cuplyr_elf_dynamic(file.path(dirname(f), "absent.so")), "no such file", fixed = TRUE)
})

# cuplyr_check_loaded() for a "loaded" DLL whose routines are mocked: the first
# routine called is the version report, the second the driver's CUDA version.
p180r_check <- function(driver, proc = NA_character_, built_cudf = "26.10.2", env = parent.frame()) {
  old <- list(failure = .cuplyr_binding$failure, error = .cuplyr_binding$error)
  withr::defer({
    .cuplyr_binding$failure <- old$failure
    .cuplyr_binding$error <- old$error
  }, envir = env)
  calls <- 0L
  local_mocked_bindings(
    cuplyr_binding_differences = function(...) character(),
    cuplyr_nvidia_driver_version = function(...) proc,
    cuplyr_call_routine = function(routine) {
      calls <<- calls + 1L
      if (calls == 1L) {
        c(r = as.character(getRversion()), cuda_runtime = "13.3", libcudf = built_cudf, rmm = "26.10.0")
      } else {
        driver
      }
    },
    .env = env
  )
  res <- list(source = "managed", runtime = "/runtime", problem = NULL,
              lock = list(min_driver = "580.65.06", cuda = "13.3", rapids = "26.10.2"))
  tryCatch(cuplyr_check_loaded(getLoadedDLLs()[["stats"]], res, "/bindings/cuplyr.so"),
           error = function(e) e)
}

test_that("a driver that reports no CUDA version: no driver found, with the container hint", {
  err <- p180r_check(driver = 0L, proc = NA_character_)
  expect_s3_class(err, "cuplyr_error_backend_no_driver")
  msg <- conditionMessage(err)
  expect_match(msg, "no working NVIDIA driver", fixed = TRUE)
  expect_match(msg, "Install the NVIDIA driver (580.65.06 or newer, for CUDA 13.3)", fixed = TRUE)
  expect_match(msg, "--gpus all", fixed = TRUE)
  expect_match(msg, "restart R", fixed = TRUE)
  # libcuda.so.1 may be absent: it is not said to "report" anything
  expect_no_match(msg, "reports", fixed = TRUE)
})

test_that("a driver the kernel module has but the CUDA runtime can't use is said to be installed", {
  err <- p180r_check(driver = 0L, proc = "580.65.06")
  expect_s3_class(err, "cuplyr_error_backend_no_driver")
  msg <- conditionMessage(err)
  expect_match(msg, "an NVIDIA driver (580.65.06) is installed, but cuplyr cannot use it", fixed = TRUE)
  expect_match(msg, "nvidia-smi", fixed = TRUE)
  expect_match(msg, "--gpus all", fixed = TRUE)
  expect_match(msg, "restart R", fixed = TRUE)
})

test_that("the libcudf pin is checked before the driver", {
  err <- p180r_check(driver = 0L, built_cudf = "26.8.0")
  expect_s3_class(err, "cuplyr_error_backend_corrupt")
  expect_match(conditionMessage(err), "26.8", fixed = TRUE)
  expect_match(conditionMessage(err), "cuplyr_runtime_audit()", fixed = TRUE)
  # the same binding with the right libcudf and a working driver is accepted
  ok <- p180r_check(driver = 13030L)
  expect_false(inherits(ok, "error"))
})

test_that("diagnostics()$binding_source is the binding in use, else the one the next load would use, else NA", {
  skip_if_no_gpu()
  state <- function(source) {
    function(load = FALSE) {
      list(loaded = FALSE, source = source, path = NA_character_, problem = NA_character_,
           class = NA_character_)
    }
  }
  run <- function() {
    out <- NULL
    utils::capture.output(suppressWarnings(out <- diagnostics(redact = FALSE)))
    out
  }
  local_mocked_bindings(cuplyr_backend_state = state("managed"))
  expect_identical(run()$binding_source, "managed")
  local_mocked_bindings(cuplyr_backend_state = state(NA_character_))
  expect_true(is.na(run()$binding_source))
  # the roxygen source exists only in a source checkout (not under R CMD check)
  src <- test_path("..", "..", "R", "diagnostics.R")
  skip_if_not(file.exists(src), "package source not available")
  doc <- paste(readLines(src), collapse = "\n")
  expect_match(doc, "the one the next load would use", fixed = TRUE)
})

test_that("a short user name is redacted only as a path segment", {
  red <- cuplyr_redactor(home = "/home/zed", user = "a")
  expect_identical(red("/home/a/.cache/cuplyr"), "/home/<user>/.cache/cuplyr")
  expect_identical(red("cannot open '/srv/a'"), "cannot open '/srv/<user>'")
  expect_identical(red("/srv/a"), "/srv/<user>")
  # nothing that is not a path
  for (x in c("26.10.2", "NVIDIA GeForce RTX 5070", "cuplyr.pool_initial", "a GPU was found",
              "driver 580.65.06 (CUDA 13.3)", "a_b", "/srv/abc/data", "/srv/data/abc")) {
    expect_identical(red(x), x)
  }
  expect_identical(red(NA_character_), NA_character_)
  expect_identical(red(12L), 12L)

  # a name with regex characters is taken literally
  red <- cuplyr_redactor(home = "/home/zed", user = "j.o+e")
  expect_identical(red("/home/j.o+e/x /home/jxoe/x"), "/home/<user>/x /home/jxoe/x")
  # no user name, an empty one
  expect_identical(cuplyr_redactor(home = "/home/zed", user = "")("/home/zed/a"), "~/a")
  expect_identical(cuplyr_redactor(home = "/home/zed", user = NA_character_)("/home/zed/a"), "~/a")
})

test_that("HOME is redacted as given and as it resolves, longest first; HOME = / and empty are left alone", {
  base <- normalizePath(withr::local_tempdir("p180r-home-"))
  real <- file.path(base, "real", "me")
  dir.create(real, recursive = TRUE)
  link <- file.path(base, "link")
  skip_if(!file.symlink(real, link), "no symlinks here")

  red <- cuplyr_redactor(home = link, user = "")
  expect_identical(red(file.path(link, ".cache", "x")), "~/.cache/x")
  expect_identical(red(file.path(real, ".cache", "x")), "~/.cache/x")
  expect_identical(red(paste0("a ", real, " and ", link, "/y")), "a ~ and ~/y")
  # the longer one first: HOME inside the other must not leave a half-rewritten path
  nested <- cuplyr_redactor(home = file.path(base, "real"), user = "")
  expect_identical(nested(file.path(real, "x")), "~/me/x")

  expect_identical(cuplyr_redactor(home = "/", user = "")("/usr/lib"), "/usr/lib")
  expect_identical(cuplyr_redactor(home = "", user = "")("/usr/lib"), "/usr/lib")
})
