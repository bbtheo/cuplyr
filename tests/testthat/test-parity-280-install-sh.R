# #280: install.sh no longer installs anything. Whatever its arguments, and
# also when it is piped into bash (`curl ... | bash`), it prints a notice on
# stderr that names install.packages("cuplyr") and cuplyr_install(), and exits
# with status 1. It runs no command that installs or changes the machine: the
# tests put recording fakes of those commands first on the PATH and check that
# none was called and that the working directory is left empty.
#
# install.sh is not in the built package, so these tests run only in a
# checkout. No GPU.

p280s_skip <- function() {
  skip_on_os("windows")
  skip_if_no_source_tree()
  skip_if_not(file.exists(file.path(cuplyr_source_root(), "install.sh")), "install.sh not available")
  skip_if(Sys.which("bash") == "", "bash not available")
}

p280s_script <- function() file.path(cuplyr_source_root(), "install.sh")

# The steps of the old script that install or change the machine, found in its
# code lines (comments left out).
p280s_install_steps <- function() {
  lines <- readLines(p280s_script(), warn = FALSE)
  code <- lines[!grepl("^\\s*#", lines)]
  pats <- c("ldconfig", "/etc/", "ld.so.conf", "CMD INSTALL", "git clone", "ln -s", "LD_LIBRARY_PATH",
            "./configure", "R_BIN", "mamba install", "conda create", "pixi run")
  pats[vapply(pats, function(p) any(grepl(p, code, fixed = TRUE)), logical(1))]
}

# A directory of fake commands that append their name and arguments to `log`.
p280s_fake_bin <- function(log, env = parent.frame()) {
  bin <- withr::local_tempdir("p280s-bin-", .local_envir = env)
  cmds <- c("git", "mamba", "micromamba", "conda", "pixi", "R", "Rscript", "make", "ldconfig",
            "sudo", "curl", "wget", "ln", "mv", "cp", "rm", "tee", "pip", "apt-get", "dnf")
  for (cmd in cmds) {
    path <- file.path(bin, cmd)
    writeLines(c("#!/bin/sh", sprintf("echo \"%s $*\" >> '%s'", cmd, log)), path)
    Sys.chmod(path, "0755")
  }
  bin
}

# Runs install.sh with `args` in an empty scratch directory, by path or piped
# on bash's stdin. Returns the status, stdout, stderr, the commands the fakes
# recorded and what the scratch directory holds afterwards.
p280s_run <- function(args = character(), piped = FALSE) {
  # never run a script that still has install steps, even against fakes
  steps <- p280s_install_steps()
  if (length(steps) > 0L) {
    return(list(status = NA_integer_, stdout = NA_character_, stderr = "", calls = NA_character_,
                left = NA_character_, refused = paste("install.sh still runs", paste(steps, collapse = ", "))))
  }
  dir <- withr::local_tempdir("p280s-cwd-")
  log <- withr::local_tempfile(fileext = ".log")
  out <- withr::local_tempfile(fileext = ".out")
  err <- withr::local_tempfile(fileext = ".err")
  bin <- p280s_fake_bin(log)
  env <- c(paste0("PATH=", bin, ":", Sys.getenv("PATH")), "HOME=", "CONDA_PREFIX=", "CUPLYR_ENV=colab")
  # the script's path is found from the test directory, so before with_dir()
  script <- p280s_script()
  cmd <- if (piped) c("bash", "-s", "--", args) else c("bash", script, args)
  stdin <- if (piped) script else ""
  status <- withr::with_dir(dir, suppressWarnings(system2(
    "env", shQuote(c(env, cmd)), stdout = out, stderr = err, stdin = stdin
  )))
  read <- function(f) if (file.exists(f)) readLines(f, warn = FALSE) else character()
  list(
    status = as.integer(status),
    stdout = read(out),
    stderr = paste(read(err), collapse = "\n"),
    calls = read(log),
    left = list.files(dir, all.files = TRUE, no.. = TRUE, recursive = TRUE)
  )
}

p280s_expect_notice_only <- function(res, label) {
  if (!is.null(res$refused)) {
    fail(paste(label, "not run:", res$refused))
    return(invisible())
  }
  expect_identical(res$status, 1L, label = paste(label, "exit status"))
  expect_identical(res$stdout, character(), label = paste(label, "stdout"))
  expect_identical(res$calls, character(), label = paste(label, "commands run"))
  expect_identical(res$left, character(), label = paste(label, "files left in the working directory"))
  err <- gsub("\\s+", " ", res$stderr)
  for (n in c("install.packages(\"cuplyr\")", "cuplyr_install()", "cuplyr_install(source = TRUE")) {
    expect_true(grepl(n, err, fixed = TRUE), label = paste(label, "notice names", n))
  }
  expect_false(grepl("0.4.0", err, fixed = TRUE), label = paste(label, "notice no longer names 0.4.0"))
}

test_that("install.sh only prints the notice and exits with status 1", {
  p280s_skip()
  p280s_expect_notice_only(p280s_run(), "install.sh")
})

test_that("install.sh does the same with any arguments, --dry-run and --help included", {
  p280s_skip()
  for (args in list("--dry-run", c("--method=system", "--dry-run"), c("--method=conda", "--verbose"),
                    "--method=pixi", "--help", "--no-such-option")) {
    p280s_expect_notice_only(p280s_run(args), paste("install.sh", paste(args, collapse = " ")))
  }
})

test_that("install.sh piped into bash, as `curl ... | bash` runs it, does the same", {
  p280s_skip()
  p280s_expect_notice_only(p280s_run(piped = TRUE), "piped install.sh")
  p280s_expect_notice_only(p280s_run("--method=system", piped = TRUE), "piped install.sh --method=system")
})

test_that("install.sh has no install, loader or system-file step left", {
  p280s_skip()
  expect_identical(p280s_install_steps(), character())
})
