# #76: a cuplyr option value the reader can't use is reported as an invalid
# option and the default is used; reading an option never fails.
#
# options(cuplyr.memory_pool = logical(0)) loads (it counts as unset, as since
# the options registry). Values that are not plain vectors (a function, a
# symbol, a call, a list holding a function) made the readers of
# cuplyr.memory_pool and cuplyr.memory_resource fail with an R error; at load
# that error switched the memory resource off ("no memory resource, using plain
# cudaMalloc (object of type 'closure' is not subsettable)").

p76_odd_values <- list(
  `a function` = function() 1,
  `a symbol` = quote(x),
  `a call` = quote(f(x)),
  `a list holding a function` = list(function() 1),
  `an environment` = new.env(),
  `a data frame` = data.frame(a = 1),
  `a length-2 vector` = c(TRUE, FALSE)
)

p76_forget_warned <- function() {
  rm(list = ls(cuplyr_opt_state, all.names = TRUE), envir = cuplyr_opt_state)
}

# Set options from the list `opts` until `envir` exits. options() is given the
# list itself: withr's do.call() would evaluate a symbol or call value.
p76_local_options <- function(opts, envir = parent.frame()) {
  old <- options(opts)
  withr::defer(options(old), envir = envir)
  invisible(old)
}

# cuplyr_opt(name) with the option set to `value`: list(value, error, warnings),
# warnings as a list of conditions.
p76_read <- function(name, value) {
  p76_forget_warned()
  p76_local_options(structure(list(value), names = paste0("cuplyr.", name)))
  warnings <- list()
  out <- tryCatch(
    withCallingHandlers(
      list(value = cuplyr_opt(name), error = NULL),
      warning = function(w) {
        warnings[[length(warnings) + 1L]] <<- w
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) list(value = NULL, error = e)
  )
  p76_forget_warned()
  out$warnings <- warnings
  out
}

test_that("reading any cuplyr option never fails and warns only as an invalid option", {
  withr::local_envvar(CUPLYR_DISABLE_GPU = NA)
  for (name in names(cuplyr_option_registry)) {
    for (what in names(p76_odd_values)) {
      label <- sprintf("cuplyr.%s set to %s", name, what)
      r <- p76_read(name, p76_odd_values[[what]])
      expect_null(r$error, label = label)
      classes <- vapply(r$warnings, function(w) class(w)[[1L]], "")
      expect_true(all(classes == "cuplyr_warning_invalid_option"),
                  label = paste(label, "warns only cuplyr_warning_invalid_option"),
                  info = paste(classes, collapse = ", "))
    }
  }
})

test_that("a function, symbol, call or list of one in a load-time option is invalid and means the default", {
  for (name in c("memory_pool", "memory_resource", "pool_initial", "release_threshold")) {
    default <- cuplyr_option_registry[[name]]$default
    for (what in c("a function", "a symbol", "a call", "a list holding a function")) {
      label <- sprintf("cuplyr.%s set to %s", name, what)
      r <- p76_read(name, p76_odd_values[[what]])
      expect_null(r$error, label = label)
      expect_identical(r$value, default, label = label)
      expect_length(r$warnings, 1L)
      if (length(r$warnings) == 1L) {
        w <- r$warnings[[1L]]
        expect_s3_class(w, "cuplyr_warning_invalid_option")
        expect_identical(w$option, paste0("cuplyr.", name), label = label)
      }
    }
  }
})

test_that("memory_resource_config() reads odd load-time options without failing", {
  withr::local_options(cuplyr.memory_resource = NULL, cuplyr.memory_pool = NULL,
                       cuplyr.pool_initial = NULL, cuplyr.release_threshold = NULL)
  withr::local_envvar(CUPLYR_MEMORY_RESOURCE = NA, CUPLYR_MEMORY_POOL = NA,
                      CUPLYR_POOL_INITIAL = NA, CUPLYR_RELEASE_THRESHOLD = NA)
  for (opt in list(list(cuplyr.memory_pool = function() 1),
                   list(cuplyr.memory_pool = quote(x)),
                   list(cuplyr.memory_resource = function() 1),
                   list(cuplyr.memory_resource = quote(x)))) {
    p76_forget_warned()
    local({
      p76_local_options(opt)
      cfg <- NULL
      expect_warning(cfg <- memory_resource_config(), class = "cuplyr_warning_invalid_option")
      expect_true(cfg$enabled, label = names(opt))
      expect_identical(cfg$kind, "async", label = names(opt))
      expect_false(cfg$explicit, label = names(opt))
    })
  }
  p76_forget_warned()
})

# Load this worktree in a fresh R process with `opts` set; report the load's
# warnings (class and message) and the memory resource in use.
p76_child_load <- function(opts) {
  gpu_child_r(
    function(root, load, opts) {
      options(opts)
      w <- list()
      res <- tryCatch({
        withCallingHandlers(
          load(root),
          warning = function(cnd) {
            w[[length(w) + 1L]] <<- list(class = class(cnd)[[1L]], message = conditionMessage(cnd))
            invokeRestart("muffleWarning")
          }
        )
        "loaded"
      }, error = function(e) paste("load failed:", conditionMessage(e)))
      list(load = res, warnings = w,
           resource = if (identical(res, "loaded")) gpu_memory_state()$resource else NA_character_)
    },
    args = list(root = normalizePath(testthat::test_path("..", ".."), mustWork = TRUE),
                load = cuplyr_child_loader(), opts = opts),
    env = c(CUPLYR_MEMORY_POOL = "", CUPLYR_MEMORY_RESOURCE = "",
            CUPLYR_POOL_INITIAL = "", CUPLYR_RELEASE_THRESHOLD = "")
  )
}

test_that("options(cuplyr.memory_pool = logical(0)) loads with the default resource and no warning", {
  skip_if_no_gpu()
  out <- p76_child_load(list(cuplyr.memory_pool = logical(0)))
  expect_identical(out$load, "loaded")
  expect_length(out$warnings, 0L)
  expect_identical(out$resource, "async")
})

test_that("a function or symbol in a load-time option warns as invalid and keeps the default resource", {
  skip_if_no_gpu()
  for (opts in list(list(cuplyr.memory_pool = function() 1),
                    list(cuplyr.memory_resource = quote(x)))) {
    out <- p76_child_load(opts)
    label <- names(opts)
    expect_identical(out$load, "loaded", label = label)
    classes <- vapply(out$warnings, `[[`, "", "class")
    messages <- vapply(out$warnings, `[[`, "", "message")
    expect_identical(classes, "cuplyr_warning_invalid_option", label = label)
    expect_false(any(grepl("plain cudaMalloc", messages, fixed = TRUE)), label = label)
    expect_identical(out$resource, "async", label = label)
  }
})

test_that("readable values keep their meaning: a list holding a flag still reads as that flag", {
  for (case in list(list(value = list(FALSE), want = FALSE),
                    list(value = list("off"), want = FALSE),
                    list(value = list(TRUE), want = TRUE),
                    list(value = FALSE, want = FALSE),
                    list(value = "no", want = FALSE),
                    list(value = 0, want = FALSE))) {
    r <- p76_read("memory_pool", case$value)
    label <- paste("cuplyr.memory_pool =", paste(deparse(case$value), collapse = ""))
    expect_null(r$error, label = label)
    expect_identical(r$value, case$want, label = label)
    expect_length(r$warnings, 0L)
  }
  r <- p76_read("memory_resource", list("pool"))
  expect_identical(r$value, "pool")
  expect_length(r$warnings, 0L)
})
