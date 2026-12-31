# The options registry (R/options.R): cuplyr_options(), the values each option takes,
# and what an invalid or blank one does.
#
# - An invalid value (option or environment variable) warns once per session and value
#   with class `cuplyr_warning_invalid_option`, and the default is used. The warning's
#   `option` is the R option name, `value` the value as given; its message names the
#   allowed values, and the variable when the value came from it.
# - A set option decides even when invalid: the environment variable is not read then.
# - cuplyr_options() reports an invalid value as the default, with source "default".
#
# The invalid values here ("...-f93...") are unique to this file, so the
# once-per-session state of other files can't hide a warning.

f93_user_opts <- c(
  "cuplyr.exec_mode", "cuplyr.fallback", "cuplyr.plan_break",
  "cuplyr.memory_resource", "cuplyr.memory_pool", "cuplyr.pool_initial",
  "cuplyr.release_threshold", "cuplyr.parquet_pushdown",
  "cuplyr.parquet_host_threads", "cuplyr.roll_median",
  "cuplyr.install_lock_timeout"
)
f93_internal_opts <- c("cuplyr.roll_path", "cuplyr.topk_path",
                       "cuplyr.sorted_min_rows", "cuplyr.check_schema_cache")

f93_env_vars <- c(
  cuplyr.exec_mode = "CUPLYR_EXEC_MODE",
  cuplyr.fallback = NA,
  cuplyr.plan_break = NA,
  cuplyr.memory_resource = "CUPLYR_MEMORY_RESOURCE",
  cuplyr.memory_pool = "CUPLYR_MEMORY_POOL",
  cuplyr.pool_initial = "CUPLYR_POOL_INITIAL",
  cuplyr.release_threshold = "CUPLYR_RELEASE_THRESHOLD",
  cuplyr.parquet_pushdown = NA,
  cuplyr.parquet_host_threads = NA,
  cuplyr.roll_median = "CUPLYR_ROLL_MEDIAN",
  cuplyr.install_lock_timeout = NA,
  cuplyr.roll_path = "CUPLYR_ROLL_PATH",
  cuplyr.topk_path = NA,
  cuplyr.sorted_min_rows = "CUPLYR_SORTED_MIN_ROWS",
  cuplyr.check_schema_cache = "CUPLYR_CHECK_SCHEMA_CACHE"
)

# Clear every switch so the package defaults decide.
f93_local_clean <- function(env = parent.frame()) {
  local_memory_switches_unset(env)
  withr::local_options(
    cuplyr.exec_mode = NULL, cuplyr.fallback = NULL, cuplyr.plan_break = NULL,
    cuplyr.roll_median = NULL, cuplyr.roll_path = NULL,
    .local_envir = env
  )
  withr::local_envvar(
    CUPLYR_EXEC_MODE = NA, CUPLYR_ROLL_MEDIAN = NA, CUPLYR_ROLL_PATH = NA,
    .local_envir = env
  )
}

# Evaluate `expr`, collecting (and muffling) every warning.
f93_capture <- function(expr) {
  warns <- list()
  value <- withCallingHandlers(
    expr,
    warning = function(w) {
      warns[[length(warns) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }
  )
  list(value = value, warns = warns)
}

f93_invalid <- function(got) {
  Filter(function(w) inherits(w, "cuplyr_warning_invalid_option"), got$warns)
}

# One invalid-option warning, for `option`, quoting `value` and every allowed
# value in its message.
f93_expect_one_invalid <- function(got, option, value, allowed = character(),
                                   mentions = character()) {
  inv <- f93_invalid(got)
  expect_length(inv, 1L)
  expect_length(got$warns, 1L)
  if (length(inv) != 1L) {
    return(invisible())
  }
  expect_identical(inv[[1L]]$option, option)
  expect_identical(inv[[1L]]$value, value)
  msg <- conditionMessage(inv[[1L]])
  expect_match(msg, option, fixed = TRUE)
  expect_match(msg, as.character(value), fixed = TRUE)
  for (a in allowed) {
    expect_match(msg, paste0("\"", a, "\""), fixed = TRUE, info = a)
  }
  for (m in mentions) {
    expect_match(msg, m, fixed = TRUE, info = m)
  }
}

# The value of `expr`, which gives no warning.
f93_expect_silent <- function(expr) {
  got <- f93_capture(expr)
  expect_length(got$warns, 0L)
  got$value
}

f93_row <- function(tab, option) {
  tab[tab$option == option, , drop = FALSE]
}

f93_expect_row <- function(tab, option, value, source) {
  row <- f93_row(tab, option)
  expect_identical(row$value, value, info = option)
  expect_identical(row$source, source, info = option)
}

# Forget what was warned about (the once-per-session state).
f93_forget <- function() {
  rm(list = ls(cuplyr_opt_state, all.names = TRUE), envir = cuplyr_opt_state)
}

# --- cuplyr_options(): the registry, as a table ---

test_that("F93: cuplyr_options() is exported and lists every user option once", {
  f93_local_clean()
  expect_true("cuplyr_options" %in% getNamespaceExports("cuplyr"))
  tab <- cuplyr_options()
  expect_s3_class(tab, "cuplyr_options")
  expect_s3_class(tab, "data.frame")
  for (col in c("option", "value", "source", "env_var", "description")) {
    expect_true(col %in% names(tab), info = col)
  }
  expect_type(tab$option, "character")
  expect_type(tab$value, "character")
  expect_type(tab$source, "character")
  expect_type(tab$env_var, "character")
  expect_type(tab$description, "character")
  expect_setequal(tab$option, f93_user_opts)
  expect_false(anyDuplicated(tab$option) > 0L)
  for (bad in c("cuplyr.gpu_available", "cuplyr.lazy", "cuplyr.verbose",
                f93_internal_opts)) {
    expect_false(bad %in% tab$option, info = bad)
  }
  expect_true(all(nzchar(tab$description)))
  for (o in f93_user_opts) {
    expect_identical(f93_row(tab, o)$env_var, unname(f93_env_vars[[o]]), info = o)
  }
})

test_that("F93: cuplyr_options(internal = TRUE) adds the internal switches", {
  f93_local_clean()
  tab <- cuplyr_options(internal = TRUE)
  expect_s3_class(tab, "cuplyr_options")
  expect_setequal(tab$option, c(f93_user_opts, f93_internal_opts))
  for (o in f93_internal_opts) {
    expect_identical(f93_row(tab, o)$env_var, unname(f93_env_vars[[o]]), info = o)
  }
})

test_that("F93: with nothing set, every option reports its default", {
  f93_local_clean()
  tab <- f93_expect_silent(cuplyr_options())
  expect_true(all(tab$source == "default"))
  expect_identical(f93_row(tab, "cuplyr.exec_mode")$value, "lazy")
  expect_identical(f93_row(tab, "cuplyr.fallback")$value, "silent")
  expect_identical(f93_row(tab, "cuplyr.plan_break")$value, "silent")
  expect_identical(f93_row(tab, "cuplyr.memory_resource")$value, "async")
  expect_identical(f93_row(tab, "cuplyr.memory_pool")$value, "TRUE")
  expect_identical(f93_row(tab, "cuplyr.roll_median")$value, "exact")
  tab2 <- cuplyr_options(internal = TRUE)
  expect_identical(f93_row(tab2, "cuplyr.roll_path")$value, "auto")
})

test_that("F93: cuplyr_options() reports the source: option, env var, default", {
  f93_local_clean()
  withr::local_options(cuplyr.exec_mode = "eager", cuplyr.fallback = "warn",
                       cuplyr.roll_median = "frollmedian",
                       cuplyr.pool_initial = 268435456)
  withr::local_envvar(CUPLYR_MEMORY_RESOURCE = "pool", CUPLYR_MEMORY_POOL = "0",
                      CUPLYR_RELEASE_THRESHOLD = "1000000000")
  tab <- f93_expect_silent(cuplyr_options())
  f93_expect_row(tab, "cuplyr.exec_mode", "eager", "option")
  f93_expect_row(tab, "cuplyr.fallback", "warn", "option")
  f93_expect_row(tab, "cuplyr.roll_median", "frollmedian", "option")
  f93_expect_row(tab, "cuplyr.pool_initial", "268435456", "option")
  f93_expect_row(tab, "cuplyr.memory_resource", "pool", "env")
  f93_expect_row(tab, "cuplyr.memory_pool", "FALSE", "env")
  expect_identical(f93_row(tab, "cuplyr.release_threshold")$source, "env")
  expect_equal(as.numeric(f93_row(tab, "cuplyr.release_threshold")$value), 1e9)
  expect_identical(f93_row(tab, "cuplyr.plan_break")$source, "default")

  # the option beats the env var
  withr::local_envvar(CUPLYR_EXEC_MODE = "lazy", CUPLYR_ROLL_MEDIAN = "exact")
  tab <- cuplyr_options()
  f93_expect_row(tab, "cuplyr.exec_mode", "eager", "option")
  expect_identical(f93_row(tab, "cuplyr.roll_median")$value, "frollmedian")

  # the env var alone
  withr::local_options(cuplyr.exec_mode = NULL, cuplyr.memory_pool = FALSE)
  tab <- cuplyr_options()
  f93_expect_row(tab, "cuplyr.exec_mode", "lazy", "env")
  f93_expect_row(tab, "cuplyr.memory_pool", "FALSE", "option")
})

test_that("F93: cuplyr.fallback = 'warning' is reported as 'warn'", {
  f93_local_clean()
  withr::local_options(cuplyr.fallback = "warning")
  f93_expect_row(f93_expect_silent(cuplyr_options()), "cuplyr.fallback", "warn", "option")
  expect_identical(cuplyr_notice_mode("cuplyr.fallback"), "warn")
})

test_that("F93: printing cuplyr_options() shows each option, its value and description", {
  f93_local_clean()
  withr::local_options(cuplyr.exec_mode = "eager")
  tab <- cuplyr_options()
  out <- paste(utils::capture.output(print(tab)), collapse = "\n")
  for (o in f93_user_opts) {
    expect_match(out, o, fixed = TRUE, info = o)
  }
  expect_match(out, "eager", fixed = TRUE)
  expect_match(out, "CUPLYR_EXEC_MODE", fixed = TRUE)
  # the descriptions are shown (at least their first words)
  d <- f93_row(tab, "cuplyr.exec_mode")$description
  expect_match(out, substr(d, 1L, 12L), fixed = TRUE)
  expect_invisible(print(tab))
})

# --- invalid values: warn once, use the default ---

test_that("F93: cuplyr.exec_mode = 'Lazy' warns once and the default (lazy) is used", {
  f93_local_clean()
  # a set option decides even when invalid: the env var is not consulted
  withr::local_envvar(CUPLYR_EXEC_MODE = "eager")
  withr::local_options(cuplyr.exec_mode = "Lazy")
  got <- f93_capture(resolve_exec_mode(NULL))
  expect_identical(got$value, "lazy")
  f93_expect_one_invalid(got, "cuplyr.exec_mode", "Lazy", c("lazy", "eager"))

  # the same value again: silent
  expect_identical(f93_expect_silent(resolve_exec_mode(NULL)), "lazy")
  f93_expect_row(f93_expect_silent(cuplyr_options()), "cuplyr.exec_mode", "lazy", "default")

  # an explicit argument still wins, without any warning
  expect_identical(f93_expect_silent(resolve_exec_mode(FALSE)), "eager")
})

test_that("F93: an invalid CUPLYR_EXEC_MODE warns once, naming the env var", {
  f93_local_clean()
  withr::local_envvar(CUPLYR_EXEC_MODE = "eagre-f93")
  got <- f93_capture(resolve_exec_mode(NULL))
  expect_identical(got$value, "lazy")
  f93_expect_one_invalid(got, "cuplyr.exec_mode", "eagre-f93", c("lazy", "eager"),
                         mentions = "CUPLYR_EXEC_MODE")
  f93_expect_silent(resolve_exec_mode(NULL))
})

test_that("F93: an invalid exec mode warns once over many tbl_gpu() calls", {
  skip_if_no_gpu()
  f93_local_clean()
  withr::local_options(cuplyr.exec_mode = "eager-f93-many")
  got <- f93_capture({
    a <- tbl_gpu(data.frame(x = 1:3))
    b <- tbl_gpu(data.frame(x = 4:6)) |> dplyr::mutate(y = x + 1L)
    c <- tbl_gpu(data.frame(x = 7:9)) |> dplyr::filter(x > 7L)
    list(a, b, c)
  })
  expect_length(f93_invalid(got), 1L)
  expect_length(got$warns, 1L)
  for (t in got$value) {
    expect_identical(.subset2(t, "exec_mode"), "lazy")
  }
  expect_identical(dplyr::collect(got$value[[3]])$x, c(8L, 9L))
})

test_that("F93: an invalid cuplyr.fallback / cuplyr.plan_break warns once across cuplyr_options() and the notify path", {
  f93_local_clean()
  withr::local_options(cuplyr.fallback = "loud-f93", cuplyr.plan_break = "loud-f93")
  got <- f93_capture(cuplyr_options())
  inv <- f93_invalid(got)
  expect_length(inv, 2L)
  expect_length(got$warns, 2L)
  expect_setequal(vapply(inv, function(w) w$option, ""),
                  c("cuplyr.fallback", "cuplyr.plan_break"))
  for (w in inv) {
    expect_identical(w$value, "loud-f93")
    expect_match(conditionMessage(w), "\"silent\"", fixed = TRUE)
    expect_match(conditionMessage(w), "\"warn\"", fixed = TRUE)
  }
  f93_expect_row(got$value, "cuplyr.fallback", "silent", "default")
  # the notify path shares the once-per-session state
  modes <- f93_expect_silent(list(cuplyr_notice_mode("cuplyr.fallback"),
                                  cuplyr_notice_mode("cuplyr.plan_break")))
  expect_identical(modes, list("silent", "silent"))
})

test_that("F93: an invalid cuplyr.roll_median warns once and the exact engine is used", {
  skip_if_no_binding()
  f93_local_clean()
  withr::local_options(cuplyr.roll_median = "fast-f93")
  got <- f93_capture(roll_median_engine())
  expect_identical(got$value, "exact")
  f93_expect_one_invalid(got, "cuplyr.roll_median", "fast-f93", c("exact", "frollmedian"))
  expect_identical(f93_expect_silent(roll_median(c(1, 5, 2, 8), 3)), c(NA, NA, 2, 5))

  withr::local_options(cuplyr.roll_median = NULL)
  withr::local_envvar(CUPLYR_ROLL_MEDIAN = "Exact-f93")
  got <- f93_capture(roll_median(c(1, 5, 2, 8), 3))
  expect_identical(got$value, c(NA, NA, 2, 5))
  f93_expect_one_invalid(got, "cuplyr.roll_median", "Exact-f93", c("exact", "frollmedian"),
                         mentions = "CUPLYR_ROLL_MEDIAN")
  f93_expect_silent(roll_median_engine())
})

test_that("F93: an invalid cuplyr.roll_path warns once and the auto path is used", {
  f93_local_clean()
  withr::local_options(cuplyr.roll_path = "gpu-f93")
  got <- f93_capture(roll_path_option())
  expect_identical(got$value, "auto")
  f93_expect_one_invalid(got, "cuplyr.roll_path", "gpu-f93", c("auto", "scans", "cudf"))
  f93_expect_silent(roll_path_option())

  withr::local_options(cuplyr.roll_path = NULL)
  withr::local_envvar(CUPLYR_ROLL_PATH = "Scans-f93")
  got <- f93_capture(roll_path_option())
  expect_identical(got$value, "auto")
  f93_expect_one_invalid(got, "cuplyr.roll_path", "Scans-f93", c("auto", "scans", "cudf"),
                         mentions = "CUPLYR_ROLL_PATH")
})

test_that("F93: an invalid roll path never errors a pipeline", {
  skip_if_no_gpu()
  f93_local_clean()
  withr::local_options(cuplyr.roll_path = "fastest-f93")
  df <- data.frame(x = c(1.5, 2.5, 4, 8, 16))
  got <- f93_capture(dplyr::collect(dplyr::mutate(tbl_gpu(df), y = roll_mean(x, 2))))
  expect_length(f93_invalid(got), 1L)
  expect_equal(got$value$y, c(NA, 2, 3.25, 6, 12))
})

test_that("F93: an invalid memory resource kind warns with the class, once, and means async", {
  f93_local_clean()
  withr::local_options(cuplyr.memory_resource = "managed-f93")
  got <- f93_capture(memory_resource_config())
  expect_identical(got$value$kind, "async")
  expect_true(got$value$enabled)
  f93_expect_one_invalid(got, "cuplyr.memory_resource", "managed-f93",
                         c("async", "pool", "cuda"))
  expect_identical(f93_expect_silent(memory_resource_config())$kind, "async")

  withr::local_options(cuplyr.memory_resource = NULL)
  withr::local_envvar(CUPLYR_MEMORY_RESOURCE = "Managed-F93")
  got <- f93_capture(memory_resource_config())
  expect_identical(got$value$kind, "async")
  f93_expect_one_invalid(got, "cuplyr.memory_resource", "Managed-F93",
                         c("async", "pool", "cuda"), mentions = "CUPLYR_MEMORY_RESOURCE")
})

test_that("F93: cuplyr.memory_pool accepts on/off spellings silently; anything else warns and means on", {
  f93_local_clean()
  for (off in list(FALSE, "0", "false", "no", "off", " OFF ", 0)) {
    withr::with_options(list(cuplyr.memory_pool = off), {
      cfg <- f93_expect_silent(memory_resource_config())
      expect_false(cfg$enabled, label = paste(deparse(off), collapse = ""))
    })
  }
  for (on in list(TRUE, "1", "true", "yes", "on", " TRUE ", 1)) {
    withr::with_options(list(cuplyr.memory_pool = on), {
      cfg <- f93_expect_silent(memory_resource_config())
      expect_true(cfg$enabled, label = paste(deparse(on), collapse = ""))
    })
  }
  for (on in c("0", "1", "true", "false", "yes", "no", "on", "off")) {
    withr::with_envvar(c(CUPLYR_MEMORY_POOL = on), {
      f93_expect_silent(memory_resource_config())
    })
  }
  withr::with_options(list(cuplyr.memory_pool = "flase-f93"), {
    got <- f93_capture(memory_resource_config())
    expect_true(got$value$enabled)
    f93_expect_one_invalid(got, "cuplyr.memory_pool", "flase-f93")
  })
  withr::with_envvar(c(CUPLYR_MEMORY_POOL = "maybe-f93"), {
    got <- f93_capture(memory_resource_config())
    expect_true(got$value$enabled)
    f93_expect_one_invalid(got, "cuplyr.memory_pool", "maybe-f93",
                           mentions = "CUPLYR_MEMORY_POOL")
    f93_expect_silent(memory_resource_config())
  })
})

test_that("F93: an invalid cuplyr.pool_initial warns once and the default size is used", {
  f93_local_clean()
  withr::with_options(list(cuplyr.pool_initial = 2^28), {
    expect_identical(f93_expect_silent(memory_resource_config())$initial, 2^28)
  })
  withr::with_envvar(c(CUPLYR_POOL_INITIAL = "67108864"), {
    expect_identical(f93_expect_silent(memory_resource_config())$initial, 67108864)
  })
  withr::with_options(list(cuplyr.pool_initial = "lots-f93"), {
    got <- f93_capture(memory_resource_config())
    f93_expect_one_invalid(got, "cuplyr.pool_initial", "lots-f93")
    expect_true(is.finite(got$value$initial))
    expect_true(got$value$initial >= 0 && got$value$initial <= 2^30)
    f93_expect_silent(memory_resource_config())
  })
  withr::with_options(list(cuplyr.pool_initial = -7.93), {
    got <- f93_capture(memory_resource_config())
    expect_length(f93_invalid(got), 1L)
    expect_true(got$value$initial >= 0 && got$value$initial <= 2^30)
  })
  withr::with_envvar(c(CUPLYR_POOL_INITIAL = "1GiB-f93"), {
    got <- f93_capture(memory_resource_config())
    f93_expect_one_invalid(got, "cuplyr.pool_initial", "1GiB-f93",
                           mentions = "CUPLYR_POOL_INITIAL")
    expect_true(got$value$initial >= 0 && got$value$initial <= 2^30)
  })
})

test_that("F93: an invalid cuplyr.release_threshold warns with the class, once", {
  f93_local_clean()
  withr::with_options(list(cuplyr.release_threshold = "2GB-f93"), {
    got <- f93_capture(memory_resource_config())
    expect_true(is.na(got$value$release_threshold))
    f93_expect_one_invalid(got, "cuplyr.release_threshold", "2GB-f93")
    f93_expect_silent(memory_resource_config())
  })
  withr::with_envvar(c(CUPLYR_RELEASE_THRESHOLD = "-93"), {
    got <- f93_capture(memory_resource_config())
    expect_true(is.na(got$value$release_threshold))
    f93_expect_one_invalid(got, "cuplyr.release_threshold", "-93",
                           mentions = "CUPLYR_RELEASE_THRESHOLD")
  })
})

test_that("F93: invalid values are reported by cuplyr_options() as the default, after one warning", {
  f93_local_clean()
  withr::local_options(cuplyr.roll_median = "median-f93-tab",
                       cuplyr.memory_resource = "gpu-f93-tab")
  got <- f93_capture(cuplyr_options())
  inv <- f93_invalid(got)
  expect_setequal(vapply(inv, function(w) w$option, ""),
                  c("cuplyr.roll_median", "cuplyr.memory_resource"))
  expect_length(got$warns, 2L)
  tab <- got$value
  f93_expect_row(tab, "cuplyr.roll_median", "exact", "default")
  f93_expect_row(tab, "cuplyr.memory_resource", "async", "default")
  f93_expect_silent(list(cuplyr_options(), roll_median_engine()))
})

# --- valid values behave as before ---

test_that("F93: exec mode precedence is argument > option > env var > lazy", {
  f93_local_clean()
  got <- f93_capture({
    c(
      resolve_exec_mode(NULL),
      withr::with_envvar(c(CUPLYR_EXEC_MODE = "eager"), resolve_exec_mode(NULL)),
      withr::with_envvar(c(CUPLYR_EXEC_MODE = "eager"),
        withr::with_options(list(cuplyr.exec_mode = "lazy"), resolve_exec_mode(NULL))),
      withr::with_options(list(cuplyr.exec_mode = "eager"), resolve_exec_mode(NULL)),
      withr::with_options(list(cuplyr.exec_mode = "eager"), resolve_exec_mode(TRUE)),
      withr::with_options(list(cuplyr.exec_mode = "lazy"), resolve_exec_mode("eager")),
      withr::with_envvar(c(CUPLYR_EXEC_MODE = "lazy"), resolve_exec_mode(FALSE))
    )
  })
  expect_identical(got$value, c("lazy", "eager", "lazy", "eager", "lazy", "eager", "eager"))
  expect_length(got$warns, 0L)
  # a bad argument is still an error, as before
  expect_error(resolve_exec_mode("Lazy"), "lazy=")
})

test_that("F93: valid exec modes reach tbl_gpu() unchanged", {
  skip_if_no_gpu()
  f93_local_clean()
  df <- data.frame(x = 1:3)
  withr::with_options(list(cuplyr.exec_mode = "eager"),
                      expect_identical(.subset2(tbl_gpu(df), "exec_mode"), "eager"))
  withr::with_envvar(c(CUPLYR_EXEC_MODE = "eager"),
                     expect_identical(.subset2(tbl_gpu(df), "exec_mode"), "eager"))
  expect_identical(.subset2(tbl_gpu(df), "exec_mode"), "lazy")
  withr::with_options(list(cuplyr.exec_mode = "eager"),
                      expect_identical(.subset2(tbl_gpu(df, lazy = TRUE), "exec_mode"), "lazy"))
})

test_that("F93: valid notice, roll and memory values are read as before, silently", {
  f93_local_clean()
  got <- f93_capture({
    list(
      withr::with_options(list(cuplyr.fallback = "warning"), cuplyr_notice_mode("cuplyr.fallback")),
      withr::with_options(list(cuplyr.fallback = "error"), cuplyr_notice_mode("cuplyr.fallback")),
      withr::with_options(list(cuplyr.plan_break = "warn"), cuplyr_notice_mode("cuplyr.plan_break")),
      cuplyr_notice_mode("cuplyr.fallback"),
      withr::with_options(list(cuplyr.roll_median = "frollmedian"), roll_median_engine()),
      withr::with_envvar(c(CUPLYR_ROLL_MEDIAN = "frollmedian"), roll_median_engine()),
      roll_median_engine(),
      withr::with_envvar(c(CUPLYR_ROLL_PATH = "cudf"), roll_path_option()),
      withr::with_envvar(c(CUPLYR_ROLL_PATH = "cudf"),
        withr::with_options(list(cuplyr.roll_path = "scans"), roll_path_option())),
      withr::with_options(list(cuplyr.memory_resource = " CUDA "), memory_resource_config()$enabled),
      withr::with_envvar(c(CUPLYR_MEMORY_RESOURCE = "pool"), memory_resource_config()$kind),
      withr::with_envvar(c(CUPLYR_MEMORY_RESOURCE = "async"),
        withr::with_options(list(cuplyr.memory_resource = "pool"), memory_resource_config()$kind)),
      withr::with_options(list(cuplyr.release_threshold = 0), memory_resource_config()$release_threshold),
      withr::with_envvar(c(CUPLYR_RELEASE_THRESHOLD = "268435456"),
                         memory_resource_config()$release_threshold),
      memory_resource_config()$release_threshold
    )
  })
  expect_length(got$warns, 0L)
  expect_identical(got$value, list(
    "warn", "error", "warn", "silent",
    "frollmedian", "frollmedian", "exact",
    "cudf", "scans",
    FALSE, "pool", "pool",
    0, 268435456, NA_real_
  ))
})

test_that("F93: the dead options cuplyr.lazy / cuplyr.verbose are not set at load", {
  # cuplyr.gpu_available is recorded when the backend loads (first use)
  skip_if_no_binding()
  cuplyr_require_backend()
  expect_null(getOption("cuplyr.lazy"))
  expect_null(getOption("cuplyr.verbose"))
  expect_true(is.logical(getOption("cuplyr.gpu_available")))
})

# --- blank and NA values ---

test_that("F93x: a blank or NA cuplyr.exec_mode is unset, so the environment variable decides", {
  f93_local_clean()
  withr::local_envvar(CUPLYR_EXEC_MODE = "eager")
  for (blank in list("", "  ", NA_character_, NA, character(0))) {
    withr::local_options(cuplyr.exec_mode = blank)
    expect_no_warning(mode <- resolve_exec_mode())
    expect_identical(mode, "eager", info = paste(deparse(blank), collapse = " "))
  }
  withr::local_options(cuplyr.exec_mode = NULL)
  withr::local_envvar(CUPLYR_EXEC_MODE = NA)
  expect_identical(resolve_exec_mode(), "lazy")
})

test_that("F93x: a blank cuplyr.memory_resource is the default async, not explicit, and ignores the env var", {
  f93_local_clean()
  withr::local_envvar(CUPLYR_MEMORY_RESOURCE = "pool")
  for (blank in c("", "  ")) {
    withr::local_options(cuplyr.memory_resource = blank, cuplyr.pool_initial = 0)
    expect_no_warning(cfg <- memory_resource_config())
    expect_identical(cfg$kind, "async", info = blank)
    expect_false(cfg$explicit, info = blank)
    expect_true(cfg$enabled, info = blank)
  }
  # NA is unset: the env var decides, and asking for it by name is explicit
  withr::local_options(cuplyr.memory_resource = NA_character_)
  cfg <- memory_resource_config()
  expect_identical(cfg$kind, "pool")
  expect_true(cfg$explicit)
  # a typo is not explicit either (the blank is no stricter than a typo)
  withr::local_options(cuplyr.memory_resource = "bogus-f93x")
  expect_warning(cfg <- memory_resource_config(), class = "cuplyr_warning_invalid_option")
  expect_false(cfg$explicit)
})

test_that("F93x: with a blank cuplyr.memory_resource, a failing async falls back to the pool", {
  for (blank in c("", "  ")) {
    f93_local_clean()
    withr::local_options(cuplyr.memory_resource = blank, cuplyr.pool_initial = 0)
    calls <- local_mock_mr_install(fail = "async")
    expect_warning(kind <- memory_resource_install(), "default \"async\".*using \"pool\" instead")
    expect_identical(kind, "pool", info = blank)
    expect_identical(calls$kinds, c("async", "pool"), info = blank)
  }
})

test_that("F93x: cuplyr.pool_initial NA or blank is the default size silently and never reads the env var", {
  f93_local_clean()
  withr::local_envvar(CUPLYR_POOL_INITIAL = "67108864")
  # NULL falls to the env var (control)
  expect_identical(cuplyr_opt("pool_initial"), 67108864)
  for (blank in list(NA, NA_real_, NA_character_, "", "  ", numeric(0))) {
    withr::local_options(cuplyr.pool_initial = blank)
    expect_no_warning(v <- cuplyr_opt("pool_initial"))
    expect_identical(v, NA_real_, info = paste(deparse(blank), collapse = " "))
  }
  withr::local_options(cuplyr.pool_initial = NA)
  tab <- cuplyr_options()
  expect_identical(tab$source[tab$option == "cuplyr.pool_initial"], "default")
  # the size memory_resource_config() computes is the default, not the env value
  skip_if_no_gpu()
  expect_false(identical(memory_resource_config()$initial, 67108864))
  # a negative one still warns and gives the default size
  withr::local_options(cuplyr.pool_initial = -7.5)
  expect_warning(v <- cuplyr_opt("pool_initial"), class = "cuplyr_warning_invalid_option")
  expect_identical(v, NA_real_)
})

test_that("F93x: cuplyr.memory_pool \"\" is silent and means on, whatever the env var says", {
  f93_local_clean()
  withr::local_envvar(CUPLYR_MEMORY_POOL = "off")
  for (blank in c("", "  ")) {
    withr::local_options(cuplyr.memory_pool = blank, cuplyr.pool_initial = 0)
    expect_no_warning(cfg <- memory_resource_config())
    expect_true(cfg$enabled, info = blank)
  }
  # NA is unset, so the env var decides
  withr::local_options(cuplyr.memory_pool = NA)
  expect_false(memory_resource_config()$enabled)
  # CUPLYR_MEMORY_POOL="" is the same default
  withr::local_options(cuplyr.memory_pool = NULL)
  withr::local_envvar(CUPLYR_MEMORY_POOL = "")
  expect_no_warning(cfg <- memory_resource_config())
  expect_true(cfg$enabled)
})

test_that("F93x: the memory_pool warning reads as a sentence", {
  f93_local_clean()
  withr::local_options(cuplyr.memory_pool = "nope-f93x")
  w <- tryCatch(cuplyr_opt("memory_pool"), warning = function(w) w)
  expect_s3_class(w, "cuplyr_warning_invalid_option")
  expect_match(conditionMessage(w), "Using the default (on: the resource is installed).",
               fixed = TRUE)
})

test_that("F93x: cuplyr_options() reports a function-valued option as invalid instead of failing", {
  f93_local_clean()
  f93_forget()
  for (opt in c("memory_pool", "memory_resource", "release_threshold", "pool_initial")) {
    f <- eval(substitute(function() VALUE, list(VALUE = paste0(opt, "-f93x"))))
    do.call(withr::local_options, stats::setNames(list(f), paste0("cuplyr.", opt)))
    expect_warning(tab <- cuplyr_options(), class = "cuplyr_warning_invalid_option", info = opt)
    expect_identical(tab$source[tab$option == paste0("cuplyr.", opt)], "default", info = opt)
    # once per session: the second read is silent
    expect_no_warning(cuplyr_options())
    do.call(withr::local_options, stats::setNames(list(NULL), paste0("cuplyr.", opt)))
  }
})

test_that("F93x: a failing message builder does not silence later warnings", {
  f93_local_clean()
  f93_forget()
  withr::local_options(cuplyr.release_threshold = function() "release-f93x")
  # a function-valued threshold is described in the message without failing
  expect_warning(cuplyr_opt("release_threshold"), "<function>", fixed = TRUE,
                 class = "cuplyr_warning_invalid_option")
  expect_no_warning(cuplyr_opt("release_threshold"))
  r <- list(value = NA_real_, source = "default", bad = TRUE, raw = "once-f93x",
            from = "option", option = "cuplyr.roll_median", env = "CUPLYR_ROLL_MEDIAN")
  expect_error(cuplyr_opt_warn("roll_median", r, message = function(shown, r) stop("builder")),
               "builder")
  expect_warning(cuplyr_opt_warn("roll_median", r), class = "cuplyr_warning_invalid_option")
})

test_that("F93x: the rolling readers' fast paths agree with the registry", {
  f93_local_clean()
  expect_identical(roll_median_engine(), "exact")
  expect_identical(roll_path_option(), "auto")
  # a blank option is the default and the env var is not consulted
  withr::local_envvar(CUPLYR_ROLL_MEDIAN = "frollmedian", CUPLYR_ROLL_PATH = "scans")
  expect_identical(roll_median_engine(), "frollmedian")
  expect_identical(roll_path_option(), "scans")
  withr::local_options(cuplyr.roll_median = "", cuplyr.roll_path = "")
  expect_no_warning(eng <- roll_median_engine())
  expect_identical(eng, "exact")
  expect_no_warning(path <- roll_path_option())
  expect_identical(path, "auto")
  # valid options and env values come back unchanged; invalid ones warn once
  withr::local_options(cuplyr.roll_median = "frollmedian", cuplyr.roll_path = "cudf")
  expect_identical(roll_median_engine(), "frollmedian")
  expect_identical(roll_path_option(), "cudf")
  # NA is not unset for these two: it warns (whatever an earlier file warned about)
  f93_forget()
  for (fn in list(roll_median_engine, roll_path_option)) {
    nm <- if (identical(fn, roll_median_engine)) "cuplyr.roll_median" else "cuplyr.roll_path"
    do.call(withr::local_options, stats::setNames(list(NA_character_), nm))
    expect_warning(fn(), nm, fixed = TRUE, class = "cuplyr_warning_invalid_option")
  }
})

test_that("F93x: the unset lookup of the per-group readers stays cheap", {
  # (no skip_on_cran(): the tools/ runners don't set NOT_CRAN, so it would
  # never run; cuplyr is not on CRAN)
  skip_on_covr()
  f93_local_clean()
  expect_identical(cuplyr_opt_read("roll_median"),
                   cuplyr_option_registry$roll_median$default_result)
  skip_timing_under_check()
  # (a lookup through trimws() costs 14 us per call; no GPU work, so no sync)
  t <- timing_medians(list(engine = roll_median_engine), sync = FALSE,
                      label = "F93x unset roll_median lookup")[["engine"]]
  expect_lt(t, 1e-5)
})

test_that("F93x: the hot-path value sets are the registry's", {
  f93_local_clean()
  withr::local_options(cuplyr.exec_mode = "Lazy-f93x")
  w <- tryCatch(resolve_exec_mode(), warning = function(w) w)
  expect_s3_class(w, "cuplyr_warning_invalid_option")
  for (mode in cuplyr_exec_modes) {
    expect_match(conditionMessage(w), paste0("\"", mode, "\""), fixed = TRUE)
  }
})

# --- warnings that are errors (options(warn = 2)) ---
# A converted warning must reach the caller with the real source and value: no
# tryCatch(error =) on the option path may catch it.

test_that("F93x: with warn = 2, cuplyr_options() raises an invalid option value, naming the option", {
  f93_local_clean()
  f93_forget()
  withr::local_options(cuplyr.exec_mode = "Lazy-f93x-w2a", warn = 2)
  expect_error(cuplyr_options(),
               "`options(cuplyr.exec_mode = )` is \"Lazy-f93x-w2a\", which is not",
               fixed = TRUE)
  # a warning that did not return (here: raised as an error) is not recorded,
  # so every read raises it until the value is fixed
  expect_error(resolve_exec_mode(), "\"Lazy-f93x-w2a\"", fixed = TRUE)
  withr::local_options(warn = 0)
  expect_warning(resolve_exec_mode(), "\"Lazy-f93x-w2a\"", fixed = TRUE,
                 class = "cuplyr_warning_invalid_option")
  expect_no_warning(resolve_exec_mode())
})

test_that("F93x: with warn = 2, a verb that swallows errors does not make an invalid value silent", {
  skip_if_no_gpu()
  f93_local_clean()
  f93_forget()
  df <- tbl_gpu(data.frame(x = 1:5), lazy = FALSE)
  withr::local_options(warn = 2)
  # a constant roll_median() is tried as a constant first, inside tryCatch(error =)
  withr::local_options(cuplyr.roll_median = "Exact-f93x-w2m")
  expect_error(collect(mutate(df, y = roll_median(c(1, 2, 3, 4, 5), 3))),
               "\"Exact-f93x-w2m\"", fixed = TRUE)
  withr::local_options(cuplyr.roll_median = "Exact-f93x-w2n")
  expect_error(collect(filter(df, roll_median(c(1, 2, 3, 4, 5), 3) > 2)),
               "\"Exact-f93x-w2n\"", fixed = TRUE)
})

test_that("F93x: with warn = 2, cuplyr_options() raises an invalid env value, naming the variable", {
  f93_local_clean()
  f93_forget()
  withr::local_envvar(CUPLYR_EXEC_MODE = "Eagre-f93x-w2b")
  withr::local_options(warn = 2)
  err <- tryCatch(cuplyr_options(), error = function(e) e)
  expect_s3_class(err, "error")
  msg <- conditionMessage(err)
  expect_match(msg, "Environment variable CUPLYR_EXEC_MODE (option `cuplyr.exec_mode`) is \"Eagre-f93x-w2b\"",
               fixed = TRUE)
  expect_no_match(msg, "<NULL>", fixed = TRUE)
})

test_that("F93x: with warn = 2, a function-valued option raises from cuplyr_options(), naming the option", {
  f93_local_clean()
  f93_forget()
  withr::local_options(cuplyr.memory_pool = function() "pool-f93x-w2", warn = 2)
  expect_error(cuplyr_options(), "`options(cuplyr.memory_pool = )` is <function>", fixed = TRUE)
})

test_that("F93x: with warn = 2, the per-call readers raise the invalid value with its source", {
  f93_local_clean()
  f93_forget()
  withr::local_options(warn = 2)
  withr::with_options(list(cuplyr.exec_mode = "Lazy-f93x-w2c"),
    expect_error(resolve_exec_mode(), "`options(cuplyr.exec_mode = )` is \"Lazy-f93x-w2c\"",
                 fixed = TRUE))
  withr::with_envvar(c(CUPLYR_EXEC_MODE = "eagre-f93x-w2d"),
    expect_error(resolve_exec_mode(), "Environment variable CUPLYR_EXEC_MODE (option `cuplyr.exec_mode`) is \"eagre-f93x-w2d\"",
                 fixed = TRUE))
  withr::with_options(list(cuplyr.roll_median = "Exact-f93x-w2e"),
    expect_error(roll_median_engine(), "`options(cuplyr.roll_median = )` is \"Exact-f93x-w2e\"",
                 fixed = TRUE))
  withr::with_envvar(c(CUPLYR_ROLL_MEDIAN = "froll-f93x-w2f"),
    expect_error(roll_median_engine(), "Environment variable CUPLYR_ROLL_MEDIAN (option `cuplyr.roll_median`) is \"froll-f93x-w2f\"",
                 fixed = TRUE))
  withr::with_options(list(cuplyr.fallback = "loud-f93x-w2g"),
    expect_error(cuplyr_notice_mode("cuplyr.fallback"), "`options(cuplyr.fallback = )` is \"loud-f93x-w2g\"",
                 fixed = TRUE))
})

test_that("F93x: with warn = 2, an invalid memory option still installs the default resource, then raises", {
  f93_local_clean()
  f93_forget()
  withr::local_options(cuplyr.memory_resource = "bogus-f93x-w2h", cuplyr.pool_initial = 0, warn = 2)
  calls <- local_mock_mr_install()
  err <- tryCatch(memory_resource_install(), error = function(e) e)
  expect_s3_class(err, "error")
  expect_match(conditionMessage(err), "Unknown memory resource 'bogus-f93x-w2h' in cuplyr.memory_resource",
               fixed = TRUE)
  expect_no_match(conditionMessage(err), "plain cudaMalloc", fixed = TRUE)
  # the resource was created as without warn = 2: the default async
  expect_identical(calls$kinds, "async")
  expect_identical(calls$enabled, TRUE)
})

test_that("F93x: with warn = 2, the default-async fallback keeps the pool and raises its own warning", {
  f93_local_clean()
  withr::local_options(cuplyr.pool_initial = 0, warn = 2)
  calls <- local_mock_mr_install(fail = "async")
  err <- tryCatch(memory_resource_install(), error = function(e) e)
  expect_s3_class(err, "error")
  expect_match(conditionMessage(err), "default \"async\" unavailable, using \"pool\" instead",
               fixed = TRUE)
  expect_no_match(conditionMessage(err), "plain cudaMalloc", fixed = TRUE)
  expect_identical(calls$kinds, c("async", "pool"))
})

test_that("F93x: the warnings of memory_resource_install() keep their order", {
  f93_local_clean()
  f93_forget()
  withr::local_options(cuplyr.memory_resource = "bogus-f93x-ord", cuplyr.pool_initial = 0)
  calls <- local_mock_mr_install(fail = "async")
  got <- f93_capture(memory_resource_install())
  expect_identical(got$value, "pool")
  w <- vapply(got$warns, conditionMessage, "")
  expect_length(w, 2)
  expect_match(w[[1]], "bogus-f93x-ord", fixed = TRUE)
  expect_match(w[[2]], "using \"pool\" instead", fixed = TRUE)
  # a normal install gives the warnings it re-raises: none is held back
  expect_no_warning(cuplyr_options())
})

# --- values that are lists or vectors ---

test_that("F93x: distinct list values each warn once", {
  f93_local_clean()
  withr::local_options(cuplyr.fallback = list("a-f93x-l"))
  expect_warning(cuplyr_notice_mode("cuplyr.fallback"), "list(\"a-f93x-l\")", fixed = TRUE,
                 class = "cuplyr_warning_invalid_option")
  expect_no_warning(cuplyr_notice_mode("cuplyr.fallback"))
  withr::local_options(cuplyr.fallback = list("b-f93x-l"))
  expect_warning(cuplyr_notice_mode("cuplyr.fallback"), "list(\"b-f93x-l\")", fixed = TRUE,
                 class = "cuplyr_warning_invalid_option")
  # values that differ past the first deparsed line are distinct too
  long <- paste(rep("x", 200), collapse = "")
  withr::local_options(cuplyr.plan_break = c(long, "c-f93x-l"))
  expect_warning(cuplyr_notice_mode("cuplyr.plan_break"), class = "cuplyr_warning_invalid_option")
  withr::local_options(cuplyr.plan_break = c(long, "d-f93x-l"))
  expect_warning(cuplyr_notice_mode("cuplyr.plan_break"), class = "cuplyr_warning_invalid_option")
})

test_that("F93x: a vector cuplyr.memory_resource uses its first element, silently, as before F93", {
  f93_local_clean()
  withr::local_options(cuplyr.memory_resource = c(" Pool ", "async"), cuplyr.pool_initial = 0)
  expect_no_warning(cfg <- memory_resource_config())
  expect_identical(cfg$kind, "pool")
  expect_true(cfg$explicit)
  tab <- cuplyr_options()
  expect_identical(tab$value[tab$option == "cuplyr.memory_resource"], "pool")
  # a blank first element is the default (as base read it)
  withr::local_options(cuplyr.memory_resource = c("", "pool"))
  expect_no_warning(cfg <- memory_resource_config())
  expect_identical(cfg$kind, "async")
  expect_false(cfg$explicit)
  # an invalid first element warns, quoting it
  withr::local_options(cuplyr.memory_resource = c("vec-f93x", "pool"))
  expect_warning(cfg <- memory_resource_config(), "Unknown memory resource 'vec-f93x'", fixed = TRUE)
  expect_identical(cfg$kind, "async")
})

# --- warnings held back while other code runs ---

test_that("F93x: with warn = 2 at load, the invalid warnings not yet raised are reported later", {
  skip_if_no_gpu()
  f93_local_clean()
  f93_forget()
  withr::defer(f93_forget())
  calls <- local_mock_mr_install()
  withr::local_options(cuplyr.memory_pool = "pool-f93x-n19", cuplyr.pool_initial = "init-f93x-n19",
                       cuplyr.memory_resource = "pool")
  withr::with_options(list(warn = 2), {
    expect_error(memory_resource_install(), "f93x-n19")
  })
  # neither value counts as given: reading the options warns about each
  w <- vapply(f93_invalid(f93_capture(cuplyr_options())), conditionMessage, "")
  expect_true(any(grepl("pool-f93x-n19", w, fixed = TRUE)))
  expect_true(any(grepl("init-f93x-n19", w, fixed = TRUE)))
  # and once reported they are given
  expect_no_warning(cuplyr_options())
})

test_that("F93x: suppress_probe_warnings() mutes other warnings but not an invalid option", {
  expect_no_warning(suppress_probe_warnings(warning("plain-f93x")))
  expect_warning(
    suppress_probe_warnings(rlang::warn("bad-f93x", class = "cuplyr_warning_invalid_option")),
    "bad-f93x", class = "cuplyr_warning_invalid_option"
  )
  expect_identical(suppress_probe_warnings({ warning("x"); 3L }), 3L)
})

test_that("F93x: suppress_probe_warnings() copes with a warning that has no muffle restart", {
  # (the condition passes on, as under suppressWarnings(); it is no error)
  res <- tryCatch(
    suppress_probe_warnings({
      signalCondition(warningCondition("no-restart-f93x"))
      7L
    }),
    warning = function(w) w,
    error = function(e) e
  )
  expect_s3_class(res, "warning")
  expect_match(conditionMessage(res), "no-restart-f93x", fixed = TRUE)
})

# if_any() probes its predicate: an invalid option read there warns once.
f93_if_any_warns_once <- function(lazy, value) {
  f93_local_clean()
  f93_forget()
  withr::local_options(cuplyr.roll_median = value)
  df <- data.frame(g = c("p", "p", "q", "q"), a = c(5, NA, 3, 1), b = c(1, 4, NA, 2))
  expected <- suppressWarnings(
    dplyr::filter(dplyr::group_by(tibble::as_tibble(df), g),
                  if_any(c(a, b), ~ .x > max(roll_median(c(1, 2, 3), 3), na.rm = TRUE)))
  )
  f93_forget()  # (the tibble run above gave the warning too)
  run <- function() {
    f93_capture(dplyr::collect(
      dplyr::filter(dplyr::group_by(tbl_gpu(df, lazy = lazy), g),
                    if_any(c(a, b), ~ .x > max(roll_median(c(1, 2, 3), 3), na.rm = TRUE)))
    ))
  }
  first <- run()
  second <- run()
  expect_length(f93_invalid(first), 1L)
  expect_length(f93_invalid(second), 0L)
  expect_equal(tibble::as_tibble(first$value), expected, ignore_attr = TRUE)
  expect_equal(tibble::as_tibble(second$value), expected, ignore_attr = TRUE)
}

test_that("F93x: an invalid option read while probing if_any() warns once (eager)", {
  skip_if_no_gpu()
  f93_if_any_warns_once(FALSE, "Exact-f93x-n26-eager")
})

test_that("F93x: an invalid option read while probing if_any() warns once (lazy)", {
  skip_if_no_gpu()
  f93_if_any_warns_once(TRUE, "Exact-f93x-n26-lazy")
})

test_that("F93x: with warn = 2, retry_on_sum_overflow() forgets the warnings it did not raise", {
  f93_local_clean()
  f93_forget()
  withr::defer(f93_forget())
  withr::local_options(cuplyr.fallback = "fb-f93x-n27", cuplyr.plan_break = "pb-f93x-n27")
  attempt <- function() {
    cuplyr_notice_mode("cuplyr.fallback")
    cuplyr_notice_mode("cuplyr.plan_break")
    1L
  }
  # both are held back while the attempt runs, then re-raised; the first one
  # raised as an error ends the loop
  err <- withr::with_options(list(warn = 2), tryCatch(
    retry_on_sum_overflow(attempt, function() stop("not reached")),
    error = function(e) e
  ))
  expect_s3_class(err, "error")
  expect_match(conditionMessage(err), "fb-f93x-n27", fixed = TRUE)
  # neither counts as given: each is reported by its next read
  expect_warning(cuplyr_notice_mode("cuplyr.fallback"), "fb-f93x-n27", fixed = TRUE,
                 class = "cuplyr_warning_invalid_option")
  expect_warning(cuplyr_notice_mode("cuplyr.plan_break"), "pb-f93x-n27", fixed = TRUE,
                 class = "cuplyr_warning_invalid_option")
  # and a normal run gives them as it re-raises, so they stay given
  f93_forget()
  got <- f93_capture(retry_on_sum_overflow(attempt, function() stop("not reached")))
  expect_length(f93_invalid(got), 2L)
  expect_no_warning(cuplyr_notice_mode("cuplyr.fallback"))
  expect_no_warning(cuplyr_notice_mode("cuplyr.plan_break"))
})

# --- one help page ---

test_that("F93: ?cuplyr-options documents every option and is the only page aliasing them", {
  root <- testthat::test_path("..", "..")
  skip_if_not(file.exists(file.path(root, "DESCRIPTION")))
  rd_file <- file.path(root, "man", "cuplyr-options.Rd")
  expect_true(file.exists(rd_file))
  skip_if_not(file.exists(rd_file))
  rd <- tools::parse_Rd(rd_file)
  tags <- vapply(rd, function(x) attr(x, "Rd_tag"), "")
  aliases <- vapply(rd[tags == "\\alias"], function(x) paste(unlist(x), collapse = ""), "")
  expect_true("cuplyr-options" %in% aliases)
  expect_true("cuplyr_options" %in% aliases)
  for (o in c(f93_user_opts, f93_internal_opts)) {
    expect_true(o %in% aliases, info = o)
  }
  txt <- paste(readLines(rd_file), collapse = "\n")
  expect_no_match(txt, "\\keyword{internal}", fixed = TRUE)
  for (e in stats::na.omit(f93_env_vars)) {
    expect_match(txt, e, fixed = TRUE, info = e)
  }
  expect_match(txt, "local_options", fixed = TRUE)
  expect_match(txt, "cuplyr_warning_invalid_option", fixed = TRUE)
  for (v in c("\"lazy\"", "\"eager\"", "\"silent\"", "\"warn\"", "\"error\"",
              "\"async\"", "\"pool\"", "\"cuda\"", "\"exact\"", "\"frollmedian\"")) {
    expect_match(txt, v, fixed = TRUE, info = v)
  }

  # no other page claims an option name as an alias
  others <- setdiff(list.files(file.path(root, "man"), pattern = "\\.Rd$", full.names = TRUE),
                    normalizePath(rd_file))
  others <- others[basename(others) != "cuplyr-options.Rd"]
  for (f in others) {
    lines <- readLines(f, warn = FALSE)
    al <- sub("^\\\\alias\\{(.*)\\}\\s*$", "\\1", grep("^\\\\alias\\{", lines, value = TRUE))
    expect_length(intersect(al, c(f93_user_opts, f93_internal_opts)), 0L)
  }

  # the behaviour pages link to it
  for (page in c("cuplyr-fallback.Rd", "gpu_memory_state.Rd", "tbl_gpu.Rd")) {
    p <- file.path(root, "man", page)
    expect_true(file.exists(p), info = page)
    if (file.exists(p)) {
      expect_match(paste(readLines(p), collapse = "\n"), "cuplyr-options", fixed = TRUE,
                   info = page)
    }
  }
})

test_that("F93: help('cuplyr-options') finds the page; NEWS mentions cuplyr_options()", {
  root <- testthat::test_path("..", "..")
  skip_if_not(file.exists(file.path(root, "DESCRIPTION")))
  # unqualified: under pkgload::load_all() this is pkgload's help() shim
  h <- help("cuplyr-options")
  expect_gt(length(h), 0L)
  news <- paste(readLines(file.path(root, "NEWS.md")), collapse = "\n")
  expect_match(news, "cuplyr_options()", fixed = TRUE)
  expect_match(news, "cuplyr_warning_invalid_option", fixed = TRUE)
})
