# Acceptance tests for #115 (and #194): a math function or arithmetic on a
# character value raises dplyr's error, at the verb, eagerly and lazily.
#
# Contract (dplyr 1.2.1): dplyr evaluates the expression in its data mask, so
# base R raises "non-numeric argument to mathematical function" (sqrt(), log(),
# exp(), abs(), floor(), ceiling(), sin(), cos(), tan(), round()),
# "non-numeric argument to binary operator" (+ - * / ^ %% %/%) or "invalid
# argument to unary operator" (-x), and dplyr wraps it: a `dplyr:::mutate_error`
# for mutate(), transmute() and the computed keys of group_by()/count()/
# distinct()/arrange(), a plain `rlang_error` for filter() and summarise(),
# each with the user's call, an "In argument: `<label>`." bullet and, on a
# grouped table with rows, an "In group 1: ..." bullet. A lazy tbl_gpu must fail when the verb is called,
# as dplyr does, not later at collect().
#
# The comparison is the whole condition: class, call, bullets, parent class and
# the full formatted message (rlang's, with the parent chain).

p115_df <- function() {
  data.frame(
    x = c(1L, 2L, 3L),
    y = c(0.5, NA, 4),
    g = c("a", "b", NA),
    k = c(1, 1, 2),
    stringsAsFactors = FALSE
  )
}

# The condition `pipeline(x)` raises at the verb (no collect()), or NULL.
p115_err_at_verb <- function(x, pipeline) {
  tryCatch(
    suppressWarnings(suppressMessages({
      pipeline(x)
      NULL
    })),
    error = function(e) e
  )
}

p115_bullets <- function(e) {
  m <- c(e$message, if (is.character(e$body)) e$body)
  stats::setNames(as.character(m), names(m))
}

p115_call <- function(e) {
  call <- e$call
  if (is.null(call)) NA_character_ else rlang::format_error_call(call)
}

# dplyr and cuplyr (eager and lazy) raise the same condition at the verb.
p115_same_error <- function(df, pipeline) {
  cpu <- p115_err_at_verb(tibble::as_tibble(df), pipeline)
  expect_true(inherits(cpu, "error"), info = "dplyr itself errors")
  if (!inherits(cpu, "error")) {
    return(invisible())
  }
  for (lazy in c(FALSE, TRUE)) {
    mode <- if (lazy) "lazy" else "eager"
    gpu <- p115_err_at_verb(tbl_gpu(df, lazy = lazy), pipeline)
    expect_true(inherits(gpu, "error"),
                info = sprintf("GPU side errors when the verb is called (%s)", mode))
    if (!inherits(gpu, "error")) next
    expect_identical(class(gpu), class(cpu),
                     info = sprintf("error class (%s): %s", mode, conditionMessage(gpu)))
    expect_identical(p115_call(gpu), p115_call(cpu), info = sprintf("error call (%s)", mode))
    expect_identical(p115_bullets(gpu), p115_bullets(cpu), info = sprintf("bullets (%s)", mode))
    expect_identical(class(gpu$parent), class(cpu$parent),
                     info = sprintf("parent class (%s)", mode))
    expect_identical(conditionMessage(gpu), conditionMessage(cpu),
                     info = sprintf("full message (%s)", mode))
  }
  invisible(cpu)
}

test_that("mutate(): each native math function of a character column is dplyr's error", {
  skip_if_no_gpu()
  df <- p115_df()
  p115_same_error(df, function(d) mutate(d, z = sqrt(g)))
  p115_same_error(df, function(d) mutate(d, z = log(g)))
  p115_same_error(df, function(d) mutate(d, z = log(g, 2)))
  p115_same_error(df, function(d) mutate(d, z = log2(g)))
  p115_same_error(df, function(d) mutate(d, z = log10(g)))
  p115_same_error(df, function(d) mutate(d, z = exp(g)))
  p115_same_error(df, function(d) mutate(d, z = abs(g)))
  p115_same_error(df, function(d) mutate(d, z = floor(g)))
  p115_same_error(df, function(d) mutate(d, z = ceiling(g)))
  p115_same_error(df, function(d) mutate(d, z = sin(g)))
  p115_same_error(df, function(d) mutate(d, z = cos(g)))
  p115_same_error(df, function(d) mutate(d, z = tan(g)))
  p115_same_error(df, function(d) mutate(d, z = round(g)))
})

test_that("mutate(): arithmetic with a character operand is dplyr's error", {
  skip_if_no_gpu()
  df <- p115_df()
  p115_same_error(df, function(d) mutate(d, z = g + 1))
  p115_same_error(df, function(d) mutate(d, z = x + g))
  p115_same_error(df, function(d) mutate(d, z = 1 - g))
  p115_same_error(df, function(d) mutate(d, z = g * y))
  p115_same_error(df, function(d) mutate(d, z = g / 2))
  p115_same_error(df, function(d) mutate(d, z = 2 / g))
  p115_same_error(df, function(d) mutate(d, z = g^2))
  p115_same_error(df, function(d) mutate(d, z = 2^g))
  p115_same_error(df, function(d) mutate(d, z = g %% 2L))
  p115_same_error(df, function(d) mutate(d, z = x %/% g))
  p115_same_error(df, function(d) mutate(d, z = -g))
  p115_same_error(df, function(d) mutate(d, z = g + g))
})

test_that("mutate(): a character literal operand is dplyr's error (#194)", {
  skip_if_no_gpu()
  df <- p115_df()
  p115_same_error(df, function(d) mutate(d, z = x + "a"))
  p115_same_error(df, function(d) mutate(d, z = "a" * y))
  p115_same_error(df, function(d) mutate(d, z = sqrt(x) + "1"))
})

test_that("mutate(): a nested or computed character operand is dplyr's error", {
  skip_if_no_gpu()
  df <- p115_df()
  p115_same_error(df, function(d) mutate(d, z = x * 2 + sqrt(g)))
  p115_same_error(df, function(d) mutate(d, z = sqrt(toupper(g))))
  p115_same_error(df, function(d) mutate(d, z = if_else(x > 1, abs(g), 1)))
  p115_same_error(df, function(d) mutate(d, z = mean(sqrt(g))))
  p115_same_error(df, function(d) mutate(d, z = cumsum(x + g)))
  # an earlier dot's character result feeds a later one
  p115_same_error(df, function(d) mutate(d, s = toupper(g), z = exp(s)))
  # the first failing dot is the one reported
  p115_same_error(df, function(d) mutate(d, a = x + 1, b = log(g), c = y * 2))
})

test_that("mutate()/transmute(): grouped, .by, rowwise and empty tables", {
  skip_if_no_gpu()
  df <- p115_df()
  p115_same_error(df, function(d) mutate(group_by(d, k), z = sqrt(g)))
  p115_same_error(df, function(d) mutate(d, z = g + 1, .by = k))
  p115_same_error(df, function(d) mutate(rowwise(d), z = abs(g)))
  p115_same_error(df, function(d) transmute(d, z = sqrt(g)))
  p115_same_error(df, function(d) transmute(group_by(d, k), z = g * 2))
  p115_same_error(df[0, ], function(d) mutate(d, z = sqrt(g)))
  p115_same_error(df[0, ], function(d) mutate(group_by(d, k), z = g + 1))
  na_df <- data.frame(x = 1:2, g = c(NA_character_, NA_character_))
  p115_same_error(na_df, function(d) mutate(d, z = sqrt(g)))
  p115_same_error(na_df, function(d) mutate(d, z = g - 1L))
})

test_that("mutate(): a lazy table fails at the verb, after other pending steps", {
  skip_if_no_gpu()
  df <- p115_df()
  p115_same_error(df, function(d) d |> filter(x > 1) |> mutate(z = sqrt(g)))
  p115_same_error(df, function(d) d |> mutate(w = x + 1) |> mutate(z = w + g))
})

test_that("filter(): math or arithmetic on a character value is dplyr's error", {
  skip_if_no_gpu()
  df <- p115_df()
  p115_same_error(df, function(d) filter(d, sqrt(g) > 1))
  p115_same_error(df, function(d) filter(d, g * 2 == 4))
  p115_same_error(df, function(d) filter(d, -g < 0))
  p115_same_error(df, function(d) filter(d, x > 1, abs(g) > 0))
  p115_same_error(df, function(d) filter(group_by(d, k), log(g) > 0))
  p115_same_error(df, function(d) filter(d, exp(g) > 1, .by = k))
  p115_same_error(df[0, ], function(d) filter(d, sqrt(g) > 1))
  # #194's reprex: arithmetic with a character literal
  p115_same_error(mtcars, function(d) filter(d, mpg + "a" > 5))
})

test_that("summarise(): math or arithmetic on a character value is dplyr's error", {
  skip_if_no_gpu()
  df <- p115_df()
  p115_same_error(df, function(d) summarise(d, z = mean(sqrt(g))))
  p115_same_error(df, function(d) summarise(d, z = sum(g + 1)))
  p115_same_error(df, function(d) summarise(d, z = max(abs(g))))
  p115_same_error(df, function(d) summarise(d, z = mean(x) + g))
  p115_same_error(df, function(d) summarise(group_by(d, k), z = mean(log(g))))
  p115_same_error(df, function(d) summarise(d, z = min(g * x), .by = k))
  p115_same_error(df, function(d) summarise(d, n = n(), z = sum(exp(g))))
  p115_same_error(df[0, ], function(d) summarise(d, z = mean(sqrt(g))))
})

test_that("group_by(), count(), distinct(), arrange(): computed keys", {
  skip_if_no_gpu()
  df <- p115_df()
  # the issue's reprex
  p115_same_error(df, function(d) group_by(d, x + 1, sqrt(g)))
  p115_same_error(df, function(d) group_by(d, key = g * 2))
  p115_same_error(df, function(d) group_by(d, k, abs(g), .add = TRUE))
  p115_same_error(df, function(d) count(d, sqrt(g)))
  p115_same_error(df, function(d) count(d, k, z = g + 1))
  p115_same_error(df, function(d) distinct(d, z = log(g)))
  p115_same_error(df, function(d) arrange(d, sqrt(g)))
  p115_same_error(df, function(d) arrange(d, x, -g))
})

test_that("numeric results computed from character columns stay native and correct", {
  skip_if_no_gpu()
  df <- data.frame(x = 1:4, g = c("1.5", "22", NA, "4"), stringsAsFactors = FALSE)
  native <- list(
    function(d) mutate(d, z = sqrt(nchar(g)), w = nchar(g) + x),
    function(d) filter(d, abs(nchar(g) - 2) < 1),
    function(d) summarise(d, z = mean(exp(nchar(g)), na.rm = TRUE)),
    function(d) mutate(d, z = paste0(g, "!"), e = g == "4", s = if_else(is.na(g), "-", g))
  )
  # (these must not take the CPU route: a fallback is an error here)
  withr::with_options(list(cuplyr.fallback = "error"), {
    for (p in native) {
      expect_same_as_dplyr(df, p)
      expect_same_as_dplyr_lazy(df, p)
    }
  })
  # as.numeric() of a string: whatever route, dplyr's values
  for (p in list(
    function(d) mutate(d, z = as.numeric(g) * 2, w = -as.numeric(g)),
    function(d) summarise(d, z = mean(sqrt(as.numeric(g)), na.rm = TRUE))
  )) {
    expect_same_as_dplyr(df, p)
    expect_same_as_dplyr_lazy(df, p)
  }
})

test_that("across(), if_any() and colwise expansions of a character column", {
  skip_if_no_gpu()
  df <- p115_df()
  p115_same_error(df, function(d) mutate(d, across(c(x, g), sqrt)))
  p115_same_error(df, function(d) mutate(d, across(where(is.character), ~ .x * 2)))
  p115_same_error(df, function(d) summarise(d, across(g, ~ mean(abs(.x)))))
  p115_same_error(df, function(d) filter(d, if_any(c(x, g), ~ .x + 1 > 2)))
  p115_same_error(df, function(d) filter(d, if_all(g, ~ log(.x) > 0)))
})

test_that("keys and weights that run on the CPU, and other operand types", {
  skip_if_no_gpu()
  df <- p115_df()
  # qnorm() has no GPU form: group_by()'s computed keys run on dplyr
  p115_same_error(df, function(d) group_by(d, qnorm(g)))
  p115_same_error(df, function(d) group_by(d, q = qnorm(g), .add = TRUE))
  p115_same_error(df, function(d) add_count(d, z = g * 2))
  p115_same_error(df, function(d) count(d, k, wt = g + 1))
  dt_df <- data.frame(
    d = as.Date(c("2024-01-01", "2024-02-01")),
    g = c("a", "b"),
    stringsAsFactors = FALSE
  )
  p115_same_error(dt_df, function(t) mutate(t, z = d + "a"))
  p115_same_error(dt_df, function(t) mutate(t, z = d - g))
})

test_that("a math function of a factor keeps dplyr's Math.factor() error", {
  skip_if_no_gpu()
  df <- data.frame(x = 1:3, f = factor(c("u", "v", "u")))
  p115_same_error(df, function(d) mutate(d, z = sqrt(f)))
  p115_same_error(df, function(d) mutate(d, z = abs(f)))
  p115_same_error(df, function(d) filter(d, log(f) > 0))
  p115_same_error(df, function(d) summarise(d, z = mean(exp(f))))
})
