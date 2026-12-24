# #375: a mutate()/transmute() of a tbl_gpu whose CPU route runs while the call
# is evaluated inside a data mask (an outer dplyr verb's argument,
# rlang::eval_tidy()) must return dplyr's result, and an error raised inside it
# must name the call as it does outside a mask. The frame of a call made from a
# data mask has itself as its parent in sys.parents(): a walk up the callers
# that follows parents must stop there.
#
# A regression loops instead of failing, so every tbl_gpu call below runs inside
# p375_limit(), an elapsed-time limit right around the call: a loop fails with
# "reached elapsed time limit" instead of hanging the suite. The limit sits
# inside any mask, so a caller that catches the error and evaluates the
# argument again (cuplyr folds a constant argument once before dplyr runs it)
# meets a fresh limit there too. A healthy call takes milliseconds.

p375_seconds <- 10

p375_limit <- function(expr, seconds = p375_seconds) {
  setTimeLimit(elapsed = seconds, transient = TRUE)
  on.exit(setTimeLimit(elapsed = Inf), add = TRUE)
  expr
}

p375_df <- function() {
  tibble::tibble(
    k = c("a", "b", "a", "b"),
    x = c(1, 2, NA, 4),
    i = c(1L, 2L, 3L, NA)
  )
}

# Functions the GPU can't run: the call runs on the CPU, through dplyr.
p375_cpu <- function(v) vapply(v, function(u) u * 2, 0)
p375_bad <- function(v) vapply(v, function(u) if (is.na(u)) stop("no missing values here") else u, 0)
p375_warn <- function(v) {
  warning("careful with ", length(v), " values")
  vapply(v, function(u) u, 0)
}

p375_is_gpu <- function(d) inherits(d, "tbl_gpu")

# The verbs under test: mutate() and transmute() with the same dot. A pipeline
# names the verb `.verb`, which p375_verb() replaces with the verb's own name:
# the verb must be called right from the mask, not through a function of ours
# (whose frame would be the call's ordinary parent).
p375_verbs <- c("mutate", "transmute")

p375_verb <- function(fn, verb) {
  body(fn) <- do.call(substitute, list(body(fn), list(.verb = as.name(verb))))
  fn
}

# Both oracle modes for one pipeline.
p375_same <- function(pipeline, df = p375_df(), info = NULL) {
  expect_same_as_dplyr(df, pipeline, info = info)
  expect_same_as_dplyr_lazy(df, pipeline, info = info)
}

test_that("#375: the issue's two calls return dplyr's result", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 2, NA))
  f <- function(v) vapply(v, function(u) u, 0)
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(df, lazy = lazy)
    mode <- if (lazy) "lazy" else "eager"
    got <- dplyr::mutate(data.frame(a = 1), n = nrow(p375_limit(collect(mutate(gt, y = f(x))))))
    expect_identical(got, data.frame(a = 1, n = 3L), info = mode)
    got <- p375_limit(rlang::eval_tidy(rlang::quo(mutate(gt, y = f(x)))))
    expect_identical(tibble::as_tibble(collect(got)),
                     tibble::tibble(x = c(1, 2, NA), y = c(1, 2, NA)), info = mode)
  }
})

test_that("#375: inside mutate() and summarise() of a data frame", {
  skip_if_no_gpu()
  for (verb in p375_verbs) {
    v <- function(fn) p375_verb(fn, verb)
    p375_same(v(function(d) {
      out <- dplyr::mutate(tibble::tibble(a = 1),
                           r = list(p375_limit(collect(.verb(d, y = p375_cpu(x))))))
      out$r[[1L]]
    }), info = paste(verb, "in mutate()"))
    p375_same(v(function(d) {
      out <- dplyr::summarise(tibble::tibble(a = 1:2),
                              r = list(p375_limit(collect(.verb(d, y = p375_cpu(x))))))
      out$r[[1L]]
    }), info = paste(verb, "in summarise()"))
    # grouped, and .by
    p375_same(v(function(d) {
      out <- dplyr::mutate(tibble::tibble(a = 1),
                           r = list(p375_limit(collect(.verb(group_by(d, k), y = p375_cpu(x) + sum(i, na.rm = TRUE))))))
      out$r[[1L]]
    }), info = paste(verb, "grouped, in mutate()"))
  }
  p375_same(function(d) {
    out <- dplyr::mutate(tibble::tibble(a = 1),
                         r = list(p375_limit(collect(mutate(d, y = p375_cpu(x), .by = k)))))
    out$r[[1L]]
  }, info = "mutate(.by) in mutate()")
  # the outer verb's own columns reach the inner call
  p375_same(function(d) {
    out <- dplyr::mutate(tibble::tibble(a = c(10, 20)),
                         r = purrr::map(a, function(s) p375_limit(collect(mutate(d, y = p375_cpu(x) + s)))))
    dplyr::bind_rows(out$r)
  }, info = "a purrr::map() closure in mutate()")
})

test_that("#375: rlang::eval_tidy() with and without data, and with()", {
  skip_if_no_gpu()
  for (verb in p375_verbs) {
    v <- function(fn) p375_verb(fn, verb)
    # (the lazy result leaves the mask unrun: collect() runs it outside)
    p375_same(v(function(d) {
      p375_limit(rlang::eval_tidy(rlang::quo(.verb(d, y = p375_cpu(x)))))
    }), info = paste(verb, "eval_tidy()"))
    p375_same(v(function(d) {
      p375_limit(rlang::eval_tidy(rlang::quo(collect(.verb(d, y = p375_cpu(x) + z))), data = list(z = 1)))
    }), info = paste(verb, "eval_tidy(data =)"))
    p375_same(v(function(d) {
      p375_limit(rlang::eval_tidy(rlang::quo(.verb(group_by(d, k), y = p375_cpu(x) + z)), data = list(z = 1)))
    }), info = paste(verb, "grouped eval_tidy(data =)"))
    p375_same(v(function(d) {
      p375_limit(with(list(z = 1), collect(.verb(d, y = p375_cpu(x) + z))))
    }), info = paste(verb, "with()"))
  }
})

test_that("#375: inside a mutate() of another tbl_gpu that runs on the CPU", {
  skip_if_no_gpu()
  outer_df <- data.frame(a = c(1L, 2L))
  for (verb in p375_verbs) {
    v <- function(fn) p375_verb(fn, verb)
    outer <- function(d) {
      if (p375_is_gpu(d)) tbl_gpu(outer_df, lazy = identical(d$exec_mode, "lazy")) else tibble::as_tibble(outer_df)
    }
    # a dot with no column of the outer table (cuplyr evaluates it once as a constant first)
    p375_same(v(function(d) {
      mutate(outer(d), n = nrow(p375_limit(collect(.verb(d, y = p375_cpu(x))))))
    }), info = paste(verb, "constant dot"))
    # a dot that reads the outer table's column
    p375_same(v(function(d) {
      mutate(outer(d), n = a + nrow(p375_limit(collect(.verb(d, y = p375_cpu(x))))))
    }), info = paste(verb, "column dot"))
    p375_same(v(function(d) {
      transmute(outer(d), n = a + sum(p375_limit(collect(.verb(d, y = p375_cpu(x))))$y, na.rm = TRUE))
    }), info = paste(verb, "in transmute()"))
  }
})

# --- errors -------------------------------------------------------------------

p375_catch <- function(expr) {
  tryCatch(
    suppressWarnings({
      out <- expr
      if (p375_is_gpu(out)) out <- collect(out)
      NULL
    }),
    error = function(e) e
  )
}

# The error `pipeline` raises on the GPU, in both modes, against dplyr's: its
# classes, its call as dplyr formats it, its message (the whole chain of
# parents), and its parent's class and call. Returns the GPU errors.
p375_same_error <- function(pipeline, df = p375_df(), info = NULL) {
  cpu <- p375_catch(pipeline(tibble::as_tibble(df)))
  expect_s3_class(cpu, "error")
  out <- list()
  for (lazy in c(FALSE, TRUE)) {
    mode <- paste(c(info, if (lazy) "lazy" else "eager"), collapse = " / ")
    gpu <- p375_catch(pipeline(tbl_gpu(df, lazy = lazy)))
    expect_s3_class(gpu, "error")
    if (!inherits(gpu, "error") || !inherits(cpu, "error")) next
    expect_identical(class(gpu), class(cpu), info = paste(mode, conditionMessage(gpu)))
    expect_identical(rlang::format_error_call(gpu$call), rlang::format_error_call(cpu$call), info = mode)
    expect_identical(conditionMessage(gpu), conditionMessage(cpu), info = mode)
    expect_identical(class(gpu$parent), class(cpu$parent), info = mode)
    expect_identical(rlang::format_error_call(gpu$parent$call), rlang::format_error_call(cpu$parent$call),
                     info = mode)
    out[[if (lazy) "lazy" else "eager"]] <- gpu
  }
  invisible(out)
}

test_that("#375: an error inside the CPU route names mutate()/transmute() in a data mask too", {
  skip_if_no_gpu()
  for (verb in p375_verbs) {
    v <- function(fn) p375_verb(fn, verb)
    # outside a mask, for the calls below to match
    plain <- p375_same_error(v(function(d) p375_limit(collect(.verb(d, y = p375_bad(x))))), info = verb)
    masked <- p375_same_error(v(function(d) {
      p375_limit(rlang::eval_tidy(rlang::quo(collect(.verb(d, y = p375_bad(x))))))
    }), info = paste(verb, "eval_tidy()"))
    # the same call as outside the mask, also where dplyr has none to compare with
    for (mode in names(plain)) {
      expect_identical(masked[[mode]]$call, plain[[mode]]$call, info = paste(verb, mode))
      expect_identical(conditionMessage(masked[[mode]]), conditionMessage(plain[[mode]]), info = paste(verb, mode))
    }
    p375_same_error(v(function(d) {
      p375_limit(rlang::eval_tidy(rlang::quo(collect(.verb(d, y = p375_bad(x) + z))), data = list(z = 1)))
    }), info = paste(verb, "eval_tidy(data =)"))
    p375_same_error(v(function(d) {
      p375_limit(with(list(z = 1), collect(.verb(d, y = p375_bad(x) + z))))
    }), info = paste(verb, "with()"))
    # nested: the outer verb's error has the inner verb's as its parent
    p375_same_error(v(function(d) {
      dplyr::mutate(tibble::tibble(a = 1), n = nrow(p375_limit(collect(.verb(d, y = p375_bad(x))))))
    }), info = paste(verb, "in mutate()"))
    p375_same_error(v(function(d) {
      dplyr::summarise(tibble::tibble(a = 1), n = nrow(p375_limit(collect(.verb(group_by(d, k), y = p375_bad(x))))))
    }), info = paste(verb, "grouped, in summarise()"))
  }
})

test_that("#375: an error inside a mutate() whose argument runs mutate() on a tbl_gpu", {
  skip_if_no_gpu()
  outer_df <- data.frame(a = c(1L, 2L))
  for (verb in p375_verbs) {
    v <- function(fn) p375_verb(fn, verb)
    outer <- function(d) {
      if (p375_is_gpu(d)) tbl_gpu(outer_df, lazy = identical(d$exec_mode, "lazy")) else tibble::as_tibble(outer_df)
    }
    # the inner call's error, wrapped by the outer call: each names its own call
    p375_same_error(v(function(d) {
      mutate(outer(d), n = a + nrow(p375_limit(collect(.verb(d, y = p375_bad(x))))))
    }), info = paste(verb, "inner error"))
    # the outer call's own error, after the inner call returned
    p375_same_error(v(function(d) {
      mutate(outer(d), n = p375_bad(a + nrow(p375_limit(collect(.verb(d, y = p375_cpu(x))))) + NA))
    }), info = paste(verb, "outer error"))
  }
})

test_that("#375: a rowwise transmute() that runs itself again names the user's call in a data mask", {
  skip_if_no_gpu()
  # (a lazy rowwise integer sum runs the pending plan, then transmute() again on
  # the computed table; the CPU route of that second call names the first)
  df <- tibble::tibble(a = c(1L, 2L, 3L), b = c(4L, 5L, 6L), x = c(1, NA, 3))
  plain <- p375_same_error(function(d) {
    p375_limit(collect(transmute(rowwise(d), s = sum(c(a, b)), y = p375_bad(x))))
  }, df = df, info = "plain")
  masked <- p375_same_error(function(d) {
    p375_limit(rlang::eval_tidy(rlang::quo(collect(transmute(rowwise(d), s = sum(c(a, b)), y = p375_bad(x))))))
  }, df = df, info = "eval_tidy()")
  for (mode in names(plain)) {
    expect_identical(conditionMessage(masked[[mode]]), conditionMessage(plain[[mode]]), info = mode)
  }
  p375_same(function(d) {
    p375_limit(rlang::eval_tidy(rlang::quo(transmute(rowwise(d), s = sum(c(a, b)), y = p375_cpu(x)))))
  }, df = df, info = "result")
})

# --- warnings -----------------------------------------------------------------

# The warnings `pipeline` signals, as their messages.
p375_warnings <- function(expr) {
  msgs <- character()
  withCallingHandlers(
    {
      out <- expr
      if (p375_is_gpu(out)) collect(out)
    },
    warning = function(w) {
      msgs[[length(msgs) + 1L]] <<- conditionMessage(w)
      invokeRestart("muffleWarning")
    }
  )
  msgs
}

# `outer_label = FALSE` leaves out the second line of each message, the outer
# verb's "In argument:" bullet (see its one use below).
p375_same_warnings <- function(pipeline, df = p375_df(), info = NULL, outer_label = TRUE) {
  cut <- function(msgs) {
    if (outer_label) return(msgs)
    vapply(strsplit(msgs, "\n"), function(l) paste(l[-2L], collapse = "\n"), "")
  }
  cpu <- cut(p375_warnings(pipeline(tibble::as_tibble(df))))
  expect_true(length(cpu) > 0L, info = paste(info, "dplyr warns"))
  for (lazy in c(FALSE, TRUE)) {
    gpu <- cut(p375_warnings(pipeline(tbl_gpu(df, lazy = lazy))))
    expect_identical(gpu, cpu, info = paste(c(info, if (lazy) "lazy" else "eager"), collapse = " / "))
  }
}

test_that("#375: a warning inside the CPU route names the call in a data mask", {
  skip_if_no_gpu()
  for (verb in p375_verbs) {
    v <- function(fn) p375_verb(fn, verb)
    p375_same_warnings(v(function(d) {
      p375_limit(rlang::eval_tidy(rlang::quo(collect(.verb(d, y = p375_warn(x))))))
    }), info = paste(verb, "eval_tidy()"))
    p375_same_warnings(v(function(d) {
      dplyr::mutate(tibble::tibble(a = 1), n = nrow(p375_limit(collect(.verb(d, y = p375_warn(x))))))
    }), info = paste(verb, "in mutate()"))
  }
})

test_that("#375: add_tally()'s min()/max(na.rm = TRUE) warning in a data mask", {
  skip_if_no_gpu()
  # dplyr's add_tally() marks its own frame for its error call, then calls
  # mutate(): called from a data mask, that frame is its own parent too
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), v = c(1, 2, NA, NaN, 5))
  tally <- function(d) add_tally(group_by(d, g), wt = v / max(v, na.rm = TRUE))
  p375_same_warnings(function(d) {
    p375_limit(rlang::eval_tidy(rlang::quo(collect(tally(d)))))
  }, df = df, info = "eval_tidy()")
  p375_same_warnings(function(d) {
    p375_limit(rlang::eval_tidy(rlang::quo(collect(add_tally(group_by(d, g), wt = v / max(v, na.rm = TRUE))))))
  }, df = df, info = "eval_tidy(), add_tally() in the mask")
  # (dplyr's outer mutate() labels its warning with the argument of the
  # mutate() that add_tally() ran inside it, the last one its warning handler
  # saw; cuplyr's add_tally() warns without running dplyr's mutate(), so the
  # outer label is the outer argument. Not a #375 matter: the rest must match.)
  p375_same_warnings(function(d) {
    dplyr::mutate(tibble::tibble(a = 1),
                  n = nrow(p375_limit(collect(add_tally(group_by(d, g), wt = v / max(v, na.rm = TRUE))))))
  }, df = df, info = "in mutate()", outer_label = FALSE)
  suppressWarnings(p375_same(function(d) {
    out <- dplyr::mutate(tibble::tibble(a = 1),
                         r = list(p375_limit(collect(add_tally(group_by(d, g), wt = v / max(v, na.rm = TRUE))))))
    out$r[[1L]]
  }, df = df, info = "result"))
})

test_that("#375: add_tally() with min()/max() in a data mask, whatever the data", {
  skip_if_no_gpu()
  # (the warning's call is looked up when the plan is built, also when no
  # group is all NA; for max() without na.rm, only a lazy plan builds one)
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), v = c(1, 2, 3, 4, 5))
  p375_same(function(d) {
    p375_limit(rlang::eval_tidy(rlang::quo(add_tally(group_by(d, g), wt = v / max(v, na.rm = TRUE)))))
  }, df = df, info = "max(na.rm = TRUE)")
  p375_same(function(d) {
    p375_limit(rlang::eval_tidy(rlang::quo(add_tally(group_by(filter(d, v > 1), g), wt = max(v)))))
  }, df = df, info = "max() after a filter()")
})

test_that("#375: in a magrittr %>% pipe", {
  skip_if_no_gpu()
  # (dplyr's re-export of magrittr's pipe: magrittr is no declared dependency)
  `%>%` <- dplyr::`%>%`
  # magrittr evaluates every step in an environment that no running frame
  # owns: the method's frame is its own parent, as from a data mask
  for (verb in p375_verbs) {
    v <- function(fn) p375_verb(fn, verb)
    p375_same(v(function(d) {
      p375_limit(d %>% .verb(y = p375_cpu(x)) %>% collect())
    }), info = paste(verb, "%>%"))
    p375_same(v(function(d) {
      p375_limit(d %>% group_by(k) %>% .verb(y = p375_cpu(x) + sum(i, na.rm = TRUE)))
    }), info = paste(verb, "grouped %>%"))
    p375_same_error(v(function(d) {
      p375_limit(d %>% .verb(y = p375_bad(x)) %>% collect())
    }), info = paste(verb, "%>% error"))
    p375_same_warnings(v(function(d) {
      p375_limit(d %>% .verb(y = p375_warn(x)) %>% collect())
    }), info = paste(verb, "%>% warning"))
  }
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), v = c(1, 2, NA, NaN, 5))
  p375_same_warnings(function(d) {
    p375_limit(d %>% group_by(g) %>% add_tally(wt = v / max(v, na.rm = TRUE)) %>% collect())
  }, df = df, info = "add_tally() %>%")
  suppressWarnings(p375_same(function(d) {
    p375_limit(d %>% group_by(g) %>% add_tally(wt = v / max(v, na.rm = TRUE)))
  }, df = df, info = "add_tally() %>% result"))
})
