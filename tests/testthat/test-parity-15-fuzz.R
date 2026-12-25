# A seeded fuzz of the filter pushdown past arrange(), rename(),
# summarise() and window mutate(). Random short lazy pipelines that end in (or
# hold) a filter must give dplyr's rows, groups and order, with the pushdown on
# and off (barrier_filter_pushdown(), internal), and the fuzz must actually
# move filters. A filter after one of its distinct() steps does not move
# (test-parity-15-barrier-pushdown.R pins that in the plan); its results must
# agree all the same.

# (dplyr is not attached under load_all())
desc <- dplyr::desc
n <- dplyr::n
min_rank <- dplyr::min_rank
row_number <- dplyr::row_number

fz15_frame <- function(n_rows = 240L) {
  set.seed(15)
  tibble::tibble(
    g = sample(c(1:6, NA), n_rows, TRUE),
    i = sample(c(-3:3, NA), n_rows, TRUE),
    s = sample(c("a", "b", "c", "é", "", NA), n_rows, TRUE),
    f = factor(sample(c("p", "q", "r", NA), n_rows, TRUE), levels = c("p", "q", "r", "unused")),
    dt = as.Date("2020-01-01") + sample(c(0:4, NA), n_rows, TRUE),
    k = sample(c(0, -0, 1.5, -1.5, NA, NaN), n_rows, TRUE),
    v = round(stats::rnorm(n_rows), 2)
  )
}

# Steps. `needs`: logical columns the step reads; `keeps`: the logical
# columns left after it (NULL: all, plus `adds`); `rename`: logical -> new
# name. `{g}` etc. are replaced by the current name of the logical column.
fz15_steps <- list(
  list(code = "arrange({v})", needs = "v"),
  list(code = "arrange(desc({s}), {k}, {i})", needs = c("s", "k", "i")),
  list(code = "group_by({g}) |> arrange({v}, .by_group = TRUE) |> ungroup()", needs = c("g", "v")),
  list(code = "arrange({f}, {dt})", needs = c("f", "dt")),
  list(code = "rename({i} = {g}, {g} = {i})", needs = c("g", "i"), swap = c("g", "i")),
  list(code = "rename(S = {s})", needs = "s", rename = c(s = "S")),
  list(code = "rename(G = {g})", needs = "g", rename = c(g = "G")),
  list(code = "ungroup() |> group_by({g}, {s}) |> summarise(v = mean({v}), n = n(), .groups = \"drop\")",
       needs = c("g", "s", "v"), keeps = c("g", "s", "v", "n")),
  list(code = "ungroup() |> group_by({g}) |> summarise(m = mean({v}), .groups = \"keep\")",
       needs = c("g", "v"), keeps = c("g", "m")),
  list(code = "ungroup() |> summarise(m = sum({v}), .by = c({s}, {f}))",
       needs = c("s", "f", "v"), keeps = c("s", "f", "m")),
  list(code = "ungroup() |> group_by({f}, {dt}) |> summarise(n = n())",
       needs = c("f", "dt"), keeps = c("f", "dt", "n")),
  list(code = "ungroup() |> group_by({k}) |> summarise(n = n(), m = mean({v}))",
       needs = c("k", "v"), keeps = c("k", "n", "m")),
  list(code = "ungroup() |> group_by({g}) |> mutate(c = cumsum({v}))", needs = c("g", "v"), adds = "c"),
  list(code = "ungroup() |> mutate(r = min_rank({v}), .by = {s})", needs = c("s", "v"), adds = "r"),
  list(code = "ungroup() |> group_by({k}) |> mutate(c = cumsum({v}))", needs = c("k", "v"), adds = "c"),
  list(code = "ungroup() |> group_by({f}, {g}) |> mutate(c = mean({v}))", needs = c("f", "g", "v"), adds = "c"),
  list(code = "ungroup() |> mutate(rn = row_number())", needs = character(), adds = "rn"),
  list(code = "distinct({g}, {s})", needs = c("g", "s"), keeps = c("g", "s")),
  list(code = "distinct({s}, {f}, .keep_all = TRUE)", needs = c("s", "f")),
  list(code = "distinct({k}, .keep_all = TRUE)", needs = "k"),
  list(code = "ungroup() |> group_by({g}) |> distinct({i})", needs = c("g", "i"), keeps = c("g", "i")),
  list(code = "mutate(w = {v} * 2)", needs = "v", adds = "w")
)

fz15_atoms <- list(
  g = c("{g} > 2L", "{g} %in% c(1L, 4L, NA)", "is.na({g})", "!({g} == 3L)", "{g} != 5L"),
  i = c("{i} >= 0L", "is.na({i}) | {i} == 2L", "{i} < 1L"),
  s = c("{s} == \"a\"", "{s} %in% c(\"b\", \"é\")", "is.na({s})", "{s} != \"\""),
  f = c("{f} == \"p\"", "{f} %in% c(\"q\", \"r\")", "is.na({f})"),
  dt = c("{dt} > as.Date(\"2020-01-02\")", "is.na({dt})"),
  # (no `1 / k > 0`: which of 0 and -0 a large GPU group keeps as its key is
  # not always the first row's, a divergence of its own; the signed-zero trap
  # is in test-parity-15-barrier-pushdown.R on small inputs)
  k = c("is.nan({k})", "{k} == 0", "is.na({k})", "{k} > 1"),
  v = c("{v} > 0", "{v} < -0.5 | {v} > 1"),
  m = c("{m} > 0", "is.na({m})"),
  n = c("{n} > 3L"),
  c = c("{c} > 0"),
  r = c("{r} <= 2L"),
  rn = c("{rn} %% 2L == 0L"),
  w = c("{w} > 1")
)

fz15_fill <- function(code, names) {
  for (col in names(names)) code <- gsub(paste0("{", col, "}"), names[[col]], code, fixed = TRUE)
  code
}

# A random filter over the available logical columns: one or two comma
# separated predicates, each one atom or two atoms joined by & or |.
fz15_filter <- function(avail, names) {
  pool <- unlist(fz15_atoms[intersect(names(fz15_atoms), avail)], use.names = FALSE)
  one <- function() {
    a <- sample(pool, 1L)
    if (stats::runif(1) < 0.3) a <- paste0("(", a, ") ", sample(c("&", "|"), 1L), " (", sample(pool, 1L), ")")
    a
  }
  preds <- vapply(seq_len(sample(1:2, 1L)), function(j) one(), "")
  paste0("filter(", fz15_fill(paste(preds, collapse = ", "), names), ")")
}

# A random pipeline: 1-3 steps, a filter after the last (and sometimes one in
# the middle). Returns the code text.
fz15_pipeline <- function() {
  avail <- c("g", "i", "s", "f", "dt", "k", "v")
  names <- stats::setNames(avail, avail)
  parts <- character()
  for (j in seq_len(sample(1:3, 1L))) {
    ok <- Filter(function(st) all(st$needs %in% avail), fz15_steps)
    st <- ok[[sample.int(length(ok), 1L)]]
    parts <- c(parts, fz15_fill(st$code, names))
    if (!is.null(st$swap)) {
      names[st$swap] <- names[rev(st$swap)]
    }
    if (!is.null(st$rename)) {
      names[names(st$rename)] <- st$rename
    }
    if (!is.null(st$keeps)) avail <- st$keeps
    if (!is.null(st$adds)) {
      avail <- union(avail, st$adds)
      names[st$adds] <- st$adds
    }
    for (new in setdiff(avail, names(names))) names[[new]] <- new
    if (stats::runif(1) < 0.25) parts <- c(parts, fz15_filter(avail, names))
  }
  parts <- c(parts, fz15_filter(avail, names))
  paste(c("d", parts), collapse = " |> ")
}

fz15_run <- function(code, d) eval(parse(text = code)[[1L]], list(d = d))

fz15_plan <- function(p) paste(utils::capture.output(show_query(p)), collapse = "\n")

test_that("random pipelines with filters past arrange/rename/summarise/window (and distinct) keep dplyr's result", {
  skip_if_no_gpu()
  df <- fz15_frame()
  lazy <- tbl_gpu(df, lazy = TRUE)
  set.seed(1515)
  cases <- 0L
  moved <- 0L
  for (case in 1:150) {
    code <- fz15_pipeline()
    want <- tryCatch(suppressWarnings(suppressMessages(fz15_run(code, df))), error = function(e) NULL)
    if (is.null(want)) next
    cases <- cases + 1L
    p <- suppressMessages(fz15_run(code, lazy))
    on <- tryCatch(collect(p), error = function(e) e)
    expect_false(inherits(on, "error"), info = paste(code, if (inherits(on, "error")) conditionMessage(on)))
    if (inherits(on, "error")) next
    expect_equal(dplyr::group_vars(p), dplyr::group_vars(want), info = code)
    expect_equal(tibble::as_tibble(on), tibble::as_tibble(want), info = code)

    old <- barrier_filter_pushdown(FALSE)
    off_plan <- tryCatch(fz15_plan(p), error = function(e) "")
    off <- tryCatch(collect(p), error = function(e) e)
    barrier_filter_pushdown(old)
    expect_false(inherits(off, "error"), info = paste("off:", code))
    if (!inherits(off, "error")) {
      expect_equal(tibble::as_tibble(off), tibble::as_tibble(want), info = paste("off:", code))
    }
    if (!identical(fz15_plan(p), off_plan)) moved <- moved + 1L
  }
  # (dplyr refuses some combinations; most run)
  expect_gt(cases, 120L)
  # the fuzz must move filters in a good share of the cases
  expect_gt(moved, 40L)
})
