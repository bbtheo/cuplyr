# Expression IR: ir_parse_quo() parses a quosure into a tree of
# ir_col()/ir_lit()/ir_call() nodes and ir_infer_type() types it. The C++
# evaluator (inst/binding/src/expr_eval.hpp) runs the elementwise calls,
# R/window.R takes the window calls.

# Node constructors ------------------------------------------------------------

# A column reference. ir_bind() adds its 0-based `index`.
ir_col <- function(name) {
  node <- list(kind = "col", name = name)
  class(node) <- c("cuplyr_ir_col", "cuplyr_ir")
  node
}

# A literal: `value` is atomic (longer than 1 only as a set, `%in%`'s right-hand
# side) or NULL. `na = TRUE` with `type = NULL` is the bare, untyped `NA`: it
# takes the type of its sibling operand later (ir_infer_type() gives FLOAT64
# when asked about it alone).
ir_lit <- function(value, type, na = FALSE) {
  node <- list(kind = "lit", value = value, type = type, na = na)
  class(node) <- c("cuplyr_ir_lit", "cuplyr_ir")
  node
}

# A function call. `op` is the canonical op name (ir_op_alias(): `ceiling` is
# "ceil"); `meta` holds what lowering needs besides the arguments (a window's
# `order_override`, `n_when`).
ir_call <- function(op, args, meta = list()) {
  node <- list(kind = "call", op = op, args = args, meta = meta)
  class(node) <- c("cuplyr_ir_call", "cuplyr_ir")
  node
}

# A vector that is a whole mutate() dot (`mutate(y = 1:5)`), only ever the top
# node: lower_mutate() uploads it as a column or, when its length doesn't fit,
# raises dplyr's own error from `quo`. `loss` is what the upload changes in a
# Date/POSIXct (timestamp_vector_loss()). The caller that records it has warned
# already, so `warned` mutes the upload's own warning, which a plan would repeat
# at every run.
ir_vec <- function(value, type, quo, name, loss = NULL) {
  structure(
    list(kind = "vec", value = value, type = type, quo = quo, name = name,
         loss = loss, warned = !is.null(loss) && loss$lossy),
    class = c("cuplyr_ir_vec", "cuplyr_ir")
  )
}

# The literal node of an evaluated R value; the logical `NA` constant is the
# untyped NA. A length other than 1 is an error unless `allow_vector` (`%in%`'s
# right-hand side), where length 0 is fine too: `x %in% numeric(0)` is FALSE for
# every row.
ir_lit_from_r <- function(value, allow_vector = FALSE) {
  if (is.null(value)) {
    return(ir_lit(value = NULL, type = NULL, na = FALSE))
  }

  # (a plain scalar comes first: it is what a constant in an expression almost
  # always is)
  if (is.atomic(value) && length(value) == 1L && is.null(attributes(value)) &&
        !(is.logical(value) && is.na(value))) {
    type <- switch(typeof(value), double = "FLOAT64", integer = "INT32", character = "STRING",
                   logical = "BOOL8", NULL)
    if (!is.null(type)) {
      return(ir_lit(value = value, type = type, na = FALSE))
    }
  }

  if (is_tbl_gpu(value)) {
    # (its length() is its column count, so it could pass for a scalar)
    stop("A tbl_gpu can't be used as a value inside an expression.", call. = FALSE)
  }

  # An integer-backed Date/POSIXct gets double storage, like an uploaded column.
  value <- timestamp_as_double(value)

  n <- length(value)

  if (n != 1) {
    if (!allow_vector) {
      # (classed so mutate()/transmute() can send a nested vector literal,
      # `x + 1:5`, to the CPU)
      stop(structure(
        class = c("cuplyr_vector_literal", "error", "condition"),
        list(message = paste0(
          "Expected a numeric scalar, but got a value of length ", n,
          ". (Vector literals are only supported on the right-hand side ",
          "of %in%.)"
        ), call = NULL)
      ))
    }
    return(ir_lit(value = value, type = gpu_type_from_r(value), na = FALSE))
  }

  if (is.logical(value) && is.na(value)) {
    return(ir_lit(value = NULL, type = NULL, na = TRUE))
  }

  ir_lit(value = value, type = gpu_type_from_r(value), na = FALSE)
}

# ir_lit_from_r() for a value an expression evaluated to. A value the GPU has no
# type for (a function, a list, a complex or POSIXlt vector) is NULL,
# "unsupported", so dplyr gives its own result or error at the verb; as a
# literal typed "UNKNOWN" it would fail when the plan runs.
ir_lit_or_unsupported <- function(value, allow_vector = FALSE) {
  # dplyr raises its size-0 error where a typeless literal would give 0 rows or
  # an all-NA column (a whole dot that is NULL is decided before the parser)
  if (is.null(value)) {
    fallback_cause("a NULL value, a size-0 vector in dplyr, which it accepts or rejects per call.")
    return(NULL)
  }
  lit <- ir_lit_from_r(value, allow_vector = allow_vector)
  if (identical(.subset2(lit, "type"), "UNKNOWN")) {
    fallback_cause("a value that is not an atomic vector the GPU can hold.")
    return(NULL)
  }
  lit
}

# Parsing: quosure -> IR, or NULL for "unsupported", the caller's CPU route ----

# The canonical op of an R function name.
ir_op_alias <- function(fn_name) {
  switch(fn_name, ceiling = "ceil", fn_name)
}

# The formals of the R function a registry op is named after (base, dplyr, stats
# or lubridate, first found; args() gives a primitive's), cached per name. NULL
# when there is no such function or it has no formals.
ir_op_formals_cache <- new.env(parent = emptyenv())
ir_op_formals <- function(fn_name) {
  cached <- ir_op_formals_cache[[fn_name]]
  if (!is.null(cached)) {
    return(if (identical(cached, NA)) NULL else cached)
  }
  fn <- get0(fn_name, envir = baseenv(), mode = "function", inherits = FALSE)
  for (ns in c("dplyr", "stats", "lubridate")) {
    if (!is.null(fn)) break
    if (requireNamespace(ns, quietly = TRUE)) {
      fn <- tryCatch(getExportedValue(ns, fn_name), error = function(e) NULL)
      if (!is.function(fn)) fn <- NULL
    }
  }
  fmls <- if (is.null(fn)) NULL else names(formals(args(fn)))
  ir_op_formals_cache[[fn_name]] <- if (is.null(fmls)) NA else fmls
  fmls
}

# TRUE iff R binds every argument of `fn_name(<args_raw>)` to the formal at its
# own position, which is how the registry loop and its parse hooks read them.
# FALSE, so that the call runs in dplyr, for a reordered name
# (`between(x, right = 3, left = 1)`), a partial one (`round(x, d = 1)`), one
# that exists only after `...` (`coalesce(x, .ptype = 0)`) and a positional
# argument R would put in `...` or reject (`round(x, 1, 2)`). Base arithmetic
# ignores names, so a reordered `-`(e2 =, e1 =) going to dplyr is only slower.
# Unnamed arguments with a fixed arity, or fewer than three, are TRUE without a
# lookup.
ir_args_bind_by_position <- function(fn_name, args_raw, arity) {
  arg_names <- names(args_raw)
  n_args <- length(args_raw)
  if (is.null(arg_names) && (n_args < 3L || !is.na(arity))) {
    return(TRUE)
  }
  fmls <- ir_op_formals(fn_name)
  if (is.null(fmls)) {
    return(is.null(arg_names) || !any(nzchar(arg_names)))
  }
  dots <- match("...", fmls)
  positional <- if (is.na(dots)) fmls else fmls[seq_len(dots - 1L)]
  if (n_args > length(positional) && !identical(dots, 1L)) {
    return(FALSE)
  }
  if (is.null(arg_names)) {
    return(TRUE)
  }
  named <- which(nzchar(arg_names))
  if (identical(dots, 1L) && is.primitive(get0(fn_name, envir = baseenv(), inherits = FALSE))) {
    # max()/min() take the data in `...` and ignore a name there (`max(x = i)`
    # is max(i)); only a formal's own name (`na.rm`) binds
    return(!any(arg_names[named] %in% fmls))
  }
  all(named <= length(positional)) && identical(unname(arg_names[named]), positional[named])
}

# TRUE iff `expr` is `.data$name` or `.data[["name"]]`.
is_data_pronoun_call <- function(expr) {
  is.call(expr) &&
    length(expr) == 3 &&
    (identical(expr[[1]], as.name("$")) || identical(expr[[1]], as.name("[["))) &&
    identical(expr[[2]], as.name(".data"))
}

# TRUE iff `expr` is `.env$name` or `.env[["name"]]`.
is_env_pronoun_call <- function(expr) {
  is.call(expr) &&
    length(expr) == 3 &&
    (identical(expr[[1]], as.name("$")) || identical(expr[[1]], as.name("[["))) &&
    identical(expr[[2]], as.name(".env"))
}

# The name a `.data`/`.env` pronoun call reads, or NULL when the syntax doesn't
# tell. dplyr evaluates a symbol subscript (`.data[[v]]`) in the data mask:
# given `env` and `schema`, `v` is read from `env` if it holds a single string
# and is no column. Any other subscript is NULL.
pronoun_call_name <- function(expr, env = NULL, schema = NULL) {
  idx <- expr[[3L]]
  if (is.character(idx)) {
    return(if (length(idx) == 1L && !is.na(idx)) idx else NULL)
  }
  if (!is.symbol(idx)) {
    return(NULL)
  }
  nm <- as.character(idx)
  if (identical(expr[[1L]], ir_dollar_sym)) {
    return(nm)
  }
  if (is.null(env) || is.null(schema) || nm %in% schema$names || nm %in% c(".data", ".env")) {
    return(NULL)
  }
  # (a missing argument or a promise that errors is NULL: dplyr reports it)
  val <- tryCatch(get0(nm, envir = env, inherits = TRUE), error = function(e) NULL)
  if (is.character(val) && length(val) == 1L && !is.na(val) && is.null(attributes(val))) val else NULL
}

# Handing user quosures back to dplyr on a CPU route: splice them directly
# (`dplyr::summarise(tbl, !!!dots, ...)`), and leave the splice as syntax in a
# call that has to be built (`!!quote(!!q)` in inject(), `quote(!!!dots)` in
# call2()). rlang's capture walks a quosure that is inlined in a call built
# first and evaluated later, and rewrites a raw `.data[[s]]` in it to the value
# of `s` in the frame evaluating the call: a cuplyr frame, not the quosure's. A
# splice hides the dots' names from the callee's argument matching, and dplyr
# checks only names written in the call. So a method whose dplyr counterpart
# checks `...` names before capturing them runs that check first, on its own
# `...`, forcing no dot: slice() (rlang::check_dots_unnamed()), transmute()
# (check_transmute_dots()), group_by(), count() and add_count()
# (check_group_by_dots(), check_regroup_dots()). One `name = !!.dots[[i]]`
# argument per dot is no alternative: it turns a spliced name into a written
# one, which dplyr may reject.

# The schema a many-dot mutate() parses against carries `.hash`, an environment
# beside `names`/`types`, so that no dot scans the whole schema: `pos` (name ->
# index of its first occurrence), `tcount` (type -> a count, positive for every
# type a column has had), `n` and `last` (the length and the last name of the
# `names` it describes). parse_mutate_dots() creates it for MUTATE_HASH_MIN dots
# or more and keeps it in step (update_schema_for_expr(), schema_hash_append()).
# A `col = NULL` dot moves the positions after it, so it drops the hash and the
# next dot that isn't NULL builds a new one. A schema without a hash is read
# with match().
#
# Every copy of the schema shares the environment, so the readers below trust it
# only for what a copy changed without it can't get wrong:
# * a copy whose `names` grew or shrank has `n != length(names)` or a last name
#   other than `last` (schema_hash_of()): no hash, match();
# * a name the hash places is checked against `names` at that index, else
#   match();
# * `tcount` only goes up, so a type it lacks no column has; one it has is a
#   "maybe".
# What it can't see is a same-length change before the last name, or a retype,
# made on a copy without it: no reader of a hashed schema may do one.
MUTATE_HASH_MIN <- 24L

# TRUE when every name can key an environment: no NA, no "", none past R's
# 10000-byte symbol limit.
names_hashable <- function(nms) {
  !anyNA(nms) && all(nzchar(nms)) && (length(nms) == 0L || max(nchar(nms, "bytes")) <= 10000L)
}

# The same for one name. One that can't is never in the environment (match()
# can't find "" either).
pos_key_ok <- function(name) {
  !is.na(name) && nzchar(name) && nchar(name, "bytes") <= 10000L
}

# A name -> index environment for `nms`, the first occurrence of a name winning
# as in match(), with room for `extra` names assigned later. One list2env()
# call, not an assign() per name.
pos_env_new <- function(nms, extra = 0L) {
  pos <- new.env(hash = TRUE, parent = emptyenv(), size = max(2L * (length(nms) + extra), 29L))
  idx <- which(!duplicated(nms))
  list2env(stats::setNames(as.list(idx), .subset(nms, idx)), envir = pos)
}

# `tcount`: the type counts of the hash this schema had before a NULL dot
# dropped columns from it (its names were hashable then); the rebuild keeps
# them.
schema_hash_new <- function(schema, tcount = NULL) {
  nms <- .subset2(schema, "names")
  schema$.hash <- NULL
  if (is.null(tcount)) {
    if (!names_hashable(nms)) {
      return(schema)
    }
    tcount <- new.env(hash = TRUE, parent = emptyenv())
    types <- as.character(unname(.subset2(schema, "types")))
    for (ty in unique(types)) assign(ty, sum(types == ty), envir = tcount)
    # (a named vector makes every append a copy of its names too)
    schema$types <- unname(.subset2(schema, "types"))
  }
  h <- new.env(hash = FALSE, parent = emptyenv())
  h$pos <- pos_env_new(nms)
  h$tcount <- tcount
  h$n <- length(nms)
  h$last <- if (length(nms) > 0L) .subset2(nms, length(nms))
  schema$.hash <- h
  schema
}

# The schema without its hash: for a copy kept or changed outside
# parse_mutate_dots()'s own loop.
schema_unhash <- function(schema) {
  if (!is.null(.subset2(schema, ".hash"))) schema$.hash <- NULL
  schema
}

# The hash of `schema` when it describes `schema$names` (see above), else NULL.
schema_hash_of <- function(schema) {
  h <- .subset2(schema, ".hash")
  if (is.null(h)) return(NULL)
  nms <- .subset2(schema, "names")
  n <- length(nms)
  if (h[["n"]] != n || (n > 0L && !identical(.subset2(nms, n), h[["last"]]))) NULL else h
}

# Keep a schema's hash in step with `names`/`types`: a column takes type `type`,
# or a column `name` of `type` was just appended. No-ops without a hash.
schema_hash_retype <- function(schema, idx, type) {
  h <- .subset2(schema, ".hash")
  if (is.null(h)) return(invisible())
  tcount <- h[["tcount"]]
  type <- as.character(unname(type))
  # (no decrement for the old type: a count only goes up)
  tcount[[type]] <- (tcount[[type]] %||% 0L) + 1L
  invisible()
}

schema_hash_append <- function(schema, name, type) {
  h <- .subset2(schema, ".hash")
  if (is.null(h)) return(invisible())
  n <- length(.subset2(schema, "names"))
  # (a name that can't key it is looked up with match(), ir_schema_pos())
  if (pos_key_ok(name)) assign(name, n, envir = h[["pos"]])
  h$n <- n
  h$last <- .subset2(.subset2(schema, "names"), n)
  tcount <- h[["tcount"]]
  type <- as.character(unname(type))
  tcount[[type]] <- (tcount[[type]] %||% 0L) + 1L
  invisible()
}

# `name`'s index in a name -> index environment (NA if absent).
ir_pos_lookup <- function(pos, name) {
  if (!pos_key_ok(name)) return(NA_integer_)
  idx <- pos[[name]]
  if (is.null(idx)) NA_integer_ else idx
}

# The index of `name` in `schema$names` (NA if there is none), like match().
ir_schema_pos <- function(schema, name) {
  nms <- .subset2(schema, "names")
  h <- schema_hash_of(schema)
  if (is.null(h) || !pos_key_ok(name)) {
    return(match(name, nms))
  }
  idx <- h[["pos"]][[name]]
  if (is.null(idx)) {
    return(NA_integer_)
  }
  # (an index another copy of the schema wrote: check it)
  at <- if (idx <= length(nms)) .subset2(nms, idx) else NA_character_
  if (!is.na(at) && at == name) idx else match(name, nms)
}

# Does any column of `schema` have GPU type `type`? (With a hash, TRUE may mean
# "once had", see above.)
ir_schema_has_type <- function(schema, type) {
  h <- schema_hash_of(schema)
  if (is.null(h)) {
    return(match(type, .subset2(schema, "types"), 0L) > 0L)
  }
  n <- h[["tcount"]][[type]]
  !is.null(n) && n > 0L
}

# Does any column of `schema` have one of the timestamp types? (As above.)
ir_schema_has_timestamp <- function(schema) {
  h <- schema_hash_of(schema)
  if (is.null(h)) {
    return(any(match(.subset2(schema, "types"), cuplyr_timestamp_types, 0L) > 0L))
  }
  tcount <- h[["tcount"]]
  for (ty in cuplyr_timestamp_types) {
    n <- tcount[[ty]]
    if (!is.null(n) && n > 0L) return(TRUE)
  }
  FALSE
}

# TRUE only when the call in `quo` provably reads a column, by the second
# shortcut of expr_has_column_ref(); FALSE means "ask expr_has_column_ref()".
quo_reads_column_fast <- function(quo, schema) {
  if (!inherits(quo, "quosure") || !is.call(.subset2(quo, 2L))) {
    return(FALSE)
  }
  !any(match(ir_pronoun_syntax_names, all.names(.subset2(quo, 2L)), 0L) > 0L) &&
    if (is.null(.subset2(schema, ".hash"))) {
      any(match(all.vars(.subset2(quo, 2L)), .subset2(schema, "names"), 0L) > 0L)
    } else {
      found <- FALSE
      for (v in all.vars(.subset2(quo, 2L))) {
        if (!is.na(ir_schema_pos(schema, v))) {
          found <- TRUE
          break
        }
      }
      found
    }
}
ir_pronoun_syntax_names <- c(".data", ".env", "function", "~", "$", "@")

# TRUE iff `expr` reads a column of `schema`, so that it can't be
# constant-folded. A `.data` reference always counts, even to a missing column:
# the caller falls back and dplyr reports it.
expr_has_column_ref <- function(expr, schema) {
  # Two exact shortcuts for a call, from C walks of the names in it:
  # - with no column name and no `.data` among them, the walk finds nothing;
  # - without the syntax the walk treats specially (ir_pronoun_syntax_names: a
  #   pronoun, a lambda, a `$` whose right side is a field), a non-head symbol
  #   that is a column is what it finds.
  if (is.call(expr)) {
    nm <- all.names(expr)
    if (!any(nm %in% schema$names) && !".data" %in% nm) {
      return(FALSE)
    }
    if (!any(ir_pronoun_syntax_names %in% nm) && any(all.vars(expr) %in% schema$names)) {
      return(TRUE)
    }
  }
  expr_has_column_ref_walk(expr, schema)
}

# TRUE iff `expr` evaluates a symbol that is no column of `schema`, not
# `.data`/`.env`, and bound nowhere from `env` up: dplyr's "object not found".
# Not evaluated here, so not walked: function literals, formulas, `quote()`-like
# calls, `pkg::name` operands and the right side of `$`/`@`. A call head is a
# function lookup; an embedded quosure has its own environment. The walk is
# syntactic, so a name bound while the expression runs (`{ v <- f(); v }`) or
# never reached (`TRUE || nope`) counts too: ask only once the expression has
# failed.
expr_has_unbound_symbol <- function(expr, env, schema) {
  unevaluated <- c("function", "~", "quote", "bquote", "expression", "substitute", "::", ":::")
  walk <- function(e, env) {
    if (rlang::is_missing(e)) {
      return(FALSE)
    }
    if (is.symbol(e)) {
      nm <- as.character(e)
      return(!(nm %in% c(schema$names, ".data", ".env")) && !exists(nm, envir = env, inherits = TRUE))
    }
    if (rlang::is_quosure(e)) {
      return(walk(rlang::quo_get_expr(e), rlang::quo_get_env(e)))
    }
    if (!is.call(e)) {
      return(FALSE)
    }
    parts <- unclass(as.list(e))
    head <- parts[[1L]]
    if (is.symbol(head)) {
      if (as.character(head) %in% unevaluated) {
        return(FALSE)
      }
      if (as.character(head) %in% c("$", "@")) {
        return(length(parts) > 1L && walk(parts[[2L]], env))
      }
      parts <- parts[-1L]
    }
    for (i in seq_along(parts)) {
      if (walk(parts[[i]], env)) {
        return(TRUE)
      }
    }
    FALSE
  }
  walk(expr, env)
}

# The recursive walk behind expr_has_column_ref().
expr_has_column_ref_walk <- function(expr, schema) {
  # (the empty slot of `x[, 1]` is the missing-argument sentinel: is.symbol() on
  # it would error)
  if (rlang::is_missing(expr)) {
    return(FALSE)
  }
  if (is.symbol(expr)) {
    return(as.character(expr) %in% schema$names)
  }
  if (is_data_pronoun_call(expr)) {
    return(TRUE)
  }
  # `.env$b` reads the environment even when a column is named b.
  if (is_env_pronoun_call(expr)) {
    # the `[[` subscript is evaluated in the mask: `.env[[nm]]` with a column
    # `nm` reads that column
    if (identical(expr[[1L]], as.name("[[")) && !is.character(expr[[3L]])) {
      return(expr_has_column_ref_walk(expr[[3L]], schema))
    }
    return(FALSE)
  }
  # A quosure embedded in the tree (`{{ arg }}`, `!!quo`) is a `~` call to R:
  # look through it.
  if (rlang::is_quosure(expr)) {
    return(expr_has_column_ref_walk(rlang::quo_get_expr(expr), schema))
  }
  if (is.call(expr)) {
    # unclass(): the subsetting below must not dispatch on a formula-like
    # class, whose `[` method would force a missing-argument element.
    parts <- unclass(as.list(expr))
    # A head symbol is looked up as a function, so a column of that name (`c`)
    # is not read.
    if (is.symbol(parts[[1]])) {
      # `obj$field` / `obj@slot` evaluate `obj` only
      if (length(parts) > 1L && (identical(parts[[1L]], as.name("$")) || identical(parts[[1L]], as.name("@")))) {
        return(expr_has_column_ref_walk(parts[[2L]], schema))
      }
      parts <- parts[-1]
    }
    return(any(vapply(parts, expr_has_column_ref_walk, logical(1), schema = schema)))
  }
  FALSE
}

# Impure column-free calls -----------------------------------------------------
#
# dplyr evaluates a dot once per group, so a column-free call in it (`bump()`,
# `runif(1)`) gives each group its own value, where the parser evaluates it once
# and broadcasts the value. That is the same only for a deterministic call
# without side effects. It is decided here from the syntax alone: a column-free
# call is PURE iff its head resolves, in the dot's environment, to the canonical
# function of an allowlisted name (ir_canonical_fns()). A call that reads a
# column is never folded, so its head does not matter. An S3 method or an active
# binding behind an allowlisted name can hide a side effect.

# Heads that are syntax: their contents are checked, the node itself is not.
# (The lambda of an inlined `.fns` never reaches this: ir_impure_walk_fns()
# walks its body with its formals bound.)
ir_transparent_heads <- c("(", "{", "~", "function", "if")

# Allowlisted names besides the registry ops, the foldable window functions and
# what the native `.cols` resolver accepts (ir_pure_names()). Criteria: the same
# output for the same input; no reading of the RNG, the clock, options, the file
# system, the data mask or the calling frame; no side effects; no calling of a
# function it is given (sapply(), do.call(), with_order(), all.equal() with its
# `formatFUN`), which the walk can't see. across()/if_any()/if_all() are here
# because the expansion inlines their `.fns` (ir_across_fns_root()), where()
# because dplyr too calls its predicate once per column. `getOption` (options),
# `Sys.Date`/`today` (the clock) and `format` (digits/scipen/OutDec) do NOT meet
# the criteria and stay as they are. A new name needs its real function
# reachable by ir_canonical_fns(), and one that can return a string stays off: a
# fold to a string reaches native ops that don't guard a string operand (outside
# ir_native_arg_types and ir_string_checked_ops, e.g. nchar()).
ir_pure_extra_names <- c(
  # constructors, subsetting, shape
  "c", ":", "seq", "seq_len", "seq_along", "rep", "rep_len", "rev", "sort", "order", "unique",
  "length", "lengths", "nrow", "ncol", "names", "levels", "nlevels", "$", "[[", "[", "list", "numeric",
  "integer", "character", "logical", "which", "any", "all", "diff", "setNames", "is.null",
  "head", "tail", "match", "unlist", "as.vector", "append", "union", "intersect", "setdiff",
  "is.element", "format", "getOption", "suppressWarnings", "suppressMessages",
  # coercion
  "as.numeric", "as.integer", "as.double", "as.character", "as.logical", "as.factor", "factor",
  "as.Date", "as.POSIXct", "ISOdate", "ISOdatetime", "Sys.Date",
  # math and summaries
  "max", "min", "sum", "mean", "median", "quantile", "range", "prod", "sd", "var", "cor", "cov",
  "pmin", "pmax", "abs", "sqrt", "exp", "log", "log1p", "expm1", "floor", "ceiling", "trunc",
  "round", "signif", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
  "cumsum", "cumprod", "cummax", "cummin", "xor", "isTRUE", "isFALSE", "is.finite",
  "is.infinite", "is.numeric", "is.character", "is.logical", "is.na", "is.nan",
  "%in%", "%%", "%/%", "&&", "||", "!", "&", "|",
  # strings
  "paste", "paste0", "sprintf", "nchar", "toupper", "tolower", "substr", "substring", "grep",
  # control
  "ifelse", "identity", "if_else", "switch", "case_when", "case_match", "recode", "coalesce", "between",
  "na_if", "desc", "order_by", "recode_values", "replace_values", "when_all", "when_any",
  # dplyr context and column-wise helpers (their column selections are skipped)
  "n", "cur_group_id", "cur_group", "cur_group_rows", "cur_data", "cur_data_all", "cur_column",
  "row_number", "min_rank", "dense_rank", "percent_rank", "cume_dist", "ntile", "lag", "lead",
  "across", "if_any", "if_all", "c_across", "pick",
  # tidyselect helpers (in `.cols`)
  "everything", "last_col", "starts_with", "ends_with", "contains", "matches", "num_range",
  "all_of", "any_of", "one_of", "where", "group_cols",
  # lubridate parsers and constructors
  "ymd", "ydm", "mdy", "myd", "dmy", "dym", "ymd_hms", "ymd_hm", "ymd_h", "mdy_hms", "dmy_hms",
  "make_date", "make_datetime", "days", "weeks", "months", "years", "hours", "minutes",
  "seconds", "period", "duration", "ddays", "dweeks", "dhours", "dminutes", "dseconds",
  "today", "as_date", "as_datetime",
  # stats distribution functions d/p/q (never r*)
  paste0(rep(c("d", "p", "q"), each = 19L),
         c("norm", "t", "chisq", "f", "binom", "pois", "exp", "gamma", "beta", "unif", "lnorm",
           "geom", "hyper", "nbinom", "logis", "cauchy", "weibull", "signrank", "wilcox")),
  "ptukey", "qtukey",
  # base math
  "sign", "gamma", "lgamma", "digamma", "trigamma", "beta", "lbeta", "choose", "lchoose",
  "factorial", "lfactorial",
  # helpers
  "identical", "NROW", "NCOL", "seq.int", "is.data.frame", "is.list"
)

# The canonical functions of a pure name: base's, then the exports of the
# namespaces below. Only loaded namespaces are consulted: an unloaded one is not
# where the environment found the function, and looking there must not load
# lubridate or data.table as a side effect. The answer is memoised per name with
# the namespaces that were not loaded then, and holds until one of them loads.
ir_canonical_memo <- new.env(parent = emptyenv())
ir_canonical_namespaces <- c("dplyr", "stats", "lubridate", "utils", "methods", "data.table", "cuplyr",
                             "tidyselect")
ir_canonical_fns <- function(name) {
  hit <- ir_canonical_memo[[name]]
  if (!is.null(hit)) {
    fresh <- TRUE
    for (ns in hit$unloaded) {
      if (isNamespaceLoaded(ns)) {
        fresh <- FALSE
        break
      }
    }
    if (fresh) {
      return(hit$fns)
    }
  }
  fns <- list()
  base_fn <- get0(name, envir = baseenv(), mode = "function", inherits = FALSE)
  if (!is.null(base_fn)) fns[[1L]] <- base_fn
  unloaded <- character()
  for (ns in ir_canonical_namespaces) {
    if (!isNamespaceLoaded(ns)) {
      unloaded <- c(unloaded, ns)
      next
    }
    fn <- tryCatch(getExportedValue(ns, name), error = function(e) NULL)
    if (is.function(fn)) fns[[length(fns) + 1L]] <- fn
  }
  ir_canonical_memo[[name]] <- list(fns = fns, unloaded = unloaded)
  fns
}

# dplyr recognises across()/if_any()/if_all()/pick() by name and tidyselect
# supplies its helpers to a selection, so these work with neither package
# attached. n(), cur_*() and c_across() must resolve, or dplyr itself fails;
# taking them as pure then changes nothing.
ir_mask_provided_names <- c("n", "cur_group_id", "cur_group", "cur_group_rows", "cur_data",
                            "cur_data_all", "cur_column", "across", "if_any", "if_all",
                            "c_across", "pick", "everything", "last_col", "starts_with",
                            "ends_with", "contains", "matches", "num_range", "all_of",
                            "any_of", "one_of", "where", "group_cols")

# TRUE iff the function `name` (from namespace `pkg`, or looked up from `env`
# when `pkg` is NULL) is an allowlisted pure function.
ir_head_is_pure <- function(name, env, pkg = NULL) {
  if (!name %in% ir_pure_names()) {
    return(FALSE)
  }
  fn <- if (is.null(pkg)) {
    get0(name, envir = env, mode = "function")
  } else {
    tryCatch(getExportedValue(pkg, name), error = function(e) NULL)
  }
  if (is.null(fn)) {
    # (see ir_mask_provided_names)
    return(is.null(pkg) && name %in% ir_mask_provided_names)
  }
  for (canon in ir_canonical_fns(name)) {
    if (identical(fn, canon)) {
      return(TRUE)
    }
  }
  FALSE
}

# (built once: the registry is fixed at load time) What the native `.cols`
# resolver (selection_is_type_only(), R/select.R) accepts is pure, so that
# `where(~ is.double(.x))` or `any_of(colnames(lk))` stays native. with_order()
# calls its `fun`: not pure.
ir_pure_names_cache <- new.env(parent = emptyenv())
ir_pure_names <- function() {
  cached <- ir_pure_names_cache$names
  if (is.null(cached)) {
    cached <- unique(c(set_diff(names(ir_call_registry), ir_internal_ops), "ceiling",
                       ir_foldable_window_fns, ir_pure_extra_names,
                       set_diff(ir_pre_registry_fns, c(".cuplyr_rw", "with_order")),
                       base_type_test_names, "inherits", name_builder_fns))
    ir_pure_names_cache$names <- cached
  }
  cached
}

# The formals a `.fns` lambda binds when the across() expansion inlines it
# (parse_single_fn()): `.x` and `.` of a one-sided formula
# (across_formula_inlinable()), or the one formal of a function literal without
# return(). NULL for anything else. Inlined, `f(.x)` becomes `f(<column>)`,
# which the parser never folds, so the names stand for a column. That holds only
# for the `.fns` of an across()/if_any()/if_all() that is a whole dot. Anywhere
# else (the `.x` of a two-sided `cond ~ value`, a function literal passed to
# with_order(), a nested across()) they are ordinary variables, and a call over
# them is column-free and checked.
ir_inlined_lambda_formals <- function(fn) {
  if (is_formula_expr(fn)) {
    return(if (across_formula_inlinable(fn)) c(".x", ".") else NULL)
  }
  if (is_lambda_expr(fn) && length(fn[[2L]]) == 1L && !"return" %in% all.names(fn[[3L]])) {
    return(names(fn[[2L]]))
  }
  NULL
}

# For a dot that is an across()/if_any()/if_all() call whose lambdas the
# expansion inlines: the call matched to its prototype and the position of
# `.fns` in it. NULL for any other dot, among them the calls that go to dplyr
# whole: a named across(), extra `...` arguments, a `.unpack`.
ir_across_fns_root <- function(expr, named) {
  fn <- call_head_name(expr)
  if (is.null(fn) || !fn %in% c("across", "if_any", "if_all") || (named && fn == "across")) {
    return(NULL)
  }
  across <- fn == "across"
  matched <- tryCatch(rlang::call_match(expr, if (across) across_proto else if_any_all_proto,
                                        defaults = FALSE),
                      error = function(e) NULL)
  if (is.null(matched)) {
    return(NULL)
  }
  arg_names <- names(matched) %||% character(length(matched))
  if (!all(arg_names[-1L] %in% c(".cols", ".fns", ".names", if (across) ".unpack")) ||
      (across && ".unpack" %in% arg_names && !identical(matched$.unpack, FALSE))) {
    return(NULL)
  }
  fns_at <- match(".fns", arg_names)
  if (is.na(fns_at)) {
    return(NULL)
  }
  list(call = matched, fns_at = fns_at)
}

# One bottom-up walk of `expr` (in `env`): returns 2 when the subtree reads a
# column (`cols`), 1 when it reads only `formals` (those of an enclosing inlined
# `.fns` lambda), else 0, and sets `st$impure` when a call that reads neither
# and whose head is not pure turns up. `fns_at` are the positions of `expr`'s
# arguments that are `.fns` (ir_impure_walk_fns()). The `.cols` of across() is
# walked like any argument: a CPU exit after the expansion hands dplyr the
# original call, which evaluates it again. pick() and c_across() count as
# reading a column, unwalked: they send the call to dplyr before cuplyr
# evaluates their selection. Known limit: the default arguments of a `function`
# literal are not walked.
ir_impure_walk <- function(expr, env, cols, st, formals = character(), fns_at = integer()) {
  if (st$impure) {
    return(2L)
  }
  if (is.symbol(expr)) {
    nm <- as.character(expr)
    return(if (nm %in% formals) 1L else if (nm %in% cols) 2L else 0L)
  }
  if (inherits(expr, "quosure")) {
    if (rlang::quo_is_missing(expr)) {
      return(0L)
    }
    return(ir_impure_walk(rlang::quo_get_expr(expr), rlang::quo_get_env(expr), cols, st, formals))
  }
  if (!is.call(expr)) {
    return(0L)
  }
  if (is_data_pronoun_call(expr)) {
    return(2L)
  }
  if (is_env_pronoun_call(expr)) {
    if (identical(expr[[1L]], as.name("[[")) && !is.character(expr[[3L]])) {
      return(ir_impure_walk(expr[[3L]], env, cols, st, formals))
    }
    return(0L)
  }
  # `pkg::fn` as an argument names a function; it is not a call of one
  if (length(expr) == 3L && (identical(expr[[1L]], as.name("::")) || identical(expr[[1L]], as.name(":::")))) {
    return(0L)
  }
  parts <- unclass(as.list(expr))
  head <- parts[[1L]]
  head_name <- NULL
  head_pkg <- NULL
  if (is.symbol(head)) {
    head_name <- as.character(head)
  } else if (is.call(head) && length(head) == 3L && is.symbol(head[[3L]]) &&
             (identical(head[[1L]], as.name("::")) || identical(head[[1L]], as.name(":::"))) &&
             (is.symbol(head[[2L]]) || is.character(head[[2L]]))) {
    head_name <- as.character(head[[3L]])
    head_pkg <- as.character(head[[2L]])
  }
  reads <- 0L
  if (is.null(head_name)) {
    # `obj$fn()`, a function literal or an injected function object
    if (is.call(head)) {
      reads <- ir_impure_walk(head, env, cols, st, formals)
    }
  }
  if (!is.null(head_name) && head_name %in% c("pick", "c_across")) {
    # reads columns, and sends the call to dplyr whole (deferred_fallback_fns)
    return(2L)
  }
  for (i in seq_along(parts)[-1L]) {
    if (identical(parts[[i]], quote(expr = ))) {
      next
    }
    reads <- max(reads, if (length(fns_at) > 0L && i %in% fns_at) {
      ir_impure_walk_fns(parts[[i]], env, cols, st, formals)
    } else {
      ir_impure_walk(parts[[i]], env, cols, st, formals)
    })
    if (st$impure) {
      return(2L)
    }
  }
  if (!is.null(head_name) && head_name %in% ir_transparent_heads && is.null(head_pkg)) {
    # syntax: the node is not a call to check
    return(reads)
  }
  if (reads == 0L && (is.null(head_name) || !ir_head_is_pure(head_name, env, head_pkg))) {
    st$impure <- TRUE
    st$call <- expr
  }
  reads
}

# Walk one `.fns` argument (or one element of a `list()` of them) as
# parse_across_fns() reads it: a quosure is looked through, an inlined lambda's
# body is walked with its formals bound, a `list()`'s elements are `.fns`
# themselves, and a value (a name, `pkg::fn`, `make_fn()`) is an expression.
ir_impure_walk_fns <- function(fns, env, cols, st, formals) {
  if (inherits(fns, "quosure")) {
    if (rlang::quo_is_missing(fns)) {
      return(0L)
    }
    return(ir_impure_walk_fns(rlang::quo_get_expr(fns), rlang::quo_get_env(fns), cols, st, formals))
  }
  bound <- ir_inlined_lambda_formals(fns)
  if (!is.null(bound)) {
    body <- if (is_formula_expr(fns)) fns[[2L]] else fns[[3L]]
    reads <- ir_impure_walk(body, env, cols, st, c(formals, bound))
    # the lambda reads a column only through a name that is not its own formal
    return(if (reads < 2L) 0L else reads)
  }
  if (identical(call_head_name(fns), "list")) {
    return(ir_impure_walk(fns, env, cols, st, formals, fns_at = seq_along(fns)[-1L]))
  }
  ir_impure_walk(fns, env, cols, st, formals)
}

# TRUE only when every call in `expr` has a column among its arguments, directly
# or through a call that has one, so that ir_impure_walk() has nothing to
# report. Anything this does not see through is FALSE (the walk then decides): a
# head that is not a symbol, `$`/`[[`/`::`/`:::` heads, `~` and `function` heads
# (the walk scores a lambda's formals apart from the columns), a non-call root.
ir_impure_none <- function(expr, cols) {
  if (!is.call(expr)) {
    return(FALSE)
  }
  head <- .subset2(expr, 1L)
  if (!is.symbol(head) || identical(head, ir_sym_dollar) || identical(head, ir_sym_bracket2) ||
        identical(head, ir_sym_colon2) || identical(head, ir_sym_colon3) ||
        identical(head, ir_sym_tilde) || identical(head, ir_sym_function)) {
    return(FALSE)
  }
  reads <- FALSE
  for (i in seq_along(expr)[-1L]) {
    # (not assigned: an empty argument, as in `x[, 1]`, is the missing arg)
    if (is.symbol(.subset2(expr, i))) {
      if (match(as.character(.subset2(expr, i)), cols, 0L) > 0L) reads <- TRUE
    } else if (is.call(.subset2(expr, i))) {
      # (an embedded quosure has its own env and length(): the walk's)
      if (is.object(.subset2(expr, i)) || !ir_impure_none(.subset2(expr, i), cols)) {
        return(FALSE)
      }
      reads <- TRUE
    }
  }
  reads
}
ir_sym_dollar <- as.name("$")
ir_sym_bracket2 <- as.name("[[")
ir_sym_tilde <- as.name("~")
ir_sym_function <- as.name("function")

# The text of the first dot that contains a column-free call whose head is not
# known to be pure, or NULL. Evaluates nothing. `grouped` only words the text.
impure_const_call_text <- function(dots, schema, grouped = TRUE) {
  cols <- .subset2(schema, "names")
  st <- NULL
  dot_names <- NULL
  for (i in seq_along(dots)) {
    dot <- dots[[i]]
    # (every call in the dot reads a column: nothing to walk for)
    if (inherits(dot, "quosure") && ir_impure_none(.subset2(dot, 2L), cols)) {
      next
    }
    if (is.null(st)) {
      st <- new.env(parent = emptyenv())
      st$impure <- FALSE
      dot_names <- names(dots) %||% character(length(dots))
    }
    root <- NULL
    if (rlang::is_quosure(dot) && !rlang::quo_is_missing(dot)) {
      root <- ir_across_fns_root(rlang::quo_get_expr(dot), named = !is.na(dot_names[i]) && nzchar(dot_names[i]))
    }
    if (is.null(root)) {
      ir_impure_walk(dot, NULL, cols, st)
    } else {
      ir_impure_walk(root$call, rlang::quo_get_env(dot), cols, st, fns_at = root$fns_at)
    }
    if (st$impure) {
      one_line <- function(x) trimws(gsub("\\s+", " ", paste(x, collapse = " ")))
      # (the dot is the notice's `expr`; the reason names the call in it)
      return(structure(
        sprintf("`%s` is not known to be pure, and dplyr evaluates it %s.",
                substr(one_line(deparse(st$call)), 1L, 40L),
                if (grouped) "once per group" else "exactly once"),
        expr = notice_expr_text(dot)
      ))
    }
  }
  NULL
}

# Evaluate a column-free expression to fold it (`value` is a promise, forced
# inside the handlers). Returns `list(value = )`; NULL when it raised
# (`list(error = )` with `keep_error`); or `list(declined = TRUE)` when it
# raised a plain warning and the verb call has screened its dots
# (fallback_is_screened(): every column-free call in them is pure, so none runs
# twice): dplyr then evaluates the call and raises its own warning, per group.
# Where the screen did not run, the fold keeps its one evaluation and its
# warning. A classed warning passes through, as dplyr's rerun would not repeat
# cuplyr_opt_warn()'s once-only one the same way. `$value` of the result is the
# folded value or NULL, whichever way it ended.
ir_fold_eval <- function(value, keep_error = FALSE) {
  tryCatch(
    withCallingHandlers(
      list(value = value),
      warning = function(w) {
        if (identical(class(w), ir_plain_warning_class) && fallback_is_screened()) {
          stop(ir_fold_declined)
        }
      }
    ),
    cuplyr_fold_declined = function(cnd) list(declined = TRUE),
    error = function(e) if (keep_error) list(error = e)
  )
}
ir_plain_warning_class <- c("simpleWarning", "warning", "condition")
ir_fold_declined <- structure(class = c("cuplyr_fold_declined", "condition"),
                              list(message = "", call = NULL))

# The cause a declined fold records where the parse gives the call up.
ir_fold_declined_text <- paste0(
  "it raised a warning when evaluated once; dplyr evaluates it per group and reports the warning."
)

# User functions that shadow a native op ---------------------------------------
#
# dplyr finds a call head by R's function lookup from the quosure's env, so a
# local or global `abs()` wins over base's. The IR maps a call by its NAME, so
# every expression-taking verb first screens the user's dots
# (shadow_screen_text()): when the head of any call resolves to a function that
# is none of the name's canonical ones, the whole call runs in dplyr. `pkg::fn`
# is resolved as written (`stats::lag` is not `dplyr::lag`).

# Functions of another package with the name of a native op but other semantics:
# not the native op, though ir_canonical_fns() (purity) lists them. data.table's
# `second()` is integer seconds, its `between()`/`first()`/`last()` differ from
# dplyr's; `stats::lag()` is a time-series shift.
ir_shadow_homonyms <- list(
  stats = "lag",
  data.table = c("between", "first", "last", "hour", "isoweek", "isoyear", "mday", "minute",
                 "month", "quarter", "second", "wday", "week", "yday", "year")
)
ir_shadow_homonym_names <- unlist(ir_shadow_homonyms, use.names = FALSE)
ir_shadow_homonym_set <- list2env(stats::setNames(as.list(rep(TRUE, length(ir_shadow_homonym_names))),
                                                  ir_shadow_homonym_names))

# ir_canonical_fns() minus the homonyms, memoised with the list it was made
# from, so it is as fresh.
ir_native_memo <- new.env(parent = emptyenv())
ir_native_canonical_fns <- function(name) {
  fns <- ir_canonical_fns(name)
  if (is.null(ir_shadow_homonym_set[[name]])) {
    return(fns)
  }
  hit <- ir_native_memo[[name]]
  if (!is.null(hit) && identical(hit$from, fns)) {
    return(hit$native)
  }
  native <- fns
  for (pkg in names(ir_shadow_homonyms)) {
    if (name %in% ir_shadow_homonyms[[pkg]] && isNamespaceLoaded(pkg)) {
      other <- tryCatch(getExportedValue(pkg, name), error = function(e) NULL)
      native <- native[!vapply(native, identical, logical(1), other)]
    }
  }
  ir_native_memo[[name]] <- list(from = fns, native = native)
  native
}

# TRUE iff the head `name` (of namespace `pkg`, or looked up from `env` when
# `pkg` is NULL) is a function that is none of the native canonical ones of
# `name`. Not a shadow: a name that is neither in ir_pure_names() nor has a
# canonical function (a user's `myfun`), and a bare head that does not resolve
# (dplyr fails, or the mask provides it). A `pkg::fn` is the export only, a
# `pkg:::fn` the namespace without its imports; one that does not resolve is a
# shadow: dplyr raises its error.
ir_head_is_shadowed <- function(name, env, pkg = NULL, triple = FALSE) {
  fn <- if (is.null(pkg)) {
    get0(name, envir = env, mode = "function")
  } else if (triple) {
    tryCatch(get(name, envir = asNamespace(pkg), inherits = FALSE), error = function(e) NULL)
  } else {
    tryCatch(getExportedValue(pkg, name), error = function(e) NULL)
  }
  if (is.null(fn)) {
    return(!is.null(pkg))
  }
  homonym <- !is.null(ir_shadow_homonym_set[[name]])
  if (!homonym) {
    # the common case: already known as canonical (the cached functions are
    # real, no freshness check)
    for (canon in ir_canonical_memo[[name]]$fns) {
      if (identical(fn, canon)) {
        return(FALSE)
      }
    }
  }
  canonical <- ir_canonical_fns(name)
  if (length(canonical) == 0L) {
    # no canonical function loaded: checked only if natively dispatched
    return(name %in% ir_pure_names())
  }
  for (canon in if (homonym) ir_native_canonical_fns(name) else canonical) {
    if (identical(fn, canon)) {
      return(FALSE)
    }
  }
  TRUE
}

# Can `name` be a shadow at all (see ir_head_is_shadowed())?
ir_shadow_name_checked <- function(name) {
  length(ir_canonical_fns(name)) > 0L || name %in% ir_pure_names()
}

# The state of one screen (one verb call): the first shadowed head (`name`) and
# the head memo, keyed by name (and package) and dropped when the env changes.
ir_shadow_state <- function() {
  st <- new.env(parent = emptyenv())
  st$name <- NULL
  st$env <- NULL
  st$cache <- NULL
  st
}

# Head lookup with the per-screen memo (`st`).
ir_shadow_check_head <- function(name, env, pkg, st, triple = FALSE) {
  if (!identical(env, st$env)) {
    st$env <- env
    st$cache <- new.env(parent = emptyenv())
  }
  key <- if (is.null(pkg)) name else paste0(pkg, if (triple) ":::" else "::", name)
  hit <- st$cache[[key]]
  if (is.null(hit)) {
    hit <- ir_head_is_shadowed(name, env, pkg, triple)
    st$cache[[key]] <- hit
  }
  hit
}

ir_sym_colon2 <- as.name("::")
ir_sym_colon3 <- as.name(":::")

# The parts of a `pkg::name` / `pkg:::name` call, or NULL.
ir_qualified_parts <- function(f) {
  if (is.call(f) && length(f) == 3L && is.symbol(f[[3L]]) &&
      (identical(f[[1L]], ir_sym_colon2) || identical(f[[1L]], ir_sym_colon3)) &&
      (is.symbol(f[[2L]]) || is.character(f[[2L]]))) {
    list(pkg = as.character(f[[2L]]), name = as.character(f[[3L]]),
         triple = identical(f[[1L]], ir_sym_colon3))
  }
}

# A function given as a value (the `.fns` of across(), the `fun` of
# with_order()) is looked up like a call head: TRUE, with `st$name` set, when it
# is shadowed.
ir_shadow_check_fn_value <- function(f, env, st) {
  if (is.symbol(f)) {
    if (ir_shadow_check_head(as.character(f), env, NULL, st)) {
      st$name <- as.character(f)
      return(TRUE)
    }
    return(FALSE)
  }
  q <- ir_qualified_parts(f)
  if (!is.null(q) && ir_shadow_check_head(q$name, env, q$pkg, st, q$triple)) {
    st$name <- paste0(q$pkg, if (q$triple) ":::" else "::", q$name)
    return(TRUE)
  }
  FALSE
}

# Calls that take functions by name, which the plain walk of the arguments never
# looks at.
ir_shadow_value_heads <- c("across", "if_any", "if_all", "with_order")

# Walk `expr`, setting `st$name` at the first call whose head is shadowed. Skips
# syntax heads and pronoun calls; looks through embedded quosures (own env),
# formula and function literal bodies, and every argument. A function named in a
# call of ir_shadow_value_heads counts as a head.
ir_shadow_walk <- function(expr, env, st) {
  if (!is.call(expr)) {
    return(invisible())
  }
  # (.subset2(): rlang gives quosures slow `[[` and length() methods)
  head <- .subset2(expr, 1L)
  start <- 2L
  if (is.symbol(head)) {
    head_name <- as.character(head)
    if (head_name == "~" && inherits(expr, "quosure")) {
      # an embedded quosure: its own expression and env
      if (!rlang::quo_is_missing(expr)) {
        ir_shadow_walk(.subset2(expr, 2L), attr(expr, ".Environment"), st)
      }
      return(invisible())
    }
    if ((head_name == "$" || head_name == "[[") && length(expr) == 3L &&
        (identical(expr[[2L]], quote(.data)) || identical(expr[[2L]], quote(.env)))) {
      # a pronoun call: only a `[[` subscript can hold a call
      start <- 3L
    } else if (!(head_name %in% ir_transparent_heads) && ir_shadow_check_head(head_name, env, NULL, st)) {
      st$name <- head_name
      return(invisible())
    } else if (head_name %in% ir_shadow_value_heads) {
      ir_shadow_walk_value_args(expr, head_name, env, st)
    }
  } else if (is.call(head)) {
    q <- ir_qualified_parts(head)
    if (!is.null(q)) {
      if (ir_shadow_check_head(q$name, env, q$pkg, st, q$triple)) {
        st$name <- paste0(q$pkg, if (q$triple) ":::" else "::", q$name)
        return(invisible())
      }
      if (q$name %in% ir_shadow_value_heads) {
        ir_shadow_walk_value_args(expr, q$name, env, st)
      }
    } else {
      # `obj$fn()`, a function literal call
      ir_shadow_walk(head, env, st)
    }
  }
  if (!is.null(st$name)) {
    return(invisible())
  }
  # a `pkg::fn` that is not a head names a function: nothing to look up
  if (length(expr) == 3L && (identical(head, ir_sym_colon2) || identical(head, ir_sym_colon3))) {
    return(invisible())
  }
  for (i in seq_along(expr)[-seq_len(start - 1L)]) {
    # (an empty argument, as in `x[, 1]`, is the missing arg: never assigned)
    if (is.call(expr[[i]])) {
      ir_shadow_walk(expr[[i]], env, st)
      if (!is.null(st$name)) {
        return(invisible())
      }
    }
  }
  invisible()
}

ir_with_order_proto <- function(order_by, fun, x, ...) NULL

# Check the function-valued arguments of those calls: `.fns` (alone or in a
# list(); an embedded quosure keeps its own env) and `fun`.
ir_shadow_walk_value_args <- function(expr, head_name, env, st) {
  proto <- if (head_name == "across") across_proto else if (head_name == "with_order") ir_with_order_proto else if_any_all_proto
  matched <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  fns <- if (is.null(matched)) NULL else if (head_name == "with_order") matched$fun else matched$.fns
  if (is.null(fns)) {
    return(invisible())
  }
  if (inherits(fns, "quosure")) {
    env <- rlang::quo_get_env(fns)
    fns <- rlang::quo_get_expr(fns)
  }
  cands <- if (head_name != "with_order" && identical(call_head_name(fns), "list")) as.list(fns)[-1L] else list(fns)
  for (f in cands) {
    fenv <- env
    if (inherits(f, "quosure")) {
      fenv <- rlang::quo_get_env(f)
      f <- rlang::quo_get_expr(f)
    }
    if (ir_shadow_check_fn_value(f, fenv, st)) {
      return(invisible())
    }
  }
  invisible()
}

# TRUE iff a call in `expr` (a formula right-hand side or a closure body) has a
# shadowed head.
ir_shadow_hit <- function(expr, env) {
  st <- ir_shadow_state()
  ir_shadow_walk(expr, env, st)
  !is.null(st$name)
}

# Names the screen walks a dot for whatever they resolve to: a formula or a
# qualified call can embed another env, and the others take functions as values.
ir_shadow_walk_triggers <- c("~", "::", ":::", ir_shadow_value_heads)
ir_shadow_trigger_set <- list2env(stats::setNames(as.list(rep(TRUE, length(ir_shadow_walk_triggers))),
                                                  ir_shadow_walk_triggers))
# the syntax heads that are never looked up (`~` walks)
ir_shadow_skip_set <- list2env(list(`(` = TRUE, `{` = TRUE, `function` = TRUE, `if` = TRUE))

# The detail for gpu_fallback() when a head in `dots` (the quosures as the user
# wrote them) is shadowed, or NULL. Call it first in a verb, before anything is
# rewritten or parsed. Evaluates nothing, but forces promises bound to head
# names, as dplyr's lookup does.
#
# This runs on every verb call, so a dot is first screened by the names it CALLS
# (two all.names() passes; a column or variable is never looked up, as dplyr
# never evaluates a promise bound to one). Each is looked up once per call. Only
# a dot with a head that resolves to a shadowing function, or with one of
# ir_shadow_walk_triggers, is walked, to see whether that name really is a call
# head.
shadow_screen_text <- function(dots) {
  st <- NULL
  ok <- NULL
  ok_env <- NULL
  for (dot in dots) {
    # (.subset2(): rlang gives quosures slow `[[` and length() methods. A
    # missing one has the empty symbol for `expr`, which must not be assigned:
    # reading the variable would raise)
    if (!is.call(.subset2(dot, 2L))) {
      if (identical(.subset2(dot, 2L), quote(expr = ))) {
        # (`mutate(df, , y = 1)`: dplyr drops it or raises its own error, per
        # verb)
        return("an empty argument; dplyr drops it or reports it, per verb.")
      }
      next
    }
    expr <- .subset2(dot, 2L)
    all <- all.names(expr)
    values <- all.names(expr, functions = FALSE)
    n_heads <- length(all) - length(values)
    if (n_heads == 0L) {
      next
    }
    # the names called: the root's head if it is the only one (all.names() lists
    # a call's head first), else those that never occur as a value, unless a
    # name is both (then the counts tell)
    heads <- if (n_heads == 1L && is.symbol(.subset2(expr, 1L))) {
      all[[1L]]
    } else {
      only_called <- all[match(all, values, 0L) == 0L]
      if (length(only_called) == n_heads) {
        # (a repeated name is looked up once: `ok` skips it afterwards)
        only_called
      } else {
        uniq <- unique(all)
        uniq[tabulate(match(all, uniq), length(uniq)) > tabulate(match(values, uniq, 0L), length(uniq))]
      }
    }
    env <- attr(dot, ".Environment")
    if (!is.null(ok) && !identical(env, ok_env)) {
      ok <- NULL
    }
    walk <- FALSE
    for (nm in heads) {
      if (!is.null(ir_shadow_trigger_set[[nm]])) {
        walk <- TRUE
        break
      }
      if (!is.null(ir_shadow_skip_set[[nm]]) || (!is.null(ok) && match(nm, ok, 0L) > 0L)) {
        next
      }
      memo_fns <- ir_canonical_memo[[nm]]$fns
      if (length(memo_fns) == 0L && !ir_shadow_name_checked(nm)) {
        # never a shadow, so never looked up. That also spares most names
        # all.names() counts as heads only because they sit inside a call-valued
        # head (`fn` in `obj$fn(x)`); a checked one (`c` in `fs[[c]](x)`) can
        # still force a promise dplyr leaves alone
        ok_env <- env
        ok <- c(ok, nm)
        next
      }
      fn <- get0(nm, envir = env, mode = "function")
      if (!is.null(fn)) {
        # (already known as canonical: no freshness check, the cached functions
        # are real)
        known <- FALSE
        if (is.null(ir_shadow_homonym_set[[nm]])) {
          for (canon in memo_fns) {
            if (identical(fn, canon)) {
              known <- TRUE
              break
            }
          }
        }
        if (!known && ir_head_is_shadowed(nm, env)) {
          walk <- TRUE
          break
        }
      }
      ok_env <- env
      ok <- c(ok, nm)
    }
    if (!walk) {
      next
    }
    if (is.null(st)) {
      st <- ir_shadow_state()
    }
    ir_shadow_walk(expr, env, st)
    if (!is.null(st$name)) {
      one_line <- function(x) trimws(gsub("\\s+", " ", paste(x, collapse = " ")))
      return(structure(
        sprintf("`%s`: `%s` is a function of yours (or another package's) that dplyr calls, not the native one",
                substr(one_line(rlang::quo_text(dot)), 1L, 80L), st$name),
        expr = notice_expr_text(dot)
      ))
    }
  }
  NULL
}

# Window functions whose all-constant calls are folded in R
# (ir_parse_pre_registry()).
ir_foldable_window_fns <- c(
  "row_number", "min_rank", "dense_rank", "percent_rank", "cume_dist", "ntile",
  "cumsum", "cumprod", "cummax", "cummin", "cummean", "cumall", "cumany",
  "lag", "lead", "consecutive_id",
  "sum", "mean", "min", "max", "sd", "var", "median", "n_distinct",
  "first", "last", "nth"
)

# Registry ops that only cuplyr's own rewrites build. A user call by one of
# these names is an unknown function: constant-folded, or sent to the CPU where
# the user's own function runs.
ir_internal_ops <- c("cast_int32", "factor_codes", "factor_labels", "cast_float64",
                     "second_dbl", "rw_agg_i32", "rw_agg_f64", "recode_lookup")

# The call heads ir_parse_expr() hands to ir_parse_pre_registry() before
# registry dispatch: every name that function tests (test-perf-F68b-fastpaths.R
# holds the two together).
ir_pre_registry_fns <- c(
  ".cuplyr_rw", "&&", "||", "as.character", "as.integer", "as.numeric", "as.double",
  ir_foldable_window_fns,
  "case_when", "case_match", "recode_values", "recode", "replace_values",
  "replace_when", "when_all", "when_any", "lag", "lead", "first", "last", "nth",
  "ntile", "order_by", "with_order", "sum", "mean", "median",
  "roll_mean", "roll_sum", "roll_min", "roll_max", "roll_sd", "roll_median",
  "frollmean", "frollsum", "frollmin", "frollmax", "frollsd", "frollmedian",
  "nchar", "substr", "trimws", "paste0", "paste", "grepl", "sub", "gsub",
  "startsWith", "endsWith",
  "year", "month", "day", "hour", "minute", "second", "quarter", "yday", "wday",
  "as.Date", "as.POSIXct", "floor_date", "ceiling_date", "round_date"
)

# Returned by ir_parse_pre_registry() when no special case took the call.
ir_no_special <- new.env(parent = emptyenv())

# The special cases of a call head that precede registry dispatch in
# ir_parse_expr() (moved out of it unchanged so the common heads skip the long
# run of name tests). Returns the parse, `NULL` for unsupported, or
# `ir_no_special` when the call falls through to the registry.
ir_parse_pre_registry <- function(expr, env, schema, allow_vector, fn_name, head) {
  # F49: an IR node the rowwise rewrite (R/rowwise.R) built for a horizontal
  # aggregate, embedded as `.cuplyr_rw(<node>, <columns it reads>)`. The
  # trailing symbols only let walkers of the raw expression (all.vars(), the
  # constant-folding checks) see the columns; the node is the value.
  if (identical(fn_name, ".cuplyr_rw")) {
    return(expr[[2]])
  }

  if (fn_name %in% c("&&", "||")) {
    replacement <- if (fn_name == "&&") "&" else "|"
    # (classed so filter_run() can leave a column-free dot that failed to dplyr)
    stop(structure(class = c("cuplyr_error_short_circuit", "error", "condition"), list(
      message = paste0("'", fn_name, "' is not supported in filter(); use '", replacement, "'"),
      call = NULL
    )))
  }

  # F50: as.character()/as.integer()/as.numeric()/as.double() of a bare
  # factor column. Registry dispatch (below) runs before constant folding, so
  # these names are intercepted only for that one shape; every other
  # argument flows on exactly as before (`as.integer(lim)` still folds).
  # Base-only assumption: the match is on the name alone (namespace already
  # stripped), so a user-masked `as.character` would get the same GPU decode.
  if (fn_name %in% c("as.character", "as.integer", "as.numeric", "as.double")) {
    converted <- ir_parse_factor_conversion(expr, schema, fn_name)
    if (!is.null(converted)) {
      return(converted)
    }
  }

  # A window call whose arguments read no column (`row_number("a")`,
  # `cumsum(2)`, `lag(5)`) runs on a length-1 constant in dplyr and the
  # result is recycled; evaluate it in R and use the value. Zero-arg
  # `row_number()`/`n()` and anything reading a column are left alone (an
  # evaluation error outside the data mask also means "not constant").
  if (fn_name %in% ir_foldable_window_fns && length(expr) > 1 &&
      !any(vapply(as.list(expr)[-1], expr_has_column_ref, logical(1), schema = schema))) {
    if (ir_fold_reaches_mask(expr, schema)) {
      return(NULL)
    }
    folded <- ir_fold_eval(rlang::eval_tidy(rlang::new_quosure(expr, env), data = list()))
    if (!is.null(folded$declined)) {
      fallback_cause(ir_fold_declined_text)
      return(NULL)
    }
    if (!is.null(folded) && is.atomic(folded$value) && !is.null(folded$value)) {
      if (length(folded$value) != 1) {
        return(NULL)
      }
      return(ir_lit_from_r(folded$value))
    }
  }

  # case_when()'s dots are `~` formulas, not ordinary expressions the
  # generic per-arg parse loop below understands (a formula's LHS/RHS need
  # pulling apart before recursing, and `.default=` is a named value
  # argument, not a formula at all) -- so it's special-cased here, before
  # canonical/registry dispatch, the same way `&&`/`||` are. See
  # ir_parse_case_when()'s own docs for exactly what it accepts.
  if (identical(fn_name, "case_when")) {
    return(ir_parse_case_when(expr, env, schema))
  }

  # Phase 4 wave 2: case_match()/recode_values()/replace_values()/
  # replace_when()'s dots are ALSO `~` formulas (case_match()/
  # recode_values() additionally take a leading `.x`/`x` vector argument
  # before the formulas), and when_all()/when_any()'s dots need their
  # `na_rm=`/`size=` named controls pulled out before the remaining dots
  # are parsed as ordinary logical expressions -- none of that fits the
  # generic per-arg parse loop below, so all are special-cased here
  # exactly like case_when() above. See each parse function's own docs.
  if (identical(fn_name, "case_match")) {
    return(ir_parse_case_match(expr, env, schema))
  }
  if (identical(fn_name, "recode_values")) {
    return(ir_parse_recode_values(expr, env, schema))
  }
  if (identical(fn_name, "recode")) {
    return(ir_parse_recode(expr, env, schema))
  }
  if (identical(fn_name, "replace_values")) {
    return(ir_parse_replace_values(expr, env, schema))
  }
  if (identical(fn_name, "replace_when")) {
    return(ir_parse_replace_when(expr, env, schema))
  }
  if (fn_name %in% c("when_all", "when_any")) {
    return(ir_parse_when_reduce(expr, env, schema, fn_name))
  }

  # Phase 5 (window functions): lag()/lead() (n=/default=/order_by= named
  # controls), first()/last()/nth() (order_by=/default=/na_rm=), and
  # ntile() (x= is optional with a non-trivial default, and its
  # "supplied or not" distinction changes the desugar -- see
  # ir_parse_ntile()'s own docs) all need real argument-name-aware
  # matching the generic per-arg registry loop below can't do (it only
  # ever sees positional args, see ir_parse_shift_call()'s own docs) --
  # so, like case_when()/case_match()/etc. above, these are special-cased
  # here, before registry dispatch.
  if (fn_name %in% c("lag", "lead")) {
    return(ir_parse_shift_call(expr, env, schema, fn_name))
  }
  if (fn_name %in% c("first", "last", "nth")) {
    return(ir_parse_first_last_nth(expr, env, schema, fn_name))
  }
  if (identical(fn_name, "ntile")) {
    return(ir_parse_ntile(expr, env, schema))
  }
  if (identical(fn_name, "order_by")) {
    return(ir_parse_order_by_call(expr, env, schema))
  }
  if (identical(fn_name, "with_order")) {
    return(ir_parse_with_order_call(expr, env, schema))
  }

  # Phase 5, task W9: `sum()`'s ordinary registry entry only accepts the
  # bare 1-arg form (see ir_parse_sum_call()'s own docs for why the 2-arg
  # `sum(x, na.rm = TRUE)` shape needs real argument-NAME inspection the
  # generic per-arg registry loop below can't do) -- special-cased here
  # alongside lag()/lead()/first()/last()/nth()/ntile() above, for the
  # same reason.
  if (identical(fn_name, "sum")) {
    return(ir_parse_sum_call(expr, env, schema))
  }
  if (fn_name %in% c("mean", "median") && length(expr) == 3L) {
    return(ir_parse_mean_median_call(expr, env, schema, fn_name))
  }
  if (fn_name %in% c("min", "max") && length(expr) == 3L && identical(names(expr)[-1L], c("", "na.rm"))) {
    return(ir_parse_minmax_na_rm_call(expr, env, schema, fn_name))
  }

  # Rolling windows (scratchpad/todo.md "Rolling-window benchmark
  # target"): cuplyr's own roll_*() names, and an alias for
  # data.table::froll*() (verified against benchmark_rolling.R's actual
  # cuplyr probe call shape) -- both need real argument-name matching
  # (na.rm=/fill=/align=/... can be omitted or out of position), so both
  # get dedicated dispatch like lag()/lead()/ntile() above. See the
  # file-level comment above ir_parse_roll_call()'s definition.
  if (fn_name %in% c("roll_mean", "roll_sum", "roll_min", "roll_max", "roll_sd", "roll_median")) {
    return(ir_parse_roll_call(expr, env, schema, fn_name))
  }
  if (fn_name %in% c("frollmean", "frollsum", "frollmin", "frollmax", "frollsd", "frollmedian")) {
    return(ir_parse_froll_call(expr, env, schema, fn_name))
  }

  # Phase 11 L5 (base-R strings): nchar()/substr()/trimws()/paste0()/
  # paste()/grepl()/sub()/gsub()/startsWith()/endsWith() all have optional
  # named controls (type=/which=/sep=/collapse=/fixed=/ignore.case=/...)
  # the generic per-arg registry loop can't validate (it only ever sees
  # positional args -- same reason lag()/lead()/ntile()/roll_*() above
  # need dedicated dispatch). toupper()/tolower() need no such dispatch
  # (fixed 1-arg signature, ordinary registry entries below).
  if (identical(fn_name, "nchar")) {
    return(ir_parse_nchar(expr, env, schema))
  }
  if (identical(fn_name, "substr")) {
    return(ir_parse_substr(expr, env, schema))
  }
  if (identical(fn_name, "trimws")) {
    return(ir_parse_trimws(expr, env, schema))
  }
  if (fn_name %in% c("paste0", "paste")) {
    return(ir_parse_paste_call(expr, env, schema, fn_name))
  }
  if (identical(fn_name, "grepl")) {
    return(ir_parse_grepl(expr, env, schema))
  }
  if (fn_name %in% c("sub", "gsub")) {
    return(ir_parse_sub_gsub(expr, env, schema, fn_name))
  }
  if (fn_name %in% c("startsWith", "endsWith")) {
    return(ir_parse_starts_ends_with(expr, env, schema, fn_name))
  }

  # Phase 11 L6 (lubridate datetime accessors): MANDATORY namespace guard
  # -- year()/month()/day()/hour()/minute()/second()/quarter()/yday()/
  # wday() are lubridate names, not base R (base R has no year()) -- go
  # native ONLY if the call's function symbol resolves (in the quosure's
  # own environment, or via an explicit `lubridate::` qualification) to
  # exactly lubridate's own function; otherwise NULL (fall back), so a
  # user's own same-named function (or lubridate not being
  # installed/attached at all) reproduces dplyr's ordinary "could not
  # find function"/user-function behavior on the CPU fallback path
  # instead of cuplyr silently misinterpreting an unrelated call. See
  # ir_require_lubridate_fn()'s own docs.
  if (fn_name %in% c("year", "month", "day", "hour", "minute", "second",
                      "quarter", "yday", "wday")) {
    if (!ir_require_lubridate_fn(head, env, fn_name)) {
      return(NULL)
    }
    return(ir_parse_lubridate_accessor(expr, env, schema, fn_name))
  }

  # F41/F46: a column-free as.Date()/as.POSIXct()/floor_date()/
  # ceiling_date()/round_date() is a constant, whatever its arguments (`tz =`,
  # `format =`, a vector set for `%in%`, a unit the native rounding doesn't
  # cover): the registry entries below only take one parsed argument. An
  # error means "not constant" (NULL, CPU), as in the generic fold further
  # down. Folded before the namespace guard, so a user's own floor_date() is
  # evaluated as it would be on dev.
  if (fn_name %in% c("as.Date", "as.POSIXct", "floor_date", "ceiling_date",
                      "round_date") &&
      length(expr) > 1 && !expr_has_column_ref(expr, schema)) {
    if (ir_fold_reaches_mask(expr, schema)) {
      return(NULL)
    }
    folded <- ir_fold_eval(rlang::eval_tidy(rlang::new_quosure(expr, env)))
    if (is.null(folded) || !is.null(folded$declined)) {
      if (!is.null(folded)) fallback_cause(ir_fold_declined_text)
      return(NULL)
    }
    # (floor_date(NULL) is NULL: no literal, see ir_lit_or_unsupported())
    return(ir_lit_or_unsupported(folded$value, allow_vector = allow_vector))
  }

  # F46: lubridate floor_date()/ceiling_date()/round_date(), same guard.
  if (fn_name %in% c("floor_date", "ceiling_date", "round_date")) {
    if (!ir_require_lubridate_fn(head, env, fn_name)) {
      return(NULL)
    }
    return(ir_parse_lubridate_rounding(expr, env, schema, fn_name))
  }
  ir_no_special
}

# Symbols compared against call heads.
ir_paren_sym <- as.name("(")
ir_dollar_sym <- as.name("$")
ir_bracket2_sym <- as.name("[[")

# The recursive walker behind ir_parse_quo(). `allow_vector` is TRUE only for
# the right-hand side of `%in%`, the one place a vector literal is legal.
ir_parse_expr <- function(expr, env, schema, allow_vector = FALSE) {
  # A bare symbol: columns shadow the environment.
  if (is.symbol(expr)) {
    nm <- as.character(expr)
    # (a many-dot mutate()'s schema answers from its name hash, see schema_hash_new())
    if (is.null(.subset2(schema, ".hash")) && match(nm, .subset2(schema, "names"), 0L) > 0L ||
          !is.null(.subset2(schema, ".hash")) && !is.na(ir_schema_pos(schema, nm))) {
      return(ir_col(nm))
    }
    # (a missing argument or a promise that errors can't be read: dplyr reports
    # it, wrapped)
    unreadable <- FALSE
    val <- tryCatch(
      rlang::eval_tidy(rlang::new_quosure(expr, env)),
      error = function(e) {
        # (the empty symbol of an empty call argument, `f(a, , b)`, has no name
        # to look up)
        if (!nzchar(nm) || exists(nm, envir = env, inherits = TRUE)) {
          unreadable <<- TRUE
          return(NULL)
        }
        stop(conditionMessage(e), call. = FALSE)
      }
    )
    if (unreadable) {
      fallback_cause(if (nzchar(nm)) {
        sprintf("`%s` cannot be read here; dplyr reports it.", nm)
      } else {
        "an empty argument; dplyr reports it."
      })
      return(NULL)
    }
    return(ir_lit_or_unsupported(val, allow_vector = allow_vector))
  }

  # A constant, or a quosure embedded in the tree (`!!wt` splices the quosure
  # object itself, a classed `~` call): unwrap that one to its own expression
  # and env.
  if (!is.call(expr)) {
    if (is.null(expr)) {
      return(ir_lit_or_unsupported(NULL))
    }
    if (is.atomic(expr) && length(expr) == 1) {
      return(ir_lit_or_unsupported(expr, allow_vector = allow_vector))
    }
  } else if (is.object(expr) && inherits(expr, "quosure")) {
    return(ir_parse_expr(rlang::quo_get_expr(expr), rlang::quo_get_env(expr), schema, allow_vector))
  }

  # "(" is transparent. (A head that is not a symbol, e.g. a namespaced one,
  # takes rlang's matching.)
  is_call <- is.call(expr)
  if (is_call) {
    head <- expr[[1L]]
    is_paren <- if (is.symbol(head)) identical(head, ir_paren_sym) else rlang::is_call(expr, "(")
    if (is_paren && length(expr) == 2) {
      return(ir_parse_expr(expr[[2]], env, schema, allow_vector))
    }
  }

  # The `$` / `[[` calls of the `.data` / `.env` pronouns.
  if (is_call && length(expr) == 3L &&
        (identical(head, ir_dollar_sym) || identical(head, ir_bracket2_sym))) {
    if (is_data_pronoun_call(expr)) {
      nm <- pronoun_call_name(expr, env, schema)
      if (is.null(nm)) {
        return(NULL)  # a subscript only dplyr can evaluate
      }
      if (!nm %in% schema$names) {
        stop_data_pronoun_missing(expr, env, schema$names, nm)
      }
      return(ir_col(nm))
    }

    if (is_env_pronoun_call(expr)) {
      nm <- pronoun_call_name(expr, env, schema)
      if (is.null(nm)) {
        return(NULL)
      }
      if (!exists(nm, envir = env, inherits = TRUE)) {
        return(NULL)  # dplyr gives the wrapped "object not found" error
      }
      unreadable <- FALSE
      val <- tryCatch(get(nm, envir = env, inherits = TRUE), error = function(e) {
        unreadable <<- TRUE
        NULL
      })
      if (unreadable) {
        # a missing argument or a promise that errors: dplyr wraps the error
        fallback_cause(sprintf("`.env$%s` cannot be read here; dplyr reports it.", nm))
        return(NULL)
      }
      return(ir_lit_or_unsupported(val, allow_vector = allow_vector))
    }
  }

  # Case 5: literal constant (numeric/character/logical/NA/NULL).
  if (is.null(expr)) {
    return(ir_lit_or_unsupported(NULL))
  }
  if (is.atomic(expr) && length(expr) == 1) {
    return(ir_lit_or_unsupported(expr, allow_vector = allow_vector))
  }

  if (is_call) {
    head <- expr[[1]]

    if (is.call(head) && length(head) == 3 && identical(head[[1]], as.name("::"))) {
      fn_name <- as.character(head[[3]])  # strip namespace: pkg::fn -> fn
    } else if (is.symbol(head)) {
      fn_name <- as.character(head)
    } else {
      return(NULL)  # exotic call head (e.g. a function literal): unsupported
    }

    if (match(fn_name, ir_pre_registry_fns, 0L) > 0L) {
      special <- ir_parse_pre_registry(expr, env, schema, allow_vector, fn_name, head)
      if (!identical(special, ir_no_special)) {
        if (is.null(special)) {
          # (a cause recorded inside the parse is more precise and wins)
          fallback_cause(fallback_no_gpu_text(fn_name))
        }
        return(special)
      }
    }

    canonical <- ir_op_alias(fn_name)
    args_raw <- as.list(expr)[-1]

    # The registry reads arguments by position, R binds names first.
    entry <- ir_call_registry[[canonical]]
    in_registry <- !is.null(entry) && match(canonical, ir_internal_ops, 0L) == 0L
    if (in_registry && !ir_args_bind_by_position(fn_name, args_raw, entry$arity)) {
      fallback_cause(sprintf("`%s()` is not on the GPU with these named arguments.", fn_name))
      return(NULL)
    }

    # A rank call of `desc(e)` ranks `e` descending: the flag becomes the
    # `order_desc` of R/window.R's spec. Any other `desc()` shape (nested, extra
    # args) parses `desc` as an unknown call.
    if (length(args_raw) == 1L && match(canonical, ir_rank_desc_fns, 0L) > 0L) {
      # An unsupplied `{{ v }}`: dplyr raises its own "`x` must be a vector, not
      # absent."
      if (ir_has_missing_quosure(args_raw[[1]])) {
        return(NULL)
      }
      inner <- ir_unwrap_desc(args_raw[[1]])
      if (!is.null(inner)) {
        parsed <- ir_parse_expr(inner, env, schema)
        if (is.null(parsed)) {
          return(NULL)
        }
        # dplyr's desc() is `-xtfrm(x)`. A string is ranked in the session
        # collation, which the GPU (bytes) matches only under C; a bare
        # min_rank(s) is vec_rank(), C-ordered, so stays native. An integer64
        # has no xtfrm() method and is ranked by its raw bits read as doubles.
        type <- unname(tryCatch(ir_infer_type(parsed, schema), error = function(e) NA_character_))
        if (identical(type, "INT64")) {
          fallback_cause("`desc()` of an integer64 is `-xtfrm()` of its bits in dplyr: not on the GPU.")
          return(NULL)
        }
        if (!session_collation_is_c() && (is.na(type) || identical(type, "STRING"))) {
          return(NULL)
        }
        node <- ir_call(canonical, list(parsed), meta = list(rank_desc = TRUE))
        return(node)
      }
    }

    if (in_registry) {
      # `if_else(.., missing = NULL)`: a literal NULL is dplyr's default, not a
      # NULL operand
      if (identical(canonical, "if_else") && length(args_raw) == 4L &&
            identical(names(args_raw)[4L], "missing") && is.null(.subset2(args_raw, 4L))) {
        args_raw <- args_raw[1:3]
      }
      if (!is.na(entry$arity) && length(args_raw) != entry$arity) {
        fallback_cause(sprintf("`%s()` is not on the GPU with %d arguments.", fn_name, length(args_raw)))
        return(NULL)
      }

      parsed_args <- vector("list", length(args_raw))
      is_in_op <- identical(canonical, "%in%")
      all_lit <- TRUE
      for (i in seq_along(args_raw)) {
        arg_allow_vector <- is_in_op && i == 2L
        parsed <- ir_parse_expr(args_raw[[i]], env, schema, allow_vector = arg_allow_vector)
        if (is.null(parsed)) {
          return(NULL)
        }
        parsed_args[[i]] <- parsed
        if (!identical(.subset2(parsed, "kind"), "lit")) {
          all_lit <- FALSE
        }
      }

      # A pure op over literals (`k == ""` with `k` an R variable) is a scalar
      # in R: fold it here, bottom-up, so no literal-only subtree reaches the
      # evaluator.
      if (all_lit) {
        folded <- ir_fold_literal_call(canonical, parsed_args)
        if (inherits(folded, "cuplyr_fold_declined")) {
          fallback_cause(ir_fold_declined_text)
          return(NULL)
        }
        if (!is.null(folded)) {
          return(folded)
        }
      }

      if (length(parsed_args) == 2L &&
            (if (is.null(.subset2(schema, ".hash"))) match("INT64", .subset2(schema, "types"), 0L) > 0L
             else ir_schema_has_type(schema, "INT64")) &&
            match(canonical, ir_int64_cmp_ops, 0L) > 0L) {
        parsed_args <- ir_int64_retype_cmp(parsed_args, schema)
      }

      if (!is.null(entry$parse)) {
        return(entry$parse(parsed_args, schema))
      }
      return(ir_call(canonical, parsed_args))
    }

    # Not in the registry: constant-fold a call that reads no column (`c(4, 6)`,
    # `nrow(df)`).
    if (!expr_has_column_ref(expr, schema)) {
      # (evaluated out here, `exists("ok")` would write FALSE into the dot for a
      # column `ok`)
      if (ir_fold_reaches_mask(expr, schema)) {
        return(NULL)
      }
      # An error is NOT proof of a user error: pick(), n(), cur_*() and user
      # functions that call them work inside the data mask only. NULL, so that
      # dplyr reruns the call.
      folded <- ir_fold_eval(rlang::eval_tidy(rlang::new_quosure(expr, env)))
      if (is.null(folded) || !is.null(folded$declined)) {
        if (!is.null(folded)) fallback_cause(ir_fold_declined_text)
        return(NULL)
      }
      return(ir_lit_or_unsupported(folded$value, allow_vector = allow_vector))
    }

    fallback_cause(fallback_no_gpu_text(fn_name))
    return(NULL)
  }

  NULL
}

# The fallback reason of a call that reaches dplyr's data mask by name.
mask_reaching_reason <- paste0(
  "a call that reaches the data mask by name (exists(), get(), eval(), ...) ",
  "has no value outside it; dplyr evaluates it."
)

# TRUE, with the cause recorded, when `expr` can reach the data mask by name
# (expr_reaches_mask(), a syntactic test). Every evaluation in the parser asks
# first: such a call is given up without being run, and dplyr evaluates it.
ir_fold_reaches_mask <- function(expr, schema = NULL) {
  if (!expr_reaches_mask(expr, schema)) {
    return(FALSE)
  }
  fallback_cause(mask_reaching_reason)
  TRUE
}

# Pure registry ops that are evaluated in R when every argument is a scalar
# literal.
ir_foldable_pure_ops <- c(
  "==", "!=", "<", "<=", ">", ">=", "+", "-", "*", "/", "^", "%%", "%/%",
  "&", "|", "!", "xor", "is.na", "is.nan", "abs", "sqrt", "exp", "log", "log2",
  "log10", "floor", "ceil", "round", "sin", "cos", "tan", "tolower", "toupper"
)

# The R value of a scalar literal node, or `ok = FALSE` when it has none the
# fold can use (NULL, a timestamp, a vector set, an object).
ir_lit_r_value <- function(node) {
  no <- list(ok = FALSE)
  if (!inherits(node, "cuplyr_ir") || !identical(node$kind, "lit")) {
    return(no)
  }
  if (is.null(node$type)) {
    return(if (isTRUE(node$na)) list(ok = TRUE, value = NA) else no)
  }
  v <- node$value
  if (!is.atomic(v) || length(v) != 1L || is.object(v) ||
      isTRUE(startsWith(unname(node$type), "TIMESTAMP"))) {
    return(no)
  }
  list(ok = TRUE, value = v)
}

# Evaluate the pure op `op` on R values with base R: `ok = FALSE` when R errors
# or warns, or the result isn't a plain scalar, with `declined = TRUE` when
# ir_fold_eval() leaves a warning to dplyr.
ir_eval_pure_op <- function(op, vals) {
  no <- list(ok = FALSE)
  fn <- get0(if (identical(op, "ceil")) "ceiling" else op, envir = baseenv(),
             mode = "function", inherits = FALSE)
  if (is.null(fn)) {
    return(no)
  }
  warned <- FALSE
  got <- withCallingHandlers(
    ir_fold_eval(do.call(fn, vals)),
    warning = function(w) {
      warned <<- TRUE
      invokeRestart("muffleWarning")
    }
  )
  if (isTRUE(got$declined)) {
    return(list(ok = FALSE, declined = TRUE))
  }
  value <- got$value
  if (warned || !is.atomic(value) || length(value) != 1L || is.object(value)) {
    return(no)
  }
  list(ok = TRUE, value = value)
}

# Constant-fold a pure op whose arguments are all scalar literals, with R's own
# semantics and types (`5L %/% 2L` is an integer, `NA_character_ == "a"` a
# logical NA). NULL when it isn't foldable: the call then parses as usual.
# `ir_fold_declined` when the fold raised a plain warning in a screened verb
# call: the caller gives the call up to the CPU.
ir_fold_literal_call <- function(op, args) {
  if (!op %in% ir_foldable_pure_ops || length(args) == 0L) {
    return(NULL)
  }
  # (only literal arguments have a value to fold)
  for (i in seq_along(args)) {
    if (!identical(.subset2(.subset2(args, i), "kind"), "lit")) {
      return(NULL)
    }
  }
  # `-3` stays a unary minus of the literal (its IR shape is relied on)
  if (identical(op, "-") && length(args) == 1L) {
    return(NULL)
  }
  vals <- vector("list", length(args))
  for (i in seq_along(args)) {
    got <- ir_lit_r_value(args[[i]])
    if (!got$ok) {
      return(NULL)
    }
    vals[i] <- list(got$value)
  }
  got <- ir_eval_pure_op(op, vals)
  if (isTRUE(got$declined)) {
    return(ir_fold_declined)
  }
  if (!got$ok) {
    return(NULL)
  }
  value <- got$value
  # A computed NaN (`0/0`) is left to the evaluator as the calculation.
  if (is.double(value) && is.nan(value)) {
    return(NULL)
  }
  ir_lit_from_r(value)
}

# The type ir_parse_quo() just inferred for `ir`, which the verb asks for again
# right after (make_mutate_expr()): inference is a pure function of the IR and
# the schema, so the answer is reused when both are identical. Only a successful
# inference is kept.
.ir_type_memo <- new.env(parent = emptyenv())

ir_type_memo_set <- function(ir, schema, type) {
  # `type` is a promise whose evaluation may fail: nothing is stored then.
  force(type)
  .ir_type_memo$ir <- ir
  .ir_type_memo$schema <- schema
  .ir_type_memo$type <- type
  invisible(type)
}

ir_infer_type_memo <- function(ir, schema) {
  memo <- .ir_type_memo
  if (!is.null(memo$ir) && identical(memo$ir, ir) && identical(memo$schema, schema)) {
    return(memo$type)
  }
  ir_infer_type(ir, schema)
}

# Window calls over a value that has ONE value per group -----------------------
#
# dplyr evaluates `sum(n())`, `lag(max(k))`, `var(n() * 2)`, ... on the group's
# length-1 value and recycles the result. The window machinery would run the
# call over n broadcast copies: `sum(n())` would be n^2, `var()` 0 instead of
# NA, `lag()` a shifted copy. ir_rewrite_group_scalar() replaces such a call,
# bottom-up and at parse time, by what dplyr's length-1 call gives, so the
# shapes stay native. Calls whose answer over n equal copies is already that one
# (mean, median, min, max, first, last, n_distinct, cummax, cummin, min_rank,
# dense_rank, cume_dist) are left alone.

# Window ops that reduce a group to one value whatever their argument.
ir_group_scalar_aggs <- c("sum", "mean", "min", "max", "n", "sd", "var", "median",
                          "n_distinct", "first", "last", "nth")

# `cols`: the `..cur_group_id..` helper columns of the verb calls in progress,
# by exact name (a user column with a similar name is a column); `post_cols`:
# see ir_with_post_agg_cols().
ir_group_scalar_state <- new.env(parent = emptyenv())

# Register `helper_name` until `frame` (the verb's own frame) exits, so that
# every parse in the verb call sees it, whatever rebuilt the quosure. Nested
# verbs stack theirs.
ir_cgid_helper_scope <- function(helper_name, frame) {
  prev <- ir_group_scalar_state$cols
  ir_group_scalar_state$cols <- c(prev, helper_name)
  restore <- function() ir_group_scalar_state$cols <- prev
  do.call(base::on.exit, list(as.call(list(restore)), TRUE, FALSE), envir = frame)
  invisible()
}

# Evaluate `code` with `cols` known as the aggregates of a summarise() post step
# (temp columns, one value per group). Only ir_is_group_scalar(post = TRUE)
# reads them: the if_else() hook needs to know that
# `if_else(flag, .post_agg1, .post_agg2)` has no column-sized value, while the
# shift/scan rewrites treat them as columns.
ir_with_post_agg_cols <- function(cols, code) {
  prev <- ir_group_scalar_state$post_cols
  ir_group_scalar_state$post_cols <- c(prev, cols)
  on.exit(ir_group_scalar_state$post_cols <- prev)
  code
}

# Does `node` have one value per group in dplyr? TRUE for a literal,
# `cur_group_id()` (its helper column), an aggregate (`n()`, `sum(k)`), an
# elementwise call whose arguments all are, and a shift/scan/rank/rolling call
# whose value argument is. FALSE for a column and for bare `row_number()`.
# `post` also counts the aggregate temp columns of a summarise() post step.
ir_is_group_scalar <- function(node, post = FALSE) {
  kind <- .subset2(node, "kind")
  if (identical(kind, "lit")) {
    return(TRUE)
  }
  if (identical(kind, "col")) {
    name <- .subset2(node, "name")
    return(match(name, ir_group_scalar_state$cols, 0L) > 0L ||
             (post && match(name, ir_group_scalar_state$post_cols, 0L) > 0L))
  }
  if (!identical(kind, "call")) {
    return(FALSE)
  }
  op <- .subset2(node, "op")
  args <- .subset2(node, "args")
  entry <- ir_call_registry[[op]]
  if (!is.null(entry) && !is.null(entry$window)) {
    if (op %in% ir_group_scalar_aggs) {
      return(TRUE)
    }
    return(length(args) > 0L && ir_is_group_scalar(args[[1L]], post))
  }
  for (a in args) {
    if (!identical(.subset2(a, "kind"), "lit") && !ir_is_group_scalar(a, post)) {
      return(FALSE)
    }
  }
  TRUE
}

# A constant that stays tied to `v` (the group-scalar it replaces):
# `if_else(is.na(v), value, value)`. filter() evaluates a window-free,
# column-free predicate outside the data mask (`n()` fails there), and
# `.keep = "used"` counts the columns `v` reads.
ir_tied_const <- function(v, value) {
  ir_call("if_else", list(ir_call("is.na", list(v)), value, value))
}

# What dplyr gets for a window call whose value argument has one value per
# group. `node`'s arguments are already rewritten. A call this doesn't know how
# to rewrite signals the CPU.
ir_group_scalar_call <- function(node, schema) {
  entry <- ir_call_registry[[node$op]]
  if (is.null(entry) || is.null(entry$window) || length(node$args) == 0L) {
    return(node)
  }
  v <- node$args[[1L]]
  if (!ir_is_group_scalar(v)) {
    return(node)
  }
  op <- node$op
  bail <- function() {
    rlang::abort(paste0(op, "() of a one-value-per-group argument: dplyr evaluates this one."),
                 class = "cuplyr_group_scalar_cpu")
  }
  # (ordered by another column over one value: dplyr's vec_check_size() error)
  if (!is.null(node$meta$order_override)) {
    bail()
  }
  # (a type error of the argument is the verb's to raise)
  vt <- tryCatch(unname(ir_infer_type(v, schema)), error = function(e) NULL)
  if (is.null(vt)) {
    return(node)
  }
  na_of <- function(type) ir_lit(value = NULL, type = type, na = TRUE)
  tied <- function(value) ir_tied_const(v, value)
  numeric_v <- vt %in% c("BOOL8", "INT32", "FLOAT64")

  switch(op,
    sum = , cumsum = {
      if (!numeric_v) bail()
      if (identical(vt, "BOOL8")) ir_call("cast_int32", list(v)) else v
    },
    var = , sd = {
      if (!numeric_v) bail()
      tied(na_of("FLOAT64"))
    },
    cumprod = {
      if (!numeric_v) bail()
      if (identical(vt, "FLOAT64")) v else ir_call("cast_float64", list(v))
    },
    lag = , lead = {
      if (identical(vt, "DICTIONARY32")) bail()
      if (identical(node$meta$n, 0L)) {
        return(v)
      }
      # (dplyr's result has x's zone; an if_else of two literals has its own)
      if (identical(vt, "TIMESTAMP_MICROSECONDS")) bail()
      d <- node$meta$default
      if (is.null(d) || isTRUE(d$na) || is.null(d$type)) {
        tied(na_of(vt))
      } else if (identical(d$type, vt)) {
        tied(d)
      } else if (identical(vt, "FLOAT64") && identical(d$type, "INT32")) {
        tied(ir_lit_from_r(as.double(d$value)))
      } else if (identical(vt, "INT32") && identical(d$type, "FLOAT64") &&
                   isTRUE(d$value == trunc(d$value)) && abs(d$value) <= .Machine$integer.max) {
        tied(ir_lit_from_r(as.integer(d$value)))  # vec_cast() keeps a whole double
      } else {
        bail()
      }
    },
    nth = {
      if (identical(vt, "DICTIONARY32")) bail()
      if (node$meta$n %in% c(1L, -1L)) {
        return(v)
      }
      if (identical(vt, "TIMESTAMP_MICROSECONDS")) bail()  # (as lag(): x's zone)
      tied(na_of(vt))
    },
    row_number = {
      ir_call("if_else", list(ir_call("is.na", list(v)), na_of("INT32"), ir_lit_from_r(1L)))
    },
    percent_rank = {
      ir_call("if_else", list(
        ir_call("is.na", list(v)), na_of("FLOAT64"),
        ir_call("/", list(ir_lit_from_r(0), ir_lit_from_r(0)))
      ))
    },
    roll_mean = , roll_sum = , roll_min = , roll_max = , roll_sd = , roll_median = bail(),
    node
  )
}

# ir_group_scalar_call() over every call of a parsed expression, bottom-up.
ir_rewrite_group_scalar <- function(ir, schema) {
  walk <- function(node) {
    if (!identical(.subset2(node, "kind"), "call")) {
      return(node)
    }
    node <- ir_call(node$op, lapply(node$args, walk), node$meta)
    ir_group_scalar_call(node, schema)
  }
  walk(ir)
}

# The plain arithmetic/comparison dot ------------------------------------------
#
# Most dots are a few numeric columns and number literals under `+ - * /` and
# the six comparisons. For those the general path (ir_parse_expr(),
# ir_infer_type(), ir_has_window(), the factor and zone checks) is a fixed 60 us
# that always ends the same way; ir_parse_simple() builds the same IR and type
# in one pass. It gives up (NULL) on every shape it can't prove that for, so the
# general path keeps its errors and fallback causes. It takes only:
#   - `(`, and the ops below with two unnamed arguments and a symbol head;
#   - leaves that are an INT32 or FLOAT64 column, or a finite number with no
#     attributes (a name that is no column is a variable; NA, NaN and Inf are
#     the general path's);
#   - calls with at least one operand that is no literal (the others fold), none
#     of them the BOOL8 of a comparison;
#   - an unhashed schema (no many-dot mutate()) without a POSIXct column
#     (ir_check_tz_rules() visits every call then).
# So a `parse` hook or a type check added for one of these ops must leave
# INT32/FLOAT64 operands alone (a test compares both paths over random trees).
ir_simple_ops <- c("+", "-", "*", "/", "==", "!=", "<", "<=", ">", ">=")
ir_simple_cmp_ops <- c("==", "!=", "<", "<=", ">", ">=")
# The type of the node ir_simple_node() built last, read by its caller at once.
# A global is safe only because ir_simple_node() evaluates nothing (no user
# code, no promise), so nothing re-enters the parser between a subtree setting
# it and its parent reading it.
.ir_simple_state <- new.env(parent = emptyenv())

# The IR node, with its type in `.ir_simple_state$type`, or NULL.
ir_parse_simple <- function(expr, schema) {
  if (!is.call(expr) || !is.null(.subset2(schema, ".hash")) ||
        match("TIMESTAMP_MICROSECONDS", .subset2(schema, "types"), 0L) > 0L) {
    return(NULL)
  }
  ir <- ir_simple_node(expr, .subset2(schema, "names"), .subset2(schema, "types"))
  # (`(x)` is the column itself, whose type keeps the schema's names)
  if (identical(.subset2(ir, "kind"), "call")) ir
}

ir_simple_node <- function(expr, names, types) {
  if (is.symbol(expr)) {
    nm <- as.character(expr)
    idx <- match(nm, names, 0L)
    if (idx == 0L) {
      return(NULL)
    }
    type <- .subset2(types, idx)
    if (!(identical(type, "FLOAT64") || identical(type, "INT32"))) {
      return(NULL)
    }
    .ir_simple_state$type <- type
    return(ir_col(nm))
  }
  if (!is.call(expr)) {
    if (length(expr) != 1L || !is.null(attributes(expr))) {
      return(NULL)
    }
    type <- if (is.double(expr)) "FLOAT64" else if (is.integer(expr)) "INT32" else return(NULL)
    if (!is.finite(expr)) {
      return(NULL)
    }
    .ir_simple_state$type <- type
    return(ir_lit(value = expr, type = type, na = FALSE))
  }
  head <- .subset2(expr, 1L)
  if (!is.symbol(head) || !is.null(attr(expr, "names")) || is.object(expr)) {
    return(NULL)
  }
  n <- length(expr)
  if (n == 2L) {
    # `(` is transparent
    return(if (identical(head, ir_paren_sym)) ir_simple_node(.subset2(expr, 2L), names, types))
  }
  op <- as.character(head)
  if (n != 3L || match(op, ir_simple_ops, 0L) == 0L) {
    return(NULL)
  }
  a <- ir_simple_node(.subset2(expr, 2L), names, types)
  if (is.null(a)) {
    return(NULL)
  }
  type_a <- .ir_simple_state$type
  b <- ir_simple_node(.subset2(expr, 3L), names, types)
  if (is.null(b)) {
    return(NULL)
  }
  type_b <- .ir_simple_state$type
  if ((identical(type_a, "BOOL8") || identical(type_b, "BOOL8")) ||
        (identical(.subset2(a, "kind"), "lit") && identical(.subset2(b, "kind"), "lit"))) {
    return(NULL)
  }
  .ir_simple_state$type <- if (match(op, ir_simple_cmp_ops, 0L) > 0L) {
    "BOOL8"
  } else if (op == "/") {
    "FLOAT64"
  } else if (identical(type_a, "FLOAT64") || identical(type_b, "FLOAT64")) {
    "FLOAT64"
  } else {
    "INT32"
  }
  ir_call(op, list(a, b))
}

# Parse a quosure into IR against `schema` (`names`/`types`). NULL for anything
# the IR doesn't take: the verb's CPU route. That includes a type check that
# fails only because a factor is involved (`cuplyr_factor_needs_cpu`,
# stop_factor_needs_cpu()), where dplyr combines the factor itself.
ir_parse_quo <- function(quo, schema) {
  # (a quosure's fields directly: its expression, and its env attribute)
  if (inherits(quo, "quosure")) {
    expr <- .subset2(quo, 2L)
    env <- attr(quo, ".Environment")
  } else {
    expr <- rlang::quo_get_expr(quo)
    env <- rlang::quo_get_env(quo)
  }
  # A new dot has no fallback cause yet: the parse records one where it gives
  # up, and a parse that succeeds drops one a sub-attempt left.
  col <- fallback_reasons$cur
  if (!is.null(col)) {
    col$cause <- NULL
  }
  ir <- ir_parse_simple(expr, schema)
  if (!is.null(ir)) {
    ir_type_memo_set(ir, schema, .ir_simple_state$type)
    return(ir)
  }
  ir <- tryCatch(
    {
      ir <- ir_parse_expr(expr, env, schema, allow_vector = FALSE)
      if (!is.null(ir) && ir_has_window(ir)) {
        ir <- ir_rewrite_group_scalar(ir, schema)
      }
      # (a factor_labels call is built only for a DICTIONARY32 column)
      if (!is.null(ir) &&
            (if (is.null(.subset2(schema, ".hash"))) match("DICTIONARY32", .subset2(schema, "types"), 0L) > 0L
             else ir_schema_has_type(schema, "DICTIONARY32")) &&
            ir_decode_meets_non_utf8(ir)) {
        ir <- NULL
      }
      # Verbs infer the type after the parse, outside this handler. It runs here
      # too, with the zone rule of every POSIXct op, for the signals that mean
      # "CPU" (a timestamp or typed operand the GPU can't take). A factor signal
      # must still come back as IR for ir_factor_rule(), and any other type
      # error is the verb's to raise.
      if (!is.null(ir)) {
        tryCatch({
          ir_type_memo_set(ir, schema, ir_infer_type(ir, schema))
          ir_check_tz_rules(ir, schema)
        }, error = function(e) {
          if (inherits(e, c("cuplyr_timestamp_needs_cpu", "cuplyr_type_needs_cpu"))) stop(e)
        })
      }
      ir
    },
    cuplyr_factor_needs_cpu = function(e) {
      fallback_cause(fallback_type_text(e))
      NULL
    },
    cuplyr_group_scalar_cpu = function(e) {
      fallback_cause(conditionMessage(e))
      NULL
    }
  )
  if (!is.null(ir) && !is.null(col)) {
    col$cause <- NULL
  }
  ir
}

# `case_when(cond1 ~ val1, ..., .default = val)` as one flat node: its arguments
# are cond1, val1, ..., condN, valN, default, the default being an untyped NA
# when none is given. NULL for any other named argument, a dot that is not a
# two-sided formula and for no clause at all.
ir_parse_case_when <- function(expr, env, schema) {
  args_raw <- as.list(expr)[-1]
  arg_names <- names(args_raw)
  if (is.null(arg_names)) {
    arg_names <- rep("", length(args_raw))
  }

  unsupported_named <- set_diff(arg_names[nzchar(arg_names)], ".default")
  if (length(unsupported_named) > 0) {
    return(NULL)
  }

  default_pos <- which(arg_names == ".default")
  default_raw <- if (length(default_pos) == 1) args_raw[[default_pos]] else NULL
  clause_raw <- if (length(default_pos) == 1) args_raw[-default_pos] else args_raw

  if (length(clause_raw) == 0) {
    return(NULL)
  }

  conds <- vector("list", length(clause_raw))
  vals <- vector("list", length(clause_raw))

  for (i in seq_along(clause_raw)) {
    f <- clause_raw[[i]]
    if (!rlang::is_call(f, "~") || length(f) != 3) {
      return(NULL)
    }
    if (!is.null(attr(f, ".Environment", exact = TRUE))) {
      fallback_cause("a formula built outside the call keeps its own environment: dplyr evaluates its sides there, without the columns, and gives its result or error.")
      return(NULL)
    }
    cond_ir <- ir_parse_expr(f[[2]], env, schema)
    if (is.null(cond_ir)) {
      return(NULL)
    }
    # dplyr reads a bare `NA` condition as a logical NA (it never matches):
    # typed here, as inference would give it a sibling value's type. A literal
    # of another type is dplyr's error (a column condition: type_case_when()).
    if (identical(.subset2(cond_ir, "kind"), "lit")) {
      if (ir_is_untyped_na(cond_ir)) {
        cond_ir$type <- "BOOL8"
      } else if (!is.null(.subset2(cond_ir, "type")) && .subset2(cond_ir, "type") != "BOOL8") {
        fallback_cause(paste0("unsupported type: a `case_when()` condition of type ",
                              .subset2(cond_ir, "type"), " (dplyr requires a logical one)."))
        return(NULL)
      }
    }
    val_ir <- ir_parse_expr(f[[3]], env, schema)
    if (is.null(val_ir)) {
      return(NULL)
    }
    conds[[i]] <- cond_ir
    vals[[i]] <- val_ir
  }

  default_ir <- if (!is.null(default_raw)) {
    parsed_default <- ir_parse_expr(default_raw, env, schema)
    if (is.null(parsed_default)) {
      return(NULL)
    }
    parsed_default
  } else {
    ir_lit(value = NULL, type = NULL, na = TRUE)
  }

  values <- ir_resolve_value_nas(c(vals, list(default_ir)), schema)
  n_when <- length(conds)

  # dplyr sizes the conditions and the values separately
  # (case_when_size_common()): when every condition has one value and some
  # value, or the `.default`, has another size, it gives a size-1 deprecation
  # warning or the `.default` recycling error. The groups of a rowwise input
  # known to have rows are single rows, so every size is 1 there.
  if (all(vapply(conds, ir_is_group_scalar, logical(1), post = TRUE)) &&
      !all(vapply(values, ir_is_group_scalar, logical(1), post = TRUE)) &&
      !rowwise_groups_are_rows()) {
    fallback_cause("every condition of this `case_when()` has one value and some value has another size: dplyr gives its size-1 deprecation warning (or its `.default` size error).")
    return(NULL)
  }

  interleaved <- vector("list", n_when * 2L)
  interleaved[seq(1L, n_when * 2L, by = 2L)] <- conds
  interleaved[seq(2L, n_when * 2L, by = 2L)] <- values[seq_len(n_when)]

  ir_call("case_when", c(interleaved, values[n_when + 1L]), meta = list(n_when = n_when))
}

# Value-match and replacement clauses ------------------------------------------
#
# case_match()/recode_values() desugar into a case_when() over
# `x %in% old_values` conditions (`NA %in% NA` is TRUE, so `NA ~ "unknown"`
# replaces x's own NAs, as in dplyr). replace_values() and replace_when() keep
# `x`'s type, and `x` itself for unmatched rows, where case_when() would unify
# the values' types: they have an op of their own, "replace_when".
# when_all()/when_any() fold into a chain of `&`/`|`.

# replace_when(): the result is always `x`'s own type (arg 1), never a common
# type of the values.
type_replace_when <- function(arg_types) {
  n <- length(arg_types)
  value_idx <- c(1L, if (n >= 3L) seq(3L, n, by = 2L))  # x, val_1, ..., val_N
  ir_check_cast_to_x(arg_types[value_idx], "replace_when")
  arg_types[1]
}

# For the ops that cast other values into `x` (na_if(), replace_when()): any mix
# with a timestamp goes to the CPU. vctrs casts a Date to local midnight in a
# POSIXct `x`'s zone and rejects a POSIXct into a Date `x` or a number into
# either; the GPU would reinterpret or compare the raw ticks.
ir_check_cast_to_x <- function(types, op_name) {
  if (all(c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS") %in% types)) {
    stop_timestamp_needs_cpu(op_name, "(): can't combine a Date and a POSIXct on the GPU.")
  }
  if (any(types %in% cuplyr_timestamp_types) && length(unique(unname(types))) > 1L) {
    stop_timestamp_needs_cpu(op_name, "(): can't cast between a timestamp and ",
                             "another type on the GPU.")
  }
  invisible()
}

# Would vctrs' cast of a clause's matched values to `x`'s type fail (`1.5` for
# an integer `x`)? dplyr raises then, where `x %in% lhs` would compare in the
# common type and silently match nothing. Only logical, integer and double `x`
# are checked.
ir_value_match_lossy <- function(x_type, lhs_ir) {
  proto <- switch(x_type, BOOL8 = logical(), INT32 = integer(), FLOAT64 = double(), NULL)
  if (is.null(proto) || is.null(lhs_ir$value) || !is.atomic(lhs_ir$value)) {
    return(FALSE)
  }
  inherits(tryCatch(vctrs::vec_cast(lhs_ir$value, proto), error = identity), "error")
}

# The values of the two sides of a value-match clause that was built outside the
# call (`!!!helper()`, `rlang::new_formula()`). dplyr evaluates each side in the
# environment of the formula object, with no data mask, so it never sees the
# columns or the caller. NULL for a formula written in the call (it has no
# environment, and is parsed as usual). `list(lhs =, rhs =)` when each side is a
# constant or a symbol holding an atomic vector there. FALSE, with the cause
# recorded, when dplyr must evaluate it: any call, as a helper may define its
# own `toupper()` or `-`.
ir_spliced_clause_values <- function(f) {
  fenv <- attr(f, ".Environment", exact = TRUE)
  if (is.null(fenv)) {
    return(NULL)
  }
  if (!is.environment(fenv)) {
    fallback_cause("a formula whose environment is not an environment: dplyr reports it.")
    return(FALSE)
  }
  if (isTRUE(attr(f, "cuplyr_rewritten", exact = TRUE))) {
    # (a backstop: the across()/if_any()/if_all() expansions decline it first)
    fallback_cause(spliced_rewritten_reason)
    return(FALSE)
  }
  read_side <- function(side) {
    if (is.symbol(side)) {
      tryCatch(eval(side, fenv), error = function(e) NULL)
    } else if (is.call(side)) {
      NULL
    } else {
      side
    }
  }
  lhs <- read_side(f[[2]])
  rhs <- read_side(f[[3]])
  if (is.null(lhs) || is.null(rhs) || !is.atomic(lhs) || !is.atomic(rhs)) {
    fallback_cause("a formula built outside the call: the GPU takes such a formula only when each side is a constant or a variable of its own environment holding a vector; dplyr evaluates the rest there.")
    return(FALSE)
  }
  list(lhs = lhs, rhs = rhs)
}

# Why a value cast into `x` must go to dplyr, or NULL when it stays on the GPU.
# dplyr casts lag()/lead()'s `default`, na_if()'s `y` and the replacement values
# with vec_cast(), which stops on a lossy or incompatible cast where the GPU
# truncates. A constant is checked here with vctrs itself; any other value is
# data-dependent, so FLOAT64 into INT32/BOOL8 and INT32 into BOOL8 go to the
# CPU. INT64, factors and timestamps have their own checks. `what` names the
# value in the reason.
ir_value_cast_cpu_reason <- function(what, x_type, val_ir, schema) {
  protos <- list(BOOL8 = logical(), INT32 = integer(), FLOAT64 = double(), STRING = character())
  if (is.null(x_type) || !x_type %in% names(protos)) {
    return(NULL)
  }
  # unary minus of a literal is the constant it negates, but not of a NaN (the
  # GPU gives a non-null value, vctrs an NA)
  lit <- val_ir
  if (identical(lit$kind, "call") && identical(lit$op, "-") && length(lit$args) == 1L &&
      identical(lit$args[[1]]$kind, "lit") && lit$args[[1]]$type %in% c("INT32", "FLOAT64") &&
      !isTRUE(is.nan(lit$args[[1]]$value))) {
    lit <- lit$args[[1]]
  }
  if (identical(lit$kind, "lit")) {
    if (is.null(lit$value) || !is.atomic(lit$value) || length(lit$value) != 1L) {
      return(NULL)  # an untyped NA, or a vector: nothing to cast
    }
    v_type <- unname(lit$type)
  } else {
    v_type <- unname(tryCatch(ir_infer_type(val_ir, schema), error = function(e) NA_character_))
  }
  if (is.na(v_type) || !v_type %in% names(protos) || identical(v_type, x_type)) {
    return(NULL)
  }
  if (identical(lit$kind, "lit")) {
    if ((v_type == "BOOL8" && x_type %in% c("INT32", "FLOAT64")) ||
        (v_type == "INT32" && x_type == "FLOAT64")) {
      return(NULL)  # widening: never fails
    }
    value <- lit$value
    if (identical(val_ir$kind, "call")) {
      value <- -value
    }
    err <- tryCatch(vctrs::vec_cast(value, protos[[x_type]]), error = identity)
    if (inherits(err, "vctrs_error_cast_lossy")) {
      return(paste0(what, " can't be cast to the type of `x` without loss (vctrs): dplyr raises the error."))
    }
    if (inherits(err, "error")) {
      return(paste0(what, " has a type vctrs can't cast to the type of `x`: dplyr raises the error."))
    }
    return(NULL)
  }
  # any other value: only the pairs that can lose one (STRING mixes are not ours)
  if ((v_type == "INT32" && x_type == "BOOL8") ||
      (v_type == "FLOAT64" && x_type %in% c("BOOL8", "INT32"))) {
    r_names <- c(BOOL8 = "logical", INT32 = "integer", FLOAT64 = "double")
    return(paste0(what, " is ", r_names[[v_type]], " and `x` is ", r_names[[x_type]],
                  ": vctrs casts it only when no value is lost, so dplyr checks the data on the CPU."))
  }
  NULL
}

#' Shared clause-parsing helper for case_match()/recode_values()
#'
#' Both functions share an identical clause shape once "match by value" is
#' expressed as `%in%`: `f(x, old_values_1 ~ new_value_1, ..., <default_key>
#' = value)`. Builds `x %in% old_values_i` as each clause's condition
#' (reusing the existing `%in%` op verbatim, including its NA-matching
#' semantics) and hands the interleaved cond/value list to `ir_call(
#' "case_when", ...)` directly -- case_match()/recode_values() are, at the
#' IR level, indistinguishable from case_when() once desugared this way.
#'
#' Only the two-sided-formula clause interface is supported:
#' recode_values()'s `from=`/`to=`/`unmatched=`/`ptype=` vector-lookup-table
#' interface, and case_match()'s `.ptype=`, are NOT supported -- ANY named
#' argument other than `default_key` present in the call makes this return
#' `NULL` (caller falls back).
#'
#' A clause's LHS ("old value(s)") must resolve to a literal (a constant, a
#' `c(...)` vector, or an environment lookup) -- an LHS referencing a column
#' is unsupported (mirrors `%in%`'s own RHS restriction, since
#' that's exactly the op this desugars into). A STRING-vs-non-STRING type
#' mismatch between `x` and a clause's LHS is diagnosed here (mirroring
#' `na_if()`'s own STRING compatibility check) rather than surfacing as a
#' raw cudf cast error at lowering time.
#'
#' @param expr The raw `case_match(...)`/`recode_values(...)` call
#' @param env The quosure's environment
#' @param schema List with `names`/`types`
#' @param default_key `".default"` (case_match) or `"default"`
#'   (recode_values) -- the one named control argument supported
#' @return An `ir_call("case_when", ...)` node, or `NULL` if unsupported
#' @keywords internal
ir_parse_value_match_clauses <- function(expr, env, schema, default_key) {
  args_raw <- as.list(expr)[-1]
  if (length(args_raw) < 1) {
    return(NULL)  # need at least `.x`/`x`
  }
  arg_names <- names(args_raw)
  if (is.null(arg_names)) {
    arg_names <- rep("", length(args_raw))
  }

  # First positional (unnamed) argument is .x/x -- case_match()/
  # recode_values() both always take it first and unnamed in every
  # realistic call site (the same simplifying assumption if_else()/
  # case_when() already make for their own positional args).
  if (nzchar(arg_names[1])) {
    return(NULL)
  }
  x_raw <- args_raw[[1]]
  rest_raw <- args_raw[-1]
  rest_names <- arg_names[-1]

  unsupported_named <- set_diff(rest_names[nzchar(rest_names)], default_key)
  if (length(unsupported_named) > 0) {
    return(NULL)
  }

  default_pos <- which(rest_names == default_key)
  default_raw <- if (length(default_pos) == 1) rest_raw[[default_pos]] else NULL
  clause_raw <- if (length(default_pos) == 1) rest_raw[-default_pos] else rest_raw

  if (length(clause_raw) == 0) {
    return(NULL)  # nothing to match against
  }

  x_ir <- ir_parse_expr(x_raw, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }
  x_type <- unname(ir_infer_type(x_ir, schema))

  conds <- vector("list", length(clause_raw))
  vals <- vector("list", length(clause_raw))

  for (i in seq_along(clause_raw)) {
    f <- clause_raw[[i]]
    if (!rlang::is_call(f, "~") || length(f) != 3) {
      return(NULL)  # not a two-sided formula: unsupported shape
    }
    spliced <- ir_spliced_clause_values(f)
    if (isFALSE(spliced)) {
      return(NULL)
    }
    lhs_ir <- if (is.null(spliced)) {
      ir_parse_expr(f[[2]], env, schema, allow_vector = TRUE)
    } else {
      ir_lit_or_unsupported(spliced$lhs, allow_vector = TRUE)
    }
    if (is.null(lhs_ir) || !identical(lhs_ir$kind, "lit")) {
      return(NULL)  # non-literal (e.g. column-referencing) LHS: unsupported
    }
    if (!isTRUE(lhs_ir$na)) {
      lhs_type <- unname(ir_infer_type(lhs_ir, schema))
      if (identical(x_type, "DICTIONARY32") || identical(lhs_type, "DICTIONARY32")) {
        return(NULL)  # a factor needs dplyr's labels: CPU fallback (F18)
      }
      if (identical(x_type, "STRING") != identical(lhs_type, "STRING")) {
        stop("case_match()/recode_values(): can't convert the matched value (",
             lhs_type, ") to match the type of `x` (", x_type, ").", call. = FALSE)
      }
      if (ir_value_match_lossy(x_type, lhs_ir)) {
        return(NULL)  # vctrs' lossy-cast error: let dplyr raise it
      }
    }
    val_ir <- if (is.null(spliced)) {
      ir_parse_expr(f[[3]], env, schema)
    } else {
      ir_lit_or_unsupported(spliced$rhs)
    }
    if (is.null(val_ir)) {
      return(NULL)
    }
    conds[[i]] <- ir_call("%in%", list(x_ir, lhs_ir))
    vals[[i]] <- val_ir
  }

  default_ir <- if (!is.null(default_raw)) {
    parsed_default <- ir_parse_expr(default_raw, env, schema)
    if (is.null(parsed_default)) {
      return(NULL)
    }
    parsed_default
  } else {
    ir_lit(value = NULL, type = NULL, na = TRUE)  # synthesized untyped NA
  }

  values <- ir_resolve_value_nas(c(vals, list(default_ir)), schema)
  n_when <- length(conds)

  interleaved <- vector("list", n_when * 2L)
  interleaved[seq(1L, n_when * 2L, by = 2L)] <- conds
  interleaved[seq(2L, n_when * 2L, by = 2L)] <- values[seq_len(n_when)]

  ir_call("case_when", c(interleaved, values[n_when + 1L]), meta = list(n_when = n_when))
}

# A scalar recode() value by shape, as `list(value =, type = <typeof>)`: a
# length-1, attribute-free character, integer, double (not Inf or NaN) or
# logical constant, or unary `-` on a number. NULL for anything else. Nothing is
# evaluated.
ir_recode_scalar <- function(a, env, schema) {
  if (is.call(a) && length(a) == 2L && identical(a[[1]], as.name("-"))) {
    inner <- ir_recode_scalar(a[[2]], env, schema)
    if (is.null(inner) || !inner$type %in% c("integer", "double") || is.na(inner$value)) {
      return(NULL)
    }
    return(list(value = -inner$value, type = inner$type))
  }
  if (!is.atomic(a) || length(a) != 1L || !is.null(attributes(a)) ||
      !typeof(a) %in% c("character", "integer", "double", "logical")) {
    return(NULL)
  }
  if (is.double(a) && !is.na(a) && !is.finite(a)) {
    return(NULL)  # Inf
  }
  if (is.double(a) && is.nan(a)) {
    return(NULL)
  }
  list(value = a, type = typeof(a))
}

# `recode(.x, old = new, ..., .default =, .missing =)`, a POSITIVE allowlist:
# `.x` a bare STRING/INT32/FLOAT64 column that is no factor; scalar literals of
# one shared typeof; distinct keys, either names (whole numbers for an INT32
# `.x`) or positions; and, without `.default`, values of `.x`'s type (dplyr's
# "Unreplaced values treated as NA" warning depends on the data). NULL, dplyr's,
# for anything else. Lowers to one
# `recode_lookup(x, keys, values, default, missing)` node: one hash lookup on
# the GPU instead of a clause per key.
ir_parse_recode <- function(expr, env, schema) {
  head <- expr[[1]]
  target <- tryCatch(getExportedValue("dplyr", "recode"), error = function(e) NULL)
  resolved <- resolve_call_fn(head, env)
  if (is.null(target) || is.null(resolved) || !identical(resolved, target)) {
    return(NULL)
  }

  args <- as.list(expr)[-1]
  if (length(args) < 2L) {
    return(NULL)
  }
  arg_names <- names(args) %||% rep("", length(args))

  if (!arg_names[1] %in% c("", ".x")) {
    return(NULL)
  }
  if (rlang::is_missing(args[[1]]) || !is.symbol(args[[1]])) {
    return(NULL)
  }
  x_name <- as.character(args[[1]])
  idx <- match(x_name, schema$names)
  if (is.na(idx) || anyDuplicated(schema$names) > 0L ||
      !is.null(schema$factor_levels[[x_name]])) {
    return(NULL)
  }
  x_gpu <- unname(schema$types[idx])
  if (!x_gpu %in% c("STRING", "INT32", "FLOAT64")) {
    return(NULL)
  }
  x_r <- c(STRING = "character", INT32 = "integer", FLOAT64 = "double")[[x_gpu]]

  rest <- args[-1]
  rnames <- arg_names[-1]
  if (any(is.na(rnames)) || any(rnames == ".x")) {
    return(NULL)
  }
  is_ctl <- rnames %in% c(".default", ".missing")
  if (anyDuplicated(rnames[is_ctl]) > 0L) {
    return(NULL)
  }
  rep_names <- rnames[!is_ctl]
  if (any(startsWith(rep_names, "."))) {
    return(NULL)  # partial match of .x, typo of .default/.missing
  }
  reps <- rest[!is_ctl]
  if (length(reps) == 0L) {
    return(NULL)
  }

  # Scalar-by-shape values; an empty argument (`recode(x, a = )`) is NULL.
  parse_val <- function(i) {
    if (rlang::is_missing(rest[[i]])) NULL else ir_recode_scalar(rest[[i]], env, schema)
  }
  rep_pos <- which(!is_ctl)
  rep_vals <- lapply(rep_pos, parse_val)
  has_default <- ".default" %in% rnames
  has_missing <- ".missing" %in% rnames
  def_val <- if (has_default) parse_val(match(".default", rnames))
  mis_val <- if (has_missing) parse_val(match(".missing", rnames))
  all_vals <- c(rep_vals, if (has_default) list(def_val), if (has_missing) list(mis_val))
  if (any(vapply(all_vals, is.null, logical(1)))) {
    return(NULL)
  }
  val_type <- all_vals[[1]]$type
  if (!all(vapply(all_vals, function(v) identical(v$type, val_type), logical(1)))) {
    return(NULL)
  }
  if (!has_default && !identical(val_type, x_r)) {
    return(NULL)
  }

  named <- nzchar(rep_names)
  if (x_gpu == "STRING") {
    if (!all(named) || anyDuplicated(rep_names) > 0L) {
      return(NULL)
    }
    keys <- rep_names
  } else {
    if (any(named) && !all(named)) {
      return(NULL)
    }
    if (all(named)) {
      keys <- tryCatch(as.double(rep_names), warning = function(w) NULL)
      if (is.null(keys) || any(!is.finite(keys)) || anyDuplicated(keys) > 0L) {
        return(NULL)
      }
    } else {
      keys <- as.double(seq_along(reps))
    }
    if (x_gpu == "INT32") {
      if (any(keys != trunc(keys)) || any(abs(keys) > .Machine$integer.max)) {
        return(NULL)
      }
      keys <- as.integer(keys)
    }
  }

  # Every literal carries its own type (a bare NA would adopt a sibling's).
  lit_of <- function(v) {
    if (is.na(v)) {
      ir_lit(value = NULL, type = gpu_type_from_r(v), na = TRUE)
    } else {
      ir_lit_from_r(v)
    }
  }
  x_ir <- ir_col(x_name)
  na_of_t <- switch(val_type,
    character = NA_character_, integer = NA_integer_, double = NA_real_, logical = NA)

  # A missing `.x` row never matches a key and, with `.default`/`.missing`, is
  # only replaced by `.missing`. dplyr's is.na() also covers NaN, so a FLOAT64
  # `.x` takes the step with neither argument too: such a row becomes NA.
  na_step <- has_default || has_missing || x_gpu == "FLOAT64"
  vals <- vapply(rep_vals, function(v) v$value, FUN.VALUE = vector(val_type, 1L))
  ir_call("recode_lookup", list(
    x_ir,
    ir_lit(value = keys, type = x_gpu),
    ir_lit(value = vals, type = gpu_type_from_r(vals)),
    if (has_default) lit_of(def_val$value) else x_ir,
    lit_of(if (has_missing) mis_val$value else na_of_t)
  ), meta = list(na_step = na_step))
}

#' Parse `case_match(.x, old_values ~ new_value, ..., .default=, .ptype=)`
#'
#' See [ir_parse_value_match_clauses()] -- `case_match()` is deprecated in
#' dplyr 1.2.1 in favor of `recode_values()`/`replace_values()` (verified:
#' calling it emits a lifecycle warning), but is still exported and
#' functional, so it's implemented identically to `recode_values()`'s formula interface, just with `.default`
#' as the named key instead of `default`.
#'
#' @keywords internal
ir_parse_case_match <- function(expr, env, schema) {
  ir_parse_value_match_clauses(expr, env, schema, default_key = ".default")
}

#' Parse `recode_values(x, old_values ~ new_value, ..., default=, unmatched=, ptype=)`
#'
#' See [ir_parse_value_match_clauses()]. `from=`/`to=`/`unmatched=`/`ptype=`
#' are not supported.
#'
#' @keywords internal
ir_parse_recode_values <- function(expr, env, schema) {
  ir_parse_value_match_clauses(expr, env, schema, default_key = "default")
}

#' Parse `replace_values(x, old_values ~ new_value, ..., from=, to=)`
#'
#' Value-match clauses like [ir_parse_value_match_clauses()] (`x %in%
#' old_values_i`), but TYPE STABLE: the result always keeps `x`'s own type,
#' and unmatched rows keep `x` itself (there is no `.default=`/`default=`
#' argument at all) -- expressed as a dedicated `ir_call("replace_when",
#' ...)` node (see `type_replace_when()` and this file's module comment
#' above) rather than reusing `case_when`'s node, since case_when's own
#' common-type-unify rule is wrong here.
#'
#' Only the two-sided-formula clause interface is supported:
#' `from=`/`to=` (the vector-lookup-table interface) being present at all
#' makes this return `NULL` (fall back).
#'
#' @keywords internal
ir_parse_replace_values <- function(expr, env, schema) {
  args_raw <- as.list(expr)[-1]
  if (length(args_raw) < 2) {
    return(NULL)  # need x + at least one clause
  }
  arg_names <- names(args_raw)
  if (is.null(arg_names)) {
    arg_names <- rep("", length(args_raw))
  }
  if (nzchar(arg_names[1])) {
    return(NULL)
  }
  if (any(nzchar(arg_names[-1]))) {
    return(NULL)  # from=/to=: not implemented this wave
  }

  x_raw <- args_raw[[1]]
  clause_raw <- args_raw[-1]

  x_ir <- ir_parse_expr(x_raw, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }
  x_type <- unname(ir_infer_type(x_ir, schema))

  interleaved <- vector("list", length(clause_raw) * 2L)
  for (i in seq_along(clause_raw)) {
    f <- clause_raw[[i]]
    if (!rlang::is_call(f, "~") || length(f) != 3) {
      return(NULL)
    }
    spliced <- ir_spliced_clause_values(f)
    if (isFALSE(spliced)) {
      return(NULL)
    }
    lhs_ir <- if (is.null(spliced)) {
      ir_parse_expr(f[[2]], env, schema, allow_vector = TRUE)
    } else {
      ir_lit_or_unsupported(spliced$lhs, allow_vector = TRUE)
    }
    if (is.null(lhs_ir) || !identical(lhs_ir$kind, "lit")) {
      return(NULL)
    }
    if (!isTRUE(lhs_ir$na)) {
      lhs_type <- unname(ir_infer_type(lhs_ir, schema))
      if (identical(x_type, "DICTIONARY32") || identical(lhs_type, "DICTIONARY32")) {
        return(NULL)  # a factor needs dplyr's labels: CPU fallback (F18)
      }
      if (identical(x_type, "STRING") != identical(lhs_type, "STRING")) {
        stop("replace_values(): can't convert the matched value (", lhs_type,
             ") to match the type of `x` (", x_type, ").", call. = FALSE)
      }
      if (ir_value_match_lossy(x_type, lhs_ir)) {
        return(NULL)  # vctrs' lossy-cast error: let dplyr raise it
      }
    }
    val_ir <- if (is.null(spliced)) {
      ir_parse_expr(f[[3]], env, schema)
    } else {
      ir_lit_or_unsupported(spliced$rhs)
    }
    if (is.null(val_ir)) {
      return(NULL)
    }
    if (!(identical(val_ir$kind, "lit") && isTRUE(val_ir$na) && is.null(val_ir$type))) {
      val_type <- unname(ir_infer_type(val_ir, schema))
      if (identical(x_type, "DICTIONARY32") || identical(val_type, "DICTIONARY32")) {
        return(NULL)  # a factor needs dplyr's labels: CPU fallback (F18)
      }
      if (identical(x_type, "STRING") != identical(val_type, "STRING")) {
        stop("replace_values(): can't convert a replacement value (", val_type,
             ") to match the type of `x` (", x_type, ").", call. = FALSE)
      }
      cast_why <- ir_value_cast_cpu_reason("a replacement value", x_type, val_ir, schema)
      if (!is.null(cast_why)) {
        fallback_cause(cast_why)
        return(NULL)
      }
    }
    interleaved[[2 * i - 1]] <- ir_call("%in%", list(x_ir, lhs_ir))
    interleaved[[2 * i]] <- val_ir
  }

  ir_call("replace_when", c(list(x_ir), interleaved), meta = list(n_when = length(clause_raw)))
}

#' Parse `replace_when(x, cond1 ~ val1, ..., condN ~ valN)`
#'
#' Boolean-condition clauses -- exactly `case_when()`'s own clause shape,
#' see [ir_parse_case_when()] -- but TYPE STABLE to `x`, with `x` itself as
#' the implicit, non-overridable final "default" (unmatched rows keep their
#' original `x` value; there is no `.default=`/`default=` argument at all).
#' Lowered via the same dedicated "replace_when" op as
#' [ir_parse_replace_values()].
#'
#' No named arguments are supported (the real `replace_when()`
#' signature is just `replace_when(x, ...)` anyway) -- any named dot present
#' makes this return `NULL` (fall back).
#'
#' @keywords internal
ir_parse_replace_when <- function(expr, env, schema) {
  args_raw <- as.list(expr)[-1]
  if (length(args_raw) < 2) {
    return(NULL)  # need x + at least one clause
  }
  arg_names <- names(args_raw)
  if (is.null(arg_names)) {
    arg_names <- rep("", length(args_raw))
  }
  if (nzchar(arg_names[1])) {
    return(NULL)
  }
  if (any(nzchar(arg_names[-1]))) {
    return(NULL)  # no named controls supported this wave
  }

  x_raw <- args_raw[[1]]
  clause_raw <- args_raw[-1]

  x_ir <- ir_parse_expr(x_raw, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }
  x_type <- unname(ir_infer_type(x_ir, schema))

  interleaved <- vector("list", length(clause_raw) * 2L)
  for (i in seq_along(clause_raw)) {
    f <- clause_raw[[i]]
    if (!rlang::is_call(f, "~") || length(f) != 3) {
      return(NULL)
    }
    if (!is.null(attr(f, ".Environment", exact = TRUE))) {
      fallback_cause("a formula built outside the call keeps its own environment: dplyr evaluates its sides there, without the columns, and gives its result or error.")
      return(NULL)
    }
    cond_ir <- ir_parse_expr(f[[2]], env, schema)
    if (is.null(cond_ir)) {
      return(NULL)
    }
    val_ir <- ir_parse_expr(f[[3]], env, schema)
    if (is.null(val_ir)) {
      return(NULL)
    }
    if (!(identical(val_ir$kind, "lit") && isTRUE(val_ir$na) && is.null(val_ir$type))) {
      val_type <- unname(ir_infer_type(val_ir, schema))
      if (identical(x_type, "DICTIONARY32") || identical(val_type, "DICTIONARY32")) {
        return(NULL)  # a factor needs dplyr's labels: CPU fallback (F18)
      }
      if (identical(x_type, "STRING") != identical(val_type, "STRING")) {
        stop("replace_when(): can't convert a replacement value (", val_type,
             ") to match the type of `x` (", x_type, ").", call. = FALSE)
      }
      cast_why <- ir_value_cast_cpu_reason("a replacement value", x_type, val_ir, schema)
      if (!is.null(cast_why)) {
        fallback_cause(cast_why)
        return(NULL)
      }
    }
    interleaved[[2 * i - 1]] <- cond_ir
    interleaved[[2 * i]] <- val_ir
  }

  ir_call("replace_when", c(list(x_ir), interleaved), meta = list(n_when = length(clause_raw)))
}

# when_all()/when_any() as a chain of `&`/`|`. `na_rm = TRUE` treats an NA as
# the operator's identity element (`when_any(NA, na_rm = TRUE)` is FALSE); it
# does not drop NAs from the result. NULL for `size=` or no dots at all.
ir_parse_when_reduce <- function(expr, env, schema, fn_name) {
  args_raw <- as.list(expr)[-1]
  arg_names <- names(args_raw)
  if (is.null(arg_names)) {
    arg_names <- rep("", length(args_raw))
  }

  unsupported_named <- set_diff(arg_names[nzchar(arg_names)], "na_rm")
  if (length(unsupported_named) > 0) {
    return(NULL)
  }

  na_rm_pos <- which(arg_names == "na_rm")
  if (length(na_rm_pos) > 1) {
    return(NULL)  # dplyr's own "matched by multiple actual arguments" error
  }
  na_rm <- FALSE
  if (length(na_rm_pos) == 1) {
    na_rm <- ir_na_flag_value(args_raw[[na_rm_pos]], env, schema)
    if (is.null(na_rm)) {
      return(NULL)
    }
  }

  dot_raw <- if (length(na_rm_pos) == 1) args_raw[-na_rm_pos] else args_raw
  dot_names <- if (length(na_rm_pos) == 1) arg_names[-na_rm_pos] else arg_names
  if (any(nzchar(dot_names))) {
    return(NULL)
  }
  if (length(dot_raw) == 0) {
    return(NULL)
  }

  fold_op <- if (identical(fn_name, "when_all")) "&" else "|"
  identity_value <- identical(fn_name, "when_all")  # TRUE for &, FALSE for |

  parsed <- vector("list", length(dot_raw))
  for (i in seq_along(dot_raw)) {
    node <- ir_parse_expr(dot_raw[[i]], env, schema)
    if (is.null(node)) {
      return(NULL)
    }
    if (na_rm) {
      node <- ir_call("coalesce", list(node, ir_lit_from_r(identity_value)))
    }
    parsed[[i]] <- node
  }

  Reduce(function(a, b) ir_call(fold_op, list(a, b)), parsed)
}

# Window functions with named controls -----------------------------------------
#
# lag()/lead(), first()/last()/nth(), ntile() and order_by()/with_order() have
# controls that can be omitted or given out of position, which the registry's
# positional loop can't express: their arguments are bound with
# rlang::call_match() against a prototype with dplyr's formals.

# Evaluate an argument that must be a constant, as `list(ok =, value =)`.
# `ok = FALSE`, unevaluated, when it reads a column of `schema` (dplyr's mask
# finds a column before an environment variable of the same name) or reaches the
# data mask by name. Also when it raises an error, when it warns in a screened
# verb call (ir_fold_eval()), and for an integer64 unless `allow_int64`: vctrs
# casts or rejects that one, and its bits are not a number.
ir_eval_constant <- function(raw_expr, env, schema, allow_int64 = FALSE) {
  if (ir_fold_reaches_mask(raw_expr)) {
    return(list(ok = FALSE, value = NULL))
  }
  # (a literal needs no walk)
  if (is.language(raw_expr) && expr_has_column_ref(raw_expr, schema)) {
    return(list(ok = FALSE, value = NULL))
  }
  # (an empty mask, so that `.env$x` resolves to the environment)
  got <- ir_fold_eval(rlang::eval_tidy(raw_expr, data = list(), env = env))
  if (is.null(got) || !is.null(got$declined)) {
    return(list(ok = FALSE, value = NULL))
  }
  if (inherits(got$value, "integer64") && !allow_int64) {
    list(ok = FALSE, value = NULL)
  } else {
    list(ok = TRUE, value = got$value)
  }
}

# The value of an NA flag argument (`na.rm =` / `na_rm =`) when it is a single
# TRUE or FALSE. NULL (run it in dplyr) for a value base R or dplyr would coerce
# (`1`, `"yes"`) or reject (`NA`, a vector), and for one that is no constant
# (ir_eval_constant()).
ir_na_flag_value <- function(raw_expr, env, schema) {
  # (a written TRUE/FALSE needs no evaluation)
  if (is.logical(raw_expr) && length(raw_expr) == 1L && !is.na(raw_expr) && is.null(attributes(raw_expr))) {
    return(as.vector(raw_expr))
  }
  if (expr_has_column_ref(raw_expr, schema)) {
    return(NULL)
  }
  evaluated <- ir_eval_constant(raw_expr, env, schema)
  value <- evaluated$value
  if (!evaluated$ok || !is.logical(value) || length(value) != 1L || is.na(value)) {
    return(NULL)
  }
  as.vector(value)
}

# Was `name` written in the call? By name: `f(x, na_rm = NULL)` gives the
# argument as NULL, which R and dplyr reject where the default is not NULL, and
# `present_args$na_rm` can't tell it from an absent one.
ir_arg_supplied <- function(present_args, name) {
  name %in% names(present_args)
}

# `lag(x, n = 1L, default = NULL, order_by = NULL)` / `lead(...)`: a
# non-negative whole constant `n` and a constant scalar `default` only.
# `lag(x, order_by = y)` gives the same `meta$order_override` as
# `order_by(y, lag(x))`.
ir_parse_shift_call <- function(expr, env, schema, fn_name) {
  proto <- function(x, n = 1L, default = NULL, order_by = NULL) NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]

  order_override <- NULL
  if (!is.null(present_args$order_by)) {
    order_override <- ir_parse_order_ref(present_args$order_by, schema)
    if (is.null(order_override)) {
      return(NULL)
    }
  }
  if (is.null(present_args$x)) {
    return(NULL)
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }

  n_value <- 1L
  # presence by name: `n = NULL` is dplyr's error, not the default
  if (ir_arg_supplied(present_args, "n")) {
    n_eval <- ir_eval_constant(present_args$n, env, schema)
    n_val <- n_eval$value
    # A Period/Duration `n` is dplyr's error to raise
    if (!n_eval$ok || is_timespan_value(n_val) || !is.numeric(n_val) || length(n_val) != 1 ||
        is.na(n_val) || n_val != round(n_val) || n_val < 0) {
      return(NULL)
    }
    n_value <- as.integer(n_val)
  }

  default_ir <- NULL
  if (!is.null(present_args$default)) {
    # an integer64 default is read here, for an integer64 `x` only
    default_eval <- ir_eval_constant(present_args$default, env, schema, allow_int64 = TRUE)
    if (!default_eval$ok) {
      return(NULL)
    }
    default_val <- default_eval$value
    if (inherits(default_val, "integer64") &&
        !identical(unname(tryCatch(ir_infer_type(x_ir, schema), error = function(e) NA_character_)), "INT64")) {
      return(NULL)  # vctrs casts it to x's type
    }
    if (!is.null(default_val)) {
      if (is_timespan_value(default_val)) {
        return(NULL)  # a Period/Duration default is not a plain number
      }
      if (!is.atomic(default_val) || length(default_val) != 1) {
        return(NULL)
      }
      default_ir <- ir_lit_from_r(default_val)
      # (`meta` is outside ir_infer_type()'s walk, so a fractional Date default
      # is checked here)
      ir_check_ts_lit(default_ir)
      # A Date default for a POSIXct `x` or the reverse: vctrs casts it (local
      # midnight) or rejects it, the GPU would reinterpret its ticks
      x_type <- unname(ir_infer_type(x_ir, schema))
      def_type <- unname(default_ir$type)
      if (!isTRUE(default_ir$na) && !identical(x_type, def_type) &&
          any(c(x_type, def_type) %in% cuplyr_timestamp_types)) {
        return(NULL)
      }
      cast_why <- ir_value_cast_cpu_reason("`default`", x_type, default_ir, schema)
      if (!is.null(cast_why)) {
        fallback_cause(cast_why)
        return(NULL)
      }
    }
  }

  ir_call(fn_name, list(x_ir), meta = list(n = n_value, default = default_ir,
                                            order_override = order_override))
}

# `first(x)` / `last(x)` / `nth(x, n)` with a non-zero whole constant `n`, and
# `order_by=`. `default=` and a written `na_rm=` go to dplyr.
ir_parse_first_last_nth <- function(expr, env, schema, fn_name) {
  proto <- if (identical(fn_name, "nth")) {
    function(x, n, order_by = NULL, default = NULL, na_rm = FALSE) NULL
  } else {
    function(x, order_by = NULL, default = NULL, na_rm = FALSE) NULL
  }

  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]

  if (!is.null(present_args$default) || ir_arg_supplied(present_args, "na_rm")) {
    return(NULL)  # (`na_rm = NULL` is dplyr's error)
  }
  if (is.null(present_args$x)) {
    return(NULL)
  }

  order_override <- NULL
  if (!is.null(present_args$order_by)) {
    order_override <- ir_parse_order_ref(present_args$order_by, schema)
    if (is.null(order_override)) {
      return(NULL)
    }
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }

  if (identical(fn_name, "nth")) {
    if (is.null(present_args$n)) {
      return(NULL)
    }
    n_eval <- ir_eval_constant(present_args$n, env, schema)
    n_val <- n_eval$value
    if (!n_eval$ok || is_timespan_value(n_val) || !is.numeric(n_val) || length(n_val) != 1 ||
        is.na(n_val) || n_val != round(n_val) || n_val == 0) {
      return(NULL)  # (a Period/Duration `n` is dplyr's error to raise)
    }
    return(ir_call("nth", list(x_ir),
                    meta = list(n = as.integer(n_val), order_override = order_override)))
  }

  ir_call(fn_name, list(x_ir), meta = list(order_override = order_override))
}

# Rank-family functions that accept `desc(e)` as their value argument.
ir_rank_desc_fns <- c("row_number", "min_rank", "dense_rank", "percent_rank",
                      "cume_dist")

# TRUE iff `expr` is, or holds anywhere in its call tree, a quosure of the
# missing argument (what `{{ v }}` becomes when `v` was not supplied).
ir_has_missing_quosure <- function(expr) {
  if (rlang::is_quosure(expr)) {
    return(rlang::quo_is_missing(expr) || ir_has_missing_quosure(rlang::quo_get_expr(expr)))
  }
  if (rlang::is_missing(expr) || !is.call(expr)) {
    return(FALSE)
  }
  any(vapply(as.list(expr), ir_has_missing_quosure, logical(1)))
}

# `e` for a call `desc(e)` / `dplyr::desc(e)` (one argument), else `NULL`.
# A quosure spliced in by a wrapper (`{{ }}`) is looked through, and `e` then
# comes back as a quosure of that environment, not the caller's.
ir_unwrap_desc <- function(expr) {
  quo_env <- NULL
  if (rlang::is_quosure(expr)) {
    quo_env <- rlang::quo_get_env(expr)
    expr <- rlang::quo_get_expr(expr)
  }
  if (!is.call(expr) || length(expr) != 2L || (!is.null(names(expr)) && nzchar(names(expr)[2]))) {
    return(NULL)
  }
  head <- expr[[1]]
  if (is.call(head) && length(head) == 3 && identical(head[[1]], as.symbol("::")) &&
      identical(head[[2]], as.symbol("dplyr"))) {
    head <- head[[3]]
  }
  if (!is.symbol(head) || !identical(as.character(head), "desc")) {
    return(NULL)
  }
  if (is.null(quo_env)) expr[[2]] else rlang::new_quosure(expr[[2]], quo_env)
}

# A window's order argument as `list(col =, desc =)`: a bare column,
# `desc(column)` or `-column`. NULL for anything else, a general expression
# (`order_by(a + b, ...)`) included.
ir_parse_order_ref <- function(expr, schema) {
  if (is.symbol(expr)) {
    col <- as.character(expr)
    if (!(col %in% schema$names)) {
      return(NULL)
    }
    return(list(col = col, desc = FALSE))
  }

  if (is.call(expr) && length(expr) == 2) {
    head <- expr[[1]]
    if (is.call(head) && length(head) == 3 && identical(head[[1]], as.symbol("::"))) {
      head <- head[[3]]  # strip namespace: dplyr::desc -> desc
    }
    # `desc(foo = y)` is an "unused argument" error in dplyr: only desc()'s own
    # `x` name (or none) is that column
    arg_name <- if (is.null(names(expr))) "" else names(expr)[[2]]
    if (is.symbol(head) && as.character(head) %in% c("desc", "-") &&
        arg_name %in% c("", if (identical(as.character(head), "desc")) "x")) {
      inner <- expr[[2]]
      if (!is.symbol(inner)) {
        return(NULL)
      }
      col <- as.character(inner)
      if (!(col %in% schema$names)) {
        return(NULL)
      }
      type <- unname(schema$types[match(col, schema$names)])
      if (length(type) != 1L || is.na(type)) {
        return(NULL)
      }
      if (identical(as.character(head), "-")) {
        # `-f` on a factor: dplyr warns and ignores the order
        if (type == "DICTIONARY32") {
          if (ir_factor_rule(ir_call("-", list(ir_col(col))), schema) == "cpu") {
            return(NULL)
          }
        } else if (!(type %in% ir_negatable_types)) {
          return(NULL)  # `-s` / `-date` is an error in R
        }
      } else if (type == "STRING" && !session_collation_is_c()) {
        # desc() is `-xtfrm(s)`: the session collation orders it, the GPU sorts
        # bytes
        return(NULL)
      } else if (type == "INT64") {
        # (bit64 has no xtfrm() method; `-x` is bit64's negation)
        fallback_cause("`desc()` of an integer64 is `-xtfrm()` of its bits in dplyr: not on the GPU.")
        return(NULL)
      }
      return(list(col = col, desc = TRUE))
    }
  }

  NULL
}

# The GPU types R's unary minus is defined for (`-col` is an error for a string
# or a Date/POSIXct).
ir_negatable_types <- c("INT32", "INT64", "FLOAT64", "BOOL8")

# TRUE iff `ir` provably has one value per row. with_order() needs that of the
# argument it permutes (dplyr stops on a scalar: "`order_by` must have size 1").
ir_is_row_sized <- function(ir) {
  if (identical(ir$kind, "col")) {
    return(TRUE)
  }
  if (!identical(ir$kind, "call")) {
    return(FALSE)
  }
  entry <- ir_call_registry[[ir$op]]
  if (!is.null(entry) && !is.null(entry$window)) {
    if (identical(entry$window$kind, "agg")) {
      return(FALSE)
    }
    if (length(ir$args) == 0L) {
      return(identical(ir$op, "row_number"))
    }
    return(ir_is_row_sized(ir$args[[1]]))
  }
  any(vapply(ir$args, ir_is_row_sized, logical(1)))
}

# Window ops whose value does not depend on the row order.
ir_order_invariant_aggs <- c("sum", "n", "mean", "min", "max", "sd", "var",
                             "median", "n_distinct")
ir_order_invariant_ranks <- c("min_rank", "dense_rank", "percent_rank", "cume_dist")

# Apply `order_ref` to every window node of `ir`, the windows the head
# function's own parse built. NULL when some window can't take it exactly (see
# ir_parse_with_order()).
ir_order_windows <- function(ir, order_ref) {
  ok <- TRUE
  walk <- function(node) {
    if (!ok || !identical(node$kind, "call")) {
      return(node)
    }
    entry <- ir_call_registry[[node$op]]
    if (is.null(entry) || is.null(entry$window)) {
      node$args <- lapply(node$args, walk)
      return(node)
    }
    kind <- entry$window$kind
    if (kind %in% c("scan", "shift", "rolling")) {
      # (defensive: with_order() captures an `order_by =` argument, so none can
      # carry one)
      if (!is.null(node$meta$order_override)) {
        ok <<- FALSE
        return(node)
      }
      node$args <- lapply(node$args, walk)
      node$meta$order_override <- order_ref
      return(node)
    }
    if (identical(kind, "rank")) {
      if (identical(node$op, "row_number") && length(node$args) == 0L &&
          is.null(node$meta$order_override)) {
        # the position in the frame sorted by group + order
        node$meta$order_override <- order_ref
        return(node)
      }
      if (node$op %in% ir_order_invariant_ranks) {
        node$args <- lapply(node$args, walk)
        return(node)
      }
      if (identical(node$op, "row_number") && length(node$args) == 1L &&
          is.null(node$meta$order_override)) {
        # row_number(x) of `x[o]`, permuted back: x's ties are broken by the
        # order, then by row. The frame sorts by x, then the order
        # (extract_one_window_call()).
        node$meta$order_override <- c(order_ref, list(by_value = TRUE))
        return(node)
      }
      ok <<- FALSE
      return(node)
    }
    if (identical(kind, "agg") && node$op %in% ir_order_invariant_aggs) {
      node$args <- lapply(node$args, walk)
      return(node)
    }
    ok <<- FALSE  # first/last/nth, an unknown window
    node
  }
  out <- walk(ir)
  if (ok) out else NULL
}

# `ir` with every column `name` replaced by `repl`, in the arguments and in the
# IR nodes `meta` keeps.
ir_subst_col <- function(ir, name, repl) {
  if (identical(ir$kind, "col")) {
    return(if (identical(ir$name, name)) repl else ir)
  }
  if (!identical(ir$kind, "call")) {
    return(ir)
  }
  ir$args <- lapply(ir$args, ir_subst_col, name = name, repl = repl)
  for (m in names(ir$meta)) {
    node <- ir$meta[[m]]
    if (is.list(node) && !is.null(node$kind)) {
      ir$meta[m] <- list(ir_subst_col(node, name, repl))
    }
  }
  ir
}

# dplyr's `with_order(o, f, a1, ...)`, which is what `order_by()` is, evaluates
# `a1` and `...` in ROW order, permutes only `a1` into `o` order (stable, NA
# last), calls `f(a1[perm], ...)` and permutes the result back. Hence:
# * the windows `f` itself builds (cumsum(), or the cumsum() and row_number() of
#   cummean()) run in `o` order: each gets `meta$order_override`;
# * windows inside `a1` run in row order and get no override;
# * an elementwise `f` whose other arguments are scalars is the plain row-order
#   value; with another row-sized argument it is `f(a1, b[inverse perm])`, which
#   has no native form.
# Everything dplyr rejects (a scalar `a1`, an aggregate `f`) and everything the
# frame can't do exactly (`ntile(x)`'s ties, `first`/`last`/`nth`, a nested
# `order_by()`) is NULL, so dplyr gives its value or error: never an unordered
# native result.
#
# Every user sub-expression is evaluated at most once, in dplyr's order: `a1`,
# then the others. So `a1` is parsed once: when it is not a plain column, `f` is
# parsed over a placeholder column of its type (and zone), the order is applied
# to that tree, and `a1`'s IR then replaces the placeholder. Parsing it again
# would run a column-free call inside it (`cumsum(x + runif(1))`) a second time.
#
# `order_ref` is ir_parse_order_ref()'s; `head`, `a1` and `rest` (a named list)
# are raw expressions.
ir_parse_with_order <- function(order_ref, head, a1, rest, env, schema) {
  if (is.call(head) && length(head) == 3 && identical(head[[1]], as.symbol("::"))) {
    head_name <- head[[3]]
  } else {
    head_name <- head
  }
  if (!is.symbol(head_name) ||
      as.character(head_name) %in% c("order_by", "with_order")) {
    return(NULL)
  }

  # Every other argument must be a non-NULL scalar: dplyr doesn't permute a
  # row-sized one, which no native op expresses, and the parse hooks read NULL
  # as an absent argument (`lag(x, n = NULL)` is dplyr's error). All are checked
  # for a column reference before anything is evaluated, so a call that goes to
  # the CPU for that reason has run nothing here.
  for (arg in rest) {
    if (expr_has_column_ref(arg, schema) || ir_fold_reaches_mask(arg, schema)) {
      return(NULL)
    }
  }

  # The value-only rank functions don't see the order: the plain call is the
  # value, parsed whole, as `desc(x)` in `min_rank(desc(x))` is no expression of
  # its own. This is the first argument's one evaluation.
  if (as.character(head_name) %in% ir_order_invariant_ranks && length(rest) == 0L) {
    plain <- ir_parse_expr(as.call(list(head, a1)), env, schema)
    if (!is.null(plain) && identical(plain$kind, "call") &&
        identical(ir_call_registry[[plain$op]]$window$kind, "rank") &&
        ir_is_row_sized(plain$args[[1]])) {
      return(plain)
    }
    return(NULL)
  }

  # row_number(desc(x)): x ranked descending (`rank_desc`), ties by the order
  rank_desc <- FALSE
  if (identical(as.character(head_name), "row_number") && length(rest) == 0L &&
      !is.null(inner <- ir_unwrap_desc(a1))) {
    a1 <- inner
    rank_desc <- TRUE
  }

  # The first argument's one evaluation (dplyr evaluates it before `...`).
  a1_ir <- ir_parse_expr(a1, env, schema)
  if (is.null(a1_ir) || !ir_is_row_sized(a1_ir)) {
    return(NULL)
  }
  if (rank_desc) {
    # (an integer64 is ranked by its bits, a string in the session collation:
    # see ir_parse_expr())
    type <- unname(tryCatch(ir_infer_type(a1_ir, schema), error = function(e) NA_character_))
    if (identical(type, "INT64") ||
        (!session_collation_is_c() && (is.na(type) || identical(type, "STRING")))) {
      return(NULL)
    }
  }

  # The others, each evaluated once; the call is parsed with the VALUE in its
  # place.
  for (i in seq_along(rest)) {
    got <- ir_fold_eval(rlang::eval_tidy(rest[[i]], data = list(), env = env))
    value <- if (is.null(got) || !is.null(got$declined)) list(ok = FALSE, value = NULL) else
      list(ok = TRUE, value = got$value)
    if (!value$ok || !is.atomic(value$value) || length(value$value) != 1L) {
      return(NULL)
    }
    rest[i] <- list(value$value)
  }

  placeholder <- NULL
  # (a copy that grows `names` doesn't keep a many-dot mutate()'s hash)
  call_schema <- schema_unhash(schema)
  if (identical(a1_ir$kind, "col")) {
    # A column (`x`, `.data$x`): its name evaluates nothing, and the hooks
    # see the real column (factor levels, zone)
    call_a1 <- as.symbol(a1_ir$name)
  } else {
    a1_type <- tryCatch(unname(ir_infer_type(a1_ir, schema)), error = function(e) NA_character_)
    # A placeholder carries a type and a zone, not factor levels
    if (length(a1_type) != 1L || is.na(a1_type) || a1_type == "DICTIONARY32" ||
        (a1_type %in% cuplyr_timestamp_types &&
         !a1_type %in% c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS"))) {
      return(NULL)
    }
    placeholder <- unique_temp_name("..order_by_a1..", schema$names)
    call_schema$names <- c(schema$names, placeholder)
    call_schema$types <- c(schema$types, a1_type)
    if (a1_type == "TIMESTAMP_MICROSECONDS") {
      zone <- tryCatch(ir_infer_tz(a1_ir, schema), error = function(e) NULL)
      if (is.null(zone)) {
        return(NULL)
      }
      call_schema$tz <- tz_from_positions(call_schema$names, call_schema$types,
                                          c(tz_by_position(schema), zone))
    }
    call_a1 <- as.symbol(placeholder)
  }

  call_ir <- ir_parse_expr(as.call(c(list(head, call_a1), rest)), env, call_schema)
  if (is.null(call_ir)) {
    return(NULL)
  }
  if (identical(call_ir$kind, "call")) {
    entry <- ir_call_registry[[call_ir$op]]
    if (!is.null(entry) && identical(entry$window$kind, "agg")) {
      return(NULL)  # an aggregate has no row to put back
    }
  }
  if (rank_desc) {
    if (!identical(call_ir$kind, "call") || !identical(call_ir$op, "row_number")) {
      return(NULL)
    }
    call_ir$meta$rank_desc <- TRUE
  }
  call_ir <- ir_order_windows(call_ir, order_ref)
  if (is.null(call_ir) || is.null(placeholder)) {
    return(call_ir)
  }
  ir_subst_col(call_ir, placeholder, a1_ir)
}

# Bind the arguments of `with_order(order_by, fun, x, ...)` the way R does
# (`present`: the call_match()ed call) and parse. `NULL` when `x` is absent
# or `fun` is not a (namespaced) function name.
ir_parse_with_order_args <- function(present, env, schema) {
  args <- as.list(present)[-1]
  if (is.null(args[["order_by"]]) || is.null(args[["fun"]]) || is.null(args[["x"]])) {
    return(NULL)
  }
  order_ref <- ir_parse_order_ref(args[["order_by"]], schema)
  if (is.null(order_ref)) {
    return(NULL)
  }
  rest <- args[!(names(args) %in% c("order_by", "fun", "x"))]
  if (any(vapply(rest, function(a) rlang::is_missing(a) || identical(a, quote(...)), logical(1)))) {
    return(NULL)
  }
  ir_parse_with_order(order_ref, args[["fun"]], args[["x"]], rest, env, schema)
}

#' Parse `order_by(order_by, call)`
#'
#' dplyr rewrites it to `with_order(order_by, <head of call>, <args of
#' call>)`, so this builds that call, lets R bind its arguments (a name
#' `with_order()` would capture, such as `lag(x, order_by = y)`, makes the
#' call an error, i.e. `NULL` here) and parses it like [ir_parse_with_order()].
#'
#' @keywords internal
ir_parse_order_by_call <- function(expr, env, schema) {
  proto <- function(order_by, call) NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]
  if (is.null(present_args[["order_by"]]) || !is.call(present_args[["call"]])) {
    return(NULL)
  }

  wrapped <- present_args[["call"]]
  rewritten <- as.call(c(list(as.symbol("with_order"), present_args[["order_by"]], wrapped[[1]]),
                         as.list(wrapped)[-1]))
  present <- tryCatch(
    rlang::call_match(rewritten, function(order_by, fun, x, ...) NULL, defaults = FALSE),
    error = function(e) NULL
  )
  if (is.null(present)) {
    return(NULL)
  }
  ir_parse_with_order_args(present, env, schema)
}

#' Parse `with_order(order_by, fun, x, ...)`
#'
#' `fun` is a function reference (`cummean`, `dplyr::lag`); `x` and the
#' further arguments are `fun`'s. Evaluated exactly as `order_by(order_by,
#' fun(x, ...))`: see [ir_parse_with_order()].
#'
#' @keywords internal
ir_parse_with_order_call <- function(expr, env, schema) {
  present <- tryCatch(
    rlang::call_match(expr, function(order_by, fun, x, ...) NULL, defaults = FALSE),
    error = function(e) NULL
  )
  if (is.null(present)) {
    return(NULL)
  }
  ir_parse_with_order_args(present, env, schema)
}

# -----------------------------------------------------------------------------
# Rolling windows (Theo-requested benchmark task, scratchpad/todo.md
# "Rolling-window benchmark target"): a fifth window kind, `"rolling"`,
# alongside shift/rank/scan/agg. Surfaced under two call shapes, both
# needing real argument-NAME matching (same reason as lag()/lead()/ntile()
# above -- na.rm=/fill=/align= are named controls that can be omitted or
# supplied out of position), so both get dedicated top-level dispatch
# rather than the generic per-arg registry loop:
#   * cuplyr's own names -- `roll_mean(x, n, na.rm = FALSE)`,
#     `roll_sum()`/`roll_min()`/`roll_max()`/`roll_sd()`/`roll_median()` --
#     RcppRoll/slider-adjacent naming picked as the dplyr-ecosystem-idiomatic
#     surface (see ir_parse_roll_call()).
#   * an ALIAS for `data.table::frollmean(x, n, ...)` and its five
#     siblings (`frollsum`/`frollmin`/`frollmax`/`frollsd`/`frollmedian`) --
#     this is the exact call shape `benchmark/benchmark_rolling.R`'s cuplyr
#     probe constructs (`rlang::call2(paste0("froll", workload), sym("x"),
#     window, .ns = "data.table")`), verified by reading that script before
#     picking this alias surface. `pkg::fn(...)` is already stripped to a
#     bare `fn_name` by `ir_parse_expr()`'s call-head handling before any
#     dispatch runs (`data.table::frollmean` arrives here as plain
#     `"frollmean"`), so `ir_parse_froll_call()` only has to translate
#     data.table's richer argument set (`fill=`/`algo=`/`align=`/`hasNA=`/
#     `adaptive=`) down to the same `list(n=, na_rm=)` meta shape, rejecting
#     (NULL, i.e. "not implemented this wave, fall back") any non-default
#     `align=`/`fill=`/`adaptive=` -- this task is right-aligned-only, per
#     scratchpad/todo.md's explicit scope cut. `algo=`/`hasNA=` are accepted
#     but ignored: both are pure performance hints in data.table (exact vs.
#     approximate *computation strategy*, and a "does x contain NA at all"
#     hint respectively) that never change the correct *result*, and cuplyr
#     always computes the exact result regardless.
#
# Both shapes desugar to the SAME five (well, six, see roll_median below)
# canonical registry ops (`"roll_mean"`/`"roll_sum"`/`"roll_min"`/
# `"roll_max"`/`"roll_sd"`/`"roll_median"`), reusing `window_spec()`'s
# EXISTING `n`/`na_rm` fields verbatim (no new field needed: `n` already
# carries lag()/lead()'s shift amount and nth()'s element position, `na_rm`
# already threads through generically in R/window.R's
# extract_one_window_call() even though no pre-existing window op had set
# it to anything but FALSE before this task) -- see
# scratchpad/phase5_window_design.md section 2's `window_spec()` field
# docs, all reused unchanged.
#
# F59: cudf's rolling kernel rescans every window, so its cost grows with the
# width (and its STD loses accuracy on offset data). `src/ops_rolling.cpp`
# computes roll_sum/roll_mean/roll_sd/roll_min/roll_max from segmented scans
# (segments of w rows; sums of squares about a member of each part, so
# nothing cancels), and the sum of an integer exactly in INT64; the NA rules are the same ones the empirical notes below derive,
# applied from counts of the finite values and infinities (a window never
# crosses a group once its row-in-group is >= w - 1). roll_sd always takes the
# scans. For the other four, `roll_native()` (src/ops_rolling.cpp) keeps
# cudf's grouped_rolling_window() below a measured crossover width (about
# 100 rows on one 1e7-row group, 56 to 160 depending on groups, NA and
# na.rm), where its
# direct kernel is cheaper than a constant number of passes. What the native
# code does not cover at all (min/max of a timestamp or boolean) stays on
# cudf too, and the notes below describe the min_periods scheme of that path.
#
# Empirically verified (a standalone probe against this environment's
# installed cudf (25.12 when written; the MEDIAN gap below was rechecked on 26.10), NOT re-derived from the header comments alone,
# since "min_periods" is ambiguous between "row count in window" and
# "valid (non-null) count in window" until tested):
#   * `cudf::rolling_window(x, preceding = w, following = 0, min_periods =
#     w, agg)` reproduces R's na.rm=FALSE poisoning FOR FREE, with no
#     separate is-null-indicator masking pass at all (unlike the W4
#     cum*/rank sticky-NA fix this file's window entries otherwise mirror):
#     the window is a FIXED w-row range, so "w valid values required"
#     among exactly w physical rows already means "zero nulls tolerated" --
#     confirmed on `x = c(1,2,NA,4,5)`, w=3: every output is NA the moment
#     the row-range includes the NA, matching data.table's own
#     `frollsum(x, 3, na.rm = FALSE)`.
#   * na.rm=TRUE is NOT simply "cudf's own default behavior" (cudf rolling
#     aggregations always skip nulls when computing, regardless of
#     min_periods): using `min_periods = 1` alone would incorrectly
#     compute a value for the leading (w-1) rows too, using FEWER than w
#     physical rows -- confirmed empirically that real
#     `data.table::frollmean(x, n, na.rm = TRUE)` still keeps exactly the
#     leading (n-1) positions NA (a ROW-COUNT requirement, independent of
#     na.rm), and only skips individual NA *values* once a window has
#     become physically complete. `src/ops_window.cpp`'s rolling branch
#     therefore computes the aggregate with `min_periods = 1` (skip nulls,
#     as low a valid-count bar as possible) and separately masks to NA any
#     row whose PHYSICAL row-count-in-window (a second rolling COUNT_ALL
#     pass, `null_policy::INCLUDE`, `min_periods = 1`, which counts rows
#     regardless of their own nullity) is `< w` -- verified bit-for-bit
#     against `data.table::frollmean(c(1,2,NA,4,5), 3, na.rm = TRUE)` ==
#     `c(NA, NA, 1.5, 3, 4.5)`.
#   * Grouped rolling comes "almost free": `cudf::grouped_rolling_window()`
#     clamps window boundaries at GROUP edges (not just table edges) when
#     given a `group_keys` table, and this file's existing frame
#     architecture already produces a stable-sorted-by-group-only `work`
#     view (no order_cols for a rolling frame, exactly like the scan
#     family) whose ROW ORDER is the group's original relative order --
#     exactly what `grouped_rolling_window()` requires ("presorted by the
#     group_key values"). `src/ops_window.cpp` therefore uses
#     `grouped_rolling_window()` UNIFORMLY for both the truly-grouped and
#     the ungrouped case (the ungrouped case's substituted constant
#     zero-key column is trivially "one sorted group"), the same "one code
#     path via a substituted key column" idiom this file already uses for
#     the scan/rank/agg families -- no separate `cudf::rolling_window()`
#     call needed at all.
#   * `cudf::make_median_aggregation<T>()` has NO `rolling_aggregation`
#     explicit template instantiation in this environment's compiled
#     `libcudf.so` (confirmed via `nm -DC libcudf.so | grep
#     make_median_aggregation`: only `aggregation`/`reduce_aggregation`/
#     `groupby_aggregation` instantiations exist) -- MEDIAN is genuinely
#     unsupported by `cudf::rolling_window`/`grouped_rolling_window` in
#     cudf (checked on 26.10), not merely undocumented. `roll_median()` is therefore
#     registered (so it parses, types, and participates in window
#     decomposition identically to its five siblings) but
#     `window_spec_lowerable()` (R/lower.R) explicitly excludes it, routing
#     any `roll_median()`/`data.table::frollmedian()` mutate() call through
#     the existing `mutate_window_fallback()` CPU path -- which needs
#     `roll_median()` (cuplyr's own name) to be a REAL, correct, exported R
#     function for that CPU re-run to work at all; see `R/roll.R`.
#   * MEAN/SUM/MIN/MAX/STD all have confirmed `rolling_aggregation`
#     instantiations (`nm -DC libcudf.so`), matching scratchpad/todo.md's
#     expectation exactly. `roll_sd()` uses `make_std_aggregation<
#     rolling_aggregation>(1)` (ddof = 1, sample standard deviation,
#     matching R's own `sd()` and this file's existing groupby `sd()`
#     entry's ddof choice).
# -----------------------------------------------------------------------------

#' Parse `roll_mean(x, n, na.rm = FALSE)` and its five siblings
#'
#' cuplyr's own rolling-window surface (RcppRoll/slider-adjacent naming --
#' see the file-level comment above this section for the full design
#' rationale). Right-aligned only: there is no `align=` parameter on this
#' surface at all (unlike the `frollmean()`-alias path below, which has to
#' reject a non-default `align=` explicitly since data.table's own
#' signature offers one).
#'
#' @param fn_name One of `"roll_mean"`/`"roll_sum"`/`"roll_min"`/
#'   `"roll_max"`/`"roll_sd"`/`"roll_median"`
#' @keywords internal
ir_parse_roll_call <- function(expr, env, schema, fn_name) {
  proto <- function(x, n, na.rm = FALSE) NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]
  if (is.null(present_args$x) || is.null(present_args$n)) {
    return(NULL)
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }

  n_value <- ir_parse_roll_window_width(present_args$n, env, schema)
  if (is.null(n_value)) {
    return(NULL)
  }

  na_rm <- ir_parse_roll_na_rm(present_args$na.rm, env, schema)
  if (is.null(na_rm)) {
    return(NULL)
  }

  ir_call(fn_name, list(x_ir), meta = list(n = n_value, na_rm = na_rm))
}

#' Parse `data.table::frollmean(x, n, fill=, algo=, align=, na.rm=, hasNA=,
#' adaptive=)` and its five siblings as an alias for `roll_mean()`/etc.
#'
#' See the file-level comment above this section: only the default
#' `align = "right"`, `fill = NA`, `adaptive = FALSE`, `partial = FALSE`,
#' `give.names = FALSE` are supported (a non-default value
#' returns `NULL`, i.e. "not implemented, fall back" -- mutate()'s usual
#' contract for an unrecognized shape: `partial = TRUE` changes windowing
#' semantics entirely -- allows a genuinely incomplete window to produce a
#' value instead of `NA` -- and `give.names = TRUE` changes the RETURN
#' SHAPE to a named `data.table`/list instead of a plain vector, so both
#' must be rejected, not silently ignored); `algo=`/`has.nf=`/`hasNA=` are
#' accepted and ignored (pure performance hints, verified against
#' data.table's own docs to never change the *result*). Proto signature
#' verified against this environment's actual installed
#' `data.table::frollmean` (`args(data.table::frollmean)`), not assumed
#' from memory/docs alone -- note the real signature has `has.nf=` (NOT
#' `hasNA=`, which is a separate, no-default legacy/back-compat argument
#' that's ALSO present, verified empirically).
#'
#' @param dt_fn_name One of `"frollmean"`/`"frollsum"`/`"frollmin"`/
#'   `"frollmax"`/`"frollsd"`/`"frollmedian"`
#' @keywords internal
ir_parse_froll_call <- function(expr, env, schema, dt_fn_name) {
  canonical <- switch(dt_fn_name,
    frollmean = "roll_mean", frollsum = "roll_sum", frollmin = "roll_min",
    frollmax = "roll_max", frollsd = "roll_sd", frollmedian = "roll_median"
  )

  proto <- function(x, n, fill = NA, algo = c("fast", "exact"),
                     align = c("right", "left", "center"), na.rm = FALSE,
                     has.nf = NA, adaptive = FALSE, partial = FALSE,
                     give.names = FALSE, hasNA) NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]
  if (is.null(present_args$x) || is.null(present_args$n)) {
    return(NULL)
  }

  if (!is.null(present_args$align)) {
    align_eval <- ir_eval_constant(present_args$align, env, schema)
    if (!align_eval$ok || !identical(align_eval$value, "right")) {
      return(NULL)  # align="left"/"center": not implemented this wave
    }
  }
  if (!is.null(present_args$fill)) {
    fill_eval <- ir_eval_constant(present_args$fill, env, schema)
    if (!fill_eval$ok || length(fill_eval$value) != 1 || !is.na(fill_eval$value)) {
      return(NULL)  # a non-NA fill: not implemented this wave
    }
  }
  if (!is.null(present_args$adaptive)) {
    adaptive_eval <- ir_eval_constant(present_args$adaptive, env, schema)
    if (!adaptive_eval$ok || !isFALSE(adaptive_eval$value)) {
      return(NULL)  # adaptive=TRUE (per-row window vector): not implemented this wave
    }
  }
  if (!is.null(present_args$partial)) {
    partial_eval <- ir_eval_constant(present_args$partial, env, schema)
    if (!partial_eval$ok || !isFALSE(partial_eval$value)) {
      return(NULL)  # partial=TRUE: different windowing semantics, not implemented this wave
    }
  }
  if (!is.null(present_args$give.names)) {
    give_names_eval <- ir_eval_constant(present_args$give.names, env, schema)
    if (!give_names_eval$ok || !isFALSE(give_names_eval$value)) {
      return(NULL)  # give.names=TRUE: changes return shape entirely, not implemented this wave
    }
  }
  # algo=/has.nf=/hasNA=: accepted, deliberately unread (see docs above).

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }

  n_value <- ir_parse_roll_window_width(present_args$n, env, schema)
  if (is.null(n_value)) {
    return(NULL)
  }

  na_rm <- ir_parse_roll_na_rm(present_args$na.rm, env, schema)
  if (is.null(na_rm)) {
    return(NULL)
  }

  ir_call(canonical, list(x_ir), meta = list(n = n_value, na_rm = na_rm))
}

# A rolling window width must be a positive whole-number CONSTANT (never a
# column reference/vector of multiple sizes -- data.table's own "adaptive"
# multi-window-size shape, rejected above via `adaptive=`, is the only
# vector-`n` case that would otherwise reach here, and `length(...) != 1`
# rejects it defensively too). Returns an integer scalar, or `NULL` (not
# implemented this wave / not a constant).
ir_parse_roll_window_width <- function(n_expr, env, schema) {
  n_eval <- ir_eval_constant(n_expr, env, schema)
  n_val <- n_eval$value
  if (!n_eval$ok || is_timespan_value(n_val) || !is.numeric(n_val) || length(n_val) != 1 ||
      is.na(n_val) || n_val != round(n_val) || n_val < 1) {
    return(NULL)
  }
  as.integer(n_val)
}

# `na.rm=` must be a constant TRUE/FALSE (absent -> FALSE, dplyr/data.table's
# shared default). Returns a logical scalar, or `NULL` (not a constant; see
# ir_na_flag_value()).
ir_parse_roll_na_rm <- function(na_rm_expr, env, schema) {
  if (is.null(na_rm_expr)) {
    return(FALSE)
  }
  ir_na_flag_value(na_rm_expr, env, schema)
}

#' Parse `ntile(x = row_number(), n)`
#'
#' Fully desugars at parse time into dplyr's own `ntile()` algorithm
#' (verified against the body of `dplyr::ntile()`, not just its docs;
#' cross-checked numerically against a battery of cases including ties, a
#' non-multiple group size, all-`NA`, and a zero-row input) expressed in
#' plain IR plus two nested window calls -- `row_number(x)` (or bare
#' `row_number()` when `x` is omitted) and, only when `x` is supplied,
#' `sum(if_else(is.na(x), 0L, 1L))` (the non-missing count; when `x` is
#' omitted, dplyr's own `len` is just the group size, i.e. plain `n()`).
#' Both are ordinary window-class `ir_call` nodes at this point -- their
#' actual extraction into `..win*..` temp columns happens later, in
#' `R/window.R`'s `ir_extract_windows()`/`plan_window_stages()`, not here.
#'
#' Whether `x` was actually supplied changes the desugar (dplyr's own
#' source only re-ranks `x` -- `x <- row_number(x)` -- when it's NOT the
#' default), so this dispatches on `rlang::call_match(..., defaults =
#' FALSE)` (which omits an unsupplied formal entirely, unlike `defaults =
#' TRUE`) rather than merely on whether `x`'s resolved value looks like
#' `row_number()`.
#'
#' `n` must be a constant, positive, whole-number scalar (dplyr's own
#' `check_number_whole()` requirement); `n` missing entirely (dplyr's `n`
#' has no default) falls back, since there's nothing sensible to build.
#'
#' The division-then-floor steps in dplyr's own formula (`(x + (larger_size
#' - 1L)) / larger_size`, then a final `as.integer(floor(bins))`) are
#' expressed via `%/%` (floor division) directly: every numerator/denominator
#' pair in both branches is non-negative by construction (ranks start at 1,
#' sizes are always >= 1), and floor division equals
#' true-division-then-floor for non-negative operands. The sizes follow
#' dplyr's FLOAT64 `len / n` / `ceiling()` / `floor()`, and the bins are cast
#' to INT32 once at the end (`cast_int32`), matching ntile()'s own
#' always-integer output.
#'
#' @keywords internal
ir_parse_ntile <- function(expr, env, schema) {
  proto <- function(x = row_number(), n) NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]

  if (is.null(present_args$n)) {
    return(NULL)  # n is mandatory (no default); dplyr itself errors here
  }
  n_eval <- ir_eval_constant(present_args$n, env, schema)
  n_val <- n_eval$value
  if (!n_eval$ok || is_timespan_value(n_val) || !is.numeric(n_val) || length(n_val) != 1 ||
      is.na(n_val) || n_val != round(n_val) || n_val <= 0) {
    return(NULL)  # a Period/Duration `n` is dplyr's error to raise (F48): CPU
  }
  n_lit <- ir_lit_from_r(as.integer(n_val))

  x_supplied <- !is.null(present_args$x)

  if (x_supplied) {
    x_ir <- ir_parse_expr(present_args$x, env, schema)
    if (is.null(x_ir)) {
      return(NULL)
    }
    if (ir_is_group_scalar(x_ir)) {
      # F123: one value per group is the only rank, in bin 1 (NA stays NA)
      return(ir_call("if_else", list(
        ir_call("is.na", list(x_ir)), ir_lit(value = NULL, type = "INT32", na = TRUE),
        ir_lit_from_r(1L)
      )))
    }
    rn <- ir_call("row_number", list(x_ir))
    # dplyr counts a NaN as missing, and so does is.na() (F55).
    missing_ir <- ir_call("is.na", list(x_ir))
    indicator <- ir_call("if_else", list(missing_ir, ir_lit_from_r(0L), ir_lit_from_r(1L)))
    # (a count of at most one per row: it can't leave the integer range, so a
    # lazy mutate() needn't run at the verb for it, see window_spec_int_sum())
    len <- ir_call("sum", list(indicator), meta = list(counts = TRUE))
  } else {
    rn <- ir_call("row_number", list())
    len <- ir_call("n", list())
  }

  # dplyr's own formula: size = len / n, larger_size = ceiling(size),
  # smaller_size = floor(size). It runs in FLOAT64 and is cast to INT32 once
  # at the end (ntile() returns an integer); the same chain in INT32 would pay
  # F42's range check per node.
  n_larger         <- ir_call("%%", list(len, n_lit))
  size             <- ir_call("/", list(len, n_lit))
  larger_size      <- ir_call("ceil", list(size))
  smaller_size     <- ir_call("floor", list(size))
  larger_threshold <- ir_call("*", list(larger_size, n_larger))

  # (floor(a / b), dplyr's own steps, not `%/%`: F123 gave a double `%/%` R's
  # exact algorithm, which these whole-number operands don't need)
  branch_a <- ir_call("floor", list(ir_call("/", list(
    ir_call("+", list(rn, ir_call("-", list(larger_size, ir_lit_from_r(1L))))),
    larger_size
  ))))
  branch_b <- ir_call("+", list(
    ir_call("floor", list(ir_call("/", list(
      ir_call("+", list(
        ir_call("-", list(rn, larger_threshold)),
        ir_call("-", list(smaller_size, ir_lit_from_r(1L)))
      )),
      smaller_size
    )))),
    n_larger
  ))

  bins <- ir_call("if_else", list(
    ir_call("<=", list(rn, larger_threshold)),
    branch_a,
    branch_b
  ))

  ir_call("cast_int32", list(ir_call("if_else", list(
    ir_call("==", list(len, ir_lit_from_r(0L))),
    ir_lit(value = NULL, type = "INT32", na = TRUE),
    bins
  ))))
}

#' Parse `sum(x)` / `sum(x, na.rm = <literal>)`
#'
#' `sum()`'s ordinary registry entry (`arity = 1L`, agg-family window kind)
#' only accepts the bare single-argument form -- the overwhelmingly common
#' shape, and the one this window-agg family's `na.rm = FALSE` default (see
#' `src/ops_window.cpp`'s "sticky-NA"-style whole-group-NA-propagation
#' rule, matching R's own `sum()` default) is built for. But real,
#' unmodified `dplyr::add_tally(wt = )` (a plain, non-generic dplyr
#' function we don't control -- dplyr's internal `tally_n()`) UNCONDITIONALLY emits
#' `base::sum(<wt>, na.rm = TRUE)` as its internal `mutate()` dot,
#' regardless of whether the weight column actually has any NAs -- so this
#' 2-arg shape must parse too, or `add_tally(wt = )` hard-errors.
#'
#' `na.rm = TRUE` desugars `x` to `coalesce(x, 0)` before the window `sum`
#' call: replacing every `NA` with the additive identity is exactly
#' equivalent to excluding it from the sum (matching what R's own
#' `sum(x, na.rm = TRUE)` computes), and since the desugared column has no
#' nulls left at all, the window kernel's whole-group-NA rule never fires
#' -- so no C++ change is needed. `na.rm = FALSE` (if named explicitly) is
#' a pure no-op, since propagating NA is already this family's own default.
#'
#' A second argument with any other name (or a non-literal-logical value)
#' doesn't match this shape -- returns `NULL`, same as any other
#' unsupported call shape (`mutate()` hard-errors on it; `filter()` falls
#' back to CPU evaluation).
#'
#' @keywords internal
ir_parse_sum_call <- function(expr, env, schema) {
  args_raw <- as.list(expr)[-1]
  if (length(args_raw) == 0 || length(args_raw) > 2) {
    return(NULL)
  }

  x_ir <- ir_parse_expr(args_raw[[1]], env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }

  if (length(args_raw) == 1) {
    if (nzchar(names(args_raw) %||% "")) {
      return(NULL)  # `sum(na.rm = x)` is not `sum(x)`
    }
    return(ir_call("sum", list(x_ir)))
  }

  arg_names <- names(args_raw)
  if (is.null(arg_names) || !identical(arg_names, c("", "na.rm"))) {
    return(NULL)  # only the exact `sum(x, na.rm = <literal>)` shape matches
  }

  na_rm_val <- ir_na_flag_value(args_raw[[2]], env, schema)
  if (is.null(na_rm_val)) {
    return(NULL)
  }

  if (isTRUE(na_rm_val)) {
    x_ir <- ir_call("coalesce", list(x_ir, ir_lit_from_r(0L)))
  }

  ir_call("sum", list(x_ir))
}

# F41: `mean(x, na.rm = <literal>)` / `median(...)` in mutate()/filter(). The
# window agg path has no na.rm argument, so the two-argument form is only
# native for a Date/POSIXct x (where "all NA" is NA either way); it is carried
# as `meta$na_rm` into the window spec. `na.rm = FALSE` is the one-argument
# call. Any other shape is NULL (CPU), as before.
ir_parse_mean_median_call <- function(expr, env, schema, fn_name) {
  args_raw <- as.list(expr)[-1]
  arg_names <- names(args_raw)
  if (is.null(arg_names) || !identical(arg_names, c("", "na.rm"))) {
    return(NULL)
  }
  x_ir <- ir_parse_expr(args_raw[[1]], env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }
  na_rm_val <- ir_na_flag_value(args_raw[[2]], env, schema)
  if (is.null(na_rm_val)) {
    return(NULL)
  }
  if (!na_rm_val) {
    return(ir_call(fn_name, list(x_ir)))
  }
  x_type <- tryCatch(unname(ir_infer_type(x_ir, schema)), error = function(e) NA_character_)
  # (#74) a mean() of a number drops NA and NaN (is.na()); nothing left is NaN
  ok <- c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS", if (identical(fn_name, "mean")) c("BOOL8", "INT32", "FLOAT64"))
  if (!x_type %in% ok) {
    return(NULL)
  }
  ir_call(fn_name, list(x_ir), meta = list(na_rm = TRUE))
}

# (#74) `min(x, na.rm = <literal>)` / `max(...)` in mutate()/filter(). `na.rm =
# FALSE` is the one-argument call. `na.rm = TRUE` is native for a double: NA and
# NaN are dropped, a group with nothing left gives Inf (min) / -Inf (max) and
# base R's warning (lower_window() signals it, R/minmax-warn.R). An integer or
# logical one is a double in dplyr only when some group has nothing left, so its
# type is the data's: NULL (CPU), as is any other type or shape.
ir_parse_minmax_na_rm_call <- function(expr, env, schema, fn_name) {
  args_raw <- as.list(expr)[-1]
  arg_names <- names(args_raw)
  if (is.null(arg_names) || !identical(arg_names, c("", "na.rm"))) {
    return(NULL)
  }
  x_ir <- ir_parse_expr(args_raw[[1]], env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }
  na_rm_val <- ir_na_flag_value(args_raw[[2]], env, schema)
  if (is.null(na_rm_val)) {
    return(NULL)
  }
  if (!na_rm_val) {
    return(ir_parse_minmax(fn_name)(list(x_ir), schema))
  }
  x_type <- tryCatch(unname(ir_infer_type(x_ir, schema)), error = function(e) NA_character_)
  if (!identical(x_type, "FLOAT64") || ir_has_window(x_ir) || ir_is_group_scalar(x_ir)) {
    return(NULL)
  }
  ir_call(fn_name, list(x_ir), meta = list(na_rm = TRUE))
}

# -----------------------------------------------------------------------------
# Tree Helpers
# -----------------------------------------------------------------------------

#' Collect the unique columns referenced by an IR subtree
#'
#' @param ir An IR node (or `NULL`)
#' @return Unique character vector of column names, in first-encountered
#'   order
#' @keywords internal
ir_cols <- function(ir) {
  if (is.null(ir)) {
    return(character())
  }
  switch(.subset2(ir, "kind"),
    col = .subset2(ir, "name"),
    # (F49: a rewritten length(c_across(..)) is a literal that still reads its
    # operand columns, which .keep = "used"/"unused" must see)
    lit = .subset2(ir, "reads") %||% character(),
    vec = character(),
    call = {
      args <- .subset2(ir, "args")
      # no arguments: unique(unlist(list())), which is NULL
      if (length(args) == 0L) {
        NULL
      } else {
        cols <- ir_arg_cols(args)
        # (unique() of at most one name is that name)
        if (length(cols) <= 1L) cols else unique.default(cols)
      }
    }
  )
}

# The columns every argument of a call reads, in order and with repeats (the
# caller takes unique() once, which is what unique() at each level of nesting
# gives): the walk of ir_cols() without a vector and an unlist() per call node.
# @keywords internal
ir_arg_cols <- function(args) {
  out <- NULL
  for (i in seq_along(args)) {
    arg <- .subset2(args, i)
    kind <- .subset2(arg, "kind")
    out <- c(out, if (identical(kind, "col")) {
      .subset2(arg, "name")
    } else if (identical(kind, "call")) {
      ir_arg_cols(.subset2(arg, "args"))
    } else if (identical(kind, "lit")) {
      .subset2(arg, "reads") %||% character()
    } else if (identical(kind, "vec") || is.null(arg)) {
      character()
    })
  }
  out
}

#' Estimate the relative evaluation cost of an IR subtree
#'
#' Used by `reorder_filters()` to run cheaper predicates first. Literal = 1,
#' column reference = 2, and every call node adds 1 on top of the summed
#' cost of its arguments -- so a scalar comparison (`x > 5`, cost 4) is
#' cheaper than a column-column comparison (`x > y`, cost 5), which in turn
#' is cheaper than any deeper nesting.
#'
#' @param ir An IR node (or `NULL`)
#' @return Integer cost
#' @keywords internal
ir_cost <- function(ir) {
  if (is.null(ir)) {
    return(0L)
  }
  switch(.subset2(ir, "kind"),
    lit = 1L,
    vec = 1L,
    col = 2L,
    call = {
      # (a loop, not a vapply() closure: this runs for every filter())
      args <- .subset2(ir, "args")
      total <- 1L
      for (i in seq_along(args)) {
        total <- total + ir_cost(.subset2(args, i))
      }
      total
    }
  )
}

#' Does an IR subtree hold a checked integer node?
#'
#' A checked node is a binary `+`, `-` or `*` whose operands are all
#' INT32/BOOL8 (a bare untyped NA literal adopts its sibling's type): the
#' rule of `checked_int_kind()` kind 1 in `src/expr_eval.hpp`. Such a node can
#' warn "NAs produced by integer overflow", and dplyr's warning depends on the
#' rows its verb receives, so the optimizer must not change them.
#' `%/%` and `%%` never warn and are not checked, nor is a node with a null
#' literal operand (`a + NA`; its other operand is still walked). Asked through
#' `record_checked_int()`, once per record and only by the optimizer.
#'
#' One walk visits each node once and stops at the first checked node. Column,
#' literal and vector operands are typed off the schema/IR (both first, so a
#' double leaf settles a node without typing a call operand). A call operand is
#' typed bottom-up as the walk descends into it (`ir_call_type()`, the step
#' [ir_infer_type()] takes per node), so a chain of `+` nodes is typed once,
#' not once per level. A type that cannot be inferred counts as checked.
#' The walk is `ir_checked_walk()`, a top-level function: it runs when the
#' optimizer asks, not on every eager verb call.
#'
#' @param ir An IR node (or `NULL`)
#' @param schema List with `names`/`types` the IR is bound against
#' @return A single logical
#' @keywords internal
ir_has_checked_int <- function(ir, schema) {
  if (is.null(ir) || !identical(.subset2(ir, "kind"), "call")) {
    return(FALSE)
  }
  identical(ir_checked_walk(ir, FALSE, schema), ir_checked_found)
}

# What ir_checked_walk() returns once it has found a checked node.
ir_checked_found <- structure(list(), class = "ir_checked_found")
ir_checked_ops <- c("+", "-", "*")
ir_checked_int_types <- c("INT32", "BOOL8")

# Visit call node `node` and everything below it; when `typed`, also return its
# type (as ir_infer_type() would, errors included). Returns `ir_checked_found`
# at once when a checked node turns up, else NULL (untyped) or the type. A
# top-level function, not a closure made per call (F110): this runs for every
# mutate() and filter().
# @keywords internal
ir_checked_walk <- function(node, typed, schema) {
  args <- .subset2(node, "args")
  n <- length(args)
  seen <- NULL
  types <- NULL
  if (n == 2L) {
    a1 <- .subset2(args, 1L)
    a2 <- .subset2(args, 2L)
    k1 <- .subset2(a1, "kind")
    k2 <- .subset2(a2, "kind")
    if (match(.subset2(node, "op"), ir_checked_ops, 0L) > 0L) {
      # A node with a null literal operand is NA on every row and never reports
      # an overflow (checked_has_null_literal() in src/expr_eval.hpp); its other
      # operand is still evaluated, so the walk goes on below it. (A literal
      # with `na` FALSE and an atomic non-NA scalar value is not null:
      # ir_lit_is_null() answers the rest.)
      null1 <- null2 <- FALSE
      if (k1 == "lit") {
        v <- .subset2(a1, "value")
        null1 <- !(identical(.subset2(a1, "na"), FALSE) && is.atomic(v) && length(v) == 1L && !is.na(v)) &&
          ir_lit_is_null(a1)
      }
      if (k2 == "lit") {
        v <- .subset2(a2, "value")
        null2 <- !(identical(.subset2(a2, "na"), FALSE) && is.atomic(v) && length(v) == 1L && !is.na(v)) &&
          ir_lit_is_null(a2)
      }
      if (!null1 && !null2) {
        # Is every operand INT32/BOOL8? NA: the call operands decide. Each
        # operand in order: a column that is not in the schema is checked, a
        # known type that is not INT32/BOOL8 is not; a call is left to the
        # typing below, a bare untyped NA literal adopts its sibling's type.
        checked <- NA
        known <- 0L
        if (k1 != "call") {
          type <- if (k1 == "col") {
            idx <- match(.subset2(a1, "name"), .subset2(schema, "names"))
            if (is.na(idx)) checked <- TRUE else .subset2(schema, "types")[idx]
          } else {
            .subset2(a1, "type")
          }
          if (is.na(checked) && !is.null(type)) {
            known <- 1L
            if (match(type, ir_checked_int_types, 0L) == 0L) checked <- FALSE
          }
        }
        if (is.na(checked) && k2 != "call") {
          type <- if (k2 == "col") {
            idx <- match(.subset2(a2, "name"), .subset2(schema, "names"))
            if (is.na(idx)) checked <- TRUE else .subset2(schema, "types")[idx]
          } else {
            .subset2(a2, "type")
          }
          if (is.na(checked) && !is.null(type)) {
            known <- known + 1L
            if (match(type, ir_checked_int_types, 0L) == 0L) checked <- FALSE
          }
        }
        if (is.na(checked)) {
          seen <- logical(2L)
          if (typed) types <- character(2L)
          for (i in 1:2) {
            a <- if (i == 1L) a1 else a2
            if (.subset2(a, "kind") != "call") next
            # Inside a typed walk an error fails this node's own type as well, so
            # it is left to the caught walk above, which counts it as checked.
            type <- if (typed) {
              ir_checked_walk(a, TRUE, schema)
            } else {
              tryCatch(ir_checked_walk(a, TRUE, schema), error = function(e) NA_character_)
            }
            if (identical(type, ir_checked_found)) return(type)
            seen[[i]] <- TRUE
            if (typed) types[[i]] <- ir_one_type(type)
            if (is.na(type)) {
              checked <- TRUE
              break
            }
            known <- known + 1L
            if (match(type, ir_checked_int_types, 0L) == 0L) {
              checked <- FALSE
              break
            }
          }
          if (is.na(checked)) checked <- known > 0L
        }
        if (checked) {
          return(ir_checked_found)
        }
      }
    }
    if (!typed) {
      # (the call operands not typed above)
      if (k1 == "call" && (is.null(seen) || !seen[[1L]]) &&
            identical(ir_checked_walk(a1, FALSE, schema), ir_checked_found)) {
        return(ir_checked_found)
      }
      if (k2 == "call" && (is.null(seen) || !seen[[2L]]) &&
            identical(ir_checked_walk(a2, FALSE, schema), ir_checked_found)) {
        return(ir_checked_found)
      }
      return(NULL)
    }
  } else if (!typed) {
    for (i in seq_len(n)) {
      a <- .subset2(args, i)
      if (.subset2(a, "kind") == "call" &&
            identical(ir_checked_walk(a, FALSE, schema), ir_checked_found)) {
        return(ir_checked_found)
      }
    }
    return(NULL)
  }
  if (is.null(seen)) {
    seen <- logical(n)
    types <- character(n)
  }
  isolated <- logical(n)
  for (i in seq_len(n)) {
    if (seen[[i]]) next
    a <- .subset2(args, i)
    if (.subset2(a, "kind") == "call") {
      type <- ir_checked_walk(a, TRUE, schema)
      if (identical(type, ir_checked_found)) return(type)
    } else {
      type <- ir_infer_type(a, schema)
      isolated[[i]] <- identical(.subset2(a, "kind"), "lit") && ir_is_untyped_na(a)
    }
    types[[i]] <- ir_one_type(type)
  }
  entry <- ir_call_registry[[.subset2(node, "op")]]
  if (is.null(entry)) {
    stop("Unknown IR op: '", .subset2(node, "op"), "'", call. = FALSE)
  }
  ir_call_type(node, entry, types, isolated)
}

# A single type string, else an error (ir_infer_type() raises one for it too).
ir_one_type <- function(type) {
  if (!is.character(type) || length(type) != 1L) {
    stop("An IR node type must be a single string.", call. = FALSE)
  }
  type
}

# Mirrors checked_lit_is_null() in src/expr_eval.hpp.
ir_lit_is_null <- function(a) {
  if (!identical(.subset2(a, "kind"), "lit")) {
    return(FALSE)
  }
  value <- .subset2(a, "value")
  isTRUE(.subset2(a, "na")) || is.null(value) ||
    ((is.numeric(value) || is.logical(value)) && length(value) == 1L && is.na(value))
}

#' Is an IR subtree constant (no column references)?
#'
#' @param ir An IR node
#' @return `TRUE` iff [ir_cols()] is empty
#' @keywords internal
ir_is_const <- function(ir) {
  # (walks like ir_cols() but stops at the first column it would collect)
  if (is.null(ir)) {
    return(TRUE)
  }
  switch(.subset2(ir, "kind"),
    col = FALSE,
    lit = length(ir$reads) == 0L,
    call = {
      args <- .subset2(ir, "args")
      for (i in seq_along(args)) {
        if (!ir_is_const(.subset2(args, i))) {
          return(FALSE)
        }
      }
      TRUE
    },
    TRUE
  )
}

#' Does an IR (sub)tree contain a window-function call anywhere?
#'
#' `TRUE` iff any `call` node in the subtree has a non-`NULL` `window`
#' field in its [ir_call_registry] entry. Used by [ir_bind()]'s window
#' guard, by the decomposition machinery in `R/window.R`
#' (`ir_extract_windows()`/`plan_window_stages()`), and by verbs such as
#' `filter()` and `slice()` to detect when a parsed expression needs the
#' window decomposition path at all.
#'
#' Accepts either a single IR node (identified by the `cuplyr_ir` class
#' every [ir_col()]/[ir_lit()]/[ir_call()] node carries) or a plain
#' (possibly unnamed) list of IR nodes -- e.g. a call node's own `$args` --
#' so callers can check a call's argument list directly without unpacking
#' it first.
#'
#' @param ir An IR node, a list of IR nodes, or `NULL`
#' @return Logical scalar
#' @keywords internal
ir_has_window <- function(ir) {
  if (is.null(ir)) {
    return(FALSE)
  }

  if (inherits(ir, "cuplyr_ir")) {
    if (!identical(.subset2(ir, "kind"), "call")) {
      return(FALSE)
    }
    entry <- ir_call_registry[[.subset2(ir, "op")]]
    if (!is.null(entry) && !is.null(entry$window)) {
      return(TRUE)
    }
    args <- .subset2(ir, "args")
    for (i in seq_along(args)) {
      arg <- .subset2(args, i)
      # (an IR leaf is no window call: answered without the call)
      if (inherits(arg, "cuplyr_ir") && !identical(.subset2(arg, "kind"), "call")) {
        next
      }
      if (ir_has_window(arg)) {
        return(TRUE)
      }
    }
    return(FALSE)
  }

  # A plain list of IR nodes (e.g. a call node's `$args`).
  for (i in seq_along(ir)) {
    if (ir_has_window(.subset2(ir, i))) {
      return(TRUE)
    }
  }
  FALSE
}

# (#74) Does an IR (sub)tree hold a `min()`/`max()` with `na.rm = TRUE` (ir_parse_minmax_na_rm_call())?
# Over a group with no value left dplyr's call warns, and only mutate() plans that
# warning: a verb that can't (summarise(), reframe(), count()) leaves the call to dplyr.
# @keywords internal
ir_has_narm_minmax <- function(ir) {
  if (!inherits(ir, "cuplyr_ir") || !identical(.subset2(ir, "kind"), "call")) {
    return(FALSE)
  }
  if (isTRUE(.subset2(.subset2(ir, "meta"), "na_rm")) && .subset2(ir, "op") %in% c("min", "max")) {
    return(TRUE)
  }
  for (arg in .subset2(ir, "args")) {
    if (ir_has_narm_minmax(arg)) {
      return(TRUE)
    }
  }
  FALSE
}

#' Bind 0-based column indices onto every `col` node in an IR tree
#'
#' Indices are resolved against a schema only
#' at lowering time (never at parse time), since projection pushdown can
#' shift column positions in between. Returns a new tree (does not mutate
#' in place, matching R's copy-on-modify semantics) with an `index` field
#' (0-based, for C++) added to every `col` node.
#'
#' @param ir An IR node (or `NULL`)
#' @param schema List with `names`/`types` to resolve column positions
#'   against
#' @param pos `NULL` (look names up in `schema$names`), or an environment
#'   mapping column names to their positions in `schema`, which a caller binding many
#'   expressions against one schema builds once
#' @return The IR tree with `index` filled in on every `col` node
#' @keywords internal
ir_bind <- function(ir, schema, pos = NULL) {
  if (is.null(ir)) {
    return(ir)
  }

  kind <- .subset2(ir, "kind")
  if (kind == "col") {
    idx <- if (is.null(pos)) match(ir$name, schema$names) else ir_pos_lookup(pos, ir$name)
    if (is.na(idx)) {
      stop("Column '", ir$name, "' not found.\n",
           "Available columns: ", paste(schema$names, collapse = ", "),
           call. = FALSE)
    }
    ir$index <- idx - 1L
    return(ir)
  }

  if (kind == "lit" || kind == "vec") {
    return(ir)
  }

  # Phase 5 (window functions) invariant: a window-class op (registry entry
  # has a non-NULL `window` field, see ir_call_registry's window entries and
  # ir_has_window()) must NEVER reach lowering directly -- it can only ever
  # appear as an intermediate node that R/window.R's ir_extract_windows()/
  # plan_window_stages() rewrites away (into an ir_col() reference to a
  # materialized window-spec's output column) before a verb's own
  # ast_mutate()/ast_filter()/etc. node is built. Nothing in the package
  # wires window ops into a verb yet (W1 is dormant), so this guard should
  # be unreachable in practice; it exists so that a future verb (or a
  # currently-live mutate()/filter() call that now happens to *parse*
  # successfully because "mean"/"lag"/etc. are registry entries) fails
  # loudly here instead of silently mis-executing as an ordinary AST op.
  op <- .subset2(ir, "op")
  # #123: `^` is bound as R's rules (R/pow.R); the raw power inside such an
  # expansion (`meta$raw_pow`) binds as any call
  if (identical(op, "^") && is.null(.subset2(.subset2(ir, "meta"), "raw_pow"))) {
    expanded <- ir_pow_bind(ir, schema, pos)
    if (!is.null(expanded)) {
      return(expanded)
    }
  }
  entry <- ir_call_registry[[op]]
  if (!is.null(entry) && !is.null(entry$window)) {
    stop("internal: window op '", op, "' reached lowering", call. = FALSE)
  }

  # F50: a factor column already IS its INT32 codes, so factor_codes(f) binds
  # to the column itself (a comparison on it stays one cudf AST kernel).
  if (identical(op, "factor_codes")) {
    return(ir_bind(.subset2(ir, "args")[[1]], schema, pos))
  }

  args <- .subset2(ir, "args")
  for (i in seq_along(args)) {
    arg <- .subset2(args, i)
    arg_kind <- .subset2(arg, "kind")
    # (a literal binds to itself, and a column is bound here, without a call
    # per leaf; a call node, or anything else, goes through ir_bind())
    if (identical(arg_kind, "lit") || identical(arg_kind, "vec")) {
      next
    }
    if (identical(arg_kind, "col")) {
      idx <- if (is.null(pos)) match(.subset2(arg, "name"), schema$names) else ir_pos_lookup(pos, .subset2(arg, "name"))
      if (is.na(idx)) {
        stop("Column '", .subset2(arg, "name"), "' not found.\n",
             "Available columns: ", paste(schema$names, collapse = ", "),
             call. = FALSE)
      }
      arg$index <- idx - 1L
      args[i] <- list(arg)
    } else {
      args[i] <- list(ir_bind(arg, schema, pos))
    }
  }
  ir$args <- args
  ir
}

#' Create a side-tagged IR column reference for a non-equi `join_by()`
#' condition
#'
#' A plain [ir_col()] node is resolved against a *single* schema by name
#' ([ir_bind()]) -- fine for `filter()`/`mutate()`, which only ever see one
#' table. A join condition (`join_by(a >= b)`) references columns from TWO
#' tables at once, and -- crucially -- a self-join (`inner_join(x, x,
#' join_by(a >= b))`) has IDENTICAL left/right schemas, so a name alone
#' can't say which side `a`/`b` belong to. `join_by()`'s own pre-normalized
#' spec already tells us explicitly, though: `x`/`y` are parallel vectors
#' where `x[i]` is ALWAYS the left-table column and `y[i]` is ALWAYS the
#' right-table column for condition `i` (see `join_by_is_non_equi()`'s own
#' roxygen, R/join.R). `join_cond_ir_from_spec()` (R/join.R) uses that
#' knowledge directly when building each condition's IR, tagging every
#' `col` node with an explicit `side` (`0L` = left/x, `1L` = right/y) at
#' construction time, rather than resolving a name left-first-then-right by
#' lookup order, which silently breaks on a self-join. [ir_bind_join()]
#' then resolves `$index` against
#' the correct side's schema using this tag, never by cross-schema lookup.
#' @param name Character scalar, the column name
#' @param side `0L` (left/x) or `1L` (right/y)
#' @return A `cuplyr_ir_col` node with an extra `side` field
#' @keywords internal
ir_col_join <- function(name, side) {
  node <- ir_col(name)
  node$side <- as.integer(side)
  node
}

#' Bind 0-based, per-side column indices onto a non-equi join condition IR
#' tree
#'
#' The join-condition analogue of [ir_bind()]. Every `col` node in a
#' condition IR built by `join_cond_ir_from_spec()` (R/join.R) already
#' carries an explicit `side` tag (see [ir_col_join()]'s docs for why sides
#' are not resolved by lookup order: a self-join
#' has identical left/right schemas, so name-based resolution against
#' `left_schema` first would silently mis-bind a right-only column, or
#' bind a same-named column to the wrong side entirely). This function
#' simply resolves each `col` node's `$index` against `left_schema` (side
#' `0L`) or `right_schema` (side `1L`) directly, using that tag -- never a
#' generic single-schema lookup.
#' @param ir An IR node (or `NULL`), every `col` descendant carrying a
#'   `side` field ([ir_col_join()])
#' @param left_schema,right_schema List with `names`/`types` for the join's
#'   left/right inputs
#' @return The IR tree with `index` filled in on every `col` node
#' @keywords internal
ir_bind_join <- function(ir, left_schema, right_schema) {
  if (is.null(ir)) {
    return(ir)
  }

  if (ir$kind == "col") {
    schema <- if (identical(ir$side, 1L)) right_schema else left_schema
    idx <- match(ir$name, schema$names)
    if (is.na(idx)) {
      side_name <- if (identical(ir$side, 1L)) "Right" else "Left"
      stop(side_name, " join condition column '", ir$name, "' not found.\n",
           "Available columns: ", paste(schema$names, collapse = ", "),
           call. = FALSE)
    }
    ir$index <- idx - 1L
    return(ir)
  }

  # kind == "call": every non-equi join condition IR is built exclusively
  # from comparison ops folded with "&" (join_cond_ir_from_spec()) -- never
  # a literal (join_by() itself only ever accepts column-to-column
  # comparisons, e.g. `join_by(a >= b)`; `join_by(a >= 5)` is a dplyr parse
  # error before this package ever sees it) -- so no "lit" branch is needed
  # here, unlike ir_bind()'s generic single-schema version.
  ir$args <- lapply(ir$args, ir_bind_join, left_schema = left_schema, right_schema = right_schema)
  ir
}

#' Deparse an IR node back to readable text
#'
#' For diagnostics (`show_query()`, error messages) -- not intended to be a
#' faithful/round-trippable R deparser, just a readable rendering.
#'
#' @param ir An IR node (or `NULL`)
#' @return Character scalar
#' @keywords internal
ir_deparse <- function(ir) {
  if (is.null(ir)) {
    return("NULL")
  }

  switch(ir$kind,
    col = ir$name,
    vec = paste0("<", ir$type, "[", length(ir$value), "]>"),
    lit = {
      if (isTRUE(ir$na)) {
        "NA"
      } else if (is.null(ir$value)) {
        "NULL"
      } else if (length(ir$value) > 1) {
        paste0("c(", paste(format(ir$value), collapse = ", "), ")")
      } else {
        format(ir$value)
      }
    },
    call = {
      arg_strs <- vapply(ir$args, ir_deparse, character(1))
      paste0(ir$op, "(", paste(arg_strs, collapse = ", "), ")")
    }
  )
}

#' Where may a factor stay on the GPU? (one bottom-up pass)
#'
#' The GPU holds only a factor's integer codes, while dplyr/base R resolve a
#' factor through its labels. A *factor operand* is a DICTIONARY32 column
#' reference, or a DICTIONARY32-typed `lit`/`vec` node (a factor value from
#' the environment). It may stay on the GPU only
#'
#' 1. as a bare column reference (plain copy, key, or sort key on its own);
#' 2. directly inside `is.na()` / `n_distinct()`;
#' 3. as the column of `factor_codes()`/`factor_labels()` (the parse
#'    hooks turn a label comparison or `as.character(f)` into these);
#' 4. as both operands of `==`/`!=` when both are factor *columns* with
#'    identical level vectors (labels, order and `ordered` flag); `<`/`<=`/
#'    `>`/`>=` additionally need both ordered. (`%in%` is not here: the GPU's
#'    `%in%` only takes a literal set.)
#'
#' Anything else that touches a factor operand (comparisons with non-factors
#' or other levels, arithmetic, helpers, windows, aggregates, factor values
#' from the environment) needs dplyr's labels, warnings and errors, so callers
#' send it to their CPU fallback.
#'
#' Each node is visited once: a node's status is derived from its children's
#' statuses, never by re-walking a subtree, so the cost is linear in IR size.
#' IR nodes stored in a call's `meta` (e.g. `lag()`'s `default`) count as
#' children.
#'
#' @param ir An IR node (or `NULL`)
#' @param schema List with `names`/`types` (and `factor_levels`)
#' @return `"none"` (no factor operand outside the allowed places), `"bare"`
#'   (the root itself is a bare factor column), or `"cpu"`
#' @keywords internal
ir_factor_rule <- function(ir, schema) {
  # no DICTIONARY32 column and no such literal: nothing in the tree is "bare" or
  # "cpu", so every node is "none"
  if (!(if (is.null(.subset2(schema, ".hash"))) match("DICTIONARY32", .subset2(schema, "types"), 0L) > 0L
        else ir_schema_has_type(schema, "DICTIONARY32")) && !ir_has_dictionary_value(ir)) {
    return("none")
  }
  dup <- anyDuplicated(schema$names) > 0L
  levels_of <- function(name) {
    if (dup) {
      return(NULL)
    }
    schema$factor_levels[[name]]
  }
  same_levels <- function(a, b) {
    la <- levels_of(a$name)
    lb <- levels_of(b$name)
    !is.null(la) && !is.null(lb) && identical(la, lb)
  }
  visit <- function(node) {
    if (is.null(node)) {
      return("none")
    }
    switch(node$kind,
      col = if (identical(unname(schema$types[match(node$name, schema$names)]), "DICTIONARY32")) "bare" else "none",
      lit = ,
      vec = if (identical(unname(node$type), "DICTIONARY32")) "cpu" else "none",
      call = {
        meta_nodes <- Filter(function(m) is.list(m) && !is.null(m$kind), node$meta)
        st <- vapply(c(node$args, meta_nodes), visit, character(1))
        if (any(st == "cpu")) {
          return("cpu")
        }
        if (!any(st == "bare")) {
          return("none")
        }
        op <- node$op
        if (op %in% c("is.na", "n_distinct")) {
          return("none")
        }
        # F50: the rewrites of ir_parse_factor_cmp()/ir_parse_factor_conversion()
        # (codes of / labels of a bare factor column) leave no factor operand.
        if (op %in% c("factor_codes", "factor_labels") && identical(node$args[[1]]$kind, "col") &&
            st[1] == "bare") {
          return("none")
        }
        if (length(node$args) == 2L && length(meta_nodes) == 0L && all(st == "bare") &&
            identical(node$args[[1]]$kind, "col") && identical(node$args[[2]]$kind, "col") &&
            same_levels(node$args[[1]], node$args[[2]])) {
          if (op %in% c("==", "!=")) {
            return("none")
          }
          if (op %in% c("<", "<=", ">", ">=") &&
              isTRUE(attr(levels_of(node$args[[1]]$name), "ordered"))) {
            return("none")
          }
        }
        "cpu"
      },
      "none"
    )
  }
  visit(ir)
}

# Is there a DICTIONARY32 literal or vector node in `node` (call arguments and
# IR nodes in `meta`, as ir_factor_rule() visits them)?
# @keywords internal
ir_has_dictionary_value <- function(node) {
  if (is.null(node)) {
    return(FALSE)
  }
  kind <- .subset2(node, "kind")
  if (identical(kind, "call")) {
    args <- .subset2(node, "args")
    for (i in seq_along(args)) {
      arg <- .subset2(args, i)
      arg_kind <- .subset2(arg, "kind")
      # (a call argument recurses; a leaf is answered here, without a call)
      if (identical(arg_kind, "call")) {
        if (ir_has_dictionary_value(arg)) {
          return(TRUE)
        }
      } else if ((identical(arg_kind, "lit") || identical(arg_kind, "vec")) &&
                   identical(unname(.subset2(arg, "type")), "DICTIONARY32")) {
        return(TRUE)
      }
    }
    for (m in .subset2(node, "meta")) {
      if (is.list(m) && !is.null(m$kind) && ir_has_dictionary_value(m)) {
        return(TRUE)
      }
    }
    return(FALSE)
  }
  (identical(kind, "lit") || identical(kind, "vec")) &&
    identical(unname(.subset2(node, "type")), "DICTIONARY32")
}

#' Infer the GPU output type of an IR node
#'
#' Recurses; for arithmetic call nodes this delegates to the existing
#' [infer_mutate_output_type()] unchanged, so its rules (and its pinned
#' DICTIONARY32/TIMESTAMP_* error messages) apply verbatim. A STRING operand
#' of arithmetic or a math function never gets there: it signals
#' `cuplyr_type_needs_cpu` first (ir_check_type_operands(), #115). Every
#' other op class is resolved via its [ir_call_registry] entry's `type`
#' function.
#'
#' @param ir An IR node
#' @param schema List with `names`/`types` to resolve column types against
#' @return GPU type string
#' @keywords internal
ir_infer_type <- function(ir, schema) {
  # .subset2(): the nodes are classed lists, `$` would dispatch on them
  kind <- .subset2(ir, "kind")
  if (kind == "col") {
    idx <- if (is.null(.subset2(schema, ".hash"))) match(.subset2(ir, "name"), .subset2(schema, "names")) else ir_schema_pos(schema, .subset2(ir, "name"))
    if (is.na(idx)) {
      stop("Column '", .subset2(ir, "name"), "' not found.\n",
           "Available columns: ", paste(schema$names, collapse = ", "),
           call. = FALSE)
    }
    return(.subset2(schema, "types")[idx])
  }

  if (kind == "vec") {
    return(.subset2(ir, "type"))
  }

  if (kind == "lit") {
    # A bare NA (type = NULL) defaults to BOOL8 when asked in isolation --
    # matching `typeof(NA)` ("logical") in R, so `mutate(y = NA)` types `y`
    # as a logical column exactly like dplyr (T6 finding: this used to
    # default to FLOAT64 on the theory that it's always asked as part of a
    # call's arg_types where its contribution is a promotion-union no-op;
    # empirically wrong for a bare NA as an entire top-level mutate
    # expression, which never reaches a call node at all). See the "call"
    # branch below for the sibling-adoption logic that keeps this default
    # from over-eagerly promoting a *nested* NA in e.g. `x + NA`.
    type <- .subset2(ir, "type")
    if (is.null(type)) {
      return("BOOL8")
    }
    # (both literal checks return at once unless the literal is a Date or POSIXct value
    # or a Period/Duration/difftime object)
    if (unname(type) %in% c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS")) {
      ir_check_ts_lit(ir)
    }
    value <- .subset2(ir, "value")
    if (isS4(value) || inherits(value, "difftime")) {
      ir_check_timespan_lit(value)
    }
    return(type)
  }

  op <- .subset2(ir, "op")
  entry <- ir_call_registry[[op]]
  if (is.null(entry)) {
    stop("Unknown IR op: '", op, "'", call. = FALSE)
  }

  args <- .subset2(ir, "args")
  n <- length(args)
  arg_types <- character(n)
  is_isolated_na <- logical(n)
  for (i in seq_len(n)) {
    a <- .subset2(args, i)
    a_kind <- .subset2(a, "kind")
    # (a column's type is read here, without a call per leaf)
    t <- if (identical(a_kind, "col")) {
      idx <- if (is.null(.subset2(schema, ".hash"))) match(.subset2(a, "name"), .subset2(schema, "names")) else ir_schema_pos(schema, .subset2(a, "name"))
      if (is.na(idx)) {
        stop("Column '", .subset2(a, "name"), "' not found.\n",
             "Available columns: ", paste(schema$names, collapse = ", "),
             call. = FALSE)
      }
      .subset2(schema, "types")[idx]
    } else {
      ir_infer_type(a, schema)
    }
    if (!is.character(t) || length(t) != 1L) {
      # not a single type string: vapply() raises its error for it
      vapply(args, ir_infer_type, character(1), schema = schema)
    }
    arg_types[[i]] <- t
    is_isolated_na[[i]] <- identical(a_kind, "lit") && ir_is_untyped_na(a)
  }
  ir_call_type(ir, entry, arg_types, is_isolated_na)
}

# F96: the rule for a call node with an INT64 (integer64) argument. Native:
# the six comparisons against INT64/INT32 operands (a whole double literal was
# already retyped to INT64 by ir_int64_retype_cmp(); a fractional or double
# operand is bit64's truncation, not a FLOAT64 comparison), is.na(), a
# lag()/lead() without a default and the rank functions. Everything else
# (arithmetic, casts, if_else()/coalesce(), %in%, cumulative and window
# aggregates, ...) signals `cuplyr_type_needs_cpu`, so dplyr runs on the CPU with
# bit64's semantics and the result re-uploads exactly. A call with a
# timestamp operand is ir_check_ts_operands()'s (it carries an internal INT64
# literal for POSIXct shifts).
# @keywords internal
ir_int64_native_ops <- c("is.na", "row_number", "min_rank", "dense_rank", "percent_rank",
                         "cume_dist", "first", "last", "nth", "n_distinct")
ir_int64_cmp_ops <- c("==", "!=", "<", "<=", ">", ">=")
ir_check_int64_operands <- function(ir, arg_types) {
  if (any(match(arg_types, cuplyr_timestamp_types, 0L) > 0L)) {
    return(invisible())
  }
  op <- .subset2(ir, "op")
  ok <- if (match(op, ir_int64_cmp_ops, 0L) > 0L) {
    all(arg_types == "INT64" | arg_types == "INT32")
  } else if (match(op, ir_int64_native_ops, 0L) > 0L) {
    TRUE
  } else if (op == "lag" || op == "lead") {
    # (#74) a default that is an integer64 or an integer value fills exactly
    default <- .subset2(.subset2(ir, "meta"), "default")
    is.null(default) || isTRUE(.subset2(default, "na")) ||
      .subset2(default, "type") %in% c("INT64", "INT32")
  } else if (op == "%in%") {
    # (#74) an integer64 x against an integer64 or integer table (an NA in the
    # table matches an NA). base match() reads a double table through its
    # characters (`1e5` is not "100000"): the CPU.
    arg_types[[1L]] == "INT64" && arg_types[[2L]] %in% c("INT64", "INT32") &&
      identical(.subset2(.subset2(ir, "args")[[2L]], "kind"), "lit")
  } else {
    FALSE
  }
  if (!ok) {
    stop_type_needs_cpu("`", op, "()` of an integer64 value: bit64's rules run on the CPU.")
  }
  invisible()
}

# F96: `int64_col == 5` (a whole double literal, in int64 range) compares in
# integer64 in bit64, so the literal becomes an INT64 one and the comparison
# stays exact; any other double operand makes ir_check_int64_operands() send
# the call to the CPU. `args` are the two parsed operands of a comparison.
# @keywords internal
ir_int64_retype_cmp <- function(args, schema) {
  is_lit <- vapply(args, function(a) identical(.subset2(a, "kind"), "lit"), logical(1))
  if (sum(is_lit) != 1L) {
    return(args)
  }
  lit <- args[[which(is_lit)]]
  v <- .subset2(lit, "value")
  if (!identical(unname(.subset2(lit, "type")), "FLOAT64") || !is.double(v) || is.object(v) ||
        length(v) != 1L || !is.finite(v) || v != trunc(v) || abs(v) >= 2^63) {
    return(args)
  }
  other <- args[[which(!is_lit)]]
  type <- tryCatch(ir_infer_type(other, schema), error = function(e) NA_character_)
  if (identical(unname(type), "INT64")) {
    args[[which(is_lit)]] <- ir_lit(v, "INT64")
  }
  args
}

# A bare, untyped NA literal (its kind already known to be "lit").
ir_is_untyped_na <- function(a) {
  isTRUE(.subset2(a, "na")) && is.null(.subset2(a, "type"))
}

# The type of call node `ir` (registry entry `entry`) given the inferred types
# of its arguments, in order, and which arguments are bare untyped NA literals:
# the step ir_infer_type() takes once its arguments are typed, shared with
# ir_has_checked_int(), which types each subtree once.
ir_call_type <- function(ir, entry, arg_types, is_isolated_na) {
  args <- .subset2(ir, "args")
  op <- .subset2(ir, "op")
  # A bare, untyped NA literal argument (kind="lit", na=TRUE, type=NULL) is
  # a type no-op in R's arithmetic: `1L + NA` is integer, not double (NA is
  # coerced to the OTHER operand's type, it never forces a promotion). Since
  # each arg's type is inferred independently, an isolated NA arg
  # would otherwise surface as the "in isolation" BOOL8 default from the
  # branch above and incorrectly feed into infer_mutate_output_type()'s
  # promotion union. Substitute it with a sibling arg's type first (mirrors
  # src/expr_eval.hpp's resolve_static_type(), which does the same
  # adoption when building the actual AST) -- T6 finding: without this,
  # `mutate(y = int_col + NA)` came back FLOAT64 instead of matching
  # dplyr's INT32.
  if (!is.null(nms <- names(args))) {
    names(arg_types) <- nms
  }
  if (any(is_isolated_na) && !all(is_isolated_na)) {
    arg_types[is_isolated_na] <- arg_types[!is_isolated_na][1]
  }

  # F37: a timestamp argument the GPU can't take goes to the CPU, whatever
  # built the node (see ir_check_ts_operands(), which returns at once unless
  # an argument is a timestamp).
  if (any(match(arg_types, cuplyr_timestamp_types, 0L) > 0L)) {
    ir_check_ts_operands(ir, arg_types)
  }
  # F96: INT64 is integer64 (bit64's overflow-to-NA, truncation and ordering
  # rules): an argument of that type is native only for the few ops that are
  # exact on it (ir_check_int64_operands()). One match() for everything else.
  if (match("INT64", arg_types, 0L) > 0L) {
    ir_check_int64_operands(ir, arg_types)
  }
  # F48: the same for the STRING/BOOL8/INT32 arguments of reducers, windows
  # and comparisons (see ir_native_arg_types). ir_check_type_operands()
  # judges the ops of ir_native_arg_types, and a comparison, `%in%`, math
  # function or arithmetic operator that has a STRING argument (#115); it
  # returns at once for anything else.
  if (match(op, ir_native_arg_op_names, 0L) > 0L ||
        (match(op, ir_string_checked_ops, 0L) > 0L && match("STRING", arg_types, 0L) > 0L)) {
    ir_check_type_operands(ir, arg_types)
  }

  entry$type(arg_types)
}

#' Infer the time zone of a POSIXct-valued IR node
#'
#' The sibling of [ir_infer_type()] for the `tzone` attribute the result
#' would carry in R. Only meaningful for a TIMESTAMP_MICROSECONDS result (it
#' returns `"UTC"` for anything else): a column has its schema zone, a POSIXct
#' literal its own `tzone`, and every op that can return a POSIXct has an
#' explicit rule in [ir_tz_rules]. An op without one raises
#' `cuplyr_timestamp_needs_cpu` (the expression goes to the CPU when the
#' parse sees it, [ir_parse_quo()]) rather than guess a zone.
#'
#' @param ir An IR node
#' @param schema List with `names`/`types`/`tz`
#' @return A zone string as stored in `schema$tz`: a name, `""` (local), `NA`
#'   (no tzone attribute) or `"UTC"`
#' @keywords internal
ir_infer_tz <- function(ir, schema) {
  zone <- ir_tz_of(ir, schema)
  if (is.null(zone)) "UTC" else zone
}

# F46: the native lubridate rounding ops, "<fn>_date_<unit>" (the unit is
# part of the op name; ir_parse_lubridate_rounding() picks the combination).
# floor_date()/ceiling_date()/round_date() return x's class and zone.
# @keywords internal
ir_round_ops <- as.vector(outer(
  c("floor_date", "ceiling_date", "round_date"),
  c("second", "minute", "hour", "day", "week"),
  paste, sep = "_"
))

#' How each POSIXct-valued op gets its zone
#'
#' Verified against dplyr 1.2 / vctrs 0.7 on plain tibbles, for local,
#' absent, UTC and New York operands:
#'
#' - `x`: the result is `x` itself, a slice of it, or other values cast to
#'   `x`'s type (`vec_cast(y, x)`), so it has `x`'s zone (absent becomes
#'   `""`): `na_if()`, `replace_when()` (also `replace_values()`), `lag()`/
#'   `lead()` (with `default = `), `first()`/`last()`/`nth()`, `min()`/
#'   `max()`, `mean()`/`median()`, and cuplyr's `roll_min()`/`roll_max()`.
#' - `common`: vctrs' common type of the value operands in order
#'   ([tz_fold()]), then absent becomes `""`: `if_else()` (true, false,
#'   missing), `case_when()` (values in order, then `.default`),
#'   `coalesce()`.
#' - `as_posixct`: a POSIXct keeps its zone as is, a Date becomes UTC
#'   midnight (R's `as.POSIXct.Date`).
#' - `shift`: `ts_add_us`/`ts_sub_us` keep `x`'s zone attribute as is
#'   (an absent one stays absent).
#' - `round_date`: `round_date()` of a local or absent zone returns the
#'   session zone's name; floor_date()/ceiling_date() (in `x`) keep `""`.
#'
#' Not listed, so CPU: unary `-`, `abs()`, `cummax()`/`cummin()` (R's
#' `Math.POSIXt` rejects them, so dplyr errors). A bare `t +/- n` never
#' reaches here: its type check sends it to the CPU
#' ([infer_mutate_output_type()]); only the rounding calls rewrite it
#' (`ir_posixct_shift()`).
#'
#' @format A named list of op names per rule
#' @keywords internal
ir_tz_rules <- list(
  x = c("na_if", "replace_when", "lag", "lead", "first", "last", "nth",
        "min", "max", "mean", "median", "roll_min", "roll_max",
        grep("^(floor|ceiling)_date_", ir_round_ops, value = TRUE)),
  common = c("if_else", "case_when", "coalesce"),
  as_posixct = "as_posixct",
  # F46: `t +/- n` keeps x's zone attribute as is (an absent one stays absent)
  shift = c("ts_add_us", "ts_sub_us"),
  # F46: timechange::time_round() takes the zone from lubridate's tz(), so a
  # local ("" / absent) zone comes back as the session zone's name, unlike
  # floor_date()/ceiling_date() which keep "".
  round_date = grep("^round_date_", ir_round_ops, value = TRUE)
)

# The value operands of a vctrs-common op, in fold order.
# @keywords internal
ir_tz_value_args <- function(ir) {
  args <- ir$args
  n <- length(args)
  switch(ir$op,
    if_else = args[-1],                                 # true, false, missing
    case_when = args[c(seq(2L, n - 1L, by = 2L), n)],   # val_1, ..., default
    args                                                # coalesce
  )
}

# `NULL` when `ir` is not POSIXct-valued, else its zone.
# @keywords internal
ir_tz_of <- function(ir, schema) {
  if (identical(ir$kind, "col")) {
    idx <- match(ir$name, schema$names)
    if (is.na(idx) || !identical(unname(schema$types[idx]), "TIMESTAMP_MICROSECONDS")) {
      return(NULL)
    }
    return(tz_by_position(schema)[[idx]])
  }
  if (identical(ir$kind, "lit") || identical(ir$kind, "vec")) {
    if (!identical(unname(ir$type), "TIMESTAMP_MICROSECONDS") || isTRUE(ir$na)) {
      return(NULL)
    }
    return(tz_of_attr(ir$value))
  }
  if (!identical(unname(ir_infer_type(ir, schema)), "TIMESTAMP_MICROSECONDS")) {
    return(NULL)
  }
  op <- ir$op
  if (op %in% ir_tz_rules$x) {
    # the result has x's type, so x is the POSIXct that sets the zone
    return(tz_localize(ir_tz_of(ir$args[[1]], schema) %||% "UTC"))
  }
  if (op %in% ir_tz_rules$common) {
    zone <- NULL
    for (arg in ir_tz_value_args(ir)) {
      zone <- tz_fold(zone, ir_tz_of(arg, schema))
    }
    return(tz_localize(zone %||% "UTC"))
  }
  if (op %in% ir_tz_rules$shift) {
    return(ir_tz_of(ir$args[[1]], schema) %||% "UTC")
  }
  if (op %in% ir_tz_rules$round_date) {
    zone <- ir_tz_of(ir$args[[1]], schema) %||% "UTC"
    return(if (is.na(zone) || !nzchar(zone)) session_tz() else zone)
  }
  if (op %in% ir_tz_rules$as_posixct) {
    # a Date becomes UTC midnight; a POSIXct keeps its zone
    return(ir_tz_of(ir$args[[1]], schema) %||% "UTC")
  }
  stop_timestamp_needs_cpu(
    op, "() on a POSIXct value: no time zone rule on the GPU path."
  )
}

# Run ir_tz_of() over every POSIXct-valued call of a parsed expression, so an
# op without a zone rule (ir_tz_rules) sends the whole expression to the CPU
# at parse time, wherever it sits in the tree. A no-op without a POSIXct
# column in the schema (constant subtrees are already folded in R).
# @keywords internal
ir_check_tz_rules <- function(ir, schema) {
  if (!(if (is.null(.subset2(schema, ".hash"))) any(unname(.subset2(schema, "types")) == "TIMESTAMP_MICROSECONDS")
        else ir_schema_has_type(schema, "TIMESTAMP_MICROSECONDS"))) {
    return(invisible())
  }
  visit <- function(node) {
    if (!identical(node$kind, "call")) {
      return(invisible())
    }
    meta_nodes <- Filter(function(m) is.list(m) && !is.null(m$kind), node$meta)
    for (child in c(node$args, meta_nodes)) visit(child)
    ir_tz_of(node, schema)
  }
  visit(ir)
  invisible()
}

# -----------------------------------------------------------------------------
# ir_call_registry - the extension contract (section 6)
# -----------------------------------------------------------------------------
#
# Adding a function is two edits, never a parser change:
#   R side: one entry here -- arity (int or NA for variable), an optional
#     `parse` desugaring hook (NULL if the op needs none), a `type`
#     function computing the GPU output type from argument types, and a
#     `lower` spec: list(ast_op = "<ENUM>") for an AST-native op (T2 looks
#     the enum name up directly), or list(handler = "<name>") for a
#     non-AST cuDF call (T2 adds one case in apply_handler()). `lower` is
#     NULL for ops that are always fully desugared at parse time (between,
#     log2, log10) and therefore never survive to reach lowering under
#     their own op name.
#   C++ side: nothing for ast_op entries; one apply_handler() case for
#     handler entries.

# F50: the labels of a bare factor column node, or NULL when the node is not
# one, the schema's names are duplicated (the levels can't be told apart, as in
# ir_factor_rule()), the levels are unknown, or a level is NA (an NA level is
# lost on upload, so the rewrites below would be wrong): the callers then keep
# the plain node and F18's rule sends it to the CPU as before.
# @keywords internal
ir_factor_col_levels <- function(node, schema) {
  if (!identical(node$kind, "col") || !"DICTIONARY32" %in% schema$types ||
      anyDuplicated(schema$names) > 0L) {
    return(NULL)
  }
  i <- match(node$name, schema$names)
  if (is.na(i) || !identical(unname(schema$types[i]), "DICTIONARY32")) {
    return(NULL)
  }
  lv <- schema$factor_levels[[node$name]]
  if (is.null(lv) || anyNA(lv)) {
    return(NULL)
  }
  lv
}

# F50: `factor_codes(f)` for a bare factor column node.
# @keywords internal
ir_factor_codes <- function(col) {
  ir_call("factor_codes", list(col))
}

# F50: the label a comparison operand stands for: a length-1 STRING literal
# (NA_character_ included), or, when `allow_na` is set, the bare logical NA.
# Returns list(label = <chr1>) or NULL.
# @keywords internal
ir_factor_label_operand <- function(node, allow_na = TRUE) {
  if (!identical(node$kind, "lit")) {
    return(NULL)
  }
  if (isTRUE(node$na) && is.null(node$type) && allow_na) {
    return(list(label = NA_character_))
  }
  if (identical(unname(node$type), "STRING") && length(node$value) == 1L && is.character(node$value)) {
    return(list(label = unname(node$value)))
  }
  NULL
}

# F50: the parse hook of ==, !=, <, <=, >, >=. A bare factor column against a
# STRING label becomes a comparison of INT32 codes against the label's level
# position, keeping the operand order. A label that is not a level matches no
# code: 0L for ==/!= (FALSE / TRUE, NA rows stay NA), NA for the ordering ops
# (NA everywhere, no warning, as in base R's Ops.ordered); an NA label gives an
# NA code either way. The ordering ops are rewritten for an ordered factor
# only (an unordered one keeps the node so R's "not meaningful for factors"
# warning comes from the CPU). Every other shape keeps the plain node.
# @keywords internal
ir_parse_factor_cmp <- function(op) {
  force(op)
  is_order <- op %in% c("<", "<=", ">", ">=")
  function(args, schema) {
    plain <- ir_call(op, args)
    if (length(args) != 2L || !"DICTIONARY32" %in% schema$types) {
      return(plain)
    }
    levels_ <- lapply(args, ir_factor_col_levels, schema = schema)
    is_fct <- !vapply(levels_, is.null, logical(1))
    if (sum(is_fct) != 1L) {
      return(plain)
    }
    f_pos <- which(is_fct)
    lv <- levels_[[f_pos]]
    if (is_order && !isTRUE(attr(lv, "ordered"))) {
      return(plain)
    }
    operand <- ir_factor_label_operand(args[[3L - f_pos]], allow_na = !is_order)
    if (is.null(operand)) {
      return(plain)
    }
    k <- match(operand$label, lv)
    if (is.na(operand$label) || (is_order && is.na(k))) {
      code <- ir_lit(NULL, "INT32", na = TRUE)
    } else {
      code <- ir_lit(if (is.na(k)) 0L else k, "INT32")
    }
    new_args <- args
    new_args[[f_pos]] <- ir_factor_codes(args[[f_pos]])
    new_args[[3L - f_pos]] <- code
    ir_call(op, new_args)
  }
}

# F50: the parse hook of %in%. A bare factor column against a set of labels (a
# STRING literal/vector, the bare NA, an empty vector, or a factor value, whose
# labels are matched, as base R's match() does) becomes `codes %in% positions`.
# Non-levels drop out of the set; an NA in it stays NA and matches the NA
# codes. Everything else (a number set, a factor on the right) keeps the
# plain node.
# @keywords internal
ir_parse_factor_in <- function(args, schema) {
  # A set that is not a literal (a column, a folded call) has no native path.
  if (length(args) == 2L && !identical(.subset2(args[[2L]], "kind"), "lit")) {
    fallback_cause("%in% needs a literal set on the right.")
    return(NULL)
  }
  plain <- ir_call("%in%", args)
  if (length(args) != 2L || !"DICTIONARY32" %in% schema$types) {
    return(plain)
  }
  lv <- ir_factor_col_levels(args[[1]], schema)
  set <- args[[2]]
  if (is.null(lv) || !identical(set$kind, "lit")) {
    return(plain)
  }
  labels <- if (isTRUE(set$na) && is.null(set$type)) {
    NA_character_
  } else if (identical(unname(set$type), "STRING")) {
    set$value
  } else if (identical(unname(set$type), "DICTIONARY32") && is.factor(set$value)) {
    as.character(set$value)
  } else {
    return(plain)
  }
  pos <- match(labels, lv)
  pos <- unique(pos[!is.na(pos) | is.na(labels)])
  codes <- if (length(pos) == 1L && is.na(pos)) {
    ir_lit(NULL, "INT32", na = TRUE)
  } else {
    ir_lit(as.integer(pos), "INT32")
  }
  ir_call("%in%", list(ir_factor_codes(args[[1]]), codes))
}

# F50: TRUE iff every string in `x` reaches the GPU as UTF-8. Strings are
# uploaded as their raw CHAR() bytes and compared bytewise there, so a
# latin1/bytes string (read.csv(encoding = "latin1")) would never equal a
# UTF-8 one, while dplyr translates both. A string counts when it is marked
# UTF-8, or unmarked ("unknown", the native encoding) and either ASCII or
# valid UTF-8 in a UTF-8 session. Literals in a UTF-8 session's source code
# are marked UTF-8, so the usual non-ASCII labels ("\u00e9t\u00e9") pass.
# @keywords internal
ir_strings_are_utf8 <- function(x) {
  enc <- Encoding(x)
  if (any(enc %in% c("latin1", "bytes"))) {
    return(FALSE)
  }
  native <- x[enc == "unknown" & !is.na(x)]
  if (length(native) == 0L) {
    return(TRUE)
  }
  if (isTRUE(l10n_info()[["UTF-8"]])) {
    return(all(validUTF8(native)))
  }
  # a non-UTF-8 session: native non-ASCII bytes are in that locale's encoding
  !anyNA(iconv(native, "ASCII", "ASCII"))
}

# Does a factor_labels call occur anywhere in `node`, walked as
# ir_decode_meets_non_utf8()'s collecting walk does (call arguments, IR nodes
# in `meta`, plain lists)?
# @keywords internal
ir_has_factor_labels <- function(node) {
  if (inherits(node, "cuplyr_ir")) {
    if (!identical(.subset2(node, "kind"), "call")) {
      return(FALSE)
    }
    if (identical(.subset2(node, "op"), "factor_labels")) {
      return(TRUE)
    }
    args <- .subset2(node, "args")
    for (i in seq_along(args)) {
      arg <- .subset2(args, i)
      # (an IR leaf has no factor_labels call: answered without the call)
      if (inherits(arg, "cuplyr_ir") && !identical(.subset2(arg, "kind"), "call")) {
        next
      }
      if (ir_has_factor_labels(arg)) {
        return(TRUE)
      }
    }
    for (m in .subset2(node, "meta")) {
      if (is.list(m) && !is.null(m$kind) && ir_has_factor_labels(m)) {
        return(TRUE)
      }
    }
    return(FALSE)
  }
  if (is.list(node)) {
    for (i in seq_along(node)) {
      if (ir_has_factor_labels(.subset2(node, i))) {
        return(TRUE)
      }
    }
  }
  FALSE
}

# F50: TRUE iff `ir` decodes factor labels (factor_labels, whose levels
# ir_parse_factor_conversion() only builds from UTF-8 strings) and also holds
# a string literal that isn't UTF-8 (`as.character(f) == lit` with a latin1
# `lit`): the GPU would compare the two byte encodings and never match.
# @keywords internal
ir_decode_meets_non_utf8 <- function(ir) {
  # the result needs a factor_labels call; look for one before collecting strings
  if (!ir_has_factor_labels(ir)) {
    return(FALSE)
  }
  decodes <- FALSE
  strings <- list()
  walk <- function(node) {
    if (inherits(node, "cuplyr_ir")) {
      if (identical(node$kind, "call")) {
        decodes <<- decodes || identical(node$op, "factor_labels")
        lapply(node$args, walk)
        # IR operands held in meta (lag()'s `default`), as ir_factor_rule() visits
        lapply(Filter(function(m) is.list(m) && !is.null(m$kind), node$meta), walk)
      } else if (identical(node$kind, "lit") && is.character(node$value)) {
        strings[[length(strings) + 1L]] <<- node$value
      }
    } else if (is.list(node)) {
      lapply(node, walk)
    }
    invisible()
  }
  walk(ir)
  decodes && !ir_strings_are_utf8(unlist(strings))
}

# F50: as.character()/as.integer()/as.numeric()/as.double() of a bare factor
# column (a symbol or `.data$f`): labels (NA for NA codes), codes, or codes as
# a double. Returns NULL for any other call, which then parses exactly as it
# did before (these names have no registry entry, so a constant argument
# folds, a column argument falls back).
# @keywords internal
ir_parse_factor_conversion <- function(expr, schema, fn_name) {
  if (length(expr) != 2L || (!is.null(names(expr)) && nzchar(names(expr)[2])) ||
      !"DICTIONARY32" %in% schema$types) {
    return(NULL)
  }
  # `(f)` and an embedded quosure (`as.character({{ v }})`) are transparent;
  # a symbol naming a column is that column whatever the quosure's env. An
  # unsupplied `{{ v }}` wraps the missing-argument sentinel, which can't be
  # read once bound to `arg`, so each slot is checked before it is extracted;
  # declining lets as.character(<missing>) fold to "" as in dplyr.
  if (rlang::is_missing(expr[[2]])) {
    return(NULL)
  }
  arg <- expr[[2]]
  repeat {
    if (rlang::is_quosure(arg)) {
      if (rlang::quo_is_missing(arg)) {
        return(NULL)
      }
      arg <- rlang::quo_get_expr(arg)
    } else if (rlang::is_call(arg, "(") && length(arg) == 2L) {
      if (rlang::is_missing(arg[[2]])) {
        return(NULL)
      }
      arg <- arg[[2]]
    } else {
      break
    }
  }
  name <- if (is.symbol(arg)) {
    as.character(arg)
  } else if (is_data_pronoun_call(arg)) {
    pronoun_call_name(arg)
  } else {
    return(NULL)
  }
  if (is.null(name) || !name %in% schema$names) {
    return(NULL)
  }
  col <- ir_col(name)
  lv <- ir_factor_col_levels(col, schema)
  if (is.null(lv)) {
    return(NULL)
  }
  if (fn_name == "as.character" && !ir_strings_are_utf8(lv)) {
    return(NULL)
  }
  switch(fn_name,
    as.character = ir_call("factor_labels", list(col, ir_lit(as.character(lv), "STRING"))),
    as.integer = ir_factor_codes(col),
    ir_call("cast_float64", list(ir_factor_codes(col)))
  )
}

# xor(): lowered to NOT_EQUAL, which needs BOOL8 operands, but R's xor() coerces numbers and
# strings. Anything that is not logical on both sides is left to dplyr.
ir_parse_xor <- function(args, schema) {
  bool <- vapply(args, function(a) {
    identical(unname(tryCatch(ir_infer_type(a, schema), error = function(e) NA_character_)),
              "BOOL8")
  }, logical(1))
  if (!all(bool)) {
    fallback_cause("xor() needs logical operands.")
    return(NULL)
  }
  ir_call("xor", args)
}

# R gives a logical operand a numeric type the GPU evaluator doesn't: window
# max()/min(), abs() and unary `-` of a logical are integers, round() of a
# logical is a double (and cuDF's round rejects a BOOL8 column, libcudf 26.x's
# ABS a BOOL8 operand). The parse hooks of those
# ops wrap a BOOL8 first argument in `cast_to` (`cast_int32`/`cast_float64`,
# nulls kept), so the node's inferred type and the evaluated column are R's
# type, for the plain verbs and everything that rewrites into them
# (across(), the colwise verbs). summarise()'s own max()/min() aggregates are
# parsed elsewhere (make_aggregation() casts in F34) and never get here.
# @keywords internal
ir_cast_bool8_first <- function(args, schema, cast_to) {
  if (length(args) < 1L) {
    return(args)
  }
  type <- tryCatch(ir_infer_type(args[[1L]], schema), error = function(e) NA_character_)
  if (identical(unname(type), "BOOL8")) {
    args[[1L]] <- ir_call(cast_to, list(args[[1L]]))
  }
  args
}

ir_parse_bool8_cast <- function(op, cast_to) {
  force(op)
  force(cast_to)
  function(args, schema) {
    ir_call(op, ir_cast_bool8_first(args, schema, cast_to))
  }
}

# The parse hook of min()/max() in mutate()/filter()/summarise() arguments: a
# logical argument is an integer (dplyr). Over an empty group an INT32 argument
# gives a double in dplyr, but that is the dot's TYPE, not its arithmetic (the
# groups that have rows compute in integers, F42's rules included), so the call
# stays integer here and the verb casts the dot's root (minmax_dot_root(),
# R/minmax-warn.R).
# @keywords internal
ir_parse_minmax <- function(op) {
  force(op)
  function(args, schema) {
    ir_call(op, ir_cast_bool8_first(args, schema, "cast_int32"))
  }
}

# F124: the type a dot has in dplyr when every min()/max() call over an INT32
# argument that can meet an empty group is a double: `ir_infer_type()` of `ir`
# with those calls typed FLOAT64 (a call over a group scalar, `max(n())`, never
# meets an empty vector and keeps its type). A type inference over the IR the
# parser built once, not a second parse (which would evaluate a column-free
# `runif(1)` again). The amount of a Date shift is left as it is: dplyr's result
# is a Date whatever the amount's type.
# @keywords internal
ir_infer_type_minmax_double <- function(ir, schema) {
  if (!identical(.subset2(ir, "kind"), "call")) {
    return(ir_infer_type(ir, schema))
  }
  op <- .subset2(ir, "op")
  if (op == "date_add_days" || op == "date_sub_days") {
    return(ir_infer_type(ir, schema))
  }
  entry <- ir_call_registry[[op]]
  if (is.null(entry)) {
    stop("Unknown IR op: '", op, "'", call. = FALSE)
  }
  args <- .subset2(ir, "args")
  n <- length(args)
  arg_types <- character(n)
  is_isolated_na <- logical(n)
  for (i in seq_len(n)) {
    a <- .subset2(args, i)
    arg_types[[i]] <- ir_infer_type_minmax_double(a, schema)
    is_isolated_na[[i]] <- identical(.subset2(a, "kind"), "lit") && ir_is_untyped_na(a)
  }
  if ((op == "min" || op == "max") && n == 1L && arg_types[[1L]] %in% c("INT32", "BOOL8") &&
      !ir_is_group_scalar(args[[1L]])) {
    return("FLOAT64")
  }
  ir_call_type(ir, entry, arg_types, is_isolated_na)
}

# The R value of a column-free IR subtree made of literals and pure ops
# (`-1`, `-(2)`, `1 + 1`), or `ok = FALSE`. Unlike ir_fold_literal_call() it also
# evaluates a unary minus, which that fold leaves as a call.
# @keywords internal
ir_const_value <- function(node) {
  got <- ir_lit_r_value(node)
  if (got$ok) {
    return(got)
  }
  if (!inherits(node, "cuplyr_ir") || !identical(node$kind, "call") ||
      !node$op %in% ir_foldable_pure_ops) {
    return(list(ok = FALSE))
  }
  vals <- vector("list", length(node$args))
  for (i in seq_along(node$args)) {
    v <- ir_const_value(node$args[[i]])
    if (!v$ok) {
      return(list(ok = FALSE))
    }
    vals[i] <- list(v$value)
  }
  ir_eval_pure_op(node$op, vals)
}

# F67: the parse hook of round(). The GPU rule is R's fround() for a constant
# `digits`, so the second argument must evaluate in R (column-free) to one
# non-NA numeric/logical value, which is passed on as a FLOAT64 literal with
# the raw double (the handler applies `floor(digits + 0.5)` itself). A column,
# NA/NaN, a vector or anything else returns NULL: the verb's CPU fallback gives
# dplyr's value or error. A logical x is cast to a double first (F19-a2).
ir_parse_round <- function(args, schema) {
  if (length(args) == 2L) {
    d <- ir_const_value(args[[2L]])
    if (!d$ok || !(is.numeric(d$value) || is.logical(d$value)) || is.na(d$value)) {
      return(NULL)
    }
    args[[2L]] <- ir_lit(as.double(d$value), "FLOAT64")
  } else if (length(args) != 1L) {
    return(NULL)
  }
  ir_call("round", ir_cast_bool8_first(args, schema, "cast_float64"))
}

# F37: the parse hook of "+" and "-" (it only sees parsed args). A Date
# shifted by a whole number of days becomes a native date_add_days/
# date_sub_days node; every other timestamp shape that dplyr can compute goes
# to the CPU (`stop_timestamp_needs_cpu()`): a fractional/NA/double shift,
# `ts - ts` (a difftime, which surfaces F18's upload error unless the result
# drops it), and a unary sign (base R errors on a unary minus). Shapes base R
# rejects (`n - d`, `d + d2`) and non-timestamp calls keep the plain node, so
# the type check raises its usual error.
ir_parse_ts_arith <- function(op) {
  force(op)
  function(args, schema) {
    if (op == "-" && length(args) == 1L) {
      args <- ir_cast_bool8_first(args, schema, "cast_int32")
    }
    plain <- ir_call(op, args)
    if (!ir_args_may_be_timestamp(args, schema)) {
      return(plain)
    }
    types <- tryCatch(
      vapply(args, ir_infer_type, character(1), schema = schema),
      error = function(e) NULL
    )
    if (is.null(types) || !any(types %in% cuplyr_timestamp_types)) {
      return(plain)
    }
    is_ts <- types %in% cuplyr_timestamp_types
    if (length(args) == 1L) {
      stop_timestamp_needs_cpu("unary ", op, " on a timestamp")
    }
    if (all(is_ts)) {
      if (op == "-") {
        stop_timestamp_needs_cpu("`-` of two timestamps is a difftime")
      }
      return(plain)
    }
    # a bare NA (`d + NA`) adopts the date's type, so the type check would
    # say "Date + Date"; dplyr gives an NA Date
    if (any(vapply(args, function(a) identical(a$kind, "lit") && isTRUE(a$na), logical(1)))) {
      stop_timestamp_needs_cpu("a timestamp shifted by NA")
    }
    ts_pos <- which(is_ts)
    if (op == "-" && ts_pos == 2L) {
      return(plain)   # number - date: R errors
    }
    if (!identical(unname(types[ts_pos]), "TIMESTAMP_DAYS")) {
      return(plain)   # POSIXct: F32's CPU route (ir_posixct_shift() for F46)
    }
    n <- args[[3L - ts_pos]]
    if (identical(n$kind, "lit")) {
      v <- n$value
      # Unclassed only, as in ir_posixct_shift(): a lubridate Period/Duration
      # (`days(1)`) is a double-storage S4 object that passes is.numeric(),
      # and as.integer() on it gives seconds, not days. The plain node's type
      # check sends it to the CPU (a difftime fails is.numeric() already).
      if (is.object(v) || !n$type %in% c("INT32", "FLOAT64")) {
        return(plain)
      }
      if (!(is.numeric(v) && length(v) == 1L && is.finite(v) && v == trunc(v) &&
            abs(v) <= .Machine$integer.max)) {
        return(plain)
      }
      n <- ir_lit(as.integer(v), "INT32")
    } else if (!identical(unname(types[3L - ts_pos]), "INT32")) {
      return(plain)   # a double/logical shift: dplyr may be fractional
    }
    ir_call(if (op == "+") "date_add_days" else "date_sub_days",
            list(args[[ts_pos]], n))
  }
}

# F46: the operand of a native floor_date()/ceiling_date()/round_date() may be a
# POSIXct shifted by a whole-number literal of seconds (`floor_date(t + 3600,
# "hour")`). Elsewhere `t +/- n` stays on F32's CPU route (the result's absent
# tzone attribute can't be told from "" in the rounded result, but can in a
# bare shift), so the rewrite happens here, only at the rounding call.
# @keywords internal
ir_posixct_shift <- function(ir, schema) {
  if (!identical(ir$kind, "call") || !ir$op %in% c("+", "-") || length(ir$args) != 2L) {
    return(ir)
  }
  types <- tryCatch(
    vapply(ir$args, ir_infer_type, character(1), schema = schema),
    error = function(e) NULL
  )
  ts_pos <- which(unname(types) == "TIMESTAMP_MICROSECONDS")
  if (length(ts_pos) != 1L || (ir$op == "-" && ts_pos == 2L)) {
    return(ir)
  }
  n <- ir$args[[3L - ts_pos]]
  v <- n$value
  # Unclassed only: a Period (`hours(1)`) is a double-storage S4 object whose
  # data part is 0, and a difftime/Duration has its own unit.
  if (!identical(n$kind, "lit") || isTRUE(n$na) || is.object(v) ||
      !n$type %in% c("INT32", "FLOAT64") || !is.numeric(v) || length(v) != 1L ||
      !is.finite(v) || v != trunc(v) || abs(v) > 1e9) {
    return(ir)
  }
  ir_call(if (ir$op == "+") "ts_add_us" else "ts_sub_us",
          list(ir$args[[ts_pos]], ir_lit(v * 1e6, "INT64")))
}

# Cheap pre-check for ir_parse_ts_arith(): the Date shift can only be built
# when the schema has a timestamp column or an argument is a timestamp
# literal. Skips re-inferring whole subtrees for every `x1 + x2 + ...` step.
# A timestamp buried deeper (`(as.Date(lit) + n) + 1L`) keeps the plain
# node, which is correct, just not native: every CPU decision of the hook is
# also made by the type inference (ir_check_ts_operands() for a unary sign
# and a bare NA, infer_mutate_output_type() for a shift and `ts - ts`).
# @keywords internal
ir_args_may_be_timestamp <- function(args, schema) {
  if (if (is.null(.subset2(schema, ".hash"))) any(match(.subset2(schema, "types"), cuplyr_timestamp_types, 0L) > 0L)
      else ir_schema_has_timestamp(schema)) {
    return(TRUE)
  }
  for (i in seq_along(args)) {
    a <- .subset2(args, i)
    kind <- .subset2(a, "kind")
    if ((identical(kind, "lit") || identical(kind, "vec")) &&
          match(unname(.subset2(a, "type") %||% ""), cuplyr_timestamp_types, 0L) > 0L) {
      return(TRUE)
    }
  }
  FALSE
}

# TRUE iff the node's inferred type is a timestamp (Date/POSIXct).
# @keywords internal
ir_type_is_timestamp <- function(ir, schema) {
  type <- tryCatch(ir_infer_type(ir, schema), error = function(e) NA_character_)
  unname(type) %in% cuplyr_timestamp_types
}

# F37: the registry ops the GPU computes correctly when an argument is a
# timestamp (Date/POSIXct). ir_check_ts_operands() sends every other op with a
# timestamp argument to the CPU, where dplyr gives its result or its error.
# Before Date shifts were native, a shifted Date never reached these ops
# (`d + 1` itself went to the CPU); now `d + 1L` is a plain TIMESTAMP_DAYS
# value like a Date column, so the rule goes by type, never by node kind.
# Listed ops still check their own argument mixes: `+`/`-` (ir_parse_ts_arith()
# and infer_mutate_output_type()), the comparisons (same timestamp type only,
# below), if_else()/case_when()/coalesce() (ir_unify_types()), na_if()/
# replace_when() (ir_check_cast_to_x()), as.Date()/as.POSIXct() (their own
# type fns), and POSIXct-valued ops (ir_check_tz_rules()).
# `%in%` is listed but only native for a timestamp x against a set literal of
# the same timestamp type (ir_check_ts_operands()); `match()` compares the raw
# numbers, so any other mix stays on the CPU.
# Not listed, so CPU: `*`, `/`, `^`, `%%`, `%/%`, `&`, `|`, `!`, xor(), the math functions
# (round() keeps a Date in R, floor()/abs()/sqrt()/... error), cumulative
# functions (R errors except for cummean()), sum/sd/var (no cudf
# reduction over a timestamp), near(), the
# string functions (R formats the Date first), roll_mean/sum/sd/median.
ir_ts_native_ops <- c(
  "+", "-", "date_add_days", "date_sub_days", "ts_add_us", "ts_sub_us", "%in%",
  "==", "!=", "<", "<=", ">", ">=",
  "is.na", "is.nan", "if_else", "case_when", "coalesce", "na_if", "replace_when",
  "lag", "lead", "first", "last", "nth", "min", "max", "mean", "median", "n_distinct",
  "row_number", "min_rank", "dense_rank", "percent_rank", "cume_dist",
  "consecutive_id", "roll_min", "roll_max",
  "as.Date", "as.POSIXct", "as_date", "as_posixct",
  "year", "month", "day", "hour", "minute", "second", "second_dbl", "quarter", "yday", "wday",
  ir_round_ops
)

# F37: the timestamp rule of ir_infer_type(), run on every call node `ir`
# with its argument types (bare NAs already resolved to a sibling's type).
# These signal `cuplyr_timestamp_needs_cpu`: a timestamp argument of an op
# outside ir_ts_native_ops; a unary `+`/`-` or a `+`/`-` with a bare NA; a
# comparison of a timestamp with anything but the same timestamp type (with a
# number or string the GPU truncates the literal or has no such comparison;
# with a Date vs a POSIXct R compares the raw numbers and warns), except a
# numeric NA/NaN literal (`d > NaN` is NA either way, F11); a timestamp in a
# condition position. Literal values are checked on their own
# (ir_check_ts_lit()). ir_parse_quo() runs the type inference over the whole
# tree, so this covers every way a node gets built: the parser, the desugars
# (between() expands to `>=` and `<=`), and nesting at any depth.
# @keywords internal
ir_check_ts_operands <- function(ir, arg_types) {
  # F41: a timestamp mean()/median() is only native as a whole value (the
  # aggregate is rounded/floored to the column type, which dplyr's double
  # isn't). Used inside any other expression (`t >= mean(t)`, `mean(d) + 1L`)
  # the result must stay unrounded: CPU.
  for (i in seq_along(ir$args)) {
    a <- ir$args[[i]]
    if (identical(a$kind, "call") && a$op %in% c("mean", "median") &&
        unname(arg_types[i]) %in% cuplyr_timestamp_types) {
      stop_timestamp_needs_cpu(a$op, "() of a timestamp inside `", ir$op, "()`: not on the GPU.")
    }
  }
  is_ts <- arg_types %in% cuplyr_timestamp_types
  if (!any(is_ts)) {
    return(invisible())
  }
  op <- ir$op
  if (op %in% c("mean", "median") && !unname(arg_types[1]) %in% c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS")) {
    stop_timestamp_needs_cpu(op, "() of a ", unname(arg_types[1]), ": not on the GPU.")
  }
  if (!op %in% ir_ts_native_ops) {
    stop_timestamp_needs_cpu(op, "() of a timestamp: not on the GPU.")
  }
  # ir_parse_ts_arith() sends these to the CPU too, but it skips a node whose
  # timestamp is nested (`-(as.Date(lit) + n)` without a Date column), and
  # the type fns would keep a unary sign's Date type or call `d + NA` a
  # "Date + Date". Base R errors on a unary minus, returns the timestamp for
  # a unary plus, and gives an NA timestamp for a bare-NA shift.
  if (op %in% c("+", "-")) {
    if (length(arg_types) == 1L) {
      stop_timestamp_needs_cpu("unary ", op, " on a timestamp: not on the GPU.")
    }
    if (any(vapply(ir$args, function(a) identical(a$kind, "lit") && isTRUE(a$na), logical(1)))) {
      stop_timestamp_needs_cpu("a timestamp shifted by NA: not on the GPU.")
    }
  }
  if (identical(op, "%in%")) {
    # F41: a timestamp x against a set literal of the same timestamp type (a
    # POSIXct set compares instants whatever its tzone). Anything else (mixed
    # Date/POSIXct, a numeric or string set, a timestamp set against another
    # x) is match() on raw numbers or strings: CPU. A fractional Date set is
    # caught by ir_check_ts_lit().
    if (length(arg_types) != 2L || length(unique(unname(arg_types))) != 1L ||
        !identical(ir$args[[2]]$kind, "lit")) {
      stop_timestamp_needs_cpu("%in% of a timestamp and a different type: not on the GPU.")
    }
  }
  if (op %in% c("==", "!=", "<", "<=", ">", ">=")) {
    # A plain numeric NA literal takes the timestamp's type. A classed one
    # (NA_integer64_, a Date/POSIXct NA) keeps its own, which its Ops method
    # compares: CPU when it differs.
    missing_num <- vapply(ir$args, function(a) {
      identical(a$kind, "lit") && is.numeric(a$value) && !is.object(a$value) &&
        length(a$value) == 1L && is.na(a$value)
    }, logical(1))
    if (length(unique(unname(arg_types[!missing_num]))) > 1L) {
      stop_timestamp_needs_cpu(
        "`", op, "` of ", paste(unname(arg_types), collapse = " and "), ": not on the GPU."
      )
    }
  }
  n <- length(arg_types)
  cond_idx <- switch(op,
    if_else = 1L,
    case_when = if (n >= 3L) seq(1L, n - 1L, by = 2L),
    replace_when = if (n >= 3L) seq(2L, n - 1L, by = 2L),
    NULL
  )
  if (any(is_ts[cond_idx])) {
    stop_timestamp_needs_cpu(op, "(): a timestamp condition.")
  }
  invisible()
}

# F37: the literal half of the timestamp rule, run by ir_infer_type() on every
# literal it reaches (and by ir_parse_shift_call() on a lag()/lead()
# `default`, which sits in `meta`). A Date literal becomes a TIMESTAMP_DAYS
# scalar, an int32 count of days (build_scalar() truncates), but an R Date
# can hold a fraction: `seq(a, b, length.out = k)` breakpoints, midpoints,
# mean() of Dates. `d >= 19724.5` would become `d >= 19724`, and a fractional
# value in if_else()/coalesce()/... would be truncated rather than floored
# like an upload (tbl_gpu()) is. So a Date literal with any non-whole (or
# out of int32 range) value sends its expression to the CPU, where dplyr
# compares the real value. NA values are fine (a null scalar). A POSIXct
# literal is rounded to microseconds by build_scalar() exactly as
# posixct_to_gpu() rounds the columns they meet, so only one that is +-Inf or
# beyond int64 microseconds (F81, the same range test as the upload) goes to
# the CPU: filter() then gives dplyr's result, and a mutate() re-uploads the
# value with the unrepresentable-timestamp warning.
# @keywords internal
ir_check_ts_lit <- function(ir) {
  type <- unname(ir$type)
  if (!(identical(type, "TIMESTAMP_DAYS") || identical(type, "TIMESTAMP_MICROSECONDS")) ||
      is.null(ir$value)) {
    return(invisible())
  }
  v <- unclass(ir$value)
  v <- v[!is.na(v)]
  if (identical(type, "TIMESTAMP_MICROSECONDS")) {
    s <- v * 1e6
    if (!all(is.finite(v) & s >= -2^63 & s < 2^63)) {
      stop_timestamp_needs_cpu("a POSIXct value the GPU can't hold: not on the GPU.")
    }
    return(invisible())
  }
  if (!all(is.finite(v) & v == trunc(v) & abs(v) <= .Machine$integer.max)) {
    stop_timestamp_needs_cpu("a Date value that isn't a whole day: not on the GPU.")
  }
  invisible()
}

# F48: is `x` a lubridate Period/Duration/Interval or a base difftime? Their
# numeric payload is not what R computes with (`x + days(1)` errors, `x <
# days(1)` compares against the Period's lubridate value), so a literal of
# one of these classes goes to the CPU wherever it appears.
# @keywords internal
is_timespan_value <- function(v) {
  (isS4(v) || inherits(v, "difftime")) &&
    any(vapply(c("Period", "Duration", "Interval", "difftime"),
               function(cl) inherits(v, cl), logical(1)))
}

# The literal half of F48's rule, run by ir_infer_type() on every literal.
# @keywords internal
ir_check_timespan_lit <- function(value) {
  if (is_timespan_value(value)) {
    stop_type_needs_cpu("a ", class(value)[1], " value outside Date/POSIXct arithmetic: not on the GPU.")
  }
  invisible()
}

# F48: the typed allowlist. For each reducer/window op (and `!`), the GPU types of its
# first (value) argument that give dplyr's result natively; any other
# STRING/BOOL8/INT32/INT64/FLOAT64 argument goes to the CPU, where dplyr
# gives its result, warning or error (a raw cuDF error never reaches the
# user). A positive list: an op not named here is not judged. DICTIONARY32
# is ir_factor_rule()'s and the timestamps are ir_check_ts_operands()'s, so
# neither is judged here either. Comparisons and `%in%` are
# ir_check_type_operands()'s own rules, except that one with a DICTIONARY32
# operand is ir_factor_rule()'s too (F50). The math functions and arithmetic
# operators are not listed (BOOL8/INT32/FLOAT64 stay native) but a STRING
# operand of one goes to the CPU (ir_string_math_ops, #115).
# - the numeric reducers/windows take no STRING (dplyr coerces, warns or
#   errors);
# - median() of an INT32/BOOL8 is an integer or a double depending on each
#   group's count, which a lazy plan can't type: CPU;
# - cummax()/cummin() of a BOOL8 are integers in R (the GPU keeps BOOL8): CPU;
# - cumall()/cumany()/any()/all() natively take a logical only;
# - min()/max() of a STRING follow the session collation (ir_type_gate()).
# @keywords internal
ir_native_arg_types <- local({
  # (no INT64: integer64 reducers/windows run through bit64 on the CPU, F96)
  num <- c("BOOL8", "INT32", "FLOAT64")
  c(
    stats::setNames(rep(list(num), 14L),
             c("mean", "sd", "var", "sum", "quantile", "cumsum", "cumprod",
               "cummean", "roll_mean", "roll_sum", "roll_sd", "roll_median",
               "roll_min", "roll_max")),
    list(
      median = "FLOAT64",
      cummax = c("INT32", "FLOAT64"),
      cummin = c("INT32", "FLOAT64"),
      any = "BOOL8", all = "BOOL8", cumall = "BOOL8", cumany = "BOOL8",
      min = num, max = num,
      # `!` of a STRING is base R's "invalid argument type" error (#29)
      "!" = num,
      # a STRING gets dplyr's "non-numeric argument" error from the CPU
      round = num
    )
  )
})

# The ops ir_check_type_operands() judges: those of ir_native_arg_types, and the
# comparisons, `%in%`, native math functions and arithmetic operators
# (ir_string_math_ops: base R's "non-numeric argument" error, #115) when an
# argument is a STRING.
ir_native_arg_op_names <- names(ir_native_arg_types)
ir_string_math_ops <- c("sqrt", "log", "exp", "abs", "floor", "ceil", "sin", "cos", "tan",
                        "+", "-", "*", "/", "^", "%%", "%/%")
ir_string_checked_ops <- c("==", "!=", "<", "<=", ">", ">=", "%in%", ir_string_math_ops)

# Ops whose STRING argument is native only under a byte-order collation: the
# one place the collation rule lives (ir_type_gate()). The comparisons are
# not in ir_native_arg_types (ir_check_type_operands() judges them), but
# share this rule.
ir_collated_ops <- c("min", "max", "<", "<=", ">", ">=")

ir_gated_types <- c("STRING", "BOOL8", "INT32", "INT64", "FLOAT64")

# TRUE iff `op` may run on the GPU with a value argument of GPU type `type`.
# `c_order` marks a comparison dplyr makes with vctrs (between()), which is
# byte order whatever the session collation.
# @keywords internal
ir_type_gate <- function(op, type, c_order = FALSE) {
  type <- unname(type)
  if (identical(type, "STRING") && match(op, ir_collated_ops, 0L) > 0L) {
    return(c_order || session_collation_is_c())
  }
  allowed <- ir_native_arg_types[[op]]
  if (is.null(allowed) || match(type, ir_gated_types, 0L) == 0L) {
    return(TRUE)
  }
  match(type, allowed, 0L) > 0L
}

# F48: the typed-allowlist rule of ir_infer_type(), run on every call node
# `ir` with its argument types (bare NAs already resolved to a sibling's
# type). Signals `cuplyr_type_needs_cpu` for: an op in ir_native_arg_types
# whose first argument type isn't listed; a comparison or `%in%` mixing a
# STRING with a number/logical (dplyr compares as character); an ordering
# comparison with a STRING operand outside a byte-order collation (except
# between()'s, flagged `meta$c_order`); a math function or arithmetic operator
# with a STRING operand (base R's "non-numeric argument" error, #115).
# @keywords internal
ir_check_type_operands <- function(ir, arg_types) {
  op <- ir$op
  types <- unname(arg_types)
  if (op %in% names(ir_native_arg_types)) {
    if (length(types) >= 1L && !ir_type_gate(op, types[1])) {
      stop_type_needs_cpu(op, "() of a ", types[1], ": not on the GPU.")
    }
    return(invisible())
  }
  # #115/#194: a math function or arithmetic operator of a STRING (column,
  # literal or computed) is base R's "non-numeric argument" error, which
  # dplyr wraps: the CPU gives it. A factor operand is ir_factor_rule()'s.
  if (match(op, ir_string_math_ops, 0L) > 0L) {
    if ("STRING" %in% types && !"DICTIONARY32" %in% types) {
      stop_type_needs_cpu(
        if (grepl("^[a-z]", op)) paste0(if (op == "ceil") "ceiling" else op, "()") else paste0("`", op, "`"),
        " of a STRING: not on the GPU."
      )
    }
    return(invisible())
  }
  is_cmp <- op %in% c("==", "!=", "<", "<=", ">", ">=")
  if (!is_cmp && !identical(op, "%in%")) {
    return(invisible())
  }
  # F50: a factor operand is ir_factor_rule()'s, not judged by the STRING
  # rules below. A label comparison was rewritten to INT32 codes by
  # ir_parse_factor_cmp() and never gets here; whatever is left is routed by
  # F18's rule whatever the session collation.
  if ("DICTIONARY32" %in% types) {
    return(invisible())
  }
  if (!"STRING" %in% types) {
    return(invisible())
  }
  if (any(types %in% c("BOOL8", "INT32", "INT64", "FLOAT64"))) {
    stop_type_needs_cpu("`", op, "` of a STRING and a number: not on the GPU.")
  }
  if (is_cmp && !ir_type_gate(op, "STRING", isTRUE(ir$meta$c_order))) {
    stop_type_needs_cpu("`", op, "` of strings under a non-C collation: not on the GPU.")
  }
  invisible()
}

# Small type-fn builders shared by several registry entries below.
type_arith_op <- function(op) {
  force(op)
  function(arg_types) {
    type <- ir_numeric_arith_type(arg_types)
    if (is.null(type)) infer_mutate_output_type(op, arg_types, NULL) else type
  }
}
# infer_mutate_output_type()'s rule 5 (`+ - * %% %/%`, no scalar) for operands
# that are all BOOL8/INT32/INT64/FLOAT64, the types no earlier rule rejects:
# FLOAT64 if any is, else INT64 if any is, else INT32. NULL for any other mix.
ir_plain_numeric_types <- c("BOOL8", "INT32", "INT64", "FLOAT64")
ir_numeric_arith_type <- function(arg_types) {
  if (anyNA(match(arg_types, ir_plain_numeric_types))) {
    return(NULL)
  }
  if (match("FLOAT64", arg_types, 0L) > 0L) "FLOAT64" else if (match("INT64", arg_types, 0L) > 0L) "INT64" else "INT32"
}
type_bool8 <- function(arg_types) "BOOL8"
type_float64 <- function(arg_types) "FLOAT64"
type_int32 <- function(arg_types) "INT32"
type_arg1 <- function(arg_types) arg_types[1]
# F41: mean()/median() of a Date/POSIXct is that timestamp type (computed on
# the integer rep, converted back); every other input gives a double.
type_mean_median <- function(arg_types) ts_mean_type(arg_types[1])
ts_mean_type <- function(input_type) {
  input_type <- unname(input_type)
  if (length(input_type) == 1L && input_type %in% c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS")) {
    return(input_type)
  }
  "FLOAT64"
}

# The 5 cuDF timestamp granularities (Phase 11 L3) -- shared by
# `ir_check_type_operands()`, `resolve_common_col_type()`
# (R/bind.R), and the `as.Date`/`as.POSIXct` registry entries below.
cuplyr_timestamp_types <- c("TIMESTAMP_DAYS", "TIMESTAMP_SECONDS",
                            "TIMESTAMP_MILLISECONDS", "TIMESTAMP_MICROSECONDS",
                            "TIMESTAMP_NANOSECONDS")

# mutate()'s window sum(): like dplyr, the sum of an integer or logical is an
# integer (F42). The GPU total is INT64; an overflow is flagged by gpu_window()
# and handled by the caller (mutate() reruns the call on the CPU; a lazy table
# only plans a BOOL8 sum, which raises `cuplyr_error_sum_overflow`: an INT32 sum
# runs at the verb, F80). Everything else stays double.
type_window_int_sum <- function(arg_types) {
  if (arg_types[1] %in% c("INT32", "BOOL8")) "INT32" else "FLOAT64"
}

# abs() preserves its argument's type -- EXCEPT a logical (BOOL8) argument,
# which R promotes to integer (`typeof(abs(TRUE))` is "integer", not
# "logical"; base R's abs() coerces via as.integer()/as.double() before
# taking the absolute value, it never returns a logical). Verified against
# the dplyr oracle (T6 finding; phase1_expression_engine.md section 1.3's
# "abs, round | argument type" table entry was correct for abs() only on
# the non-logical case).
type_abs <- function(arg_types) {
  if (identical(arg_types[1], "BOOL8")) "INT32" else arg_types[1]
}

# Unary `-x` preserves the argument's type (section 1.3); binary `x - y`
# defers to infer_mutate_output_type() like the other D5-governed ops
# (+, *, %%, %/%). Both share the single registry key "-" (arity = NA)
# since R's parser also uses the same call head for both arities.
type_minus <- function(arg_types) {
  if (length(arg_types) == 1) {
    return(arg_types[1])
  }
  type <- ir_numeric_arith_type(arg_types)
  if (is.null(type)) infer_mutate_output_type("-", arg_types, NULL) else type
}

# -----------------------------------------------------------------------------
# Phase 4: value-position type unification (if_else/case_when/coalesce) and
# the shared bare-NA-adoption helper they (and na_if) all need.
#
# Verified empirically against dplyr 1.2.1 (see the Phase 4 task's trap
# list): `if_else()`/`case_when()`/`coalesce()` unify their "value position"
# arguments (if_else's yes/no/missing; case_when's val_i's + default;
# coalesce's whole arg list) via a vctrs-style common type, NOT the strict
# "must be identical type" rule -- e.g. `if_else(cond, 1L, 2.5)` succeeds as
# a double (dplyr's vctrs::vec_ptype2() freely promotes across
# integer/double/logical), it only errors on a genuinely incompatible mix
# like character vs double. This mirrors -- but is not literally the same
# function as -- infer_mutate_output_type()'s D5 arithmetic promotion
# (BOOL8 < INT32 < INT64 < FLOAT64); STRING here can only unify with STRING
# (no numeric<->STRING promotion path exists either way).
# -----------------------------------------------------------------------------

ir_value_type_rank <- c(BOOL8 = 1L, INT32 = 2L, INT64 = 3L, FLOAT64 = 4L)

#' Signal a type error caused by a factor operand
#'
#' The GPU types a factor as DICTIONARY32 and can't combine it with anything
#' else, but dplyr can (vctrs makes `factor` + `character` a character), so a
#' type check that fails because of a DICTIONARY32 operand is not a user
#' error. It signals this class instead of a plain error; [ir_parse_quo()]
#' turns it into `NULL` (CPU fallback). Outside a parse the message is the
#' same one the plain error had.
#'
#' @param ... Message pieces, pasted together
#' @keywords internal
stop_factor_needs_cpu <- function(...) {
  stop(structure(
    class = c("cuplyr_factor_needs_cpu", "error", "condition"),
    list(message = paste0(...), call = NULL)
  ))
}

#' Signal a type error dplyr resolves for a timestamp operand
#'
#' The timestamp sibling of [stop_factor_needs_cpu()]: `t + 3600` (a POSIXct in
#' `t`'s zone) and a Date mixed with a POSIXct in `if_else()`/`case_when()`/
#' `coalesce()` are valid R that the GPU engine can't compute. It is a
#' subclass, so [ir_parse_quo()]'s handler turns it into `NULL` as well, but
#' only this class is raised from the type check [ir_parse_quo()] runs: a
#' factor expression has to come back as IR for [ir_factor_rule()].
#'
#' @param ... Message pieces, pasted together
#' @keywords internal
stop_timestamp_needs_cpu <- function(...) {
  stop(structure(
    class = c("cuplyr_timestamp_needs_cpu", "cuplyr_factor_needs_cpu", "error", "condition"),
    list(message = paste0(...), call = NULL)
  ))
}

#' Signal a type combination the GPU does not compute like dplyr
#'
#' Same shape as [stop_timestamp_needs_cpu()] (a subclass of
#' `cuplyr_factor_needs_cpu`, so [ir_parse_quo()] turns it into `NULL`): a
#' STRING/BOOL8/INT32 argument of a reducer, window or comparison that
#' `ir_native_arg_types` does not list, a STRING operand of a math function or
#' arithmetic operator (#115), or a Period/Duration value, goes to the
#' CPU, where dplyr gives its result, warning or error. `ir_unify_types()`,
#' `type_if_else()` and `type_case_when()` raise it too (#140): values vctrs
#' can't combine, or a `case_when()` condition that isn't logical, go to the
#' CPU so dplyr/vctrs raise their own error.
#'
#' @param ... Message pieces, pasted together
#' @keywords internal
stop_type_needs_cpu <- function(...) {
  stop(structure(
    class = c("cuplyr_type_needs_cpu", "cuplyr_factor_needs_cpu", "error", "condition"),
    list(message = paste0(...), call = NULL)
  ))
}

# @param types Character vector of GPU types for every "value position" arg
#   of an if_else()/case_when()/coalesce() call (already resolved -- no
#   remaining bare/isolated NA placeholders, see ir_resolve_value_nas())
# @param op_name Verb name, for the error message
# @return The unified GPU type
# @keywords internal
ir_unify_types <- function(types, op_name) {
  uniq <- unique(types)
  if (length(uniq) == 0) {
    return("BOOL8")  # typeof(NA) in R, when every value position was an isolated NA
  }
  if (length(uniq) == 1) {
    return(uniq)
  }

  # A factor among the values: dplyr may well combine it, the GPU can't. The
  # same for a Date next to a POSIXct (F32): vctrs unifies them to a POSIXct
  # by casting the Date to local midnight. Any other timestamp mix goes to the
  # CPU too (F37), so the user gets vctrs' own error ("Can't combine <date>
  # and <double>") rather than ours.
  fail <- if ("DICTIONARY32" %in% uniq) {
    stop_factor_needs_cpu
  } else if (any(uniq %in% cuplyr_timestamp_types)) {
    stop_timestamp_needs_cpu
  } else {
    # vctrs can't combine these (or the GPU has no rank for them): the CPU
    # route lets dplyr/vctrs raise their own error (class, message, call)
    stop_type_needs_cpu
  }

  if ("STRING" %in% uniq) {
    fail(op_name, "(): can't combine ",
         paste(paste0("<", uniq, ">"), collapse = " and "),
         " -- STRING values can't be combined with a non-STRING value.")
  }

  ranks <- ir_value_type_rank[uniq]
  if (anyNA(ranks)) {
    fail(op_name, "(): can't unify types ", paste(uniq, collapse = ", "))
  }

  names(ranks)[which.max(ranks)]
}

# A condition that is not logical is dplyr's error ("`condition` must be a
# logical vector"), raised on the CPU route. Every internal if_else() desugar
# builds a BOOL8 condition.
type_if_else <- function(arg_types) {
  if (arg_types[[1L]] != "BOOL8") {
    stop_type_needs_cpu("an `if_else()` condition of type ", arg_types[[1L]], " (dplyr requires a logical one)")
  }
  ir_unify_types(arg_types[-1], "if_else")  # drop cond's own (BOOL8) type
}

type_case_when <- function(arg_types) {
  n <- length(arg_types)
  value_idx <- c(seq(2L, n - 1L, by = 2L), n)  # val_1, val_2, ..., default
  cond_types <- arg_types[seq(1L, n - 1L, by = 2L)]
  if (any(cond_types != "BOOL8")) {
    stop_type_needs_cpu("a `case_when()` condition of type ", cond_types[cond_types != "BOOL8"][[1L]],
                        " (dplyr requires a logical one)")
  }
  ir_unify_types(arg_types[value_idx], "case_when")
}

type_coalesce <- function(arg_types) {
  ir_unify_types(arg_types, "coalesce")
}

# na_if()'s output keeps `x`'s own type exactly (verified empirically: e.g.
# `na_if(1:3, 2)` -- an integer `x` against a double literal `y` -- stays
# integer; `y` is just compared against, never promoted into the result).
type_na_if <- function(arg_types) {
  ir_check_cast_to_x(arg_types, "na_if")
  arg_types[1]
}

#' Resolve a bare untyped `NA` literal's type from a sibling value-position arg
#'
#' `if_else()`/`case_when()`/`coalesce()`/`na_if()` each have several "value
#' position" argument slots that must share a common output type (if_else's
#' yes/no/missing; case_when's val_i's + default; coalesce's whole arg list;
#' na_if's x/y). A bare, untyped `NA` in one of those slots (e.g. `if_else(
#' cond, x, NA)`) must adopt a *sibling* value-position arg's type -- exactly
#' like arithmetic's `1L + NA` being integer, generalized from 2 args to N.
#'
#' This is done here, at PARSE time (mutating each isolated node's own
#' `type` field directly, in place), rather than relying on
#' [ir_infer_type()]'s own generic isolated-NA substitution (which already
#' exists for arithmetic's 2-arg case): that generic mechanism picks the
#' FIRST non-isolated arg among a call node's ENTIRE `args` list, which for
#' `if_else` would incorrectly be `cond` (always the first arg, always
#' non-isolated, and NOT a value-position arg) rather than a true sibling
#' value. Calling this here on ONLY the value-position args (never `cond`)
#' avoids that pitfall entirely, and once it runs, the isolated node's
#' `type` field is no longer `NULL` -- so `ir_infer_type()`'s later generic
#' walk of the finished node is a no-op for these args, as intended.
#'
#' A typed `NA` (e.g. `NA_character_`, `NA_integer_`) is untouched: it
#' already carries its own `type` and is not "isolated" by this function's
#' definition (matching dplyr: `na_if(numeric_x, NA_character_)` still
#' errors, only a bare untyped `NA` adopts a sibling's type).
#'
#' @param nodes A list of IR nodes -- the "value position" args only (e.g.
#'   if_else()'s yes/no/missing, never its cond)
#' @param schema List with `names`/`types`
#' @return `nodes`, with every isolated bare-NA node's `type` field filled
#'   in from the first non-isolated sibling's inferred type (returned
#'   unchanged if none of `nodes` is isolated; when all of them are, each is
#'   typed BOOL8, vctrs' type for an all-NA vector, #215)
#' @keywords internal
ir_resolve_value_nas <- function(nodes, schema) {
  is_isolated_na <- vapply(nodes, function(n) {
    identical(n$kind, "lit") && isTRUE(n$na) && is.null(n$type)
  }, logical(1))

  if (!any(is_isolated_na)) {
    return(nodes)
  }
  if (all(is_isolated_na)) {
    # vctrs: an unspecified (all-NA) common type is logical (#215), so
    # `if_else(l, NA, NA)` is a logical column a filter() accepts
    for (i in seq_along(nodes)) {
      nodes[[i]]$type <- "BOOL8"
    }
    return(nodes)
  }

  fallback_type <- ir_infer_type(nodes[[which(!is_isolated_na)[1]]], schema)

  for (i in which(is_isolated_na)) {
    nodes[[i]]$type <- fallback_type
  }
  nodes
}

# -----------------------------------------------------------------------------
# Phase 5 (window functions): cummean()/cumall()/cumany()/consecutive_id()
# registry `parse` hooks -- these are ordinary registry entries (single
# positional `x`, no ambiguous named controls), so unlike lag()/lead()/
# first()/last()/nth()/ntile() above they need no dedicated top-level
# dispatch: the registry's own generic per-arg loop in ir_parse_expr()
# already parses their one argument correctly before calling `entry$parse`.
#
# Each fully desugars into plain IR containing nested window-class calls
# (cumsum/cummin/cummax/row_number/sum/n) -- see R/window.R's
# ir_extract_windows()/plan_window_stages() for how those get decomposed
# into actual `..win*..` temp columns later; nothing here needs to know
# about that. Every formula below was verified empirically against dplyr
# 1.2.1 (not re-derived from the design doc's table alone) via a battery of
# hand-checked cases including NA-adjacency runs and ties; see the W1 task
# notes for the exact cases run.
# -----------------------------------------------------------------------------

#' Desugar `cummean(x)` into `cumsum(x) / row_number()`
#'
#' Verified against dplyr 1.2.1: `cummean(c(1,2,NA,4))` is `1, 1.5, NA, NA`
#' -- i.e. cummean inherits cumsum()'s own (sticky) NA propagation for
#' free, simply by dividing by row_number() (which is
#' never NA), with no special-casing needed here.
#'
#' @keywords internal
ir_parse_cummean <- function(args, schema) {
  x <- args[[1]]
  # F48: the `x + 0` below would turn a STRING into an arithmetic error; the
  # allowlist sends it to the CPU (dplyr coerces to numeric) while the op
  # still has its own name.
  x_type <- unname(ir_infer_type(x, schema))
  if (!ir_type_gate("cummean", x_type)) {
    stop_type_needs_cpu("cummean() of a ", x_type, ": not on the GPU.")
  }
  # F123: a one-value-per-group argument is its own running mean.
  if (ir_is_group_scalar(x)) {
    return(if (identical(x_type, "FLOAT64")) x else ir_call("cast_float64", list(x)))
  }
  # dplyr accumulates in double: an integer/logical argument must not go
  # through the (overflow-checked) integer cumsum (F42).
  if (!identical(x_type, "FLOAT64")) {
    x <- ir_call("+", list(x, ir_lit_from_r(0)))
  }
  ir_call("/", list(ir_call("cumsum", list(x)), ir_call("row_number", list())))
}

#' Desugar `cumall(x)`/`cumany(x)` into a tri-state `cummin`/`cummax` encoding
#'
#' Verified against dplyr 1.2.1: `cumall(c(T,T,NA,T,F,T))` is `T,T,NA,NA,
#' F,F`; `cumany(c(F,NA,T,F))` is `F,NA,T,T` -- both are exactly `cummin`/
#' `cummax` (respectively) over the tri-state encoding FALSE=0, NA=1,
#' TRUE=2, then decoded back to BOOL8.
#'
#' `if_else()`'s bare-NA value-position adoption (`ir_resolve_value_nas()`)
#' is applied explicitly to the decode step's `yes`/`no` pair here, exactly
#' as if_else()'s own registry `parse` hook would -- this desugar builds
#' `ir_call("if_else", ...)` nodes directly rather than routing back through
#' `ir_parse_expr()`, so that adoption has to be done by hand.
#'
#' @param scan_op `"cummin"` (cumall) or `"cummax"` (cumany)
#' @keywords internal
ir_parse_cumall_cumany <- function(args, schema, scan_op) {
  x <- args[[1]]
  # The tri-state encoding below only takes a logical x; dplyr accepts any
  # type (F48), so the typed allowlist is checked here, where the op still
  # has its own name.
  x_type <- tryCatch(unname(ir_infer_type(x, schema)), error = function(e) NA_character_)
  if (!is.na(x_type) && !ir_type_gate(if (scan_op == "cummin") "cumall" else "cumany", x_type)) {
    stop_type_needs_cpu(if (scan_op == "cummin") "cumall" else "cumany",
                        "() of a ", x_type, ": not on the GPU.")
  }
  if (ir_is_group_scalar(x)) {
    return(x)  # F123: a running all/any of one value is that value
  }
  encoded <- ir_call("if_else", list(
    ir_call("is.na", list(x)),
    ir_lit_from_r(1L),
    ir_call("if_else", list(x, ir_lit_from_r(2L), ir_lit_from_r(0L)))
  ))
  s <- ir_call(scan_op, list(encoded))
  decode_values <- ir_resolve_value_nas(
    list(ir_lit(value = NULL, type = NULL, na = TRUE), ir_call("==", list(s, ir_lit_from_r(2L)))),
    schema
  )
  ir_call("if_else", c(list(ir_call("==", list(s, ir_lit_from_r(1L)))), decode_values))
}

#' Desugar single-column `consecutive_id(x)` into a two-stage `lag`/
#' `row_number`/`cumsum` formula
#'
#' Multi-column `consecutive_id(a, b, ...)` is not supported
#' (returns `NULL`, i.e. falls back) -- this is enforced for free by the
#' registry entry's `arity = 1L` (a 2+-arg call fails the generic arity
#' check in `ir_parse_expr()` before `parse` is ever invoked), so this
#' function itself only ever sees exactly one argument.
#'
#' Verified against dplyr 1.2.1, INCLUDING NA-adjacency (the tricky part:
#' two consecutive `NA`s are treated as "the same value", i.e. NOT a new
#' group, which the `is.na(x) & is.na(lx)` disjunct captures):
#' `consecutive_id(c(1,NA,NA,2))` is `1,2,2,3`; `consecutive_id(c(NA,NA,1,
#' 1,NA))` is `1,1,2,2,3`; `consecutive_id(c(1,2,2,NA,NA,2))` is
#' `1,2,2,3,3,4`.
#'
#' Builds `cumsum(if_else(rn==1L, 1L, if_else(same_as_prev, 0L, 1L)))`
#' where `rn = row_number()` and `same_as_prev = coalesce(x == lag(x),
#' FALSE) | (is.na(x) & is.na(lag(x)))`; for a double `x` the "both missing"
#' clause is split into "both NaN" and "both NA but not NaN" (vctrs keeps NaN
#' and NA apart). `lag(x)`/`row_number()` are
#' themselves window calls nested inside `cumsum()`'s argument -- exactly
#' the "nested window calls needing 2 decomposition passes" shape `R/
#' window.R`'s `ir_extract_windows()`/`plan_window_stages()` handles
#' generically (see test-window-plan.R), so this desugar doesn't need to
#' know anything about staging itself.
#'
#' @keywords internal
ir_parse_consecutive_id <- function(args, schema) {
  x <- args[[1]]
  if (ir_is_group_scalar(x)) {
    return(ir_tied_const(x, ir_lit_from_r(1L)))  # F123: one value is one run
  }
  lx <- ir_call("lag", list(x), meta = list(n = 1L, default = NULL))
  rn <- ir_call("row_number", list())

  equal_prev <- ir_call("coalesce", list(ir_call("==", list(x, lx)), ir_lit_from_r(FALSE)))
  x_type <- tryCatch(unname(ir_infer_type(x, schema)), error = function(e) NA_character_)
  same_as_prev <- if (identical(x_type, "FLOAT64")) {
    # F55: is.na() is TRUE for NaN, but vctrs' run identification keeps NaN and
    # NA apart: two NaN are one run, two NA are one run, a NaN next to an NA
    # starts a new one. So "both missing" is split into "both NaN" and "both
    # NA (not NaN)".
    is_nan_x <- ir_call("is.nan", list(x))
    is_nan_lx <- ir_call("is.nan", list(lx))
    both_na <- ir_call("&", list(
      ir_call("&", list(ir_call("is.na", list(x)), ir_call("!", list(is_nan_x)))),
      ir_call("&", list(ir_call("is.na", list(lx)), ir_call("!", list(is_nan_lx))))
    ))
    ir_call("|", list(
      ir_call("|", list(equal_prev, ir_call("&", list(is_nan_x, is_nan_lx)))),
      both_na
    ))
  } else {
    ir_call("|", list(
      equal_prev,
      ir_call("&", list(ir_call("is.na", list(x)), ir_call("is.na", list(lx))))
    ))
  }

  increment <- ir_call("if_else", list(
    ir_call("==", list(rn, ir_lit_from_r(1L))),
    ir_lit_from_r(1L),
    ir_call("if_else", list(same_as_prev, ir_lit_from_r(0L), ir_lit_from_r(1L)))
  ))

  ir_call("cumsum", list(increment))
}

# -----------------------------------------------------------------------------
# Phase 11 L5 (scratchpad/phase11_design.md): base-R string functions.
# STRING is never `ast_expressible()` (src/expr_eval.hpp), so every one of
# these always materializes as its own `apply_handler()` column -- there is
# no AST-native string op, unlike arithmetic/comparison/logic.
#
# Every dedicated dispatch function below follows the lag()/lead()/ntile()
# precedent (module comment above ir_parse_shift_call()): `rlang::call_match()`
# against a prototype mirroring the REAL base-R signature, so named/
# positional/reordered calls are matched exactly like real R would, then any
# OPTIONAL argument this wave doesn't implement being present AT ALL (even at
# its own default value) makes the whole dot return `NULL` (fall back to L1's
# CPU path) -- the same "narrow scope, cut liberally" convention every prior
# phase in this file established (see ir_parse_first_last_nth()'s docs for
# the canonical statement of this rule).
#
# `pattern`/`start`/`stop`/`which`/`sep`/etc. arguments are all evaluated as
# R-side CONSTANTS via [ir_eval_constant()] (an empty data mask) -- exactly the
# `lag()`'s `n=`/`default=` precedent -- never as column expressions; a
# column-valued position/pattern (an argument that reads a column) falls back.
# -----------------------------------------------------------------------------

# TRUE iff `ir_node`'s inferred GPU type is STRING. Shared guard for every
# L5 entry/dispatch function below (toupper()/tolower()'s own `parse` hooks,
# and every dedicated dispatch function's own `x` check) -- mirrors
# na_if()'s/case_match()'s own `unname()` landmine (a schema column's
# inferred type comes back NAMED; identical() treats a `names` attribute as
# significant).
# @keywords internal
ir_is_string_type <- function(ir_node, schema) {
  identical(unname(ir_infer_type(ir_node, schema)), "STRING")
}

#' Parse `nchar(x, type = "chars", allowNA = FALSE, keepNA = NA)`
#'
#' Only the default `type = "chars"` shape is implemented -- `allowNA=`/
#' `keepNA=` present at all, or an explicit `type=` other than `"chars"`,
#' falls back: cuDF's `count_characters()` (`strings/attributes.hpp`) counts
#' Unicode code points, matching R's own `nchar(type = "chars")` (the
#' default) exactly, but has no byte-count (`type = "bytes"`) or
#' display-width (`type = "width"`) equivalent. `x` must be a genuine
#' STRING-typed expression.
#' @keywords internal
ir_parse_nchar <- function(expr, env, schema) {
  proto <- function(x, type = "chars", allowNA = FALSE, keepNA = NA) NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]

  if (ir_arg_supplied(present_args, "allowNA") || ir_arg_supplied(present_args, "keepNA")) {
    return(NULL)
  }
  if (ir_arg_supplied(present_args, "type")) {
    type_eval <- ir_eval_constant(present_args$type, env, schema)
    if (!type_eval$ok || !identical(type_eval$value, "chars")) {
      return(NULL)  # type = "bytes"/"width": not implemented this wave
    }
  }
  if (is.null(present_args$x)) {
    return(NULL)
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir) || !ir_is_string_type(x_ir, schema)) {
    return(NULL)
  }

  ir_call("nchar", list(x_ir))
}

#' Parse `substr(x, start, stop)`
#'
#' `start`/`stop` must be constant (non-column) whole numbers -- resolved
#' via [ir_eval_constant()] (an empty data mask), exactly like `lag()`'s `n=`.
#' Converts R's inclusive 1-based `[start, stop]` into cuDF
#' `slice_strings()`'s (`strings/slice.hpp`) exclusive 0-based `[start,
#' stop)`, replicating R's own clamping (verified empirically against real
#' `substr()`): a `start` below 1 clamps UP to 1 *before* the 0-based
#' conversion (`substr("hello", -2, 3)` is `"hel"`, identical to
#' `substr("hello", 1, 3)`), and a `stop` below the already-clamped 0-based
#' start clamps up to it, producing an empty string (`substr("hello", 5,
#' 2)` is `""`) rather than ever handing `slice_strings()` a negative
#' scalar. A non-numeric/`NA` `start`/`stop`, a non-constant `start`/`stop`,
#' or a non-STRING `x`, falls back.
#' @keywords internal
ir_parse_substr <- function(expr, env, schema) {
  proto <- function(x, start, stop) NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]
  if (is.null(present_args$x) || is.null(present_args$start) || is.null(present_args$stop)) {
    return(NULL)
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir) || !ir_is_string_type(x_ir, schema)) {
    return(NULL)
  }

  start_eval <- ir_eval_constant(present_args$start, env, schema)
  stop_eval <- ir_eval_constant(present_args$stop, env, schema)
  if (!start_eval$ok || !stop_eval$ok) {
    return(NULL)
  }
  start_val <- start_eval$value
  stop_val <- stop_eval$value
  if (!is.numeric(start_val) || length(start_val) != 1 || is.na(start_val) ||
      !is.numeric(stop_val) || length(stop_val) != 1 || is.na(stop_val)) {
    return(NULL)
  }

  start_r <- max(as.integer(start_val), 1L)
  start0 <- start_r - 1L
  stop0 <- max(as.integer(stop_val), start0)

  ir_call("substr", list(x_ir, ir_lit_from_r(start0), ir_lit_from_r(stop0)))
}

#' Parse `trimws(x, which = "both", whitespace = "[ \\t\\r\\n]")`
#'
#' Only the default `whitespace=` (space/tab/CR/LF -- cuDF `strip()`'s
#' (`strings/strip.hpp`) own "empty `to_strip` means strip whitespace"
#' behavior) is implemented -- an explicit `whitespace=` argument at all
#' falls back. `which=` maps to `cudf::strings::side_type`
#' (`"both"`/`"left"`/`"right"`), matched via `pmatch()` against the 3 full
#' names (real `trimws()` uses `match.arg()` internally, which also accepts
#' an unambiguous partial match like `"l"`). `which=` must be one string, or
#' the whole `c("both", "left", "right")` (`match.arg()`'s default, "both");
#' any other vector is `match.arg()`'s error, so it falls back.
#' @keywords internal
ir_parse_trimws <- function(expr, env, schema) {
  proto <- function(x, which = "both", whitespace = "[ \t\r\n]") NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]

  if (ir_arg_supplied(present_args, "whitespace")) {
    return(NULL)
  }
  if (is.null(present_args$x)) {
    return(NULL)
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir) || !ir_is_string_type(x_ir, schema)) {
    return(NULL)
  }

  which_val <- "both"
  if (!is.null(present_args$which)) {
    which_eval <- ir_eval_constant(present_args$which, env, schema)
    choices <- c("both", "left", "right")
    if (!which_eval$ok || !is.character(which_eval$value)) {
      return(NULL)
    }
    # match.arg() takes one string, or the whole choices vector (its default,
    # "both"); any other length, or NA, is its error: dplyr's to raise
    if (!identical(which_eval$value, choices)) {
      if (length(which_eval$value) != 1L || is.na(which_eval$value)) {
        return(NULL)
      }
      matched <- pmatch(which_eval$value, choices)
      if (is.na(matched)) {
        return(NULL)
      }
      which_val <- choices[matched]
    }
  }

  ir_call("trimws", list(x_ir, ir_lit_from_r(which_val)))
}

#' Parse `paste0(..., collapse = NULL, recycle0 = FALSE)` / `paste(..., sep =
#' " ", collapse = NULL, recycle0 = FALSE)`
#'
#' `collapse=` (reduce-to-one-string) is not supported -- a non-NULL one
#' falls back. Arguments after `...` match by exact name only, so the only
#' named controls are `collapse` and `recycle0` (both functions) and `sep`
#' (`paste()` only). Every other named argument, including a `sep =` given to
#' `paste0()`, is a value pasted in argument order (`paste0("a", "b", sep =
#' "-")` is `"ab-"`); `paste0()`'s separator is always `""`. A `sep` must be a
#' constant string, and one that names a column falls back (R reads the column
#' before an environment variable of that name). `recycle0` is ignored when
#' it evaluates to `FALSE` (written or held in a variable) and otherwise
#' falls back, where R gives the result or the error. Every
#' value must resolve to a STRING-typed IR node -- ANY non-STRING value
#' (numeric, logical, ...) falls back rather than replicating R's
#' `as.character()` formatting rules (verified empirically: `paste0("x", 4)`
#' is `"x4"`, NOT `"x4.0"` -- faithfully reproducing `as.character()`'s
#' numeric-formatting edge cases for every type is explicitly out of scope).
#' The lowered `ir_call("paste_cols", ...)` node's LAST argument is always a
#' STRING literal carrying the separator (never a per-row value) --
#' `apply_handler()`'s `narep = "NA"` reproduces R's own "a genuine NA
#' argument becomes the literal two-character string `\"NA\"`" behavior
#' (verified: `paste0("a", NA, "b")` is `"aNAb"`, not `NA`). A single value
#' is padded with an empty-string literal and the `""` separator (cuDF's
#' concatenate needs two columns), which gives the value with NA as `"NA"`.
#' @keywords internal
ir_parse_paste_call <- function(expr, env, schema, fn_name) {
  is_paste0 <- identical(fn_name, "paste0")
  proto <- if (is_paste0) {
    function(..., collapse = NULL, recycle0 = FALSE) NULL
  } else {
    function(..., sep = " ", collapse = NULL, recycle0 = FALSE) NULL
  }
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]

  if (!is.null(present_args[["collapse"]])) {
    return(NULL)
  }

  arg_names <- names(present_args)
  if (is.null(arg_names)) {
    arg_names <- rep("", length(present_args))
  }

  if ("recycle0" %in% arg_names) {
    if (!isFALSE(ir_na_flag_value(present_args[["recycle0"]], env, schema))) {
      return(NULL)
    }
  }

  sep_val <- if (is_paste0) "" else " "
  controls <- c("collapse", "recycle0")
  if (!is_paste0) {
    controls <- c("sep", controls)
    if ("sep" %in% arg_names) {
      sep_eval <- ir_eval_constant(present_args[["sep"]], env, schema)
      if (!sep_eval$ok || !is.character(sep_eval$value) || length(sep_eval$value) != 1 ||
          is.na(sep_eval$value)) {
        return(NULL)
      }
      sep_val <- sep_eval$value
    }
  }

  dots_raw <- present_args[!(arg_names %in% controls)]
  if (length(dots_raw) == 0) {
    return(NULL)  # zero-dot edge case: not implemented this wave
  }

  dot_irs <- vector("list", length(dots_raw))
  for (i in seq_along(dots_raw)) {
    node <- ir_parse_expr(dots_raw[[i]], env, schema)
    if (is.null(node) || !ir_is_string_type(node, schema)) {
      return(NULL)  # non-STRING/unparseable arg: fall back (no as.character())
    }
    dot_irs[[i]] <- node
  }

  if (length(dot_irs) == 1) {
    dot_irs <- c(dot_irs, list(ir_lit_from_r("")))
    sep_val <- ""
  }

  ir_call("paste_cols", c(dot_irs, list(ir_lit_from_r(sep_val))))
}

#' Parse `grepl(pattern, x, ignore.case = FALSE, perl = FALSE, fixed =
#' FALSE, useBytes = FALSE)`
#'
#' `pattern` must be a constant (non-column) string -- resolved via
#' [ir_eval_constant()]. `ignore.case=`/`perl=`/`useBytes=` present at all
#' falls back (cuDF's `regex_flags` -- `strings/regex/flags.hpp` -- has no
#' case-insensitive flag to map `ignore.case=TRUE` onto, and PCRE
#' (`perl=TRUE`) is a materially different regex dialect from cuDF's own --
#' only simple ASCII patterns are expected to match R's regex results).
#' `fixed=TRUE` routes to a literal substring search
#' (`contains()`, `strings/find.hpp`) instead of regex (`contains_re()`,
#' `strings/contains.hpp`). A regex is read by [regex_gpu_plan()] (R's TRE
#' syntax, not cuDF's): a pattern it declines goes to the CPU with its
#' reason (`fallback_cause()`). The node's arguments are `(x, pattern, fixed,
#' run_pattern, dotall)`: the pattern as written (what `explain()` prints), a
#' BOOL8 literal carrying `fixed`, the pattern the GPU runs (the translation,
#' or the pattern itself when `fixed`) and a BOOL8 literal: compile it with
#' `regex_flags::DOTALL` (only a pattern with `.` needs it; any flag turns off
#' libcudf's literal fast path). Result is always non-NA: R's `grepl()`
#' treats a `NA` element of `x` as `FALSE` (verified empirically), enforced
#' by the C++ handler via `replace_nulls()` after the (null-propagating)
#' cuDF call.
#' @keywords internal
ir_parse_grepl <- function(expr, env, schema) {
  proto <- function(pattern, x, ignore.case = FALSE, perl = FALSE, fixed = FALSE, useBytes = FALSE) NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]

  if (ir_arg_supplied(present_args, "ignore.case") || ir_arg_supplied(present_args, "perl") ||
      ir_arg_supplied(present_args, "useBytes")) {
    return(NULL)
  }
  if (is.null(present_args$pattern) || is.null(present_args$x)) {
    return(NULL)
  }

  pattern_eval <- ir_eval_constant(present_args$pattern, env, schema)
  if (!pattern_eval$ok || !is.character(pattern_eval$value) ||
      length(pattern_eval$value) != 1 || is.na(pattern_eval$value)) {
    return(NULL)
  }

  fixed_val <- FALSE
  if (!is.null(present_args$fixed)) {
    fixed_eval <- ir_eval_constant(present_args$fixed, env, schema)
    if (!fixed_eval$ok || !is.logical(fixed_eval$value) || length(fixed_eval$value) != 1 ||
        is.na(fixed_eval$value)) {
      return(NULL)
    }
    fixed_val <- fixed_eval$value
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir) || !ir_is_string_type(x_ir, schema)) {
    return(NULL)
  }

  run_pattern <- pattern_eval$value
  dotall <- FALSE
  if (!fixed_val) {
    plan <- regex_gpu_plan(pattern_eval$value, "grepl")
    if (!plan$ok) {
      fallback_cause(plan$reason)
      return(NULL)
    }
    run_pattern <- plan$pattern
    dotall <- plan$dotall
  }

  ir_call("grepl", list(x_ir, ir_lit_from_r(pattern_eval$value), ir_lit_from_r(fixed_val),
                        ir_lit_from_r(run_pattern), ir_lit_from_r(dotall)))
}

#' Parse `sub(pattern, replacement, x, ignore.case=, perl=, fixed=,
#' useBytes=)` / `gsub(...)`
#'
#' Same restrictions as [ir_parse_grepl()], with the sub()/gsub() rules of
#' [regex_gpu_plan()] (`|`, groups, lazy quantifiers, patterns that match the
#' empty string, `\\b` in `gsub()` and back-references in the replacement
#' go to the CPU; an empty `fixed = TRUE` pattern too, where dplyr raises
#' an error). The node's arguments are `(x, pattern, replacement, fixed,
#' run_pattern, run_replacement, dotall)`: the first three as written, the
#' next two what the GPU runs, and the DOTALL flag as for [ir_parse_grepl()]. `pattern`/`replacement` must be
#' constant strings, `ignore.case=`/`perl=`/`useBytes=` present at all
#' falls back, `fixed=TRUE` routes to literal `replace()`
#' (`strings/replace.hpp`) instead of `replace_re()`
#' (`strings/replace_re.hpp`). `sub()` replaces only the first match per
#' string (`max_replace_count = 1`); `gsub()` replaces every match
#' (`std::nullopt`) -- both share one C++ handler keyed off the op name
#' (`"sub"`/`"gsub"`, both registered separately below purely so
#' `ir_infer_type()` can look them up by their own name).
#' @keywords internal
ir_parse_sub_gsub <- function(expr, env, schema, fn_name) {
  proto <- function(pattern, replacement, x, ignore.case = FALSE, perl = FALSE,
                     fixed = FALSE, useBytes = FALSE) NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]

  if (ir_arg_supplied(present_args, "ignore.case") || ir_arg_supplied(present_args, "perl") ||
      ir_arg_supplied(present_args, "useBytes")) {
    return(NULL)
  }
  if (is.null(present_args$pattern) || is.null(present_args$replacement) ||
      is.null(present_args$x)) {
    return(NULL)
  }

  pattern_eval <- ir_eval_constant(present_args$pattern, env, schema)
  if (!pattern_eval$ok || !is.character(pattern_eval$value) ||
      length(pattern_eval$value) != 1 || is.na(pattern_eval$value)) {
    return(NULL)
  }
  repl_eval <- ir_eval_constant(present_args$replacement, env, schema)
  if (!repl_eval$ok || !is.character(repl_eval$value) ||
      length(repl_eval$value) != 1 || is.na(repl_eval$value)) {
    return(NULL)
  }

  fixed_val <- FALSE
  if (!is.null(present_args$fixed)) {
    fixed_eval <- ir_eval_constant(present_args$fixed, env, schema)
    if (!fixed_eval$ok || !is.logical(fixed_eval$value) || length(fixed_eval$value) != 1 ||
        is.na(fixed_eval$value)) {
      return(NULL)
    }
    fixed_val <- fixed_eval$value
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir) || !ir_is_string_type(x_ir, schema)) {
    return(NULL)
  }

  run_pattern <- pattern_eval$value
  run_repl <- repl_eval$value
  dotall <- FALSE
  if (fixed_val) {
    if (!nzchar(run_pattern)) {
      # dplyr raises "zero-length pattern"
      fallback_cause(sprintf("`%s()` with an empty `fixed = TRUE` pattern: R raises an error.", fn_name))
      return(NULL)
    }
  } else {
    plan <- regex_gpu_plan(pattern_eval$value, fn_name, repl_eval$value)
    if (!plan$ok) {
      fallback_cause(plan$reason)
      return(NULL)
    }
    run_pattern <- plan$pattern
    run_repl <- plan$replacement
    dotall <- plan$dotall
  }

  ir_call(fn_name, list(x_ir, ir_lit_from_r(pattern_eval$value),
                        ir_lit_from_r(repl_eval$value), ir_lit_from_r(fixed_val),
                        ir_lit_from_r(run_pattern), ir_lit_from_r(run_repl),
                        ir_lit_from_r(dotall)))
}

#' Parse `startsWith(x, prefix)` / `endsWith(x, suffix)`
#'
#' `prefix`/`suffix` must be a constant (non-column, non-`NA`) string --
#' matching a per-row column-valued target (`starts_with()`/`ends_with()`'s
#' `targets` column overload, `strings/find.hpp`) is not supported. NA
#' propagation needs no special handling in the C++ handler: cuDF's
#' `starts_with()`/`ends_with()` already null-propagate exactly like R's own
#' `startsWith()`/`endsWith()` (verified empirically: `startsWith(c("abc",
#' NA), "a")` is `TRUE, NA`, not `TRUE, FALSE`) -- unlike `grepl()` above,
#' which needs an explicit NA-to-FALSE fixup.
#' @keywords internal
ir_parse_starts_ends_with <- function(expr, env, schema, fn_name) {
  proto <- if (identical(fn_name, "startsWith")) {
    function(x, prefix) NULL
  } else {
    function(x, suffix) NULL
  }
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]
  target_name <- if (identical(fn_name, "startsWith")) "prefix" else "suffix"

  if (is.null(present_args$x) || is.null(present_args[[target_name]])) {
    return(NULL)
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir) || !ir_is_string_type(x_ir, schema)) {
    return(NULL)
  }

  target_eval <- ir_eval_constant(present_args[[target_name]], env, schema)
  if (!target_eval$ok || !is.character(target_eval$value) ||
      length(target_eval$value) != 1 || is.na(target_eval$value)) {
    return(NULL)
  }

  op <- if (identical(fn_name, "startsWith")) "starts_with" else "ends_with"
  ir_call(op, list(x_ir, ir_lit_from_r(target_eval$value)))
}

# -----------------------------------------------------------------------------
# Phase 11 L6 (scratchpad/phase11_design.md): lubridate datetime accessors.
#
# MANDATORY NAMESPACE GUARD: year()/month()/day()/hour()/minute()/second()/
# quarter()/yday()/wday() are lubridate's own names -- base R has no year()
# (unlike, say, `nchar()`/`substr()` above, which really are base R). Going
# native for a call that merely happens to be spelled `year(x)` would be
# wrong if the user has their own unrelated `year <- function(x) ...` in
# scope, or if lubridate isn't installed/attached at all (in which case real
# dplyr's own CPU evaluation would raise "could not find function \"year\""
# -- cuplyr must reproduce that, not silently misinterpret the call).
# `ir_require_lubridate_fn()` resolves the call's OWN function symbol --
# `ir_parse_expr()`'s call-handling branch already derived it from `head`,
# either a bare symbol (looked up in the quosure's environment, exactly like
# any other symbol resolution in this file) or an explicit `pkg::fn`
# qualification (resolved directly via that package's namespace, bypassing
# environment lookup entirely, so `lubridate::year(x)` is honored even when
# lubridate isn't attached) -- and accepts the call ONLY if that resolves to
# the REAL, identical `lubridate::<name>` function object.
# -----------------------------------------------------------------------------

#' Resolve a call's function symbol to the actual function object it invokes
#'
#' @param head The call's own head (`expr[[1]]`, as derived by
#'   `ir_parse_expr()`'s call-handling branch) -- a bare symbol, or a
#'   `pkg::fn`/`pkg:::fn` call
#' @param env The quosure's environment (used only for a bare symbol)
#' @return The resolved function, or `NULL` if it can't be resolved (an
#'   undefined symbol, or a non-function binding)
#' @keywords internal
resolve_call_fn <- function(head, env) {
  if (is.call(head) && length(head) == 3 &&
      (identical(head[[1]], as.name("::")) || identical(head[[1]], as.name(":::")))) {
    pkg <- as.character(head[[2]])
    fn <- as.character(head[[3]])
    return(tryCatch(getExportedValue(pkg, fn), error = function(e) NULL))
  }
  if (is.symbol(head)) {
    return(tryCatch(get(as.character(head), envir = env, mode = "function", inherits = TRUE),
                     error = function(e) NULL))
  }
  NULL
}

#' The namespace guard: TRUE iff a call's function symbol
#' resolves to exactly `lubridate::<name>`
#'
#' `FALSE` (never an error) whenever lubridate isn't installed, `name` isn't
#' one of its exports, or the call's own function symbol resolves to
#' anything else (including simply not resolving at all) -- every one of
#' those cases must fall back to the CPU path, never hard-error here.
#' @keywords internal
ir_require_lubridate_fn <- function(head, env, name) {
  if (!requireNamespace("lubridate", quietly = TRUE)) {
    return(FALSE)
  }
  target <- tryCatch(getExportedValue("lubridate", name), error = function(e) NULL)
  if (is.null(target)) {
    return(FALSE)
  }
  resolved <- resolve_call_fn(head, env)
  if (is.null(resolved)) {
    return(FALSE)
  }
  identical(resolved, target)
}

# TRUE iff `ir` is POSIXct-valued in a zone that is not UTC-equivalent, i.e.
# a calendar component of it depends on the zone (DST included) and must be
# computed on the CPU (F32).
# @keywords internal
ir_needs_cpu_tz <- function(ir, schema) {
  zone <- ir_tz_of(ir, schema)
  !is.null(zone) && !tz_is_utc(zone)
}

#' Parse a lubridate accessor call, once
#' [ir_require_lubridate_fn()] has already confirmed the call really
#' invokes lubridate's own function
#'
#' Every one of these 9 functions takes `x` as its sole required argument;
#' each also has 1-4 OPTIONAL controls (`label=`/`abbr=`/`locale=`
#' (month()/wday()), `week_start=` (wday() only), `with_year=`/
#' `fiscal_start=` (quarter() only)) that are NOT supported --
#' any of them present at all (even at its own default value) falls back,
#' matched via `rlang::call_match()` against a prototype mirroring each
#' function's REAL lubridate signature (so `year(x)`/`year(x = d)` both
#' match, but e.g. `month(x, label = TRUE)` does not).
#'
#' `x` must already be one of the 5 TIMESTAMP_* granularities (a STRING or
#' numeric `x` is not attempted natively, mirroring `as.Date()`/
#' `as.POSIXct()`'s own scope).
#'
#' `wday()`'s own default depends on the GLOBAL `lubridate.week.start`
#' option (`getOption("lubridate.week.start", 7)`) -- verified empirically
#' (plain Rscript, no GPU needed): with the option at its own default (7,
#' i.e. Sunday), `lubridate::wday(d)` returns `Sun=1, Mon=2, ..., Sat=7`.
#' cuDF's `WEEKDAY` component (`datetime.hpp`) is ISO `Mon=1..Sun=7`;
#' `(w %% 7) + 1` maps cuDF's convention onto lubridate's exactly (verified
#' algebraically against the empirical ground truth: Mon `(1 %% 7) + 1 =
#' 2`; Sun `(7 %% 7) + 1 = 1`) -- implemented in the C++ handler
#' (`src/expr_eval.hpp`). If the user has changed the global option away
#' from its own default, this remap would be wrong, so `wday()` additionally
#' checks the CURRENT option value at parse time and falls back if it isn't
#' the default 7.
#'
#' `second()` is a double that keeps the fractional seconds, as lubridate's
#' (`as.POSIXlt(x)$sec`): a POSIXct goes through the internal `second_dbl` op,
#' a Date gives a double 0 (#197).
#'
#' @keywords internal
ir_parse_lubridate_accessor <- function(expr, env, schema, fn_name) {
  proto <- switch(fn_name,
    year = ,
    day = ,
    hour = ,
    minute = ,
    second = ,
    yday = function(x) NULL,
    month = function(x, label = FALSE, abbr = TRUE, locale = Sys.getlocale("LC_TIME")) NULL,
    quarter = function(x, with_year = FALSE, fiscal_start = 1) NULL,
    wday = function(x, label = FALSE, abbr = TRUE,
                     week_start = getOption("lubridate.week.start", 7),
                     locale = Sys.getlocale("LC_TIME")) NULL
  )
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]

  if (length(set_diff(names(present_args), "x")) > 0) {
    return(NULL)  # any optional control present at all: not implemented this wave
  }
  if (is.null(present_args$x)) {
    return(NULL)
  }

  if (identical(fn_name, "wday") && !identical(getOption("lubridate.week.start", 7), 7)) {
    return(NULL)  # non-default global week_start: the (w %% 7) + 1 remap wouldn't hold
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }
  x_type <- unname(ir_infer_type(x_ir, schema))
  if (!x_type %in% cuplyr_timestamp_types) {
    return(NULL)  # STRING/numeric source: not attempted natively (mirrors L3)
  }
  if (ir_needs_cpu_tz(x_ir, schema)) {
    return(NULL)  # F32: wall clock in a non-UTC zone is computed by R itself
  }

  # (#74) lubridate's year(), month(), yday() and wday() are doubles (day(),
  # quarter(), hour() and minute() integers): the GPU part is an INT32, cast
  # to the type R gives it.
  if (fn_name %in% c("year", "month", "yday", "wday")) {
    return(ir_call("cast_float64", list(ir_call(fn_name, list(x_ir)))))
  }
  # (#197) second() is a double with the fraction (`as.POSIXlt(x)$sec`): the
  # microsecond column goes through second_dbl; a Date's is a double 0.
  if (identical(fn_name, "second")) {
    if (identical(x_type, "TIMESTAMP_MICROSECONDS")) {
      return(ir_call("second_dbl", list(x_ir)))
    }
    if (identical(x_type, "TIMESTAMP_DAYS")) {
      return(ir_call("cast_float64", list(ir_call("second", list(x_ir)))))
    }
    return(NULL)  # ms/ns/s timestamps would lose the fraction: run on the CPU
  }
  ir_call(fn_name, list(x_ir))
}

#' Parse a lubridate floor_date()/ceiling_date()/round_date() call
#'
#' Native only for a UTC-equivalent POSIXct with unit second/minute/hour/day
#' and a Date with day/week (week starting Sunday, the default
#' `lubridate.week.start`), `unit` a single character literal in one of
#' timechange's spellings with no multiplier. Anything else (other zones,
#' `week_start`/`change_on_boundary` arguments, calendar units, a Date with a
#' sub-day unit, which lubridate turns into a POSIXct, unknown spellings)
#' returns `NULL` and runs on the CPU.
#'
#' @keywords internal
ir_parse_lubridate_rounding <- function(expr, env, schema, fn_name) {
  proto <- switch(fn_name,
    floor_date = function(x, unit = "seconds", week_start = getOption("lubridate.week.start", 7)) NULL,
    ceiling_date = function(x, unit = "seconds", change_on_boundary = NULL,
                            week_start = getOption("lubridate.week.start", 7)) NULL,
    round_date = function(x, unit = "second", week_start = getOption("lubridate.week.start", 7)) NULL
  )
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  present_args <- as.list(present)[-1]
  if (length(set_diff(names(present_args), c("x", "unit"))) > 0 || is.null(present_args$x)) {
    return(NULL)
  }

  unit <- if ("unit" %in% names(present_args)) present_args$unit else
    if (identical(fn_name, "round_date")) "second" else "seconds"
  if (!is.character(unit) || length(unit) != 1L || is.na(unit)) {
    return(NULL)
  }
  unit <- switch(unit,
    second = , seconds = , sec = , secs = , S = , s = "second",
    minute = , minutes = , min = , mins = , M = "minute",
    hour = , hours = , h = , H = "hour",
    day = , days = , d = , D = "day",
    week = , weeks = , w = , W = "week",
    return(NULL)
  )

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }
  x_ir <- ir_posixct_shift(x_ir, schema)
  x_type <- unname(ir_infer_type(x_ir, schema))
  if (identical(x_type, "TIMESTAMP_DAYS")) {
    if (!unit %in% c("day", "week") ||
        (identical(unit, "week") && !isTRUE(getOption("lubridate.week.start", 7) == 7))) {
      return(NULL)
    }
  } else if (identical(x_type, "TIMESTAMP_MICROSECONDS")) {
    if (identical(unit, "week") || ir_needs_cpu_tz(x_ir, schema)) {
      return(NULL)
    }
  } else {
    return(NULL)
  }

  ir_call(paste(fn_name, unit, sep = "_"), list(x_ir))
}

#' Registry of supported expression-IR operations
#'
#' See the module-level comment above for the extension contract. Each
#' entry: `list(arity, parse, type, lower)`, plus a fifth field, `window`:
#' `NULL` for an ordinary entry, or
#' `list(kind = "shift"|"rank"|"scan"|"agg"|"rolling")` for a window-class op. `window`
#' non-`NULL` and `lower` non-`NULL` are mutually exclusive -- a window-class
#' entry always has `lower = NULL` (window ops are never `ir_call` handlers
#' in `src/expr_eval.hpp`, see this file's own module comment for that
#' boundary, and are structurally prevented from reaching lowering at all
#' by [ir_bind()]'s guard). `ir_infer_type()` needs no change: a window
#' entry's `type` function is looked up and called exactly like any other
#' entry's.
#'
#' @keywords internal
ir_call_registry <- list(
  "+" = list(arity = 2L, parse = ir_parse_ts_arith("+"), type = type_arith_op("+"), lower = list(ast_op = "ADD")),
  "-" = list(arity = NA_integer_, parse = ir_parse_ts_arith("-"), type = type_minus, lower = list(ast_op = "SUB")),
  # F37: Date +/- a whole number of days; only ir_parse_ts_arith() builds them.
  "date_add_days" = list(arity = 2L, parse = NULL, type = function(arg_types) "TIMESTAMP_DAYS",
                         lower = list(handler = "date_add_days")),
  "date_sub_days" = list(arity = 2L, parse = NULL, type = function(arg_types) "TIMESTAMP_DAYS",
                         lower = list(handler = "date_sub_days")),
  # F46: a POSIXct shifted by a whole number of seconds, the literal in INT64
  # microseconds; only ir_posixct_shift() builds them.
  "ts_add_us" = list(arity = 2L, parse = NULL, type = function(arg_types) arg_types[[1]],
                     lower = list(handler = "ts_add_us")),
  "ts_sub_us" = list(arity = 2L, parse = NULL, type = function(arg_types) arg_types[[1]],
                     lower = list(handler = "ts_sub_us")),
  "*" = list(arity = 2L, parse = NULL, type = type_arith_op("*"), lower = list(ast_op = "MUL")),
  "/" = list(arity = 2L, parse = NULL, type = type_float64, lower = list(ast_op = "TRUE_DIV")),
  "^" = list(arity = 2L, parse = NULL, type = type_float64, lower = list(ast_op = "POW")),
  "%%" = list(arity = 2L, parse = NULL, type = type_arith_op("%%"), lower = list(ast_op = "PYMOD")),
  "%/%" = list(arity = 2L, parse = NULL, type = type_arith_op("%/%"), lower = list(ast_op = "FLOOR_DIV")),

  "==" = list(arity = 2L, parse = ir_parse_factor_cmp("=="), type = type_bool8, lower = list(ast_op = "EQUAL")),
  "!=" = list(arity = 2L, parse = ir_parse_factor_cmp("!="), type = type_bool8, lower = list(ast_op = "NOT_EQUAL")),
  "<"  = list(arity = 2L, parse = ir_parse_factor_cmp("<"), type = type_bool8, lower = list(ast_op = "LESS")),
  "<=" = list(arity = 2L, parse = ir_parse_factor_cmp("<="), type = type_bool8, lower = list(ast_op = "LESS_EQUAL")),
  ">"  = list(arity = 2L, parse = ir_parse_factor_cmp(">"), type = type_bool8, lower = list(ast_op = "GREATER")),
  ">=" = list(arity = 2L, parse = ir_parse_factor_cmp(">="), type = type_bool8, lower = list(ast_op = "GREATER_EQUAL")),

  "&" = list(arity = 2L, parse = NULL, type = type_bool8, lower = list(ast_op = "NULL_LOGICAL_AND")),
  "|" = list(arity = 2L, parse = NULL, type = type_bool8, lower = list(ast_op = "NULL_LOGICAL_OR")),
  "!" = list(arity = 1L, parse = NULL, type = type_bool8, lower = list(ast_op = "NOT")),
  "xor" = list(arity = 2L, parse = ir_parse_xor, type = type_bool8, lower = list(ast_op = "NOT_EQUAL")),

  "is.na" = list(arity = 1L, parse = NULL, type = type_bool8, lower = list(ast_op = "IS_NULL")),

  # F55: TRUE only for a valid NaN (NA is FALSE; a non-double column has none).
  # A STRING or factor argument is R's own error/answer: CPU.
  "is.nan" = list(arity = 1L, parse = function(args, schema) {
    x_type <- tryCatch(unname(ir_infer_type(args[[1]], schema)), error = function(e) NA_character_)
    if (is.na(x_type) || x_type %in% c("STRING", "DICTIONARY32")) {
      return(NULL)
    }
    ir_call("is.nan", args)
  }, type = type_bool8, lower = list(handler = "is.nan")),

  "between" = list(
    arity = 3L,
    parse = function(args, schema) {
      x <- args[[1]]
      lo <- args[[2]]
      hi <- args[[3]]
      # F96: vctrs casts x and both bounds to one type, and integer64 has no
      # common type with a double (an error in dplyr). The two comparisons
      # below are typed one at a time, so the pair would slip through.
      if (match("INT64", schema$types, 0L) > 0L || any(vapply(
            list(x, lo, hi), function(a) identical(.subset2(a, "type"), "INT64"), logical(1)))) {
        types <- vapply(list(x, lo, hi), function(a) {
          tryCatch(unname(ir_infer_type(a, schema)), error = function(e) NA_character_)
        }, character(1))
        if (match("INT64", types, 0L) > 0L && match("FLOAT64", types, 0L) > 0L) {
          return(NULL)
        }
      }
      # dplyr's between() compares with vctrs (byte order for strings), so the
      # comparisons skip F48's session-collation rule.
      ir_call("&", list(ir_call(">=", list(x, lo), meta = list(c_order = TRUE)),
                        ir_call("<=", list(x, hi), meta = list(c_order = TRUE))))
    },
    type = type_bool8,
    lower = NULL  # always desugared at parse time; never lowered as "between"
  ),

  "%in%" = list(arity = 2L, parse = ir_parse_factor_in, type = type_bool8, lower = list(handler = "in")),

  "sqrt" = list(arity = 1L, parse = NULL, type = type_float64, lower = list(ast_op = "SQRT")),

  "log" = list(
    arity = NA_integer_,  # log(x) or log(x, base)
    parse = function(args, schema) {
      if (length(args) == 2) {
        base_node <- args[[2]]
        if (!identical(base_node$kind, "lit") || isTRUE(base_node$na) ||
            is.null(base_node$value) || length(base_node$value) != 1) {
          return(NULL)  # non-constant base: unsupported, fall back
        }
        return(ir_call("/", list(
          ir_call("log", list(args[[1]])),
          ir_lit_from_r(log(base_node$value))
        )))
      }
      ir_call("log", args)
    },
    type = type_float64,
    lower = list(ast_op = "LOG")
  ),
  "log2" = list(
    arity = 1L,
    parse = function(args, schema) {
      ir_call("/", list(ir_call("log", args), ir_lit_from_r(log(2))))
    },
    type = type_float64,
    lower = NULL  # always desugared at parse time
  ),
  "log10" = list(
    arity = 1L,
    parse = function(args, schema) {
      ir_call("/", list(ir_call("log", args), ir_lit_from_r(log(10))))
    },
    type = type_float64,
    lower = NULL  # always desugared at parse time
  ),

  "exp" = list(arity = 1L, parse = NULL, type = type_float64, lower = list(ast_op = "EXP")),
  "abs" = list(arity = 1L, parse = ir_parse_bool8_cast("abs", "cast_int32"), type = type_abs,
               lower = list(ast_op = "ABS")),
  "floor" = list(arity = 1L, parse = NULL, type = type_float64, lower = list(ast_op = "FLOOR")),
  "ceil" = list(arity = 1L, parse = NULL, type = type_float64, lower = list(ast_op = "CEIL")),
  "sin" = list(arity = 1L, parse = NULL, type = type_float64, lower = list(ast_op = "SIN")),
  "cos" = list(arity = 1L, parse = NULL, type = type_float64, lower = list(ast_op = "COS")),
  "tan" = list(arity = 1L, parse = NULL, type = type_float64, lower = list(ast_op = "TAN")),

  # round() ALWAYS returns a double in R, regardless of the input's type
  # (`typeof(round(1L))`, `typeof(round(TRUE))`, `typeof(round(1L, 2))` are
  # all "double") -- unlike abs(), which does preserve non-BOOL8 input
  # types. Verified against the dplyr oracle (T6 finding; corrects
  # phase1_expression_engine.md section 1.3's table, which grouped round()
  # with abs() as "argument type" -- empirically wrong for round()).
  "round" = list(arity = NA_integer_, parse = ir_parse_round,
                 type = type_float64, lower = list(handler = "round")),

  # --- Phase 4: conditional & vector functions ---
  # `if_else(cond, yes, no, missing = NULL)`: 3 or 4 positional args (the
  # `arity = NA` + validating `parse` hook is the same pattern `log(x[,
  # base])` already uses above). `ir_resolve_value_nas()` fixes up a bare
  # untyped NA among yes/no/missing before the call node is built (never
  # touching `cond`, see that function's own docs for why that matters).
  "if_else" = list(
    arity = NA_integer_,
    parse = function(args, schema) {
      if (length(args) < 3 || length(args) > 4) {
        return(NULL)  # wrong arg count: not this shape, fall back
      }
      cond <- args[[1]]
      # dplyr reads a bare `NA` condition as a logical NA (NA, or `missing`, on
      # every row); typed here, the inference can't give it a value's type
      if (identical(.subset2(cond, "kind"), "lit") && ir_is_untyped_na(cond)) {
        cond$type <- "BOOL8"
      }
      # a constant that is not logical is dplyr's error whatever the values'
      # sizes (the reason type_if_else() gives a column condition)
      ctype <- .subset2(cond, "type")
      if (identical(.subset2(cond, "kind"), "lit") && !is.null(ctype) && ctype != "BOOL8") {
        fallback_cause(paste0("unsupported type: an `if_else()` condition of type ", ctype,
                              " (dplyr requires a logical one)."))
        return(NULL)
      }
      values <- ir_resolve_value_nas(args[-1], schema)
      # A condition with one value (a constant, `n()`, an aggregate, ...) is not
      # recycled to column values: dplyr errors, or gives its result on a size-1
      # input, so the CPU route runs it. With one-value values too, every size
      # is 1 and the call stays native, and so does the call of a rowwise verb
      # on an input known to have rows, whose every group is one row.
      if (ir_is_group_scalar(cond, TRUE) &&
          !all(vapply(values, ir_is_group_scalar, logical(1), post = TRUE)) &&
          !rowwise_groups_are_rows()) {
        fallback_cause("dplyr cannot recycle the values of this `if_else()` to the size of its one-value condition.")
        return(NULL)
      }
      ir_call("if_else", c(list(cond), values))
    },
    type = type_if_else,
    lower = list(handler = "if_else")
  ),

  # `case_when(...)` itself never reaches this entry's `parse`/generic
  # per-arg loop -- see `ir_parse_case_when()`, invoked directly from
  # `ir_parse_expr()`'s call-handling branch because its dots are `~`
  # formulas. This entry exists only so `ir_infer_type()` can look up
  # `type`/`lower` for the `ir_call("case_when", ...)` node
  # `ir_parse_case_when()` builds.
  "case_when" = list(
    arity = NA_integer_,
    parse = NULL,
    type = type_case_when,
    lower = list(handler = "case_when")
  ),

  # F61: `recode(x, !!!lookup)` as one hash lookup. Only ir_parse_recode()
  # builds it: args are x, the key vector literal, the value vector literal,
  # the default (a literal, or x itself) and the `.missing` literal; the result
  # has the values' type.
  "recode_lookup" = list(
    arity = 5L,
    parse = NULL,
    type = function(arg_types) arg_types[[3]],
    lower = list(handler = "recode_lookup")
  ),

  # `coalesce(...)`: variadic, at least one argument.
  "coalesce" = list(
    arity = NA_integer_,
    parse = function(args, schema) {
      if (length(args) < 1) {
        return(NULL)
      }
      values <- ir_resolve_value_nas(args, schema)
      ir_call("coalesce", values)
    },
    type = type_coalesce,
    lower = list(handler = "coalesce")
  ),

  # `na_if(x, y)`: output keeps x's own type (type_na_if); a STRING/
  # non-STRING mismatch between x and y is diagnosed here, at parse time,
  # with a message naming both sides and their types (mirroring dplyr's own
  # "Can't convert `y` <type> to match type of `x` <type>." wording) rather
  # than surfacing as a raw cudf type error later.
  "na_if" = list(
    arity = 2L,
    parse = function(args, schema) {
      resolved <- ir_resolve_value_nas(args, schema)
      x <- resolved[[1]]
      y <- resolved[[2]]
      # unname(): a `col` node's type comes back from ir_infer_type() as
      # schema$types[idx] -- a NAMED single-element subset when
      # current_schema()'s own $types vector is named (as it is for any
      # real tbl_gpu), and identical() treats a "names" attribute as
      # significant (identical(c(s = "STRING"), "STRING") is FALSE even
      # though the values are equal). Same landmine, same fix, as
      # ir_check_type_operands()'s unname() call
      # -- without it, every na_if() STRING/non-STRING
      # mismatch silently skipped this check and only surfaced as a raw
      # cudf cast error at GPU-execution time instead.
      x_type <- unname(ir_infer_type(x, schema))
      y_type <- unname(ir_infer_type(y, schema))
      if (identical(x_type, "DICTIONARY32") || identical(y_type, "DICTIONARY32")) {
        return(NULL)  # a factor needs dplyr's labels: CPU fallback (F18)
      }
      if (identical(x_type, "STRING") != identical(y_type, "STRING")) {
        stop("na_if(): can't convert `y` (", y_type, ") to match the type of ",
             "`x` (", x_type, ").", call. = FALSE)
      }
      cast_why <- ir_value_cast_cpu_reason("`y`", x_type, y, schema)
      if (!is.null(cast_why)) {
        fallback_cause(cast_why)
        return(NULL)
      }
      ir_call("na_if", list(x, y))
    },
    type = type_na_if,
    lower = list(handler = "na_if")
  ),

  # --- Phase 4 wave 2: near(), replace_when() (case_match()/recode_values()/
  # replace_values()/when_all()/when_any() all fully desugar at parse time
  # into "case_when"/"&"/"|" nodes -- see the module comment above
  # ir_parse_value_match_clauses() and never reach the registry under their
  # own op name at all) ---

  # `near(x, y, tol = .Machine$double.eps^0.5)`: verified against dplyr's
  # own source (`dplyr::near()`) -- `abs(x - y) < tol`, nothing more. Always
  # desugared at parse time (like `between`/`log2`/`log10` above), so "near"
  # never reaches lowering under its own op name.
  "near" = list(
    arity = NA_integer_,
    parse = function(args, schema) {
      if (length(args) < 2 || length(args) > 3) {
        return(NULL)  # wrong arg count: not this shape, fall back
      }
      x <- args[[1]]
      y <- args[[2]]
      tol <- if (length(args) == 3) args[[3]] else ir_lit_from_r(sqrt(.Machine$double.eps))
      ir_call("<", list(ir_call("abs", list(ir_call("-", list(x, y)))), tol))
    },
    type = type_bool8,
    lower = NULL  # always desugared at parse time; never lowered as "near"
  ),

  # `replace_when(x, ...)`/`replace_values(x, ...)`: never reach this
  # entry's `parse` -- both are built directly by their own dedicated parse
  # functions (`ir_parse_replace_when()`/`ir_parse_replace_values()`), since
  # `x` (arg 1) is a required leading positional argument the generic
  # per-arg registry loop has no special handling for. This entry exists
  # only so `ir_infer_type()`/lowering can look up `type`/`lower` for the
  # `ir_call("replace_when", ...)` node those parse functions build.
  "replace_when" = list(
    arity = NA_integer_,
    parse = NULL,
    type = type_replace_when,
    lower = list(handler = "replace_when")
  ),

  # --- Phase 5 (window functions): window-class entries ---
  # See scratchpad/phase5_window_design.md sections 1.1/4. Every entry here
  # has `lower = NULL` (window ops never reach lowering under their own op
  # name -- ir_bind()'s guard enforces this defensively) and a `window`
  # field carrying the broad C++ lowering family ("shift"/"rank"/"scan"/
  # "agg") that R/window.R's ir_extract_windows() reads (only for "rank",
  # to decide whether the value column doubles as the frame's order
  # column) -- the family itself has no other R-side effect this wave;
  # W2/W4 are where each family actually gets lowered.
  #
  # lag()/lead(): parsed by ir_parse_shift_call() (dedicated dispatch,
  # never via this entry's own `parse`/generic loop -- see that function's
  # docs for why named args force this). `type = type_arg1`: the shifted
  # value keeps x's own type (the fill default, when absent, is an invalid
  # scalar of that same type -- W2's C++ concern, not this entry's).
  "lag" = list(arity = NA_integer_, parse = NULL, type = type_arg1,
               lower = NULL, window = list(kind = "shift")),
  "lead" = list(arity = NA_integer_, parse = NULL, type = type_arg1,
                lower = NULL, window = list(kind = "shift")),

  # row_number(): 0- or 1-arg (dplyr: bare `row_number()` inside a mutate/
  # filter is sequential position; `row_number(x)` ranks by x, ties broken
  # by original position -- rank_method::FIRST). Needs its own `parse` hook
  # (arity = NA) purely to re-validate the 0-or-1 arg count, since the
  # registry's generic arity check only fires for a single fixed arity;
  # the args themselves are ordinary positional parses, so no dedicated
  # top-level dispatch is needed (unlike lag()/lead()'s named controls).
  "row_number" = list(
    arity = NA_integer_,
    parse = function(args, schema) {
      if (length(args) > 1) {
        return(NULL)
      }
      ir_call("row_number", args)
    },
    type = type_int32,
    lower = NULL,
    window = list(kind = "rank")
  ),
  "min_rank" = list(arity = 1L, parse = NULL, type = type_int32,
                     lower = NULL, window = list(kind = "rank")),
  "dense_rank" = list(arity = 1L, parse = NULL, type = type_int32,
                       lower = NULL, window = list(kind = "rank")),
  "percent_rank" = list(arity = 1L, parse = NULL, type = type_float64,
                         lower = NULL, window = list(kind = "rank")),
  "cume_dist" = list(arity = 1L, parse = NULL, type = type_float64,
                      lower = NULL, window = list(kind = "rank")),

  # cumsum/cummax/cummin/cumprod: single-arg scan family. cumsum's type
  # reuses "+"'s own D5 promotion function verbatim (calling
  # infer_mutate_output_type("+", arg_types, NULL) with a single input type
  # gives exactly BOOL8/INT32 -> INT32, INT64 -> INT64, else FLOAT64 --
  # dplyr's own cumsum() promotion, confirmed by inspection of that
  # function's Rule 5 branch); cummax/cummin preserve the argument's type
  # (matching base R); cumprod always returns FLOAT64 (matching base R:
  # `typeof(cumprod(1:3))` is "double").
  "cumsum" = list(arity = 1L, parse = NULL, type = type_arith_op("+"),
                   lower = NULL, window = list(kind = "scan")),
  "cummax" = list(arity = 1L, parse = NULL, type = type_arg1,
                   lower = NULL, window = list(kind = "scan")),
  "cummin" = list(arity = 1L, parse = NULL, type = type_arg1,
                   lower = NULL, window = list(kind = "scan")),
  "cumprod" = list(arity = 1L, parse = NULL, type = type_float64,
                    lower = NULL, window = list(kind = "scan")),

  # mean/sum/min/max/n/sd/var: agg-family window entries (aggregate +
  # broadcast, see phase5_window_design.md section 4). These double as
  # summarise()'s own aggregation function names, but summarise()'s parser
  # (parse_aggregations(), R/summarise.R) never reaches ir_call_registry at
  # all -- it has its own independent dispatch table -- so registering
  # these here only affects expressions parsed via ir_parse_quo() (mutate()/
  # filter(), and summarise()'s temp-column sub-expression preprocessing,
  # which parses the *argument* of an aggregation call, never the
  # aggregation function name itself). Output types reuse
  # make_aggregation()'s own table verbatim (R/ast.R) except where that
  # table doesn't cover a case at all (sum(): type_window_int_sum, since
  # arg_types here come from a window call's own arg rather than an
  # aggregation struct's `input_type` field).
  "mean" = list(arity = 1L, parse = NULL, type = type_mean_median,
                 lower = NULL, window = list(kind = "agg")),
  "sum" = list(arity = 1L, parse = NULL, type = type_window_int_sum,
                lower = NULL, window = list(kind = "agg")),
  "min" = list(arity = 1L, parse = ir_parse_minmax("min"),
                type = type_arg1, lower = NULL, window = list(kind = "agg")),
  "max" = list(arity = 1L, parse = ir_parse_minmax("max"),
                type = type_arg1, lower = NULL, window = list(kind = "agg")),
  "n" = list(arity = 0L, parse = NULL, type = type_int32,
              lower = NULL, window = list(kind = "agg")),
  "sd" = list(arity = 1L, parse = NULL, type = type_float64,
               lower = NULL, window = list(kind = "agg")),
  "var" = list(arity = 1L, parse = NULL, type = type_float64,
                lower = NULL, window = list(kind = "agg")),

  # median()/n_distinct() (Phase 6, task 6.2): join the agg family "for
  # free" once summarise() learned them, reusing get_groupby_agg()
  # (src/ops_groupby.cpp, genuinely shared source between the summarise()
  # and window-mutate() paths) -- verified empirically against dplyr 1.2.1
  # (test-dplyr-summarise.R's window-parity oracle tests). Like every
  # other "agg"-family window function, neither supports a na.rm=/na_rm=
  # ARGUMENT here (arity is fixed at 1L, same as mean()/sum()/...; a
  # `median(x, na.rm = TRUE)` mutate() call falls through to mutate()'s own
  # "unsupported named argument" error, exactly like `mean(x, na.rm =
  # TRUE)` already does) -- median() always gets na.rm=FALSE's whole-
  # group-null propagation (src/ops_window.cpp's na_propagates list),
  # n_distinct() always counts NA as its own distinct value
  # (null_policy::INCLUDE, get_groupby_agg()'s "n_distinct" branch).
  # quantile()/any()/all() are NOT added here -- see is_agg_fn()'s own
  # docs (src/ops_window.cpp) for why.
  "median" = list(arity = 1L, parse = NULL, type = type_mean_median,
                   lower = NULL, window = list(kind = "agg")),
  "n_distinct" = list(arity = 1L, parse = NULL, type = type_int32,
                       lower = NULL, window = list(kind = "agg")),

  # first()/last()/nth(): agg-family, but order-sensitive (dplyr's own
  # "first"/"last"/"nth row *of the group, in its current order*" -- W1
  # only supports the no-order_by/no-default/no-na_rm shape, hence the
  # dedicated dispatch in ir_parse_first_last_nth(); type = type_arg1
  # (preserves the argument's own type, per phase5_window_design.md
  # section 4's "-> arg type", NOT make_aggregation()'s generic table,
  # which doesn't cover these three functions at all).
  "first" = list(arity = NA_integer_, parse = NULL, type = type_arg1,
                  lower = NULL, window = list(kind = "agg")),
  "last" = list(arity = NA_integer_, parse = NULL, type = type_arg1,
                 lower = NULL, window = list(kind = "agg")),
  "nth" = list(arity = NA_integer_, parse = NULL, type = type_arg1,
                lower = NULL, window = list(kind = "agg")),

  # --- Phase 5: pure parse-time desugars that happen to produce window IR
  # (window = NULL / lower = NULL, exactly like "between"/"log2"/"near"
  # above -- these op names never survive to appear in a finished tree
  # under their own name, only the window-class calls their `parse` hooks
  # build do) ---
  "cummean" = list(arity = 1L, parse = ir_parse_cummean, type = type_float64,
                    lower = NULL, window = NULL),
  "cumall" = list(
    arity = 1L,
    parse = function(args, schema) ir_parse_cumall_cumany(args, schema, "cummin"),
    type = type_bool8,
    lower = NULL,
    window = NULL
  ),
  "cumany" = list(
    arity = 1L,
    parse = function(args, schema) ir_parse_cumall_cumany(args, schema, "cummax"),
    type = type_bool8,
    lower = NULL,
    window = NULL
  ),
  "consecutive_id" = list(arity = 1L, parse = ir_parse_consecutive_id, type = type_int32,
                           lower = NULL, window = NULL),

  # --- Rolling windows (Theo-requested benchmark task, a sixth window
  # kind alongside shift/rank/scan/agg): roll_mean()/roll_sum()/roll_min()/
  # roll_max()/roll_sd()/roll_median(), parsed via the dedicated
  # ir_parse_roll_call()/ir_parse_froll_call() dispatch above (never via
  # this entry's own `parse`/generic loop -- na.rm= is a named control the
  # generic per-arg loop can't express, same reason as lag()/lead()).
  # Output types: roll_mean/roll_sd/roll_median always FLOAT64 (matching
  # data.table::frollmean()/frollsd()/frollmedian(), always double);
  # roll_sum is a double too (INT64 in a schema means integer64, F96);
  # roll_min/roll_max preserve the argument's own type (type_arg1, matching
  # cudf::rolling_window()'s own documented "MIN/MAX return a column of the
  # same type as the input" rule). `window_spec_lowerable()` (R/lower.R)
  # excludes "roll_median" specifically -- cudf's rolling_window()/
  # grouped_rolling_window() have no MEDIAN aggregation instantiation in
  # this environment (verified via `nm -DC libcudf.so`) -- routing it
  # through the existing CPU-fallback path instead (see R/roll.R).
  "roll_mean" = list(arity = 1L, parse = NULL, type = type_float64,
                      lower = NULL, window = list(kind = "rolling")),
  "roll_sum" = list(arity = 1L, parse = NULL, type = type_float64,
                     lower = NULL, window = list(kind = "rolling")),
  "roll_min" = list(arity = 1L, parse = NULL, type = type_arg1,
                     lower = NULL, window = list(kind = "rolling")),
  "roll_max" = list(arity = 1L, parse = NULL, type = type_arg1,
                     lower = NULL, window = list(kind = "rolling")),
  "roll_sd" = list(arity = 1L, parse = NULL, type = type_float64,
                    lower = NULL, window = list(kind = "rolling")),
  "roll_median" = list(arity = 1L, parse = NULL, type = type_float64,
                        lower = NULL, window = list(kind = "rolling")),

  # --- Phase 11 L3: as.Date()/as.POSIXct() on an existing TIMESTAMP_*
  # column, or a column-independent (constant) argument ---
  #
  # `arity = 1L` deliberately: any additional argument (`format=`, `tz=`,
  # `origin=`, ...) makes `length(args_raw) != 1`, so the registry's own
  # dispatch loop returns NULL before `parse` is even called -- falling
  # back to L1's whole-call CPU path, exactly like a STRING-source column
  # (see `parse` below) rather than attempting to replicate those
  # semantics natively.
  #
  # Two shapes reach `parse`:
  #   - `args[[1]]$kind == "col"`: a real schema column. Native only when
  #     its OWN inferred type is already one of the 5 TIMESTAMP_*
  #     granularities (`ir_call("as_date"/"as_posixct", ...)`, lowered by
  #     `src/expr_eval.hpp`'s `apply_handler()` via a single
  #     `cudf::cast()`); a STRING or numeric source column returns NULL
  #     (design's explicit scope cut -- STRING parsing/numeric-origin
  #     interpretation isn't attempted), falling back to L1.
  #   - `args[[1]]$kind == "lit"`: a column-independent constant (already
  #     evaluated by the generic per-arg parser -- this is what makes
  #     `as.Date("2010-01-05")`/`as.Date(Sys.Date())` reach here instead of
  #     the old pre-registration constant-fold path, since registering
  #     "as.Date"/"as.POSIXct" here intercepts EVERY call to it, including
  #     a purely literal one). Reproduces the exact value the old
  #     constant-fold would have produced by applying the real R function
  #     to the literal's own value (or `NA` for a bare untyped NA node) and
  #     re-wrapping via `ir_lit_from_r()` -- which is what
  #     `gpu_type_from_r()` already types as TIMESTAMP_DAYS/
  #     TIMESTAMP_MICROSECONDS for a `Date`/`POSIXct` result. This keeps
  #     e.g. `filter(d < as.Date("2010-01-05"))` on the fully native path
  #     (a `<` comparing a real "col" node against a TIMESTAMP_DAYS "lit"
  #     node) instead of silently falling back to the CPU for a
  #     column-referencing dot (see `dot_references_schema_col()`,
  #     R/filter.R).
  #   - Any other node kind (a derived, non-literal, non-column
  #     expression, e.g. `as.Date(x + 1)`): NULL, conservative fallback --
  #     not attempted natively.
  #
  # `type`/`lower` on THIS entry are never actually consulted:
  # `ir_infer_type()`/documentation lookups key off the node's OWN `op`
  # field, and `parse` always rewrites the node to either a `lit` (handled
  # entirely in R, no "as.Date" op ever reaches lowering) or an
  # `ir_call("as_date"/"as_posixct", ...)` (looked up under ITS OWN
  # registry key, below) -- kept here only for the same
  # documentation-consistency reason `case_when`/`between` do the same.
  "as.Date" = list(
    arity = 1L,
    parse = function(args, schema) {
      x <- args[[1]]
      if (identical(x$kind, "col")) {
        x_type <- unname(ir_infer_type(x, schema))
        if (x_type %in% cuplyr_timestamp_types) {
          return(ir_call("as_date", list(x)))
        }
        return(NULL)
      }
      if (identical(x$kind, "lit")) {
        val <- if (isTRUE(x$na)) NA else x$value
        return(ir_lit_from_r(as.Date(val)))
      }
      NULL
    },
    type = type_float64,
    lower = NULL
  ),
  "as.POSIXct" = list(
    arity = 1L,
    parse = function(args, schema) {
      x <- args[[1]]
      if (identical(x$kind, "col")) {
        x_type <- unname(ir_infer_type(x, schema))
        if (x_type %in% cuplyr_timestamp_types) {
          return(ir_call("as_posixct", list(x)))
        }
        return(NULL)
      }
      if (identical(x$kind, "lit")) {
        val <- if (isTRUE(x$na)) NA else x$value
        return(ir_lit_from_r(as.POSIXct(val)))
      }
      NULL
    },
    type = type_float64,
    lower = NULL
  ),

  # The actual lowered ops (see the "as.Date"/"as.POSIXct" `parse` hooks
  # above): a single-arg `cudf::cast()` to a fixed target granularity,
  # `apply_handler()`'s "as_date"/"as_posixct" case (src/expr_eval.hpp).
  # `type` is fixed regardless of the (already-verified-timestamp) input
  # granularity, matching `as.Date()`/`as.POSIXct()`'s own R semantics
  # (always returns a `Date`/`POSIXct`, never a mix).
  #
  # F32: this key is also what a user's `lubridate::as_date(x)` resolves to,
  # and lubridate takes the calendar day in the column's own zone while the
  # cast below is the UTC day. `as.Date()` (UTC by default in R 4.6) builds
  # the node directly and is not re-parsed, so only the user-callable form
  # goes through this hook: a non-UTC POSIXct goes to the CPU.
  "as_date" = list(arity = 1L,
                    parse = function(args, schema) {
                      if (ir_needs_cpu_tz(args[[1]], schema)) {
                        return(NULL)
                      }
                      ir_call("as_date", args)
                    },
                    type = function(arg_types) "TIMESTAMP_DAYS",
                    lower = list(handler = "as_date")),
  "as_posixct" = list(arity = 1L, parse = NULL,
                       type = function(arg_types) "TIMESTAMP_MICROSECONDS",
                       lower = list(handler = "as_posixct")),

  # --- Phase 11 L5: base-R string functions ---
  # toupper()/tolower() reach here via the ORDINARY registry per-arg loop
  # (fixed arity = 1, no optional named controls) -- unlike every other L5
  # entry below, which is parsed entirely by its own dedicated dispatch
  # function (ir_parse_nchar()/ir_parse_substr()/etc., invoked directly from
  # ir_parse_expr()'s call-handling branch, mirroring lag()/lead()/ntile())
  # because real R lets their optional arguments be named/omitted/reordered
  # in ways the registry's positional-only per-arg loop can't validate. Every
  # dedicated-dispatch entry below exists only so ir_infer_type()/lowering
  # can look up `type`/`lower` for the finished ir_call(...) node each
  # dispatch function builds (same "documentation, not dispatch" role
  # "case_when"/"replace_when" play above).
  "toupper" = list(
    arity = 1L,
    parse = function(args, schema) {
      if (!ir_is_string_type(args[[1]], schema)) return(NULL)
      ir_call("toupper", args)
    },
    type = function(arg_types) "STRING",
    lower = list(handler = "toupper")
  ),
  "tolower" = list(
    arity = 1L,
    parse = function(args, schema) {
      if (!ir_is_string_type(args[[1]], schema)) return(NULL)
      ir_call("tolower", args)
    },
    type = function(arg_types) "STRING",
    lower = list(handler = "tolower")
  ),
  "nchar" = list(arity = 1L, parse = NULL, type = type_int32, lower = list(handler = "nchar")),
  # F48: ntile()'s final step (cudf::cast of its FLOAT64 bins to INT32);
  # internal only (ir_internal_ops)
  "cast_int32" = list(arity = 1L, parse = NULL, type = type_int32,
                      lower = list(handler = "cast_int32")),
  # F50: a factor column's codes / labels / codes as a double. Built only by
  # ir_parse_factor_cmp()/ir_parse_factor_in()/ir_parse_factor_conversion();
  # listed in ir_internal_ops, so a user call by these names never lands here.
  # factor_codes is stripped to its column by ir_bind(); factor_labels' second
  # argument is a STRING lit holding the level vector.
  "factor_codes" = list(arity = 1L, parse = NULL, type = type_int32,
                        lower = list(handler = "factor_codes")),
  "factor_labels" = list(arity = 2L, parse = NULL, type = function(arg_types) "STRING",
                         lower = list(handler = "factor_labels")),
  "cast_float64" = list(arity = 1L, parse = NULL, type = type_float64,
                        lower = list(handler = "cast_float64")),
  # (#197) lubridate::second() of a POSIXct: R's double, fraction kept
  # (`as.POSIXlt(x)$sec`); built only by ir_parse_lubridate_accessor().
  "second_dbl" = list(arity = 1L, parse = NULL, type = type_float64,
                      lower = list(handler = "second_dbl")),
  # F49: a rowwise horizontal aggregate (sum/mean/min/max/prod over the
  # columns of one row); meta$fn and meta$na_rm say which. Built only by
  # R/rowwise.R's rewrite and embedded in the dot as `.cuplyr_rw(<node>, cols)`
  # (ir_parse_expr()); `_i32` is the INT32-typed form (integer sum/min/max),
  # `_f64` the FLOAT64 one. Arguments are columns.
  "rw_agg_i32" = list(arity = NA_integer_, parse = NULL, type = type_int32,
                      lower = list(handler = "rw_agg_i32")),
  "rw_agg_f64" = list(arity = NA_integer_, parse = NULL, type = type_float64,
                      lower = list(handler = "rw_agg_f64")),
  "substr" = list(arity = 3L, parse = NULL, type = function(arg_types) "STRING",
                   lower = list(handler = "substr")),
  "trimws" = list(arity = 2L, parse = NULL, type = function(arg_types) "STRING",
                   lower = list(handler = "trimws")),
  "paste_cols" = list(arity = NA_integer_, parse = NULL, type = function(arg_types) "STRING",
                       lower = list(handler = "paste_cols")),
  "grepl" = list(arity = 5L, parse = NULL, type = type_bool8, lower = list(handler = "grepl")),
  "sub" = list(arity = 7L, parse = NULL, type = function(arg_types) "STRING",
               lower = list(handler = "sub")),
  "gsub" = list(arity = 7L, parse = NULL, type = function(arg_types) "STRING",
                lower = list(handler = "gsub")),
  "starts_with" = list(arity = 2L, parse = NULL, type = type_bool8,
                        lower = list(handler = "starts_with")),
  "ends_with" = list(arity = 2L, parse = NULL, type = type_bool8,
                      lower = list(handler = "ends_with")),

  # --- Phase 11 L6: lubridate datetime accessors ---
  # Dispatched only via ir_parse_lubridate_accessor(), reached only after
  # the mandatory ir_require_lubridate_fn() namespace guard passes (both
  # above) -- these entries exist purely for ir_infer_type()/lowering
  # lookup. Each cuDF call (extract_datetime_component()/extract_quarter()/
  # day_of_year(), datetime.hpp) returns INT16, cast immediately to INT32
  # inside the C++ handler itself (not left to a later "declared output
  # type" cast step) so a nested use (e.g. `filter(year(d) == 2020)`, inside
  # build_ast()'s own static type resolution) sees the real INT32 type --
  # see resolve_static_type()'s matching new cases, src/expr_eval.hpp.
  "year" = list(arity = 1L, parse = NULL, type = type_int32, lower = list(handler = "year")),
  "month" = list(arity = 1L, parse = NULL, type = type_int32, lower = list(handler = "month")),
  "day" = list(arity = 1L, parse = NULL, type = type_int32, lower = list(handler = "day")),
  "hour" = list(arity = 1L, parse = NULL, type = type_int32, lower = list(handler = "hour")),
  "minute" = list(arity = 1L, parse = NULL, type = type_int32, lower = list(handler = "minute")),
  # second: the whole second as INT32; second() itself lowers to second_dbl
  # (a double, the fraction kept), or to a cast of this for a Date.
  "second" = list(arity = 1L, parse = NULL, type = type_int32, lower = list(handler = "second")),
  "quarter" = list(arity = 1L, parse = NULL, type = type_int32, lower = list(handler = "quarter")),
  "yday" = list(arity = 1L, parse = NULL, type = type_int32, lower = list(handler = "yday")),
  # wday: cuDF WEEKDAY is ISO Mon=1..Sun=7; lubridate::wday()'s default
  # (week_start = 7, i.e. Sunday) is Sun=1..Sat=7 -- verified empirically
  # (plain Rscript, no GPU) -- remapped via `(w %% 7) + 1` inside the C++
  # handler itself (src/expr_eval.hpp).
  "wday" = list(arity = 1L, parse = NULL, type = type_int32, lower = list(handler = "wday"))

  # ntile() is dispatched directly from ir_parse_expr() (ir_parse_ntile()),
  # never through this registry at all (its "x supplied or not" distinction
  # needs raw-call inspection the generic per-arg loop can't provide) -- so,
  # unlike cummean()/cumall()/cumany()/consecutive_id() above, it has no
  # entry here; ir_infer_type()/ir_bind() never need to look up "ntile" as
  # an op name, since it never appears in a finished tree either.
)

# F46: the lubridate rounding ops all return their operand's type.
for (.op in ir_round_ops) {
  ir_call_registry[[.op]] <- list(
    arity = 1L, parse = NULL, type = function(arg_types) arg_types[[1]],
    lower = list(handler = .op)
  )
}
rm(.op)
