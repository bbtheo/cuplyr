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
  if (identical(expr[[1L]], ir_sym_dollar)) {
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
  ir_fn_is_one_of(fn, ir_canonical_fns(name))
}

# Is `fn` identical to one of the functions `fns`?
ir_fn_is_one_of <- function(fn, fns) {
  for (canon in fns) {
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
  head_pkg <- NULL
  if (is.symbol(head)) {
    head_name <- as.character(head)
  } else {
    qualified <- ir_qualified_parts(head)
    head_name <- qualified$name
    head_pkg <- qualified$pkg
  }
  reads <- 0L
  if (is.null(head_name) && is.call(head)) {
    # `obj$fn()` or a function literal
    reads <- ir_impure_walk(head, env, cols, st, formals)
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
      # (the dot is the notice's `expr`; the reason names the call in it)
      return(structure(
        sprintf("`%s` is not known to be pure, and dplyr evaluates it %s.",
                substr(notice_expr_text(deparse(st$call)), 1L, 40L),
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
# Where the screen did not run (narm_screen(): the call's dots have no min()/max()
# with `na.rm`; or a fold outside a verb call), the fold keeps its one evaluation
# and its warning. A classed warning passes through, as dplyr's rerun would not repeat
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
ir_fold_declined_text <-
  "it raised a warning when evaluated once; dplyr evaluates it per group and reports the warning."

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
  # the common case: already known as canonical (the cached functions are real,
  # no freshness check)
  if (!homonym && ir_fn_is_one_of(fn, ir_canonical_memo[[name]]$fns)) {
    return(FALSE)
  }
  canonical <- ir_canonical_fns(name)
  if (length(canonical) == 0L) {
    # no canonical function loaded: checked only if natively dispatched
    return(name %in% ir_pure_names())
  }
  !ir_fn_is_one_of(fn, if (homonym) ir_native_canonical_fns(name) else canonical)
}

# Can `name` be a shadow at all (see ir_head_is_shadowed())?
ir_shadow_name_checked <- function(name) {
  length(ir_canonical_fns(name)) > 0L || name %in% ir_pure_names()
}

# ir_head_is_shadowed() with the memo of one screen (one verb call). `st` is its
# environment: `name`, the first shadowed head found, and `cache`, the answers
# for `env`, dropped when the env changes.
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
  st <- new.env(parent = emptyenv())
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
      st <- new.env(parent = emptyenv())
    }
    ir_shadow_walk(expr, env, st)
    if (!is.null(st$name)) {
      return(structure(
        sprintf("`%s`: `%s` is a function of yours (or another package's) that dplyr calls, not the native one",
                substr(notice_expr_text(rlang::quo_text(dot)), 1L, 80L), st$name),
        expr = notice_expr_text(dot)
      ))
    }
  }
  NULL
}

# Window functions whose all-constant calls are folded in R
# (ir_parse_pre_registry()). Also the only list that puts lag, lead, first, last,
# nth, ntile, sum, mean and median into `ir_pre_registry_fns`: without its entry
# here, a name's switch branch is unreachable.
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
  "replace_when", "when_all", "when_any", "order_by", "with_order",
  "roll_mean", "roll_sum", "roll_min", "roll_max", "roll_sd", "roll_median",
  "frollmean", "frollsum", "frollmin", "frollmax", "frollsd", "frollmedian",
  "nchar", "substr", "trimws", "paste0", "paste", "grepl", "sub", "gsub",
  "startsWith", "endsWith",
  "year", "month", "day", "hour", "minute", "second", "quarter", "yday", "wday",
  "as.Date", "as.POSIXct", "floor_date", "ceiling_date", "round_date"
)

# Returned by ir_parse_pre_registry() when no special case took the call.
ir_no_special <- new.env(parent = emptyenv())

# The call heads parsed before registry dispatch: those whose arguments the
# registry's positional loop can't read (named controls that can be omitted or
# given out of position, `~` clauses), and those that need a namespace guard.
# Returns the parse, NULL for unsupported, or `ir_no_special` when the call goes
# on to the registry.
ir_parse_pre_registry <- function(expr, env, schema, allow_vector, fn_name, head) {
  # An IR node the rowwise rewrite (R/rowwise.R) built, embedded as
  # `.cuplyr_rw(<node>, <columns it reads>)`: the trailing symbols only let
  # walkers of the raw expression see the columns.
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

  # Only a bare factor column is converted here; any other argument goes on to
  # the registry or the constant fold.
  if (fn_name %in% c("as.character", "as.integer", "as.numeric", "as.double")) {
    converted <- ir_parse_factor_conversion(expr, schema, fn_name)
    if (!is.null(converted)) {
      return(converted)
    }
  }

  # A window call whose arguments read no column (`row_number("a")`,
  # `cumsum(2)`, `lag(5)`) runs on a length-1 constant in dplyr and the result
  # is recycled: evaluate it in R and use the value. An evaluation error outside
  # the data mask means "not constant".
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

  # A column-free date conversion or rounding is a constant, whatever its
  # arguments (`tz =`, `format =`, a unit the native rounding doesn't cover).
  # Folded before the namespace guard, so a user's own floor_date() is evaluated.
  if (fn_name %in% c("as.Date", "as.POSIXct", "floor_date", "ceiling_date", "round_date") &&
      length(expr) > 1 && !expr_has_column_ref(expr, schema)) {
    return(ir_fold_call(expr, env, schema, allow_vector))
  }

  switch(fn_name,
    case_when = ir_parse_case_when(expr, env, schema),
    case_match = ir_parse_case_match(expr, env, schema, default_key = ".default",
                                     formals = c(".default", ".ptype")),
    recode_values = ir_parse_case_match(expr, env, schema, default_key = "default",
                                        formals = c("from", "to", "default", "unmatched", "ptype")),
    recode = ir_parse_recode(expr, env, schema),
    replace_values = , replace_when = ir_parse_replace(expr, env, schema, fn_name),
    when_all = , when_any = ir_parse_when_reduce(expr, env, schema, fn_name),
    lag = , lead = ir_parse_shift_call(expr, env, schema, fn_name),
    first = , last = , nth = ir_parse_first_last_nth(expr, env, schema, fn_name),
    ntile = ir_parse_ntile(expr, env, schema),
    order_by = ir_parse_order_by_call(expr, env, schema),
    with_order = ir_parse_with_order_call(expr, env, schema),
    sum = ir_parse_sum_call(expr, env, schema),
    mean = , median = if (length(expr) == 3L) {
      ir_parse_mean_median_call(expr, env, schema, fn_name)
    } else {
      ir_no_special
    },
    min = , max = if (length(expr) == 3L && identical(names(expr)[-1L], c("", "na.rm"))) {
      ir_parse_minmax_na_rm_call(expr, env, schema, fn_name)
    } else {
      ir_no_special
    },
    roll_mean = , roll_sum = , roll_min = , roll_max = , roll_sd = , roll_median =
      ir_parse_roll_call(expr, env, schema, fn_name),
    frollmean = , frollsum = , frollmin = , frollmax = , frollsd = , frollmedian =
      ir_parse_froll_call(expr, env, schema, fn_name),
    nchar = ir_parse_nchar(expr, env, schema),
    substr = ir_parse_substr(expr, env, schema),
    trimws = ir_parse_trimws(expr, env, schema),
    paste0 = , paste = ir_parse_paste_call(expr, env, schema, fn_name),
    grepl = ir_parse_grepl(expr, env, schema),
    sub = , gsub = ir_parse_sub_gsub(expr, env, schema, fn_name),
    startsWith = , endsWith = ir_parse_starts_ends_with(expr, env, schema, fn_name),
    # a user's own function of one of these names, or one found nowhere because
    # lubridate is not attached, runs in dplyr
    year = , month = , day = , hour = , minute = , second = , quarter = , yday = , wday =
      if (ir_require_lubridate_fn(head, env, fn_name)) {
        ir_parse_lubridate_accessor(expr, env, schema, fn_name)
      },
    floor_date = , ceiling_date = , round_date =
      if (ir_require_lubridate_fn(head, env, fn_name)) {
        ir_parse_lubridate_rounding(expr, env, schema, fn_name)
      },
    ir_no_special
  )
}

# Constant-fold the column-free call `expr` by evaluating it in `env`, or NULL
# when dplyr must evaluate it. An error is NOT proof of a user error: pick(),
# n(), cur_*() and user functions that call them work inside the data mask only.
ir_fold_call <- function(expr, env, schema, allow_vector) {
  # (evaluated out here, `exists("ok")` would write FALSE into the dot for a
  # column `ok`)
  if (ir_fold_reaches_mask(expr, schema)) {
    return(NULL)
  }
  folded <- ir_fold_eval(rlang::eval_tidy(rlang::new_quosure(expr, env)))
  if (is.null(folded)) {
    return(NULL)
  }
  if (!is.null(folded$declined)) {
    fallback_cause(ir_fold_declined_text)
    return(NULL)
  }
  ir_lit_or_unsupported(folded$value, allow_vector = allow_vector)
}

# Symbols compared against call heads.
ir_sym_paren <- as.name("(")
ir_sym_dollar <- as.name("$")
ir_sym_bracket2 <- as.name("[[")
ir_sym_colon2 <- as.name("::")
ir_sym_colon3 <- as.name(":::")
ir_sym_tilde <- as.name("~")
ir_sym_function <- as.name("function")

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
    return(NULL)
  }
  if (is.object(expr) && inherits(expr, "quosure")) {
    return(ir_parse_expr(rlang::quo_get_expr(expr), rlang::quo_get_env(expr), schema, allow_vector))
  }

  # "(" is transparent. (A head that is not a symbol, e.g. a namespaced one,
  # takes rlang's matching.)
  head <- expr[[1L]]
  is_paren <- if (is.symbol(head)) identical(head, ir_sym_paren) else rlang::is_call(expr, "(")
  if (is_paren && length(expr) == 2) {
    return(ir_parse_expr(expr[[2]], env, schema, allow_vector))
  }

  # The `$` / `[[` calls of the `.data` / `.env` pronouns.
  if (length(expr) == 3L &&
        (identical(head, ir_sym_dollar) || identical(head, ir_sym_bracket2))) {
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
      return(ir_call(canonical, list(parsed), meta = list(rank_desc = TRUE)))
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
    return(ir_fold_call(expr, env, schema, allow_vector))
  }

  fallback_cause(fallback_no_gpu_text(fn_name))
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
    if (identical(entry$window$kind, "agg")) {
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
  if (!identical(.subset2(ir, "kind"), "call")) {
    return(ir)
  }
  args <- lapply(ir$args, ir_rewrite_group_scalar, schema = schema)
  ir_group_scalar_call(ir_call(ir$op, args, ir$meta), schema)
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
    return(if (identical(head, ir_sym_paren)) ir_simple_node(.subset2(expr, 2L), names, types))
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
  } else if (op == "/" || identical(type_a, "FLOAT64") ||
             identical(type_b, "FLOAT64")) {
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

# Drop the empty arguments dplyr ignores from a case_when()-like call. `args` are
# the arguments its controls and dots are read from (for a function with a leading
# `x`, the ones after it), `arg_names` their names ("" where unnamed) and `formals`
# the names of the function's arguments after its dots, matched by exact name.
# A control left empty (`.default = `) is R's missing argument, so it keeps its
# default. rlang::list2() ignores the LAST dot when it is unnamed and empty (a
# trailing comma). Any other empty dot is dplyr's error ("can't be empty", or
# "must be passed by position" for a named one where dplyr calls
# check_dots_unnamed() first), and a control named twice is R's ("matched by
# multiple actual arguments"): NULL, with the reason recorded. Otherwise
# `list(args =, names =)`.
ir_dots_drop_empty <- function(args, arg_names, formals) {
  n <- length(args)
  if (n == 0L) {
    return(list(args = args, names = arg_names))
  }
  is_empty <- logical(n)
  for (i in seq_len(n)) {
    is_empty[[i]] <- identical(args[[i]], quote(expr = ))
  }
  is_formal <- arg_names %in% formals
  twice <- arg_names[is_formal][duplicated(arg_names[is_formal])]
  if (length(twice) > 0L) {
    fallback_cause(paste0("`", twice[[1]], "` is given more than once; R reports it."))
    return(NULL)
  }
  keep <- !(is_empty & is_formal)
  # the dots are the arguments that are not a control, in call order
  dots <- which(!is_formal)
  if (length(dots) > 0L) {
    last <- dots[[length(dots)]]
    if (is_empty[[last]] && !nzchar(arg_names[[last]])) {
      keep[[last]] <- FALSE
    }
  }
  if (any(is_empty & keep)) {
    fallback_cause(ir_empty_arg_reason)
    return(NULL)
  }
  list(args = args[keep], names = arg_names[keep])
}

# dplyr accepts some empty arguments (`case_match(x, 1 ~ 2, . = )`) and rejects
# others, so the reason holds for both.
ir_empty_arg_reason <- "an empty argument; dplyr evaluates the call."

# TRUE, with the cause recorded, when the call's leading `x` is empty
# (`case_match(, 1 ~ 2)`): dplyr's own error.
ir_leading_x_empty <- function(x_raw) {
  if (!identical(x_raw, quote(expr = ))) {
    return(FALSE)
  }
  fallback_cause(ir_empty_arg_reason)
  TRUE
}

# `case_when(cond1 ~ val1, ..., .default = val)` as one flat node: its arguments
# are cond1, val1, ..., condN, valN, default, the default being an untyped NA
# when none is given. NULL for any other named argument with a value, a dot that
# is not a two-sided formula and for no clause at all.
ir_parse_case_when <- function(expr, env, schema) {
  split <- ir_split_clauses(as.list(expr)[-1], ".default",
                            formals = c(".default", ".unmatched", ".ptype", ".size"))
  if (is.null(split)) {
    return(NULL)
  }
  clause_raw <- split$clauses
  default_raw <- split$default
  conds <- vector("list", length(clause_raw))
  vals <- vector("list", length(clause_raw))

  for (i in seq_along(clause_raw)) {
    f <- clause_raw[[i]]
    if (!rlang::is_call(f, "~") || length(f) != 3) {
      return(NULL)
    }
    if (ir_clause_is_spliced(f)) {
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

  values <- ir_clause_values(vals, default_raw, env, schema)
  if (is.null(values)) {
    return(NULL)
  }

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

  ir_case_when_node(conds, values)
}

# The arguments of a case_when()-like call as `list(clauses =, default =)`, without
# the empty ones dplyr ignores (ir_dots_drop_empty(), which takes `formals`). NULL
# without a clause, or with a named argument other than `default_key`.
ir_split_clauses <- function(args_raw, default_key, formals) {
  cleaned <- ir_dots_drop_empty(args_raw, names(args_raw) %||% rep("", length(args_raw)), formals)
  if (is.null(cleaned)) {
    return(NULL)
  }
  args_raw <- cleaned$args
  arg_names <- cleaned$names
  if (!all(arg_names %in% c("", default_key))) {
    return(NULL)
  }
  default_pos <- which(arg_names == default_key)
  has_default <- length(default_pos) == 1
  clauses <- if (has_default) args_raw[-default_pos] else args_raw
  if (length(clauses) == 0) {
    return(NULL)
  }
  list(clauses = clauses, default = if (has_default) args_raw[[default_pos]])
}

# TRUE, with the cause recorded, for a formula that was built outside the call.
ir_clause_is_spliced <- function(f) {
  if (is.null(attr(f, ".Environment", exact = TRUE))) {
    return(FALSE)
  }
  fallback_cause("a formula built outside the call keeps its own environment: dplyr evaluates its sides there, without the columns, and gives its result or error.")
  TRUE
}

# The clause values `vals` and the parsed default (an untyped NA when none is
# given), untyped NAs typed as their siblings. NULL when the default isn't parsed.
ir_clause_values <- function(vals, default_raw, env, schema) {
  default_ir <- if (is.null(default_raw)) {
    ir_lit(value = NULL, type = NULL, na = TRUE)
  } else {
    ir_parse_expr(default_raw, env, schema)
  }
  if (is.null(default_ir)) {
    return(NULL)
  }
  ir_resolve_value_nas(c(vals, list(default_ir)), schema)
}

# `values` holds the clause values and then the default. C++ takes the clause
# count from the argument count (2n + 1); `meta$n_when` serves the plan text.
ir_case_when_node <- function(conds, values) {
  n_when <- length(conds)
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

# `case_match(.x, old_values ~ new_value, ..., .default =)` and
# `recode_values(x, ..., default =)`, whose default is named `default_key` and
# whose arguments after the dots are `formals`. NULL for any other named argument
# with a value, `x` included.
ir_parse_case_match <- function(expr, env, schema, default_key, formals) {
  args_raw <- as.list(expr)[-1]
  if (length(args_raw) < 1 || (!is.null(names(args_raw)) && nzchar(names(args_raw)[1]))) {
    return(NULL)
  }
  if (ir_leading_x_empty(args_raw[[1]])) {
    return(NULL)
  }
  x_raw <- args_raw[[1]]
  split <- ir_split_clauses(args_raw[-1], default_key, formals)
  if (is.null(split)) {
    return(NULL)
  }
  clause_raw <- split$clauses
  default_raw <- split$default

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
      return(NULL)
    }
    clause <- ir_parse_value_match(f, x_ir, x_type, env, schema, "case_match()/recode_values()")
    if (is.null(clause)) {
      return(NULL)
    }
    conds[[i]] <- clause$cond
    vals[[i]] <- clause$val
  }

  values <- ir_clause_values(vals, default_raw, env, schema)
  if (is.null(values)) {
    return(NULL)
  }
  ir_case_when_node(conds, values)
}

# The clause `old_values ~ new_value` as `list(cond =, val =)`, the condition
# being `x %in% old_values`; NULL when it is dplyr's. The old values must be a
# literal (a constant, `c(...)`, a variable), as `%in%` requires. `what` names
# the caller in the type error.
ir_parse_value_match <- function(f, x_ir, x_type, env, schema, what) {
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
      return(NULL)  # a factor needs dplyr's labels
    }
    if (identical(x_type, "STRING") != identical(lhs_type, "STRING")) {
      stop(what, ": can't convert the matched value (", lhs_type,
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
  list(cond = ir_call("%in%", list(x_ir, lhs_ir)), val = val_ir)
}

# A scalar recode() value by shape, as `list(value =, type = <typeof>)`: a
# length-1, attribute-free character, integer, double (not Inf or NaN) or
# logical constant, or unary `-` on a number. NULL for anything else. Nothing is
# evaluated.
ir_recode_scalar <- function(a) {
  if (is.call(a) && length(a) == 2L && identical(a[[1]], as.name("-"))) {
    inner <- ir_recode_scalar(a[[2]])
    if (is.null(inner) || !inner$type %in% c("integer", "double") || is.na(inner$value)) {
      return(NULL)
    }
    return(list(value = -inner$value, type = inner$type))
  }
  if (!is.atomic(a) || length(a) != 1L || !is.null(attributes(a)) ||
      !typeof(a) %in% c("character", "integer", "double", "logical")) {
    return(NULL)
  }
  if (is.double(a) && (is.infinite(a) || is.nan(a))) {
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
    if (rlang::is_missing(rest[[i]])) NULL else ir_recode_scalar(rest[[i]])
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

# `replace_values(x, old_values ~ new_value, ...)` and
# `replace_when(x, cond ~ new_value, ...)` as one "replace_when" node, whose
# arguments are x, cond1, val1, ..., condN, valN. NULL for any named argument
# with a value (`from=`/`to=`).
ir_parse_replace <- function(expr, env, schema, fn_name) {
  args_raw <- as.list(expr)[-1]
  if (length(args_raw) < 2 || (!is.null(names(args_raw)) && nzchar(names(args_raw)[1]))) {
    return(NULL)
  }
  if (ir_leading_x_empty(args_raw[[1]])) {
    return(NULL)
  }
  x_raw <- args_raw[[1]]
  rest_raw <- args_raw[-1]
  formals <- if (identical(fn_name, "replace_values")) c("from", "to") else character()
  cleaned <- ir_dots_drop_empty(rest_raw, names(rest_raw) %||% rep("", length(rest_raw)), formals)
  if (is.null(cleaned) || any(nzchar(cleaned$names)) || length(cleaned$args) == 0) {
    return(NULL)
  }
  clause_raw <- cleaned$args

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
    if (identical(fn_name, "replace_values")) {
      clause <- ir_parse_value_match(f, x_ir, x_type, env, schema, "replace_values()")
      if (is.null(clause)) {
        return(NULL)
      }
      cond_ir <- clause$cond
      val_ir <- clause$val
    } else {
      if (ir_clause_is_spliced(f)) {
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
    }
    if (!(identical(val_ir$kind, "lit") && ir_is_untyped_na(val_ir))) {
      val_type <- unname(ir_infer_type(val_ir, schema))
      if (identical(x_type, "DICTIONARY32") || identical(val_type, "DICTIONARY32")) {
        return(NULL)  # a factor needs dplyr's labels
      }
      if (identical(x_type, "STRING") != identical(val_type, "STRING")) {
        stop(fn_name, "(): can't convert a replacement value (", val_type,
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
# does not drop NAs from the result. NULL for `size=` with a value or no dots at all.
ir_parse_when_reduce <- function(expr, env, schema, fn_name) {
  dot_raw <- as.list(expr)[-1]
  cleaned <- ir_dots_drop_empty(dot_raw, names(dot_raw) %||% rep("", length(dot_raw)),
                                c("na_rm", "size"))
  if (is.null(cleaned)) {
    return(NULL)
  }
  dot_raw <- cleaned$args
  arg_names <- cleaned$names
  if (!all(arg_names %in% c("", "na_rm"))) {
    return(NULL)
  }

  na_rm_pos <- which(arg_names == "na_rm")  # at most one: the helper rejects a repeat
  na_rm <- FALSE
  if (length(na_rm_pos) == 1) {
    na_rm <- ir_na_flag_value(dot_raw[[na_rm_pos]], env, schema)
    if (is.null(na_rm)) {
      return(NULL)
    }
    dot_raw <- dot_raw[-na_rm_pos]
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

# The arguments written in call `expr`, matched to the formals of `proto` as R
# matches them and named by formal; NULL when they don't match.
ir_match_args <- function(expr, proto) {
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    return(NULL)
  }
  as.list(present)[-1]
}

# A constant whole number, or NULL. (A Period/Duration is numeric, but dplyr's
# error to raise.)
ir_constant_whole <- function(raw_expr, env, schema) {
  got <- ir_eval_constant(raw_expr, env, schema)
  n <- got$value
  if (!got$ok || is_timespan_value(n) || !is.numeric(n) || length(n) != 1 || is.na(n) ||
      n != round(n)) {
    return(NULL)
  }
  n
}

# `lag(x, n = 1L, default = NULL, order_by = NULL)` / `lead(...)`: a
# non-negative whole constant `n` and a constant scalar `default` only.
# `lag(x, order_by = y)` gives the same `meta$order_override` as
# `order_by(y, lag(x))`.
ir_parse_shift_call <- function(expr, env, schema, fn_name) {
  proto <- function(x, n = 1L, default = NULL, order_by = NULL) NULL
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }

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
    n_val <- ir_constant_whole(present_args$n, env, schema)
    if (is.null(n_val) || n_val < 0) {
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
      # (a Period/Duration default is not a plain number)
      if (is_timespan_value(default_val) || !is.atomic(default_val) || length(default_val) != 1) {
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

  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }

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
    n_val <- ir_constant_whole(present_args$n, env, schema)
    if (is.null(n_val) || n_val == 0) {
      return(NULL)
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
# native result. So is a result that is a bare column (`order_by(o, (x))`) or a
# literal: the key is still read, and only a call node can carry that read
# (`meta$order_reads`, which ir_cols() reports).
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
      return(ir_record_order_read(plain, order_ref))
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
    if (!is.atomic(got$value) || length(got$value) != 1L) {
      return(NULL)
    }
    rest[i] <- list(got$value)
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
  if (is.null(call_ir)) {
    return(NULL)
  }
  # The placeholder goes first: `order_by(o, (x + 1L))` parses to a bare
  # column over the placeholder, which is a call once `x + 1L` replaces it.
  if (!is.null(placeholder)) {
    call_ir <- ir_subst_col(call_ir, placeholder, a1_ir)
  }
  # (with_order() evaluates the key whether or not it changes the value)
  ir_record_order_read(call_ir, order_ref)
}

# `ir` with the order key's columns in `meta$order_reads`. A node that can't carry
# `meta` (a column, a literal) is NULL: the call goes to the CPU, with a reason.
ir_record_order_read <- function(ir, order_ref) {
  if (!identical(ir$kind, "call")) {
    fallback_cause(if (identical(ir$kind, "col")) {
      "`order_by()` of a bare column: dplyr still evaluates the order key (`.keep = \"used\"` counts it), which the GPU has no node to record on."
    } else {
      "`order_by()` of a call that is a constant: dplyr permutes it and fails for more than one row, or gives its own result."
    })
    return(NULL)
  }
  ir$meta$order_reads <- unique(c(ir$meta$order_reads, order_ref$col))
  ir
}

# `order_by(order_by, call)`, which dplyr rewrites to
# `with_order(order_by, <head of call>, <args of call>)`. A name with_order()
# would capture (`lag(x, order_by = y)`) makes that call an error: NULL.
ir_parse_order_by_call <- function(expr, env, schema) {
  args <- ir_match_args(expr, function(order_by, call) NULL)
  if (is.null(args[["order_by"]]) || !is.call(args[["call"]])) {
    return(NULL)
  }
  wrapped <- args[["call"]]
  rewritten <- as.call(c(list(as.symbol("with_order"), args[["order_by"]], wrapped[[1]]),
                         as.list(wrapped)[-1]))
  ir_parse_with_order_call(rewritten, env, schema)
}

# `with_order(order_by, fun, x, ...)`: `fun` is a (namespaced) function name, `x`
# and the further arguments are its own.
ir_parse_with_order_call <- function(expr, env, schema) {
  args <- ir_match_args(expr, ir_with_order_proto)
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

# -----------------------------------------------------------------------------
# Rolling windows: roll_mean(x, n, na.rm = FALSE), roll_sum(), roll_min(),
# roll_max(), roll_sd() and roll_median(), and data.table's frollmean() etc. as
# aliases of them. Right-aligned only.
#
# src/ops_rolling.cpp computes them from segmented scans, whose cost doesn't
# grow with the width (cudf's kernel rescans every window, and its STD loses
# accuracy on offset data). roll_native() there leaves all but roll_sd to cudf's
# kernel below a measured crossover width, and min/max of a timestamp or boolean
# at any width. The NA rules on the cudf path, checked against data.table:
#   - na.rm = FALSE: `min_periods = w` over a fixed window of w rows. Both an NA
#     in the window and an incomplete window give NA.
#   - na.rm = TRUE: cudf skips nulls whatever `min_periods` is, but the leading
#     w - 1 rows must still be NA. So the aggregate runs with `min_periods = 1`,
#     and rows whose window holds fewer than w physical rows (a COUNT_ALL pass)
#     are masked.
#   - cudf::grouped_rolling_window() clamps windows at group edges and takes the
#     frame's order as it is; an ungrouped table has one constant key.
#   - cudf has no rolling MEDIAN (no such instantiation in libcudf, 26.10), so
#     window_spec_lowerable() (R/lower.R) sends roll_median() to the CPU, where
#     the exported R function (R/roll.R) runs.
# -----------------------------------------------------------------------------

# roll_mean(x, n, na.rm = FALSE) and its siblings (`fn_name`).
ir_parse_roll_call <- function(expr, env, schema, fn_name) {
  proto <- function(x, n, na.rm = FALSE) NULL
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }
  if (is.null(present_args$x) || is.null(present_args$n)) {
    return(NULL)
  }

  ir_roll_node(fn_name, present_args, env, schema)
}

# data.table::frollmean() and its siblings, as the roll_*() of the same
# aggregate. Only the default `align`, `fill`, `adaptive`, `partial` and
# `give.names` are native. `algo`, `has.nf` and `hasNA` (a separate, older
# argument of data.table's) are performance hints: accepted and ignored.
ir_parse_froll_call <- function(expr, env, schema, dt_fn_name) {
  canonical <- switch(dt_fn_name,
    frollmean = "roll_mean", frollsum = "roll_sum", frollmin = "roll_min",
    frollmax = "roll_max", frollsd = "roll_sd", frollmedian = "roll_median"
  )

  proto <- function(x, n, fill = NA, algo = c("fast", "exact"),
                     align = c("right", "left", "center"), na.rm = FALSE,
                     has.nf = NA, adaptive = FALSE, partial = FALSE,
                     give.names = FALSE, hasNA) NULL
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }
  if (is.null(present_args$x) || is.null(present_args$n)) {
    return(NULL)
  }

  if (!is.null(present_args$align)) {
    align_eval <- ir_eval_constant(present_args$align, env, schema)
    if (!align_eval$ok || !identical(align_eval$value, "right")) {
      return(NULL)
    }
  }
  if (!is.null(present_args$fill)) {
    fill_eval <- ir_eval_constant(present_args$fill, env, schema)
    if (!fill_eval$ok || length(fill_eval$value) != 1 || !is.na(fill_eval$value)) {
      return(NULL)
    }
  }
  # adaptive: a width per row; partial: incomplete windows give a value;
  # give.names: a named list instead of a vector
  for (arg in c("adaptive", "partial", "give.names")) {
    if (!is.null(present_args[[arg]])) {
      flag <- ir_eval_constant(present_args[[arg]], env, schema)
      if (!flag$ok || !isFALSE(flag$value)) {
        return(NULL)
      }
    }
  }

  node <- ir_roll_node(canonical, present_args, env, schema)
  if (is.null(node) || !canonical %in% c("roll_min", "roll_max")) {
    return(node)
  }
  # data.table returns a double for every input; the GPU keeps the input's type
  x_type <- tryCatch(unname(ir_infer_type(node$args[[1]], schema)), error = function(e) NULL)
  if (is.null(x_type)) {
    return(NULL)
  }
  out <- if (identical(x_type, "FLOAT64")) {
    node
  } else if (x_type %in% c("INT32", "BOOL8")) {
    ir_call("cast_float64", list(node))
  } else {
    # a Date or POSIXct is a day or second count there, and an integer64 a double: the CPU's
    fallback_cause(sprintf(
      "`%s()` of this type returns a double in data.table, which the GPU doesn't compute.", dt_fn_name))
    return(NULL)
  }
  if (!isTRUE(node$meta$na_rm)) {
    return(out)
  }
  # With na.rm = TRUE data.table gives +Inf (min) or -Inf (max) for a window of w rows that
  # holds nothing but NA/NaN, where the GPU's aggregate is null. The first w - 1 rows of a
  # group have no complete window and stay NA. (roll_min()/roll_max() keep the null: this is
  # frollmin()/frollmax() only.)
  complete <- ir_call(">=", list(ir_call("row_number", list()), ir_lit_from_r(node$meta$n)))
  ir_call("if_else", list(
    ir_call("&", list(ir_call("is.na", list(out)), complete)),
    ir_lit_from_r(if (identical(canonical, "roll_min")) Inf else -Inf),
    out
  ))
}

# The window node of a rolling call from its matched arguments (`x`, `n`,
# `na.rm`), or NULL.
ir_roll_node <- function(fn_name, present_args, env, schema) {
  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }
  n_value <- ir_constant_count(present_args$n, env, schema)
  if (is.null(n_value)) {
    return(NULL)
  }
  na_rm <- if (is.null(present_args$na.rm)) FALSE else ir_na_flag_value(present_args$na.rm, env, schema)
  if (is.null(na_rm)) {
    return(NULL)
  }
  ir_call(fn_name, list(x_ir), meta = list(n = n_value, na_rm = na_rm))
}

# A constant, positive whole number as an integer, or NULL. (A Period/Duration
# is numeric, but an error in dplyr: the CPU's.)
ir_constant_count <- function(n_expr, env, schema) {
  n <- ir_constant_whole(n_expr, env, schema)
  if (is.null(n) || n < 1) {
    return(NULL)
  }
  as.integer(n)
}

# ntile(x = row_number(), n), rewritten into dplyr's own algorithm over two
# window calls: row_number(x) and the count of non-missing x (n() without `x`).
# `n` must be a constant positive whole number.
ir_parse_ntile <- function(expr, env, schema) {
  proto <- function(x = row_number(), n) NULL
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }

  if (is.null(present_args$n)) {
    return(NULL)
  }
  n_value <- ir_constant_count(present_args$n, env, schema)
  if (is.null(n_value)) {
    return(NULL)
  }
  n_lit <- ir_lit_from_r(n_value)

  x_supplied <- !is.null(present_args$x)

  if (x_supplied) {
    x_ir <- ir_parse_expr(present_args$x, env, schema)
    if (is.null(x_ir)) {
      return(NULL)
    }
    if (ir_is_group_scalar(x_ir)) {
      # one value per group is the only rank, in bin 1 (NA stays NA)
      return(ir_call("if_else", list(
        ir_call("is.na", list(x_ir)), ir_lit(value = NULL, type = "INT32", na = TRUE),
        ir_lit_from_r(1L)
      )))
    }
    rn <- ir_call("row_number", list(x_ir))
    # dplyr counts a NaN as missing, and so does is.na().
    missing_ir <- ir_call("is.na", list(x_ir))
    indicator <- ir_call("if_else", list(missing_ir, ir_lit_from_r(0L), ir_lit_from_r(1L)))
    # (a count of at most one per row: it can't leave the integer range, so a
    # lazy mutate() needn't run at the verb for it, see window_spec_int_sum())
    len <- ir_call("sum", list(indicator), meta = list(counts = TRUE))
  } else {
    rn <- ir_call("row_number", list())
    len <- ir_call("n", list())
  }

  # The chain runs in FLOAT64 and is cast to INT32 once at the end: in INT32
  # every node would pay the overflow check.
  n_larger         <- ir_call("%%", list(len, n_lit))
  size             <- ir_call("/", list(len, n_lit))
  larger_size      <- ir_call("ceil", list(size))
  smaller_size     <- ir_call("floor", list(size))
  larger_threshold <- ir_call("*", list(larger_size, n_larger))

  # (floor(a / b), not `%/%`: a double `%/%` runs R's exact, slower algorithm,
  # which whole numbers don't need)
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

# sum(x) and sum(x, na.rm = <flag>). The window sum gives NA for a group with an
# NA (R's `na.rm = FALSE`); `na.rm = TRUE` sums `coalesce(x, 0)`. (dplyr's
# add_tally(wt = ) always writes the two-argument form.)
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
    return(NULL)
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

# The arguments of `f(x, na.rm = <TRUE/FALSE>)`, written exactly so:
# list(x = <IR>, na_rm = <flag>), or NULL.
ir_parse_x_na_rm <- function(expr, env, schema) {
  args_raw <- as.list(expr)[-1]
  if (!identical(names(args_raw), c("", "na.rm"))) {
    return(NULL)
  }
  x_ir <- ir_parse_expr(args_raw[[1]], env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }
  na_rm <- ir_na_flag_value(args_raw[[2]], env, schema)
  if (is.null(na_rm)) {
    return(NULL)
  }
  list(x = x_ir, na_rm = na_rm)
}

# mean(x, na.rm = <flag>) and median(). `na.rm = TRUE` goes into the window spec
# as `meta$na_rm`; it is native for a Date/POSIXct x, and for mean() of a
# number (which drops NA and NaN; nothing left gives NaN).
ir_parse_mean_median_call <- function(expr, env, schema, fn_name) {
  got <- ir_parse_x_na_rm(expr, env, schema)
  if (is.null(got)) {
    return(NULL)
  }
  x_ir <- got$x
  if (!got$na_rm) {
    return(ir_call(fn_name, list(x_ir)))
  }
  x_type <- tryCatch(unname(ir_infer_type(x_ir, schema)), error = function(e) NA_character_)
  ok <- c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS", if (identical(fn_name, "mean")) c("BOOL8", "INT32", "FLOAT64"))
  if (!x_type %in% ok) {
    return(NULL)
  }
  ir_call(fn_name, list(x_ir), meta = list(na_rm = TRUE))
}

# min(x, na.rm = <flag>) and max(). `na.rm = TRUE` is native for a double: NA
# and NaN are dropped, a group with nothing left gives Inf/-Inf and base R's
# warning (lower_window() signals it, R/minmax-warn.R). An integer or logical x
# is a double in dplyr only when some group has nothing left, so its type
# depends on the data: CPU.
ir_parse_minmax_na_rm_call <- function(expr, env, schema, fn_name) {
  got <- ir_parse_x_na_rm(expr, env, schema)
  if (is.null(got)) {
    return(NULL)
  }
  x_ir <- got$x
  if (!got$na_rm) {
    return(ir_call(fn_name, ir_cast_bool8_first(list(x_ir), schema, "cast_int32")))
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

# The unique columns an IR tree reads, in first-encountered order. (NULL for a
# call without arguments, as unique(unlist(list())).)
ir_cols <- function(ir) {
  if (is.null(ir)) {
    return(character())
  }
  switch(.subset2(ir, "kind"),
    col = .subset2(ir, "name"),
    # (a rewritten length(c_across(..)) is a literal that still reads its
    # operand columns, which .keep = "used"/"unused" must see)
    lit = .subset2(ir, "reads") %||% character(),
    vec = character(),
    call = {
      args <- .subset2(ir, "args")
      # the order columns of an order_by()/order_by = read (see ir_order_cols())
      cols <- c(if (length(args) > 0L) ir_arg_cols(args), ir_order_cols(ir))
      # (unique() of at most one name is that name; no column at all: NULL)
      if (length(cols) <= 1L) cols else unique.default(cols)
    }
  )
}

# The columns a call node reads as an order key and not through `args`: the
# `order_override` of a window, and `order_reads`, the key of an `order_by()` whose
# order can't change the value (`order_by(o, x * 2)`), which dplyr still reads
# (`.keep = "used"`). `meta` is empty on most nodes: one lookup then.
ir_order_cols <- function(node) {
  meta <- .subset2(node, "meta")
  if (length(meta) == 0L) {
    return(NULL)
  }
  c(.subset2(.subset2(meta, "order_override"), "col"), .subset2(meta, "order_reads"))
}

# The columns the arguments of a call read, in order and with repeats: the walk
# of ir_cols() without a vector and an unlist() per call node.
ir_arg_cols <- function(args) {
  out <- NULL
  for (i in seq_along(args)) {
    arg <- .subset2(args, i)
    kind <- .subset2(arg, "kind")
    out <- c(out, if (identical(kind, "col")) {
      .subset2(arg, "name")
    } else if (identical(kind, "call")) {
      c(ir_arg_cols(.subset2(arg, "args")), ir_order_cols(arg))
    } else if (identical(kind, "lit")) {
      .subset2(arg, "reads") %||% character()
    } else if (identical(kind, "vec") || is.null(arg)) {
      character()
    })
  }
  out
}

# Relative evaluation cost of an IR tree (literal 1, column 2, a call 1 plus its
# arguments): reorder_filters() (R/optimizer.R) puts cheaper predicates first.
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

# Does an IR tree hold a checked integer node: a binary `+`, `-` or `*` whose
# operands are all INT32/BOOL8 (a bare NA adopts its sibling's type)? This is
# kind 1 of checked_int_kind() in src/expr_eval.hpp. Such a node can warn "NAs
# produced by integer overflow", and dplyr's warning depends on the rows its
# verb receives, so the optimizer must not change them. `%/%` and `%%` never
# warn. Asked through record_checked_int(), once per record.
#
# The walk visits each node once and stops at the first checked one; a call
# operand is typed as the walk descends into it, so a chain of `+` is not typed
# once per level. A type that can't be inferred counts as checked.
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
# at once when a checked node turns up, else NULL (untyped) or the type. The two
# operands are written out: this runs for every optimized mutate() and filter().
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
            # Inside a typed walk an error fails this node's own type as well,
            # so it is left to the caught walk above, which counts it as
            # checked.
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

# A single type string, else an error, as in ir_infer_type().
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

# Does an IR tree read no column? (ir_cols(), stopping at the first one.)
ir_is_const <- function(ir) {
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
      length(ir_order_cols(ir)) == 0L
    },
    TRUE
  )
}

# Does an IR tree, or any tree of a plain list of them (a call's `$args`:
# ir_extract_windows(), R/window.R), hold a window op (ir_call_registry's
# `window`)?
ir_has_window <- function(ir) {
  if (inherits(ir, "cuplyr_ir")) {
    if (!identical(.subset2(ir, "kind"), "call")) {
      return(FALSE)
    }
    entry <- ir_call_registry[[.subset2(ir, "op")]]
    if (!is.null(entry) && !is.null(entry$window)) {
      return(TRUE)
    }
    ir <- .subset2(ir, "args")
  }
  for (i in seq_along(ir)) {
    arg <- .subset2(ir, i)
    # (a leaf is answered without the call)
    if (inherits(arg, "cuplyr_ir") && !identical(.subset2(arg, "kind"), "call")) {
      next
    }
    if (ir_has_window(arg)) {
      return(TRUE)
    }
  }
  FALSE
}

# Does an IR tree hold a min()/max() with `na.rm = TRUE`
# (ir_parse_minmax_na_rm_call())? Over a group with no value left dplyr's call
# warns, and only mutate() plans that warning: a verb that can't (summarise(),
# reframe(), count()) leaves the call to dplyr.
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

# Return the IR tree with a 0-based column `index` on every `col` node, looked
# up in `schema`. Done at lowering only: projection pushdown moves columns after
# the parse. `pos` is an optional environment of column positions, built once by
# a caller that binds many expressions against one schema.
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

  op <- .subset2(ir, "op")
  # `^` is bound as R's rules (R/pow.R); the raw power inside such an expansion
  # (`meta$raw_pow`) binds as any call
  if (identical(op, "^") && is.null(.subset2(.subset2(ir, "meta"), "raw_pow"))) {
    expanded <- ir_pow_bind(ir, schema, pos)
    if (!is.null(expanded)) {
      return(expanded)
    }
  }
  # plan_window_stages() (R/window.R) replaces a window op by a column reference
  # before a verb's node is built; one that gets here is a verb's bug
  entry <- ir_call_registry[[op]]
  if (!is.null(entry) && !is.null(entry$window)) {
    stop("internal: window op '", op, "' reached lowering", call. = FALSE)
  }

  # a factor column already is its INT32 codes, so factor_codes(f) binds to the
  # column itself (a comparison on it stays one cudf AST kernel)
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

# A column node of a non-equi join condition, tagged with its table: `side` 0L
# (left, x) or 1L (right, y). A self-join has two identical schemas, so a name
# can't say which side it is on. join_cond_ir_from_spec() (R/join.R) knows, from
# the join_by() spec.
ir_col_join <- function(name, side) {
  node <- ir_col(name)
  node$side <- as.integer(side)
  node
}

# ir_bind() for a non-equi join condition: each `col` node is looked up in the
# schema of its `side` (ir_col_join()).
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

  # a call: a condition is comparisons of columns folded with `&`, never a
  # literal (join_by() rejects one)
  ir$args <- lapply(ir$args, ir_bind_join, left_schema = left_schema, right_schema = right_schema)
  ir
}

# Where may a factor stay on the GPU? The GPU holds only a factor's integer
# codes, while R works through its labels. A factor operand is a DICTIONARY32
# column, or a DICTIONARY32 `lit`/`vec` node (a factor value from the
# environment). It may stay only
#
# 1. as a bare column reference (a copy, a key, a sort key on its own);
# 2. directly inside is.na() / n_distinct();
# 3. as the column of factor_codes()/factor_labels() (what the parse hooks make of
#    a label comparison or `as.character(f)`);
# 4. as both operands of `==`/`!=` when both are factor columns with identical
#    level vectors (labels, order and `ordered` flag); `<`/`<=`/`>`/`>=` need both
#    ordered as well. (Not `%in%`: the GPU's only takes a literal set.)
#
# Anything else needs dplyr's labels, warnings and errors: the CPU. Returns
# "none" (no factor operand outside these places), "bare" (the root is a bare
# factor column) or "cpu". One bottom-up pass: a node's status comes from its
# children's, IR nodes in `meta` (lag()'s `default`) included.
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

# The GPU type of an IR node's value: a column's from `schema`, a call's from
# its registry entry's `type` function (ir_call_type()).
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
    # A bare NA is a logical (`mutate(y = NA)`). Inside a call it adopts a
    # sibling's type instead: ir_call_type().
    type <- .subset2(ir, "type")
    if (is.null(type)) {
      return("BOOL8")
    }
    # (both literal checks return at once unless the literal is a Date or
    # POSIXct value or a Period/Duration/difftime object)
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

# The rule for a call with an INT64 (integer64) argument. Native: the ops below,
# the six comparisons against INT64/INT32 operands (ir_int64_retype_cmp() has
# already retyped a whole double literal; bit64 truncates any other double
# instead of comparing as one), lag()/lead() and `%in%`. Everything else runs on
# the CPU with bit64's overflow, truncation and ordering rules, and the result
# re-uploads exactly. A call with a timestamp operand is
# ir_check_ts_operands()'s: it carries an internal INT64 literal for POSIXct
# shifts.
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
    # a default that is an integer64 or an integer value fills exactly
    default <- .subset2(.subset2(ir, "meta"), "default")
    is.null(default) || isTRUE(.subset2(default, "na")) ||
      .subset2(default, "type") %in% c("INT64", "INT32")
  } else if (op == "%in%") {
    # an integer64 x against an integer64 or integer table (an NA in the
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

# `int64_col == 5`: bit64 compares a whole double in integer64, so the literal
# becomes an INT64 one and the comparison stays exact. Any other double operand
# makes ir_check_int64_operands() send the call to the CPU. `args` are the two
# parsed operands of a comparison.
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

# The type of call node `ir` (registry entry `entry`) from the types of its
# arguments, in order, and which of them are bare untyped NA literals. Signals
# the argument types the GPU can't compute like dplyr. Shared by ir_infer_type()
# and ir_checked_walk(), which types each subtree once.
ir_call_type <- function(ir, entry, arg_types, is_isolated_na) {
  args <- .subset2(ir, "args")
  op <- .subset2(ir, "op")
  # A bare NA takes a sibling's type (`1L + NA` is an integer), as
  # resolve_static_type() does in src/expr_eval.hpp.
  if (!is.null(nms <- names(args))) {
    names(arg_types) <- nms
  }
  if (any(is_isolated_na) && !all(is_isolated_na)) {
    arg_types[is_isolated_na] <- arg_types[!is_isolated_na][1]
  }

  if (any(match(arg_types, cuplyr_timestamp_types, 0L) > 0L)) {
    ir_check_ts_operands(ir, arg_types)
  }
  if (match("INT64", arg_types, 0L) > 0L) {
    ir_check_int64_operands(ir, arg_types)
  }
  if (match(op, ir_native_arg_op_names, 0L) > 0L ||
        (match(op, ir_string_checked_ops, 0L) > 0L && match("STRING", arg_types, 0L) > 0L)) {
    ir_check_type_operands(ir, arg_types)
  }

  entry$type(arg_types)
}

# The time zone of an IR node's value, as stored in `schema$tz`: a name, ""
# (local) or NA (no tzone attribute). Only meaningful for a POSIXct; "UTC" for
# anything else.
ir_infer_tz <- function(ir, schema) {
  ir_tz_of(ir, schema) %||% "UTC"
}

# The native lubridate rounding ops, "<fn>_date_<unit>" (built by
# ir_parse_lubridate_rounding()).
ir_round_ops <- as.vector(outer(
  c("floor_date", "ceiling_date", "round_date"),
  c("second", "minute", "hour", "day", "week"),
  paste, sep = "_"
))

# How each POSIXct-valued op gets its zone (checked against dplyr 1.2 / vctrs
# 0.7 for local, absent, UTC and New York operands). `x` is the first argument.
#
# - `x`: the result has `x`'s type (values cast to it, or a slice of it), so
#   `x`'s zone, an absent one becoming "".
# - `common`: vctrs' common type of the value operands in order (tz_fold()), then
#   absent becomes "".
# - `as_is`: `x`'s zone attribute untouched, an absent one stays absent. A Date is
#   UTC midnight.
# - `round_date`: timechange::time_round() takes lubridate's tz(), so a local or
#   absent zone comes back as the session zone's name (floor_date() and
#   ceiling_date() keep "").
#
# An op not listed goes to the CPU: unary `-`, abs(), cummax() and cummin() of a
# POSIXct are errors in R.
ir_tz_rules <- list(
  x = c("na_if", "replace_when", "lag", "lead", "first", "last", "nth",
        "min", "max", "mean", "median", "roll_min", "roll_max",
        grep("^(floor|ceiling)_date_", ir_round_ops, value = TRUE)),
  common = c("if_else", "case_when", "coalesce"),
  as_is = c("ts_add_us", "ts_sub_us", "as_posixct"),
  round_date = grep("^round_date_", ir_round_ops, value = TRUE)
)

# The value operands of a `common` op, in fold order.
ir_tz_value_args <- function(ir) {
  args <- ir$args
  n <- length(args)
  switch(ir$op,
    if_else = args[-1],                                 # true, false, missing
    case_when = args[c(seq(2L, n - 1L, by = 2L), n)],   # val_1, ..., default
    args                                                # coalesce
  )
}

# NULL when `ir` is not POSIXct-valued, else its zone.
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
    return(tz_localize(ir_tz_of(ir$args[[1]], schema) %||% "UTC"))
  }
  if (op %in% ir_tz_rules$common) {
    zone <- NULL
    for (arg in ir_tz_value_args(ir)) {
      zone <- tz_fold(zone, ir_tz_of(arg, schema))
    }
    return(tz_localize(zone %||% "UTC"))
  }
  if (op %in% ir_tz_rules$as_is) {
    return(ir_tz_of(ir$args[[1]], schema) %||% "UTC")
  }
  if (op %in% ir_tz_rules$round_date) {
    zone <- ir_tz_of(ir$args[[1]], schema) %||% "UTC"
    return(if (is.na(zone) || !nzchar(zone)) session_tz() else zone)
  }
  stop_timestamp_needs_cpu(
    op, "() on a POSIXct value: no time zone rule on the GPU path."
  )
}

# Run ir_tz_of() over every call of a parsed expression, so an op without a zone
# rule (ir_tz_rules) sends the whole expression to the CPU at parse time. A
# no-op without a POSIXct column in the schema: constant subtrees are folded in
# R.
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

# The labels of a bare factor column node. NULL (the callers then keep the plain
# node, which ir_factor_rule() sends to the CPU) for any other node, for
# duplicated schema names (the levels can't be told apart), unknown levels, or
# an NA level, which is lost on upload.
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

# The label a comparison operand stands for, as list(label = <chr1>): a length-1
# STRING literal (NA_character_ included) or, with `allow_na`, the bare logical
# NA. NULL for anything else.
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

# The parse hook of ==, !=, <, <=, >, >=. A bare factor column against a STRING
# label becomes a comparison of INT32 codes against the label's level position,
# keeping the operand order. A label that is not a level matches no code: 0L for
# ==/!= (FALSE / TRUE, NA rows stay NA), NA for the ordering ops (NA everywhere,
# no warning, as in base R's Ops.ordered); an NA label gives an NA code either
# way. The ordering ops are rewritten for an ordered factor only: for an
# unordered one R's "not meaningful for factors" warning comes from the CPU.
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
    new_args[[f_pos]] <- ir_call("factor_codes", list(args[[f_pos]]))
    new_args[[3L - f_pos]] <- code
    ir_call(op, new_args)
  }
}

# The parse hook of %in%. A bare factor column against a set of labels (a STRING
# literal/vector, the bare NA, an empty vector, or a factor value, whose labels
# are matched, as in base R's match()) becomes `codes %in% positions`.
# Non-levels drop out of the set; an NA in it matches the NA codes. Everything
# else (a number set, a factor on the right) keeps the plain node.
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
  ir_call("%in%", list(ir_call("factor_codes", list(args[[1]])), codes))
}

# TRUE iff every string in `x` reaches the GPU as UTF-8. Strings are uploaded as
# their raw bytes and compared bytewise there, so a latin1/bytes string
# (read.csv(encoding = "latin1")) would never equal a UTF-8 one, while dplyr
# translates both. An unmarked ("unknown", native encoding) string counts when
# it is ASCII, or valid UTF-8 in a UTF-8 session.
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

# Does a factor_labels call occur anywhere in `node` (call arguments and IR
# nodes in `meta`)?
ir_has_factor_labels <- function(node) {
  if (!identical(.subset2(node, "kind"), "call")) {
    return(FALSE)
  }
  if (identical(.subset2(node, "op"), "factor_labels")) {
    return(TRUE)
  }
  args <- .subset2(node, "args")
  for (i in seq_along(args)) {
    arg <- .subset2(args, i)
    # (a leaf is answered without the call)
    if (identical(.subset2(arg, "kind"), "call") && ir_has_factor_labels(arg)) {
      return(TRUE)
    }
  }
  for (m in .subset2(node, "meta")) {
    if (is.list(m) && !is.null(m$kind) && ir_has_factor_labels(m)) {
      return(TRUE)
    }
  }
  FALSE
}

# TRUE iff `ir` decodes factor labels (always UTF-8, checked by
# ir_parse_factor_conversion()) and also holds a string literal that isn't UTF-8
# (`as.character(f) == lit` with a latin1 `lit`): the GPU would compare the two
# encodings and never match.
ir_decode_meets_non_utf8 <- function(ir) {
  if (!ir_has_factor_labels(ir)) {
    return(FALSE)
  }
  strings <- list()
  walk <- function(node) {
    if (identical(node$kind, "call")) {
      lapply(node$args, walk)
      # IR operands held in meta (lag()'s `default`), as ir_factor_rule() visits
      lapply(Filter(function(m) is.list(m) && !is.null(m$kind), node$meta), walk)
    } else if (identical(node$kind, "lit") && is.character(node$value)) {
      strings[[length(strings) + 1L]] <<- node$value
    }
    invisible()
  }
  walk(ir)
  !ir_strings_are_utf8(unlist(strings))
}

# as.character()/as.integer()/as.numeric()/as.double() of a bare factor column
# (a symbol or `.data$f`): its labels, its codes, or its codes as a double. NULL
# for any other call, which is then parsed as one without a registry entry (a
# constant argument folds, a column argument falls back).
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
    as.integer = ir_call("factor_codes", list(col)),
    ir_call("cast_float64", list(ir_call("factor_codes", list(col))))
  )
}

# The parse hook of xor(): it lowers to NOT_EQUAL, which needs BOOL8 operands,
# but R coerces numbers and strings. Anything not logical on both sides is
# dplyr's.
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
# logical is a double (and cudf's round and ABS reject a BOOL8 column). The
# parse hooks of those ops cast a BOOL8 first argument, so the node's type and
# the evaluated column are R's. summarise()'s own max()/min() don't come here:
# make_aggregation() casts them.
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

# The parse hook of abs(), min() and max(): a logical argument is an integer.
# (dplyr's min()/max() of an integer over an empty group is a double. That is
# the dot's type, not its arithmetic, so the call stays integer here and the
# verb casts the dot's root: minmax_dot_root(), R/minmax-warn.R.)
ir_parse_bool8_int <- function(op) {
  force(op)
  function(args, schema) {
    ir_call(op, ir_cast_bool8_first(args, schema, "cast_int32"))
  }
}

# The type a dot has in dplyr when every min()/max() over an INT32 argument that
# can meet an empty group is a double: ir_infer_type() with those calls typed
# FLOAT64. (A call over a group scalar, `max(n())`, never meets an empty
# vector.) It types the IR the parser built; a second parse would evaluate a
# column-free `runif(1)` again. The amount of a Date shift is left alone: the
# result is a Date anyway.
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

# The R value of a column-free IR subtree of literals and pure ops (`-1`,
# `1 + 1`), or `ok = FALSE`. Unlike ir_fold_literal_call() it also evaluates a
# unary minus.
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

# The parse hook of round(). The GPU rule is R's for a constant `digits`, so the
# second argument must be one non-NA number, passed on as a FLOAT64 literal (the
# handler applies `floor(digits + 0.5)` itself). Anything else gets dplyr's
# value or error on the CPU.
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

# The parse hook of "+" and "-". A Date shifted by a whole number of days
# becomes a date_add_days/date_sub_days node; every other timestamp shape dplyr
# can compute goes to the CPU: a fractional/NA/double shift, `ts - ts` (a
# difftime) and a unary sign (base R errors on a unary minus). Shapes base R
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
      return(plain)   # POSIXct: CPU, but see ir_posixct_shift()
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

# The operand of a native floor_date()/ceiling_date()/round_date() may be a
# POSIXct shifted by a whole-number literal of seconds (`floor_date(t + 3600,
# "hour")`). Elsewhere `t +/- n` is the CPU's: a bare shift shows whether its
# tzone attribute is absent or "", the rounded result doesn't.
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

# Cheap pre-check for ir_parse_ts_arith(): the Date shift can only be built when
# the schema has a timestamp column or an argument is a timestamp literal. Saves
# typing whole subtrees again for every `x1 + x2 + ...` step. A timestamp buried
# deeper (`(as.Date(lit) + n) + 1L`) keeps the plain node, which is correct,
# just not native: the type inference makes every CPU decision of the hook as
# well.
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

# The parse hook of as.Date() (`op` "as_date") and as.POSIXct() ("as_posixct"):
# a timestamp column becomes the native cast, a literal is converted in R.
# Anything else (a STRING or numeric column, a computed value) is the CPU's.
ir_parse_as_timestamp <- function(op, convert) {
  force(op)
  force(convert)
  function(args, schema) {
    x <- args[[1]]
    if (identical(x$kind, "col")) {
      if (unname(ir_infer_type(x, schema)) %in% cuplyr_timestamp_types) {
        return(ir_call(op, list(x)))
      }
      return(NULL)
    }
    if (identical(x$kind, "lit")) {
      val <- if (isTRUE(x$na)) NA else x$value
      return(ir_lit_from_r(convert(val)))
    }
    NULL
  }
}

# TRUE iff the node's type is a timestamp (Date/POSIXct).
ir_type_is_timestamp <- function(ir, schema) {
  type <- tryCatch(ir_infer_type(ir, schema), error = function(e) NA_character_)
  unname(type) %in% cuplyr_timestamp_types
}

# The ops the GPU computes like R when an argument is a timestamp
# (Date/POSIXct). ir_check_ts_operands() sends every other op with a timestamp
# argument to the CPU, where dplyr gives its result or its error: the math
# functions (round() keeps a Date in R, floor()/abs()/... error), cumulative
# functions, sum/sd/var, near(), the string functions (R formats the Date
# first), roll_mean/sum/sd/median.
#
# Listed ops still check their own argument mixes: `+`/`-` (ir_parse_ts_arith(),
# infer_mutate_output_type()), the comparisons and `%in%`
# (ir_check_ts_operands()), if_else()/case_when()/coalesce() (ir_unify_types()),
# na_if()/replace_when() (ir_check_cast_to_x()), as.Date()/as.POSIXct() (their
# hooks), and POSIXct-valued ops (ir_check_tz_rules()).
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

# The timestamp rule of ir_infer_type(), run on every call node with its
# argument types (bare NAs already resolved to a sibling's type). Signals
# `cuplyr_timestamp_needs_cpu` for a timestamp argument of an op outside
# ir_ts_native_ops, and for the argument mixes below. Literal values are checked
# on their own (ir_check_ts_lit()). ir_parse_quo() types the whole tree, so this
# covers every way a node gets built, desugared ones included.
ir_check_ts_operands <- function(ir, arg_types) {
  # A timestamp mean()/median() is only native as a whole value: the aggregate
  # is rounded to the column type, and inside another expression (`t >=
  # mean(t)`) it must stay unrounded.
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
  # timestamp is nested (`-(as.Date(lit) + n)` without a Date column), and the
  # type functions would give a unary sign the Date type or call `d + NA` a
  # "Date + Date"
  if (op %in% c("+", "-")) {
    if (length(arg_types) == 1L) {
      stop_timestamp_needs_cpu("unary ", op, " on a timestamp: not on the GPU.")
    }
    if (any(vapply(ir$args, function(a) identical(a$kind, "lit") && isTRUE(a$na), logical(1)))) {
      stop_timestamp_needs_cpu("a timestamp shifted by NA: not on the GPU.")
    }
  }
  if (identical(op, "%in%")) {
    # Native against a set literal of the same timestamp type (a POSIXct set
    # compares instants whatever its tzone). Any other mix is match() on raw
    # numbers or strings.
    if (length(arg_types) != 2L || length(unique(unname(arg_types))) != 1L ||
        !identical(ir$args[[2]]$kind, "lit")) {
      stop_timestamp_needs_cpu("%in% of a timestamp and a different type: not on the GPU.")
    }
  }
  if (op %in% c("==", "!=", "<", "<=", ">", ">=")) {
    # The same timestamp type on both sides: with a number or string the GPU
    # truncates the literal or has no such comparison, and R compares a Date and
    # a POSIXct as raw numbers, with a warning. A plain numeric NA/NaN gives NA
    # either way; a classed one (NA_integer64_, a Date NA) has its own Ops
    # method.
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

# The literal half of the timestamp rule, run by ir_infer_type() on every
# literal (and by ir_parse_shift_call() on a lag()/lead() `default`, which sits
# in `meta`). build_scalar() truncates a Date literal to an int32 count of days,
# but an R Date can hold a fraction (seq(a, b, length.out = k), mean() of
# Dates): `d >= 19724.5` would become `d >= 19724`. So one with a non-whole or
# out-of-range value is the CPU's. A POSIXct literal is rounded to microseconds
# exactly as the columns it meets, so only an infinite one, or one beyond int64
# microseconds, is. NA is fine.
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

# Is `v` a lubridate Period/Duration/Interval or a base difftime? Their numeric
# payload is not what R computes with (`x + days(1)` errors, `x < days(1)`
# compares with the Period's lubridate value), so a literal of one is the CPU's
# anywhere.
is_timespan_value <- function(v) {
  (isS4(v) || inherits(v, "difftime")) &&
    any(vapply(c("Period", "Duration", "Interval", "difftime"),
               function(cl) inherits(v, cl), logical(1)))
}

# Signals the CPU for such a literal; ir_infer_type() asks for every one it
# types.
ir_check_timespan_lit <- function(value) {
  if (is_timespan_value(value)) {
    stop_type_needs_cpu("a ", class(value)[1], " value outside Date/POSIXct arithmetic: not on the GPU.")
  }
  invisible()
}

# For each reducer/window op (and `!`, round()), the GPU types of its first
# argument that give dplyr's result natively; any other of ir_gated_types goes to
# the CPU, where dplyr gives its result, warning or error. An op not named here
# is not judged, nor is a
# DICTIONARY32 (ir_factor_rule()) or a timestamp (ir_check_ts_operands()).
# - integer64 reducers and windows run through bit64;
# - median() of an INT32/BOOL8 is an integer or a double depending on each group's
#   count, which a lazy plan can't type;
# - cummax()/cummin() of a BOOL8 are integers in R, the GPU keeps BOOL8;
# - min()/max() of a STRING follow the session collation (ir_type_gate());
# - `!` and round() of a STRING are errors in R.
ir_native_arg_types <- local({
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
      "!" = num,
      round = num
    )
  )
})

# The ops ir_check_type_operands() judges: those of ir_native_arg_types, and the
# comparisons, `%in%`, math functions and arithmetic operators when an argument
# is a STRING.
ir_native_arg_op_names <- names(ir_native_arg_types)
ir_string_math_ops <- c("sqrt", "log", "exp", "abs", "floor", "ceil", "sin", "cos", "tan",
                        "+", "-", "*", "/", "^", "%%", "%/%")
ir_string_checked_ops <- c("==", "!=", "<", "<=", ">", ">=", "%in%", ir_string_math_ops)

# Ops that take a STRING natively only under a byte-order collation.
ir_collated_ops <- c("min", "max", "<", "<=", ">", ">=")

ir_gated_types <- c("STRING", "BOOL8", "INT32", "INT64", "FLOAT64")

# TRUE iff `op` may run on the GPU with a value argument of GPU type `type`.
# `c_order` marks a comparison dplyr makes with vctrs (between()), which is byte
# order whatever the session collation.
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

# The type rule of ir_infer_type(), run on a call node with its argument types
# (bare NAs already resolved to a sibling's type). Signals
# `cuplyr_type_needs_cpu` for an op of ir_native_arg_types whose first argument
# type isn't listed; a math function or arithmetic operator of a STRING; a
# comparison or `%in%` of a STRING with a number or logical (dplyr compares as
# character); an ordering comparison of strings outside a byte-order collation.
ir_check_type_operands <- function(ir, arg_types) {
  op <- ir$op
  types <- unname(arg_types)
  if (op %in% names(ir_native_arg_types)) {
    if (length(types) >= 1L && !ir_type_gate(op, types[1])) {
      stop_type_needs_cpu(op, "() of a ", types[1], ": not on the GPU.")
    }
    return(invisible())
  }
  # base R's "non-numeric argument" error, which dplyr wraps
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
  # a factor operand is ir_factor_rule()'s, whatever the session collation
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

# Type functions shared by registry entries.
type_arith_op <- function(op) {
  force(op)
  function(arg_types) {
    type <- ir_numeric_arith_type(arg_types)
    if (is.null(type)) infer_mutate_output_type(op, arg_types, NULL) else type
  }
}
# Rule 5 of infer_mutate_output_type() (R/ast.R) for operands that are all plain
# numbers, which no earlier rule rejects: FLOAT64 if any is, else INT64 if any
# is, else INT32. NULL for any other mix.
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
type_string <- function(arg_types) "STRING"
type_arg1 <- function(arg_types) arg_types[1]
# mean()/median() of a Date/POSIXct is that timestamp type (computed on the
# integer representation), a double otherwise.
type_mean_median <- function(arg_types) ts_mean_type(arg_types[1])
ts_mean_type <- function(input_type) {
  input_type <- unname(input_type)
  if (length(input_type) == 1L && input_type %in% c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS")) {
    return(input_type)
  }
  "FLOAT64"
}

# cudf's timestamp granularities.
cuplyr_timestamp_types <- c("TIMESTAMP_DAYS", "TIMESTAMP_SECONDS",
                            "TIMESTAMP_MILLISECONDS", "TIMESTAMP_MICROSECONDS",
                            "TIMESTAMP_NANOSECONDS")

# The window sum of an integer or logical is an integer, as in dplyr. The GPU
# total is INT64; gpu_window() flags an overflow, and the caller handles it
# (mutate() reruns the call on the CPU; a lazy table runs an INT32 sum at the
# verb and plans only a BOOL8 one, which raises `cuplyr_error_sum_overflow`).
type_window_int_sum <- function(arg_types) {
  if (arg_types[1] %in% c("INT32", "BOOL8")) "INT32" else "FLOAT64"
}

# abs() keeps its argument's type, except that a logical gives an integer.
type_abs <- function(arg_types) {
  if (identical(arg_types[1], "BOOL8")) "INT32" else arg_types[1]
}

# Unary `-x` keeps the argument's type, `x - y` promotes as `+` does.
type_minus <- function(arg_types) {
  if (length(arg_types) == 1) {
    return(arg_types[1])
  }
  type <- ir_numeric_arith_type(arg_types)
  if (is.null(type)) infer_mutate_output_type("-", arg_types, NULL) else type
}

# if_else(), case_when() and coalesce() give their value arguments vctrs' common
# type: numbers promote freely (`if_else(cond, 1L, 2.5)` is a double), a STRING
# only goes with a STRING. The rank orders the types that promote.
ir_value_type_rank <- c(BOOL8 = 1L, INT32 = 2L, INT64 = 3L, FLOAT64 = 4L)

# Signal a type error caused by a factor operand (the arguments are message
# pieces). The GPU can't combine a DICTIONARY32 with anything else, but dplyr
# can (vctrs makes `factor` + `character` a character), so it is not a user
# error: ir_parse_quo() turns the class into NULL (CPU). Outside a parse it is a
# plain error.
stop_factor_needs_cpu <- function(...) {
  stop(structure(
    class = c("cuplyr_factor_needs_cpu", "error", "condition"),
    list(message = paste0(...), call = NULL)
  ))
}

# The same for a timestamp operand: `t + 3600`, or a Date mixed with a POSIXct
# in if_else(), is valid R that the GPU engine can't compute. A subclass,
# because ir_parse_quo()'s own type check acts on this class and
# `cuplyr_type_needs_cpu` only: a factor expression has to come back as IR for
# ir_factor_rule().
stop_timestamp_needs_cpu <- function(...) {
  stop(structure(
    class = c("cuplyr_timestamp_needs_cpu", "cuplyr_factor_needs_cpu", "error", "condition"),
    list(message = paste0(...), call = NULL)
  ))
}

# The same for a type combination the GPU does not compute like dplyr: what
# ir_check_type_operands() and ir_check_int64_operands() reject, a
# Period/Duration value, values vctrs can't combine, a condition that isn't
# logical.
stop_type_needs_cpu <- function(...) {
  stop(structure(
    class = c("cuplyr_type_needs_cpu", "cuplyr_factor_needs_cpu", "error", "condition"),
    list(message = paste0(...), call = NULL)
  ))
}

# The common type of the value arguments of `op_name`, from their GPU types (no
# bare NA left among them, see ir_resolve_value_nas()).
ir_unify_types <- function(types, op_name) {
  uniq <- unique(types)
  if (length(uniq) == 0) {
    return("BOOL8")
  }
  if (length(uniq) == 1) {
    return(uniq)
  }

  # dplyr may well combine these (a factor with a string; a Date with a POSIXct,
  # cast to local midnight), or vctrs raises its own error: the CPU either way
  fail <- if ("DICTIONARY32" %in% uniq) {
    stop_factor_needs_cpu
  } else if (any(uniq %in% cuplyr_timestamp_types)) {
    stop_timestamp_needs_cpu
  } else {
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
# logical vector"), raised on the CPU route.
type_if_else <- function(arg_types) {
  if (arg_types[[1L]] != "BOOL8") {
    stop_type_needs_cpu("an `if_else()` condition of type ", arg_types[[1L]], " (dplyr requires a logical one)")
  }
  ir_unify_types(arg_types[-1], "if_else")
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

# na_if() keeps `x`'s type (`na_if(1:3, 2)` is an integer): `y` is only compared
# with.
type_na_if <- function(arg_types) {
  ir_check_cast_to_x(arg_types, "na_if")
  arg_types[1]
}

# Give each bare untyped NA among the value arguments of if_else()/case_when()/
# coalesce()/na_if() the type of the first other one, or BOOL8 when all are bare
# NAs (vctrs: an unspecified common type is logical). `nodes` never holds a
# condition: ir_call_type() adopts the type of a call's first typed argument,
# which for if_else() is the condition. A typed NA (NA_character_) keeps its
# type, as in dplyr.
ir_resolve_value_nas <- function(nodes, schema) {
  is_isolated_na <- vapply(nodes, function(n) {
    identical(n$kind, "lit") && isTRUE(n$na) && is.null(n$type)
  }, logical(1))

  if (!any(is_isolated_na)) {
    return(nodes)
  }
  if (all(is_isolated_na)) {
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
# Hooks that rewrite a call into plain ops over window ops. R/window.R
# (ir_extract_windows(), plan_window_stages()) takes those out later, nested
# ones included. The formulas were checked against dplyr 1.2.1. A hook tests
# ir_is_group_scalar() on its argument BEFORE it builds window calls, or the
# row_number() or n() it adds would be split from the call it belongs to.
# -----------------------------------------------------------------------------

# cummean(x) is `cumsum(x) / row_number()`: cumsum() already gives NA from the
# first NA on, as dplyr does.
ir_parse_cummean <- function(args, schema) {
  x <- args[[1]]
  # (checked here: the calls below no longer name the op, and `x + 0` would give
  # a STRING an arithmetic error where dplyr coerces it)
  x_type <- unname(ir_infer_type(x, schema))
  if (!ir_type_gate("cummean", x_type)) {
    stop_type_needs_cpu("cummean() of a ", x_type, ": not on the GPU.")
  }
  # a one-value-per-group argument is its own running mean
  if (ir_is_group_scalar(x)) {
    return(if (identical(x_type, "FLOAT64")) x else ir_call("cast_float64", list(x)))
  }
  # dplyr accumulates in double: an integer/logical argument must not go through
  # the overflow-checked integer cumsum
  if (!identical(x_type, "FLOAT64")) {
    x <- ir_call("+", list(x, ir_lit_from_r(0)))
  }
  ir_call("/", list(ir_call("cumsum", list(x)), ir_call("row_number", list())))
}

# cumall(x) and cumany(x) are cummin() and cummax() (`scan_op`) over the
# encoding FALSE = 0, NA = 1, TRUE = 2, decoded back to a logical: cumall(c(T,
# NA, T, F, T)) is T, NA, NA, F, F.
ir_parse_cumall_cumany <- function(args, schema, scan_op) {
  x <- args[[1]]
  # The encoding only takes a logical x; dplyr accepts any type.
  x_type <- tryCatch(unname(ir_infer_type(x, schema)), error = function(e) NA_character_)
  fn_name <- if (scan_op == "cummin") "cumall" else "cumany"
  if (!is.na(x_type) && !ir_type_gate(fn_name, x_type)) {
    stop_type_needs_cpu(fn_name, "() of a ", x_type, ": not on the GPU.")
  }
  if (ir_is_group_scalar(x)) {
    return(x)  # a running all/any of one value is that value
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

# consecutive_id(x) is
#   cumsum(if_else(row_number() == 1L, 1L, if_else(<same as lag(x)>, 0L, 1L)))
# where two NA in a row are the same value: consecutive_id(c(1, NA, NA, 2)) is
# 1, 2, 2, 3. Several columns fail the arity check: CPU.
ir_parse_consecutive_id <- function(args, schema) {
  x <- args[[1]]
  if (ir_is_group_scalar(x)) {
    return(ir_tied_const(x, ir_lit_from_r(1L)))  # one value is one run
  }
  lx <- ir_call("lag", list(x), meta = list(n = 1L, default = NULL))
  rn <- ir_call("row_number", list())

  equal_prev <- ir_call("coalesce", list(ir_call("==", list(x, lx)), ir_lit_from_r(FALSE)))
  x_type <- tryCatch(unname(ir_infer_type(x, schema)), error = function(e) NA_character_)
  same_as_prev <- if (identical(x_type, "FLOAT64")) {
    # vctrs keeps NaN and NA apart (a NaN next to an NA starts a new run), while
    # is.na() is TRUE for both: test "both NaN" and "both NA, not NaN"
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
# Base R string functions. Each parser matches the arguments as R does, against
# the function's real signature. An argument the GPU has no form for sends the
# call to the CPU as soon as it is written, whatever its value; `pattern`,
# `start`, `which`, `sep` etc. must be constants (ir_eval_constant()), never
# columns; and `x` must be a STRING.
# -----------------------------------------------------------------------------

# (unname(): a column's type comes back named, which identical() compares)
ir_is_string_type <- function(ir_node, schema) {
  identical(unname(ir_infer_type(ir_node, schema)), "STRING")
}

# Parse an argument that must be a STRING; NULL (the CPU) for any other type.
ir_parse_string <- function(raw_expr, env, schema) {
  ir <- ir_parse_expr(raw_expr, env, schema)
  if (is.null(ir) || !ir_is_string_type(ir, schema)) {
    return(NULL)
  }
  ir
}

# The value of an argument that must be one constant, non-NA string, or NULL.
ir_constant_string <- function(raw_expr, env, schema) {
  got <- ir_eval_constant(raw_expr, env, schema)
  value <- got$value
  if (!got$ok || !is.character(value) || length(value) != 1L || is.na(value)) {
    return(NULL)
  }
  value
}

# The `fixed` argument of grepl()/sub()/gsub(): FALSE when absent, or NULL unless it is one
# non-NA logical constant. (Not ir_na_flag_value(): that gives up on a column reference
# before the evaluation can record why the call goes to the CPU.)
ir_constant_fixed <- function(raw_expr, env, schema) {
  if (is.null(raw_expr)) {
    return(FALSE)
  }
  evaluated <- ir_eval_constant(raw_expr, env, schema)
  value <- evaluated$value
  if (!evaluated$ok || !is.logical(value) || length(value) != 1L || is.na(value)) {
    return(NULL)
  }
  value
}

# The parse hook of toupper()/tolower(): any other type is the CPU's.
ir_parse_string_op <- function(op) {
  force(op)
  function(args, schema) {
    if (!ir_is_string_type(args[[1]], schema)) {
      return(NULL)
    }
    ir_call(op, args)
  }
}

# nchar(x, type = "chars"): cudf's count_characters() counts code points, and
# has no byte count or display width.
ir_parse_nchar <- function(expr, env, schema) {
  proto <- function(x, type = "chars", allowNA = FALSE, keepNA = NA) NULL
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }

  if (ir_arg_supplied(present_args, "allowNA") || ir_arg_supplied(present_args, "keepNA")) {
    return(NULL)
  }
  if (ir_arg_supplied(present_args, "type")) {
    type_eval <- ir_eval_constant(present_args$type, env, schema)
    if (!type_eval$ok || !identical(type_eval$value, "chars")) {
      return(NULL)
    }
  }
  if (is.null(present_args$x)) {
    return(NULL)
  }

  x_ir <- ir_parse_string(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }

  ir_call("nchar", list(x_ir))
}

# substr(x, start, stop), from R's 1-based [start, stop] to slice_strings()'s
# 0-based [start, stop), with R's clamping: a `start` below 1 is 1 before the
# shift (`substr("hello", -2, 3)` is "hel"), and a `stop` before `start` gives
# "" (never a negative position).
ir_parse_substr <- function(expr, env, schema) {
  proto <- function(x, start, stop) NULL
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }
  if (is.null(present_args$x) || is.null(present_args$start) || is.null(present_args$stop)) {
    return(NULL)
  }

  x_ir <- ir_parse_string(present_args$x, env, schema)
  if (is.null(x_ir)) {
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

# trimws(x, which = "both") with the default `whitespace`, which is what cudf's
# strip() removes by default.
ir_parse_trimws <- function(expr, env, schema) {
  proto <- function(x, which = "both", whitespace = "[ \t\r\n]") NULL
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }

  if (ir_arg_supplied(present_args, "whitespace")) {
    return(NULL)
  }
  if (is.null(present_args$x)) {
    return(NULL)
  }

  x_ir <- ir_parse_string(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }

  which_val <- "both"
  if (!is.null(present_args$which)) {
    which_eval <- ir_eval_constant(present_args$which, env, schema)
    choices <- c("both", "left", "right")
    if (!which_eval$ok || !is.character(which_eval$value)) {
      return(NULL)
    }
    # As match.arg(): one string, which may be abbreviated, or the whole choices
    # vector (its default, "both"). Anything else is its error.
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

# paste(..., sep = " ") and paste0(...), without `collapse`. Arguments after
# `...` match by exact name only, so any other named one is a value, `sep = ` in
# paste0() included (`paste0("a", "b", sep = "-")` is "ab-"). `recycle0` may be
# FALSE. Every value must be a STRING: as.character()'s formatting of numbers
# (`paste0("x", 4)` is "x4") is not reproduced.
#
# The last argument of the paste_cols node is the separator. The handler pastes
# an NA as "NA", as R does; a lone value is paired with "" and an empty
# separator, because cudf's concatenate needs two columns.
ir_parse_paste_call <- function(expr, env, schema, fn_name) {
  is_paste0 <- identical(fn_name, "paste0")
  proto <- if (is_paste0) {
    function(..., collapse = NULL, recycle0 = FALSE) NULL
  } else {
    function(..., sep = " ", collapse = NULL, recycle0 = FALSE) NULL
  }
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }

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
      sep_val <- ir_constant_string(present_args[["sep"]], env, schema)
      if (is.null(sep_val)) {
        return(NULL)
      }
    }
  }

  dots_raw <- present_args[!(arg_names %in% controls)]
  if (length(dots_raw) == 0) {
    return(NULL)
  }

  dot_irs <- vector("list", length(dots_raw))
  for (i in seq_along(dots_raw)) {
    node <- ir_parse_string(dots_raw[[i]], env, schema)
    if (is.null(node)) {
      return(NULL)
    }
    dot_irs[[i]] <- node
  }

  if (length(dot_irs) == 1) {
    dot_irs <- c(dot_irs, list(ir_lit_from_r("")))
    sep_val <- ""
  }

  ir_call("paste_cols", c(dot_irs, list(ir_lit_from_r(sep_val))))
}

# grepl(pattern, x, fixed = FALSE). cudf has no case-insensitive flag and no
# PCRE, so `ignore.case`, `perl` and `useBytes` are the CPU's. regex_gpu_plan()
# translates a regex from R's TRE syntax to cudf's, or declines it with a
# reason.
#
# The node's arguments: x, the pattern as written (what explain() prints),
# `fixed` (a literal substring search), the pattern the GPU runs, and whether to
# compile it with DOTALL (only for a pattern with `.`: any flag turns off
# libcudf's literal fast path). The handler turns an NA into FALSE, as R does.
ir_parse_grepl <- function(expr, env, schema) {
  proto <- function(pattern, x, ignore.case = FALSE, perl = FALSE, fixed = FALSE, useBytes = FALSE) NULL
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }

  if (any(c("ignore.case", "perl", "useBytes") %in% names(present_args))) {
    return(NULL)
  }
  if (is.null(present_args$pattern) || is.null(present_args$x)) {
    return(NULL)
  }

  pattern <- ir_constant_string(present_args$pattern, env, schema)
  if (is.null(pattern)) {
    return(NULL)
  }

  fixed <- ir_constant_fixed(present_args$fixed, env, schema)
  if (is.null(fixed)) {
    return(NULL)
  }

  x_ir <- ir_parse_string(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }

  run_pattern <- pattern
  dotall <- FALSE
  if (!fixed) {
    plan <- regex_gpu_plan(pattern, "grepl")
    if (!plan$ok) {
      fallback_cause(plan$reason)
      return(NULL)
    }
    run_pattern <- plan$pattern
    dotall <- plan$dotall
  }

  ir_call("grepl", list(x_ir, ir_lit_from_r(pattern), ir_lit_from_r(fixed),
                        ir_lit_from_r(run_pattern), ir_lit_from_r(dotall)))
}

# sub() and gsub(pattern, replacement, x, fixed = FALSE), with the restrictions
# of ir_parse_grepl() and regex_gpu_plan()'s rules for a replacement. The node's
# arguments: x, then pattern, replacement and `fixed` as written, then the
# pattern and replacement the GPU runs, and the DOTALL flag. One handler serves
# both, by op name.
ir_parse_sub_gsub <- function(expr, env, schema, fn_name) {
  proto <- function(pattern, replacement, x, ignore.case = FALSE, perl = FALSE,
                     fixed = FALSE, useBytes = FALSE) NULL
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }

  if (any(c("ignore.case", "perl", "useBytes") %in% names(present_args))) {
    return(NULL)
  }
  if (is.null(present_args$pattern) || is.null(present_args$replacement) ||
      is.null(present_args$x)) {
    return(NULL)
  }

  pattern <- ir_constant_string(present_args$pattern, env, schema)
  if (is.null(pattern)) {
    return(NULL)
  }
  repl <- ir_constant_string(present_args$replacement, env, schema)
  if (is.null(repl)) {
    return(NULL)
  }

  fixed <- ir_constant_fixed(present_args$fixed, env, schema)
  if (is.null(fixed)) {
    return(NULL)
  }

  x_ir <- ir_parse_string(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }

  run_pattern <- pattern
  run_repl <- repl
  dotall <- FALSE
  if (fixed) {
    if (!nzchar(run_pattern)) {
      # dplyr raises "zero-length pattern"
      fallback_cause(sprintf("`%s()` with an empty `fixed = TRUE` pattern: R raises an error.", fn_name))
      return(NULL)
    }
  } else {
    plan <- regex_gpu_plan(pattern, fn_name, repl)
    if (!plan$ok) {
      fallback_cause(plan$reason)
      return(NULL)
    }
    run_pattern <- plan$pattern
    run_repl <- plan$replacement
    dotall <- plan$dotall
  }

  ir_call(fn_name, list(x_ir, ir_lit_from_r(pattern),
                        ir_lit_from_r(repl), ir_lit_from_r(fixed),
                        ir_lit_from_r(run_pattern), ir_lit_from_r(run_repl),
                        ir_lit_from_r(dotall)))
}

# startsWith(x, prefix) and endsWith(x, suffix), with a constant string.
ir_parse_starts_ends_with <- function(expr, env, schema, fn_name) {
  starts <- identical(fn_name, "startsWith")
  proto <- if (starts) function(x, prefix) NULL else function(x, suffix) NULL
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }
  target_name <- if (starts) "prefix" else "suffix"
  if (is.null(present_args$x) || is.null(present_args[[target_name]])) {
    return(NULL)
  }

  x_ir <- ir_parse_string(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }

  target <- ir_constant_string(present_args[[target_name]], env, schema)
  if (is.null(target)) {
    return(NULL)
  }
  ir_call(if (starts) "starts_with" else "ends_with", list(x_ir, ir_lit_from_r(target)))
}

# -----------------------------------------------------------------------------
# lubridate accessors and rounding. Base R has none of these names, so a call
# that is merely spelled `year(x)` may be the user's own function, or an error
# when lubridate isn't attached. ir_require_lubridate_fn() takes a call only
# when its head resolves to lubridate's own function; anything else is dplyr's.
# -----------------------------------------------------------------------------

# The function a call's `head` stands for: a symbol looked up from `env`, or
# `pkg::fn`/`pkg:::fn`. NULL when it can't be resolved.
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

# TRUE iff `head` is exactly lubridate::<name>. FALSE, never an error, when it
# isn't or lubridate is not installed.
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

# TRUE iff `ir` is POSIXct-valued in a zone that is not UTC-equivalent: its
# calendar parts depend on the zone (DST included), which only R computes.
ir_needs_cpu_tz <- function(ir, schema) {
  zone <- ir_tz_of(ir, schema)
  !is.null(zone) && !tz_is_utc(zone)
}

# A lubridate accessor (year(), month(), ..., wday()) of a timestamp, its head
# checked by ir_require_lubridate_fn(). Any argument but `x` (`label =`,
# `week_start =`, ...) is the CPU's, and so is a STRING or numeric `x`.
#
# cudf's WEEKDAY is Monday = 1 to Sunday = 7. The handler's `(w %% 7) + 1` gives
# lubridate's default, Sunday = 1 to Saturday = 7, so wday() is native only
# under the default `lubridate.week.start` option.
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
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }

  if (length(set_diff(names(present_args), "x")) > 0) {
    return(NULL)
  }
  if (is.null(present_args$x)) {
    return(NULL)
  }

  if (identical(fn_name, "wday") && !identical(getOption("lubridate.week.start", 7), 7)) {
    return(NULL)
  }

  x_ir <- ir_parse_expr(present_args$x, env, schema)
  if (is.null(x_ir)) {
    return(NULL)
  }
  x_type <- unname(ir_infer_type(x_ir, schema))
  if (!x_type %in% cuplyr_timestamp_types) {
    return(NULL)
  }
  if (ir_needs_cpu_tz(x_ir, schema)) {
    return(NULL)
  }

  # lubridate's year(), month(), yday() and wday() are doubles, the others here
  # integers
  if (fn_name %in% c("year", "month", "yday", "wday")) {
    return(ir_call("cast_float64", list(ir_call(fn_name, list(x_ir)))))
  }
  # second() is a double with the fraction (`as.POSIXlt(x)$sec`), 0 for a Date
  if (identical(fn_name, "second")) {
    if (identical(x_type, "TIMESTAMP_MICROSECONDS")) {
      return(ir_call("second_dbl", list(x_ir)))
    }
    if (identical(x_type, "TIMESTAMP_DAYS")) {
      return(ir_call("cast_float64", list(ir_call("second", list(x_ir)))))
    }
    return(NULL)  # the other timestamp types would lose the fraction
  }
  ir_call(fn_name, list(x_ir))
}

# floor_date(), ceiling_date() and round_date(). Native for a UTC-equivalent
# POSIXct with unit second/minute/hour/day, and for a Date with day/week (weeks
# starting Sunday, the default `lubridate.week.start`), `unit` being one of
# timechange's spellings without a multiplier. Anything else is the CPU's, such
# as a Date with a sub-day unit, which lubridate turns into a POSIXct.
ir_parse_lubridate_rounding <- function(expr, env, schema, fn_name) {
  proto <- switch(fn_name,
    floor_date = function(x, unit = "seconds", week_start = getOption("lubridate.week.start", 7)) NULL,
    ceiling_date = function(x, unit = "seconds", change_on_boundary = NULL,
                            week_start = getOption("lubridate.week.start", 7)) NULL,
    round_date = function(x, unit = "second", week_start = getOption("lubridate.week.start", 7)) NULL
  )
  present_args <- ir_match_args(expr, proto)
  if (is.null(present_args)) {
    return(NULL)
  }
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

# An entry of ir_call_registry. `window` is the window family of a window op
# ("shift", "rank", "scan", "agg" or "rolling"), NULL for any other op.
ir_op <- function(arity, type, parse = NULL, window = NULL) {
  list(
    arity = arity,
    parse = parse,
    type = type,
    window = if (!is.null(window)) list(kind = window)
  )
}

# The ops of the expression IR. A new one takes an entry here and, in
# inst/binding/src/expr_eval.hpp, its AST operator or a case of apply_handler().
#
#   arity   number of arguments; NA when it varies (then `parse` checks it)
#   parse   NULL, or a hook called with the parsed arguments and the schema. It
#           returns a node, possibly of other ops, or NULL: the CPU
#   type    the GPU output type, from the argument types
#   window  list(kind =) of a window op. R/window.R takes these out of the tree
#           before it is lowered (ir_bind() stops on one)
#
# Some names never stay in a tree: their hook rewrites them (between, log2,
# near, cummean, ...). Others are only built by the dedicated parsers of
# ir_parse_pre_registry() (their arguments are matched by name, which the
# registry can't do) or by cuplyr's own rewrites (ir_internal_ops), and are here
# for their type. ntile() has no entry: ir_parse_ntile() rewrites it entirely.
# Every name outside ir_internal_ops counts as a function the GPU knows.
ir_call_registry <- list(
  "+" = ir_op(2L, type_arith_op("+"), parse = ir_parse_ts_arith("+")),
  "-" = ir_op(NA_integer_, type_minus, parse = ir_parse_ts_arith("-")),
  # Date +/- a whole number of days; only ir_parse_ts_arith() builds them.
  "date_add_days" = ir_op(2L, function(arg_types) "TIMESTAMP_DAYS"),
  "date_sub_days" = ir_op(2L, function(arg_types) "TIMESTAMP_DAYS"),
  # A POSIXct shifted by a whole number of seconds, the literal in INT64
  # microseconds; only ir_posixct_shift() builds them.
  "ts_add_us" = ir_op(2L, function(arg_types) arg_types[[1]]),
  "ts_sub_us" = ir_op(2L, function(arg_types) arg_types[[1]]),
  "*" = ir_op(2L, type_arith_op("*")),
  "/" = ir_op(2L, type_float64),
  "^" = ir_op(2L, type_float64),
  "%%" = ir_op(2L, type_arith_op("%%")),
  "%/%" = ir_op(2L, type_arith_op("%/%")),

  "==" = ir_op(2L, type_bool8, parse = ir_parse_factor_cmp("==")),
  "!=" = ir_op(2L, type_bool8, parse = ir_parse_factor_cmp("!=")),
  "<"  = ir_op(2L, type_bool8, parse = ir_parse_factor_cmp("<")),
  "<=" = ir_op(2L, type_bool8, parse = ir_parse_factor_cmp("<=")),
  ">"  = ir_op(2L, type_bool8, parse = ir_parse_factor_cmp(">")),
  ">=" = ir_op(2L, type_bool8, parse = ir_parse_factor_cmp(">=")),

  "&" = ir_op(2L, type_bool8),
  "|" = ir_op(2L, type_bool8),
  "!" = ir_op(1L, type_bool8),
  "xor" = ir_op(2L, type_bool8, parse = ir_parse_xor),

  "is.na" = ir_op(1L, type_bool8),

  # TRUE only for a valid NaN (NA is FALSE; a non-double column has none).
  # A STRING or factor argument is R's own error/answer: CPU.
  "is.nan" = ir_op(1L, type_bool8, parse = function(args, schema) {
    x_type <- tryCatch(unname(ir_infer_type(args[[1]], schema)), error = function(e) NA_character_)
    if (is.na(x_type) || x_type %in% c("STRING", "DICTIONARY32")) {
      return(NULL)
    }
    ir_call("is.nan", args)
  }),

  "between" = ir_op(3L, type_bool8, parse = function(args, schema) {
    x <- args[[1]]
    lo <- args[[2]]
    hi <- args[[3]]
    # vctrs casts x and both bounds to one type, and integer64 has none in
    # common with a double (dplyr's error). The two comparisons below are typed
    # one at a time, so the pair would slip through.
    if (match("INT64", schema$types, 0L) > 0L || any(vapply(
          list(x, lo, hi), function(a) identical(.subset2(a, "type"), "INT64"), logical(1)))) {
      types <- vapply(list(x, lo, hi), function(a) {
        tryCatch(unname(ir_infer_type(a, schema)), error = function(e) NA_character_)
      }, character(1))
      if (match("INT64", types, 0L) > 0L && match("FLOAT64", types, 0L) > 0L) {
        return(NULL)
      }
    }
    # `c_order`: between() compares with vctrs, in byte order for strings, so
    # the session collation doesn't matter (ir_type_gate())
    ir_call("&", list(ir_call(">=", list(x, lo), meta = list(c_order = TRUE)),
                      ir_call("<=", list(x, hi), meta = list(c_order = TRUE))))
  }),

  "%in%" = ir_op(2L, type_bool8, parse = ir_parse_factor_in),

  "sqrt" = ir_op(1L, type_float64),

  # log(x) or log(x, base)
  "log" = ir_op(NA_integer_, type_float64, parse = function(args, schema) {
    if (length(args) == 2) {
      base_node <- args[[2]]
      if (!identical(base_node$kind, "lit") || isTRUE(base_node$na) ||
          is.null(base_node$value) || length(base_node$value) != 1) {
        return(NULL)
      }
      return(ir_call("/", list(
        ir_call("log", list(args[[1]])),
        ir_lit_from_r(log(base_node$value))
      )))
    }
    ir_call("log", args)
  }),
  "log2" = ir_op(1L, type_float64, parse = function(args, schema) {
    ir_call("/", list(ir_call("log", args), ir_lit_from_r(log(2))))
  }),
  "log10" = ir_op(1L, type_float64, parse = function(args, schema) {
    ir_call("/", list(ir_call("log", args), ir_lit_from_r(log(10))))
  }),

  "exp" = ir_op(1L, type_float64),
  "abs" = ir_op(1L, type_abs, parse = ir_parse_bool8_int("abs")),
  "floor" = ir_op(1L, type_float64),
  "ceil" = ir_op(1L, type_float64),
  "sin" = ir_op(1L, type_float64),
  "cos" = ir_op(1L, type_float64),
  "tan" = ir_op(1L, type_float64),

  # round() is a double in R whatever its argument's type.
  "round" = ir_op(NA_integer_, type_float64, parse = ir_parse_round),

  # if_else(cond, yes, no[, missing])
  "if_else" = ir_op(NA_integer_, type_if_else, parse = function(args, schema) {
    if (length(args) < 3 || length(args) > 4) {
      return(NULL)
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
    # (without `cond`, whose type a bare NA value must not adopt)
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
  }),

  # Built by ir_parse_case_when().
  "case_when" = ir_op(NA_integer_, type_case_when),

  # `recode(x, !!!lookup)` as one hash lookup. Only ir_parse_recode() builds it:
  # args are x, the key vector literal, the value vector literal, the default
  # (a literal, or x itself) and the `.missing` literal; the result has the
  # values' type.
  "recode_lookup" = ir_op(5L, function(arg_types) arg_types[[3]]),

  "coalesce" = ir_op(NA_integer_, type_coalesce, parse = function(args, schema) {
    if (length(args) < 1) {
      return(NULL)
    }
    ir_call("coalesce", ir_resolve_value_nas(args, schema))
  }),

  "na_if" = ir_op(2L, type_na_if, parse = function(args, schema) {
    resolved <- ir_resolve_value_nas(args, schema)
    x <- resolved[[1]]
    y <- resolved[[2]]
    # (unname(): a column's type comes back named, which identical() compares)
    x_type <- unname(ir_infer_type(x, schema))
    y_type <- unname(ir_infer_type(y, schema))
    if (identical(x_type, "DICTIONARY32") || identical(y_type, "DICTIONARY32")) {
      return(NULL)  # a factor needs dplyr's labels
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
  }),

  # near(x, y, tol = .Machine$double.eps^0.5) is `abs(x - y) < tol` in dplyr.
  "near" = ir_op(NA_integer_, type_bool8, parse = function(args, schema) {
    if (length(args) < 2 || length(args) > 3) {
      return(NULL)
    }
    x <- args[[1]]
    y <- args[[2]]
    tol <- if (length(args) == 3) args[[3]] else ir_lit_from_r(sqrt(.Machine$double.eps))
    ir_call("<", list(ir_call("abs", list(ir_call("-", list(x, y)))), tol))
  }),

  # Built by ir_parse_replace().
  "replace_when" = ir_op(NA_integer_, type_replace_when),

  # --- Window ops ---
  "lag" = ir_op(NA_integer_, type_arg1, window = "shift"),
  "lead" = ir_op(NA_integer_, type_arg1, window = "shift"),

  # row_number() is the position in the group; row_number(x) ranks by x, ties by
  # position.
  "row_number" = ir_op(NA_integer_, type_int32, window = "rank", parse = function(args, schema) {
    if (length(args) > 1) {
      return(NULL)
    }
    ir_call("row_number", args)
  }),
  "min_rank" = ir_op(1L, type_int32, window = "rank"),
  "dense_rank" = ir_op(1L, type_int32, window = "rank"),
  "percent_rank" = ir_op(1L, type_float64, window = "rank"),
  "cume_dist" = ir_op(1L, type_float64, window = "rank"),

  # (cumsum() promotes as `+` does: a logical gives an integer)
  "cumsum" = ir_op(1L, type_arith_op("+"), window = "scan"),
  "cummax" = ir_op(1L, type_arg1, window = "scan"),
  "cummin" = ir_op(1L, type_arg1, window = "scan"),
  "cumprod" = ir_op(1L, type_float64, window = "scan"),

  # Aggregates broadcast to every row of the group, in mutate() and filter().
  # summarise() parses its own (parse_aggregations(), R/summarise.R).
  # quantile(), any() and all() are not window ops: gpu_window() does not take
  # them (src/ops_window.cpp).
  "mean" = ir_op(1L, type_mean_median, window = "agg"),
  "sum" = ir_op(1L, type_window_int_sum, window = "agg"),
  "min" = ir_op(1L, type_arg1, parse = ir_parse_bool8_int("min"), window = "agg"),
  "max" = ir_op(1L, type_arg1, parse = ir_parse_bool8_int("max"), window = "agg"),
  "n" = ir_op(0L, type_int32, window = "agg"),
  "sd" = ir_op(1L, type_float64, window = "agg"),
  "var" = ir_op(1L, type_float64, window = "agg"),
  "median" = ir_op(1L, type_mean_median, window = "agg"),
  "n_distinct" = ir_op(1L, type_int32, window = "agg"),
  "first" = ir_op(NA_integer_, type_arg1, window = "agg"),
  "last" = ir_op(NA_integer_, type_arg1, window = "agg"),
  "nth" = ir_op(NA_integer_, type_arg1, window = "agg"),

  # Rewritten into window ops by their hook.
  "cummean" = ir_op(1L, type_float64, parse = ir_parse_cummean),
  "cumall" = ir_op(1L, type_bool8, parse = function(args, schema) {
    ir_parse_cumall_cumany(args, schema, "cummin")
  }),
  "cumany" = ir_op(1L, type_bool8, parse = function(args, schema) {
    ir_parse_cumall_cumany(args, schema, "cummax")
  }),
  "consecutive_id" = ir_op(1L, type_int32, parse = ir_parse_consecutive_id),

  # roll_sum() of an integer is a double, as data.table::frollsum() (INT64 in a
  # schema means integer64). window_spec_lowerable() (R/lower.R) sends
  # roll_median() to the CPU: cudf has no rolling MEDIAN.
  "roll_mean" = ir_op(1L, type_float64, window = "rolling"),
  "roll_sum" = ir_op(1L, type_float64, window = "rolling"),
  "roll_min" = ir_op(1L, type_arg1, window = "rolling"),
  "roll_max" = ir_op(1L, type_arg1, window = "rolling"),
  "roll_sd" = ir_op(1L, type_float64, window = "rolling"),
  "roll_median" = ir_op(1L, type_float64, window = "rolling"),

  # --- Date-times and strings ---
  # The hook rewrites as.Date()/as.POSIXct() to as_date/as_posixct, so these
  # types are never read. A second argument (`tz =`, `format =`) fails the arity
  # check: CPU.
  "as.Date" = ir_op(1L, type_float64, parse = ir_parse_as_timestamp("as_date", as.Date)),
  "as.POSIXct" = ir_op(1L, type_float64, parse = ir_parse_as_timestamp("as_posixct", as.POSIXct)),

  # This name is also what a user's lubridate::as_date(x) resolves to. It takes
  # the calendar day in x's own zone, while the GPU cast is the UTC day (what
  # as.Date() wants, whose node skips this hook): a non-UTC POSIXct is the
  # CPU's.
  "as_date" = ir_op(1L, function(arg_types) "TIMESTAMP_DAYS", parse = function(args, schema) {
    if (ir_needs_cpu_tz(args[[1]], schema)) {
      return(NULL)
    }
    ir_call("as_date", args)
  }),
  "as_posixct" = ir_op(1L, function(arg_types) "TIMESTAMP_MICROSECONDS"),

  "toupper" = ir_op(1L, type_string, parse = ir_parse_string_op("toupper")),
  "tolower" = ir_op(1L, type_string, parse = ir_parse_string_op("tolower")),
  "nchar" = ir_op(1L, type_int32),
  "cast_int32" = ir_op(1L, type_int32),
  # A bare factor column's codes (ir_bind() strips the call to the column) and
  # labels (the second argument is a STRING literal holding the level vector).
  "factor_codes" = ir_op(1L, type_int32),
  "factor_labels" = ir_op(2L, type_string),
  "cast_float64" = ir_op(1L, type_float64),
  # lubridate::second() of a POSIXct: a double with the fraction.
  "second_dbl" = ir_op(1L, type_float64),
  # A rowwise horizontal aggregate (sum/mean/min/max/prod over the columns of
  # one row); meta$fn and meta$na_rm say which. Only R/rowwise.R's rewrite
  # builds it, embedded in the dot as `.cuplyr_rw(<node>, cols)`. `_i32` is the
  # INT32-typed form (integer sum/min/max), `_f64` the FLOAT64 one.
  "rw_agg_i32" = ir_op(NA_integer_, type_int32),
  "rw_agg_f64" = ir_op(NA_integer_, type_float64),
  "substr" = ir_op(3L, type_string),
  "trimws" = ir_op(2L, type_string),
  "paste_cols" = ir_op(NA_integer_, type_string),
  "grepl" = ir_op(5L, type_bool8),
  "sub" = ir_op(7L, type_string),
  "gsub" = ir_op(7L, type_string),
  "starts_with" = ir_op(2L, type_bool8),
  "ends_with" = ir_op(2L, type_bool8),

  # The INT32 parts of a date-time. The lubridate function of the same name may
  # be a double (ir_parse_lubridate_accessor() adds the cast).
  "year" = ir_op(1L, type_int32),
  "month" = ir_op(1L, type_int32),
  "day" = ir_op(1L, type_int32),
  "hour" = ir_op(1L, type_int32),
  "minute" = ir_op(1L, type_int32),
  "second" = ir_op(1L, type_int32),
  "quarter" = ir_op(1L, type_int32),
  "yday" = ir_op(1L, type_int32),
  "wday" = ir_op(1L, type_int32)
)

# The lubridate rounding ops return their operand's type.
for (.op in ir_round_ops) {
  ir_call_registry[[.op]] <- ir_op(1L, function(arg_types) arg_types[[1]])
}
rm(.op)
