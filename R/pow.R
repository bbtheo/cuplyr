# `^` with R's rules (#123).
#
# libcudf's pow() is C's, and R's R_pow() (src/main/arithmetic.c) differs from it
# on the values a table often holds: `x^0` and `1^y` are 1 for any x and y (NA and
# NaN included), a `-0` base is a `0` base, `x^2` is `x * x`, a negative base with
# an infinite exponent and a `-Inf` base with a fractional exponent are NaN,
# `(-Inf)^-3` is +0, and a NaN operand gives `x + y` (the first NaN wins).
# ir_bind() calls ir_pow_bind() for every `^` node, which binds an expansion of
# the node into libcudf ops instead; the parsed IR keeps `^`, so explain() still
# prints `x^2`. The raw power inside an expansion is a `^` node marked
# `meta$raw_pow`, which ir_bind() leaves alone (and binds as any call), and the
# evaluator maps to libcudf's POW with a FLOAT64 result (src/expr_eval.hpp).
#
# The comparisons below read NaN as NA (F55), which a case_when() clause treats as
# "no match": a NaN operand never takes a clause that tests its value. A repeated
# operand subtree is evaluated once (the evaluator's CSE).
#
# A power of two finite values is still libcudf's pow(), where R uses powl() in
# extended precision: the last bit can differ (documented in ?mutate.tbl_gpu).
# An integer64 operand (INT64) is bit64's own method, which the parser already
# sends to the CPU: it is never expanded here.

pow_lit <- function(v) ir_lit(v, "FLOAT64")

# a typed NA that case_when() adopts as FLOAT64
pow_na <- function() ir_lit(NULL, "FLOAT64", na = TRUE)

pow_raw <- function(a, b) ir_call("^", list(a, b), meta = list(raw_pow = TRUE))

# x + 0: a double operand, and -0 becomes +0 (R's `(-0)^y` is `0^y`)
pow_plus0 <- function(x) ir_call("+", list(x, pow_lit(0)))

# case_when(cond1 ~ val1, ..., default)
pow_case <- function(conds, vals, default) {
  inter <- vector("list", 2L * length(conds))
  inter[seq(1L, by = 2L, length.out = length(conds))] <- conds
  inter[seq(2L, by = 2L, length.out = length(conds))] <- vals
  ir_call("case_when", c(inter, list(default)), meta = list(n_when = length(conds)))
}

# The value of a constant operand: a numeric, logical or NA literal, under unary
# minus (the parser leaves `-1`, `-Inf` a call); NA_real_ for an NA, NaN for a
# NaN. NULL for anything else (a column, a call, a string).
pow_const <- function(node) {
  sign <- 1
  repeat {
    kind <- .subset2(node, "kind")
    if (identical(kind, "lit")) {
      break
    }
    if (identical(kind, "call") && length(.subset2(node, "args")) == 1L &&
        identical(.subset2(node, "op"), "-")) {
      sign <- -sign
      node <- .subset2(.subset2(node, "args"), 1L)
      next
    }
    return(NULL)
  }
  if (isTRUE(.subset2(node, "na"))) {
    return(list(v = NA_real_))
  }
  v <- .subset2(node, "value")
  if (!(is.numeric(v) || is.logical(v)) || length(v) != 1L || !is.null(attributes(v)) ||
      match(.subset2(node, "type"), c("FLOAT64", "INT32", "BOOL8"), 0L) == 0L) {
    return(NULL)
  }
  v <- as.numeric(v)
  list(v = if (is.nan(v)) v else sign * v)
}

# The type of an operand: NA_character_ when the schema carries no types (the
# many-dot path of lower_mutate()), "" when it can't be inferred or is no number
# (not expanded then: the existing error or route stands).
pow_type <- function(node, schema) {
  if (is.null(.subset2(schema, "types"))) {
    return(NA_character_)
  }
  t <- tryCatch(unname(ir_infer_type(node, schema)), error = function(e) "")
  if (match(t, c("FLOAT64", "INT32", "BOOL8"), 0L) == 0L) "" else t
}

# A power of two constants, as R computes it. The parser folds most of these, but
# not a NaN result or an operand under a unary minus, which would reach libcudf's
# pow() as they are.
pow_fold <- function(x, y) {
  v <- x^y
  if (is.nan(v)) pow_lit(NaN) else if (is.na(v)) pow_na() else pow_lit(v)
}

# `^` node `ir` bound as R's rules: the expansion, bound; or NULL when the node
# stays as it is (an operand that is not a plain number).
ir_pow_bind <- function(ir, schema, pos) {
  args <- .subset2(ir, "args")
  x <- .subset2(args, 1L)
  y <- .subset2(args, 2L)
  kx <- pow_const(x)
  ky <- pow_const(y)
  if (!is.null(kx) && !is.null(ky)) {
    return(pow_fold(kx$v, ky$v))
  }
  tx <- if (is.null(kx)) pow_type(x, schema)
  ty <- if (is.null(ky)) pow_type(y, schema)
  if (identical(tx, "") || identical(ty, "")) {
    return(NULL)
  }
  # may the operand be NaN, +-Inf, -0 / a fraction? (a double, or a type we don't know)
  float_x <- !is.null(tx) && !(identical(tx, "INT32") || identical(tx, "BOOL8"))
  float_y <- !is.null(ty) && !(identical(ty, "INT32") || identical(ty, "BOOL8"))

  if (is.null(ky)) {
    by <- ir_bind(y, schema, pos)
    if (is.null(kx)) {
      return(pow_general(ir_bind(x, schema, pos), by, tx, ty, float_x, float_y))
    }
    return(pow_const_base(kx$v, by, ty, float_y))
  }
  pow_const_exp(ir_bind(x, schema, pos), ky$v, tx, float_x)
}

# an operand for comparisons against a double: a FLOAT64 or INT32 operand as it is
# (compared without a computed copy), any other as `x + 0`
pow_dbl <- function(a, type) {
  if (identical(type, "FLOAT64") || identical(type, "INT32")) a else pow_plus0(a)
}

# y is not a whole number (floor(Inf) is Inf; a NaN y reads as NA in the
# comparison). floor() stays inline and reuses y's NaN-as-null view, where `%%`
# would be computed into a column first.
pow_fractional <- function(y) {
  ir_call("!=", list(ir_call("floor", list(y)), y))
}

# x^k, the exponent a constant
pow_const_exp <- function(x, k, tx, float_x) {
  xz <- pow_plus0(x)
  xd <- pow_dbl(x, tx)
  nan <- pow_lit(NaN)
  if (is.nan(k)) {
    return(pow_raw(xz, nan))
  }
  if (is.na(k)) {
    # 1^NA is 1 and NaN^NA is NaN: R's `x + y` of a NaN base
    conds <- list(ir_call("==", list(xd, pow_lit(1))))
    vals <- list(pow_lit(1))
    if (float_x) {
      conds <- c(conds, list(ir_call("is.nan", list(x))))
      vals <- c(vals, list(nan))
    }
    return(pow_case(conds, vals, pow_na()))
  }
  if (k == 0) {
    return(ir_tied_const(x, pow_lit(1)))
  }
  if (k == 1) {
    return(xz)
  }
  if (k == 2) {
    return(ir_call("*", list(xz, xz)))
  }
  if (k == 0.5) {
    return(ir_call("sqrt", list(xz)))
  }
  if (k == -1) {
    return(ir_call("+", list(ir_call("/", list(pow_lit(1), xz)), pow_lit(0))))
  }
  raw <- pow_raw(xz, pow_lit(k))
  if (is.infinite(k)) {
    return(pow_case(list(ir_call("<", list(xd, pow_lit(0)))), list(nan), raw))
  }
  if (float_x) {
    ninf <- ir_call("==", list(xd, pow_lit(-Inf)))
    if (k != floor(k)) {
      return(pow_case(list(ninf), list(nan), raw))
    }
    # (every double past 2^53 is even; R's `%%` warns on a k past about 1.8e19)
    if (k < 0 && abs(k) < 2^53 && k %% 2 != 0) {
      return(pow_case(list(ninf), list(pow_lit(0)), raw))
    }
  }
  raw
}

# b^y, the base a constant
pow_const_base <- function(b, y, ty, float_y) {
  yd <- pow_dbl(y, ty)
  if (is.na(b)) {
    # NA^0 is 1; NaN^NA is NaN
    return(pow_case(list(ir_call("==", list(yd, pow_lit(0)))), list(pow_lit(1)),
                    if (is.nan(b)) pow_lit(NaN) else pow_na()))
  }
  if (b == 1) {
    return(ir_tied_const(y, pow_lit(1)))
  }
  nan <- pow_lit(NaN)
  if (b == -Inf) {
    conds <- list(ir_call("==", list(yd, pow_lit(0))))
    vals <- list(pow_lit(1))
    if (float_y) {
      conds <- c(conds, list(ir_call("==", list(ir_call("abs", list(yd)), pow_lit(Inf))),
                             pow_fractional(yd)))
      vals <- c(vals, list(nan, nan))
    }
    conds <- c(conds, list(ir_call("<", list(yd, pow_lit(0)))))
    vals <- c(vals, list(pow_lit(0)))
    return(pow_case(conds, vals, pow_raw(pow_lit(-Inf), y)))
  }
  if (b < 0 && float_y) {
    return(pow_case(list(ir_call("==", list(ir_call("abs", list(yd)), pow_lit(Inf)))), list(nan),
                    pow_raw(pow_lit(b), y)))
  }
  # (a `-0` base is a `0` base)
  pow_raw(pow_lit(if (b == 0) 0 else b), y)
}

# x^y, both columns or expressions
pow_general <- function(x, y, tx, ty, float_x, float_y) {
  xd <- pow_dbl(x, tx)
  yd <- pow_dbl(y, ty)
  nan <- pow_lit(NaN)
  conds <- list(ir_call("==", list(yd, pow_lit(0))), ir_call("==", list(xd, pow_lit(1))))
  vals <- list(pow_lit(1), pow_lit(1))
  if (float_x) {
    # a NaN base is NaN (R's `x + y`; for an NA y too, where the null would win).
    # The y == 0 clause must come first: NaN^0 is 1.
    conds <- c(conds, list(ir_call("is.nan", list(x))))
    vals <- c(vals, list(nan))
  }
  if (float_y) {
    conds <- c(conds, list(ir_call("&", list(ir_call("<", list(xd, pow_lit(0))),
                                             ir_call("==", list(ir_call("abs", list(yd)), pow_lit(Inf)))))))
    vals <- c(vals, list(nan))
  }
  if (float_x) {
    ninf <- ir_call("==", list(xd, pow_lit(-Inf)))
    if (float_y) {
      conds <- c(conds, list(ir_call("&", list(ninf, pow_fractional(yd)))))
      vals <- c(vals, list(nan))
    }
    conds <- c(conds, list(ir_call("&", list(ninf, ir_call("<", list(yd, pow_lit(0)))))))
    vals <- c(vals, list(pow_lit(0)))
  }
  pow_case(conds, vals, pow_raw(pow_plus0(x), y))
}
