# Loud errors for tidyr's generics on a tbl_gpu. tidyr registers methods for
# data frames only, so without these a verb fails with "no applicable method"
# and tidyr::replace_na() (whose default method treats the table as a vector)
# returns the table unchanged. tidyr stays in Suggests: the methods are
# registered when tidyr loads. No method evaluates an argument or runs a plan.

# What to do instead; a verb's underscore or `_legacy` twin shares its hint.
tidyr_hints <- list(
  drop_na = "use `filter(!is.na(x), ...)` to drop rows with missing values on the GPU (`na.omit()` for every column), or `collect()` first.",
  replace_na = "use `mutate()` with `coalesce()` on the GPU, or `collect()` first.",
  unite = "use `mutate()` with `paste()` on the GPU, or `collect()` first.",
  nest = "use `nest_by()` or `group_nest()` (they run on the CPU), or `collect()` first."
)

unsupported_tidyr <- function(fn, call = rlang::caller_env()) {
  hint <- tidyr_hints[[sub("_(legacy)?$", "", fn)]] %||% "use `collect()` first."
  rlang::abort(
    paste0("`", fn, "()` is not supported on a tbl_gpu; ", hint),
    class = c("cuplyr_error_unsupported_tidyr", "cuplyr_error_unsupported_generic"),
    call = call
  )
}

# The methods' formals: each generic's, up to `...`, for the S3 consistency check.
tidyr_formals <- list(
  pivot_longer = alist(data = , cols = , ... = ),
  pivot_wider = alist(data = , ... = ),
  drop_na = alist(data = , ... = ),
  drop_na_ = alist(data = , vars = ),
  replace_na = alist(data = , replace = , ... = ),
  fill = alist(data = , ... = ),
  fill_ = alist(data = , fill_cols = , .direction = c("down", "up")),
  unite = alist(data = , col = , ... = ),
  unite_ = alist(data = , col = , from = , sep = "_", remove = TRUE),
  separate = alist(data = , col = , into = , sep = "[^[:alnum:]]+", remove = TRUE, convert = FALSE,
                   extra = "warn", fill = "warn", ... = ),
  separate_ = alist(data = , col = , into = , sep = "[^[:alnum:]]+", remove = TRUE, convert = FALSE,
                    extra = "warn", fill = "warn", ... = ),
  extract = alist(data = , col = , into = , regex = "([[:alnum:]]+)", remove = TRUE, convert = FALSE, ... = ),
  extract_ = alist(data = , col = , into = , regex = "([[:alnum:]]+)", remove = TRUE, convert = FALSE, ... = ),
  separate_rows = alist(data = , ... = ),
  separate_rows_ = alist(data = , cols = , sep = "[^[:alnum:].]+", convert = FALSE),
  complete = alist(data = , ... = ),
  complete_ = alist(data = , cols = , fill = list(), ... = ),
  expand = alist(data = , ... = ),
  expand_ = alist(data = , dots = , ... = ),
  nest = alist(.data = , ... = ),
  nest_legacy = alist(data = , ... = ),
  unnest = alist(data = , cols = , ... = ),
  unnest_legacy = alist(data = , ... = ),
  uncount = alist(data = , weights = , ... = ),
  gather = alist(data = , key = "key", value = "value", ... = ),
  gather_ = alist(data = , key_col = , value_col = , gather_cols = , na.rm = FALSE, convert = FALSE,
                  factor_key = FALSE),
  spread = alist(data = , key = , value = , fill = NA, convert = FALSE, drop = TRUE, sep = NULL),
  spread_ = alist(data = , key_col = , value_col = , fill = NA, convert = FALSE, drop = TRUE, sep = NULL)
)

# <generic>.tbl_gpu() for each of them
local({
  for (fn in names(tidyr_formals)) {
    method <- rlang::new_function(tidyr_formals[[fn]], call("unsupported_tidyr", fn), topenv())
    assign(paste0(fn, ".tbl_gpu"), method, envir = topenv())
  }
})

#' @exportS3Method tidyr::pivot_longer tbl_gpu
#' @exportS3Method tidyr::pivot_wider tbl_gpu
#' @exportS3Method tidyr::drop_na tbl_gpu
#' @exportS3Method tidyr::drop_na_ tbl_gpu
#' @exportS3Method tidyr::replace_na tbl_gpu
#' @exportS3Method tidyr::fill tbl_gpu
#' @exportS3Method tidyr::fill_ tbl_gpu
#' @exportS3Method tidyr::unite tbl_gpu
#' @exportS3Method tidyr::unite_ tbl_gpu
#' @exportS3Method tidyr::separate tbl_gpu
#' @exportS3Method tidyr::separate_ tbl_gpu
#' @exportS3Method tidyr::extract tbl_gpu
#' @exportS3Method tidyr::extract_ tbl_gpu
#' @exportS3Method tidyr::separate_rows tbl_gpu
#' @exportS3Method tidyr::separate_rows_ tbl_gpu
#' @exportS3Method tidyr::complete tbl_gpu
#' @exportS3Method tidyr::complete_ tbl_gpu
#' @exportS3Method tidyr::expand tbl_gpu
#' @exportS3Method tidyr::expand_ tbl_gpu
#' @exportS3Method tidyr::nest tbl_gpu
#' @exportS3Method tidyr::nest_legacy tbl_gpu
#' @exportS3Method tidyr::unnest tbl_gpu
#' @exportS3Method tidyr::unnest_legacy tbl_gpu
#' @exportS3Method tidyr::uncount tbl_gpu
#' @exportS3Method tidyr::gather tbl_gpu
#' @exportS3Method tidyr::gather_ tbl_gpu
#' @exportS3Method tidyr::spread tbl_gpu
#' @exportS3Method tidyr::spread_ tbl_gpu
NULL
