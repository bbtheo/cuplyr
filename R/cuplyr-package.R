#' cuplyr: dplyr on the GPU
#'
#' cuplyr runs dplyr verbs on an NVIDIA GPU, through the RAPIDS libcudf
#' library. You write the dplyr code you know. A verb or expression with no GPU
#' version runs in dplyr on the CPU, with the same result.
#'
#' @section Where to start:
#' * `vignette("getting-started")` is a short tour.
#' * \code{\link{tbl_gpu}} uploads a data frame, and \code{\link{as_tbl_gpu}}
#'   converts other tables. \code{\link{read_parquet_gpu}} and
#'   \code{\link{read_csv_gpu}} read a file straight to the GPU.
#' * The dplyr verbs work on a GPU table. By default a table is lazy: most verbs
#'   only add a step to the plan.
#' * \code{\link{collect.tbl_gpu}} runs the plan and brings the result back to R
#'   as a data frame. \code{\link{compute.tbl_gpu}} runs the plan and keeps the
#'   result on the GPU.
#' * \code{\link{show_query.tbl_gpu}} and \code{\link{explain.tbl_gpu}} print the
#'   plan without running it.
#' * \code{\link{has_gpu}} tells you whether a usable GPU is there.
#'   \code{\link{gpu_memory_state}} shows how cuplyr uses the card's memory.
#' * \code{\link{cuplyr_install}} sets cuplyr up on a machine that has no
#'   binding yet; see `vignette("installation")`.
#' * The `cuplyr.*` options are listed on the page \link{cuplyr-options}.
#'
#' @section Help pages are named after the method:
#' dplyr's verbs are generic functions, and cuplyr adds a method for GPU
#' tables to each one. A cuplyr help page is named after that method. So
#' `?dplyr::filter` opens dplyr's page for `filter()`, and `?filter.tbl_gpu`
#' opens cuplyr's: what runs on the GPU, what runs on the CPU, and what comes
#' back.
#' The same goes for `?collect.tbl_gpu`, `?mutate.tbl_gpu`,
#' `?left_join.tbl_gpu` and every other verb.
#'
"_PACKAGE"
