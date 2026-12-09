// src/expr_eval.hpp
//
// The shared expression evaluator: rlang-derived IR (crossed from R as a
// nested Rcpp::List, see R/ir.R and scratchpad/phase1_expression_engine.md
// section 2) -> cudf::compute_column() / dedicated cuDF calls.
//
// Design authority: scratchpad/phase1_expression_engine.md section 2.2 (the
// eval_ctx / ast_expressible / build_ast / materialize mutual recursion) and
// section 2.3 (the exact op-name -> cudf::ast::ast_operator / handler-name
// mapping). This file is dormant in task T2: nothing in ops_expr.cpp is
// wired into any dplyr verb yet.
//
// --- Deviations from the section 2.2 pseudocode, and why ---
//
// 1. `ast_expressible(Rcpp::List node)` in the design doc takes only the
//    node. In practice, deciding "is this col node's type STRING" requires
//    looking at the *actual* column type, and a `col` IR node only carries
//    `name`/`index` (its GPU type lives in the R-side schema, never
//    serialized onto the node itself, see R/ir.R). So `ast_expressible()`
//    here also takes the `eval_ctx&` and reads `ctx.cols[index].type()`.
//
// 2. `gpu_mutate_expr()`'s signature in the design doc omits the input
//    table's column *names*, but "final assembly (replace-in-place, then
//    append)" (lifted from ops_mutate_batch.cpp:141-202) is a name-keyed
//    operation, and a `cudf::table` carries no column-name metadata at all
//    (names are pure R-side schema state). `ops_expr.cpp::gpu_mutate_expr()`
//    therefore takes one extra `Rcpp::CharacterVector input_names`
//    parameter alongside `out_names`/`out_types`.
//
// 3. The design's pseudocode has `build_ast()` return `ast::expression
//    const&` given just `(node, tree, scalars, ctx)`. Implemented here with
//    one more parameter, `type_hint` (a GPU type string, or "" for none):
//    needed for the two places section 1.2/2.2 say a bare, untyped `NA`
//    literal ("kind=lit, na=TRUE, type=NULL") must "adopt the sibling
//    operand's type at build time" -- and for unary `-x`'s zero literal,
//    which must match `x`'s type (INT32 stays INT32, not promoted to
//    FLOAT64). Both are resolved via `resolve_static_type()` below, a
//    best-effort static type inference over the *op-class* rules in
//    section 1.3 (mirroring `ir_infer_type()`/`infer_mutate_output_type()`
//    on the R side, but not calling into R): exact for col/lit nodes and
//    for the single-level op classes (comparisons/logic -> BOOL8, sqrt et
//    al -> FLOAT64, round -> FLOAT64, abs -> arg type), an approximation (falls back to
//    a promotion-hierarchy scan of argument types) for nested arithmetic.
//    The R-supplied `output_type` is always the authoritative final answer
//    (enforced by the cast-to-declared-type step in ops_expr.cpp); this
//    resolver is *only* ever used to type an intermediate literal that has
//    no declared type of its own.
#ifndef CUPLYR_EXPR_EVAL_HPP
#define CUPLYR_EXPR_EVAL_HPP

#include <unordered_map>
#include <variant>  // libcudf 26.10's cudf/ast/expressions.hpp uses std::variant without including it
#include "cuda_utils.hpp"
#include "gpu_table.hpp"
#include "ops_common.hpp"
#include "r_to_column.hpp"
#include "r_strings.hpp"
#include "factor_gather.hpp"
#include "expr_cse.hpp"

#include <cudf/ast/expressions.hpp>
#include "cuplyr_compat.hpp"
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/datetime.hpp>
#if __has_include(<cudf/join/join.hpp>)
#include <cudf/join/join.hpp>
#else
#include <cudf/join.hpp>
#endif
#include <cudf/aggregation.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/regex/flags.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/replace.hpp>
#include <cudf/strings/replace_re.hpp>
#include <cudf/strings/slice.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/strip.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <deque>
#include <cudf/unary.hpp>
#include <cudf/wrappers/durations.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <Rcpp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace cuplyr {

// -----------------------------------------------------------------------------
// GPU type string <-> cudf::data_type
// -----------------------------------------------------------------------------

inline cudf::data_type expr_type_from_str(const std::string& type_str) {
    if (type_str == "FLOAT64") return cudf::data_type{cudf::type_id::FLOAT64};
    if (type_str == "FLOAT32") return cudf::data_type{cudf::type_id::FLOAT32};
    if (type_str == "INT64")   return cudf::data_type{cudf::type_id::INT64};
    if (type_str == "INT32")   return cudf::data_type{cudf::type_id::INT32};
    if (type_str == "INT16")   return cudf::data_type{cudf::type_id::INT16};
    if (type_str == "INT8")    return cudf::data_type{cudf::type_id::INT8};
    if (type_str == "BOOL8")   return cudf::data_type{cudf::type_id::BOOL8};
    if (type_str == "STRING")  return cudf::data_type{cudf::type_id::STRING};
    // Phase 11 L3: the 5 timestamp granularities. Only TIMESTAMP_DAYS (R
    // Date) and TIMESTAMP_MICROSECONDS (R POSIXct) are ever produced by
    // gpu_type_from_r()/a literal node's own declared type, but a "col"
    // sibling's resolved type (join/bind-cast targets, resolve_static_type()
    // reading an actual column's cudf type) can be any of the 5 -- every
    // granularity must round-trip through this string form.
    if (type_str == "TIMESTAMP_DAYS")         return cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
    if (type_str == "TIMESTAMP_SECONDS")      return cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS};
    if (type_str == "TIMESTAMP_MILLISECONDS") return cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS};
    if (type_str == "TIMESTAMP_MICROSECONDS") return cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};
    if (type_str == "TIMESTAMP_NANOSECONDS")  return cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS};
    Rcpp::stop("Unsupported GPU type string: %s", type_str.c_str());
}

inline std::string expr_type_to_str(cudf::data_type type) {
    switch (type.id()) {
        case cudf::type_id::FLOAT64: return "FLOAT64";
        case cudf::type_id::FLOAT32: return "FLOAT32";
        case cudf::type_id::INT64:   return "INT64";
        case cudf::type_id::INT32:   return "INT32";
        case cudf::type_id::INT16:   return "INT16";
        case cudf::type_id::INT8:    return "INT8";
        case cudf::type_id::BOOL8:   return "BOOL8";
        case cudf::type_id::STRING:  return "STRING";
        case cudf::type_id::TIMESTAMP_DAYS:         return "TIMESTAMP_DAYS";
        case cudf::type_id::TIMESTAMP_SECONDS:      return "TIMESTAMP_SECONDS";
        case cudf::type_id::TIMESTAMP_MILLISECONDS: return "TIMESTAMP_MILLISECONDS";
        case cudf::type_id::TIMESTAMP_MICROSECONDS: return "TIMESTAMP_MICROSECONDS";
        case cudf::type_id::TIMESTAMP_NANOSECONDS:  return "TIMESTAMP_NANOSECONDS";
        default: return "FLOAT64";
    }
}

// -----------------------------------------------------------------------------
// eval_ctx: the working table for one evaluation. `cols` starts as the input
// table's column views; every intermediate result (AST-fused subtree or
// handler dispatch) is appended by push(), which keeps `owned` (storage) and
// `cols` (views into that storage, used by column_reference indices and by
// ast_expressible()) in lockstep. Indices only ever grow -- nothing is ever
// reordered or removed -- so any column_reference built earlier stays valid
// for the lifetime of the ctx. The one exception to "owned holds the storage":
// nan_as_null()'s views push a nullptr placeholder into `owned` (the view
// shares its source's data and its mask lives in `nan_masks`). A top-level
// result is always a fresh push() of an owned column, never such a view; the
// entry points in src/ops_expr.cpp check that before taking ownership.
// -----------------------------------------------------------------------------

struct eval_ctx {
    std::vector<cudf::column_view> cols;
    std::vector<std::unique_ptr<cudf::column>> owned;
    // F42: set when a checked integer +, -, * left R's integer range somewhere
    // (the value became NA). The entry points hand it to R, which warns.
    bool int_overflow = false;
    // as.POSIXct() of a Date beyond the int64-microsecond range: those rows
    // became null. The entry points hand it to R, which warns.
    bool ts_out_of_range = false;
    // F49: flags the rowwise horizontal aggregates (rw_agg_*) raise, one bit
    // each: 1 an integer sum left R's integer range, 2 an integer min()/max()
    // (na.rm = TRUE) had an all-NA row (the result would be +-Inf, a double),
    // 4/8 a double min()/max() (na.rm = TRUE) had an all-NA row (+-Inf, with
    // R's warning), or a double min()/max() ran on zero rows; 16/32 an integer
    // min()/max() ran on zero rows (dplyr evaluates it once on the empty
    // group: +-Inf, a double, with R's warning). Handed to R as the
    // "rw_flags" attribute of the result.
    int rw_flags = 0;
    // F55: nan_as_null()'s cache, ctx index -> index of the NaN-as-null view.
    std::map<cudf::size_type, cudf::size_type> nan_null_cache;
    // F55: the null masks behind those views (keyed by the view's ctx index).
    // A view shares the original column's data, so only the mask is allocated.
    std::map<cudf::size_type, std::unique_ptr<rmm::device_buffer>> nan_masks;
    // F55: while set, build_ast() reads every FLOAT64 column through
    // nan_as_null() (see nan_only_from_leaves()).
    bool nan_leaves = false;

    // F61: [min, max] of the valid values of an INT32 column (cudf::minmax()),
    // by ctx index; [0, 0] for an empty or all-null column. Used by the checked
    // integer arithmetic to prove that a chain cannot overflow. A checked chain
    // the proof covers files its interval under its own slot (F61 x #17), so a
    // chain that reads the slot runs no cudf::minmax() of its own.
    struct col_range {
        int64_t lo;
        int64_t hi;
    };
    std::map<cudf::size_type, col_range> range_cache;

    // #17: common subexpressions. IR call nodes that cse::mark_list()/mark_one()
    // (expr_cse.hpp) tagged as repeated (`cse` = an id) map to the slot that
    // holds their value; materialize() reuses it instead of evaluating the
    // subtree again. Entries die with their slot (release_from()). One memo
    // per eval_ctx, i.e. per set of rows: a context over different rows must
    // not share it.
    std::map<int, cudf::size_type> cse_slots;
    // False unless the marking pass tagged something for this evaluation, so
    // an untagged one never looks for a tag in its nodes.
    bool cse_on = false;
    // The tagged trees of this evaluation (kept alive by the entry point; a
    // list of trees, or one tree when `cse_single`) and, for gpu_mutate_expr(),
    // the type of every index they bind (the input columns, then each dot's
    // declared output type). cse_materialized_anyway() reads them once, the
    // first time a fused checked chain meets a tagged subtree.
    SEXP cse_roots = R_NilValue;
    bool cse_single = false;
    std::vector<cudf::data_type> cse_types;
    bool cse_scanned = false;
    // Ids of the tagged checked subtrees some occurrence materializes as its
    // own chain (see cse_materialized_anyway()).
    std::set<int> cse_materialized;
    // Slots of tagged checked chains the F61 proof did not cover. A use that
    // reads one as a shared leaf takes the exact path, as it would with the
    // subtree fused, instead of a cudf::minmax() of it (a `col` that names the
    // slot, a later dot, still gets its minmax).
    std::set<cudf::size_type> cse_unbounded;
    // A tagged checked chain that left the int range in some row: its wrapped
    // values (a view of the result's data without its null mask) and its range
    // tests (BOOL8), by id. A chain that shares it reads these and ANDs the
    // tests into its own (cse_push_checked()).
    struct cse_wrapped_cols {
        cudf::size_type value;
        cudf::size_type ok;
    };
    std::map<int, cse_wrapped_cols> cse_wrapped;
    // While set, resolve_static_type() reads a `col` node's type from here
    // (indices of IR that remap_virtual_col_indices() has not rewritten).
    const std::vector<cudf::data_type>* static_types = nullptr;

    // F57: slots of `cols` that alias another slot (a bare column copy in
    // gpu_mutate_expr()), ctx index -> the index it aliases. `owned` holds a
    // placeholder for them; the result shares the aliased column instead of
    // copying it (see push_alias()).
    std::map<cudf::size_type, cudf::size_type> alias_of;

    cudf::table_view view() const { return cudf::table_view(cols); }

    cudf::size_type num_rows() const { return cols.empty() ? 0 : cols[0].size(); }

    // (#75) The columns the AST under construction reads, numbered by first
    // use. libcudf prepares every column of the table an AST runs on (a device
    // view each, copied to the device), so a tree evaluated on all of `cols`
    // costs O(columns) however few it reads, and a mutate() of k dots was
    // quadratic. While `ast_refs` is set, build_ast() records its column
    // references here (ast_col_ref()) and the tree runs on just those columns
    // (ast_refs_view()).
    struct ast_cols {
        std::vector<cudf::size_type> used;
        std::unordered_map<cudf::size_type, int> pos;
    };
    ast_cols* ast_refs = nullptr;

    // The table of the columns recorded in `refs` (the first one if none: a
    // tree of literals still needs the row count).
    cudf::table_view ast_refs_view(const ast_cols& refs) const {
        std::vector<cudf::column_view> sel;
        sel.reserve(refs.used.size());
        for (auto i : refs.used) sel.push_back(cols[i]);
        if (sel.empty()) sel.push_back(cols[0]);
        return cudf::table_view(sel);
    }

    // A fresh ctx index whose view is column `idx` itself (no copy).
    cudf::size_type push_alias(cudf::size_type idx) {
        cudf::column_view v = cols[idx];
        owned.push_back(nullptr);
        cols.push_back(v);
        auto out = static_cast<cudf::size_type>(cols.size() - 1);
        alias_of[out] = idx;
        return out;
    }

    cudf::size_type push(std::unique_ptr<cudf::column> col) {
        cudf::column_view v = col->view();
        owned.push_back(std::move(col));
        cols.push_back(v);
        return static_cast<cudf::size_type>(cols.size() - 1);
    }

    // A fresh ctx index for a view of data another slot owns (pushed after it,
    // so release_from() never keeps the view and frees its data).
    cudf::size_type push_view(cudf::column_view v) {
        owned.push_back(nullptr);
        cols.push_back(v);
        return static_cast<cudf::size_type>(cols.size() - 1);
    }

    // Free the storage of every column pushed at or after `mark` (a value of
    // cols.size() taken earlier), for a handler that folds many clauses and
    // must not keep each clause's scratch alive until the end. Indices still
    // never shift: the freed slots stay in `cols`, re-pointed at input column
    // 0 so that view() remains a valid equal-height table. Nothing may refer
    // to a released index afterwards (callers release only what their own
    // loop iteration pushed). Input columns are never released.
    void release_from(size_t mark) {
        size_t base = cols.size() - owned.size();  // push() keeps these in lockstep
        if (base == 0) return;
        for (size_t k = std::max(mark, base); k < cols.size(); ++k) {
            owned[k - base].reset();
            cols[k] = cols[0];
        }
        for (auto it = nan_null_cache.begin(); it != nan_null_cache.end();) {
            if (static_cast<size_t>(it->second) >= mark) it = nan_null_cache.erase(it);
            else ++it;
        }
        for (auto it = nan_masks.begin(); it != nan_masks.end();) {
            if (static_cast<size_t>(it->first) >= mark) it = nan_masks.erase(it);
            else ++it;
        }
        for (auto it = range_cache.begin(); it != range_cache.end();) {
            if (static_cast<size_t>(it->first) >= mark) it = range_cache.erase(it);
            else ++it;
        }
        for (auto it = cse_slots.begin(); it != cse_slots.end();) {
            if (static_cast<size_t>(it->second) >= mark) it = cse_slots.erase(it);
            else ++it;
        }
        cse_unbounded.erase(cse_unbounded.lower_bound(static_cast<cudf::size_type>(mark)),
                            cse_unbounded.end());
        for (auto it = cse_wrapped.begin(); it != cse_wrapped.end();) {
            if (static_cast<size_t>(std::min(it->second.value, it->second.ok)) >= mark) it = cse_wrapped.erase(it);
            else ++it;
        }
    }

    // F55: the index of column `idx` read with NaN as null (see nan_nulled_copy()).
    // The index itself when the column isn't floating or holds no NaN. Cached, so
    // `x > 1 & x < 5` scans x once. The new entry is a view over the original
    // data with the NaN-nulled mask (owned in `nan_masks`), not a copy of the
    // data; `owned` gets a placeholder so it stays in lockstep with `cols`. A
    // sliced column (offset != 0) takes the copying route.
    cudf::size_type nan_as_null(cudf::size_type idx) {
        auto it = nan_null_cache.find(idx);
        if (it != nan_null_cache.end()) return it->second;
        cudf::size_type out = idx;
        cudf::column_view col = cols[idx];
        if (col.type().id() == cudf::type_id::FLOAT64 && col.size() > 0) {
            if (col.offset() == 0) {
                auto mask = cuplyr::nan_null_mask(col);
                if (mask.second > col.null_count()) {
                    cudf::column_view v(col.type(), col.size(), col.head(),
                                        static_cast<cudf::bitmask_type const*>(mask.first->data()),
                                        mask.second, 0);
                    owned.push_back(nullptr);
                    cols.push_back(v);
                    out = static_cast<cudf::size_type>(cols.size() - 1);
                    nan_masks[out] = std::move(mask.first);
                }
            } else if (auto copy = cuplyr::nan_nulled_copy(col)) {
                out = push(std::move(copy));
            }
        }
        nan_null_cache[idx] = out;
        return out;
    }
};

// F55: sets ctx.nan_leaves for one build_ast() call and restores the previous
// value on every exit, an exception included.
struct nan_leaves_scope {
    eval_ctx& ctx;
    bool saved;
    explicit nan_leaves_scope(eval_ctx& c) : ctx(c), saved(c.nan_leaves) { ctx.nan_leaves = true; }
    ~nan_leaves_scope() { ctx.nan_leaves = saved; }
    nan_leaves_scope(const nan_leaves_scope&) = delete;
    nan_leaves_scope& operator=(const nan_leaves_scope&) = delete;
};

// F55: TRUE where a floating column holds a valid NaN (a non-nullable BOOL8
// column). cudf::is_nan() reads the data only, and the data under a null slot
// is R's NA_real_ payload, itself a NaN, so a null row must be masked out.
inline std::unique_ptr<cudf::column> valid_nan(cudf::column_view col) {
    auto nan = cudf::is_nan(col);
    auto valid = cudf::is_valid(col);
    return cudf::binary_operation(nan->view(), valid->view(),
                                  cudf::binary_operator::LOGICAL_AND,
                                  cudf::data_type{cudf::type_id::BOOL8});
}

// -----------------------------------------------------------------------------
// IR node field accessors (Rcpp::List, see R/ir.R node shapes)
// -----------------------------------------------------------------------------

inline std::string ir_kind(Rcpp::List node) {
    return Rcpp::as<std::string>(node["kind"]);
}

inline bool ir_lit_is_na(Rcpp::List node) {
    SEXP na_sexp = node["na"];
    return !Rf_isNull(na_sexp) && Rcpp::as<bool>(na_sexp);
}

// F55: a double literal that is NaN but not NA_real_ (the missingness-sensitive
// consumers read it as a null scalar; everywhere else it is a value).
inline bool ir_lit_is_nan(Rcpp::List node) {
    if (ir_lit_is_na(node)) return false;
    SEXP v = node["value"];
    if (TYPEOF(v) != REALSXP || Rf_xlength(v) != 1) return false;
    // F96: an integer64 holds int64 bits, many of which are NaN doubles
    if (Rf_inherits(v, "integer64")) return false;
    double d = REAL(v)[0];
    return std::isnan(d) && !R_IsNA(d);
}

// True iff a STRING literal's value is a single NA_character_. R's folds
// (e.g. lag()/lead() of a scalar) produce such literals with the IR na flag
// still FALSE, and Rcpp::as<std::string>(NA_STRING) reads as the text "NA".
inline bool sexp_is_na_string(SEXP v) {
    return TYPEOF(v) == STRSXP && Rf_xlength(v) == 1 && STRING_ELT(v, 0) == NA_STRING;
}

inline bool ir_lit_string_is_na(Rcpp::List node) {
    return ir_lit_is_na(node) || sexp_is_na_string(node["value"]);
}

// -----------------------------------------------------------------------------
// Section 2.3 op tables: IR canonical op name -> cudf AST operator, or ->
// non-AST handler name. Adding a new AST-native op per the section 6
// extension contract is one line here; adding a handler op is one line here
// plus one `apply_handler()` case.
// -----------------------------------------------------------------------------

inline bool ast_op_from_name(const std::string& op, cudf::ast::ast_operator& out) {
    static const std::map<std::string, cudf::ast::ast_operator> table = {
        {"+", cudf::ast::ast_operator::ADD},
        {"-", cudf::ast::ast_operator::SUB},  // unary handled specially in build_ast()
        {"*", cudf::ast::ast_operator::MUL},
        {"/", cudf::ast::ast_operator::TRUE_DIV},
        {"^", cudf::ast::ast_operator::POW},
        {"%%", cudf::ast::ast_operator::PYMOD},
        {"%/%", cudf::ast::ast_operator::FLOOR_DIV},
        {"==", cudf::ast::ast_operator::EQUAL},
        {"!=", cudf::ast::ast_operator::NOT_EQUAL},
        {"<", cudf::ast::ast_operator::LESS},
        {"<=", cudf::ast::ast_operator::LESS_EQUAL},
        {">", cudf::ast::ast_operator::GREATER},
        {">=", cudf::ast::ast_operator::GREATER_EQUAL},
        {"&", cudf::ast::ast_operator::NULL_LOGICAL_AND},
        {"|", cudf::ast::ast_operator::NULL_LOGICAL_OR},
        {"!", cudf::ast::ast_operator::NOT},
        {"xor", cudf::ast::ast_operator::NOT_EQUAL},  // BOOL8 operands only (ir_parse_xor); see materialize_call()
        {"is.na", cudf::ast::ast_operator::IS_NULL},
        {"sqrt", cudf::ast::ast_operator::SQRT},
        {"log", cudf::ast::ast_operator::LOG},
        {"exp", cudf::ast::ast_operator::EXP},
        {"abs", cudf::ast::ast_operator::ABS},
        {"floor", cudf::ast::ast_operator::FLOOR},
        {"ceil", cudf::ast::ast_operator::CEIL},
        {"sin", cudf::ast::ast_operator::SIN},
        {"cos", cudf::ast::ast_operator::COS},
        {"tan", cudf::ast::ast_operator::TAN},
    };
    auto it = table.find(op);
    if (it == table.end()) return false;
    out = it->second;
    return true;
}

// STRING comparisons are lowered by a non-AST handler (section 0: "the AST:
// decided, no empirical risk taken"); %in% and round() likewise never have
// an ast_op entry above, so ast_op_from_name() returning false for them is
// exactly the "needs a handler" signal used throughout this file.
inline bool ir_op_is_comparison(const std::string& op) {
    static const std::set<std::string> cmp = {"==", "!=", "<", "<=", ">", ">="};
    return cmp.count(op) > 0;
}

// Forward declaration: op_dispatches_to_ast() (just below) needs this to
// detect a STRING-producing "call" operand (Phase 11 L5, e.g. `toupper(x)
// == "ABC"`) -- see that function's own updated doc comment. Defined in
// full further down this file.
inline cudf::data_type resolve_static_type(Rcpp::List node, const eval_ctx& ctx);
// F42: 0 = ordinary node, 1 = integer +, -, * (overflow checked), 2 = integer
// %/% or %% (zero divisor gives NA). Defined after resolve_static_type().
inline int checked_int_kind(const std::string& op, Rcpp::List node, const eval_ctx& ctx);

// op_dispatches_to_ast(): materialize()'s top-level "build_ast+compute_column
// vs apply_handler" decision for a call node. This is deliberately NOT the
// same question as ast_expressible() (which asks "does this WHOLE subtree,
// recursively, collapse into one kernel" -- used only to decide, per
// argument, whether build_ast() should inline a child or materialize() it
// separately). A node can dispatch to the AST path even when one of its
// *children* is a non-expressible handler op (e.g. `(x %in% c(1,2)) & (y >
// 0)`: `&` is genuinely AST-native, and build_ast() handles the
// non-expressible `%in%` child itself by materializing it and referencing it
// via column_reference) -- reusing ast_expressible() here would wrongly send
// such nodes to apply_handler(), which has no case for "&". The one
// exception: a *comparison* op ("==" etc.) whose own immediate operands are
// STRING must go to the handler even though the op name has an ast_op entry
// (section 0's STRING carve-out) -- checked shallowly here (col type from
// ctx, lit's own declared type; a "call" operand -- e.g. Phase 11 L5's
// `toupper(x) == "ABC"` -- checked via resolve_static_type(), which is
// exactly the same static-type machinery build_ast()'s own operand-type-
// matching logic uses just below).
inline bool op_dispatches_to_ast(const std::string& op, Rcpp::List node, const eval_ctx& ctx) {
    cudf::ast::ast_operator dummy;
    if (!ast_op_from_name(op, dummy)) return false;
    if (checked_int_kind(op, node, ctx) != 0) return false;  // F42: handler

    if (ir_op_is_comparison(op)) {
        Rcpp::List args = node["args"];
        for (int i = 0; i < args.size(); ++i) {
            Rcpp::List a = args[i];
            std::string ak = ir_kind(a);
            if (ak == "col") {
                int idx = Rcpp::as<int>(a["index"]);
                if (ctx.cols[idx].type().id() == cudf::type_id::STRING) return false;
            } else if (ak == "lit") {
                SEXP t = a["type"];
                if (!Rf_isNull(t) && Rcpp::as<std::string>(t) == "STRING") return false;
            } else if (ak == "call") {
                if (resolve_static_type(a, ctx).id() == cudf::type_id::STRING) return false;
            }
        }
    }
    return true;
}

// The only two widening AST cast targets the ast_operator enum offers
// (CAST_TO_UINT64 is not used here: this schema's type universe never needs
// an unsigned target). See build_ast()'s "AST operand type matching" note.
inline bool ast_cast_op_for_type(cudf::type_id target, cudf::ast::ast_operator& out) {
    switch (target) {
        case cudf::type_id::INT64:
            out = cudf::ast::ast_operator::CAST_TO_INT64;
            return true;
        case cudf::type_id::FLOAT64:
            out = cudf::ast::ast_operator::CAST_TO_FLOAT64;
            return true;
        default:
            return false;
    }
}

// -----------------------------------------------------------------------------
// Forward declarations (mutual recursion, section 2.2)
// -----------------------------------------------------------------------------

inline bool ast_expressible(Rcpp::List node, const eval_ctx& ctx);
inline cudf::ast::expression const& build_ast(Rcpp::List node,
                                               cudf::ast::tree& tree,
                                               std::vector<std::unique_ptr<cudf::scalar>>& scalars,
                                               eval_ctx& ctx,
                                               const std::string& type_hint);
inline cudf::size_type materialize(Rcpp::List node, eval_ctx& ctx);
inline cudf::size_type materialize_call(Rcpp::List node, eval_ctx& ctx);
inline std::unique_ptr<cudf::column> apply_handler(Rcpp::List node, eval_ctx& ctx);

// Promotion hierarchy (D5 / section 1.3): BOOL8 < INT32 < INT64 < FLOAT64.
// Shared by resolve_static_type()'s arithmetic-op branch and by build_ast()'s
// operand type-matching (see the "AST operand type matching" note below).
inline int promotion_rank(cudf::type_id id) {
    switch (id) {
        case cudf::type_id::BOOL8: return 0;
        case cudf::type_id::INT32: return 1;
        case cudf::type_id::INT64: return 2;
        default: return 3;  // FLOAT64 and anything else
    }
}

inline cudf::type_id type_by_promotion_rank(int rank) {
    static const cudf::type_id table[4] = {
        cudf::type_id::BOOL8, cudf::type_id::INT32, cudf::type_id::INT64, cudf::type_id::FLOAT64
    };
    return table[rank];
}

// -----------------------------------------------------------------------------
// unify_value_types() (Phase 4): best-effort mirror of R/ir.R's
// ir_unify_types(), used by if_else()/case_when()/coalesce()'s handlers (and
// resolve_static_type()'s branches for them, below) to pick a common cudf
// type across their "value position" arguments so copy_if_else()/
// replace_nulls() -- both of which require their operands to share EXACTLY
// the same cudf type -- never see a mismatch. This is deliberately
// non-throwing/best-effort: the R side (ir_unify_types(), called eagerly at
// mutate() parse time via make_mutate_expr() -> ir_infer_type()) is the
// strict gatekeeper for genuinely incompatible combinations (e.g. STRING vs
// FLOAT64); by the time a node reaches here that check has already passed,
// so a STRING/non-STRING mix is only handled defensively (falls through to
// STRING, since a real mismatch would already have been rejected on the R
// side before ever reaching lowering).
// -----------------------------------------------------------------------------

inline cudf::data_type unify_value_types(const std::vector<cudf::data_type>& types) {
    // One type throughout (a timestamp column, say): nothing to promote. The
    // rank table below only knows the numeric ladder.
    if (!types.empty()) {
        bool same = true;
        for (const auto& t : types) {
            if (t != types[0]) same = false;
        }
        if (same) return types[0];
    }
    bool any_string = false;
    bool all_string = true;
    for (const auto& t : types) {
        if (t.id() == cudf::type_id::STRING) {
            any_string = true;
        } else {
            all_string = false;
        }
    }
    if (any_string) {
        return cudf::data_type{cudf::type_id::STRING};
    }
    (void)all_string;

    int best = 0;
    for (const auto& t : types) {
        int r = promotion_rank(t.id());
        if (r > best) best = r;
    }
    return cudf::data_type{type_by_promotion_rank(best)};
}

// -----------------------------------------------------------------------------
// resolve_static_type(): best-effort static type inference, see the "1." /
// "3." deviation notes at the top of this file. Mirrors the op-class table
// in scratchpad/phase1_expression_engine.md section 1.3 / R/ir.R's registry
// `type` functions, without calling back into R.
// -----------------------------------------------------------------------------

// F46: ops named "floor_date_<unit>", "ceiling_date_<unit>", "round_date_<unit>"
// (unit one of second/minute/hour/day/week); R/ir.R's ir_round_ops.
inline bool is_round_date_op(const std::string& op) {
    return op.rfind("floor_date_", 0) == 0 || op.rfind("ceiling_date_", 0) == 0 ||
           op.rfind("round_date_", 0) == 0;
}

inline cudf::data_type resolve_static_type(Rcpp::List node, const eval_ctx& ctx) {
    std::string kind = ir_kind(node);

    if (kind == "col") {
        int idx = Rcpp::as<int>(node["index"]);
        if (ctx.static_types && static_cast<size_t>(idx) < ctx.static_types->size()) {
            return (*ctx.static_types)[idx];
        }
        return ctx.cols[idx].type();
    }

    if (kind == "lit") {
        SEXP type_sexp = node["type"];
        if (Rf_isNull(type_sexp)) return cudf::data_type{cudf::type_id::FLOAT64};
        return expr_type_from_str(Rcpp::as<std::string>(type_sexp));
    }

    // kind == "call"
    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];

    static const std::set<std::string> bool_ops = {
        "==", "!=", "<", "<=", ">", ">=", "&", "|", "!", "xor", "is.na", "is.nan", "%in%", "between"
    };
    if (bool_ops.count(op)) return cudf::data_type{cudf::type_id::BOOL8};

    static const std::set<std::string> float_ops = {
        "/", "^", "sqrt", "log", "log2", "log10", "exp", "floor", "ceil", "sin", "cos", "tan"
    };
    if (float_ops.count(op)) return cudf::data_type{cudf::type_id::FLOAT64};

    if (op == "-" && args.size() == 1) {
        // unary minus preserves the operand's type
        return resolve_static_type(args[0], ctx);
    }

    if (op == "abs") {
        return resolve_static_type(args[0], ctx);
    }
    // round() is a double in R whatever x is (F67)
    if (op == "round") return cudf::data_type{cudf::type_id::FLOAT64};

    // Phase 4: if_else()/case_when()/coalesce() unify their "value position"
    // args (never `cond`); na_if() just keeps `x`'s own type. Mirrors R/ir.R's
    // type_if_else()/type_case_when()/type_coalesce()/type_na_if() exactly
    // (see unify_value_types()'s own doc comment for why this can't throw
    // here the way the R side does).
    if (op == "if_else") {
        std::vector<cudf::data_type> value_types;
        value_types.push_back(resolve_static_type(args[1], ctx));
        value_types.push_back(resolve_static_type(args[2], ctx));
        if (args.size() == 4) value_types.push_back(resolve_static_type(args[3], ctx));
        return unify_value_types(value_types);
    }
    if (op == "case_when") {
        int n_when = (args.size() - 1) / 2;
        std::vector<cudf::data_type> value_types;
        for (int i = 0; i < n_when; ++i) {
            value_types.push_back(resolve_static_type(args[2 * i + 1], ctx));
        }
        value_types.push_back(resolve_static_type(args[args.size() - 1], ctx));
        return unify_value_types(value_types);
    }
    if (op == "coalesce") {
        std::vector<cudf::data_type> value_types;
        for (int i = 0; i < args.size(); ++i) {
            value_types.push_back(resolve_static_type(args[i], ctx));
        }
        return unify_value_types(value_types);
    }
    if (op == "na_if") {
        return resolve_static_type(args[0], ctx);
    }
    // F61: recode_lookup(x, keys, values, default, missing) has the values' type.
    if (op == "recode_lookup") {
        return resolve_static_type(args[2], ctx);
    }

    // replace_when(x, cond1 ~ val1, ...): type-stable to x (arg 0) -- see
    // R/ir.R's type_replace_when()/ir_parse_replace_when()/
    // ir_parse_replace_values() (Phase 4 wave 2).
    if (op == "replace_when") {
        return resolve_static_type(args[0], ctx);
    }

    if (op == "+" || op == "-" || op == "*" || op == "%%" || op == "%/%") {
        // Approximates infer_mutate_output_type() for the purpose of typing an
        // intermediate literal only -- the real output_type always comes from R.
        // A bare untyped NA adopts its sibling's type, so it doesn't count.
        // Logical-only operands give an integer, as in R (F42).
        int best = 0;
        bool any_operand = false;
        for (int i = 0; i < args.size(); ++i) {
            Rcpp::List a = args[i];
            if (ir_kind(a) == "lit" && Rf_isNull(a["type"]) && ir_lit_is_na(a)) continue;
            any_operand = true;
            cudf::data_type t = resolve_static_type(a, ctx);
            int r = promotion_rank(t.id());
            if (r > best) best = r;
        }
        if (!any_operand) return cudf::data_type{cudf::type_id::FLOAT64};
        if (best == 0) best = 1;
        return cudf::data_type{type_by_promotion_rank(best)};
    }

    // Phase 11 L5/L6: every new op's declared GPU type (R/ir.R's own
    // registry `type` functions, mirrored here so nested usage inside an
    // AST-native op -- comparisons, arithmetic -- resolves the REAL type
    // rather than falling through to the generic FLOAT64 default below,
    // which would otherwise cause build_ast()'s operand-type-matching logic
    // (see its own "AST operand type matching" note) to skip a cast that's
    // actually needed, or wrongly skip flagging a STRING operand (see
    // op_dispatches_to_ast()'s updated "call" branch above) -- both would
    // surface as a cudf "non-matching operand types" throw at
    // compute_column() time. Every one of these ops' own apply_handler()
    // case (below) already returns a column of exactly this declared type
    // (datetime accessors cast INT16 -> INT32 immediately, string ops are
    // genuinely STRING/BOOL8-native), so this is never an approximation the
    // way the arithmetic branch just above is.
    static const std::set<std::string> string_ops = {
        "toupper", "tolower", "substr", "trimws", "sub", "gsub", "paste_cols",
        "factor_labels"  // F50
    };
    if (string_ops.count(op)) return cudf::data_type{cudf::type_id::STRING};

    static const std::set<std::string> bool_string_ops = {"grepl", "starts_with", "ends_with"};
    if (bool_string_ops.count(op)) return cudf::data_type{cudf::type_id::BOOL8};

    static const std::set<std::string> int32_ops = {
        "nchar", "year", "month", "day", "hour", "minute", "second", "quarter", "yday", "wday",
        "cast_int32", "factor_codes",  // F50
        "rw_agg_i32"  // F49
    };
    if (int32_ops.count(op)) return cudf::data_type{cudf::type_id::INT32};

    if (op == "date_add_days" || op == "date_sub_days") {
        return cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
    }
    // F46: a POSIXct shifted by a whole number of seconds keeps its type.
    if (op == "ts_add_us" || op == "ts_sub_us") return resolve_static_type(args[0], ctx);

    // F46: floor_date_<unit> / ceiling_date_<unit> / round_date_<unit> keep
    // their operand's timestamp type.
    if (is_round_date_op(op)) return resolve_static_type(args[0], ctx);

    // F41: the casts have fixed output types. Falling through to the FLOAT64
    // default made build_ast() retype a sibling timestamp operand to FLOAT64
    // and trip cudf's "non-matching operand types".
    if (op == "as_date") return cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
    if (op == "as_posixct") return cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};

    // F50: as.numeric() of a factor's codes.
    if (op == "cast_float64" || op == "second_dbl") return cudf::data_type{cudf::type_id::FLOAT64};

    // %in%'s first argument type, or any other unrecognized op: safe FLOAT64
    // default (matches ir_infer_type()'s bare-NA-in-isolation fallback).
    return cudf::data_type{cudf::type_id::FLOAT64};
}

// -----------------------------------------------------------------------------
// F42: integer semantics. R's integer +, -, * give NA (with a warning) when the
// result leaves +-.Machine$integer.max, and %/% / %% by 0L give NA, where cudf
// INT32 arithmetic wraps or returns garbage. A binary node of those ops whose
// operands are all INT32/BOOL8 (a bare NA literal adopts its sibling's type)
// is therefore not an AST op itself: apply_checked_int() (below) checks the
// range in INT64 and nulls the rows that are out of range. Its ancestors still
// fuse into one AST that references the materialized result like a column
// (ast_expressible()). Unary minus and abs() can't overflow and stay on the
// AST path.
// -----------------------------------------------------------------------------

inline int checked_int_kind(const std::string& op, Rcpp::List node, const eval_ctx& ctx) {
    int kind = 0;
    if (op == "+" || op == "-" || op == "*") kind = 1;
    else if (op == "%/%" || op == "%%") kind = 2;
    else return 0;

    Rcpp::List args = node["args"];
    if (args.size() != 2) return 0;
    bool any_operand = false;
    bool has_f64 = false;
    for (int i = 0; i < args.size(); ++i) {
        Rcpp::List a = args[i];
        if (ir_kind(a) == "lit" && Rf_isNull(a["type"]) && ir_lit_is_na(a)) continue;
        any_operand = true;
        cudf::type_id id = resolve_static_type(a, ctx).id();
        if (id == cudf::type_id::FLOAT64 && kind == 2) has_f64 = true;
        else if (id != cudf::type_id::INT32 && id != cudf::type_id::BOOL8) return 0;
    }
    // Kind 3 (F123): a double %% / %/% follows R's myfmod() / myfloor(), not
    // cudf's PYMOD / FLOOR_DIV (apply_double_mod()).
    if (has_f64) return 3;
    return any_operand ? kind : 0;
}

// -----------------------------------------------------------------------------
// make_literal(): the scalar-ownership pattern (section 2.2). `scalars`
// owns the concrete cudf::scalar; `tree` owns the ast::literal referencing
// it. Both must outlive the compute_column() call that uses the resulting
// tree. NA handling: `force_na` (the IR node's own `na` flag) OR the R
// value itself being NA-for-its-type both produce a scalar constructed with
// is_valid = false (`set_valid`-equivalent via the scalar's own ctor).
// -----------------------------------------------------------------------------

// F67: a FLOAT64 scalar that really holds `v` on the device. cudf's
// numeric_scalar constructor stores the value with device_uvector::
// set_element_async(), which memsets the element whenever `value == 0`; since
// -0.0 == 0.0, a scalar built from -0 holds +0, and so would every AST
// literal, fill column, copy_if_else operand and shift fill taken from it.
// A -0 is therefore built from a placeholder and its bits copied in.
inline std::unique_ptr<cudf::numeric_scalar<double>> make_f64_scalar(double v, bool valid) {
    if (valid && v == 0.0 && std::signbit(v)) {
        static const double neg_zero = -0.0;
        auto s = std::make_unique<cudf::numeric_scalar<double>>(1.0, true);
        cuplyr::check_cuda(cudaMemcpyAsync(s->data(), &neg_zero, sizeof(double),
                                           cudaMemcpyHostToDevice,
                                           cuplyr::raw_stream(cudf::get_default_stream())),
                           "negative zero scalar");
        return s;
    }
    return std::make_unique<cudf::numeric_scalar<double>>(v, valid);
}

// F67: an AST (cudf::ast::tree) with the literals it points at kept next to
// it. A node used twice is evaluated twice (the AST has no common
// subexpressions).
struct f64_ast {
    cudf::ast::tree tree;
    std::deque<cudf::numeric_scalar<double>> lits;

    const cudf::ast::expression& col(int i) { return tree.emplace<cudf::ast::column_reference>(i); }
    const cudf::ast::expression& lit(double v) {
        lits.emplace_back(v, true);
        return tree.emplace<cudf::ast::literal>(lits.back());
    }
    const cudf::ast::expression& op1(cudf::ast::ast_operator o, const cudf::ast::expression& a) {
        return tree.emplace<cudf::ast::operation>(o, a);
    }
    const cudf::ast::expression& op2(cudf::ast::ast_operator o, const cudf::ast::expression& a,
                                     const cudf::ast::expression& b) {
        return tree.emplace<cudf::ast::operation>(o, a, b);
    }
};

inline std::unique_ptr<cudf::scalar> build_scalar(const std::string& type_str,
                                                   SEXP value_sexp,
                                                   bool force_na) {
    cudf::data_type dtype = expr_type_from_str(type_str);
    bool is_na = force_na || Rf_isNull(value_sexp);

    // F96: an integer64 value is int64 bits, never a double or an int. Only an
    // INT64 target reads them; a non-NA one anywhere else would be garbage.
    if (!is_na && dtype.id() != cudf::type_id::INT64 && TYPEOF(value_sexp) == REALSXP &&
        Rf_inherits(value_sexp, "integer64")) {
        Rcpp::stop("internal error: an integer64 value cannot be built as a %s scalar", type_str);
    }

    switch (dtype.id()) {
        case cudf::type_id::FLOAT64: {
            double v = 0.0;
            if (!is_na) {
                v = Rcpp::as<double>(value_sexp);
                // Only NA_real_ is null; a NaN literal is a NaN value, as on upload.
                if (R_IsNA(v)) is_na = true;
            }
            return make_f64_scalar(v, !is_na);
        }
        case cudf::type_id::INT32: {
            int32_t v = 0;
            if (!is_na) {
                int rv = Rcpp::as<int>(value_sexp);
                if (rv == NA_INTEGER) {
                    is_na = true;
                } else {
                    v = static_cast<int32_t>(rv);
                }
            }
            return std::make_unique<cudf::numeric_scalar<int32_t>>(v, !is_na);
        }
        case cudf::type_id::INT64: {
            int64_t v = 0;
            if (!is_na && TYPEOF(value_sexp) == REALSXP && Rf_inherits(value_sexp, "integer64")) {
                // a bit64::integer64 literal holds the int64 bits; INT64_MIN is its NA
                if (Rf_xlength(value_sexp) < 1) {
                    is_na = true;
                } else {
                    v = *reinterpret_cast<const int64_t*>(REAL(value_sexp));
                    if (v == std::numeric_limits<int64_t>::min()) is_na = true;
                }
            } else if (!is_na) {
                double rv = Rcpp::as<double>(value_sexp);
                if (Rcpp::NumericVector::is_na(rv)) {
                    is_na = true;
                } else {
                    v = static_cast<int64_t>(rv);
                }
            }
            return std::make_unique<cudf::numeric_scalar<int64_t>>(v, !is_na);
        }
        case cudf::type_id::BOOL8: {
            bool v = false;
            if (!is_na) {
                int rv = Rcpp::as<int>(value_sexp);
                if (rv == NA_LOGICAL) {
                    is_na = true;
                } else {
                    v = (rv != 0);
                }
            }
            return std::make_unique<cudf::numeric_scalar<bool>>(v, !is_na);
        }
        case cudf::type_id::STRING: {
            std::string v;
            if (!is_na) {
                if (sexp_is_na_string(value_sexp)) {
                    is_na = true;
                } else {
                    v = r_scalar_utf8(value_sexp);
                }
            }
            return std::make_unique<cudf::string_scalar>(v, !is_na);
        }
        // Phase 11 L3: timestamp literals. R only ever hands `value_sexp` in
        // one of two native conventions -- a `Date` (whole days since
        // epoch, gpu_type_from_r() -> "TIMESTAMP_DAYS") or a `POSIXct`
        // (fractional *seconds* since epoch, "TIMESTAMP_MICROSECONDS")
        // literal, per ir_lit_from_r()/gpu_type_from_r() -- so TIMESTAMP_DAYS
        // treats the raw double as whole days, while every sub-day
        // granularity (SECONDS/MILLISECONDS/MICROSECONDS/NANOSECONDS) treats
        // it as POSIXct's own seconds-since-epoch convention and scales up,
        // exactly mirroring transfer_io.cpp's posixct_to_gpu()
        // (`llround(x * 1e6)` for microseconds). A schema column of a
        // granularity other than these two only ever arises via an explicit
        // cast (bind_rows()/join type promotion), never a bare R literal, so
        // this convention is the only one a literal node can ever need.
        case cudf::type_id::TIMESTAMP_DAYS: {
            int32_t v = 0;
            if (!is_na) {
                double rv = Rcpp::as<double>(value_sexp);
                // Non-finite or beyond int32 days: null, not an undefined
                // cast (R/ir.R routes such literals to the CPU first).
                if (!(rv >= -2147483648.0 && rv < 2147483648.0)) {
                    is_na = true;
                } else {
                    v = static_cast<int32_t>(rv);
                }
            }
            return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_D>>(
                cudf::duration_D{v}, !is_na);
        }
        case cudf::type_id::TIMESTAMP_SECONDS: {
            int64_t v = 0;
            if (!is_na) {
                double rv = Rcpp::as<double>(value_sexp);
                if (!(rv >= -9223372036854775808.0 && rv < 9223372036854775808.0)) {
                    is_na = true;
                } else {
                    v = static_cast<int64_t>(std::llround(rv));
                }
            }
            return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_s>>(
                cudf::duration_s{v}, !is_na);
        }
        case cudf::type_id::TIMESTAMP_MILLISECONDS: {
            int64_t v = 0;
            if (!is_na) {
                double rv = Rcpp::as<double>(value_sexp);
                if (!(rv * 1e3 >= -9223372036854775808.0 && rv * 1e3 < 9223372036854775808.0)) {
                    is_na = true;
                } else {
                    v = static_cast<int64_t>(std::llround(rv * 1e3));
                }
            }
            return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_ms>>(
                cudf::duration_ms{v}, !is_na);
        }
        case cudf::type_id::TIMESTAMP_MICROSECONDS: {
            int64_t v = 0;
            if (!is_na) {
                double rv = Rcpp::as<double>(value_sexp);
                if (!(rv * 1e6 >= -9223372036854775808.0 && rv * 1e6 < 9223372036854775808.0)) {
                    is_na = true;
                } else {
                    v = static_cast<int64_t>(std::llround(rv * 1e6));
                }
            }
            return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_us>>(
                cudf::duration_us{v}, !is_na);
        }
        case cudf::type_id::TIMESTAMP_NANOSECONDS: {
            int64_t v = 0;
            if (!is_na) {
                double rv = Rcpp::as<double>(value_sexp);
                if (!(rv * 1e9 >= -9223372036854775808.0 && rv * 1e9 < 9223372036854775808.0)) {
                    is_na = true;
                } else {
                    v = static_cast<int64_t>(std::llround(rv * 1e9));
                }
            }
            return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_ns>>(
                cudf::duration_ns{v}, !is_na);
        }
        default:
            Rcpp::stop("Unsupported literal type: %s", type_str.c_str());
    }
}

// Wraps a just-built scalar in an ast::literal and hands ownership of the
// scalar to `scalars` so it outlives the tree/compute_column() call.
inline cudf::ast::literal const& emplace_literal(std::unique_ptr<cudf::scalar> s,
                                                  cudf::ast::tree& tree,
                                                  std::vector<std::unique_ptr<cudf::scalar>>& scalars) {
    scalars.push_back(std::move(s));
    cudf::scalar& ref = *scalars.back();
    switch (ref.type().id()) {
        case cudf::type_id::FLOAT64:
            return tree.emplace<cudf::ast::literal>(static_cast<cudf::numeric_scalar<double>&>(ref));
        case cudf::type_id::INT32:
            return tree.emplace<cudf::ast::literal>(static_cast<cudf::numeric_scalar<int32_t>&>(ref));
        case cudf::type_id::INT64:
            return tree.emplace<cudf::ast::literal>(static_cast<cudf::numeric_scalar<int64_t>&>(ref));
        case cudf::type_id::BOOL8:
            return tree.emplace<cudf::ast::literal>(static_cast<cudf::numeric_scalar<bool>&>(ref));
        case cudf::type_id::STRING:
            return tree.emplace<cudf::ast::literal>(static_cast<cudf::string_scalar&>(ref));
        case cudf::type_id::TIMESTAMP_DAYS:
            return tree.emplace<cudf::ast::literal>(
                static_cast<cudf::timestamp_scalar<cudf::timestamp_D>&>(ref));
        case cudf::type_id::TIMESTAMP_SECONDS:
            return tree.emplace<cudf::ast::literal>(
                static_cast<cudf::timestamp_scalar<cudf::timestamp_s>&>(ref));
        case cudf::type_id::TIMESTAMP_MILLISECONDS:
            return tree.emplace<cudf::ast::literal>(
                static_cast<cudf::timestamp_scalar<cudf::timestamp_ms>&>(ref));
        case cudf::type_id::TIMESTAMP_MICROSECONDS:
            return tree.emplace<cudf::ast::literal>(
                static_cast<cudf::timestamp_scalar<cudf::timestamp_us>&>(ref));
        case cudf::type_id::TIMESTAMP_NANOSECONDS:
            return tree.emplace<cudf::ast::literal>(
                static_cast<cudf::timestamp_scalar<cudf::timestamp_ns>&>(ref));
        default:
            Rcpp::stop("Unsupported literal scalar type");
    }
}

inline cudf::ast::literal const& make_literal(const std::string& type_str,
                                               SEXP value_sexp,
                                               bool force_na,
                                               cudf::ast::tree& tree,
                                               std::vector<std::unique_ptr<cudf::scalar>>& scalars) {
    return emplace_literal(build_scalar(type_str, value_sexp, force_na), tree, scalars);
}

// -----------------------------------------------------------------------------
// ast_expressible(): true iff `node` collapses into (part of) a single
// compute_column() kernel. See deviation note "1." at the top of this file
// for why `ctx` is required (col nodes carry no type of their own).
// -----------------------------------------------------------------------------

inline bool ast_expressible(Rcpp::List node, const eval_ctx& ctx) {
    std::string kind = ir_kind(node);

    if (kind == "col") {
        int idx = Rcpp::as<int>(node["index"]);
        return ctx.cols[idx].type().id() != cudf::type_id::STRING;
    }

    if (kind == "lit") {
        SEXP type_sexp = node["type"];
        if (Rf_isNull(type_sexp)) return true;  // bare NA: type resolved at build time, assumed non-string
        return Rcpp::as<std::string>(type_sexp) != "STRING";
    }

    // kind == "call"
    std::string op = Rcpp::as<std::string>(node["op"]);
    // #271: log10()/log2() are their own kernels (apply_log_exact()), which
    // build_ast() materializes and references like a column, so they never stop
    // their ancestors from fusing.
    if (op == "log10" || op == "log2") return true;
    cudf::ast::ast_operator dummy;
    if (!ast_op_from_name(op, dummy)) return false;
    // F42: a checked integer op is its own kernel (apply_checked_int()), which
    // build_ast() materializes and references like a column, so it never stops
    // its ancestors from fusing.
    if (checked_int_kind(op, node, ctx) != 0) return true;

    Rcpp::List args = node["args"];
    for (int i = 0; i < args.size(); ++i) {
        if (!ast_expressible(args[i], ctx)) return false;
    }
    return true;
}

// F55: can the FLOAT64 expression `node` only be NaN where a column it reads is
// NaN? Then a missingness-sensitive consumer (is.na(), a comparison) can read
// the columns through nan_as_null() and keep the expression inline, instead of
// materializing it to look for NaN. True for a column, abs/floor/ceil/exp/unary
// minus of such an expression, and +, -, * of one with a finite literal (not
// zero for *). False for anything that can make a NaN out of non-NaN inputs:
// x / y, x ^ y, x %% y, sqrt/log/sin/cos/tan, and +, -, * of two expressions
// (Inf - Inf, 0 * Inf).
inline bool nan_only_from_leaves(Rcpp::List node) {
    std::string kind = ir_kind(node);
    if (kind == "col") return true;
    if (kind != "call") return false;
    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];
    if (args.size() == 1) {
        if (op != "abs" && op != "floor" && op != "ceil" && op != "exp" && op != "-") return false;
        return nan_only_from_leaves(args[0]);
    }
    if (args.size() != 2 || (op != "+" && op != "-" && op != "*")) return false;
    for (int i = 0; i < 2; ++i) {
        Rcpp::List lit = args[i];
        if (ir_kind(lit) != "lit") continue;
        if (ir_lit_is_na(lit) || Rf_isNull(lit["type"])) return false;
        std::string ty = Rcpp::as<std::string>(lit["type"]);
        if (ty != "FLOAT64" && ty != "INT32") return false;
        double v = Rcpp::as<double>(lit["value"]);
        if (!std::isfinite(v) || (op == "*" && v == 0.0)) return false;
        return nan_only_from_leaves(args[1 - i]);
    }
    return false;
}

// A column reference of the AST under construction: the column `idx` of ctx, or
// its number among the columns recorded so far when ctx.ast_refs is set.
inline cudf::ast::expression const& ast_col_ref(cudf::ast::tree& tree, eval_ctx& ctx, cudf::size_type idx) {
    if (ctx.ast_refs) {
        auto it = ctx.ast_refs->pos.find(idx);
        if (it == ctx.ast_refs->pos.end()) {
            it = ctx.ast_refs->pos.emplace(idx, static_cast<int>(ctx.ast_refs->used.size())).first;
            ctx.ast_refs->used.push_back(idx);
        }
        return tree.emplace<cudf::ast::column_reference>(it->second);
    }
    return tree.emplace<cudf::ast::column_reference>(idx);
}

// -----------------------------------------------------------------------------
// build_ast(): builds `node` (assumed ast_expressible(), possibly with
// non-expressible descendants that get materialize()'d and referenced by
// column_reference) into `tree`, returning a reference into it.
// -----------------------------------------------------------------------------

inline cudf::ast::expression const& build_ast(Rcpp::List node,
                                               cudf::ast::tree& tree,
                                               std::vector<std::unique_ptr<cudf::scalar>>& scalars,
                                               eval_ctx& ctx,
                                               const std::string& type_hint) {
    std::string kind = ir_kind(node);

    if (kind == "col") {
        int idx = Rcpp::as<int>(node["index"]);
        if (ctx.nan_leaves) idx = ctx.nan_as_null(idx);  // F55
        return ast_col_ref(tree, ctx, idx);
    }

    if (kind == "lit") {
        bool na = ir_lit_is_na(node);
        std::string type_str;
        if (!type_hint.empty()) {
            // Caller wants this literal built as a specific type -- either a
            // bare NA adopting its sibling's type (section 1.2), or a typed
            // literal that must be *retyped* to match a mismatched sibling's
            // type (see the "AST operand type matching" note on build_ast()
            // above the call-handling code below).
            type_str = type_hint;
        } else if (!Rf_isNull(node["type"])) {
            type_str = Rcpp::as<std::string>(node["type"]);
        } else {
            type_str = "FLOAT64";  // isolated bare NA, no hint available
        }
        return make_literal(type_str, node["value"], na, tree, scalars);
    }

    // kind == "call"
    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];

    cudf::ast::ast_operator ast_op;
    if (!ast_op_from_name(op, ast_op)) {
        // Not actually ast-native (shouldn't happen if the caller checked
        // ast_expressible() first) -- fall back to materializing it whole.
        cudf::size_type idx = materialize(node, ctx);
        return ast_col_ref(tree, ctx, idx);
    }
    if (checked_int_kind(op, node, ctx) != 0) {
        // F42: a checked integer op is its own kernel (apply_handler()); the
        // parent references the materialized column.
        cudf::size_type idx = materialize(node, ctx);
        return ast_col_ref(tree, ctx, idx);
    }

    // --- AST operand type matching ---
    // Header-signature surprise (verified empirically, not documented in
    // section 0): libcudf's AST evaluator requires a binary operation's two
    // operands to have EXACTLY matching cudf types -- it throws "An AST
    // expression was provided non-matching operand types" otherwise, even
    // for combinations that would freely promote in R (e.g. an INT32 column
    // and a FLOAT64 literal for `/`). Matching-type inputs DO still promote
    // correctly on the *output* side (confirmed empirically: POW(INT32,
    // INT32) -> FLOAT64; TRUE_DIV(INT32, INT32) -> FLOAT64) -- the AST layer
    // just never promotes *inputs* for you.
    //
    // Fix: resolve each argument's static type (treating a bare-NA literal
    // as adopting its sibling's type, per section 1.2), and for a binary op
    // whose two operand types differ, retype/cast the narrower one up to
    // the wider one (promotion_rank(), the same BOOL8<INT32<INT64<FLOAT64
    // hierarchy as resolve_static_type()'s arithmetic branch) before
    // building it:
    //   - a literal operand is simply rebuilt at the target type (no cast
    //     op needed -- see the lit branch above using `type_hint`).
    //   - a column/expression operand is wrapped in an AST CAST_TO_INT64 /
    //     CAST_TO_FLOAT64 operation() when the target is one of those two
    //     (the only two widening targets the ast_operator enum offers; this
    //     covers every mismatch this schema's type universe can produce
    //     except a bare BOOL8-vs-INT32 mismatch promoting to INT32, which
    //     has no AST cast target at all -- for that one case only, fall
    //     back to materializing the operand as a real column and casting it
    //     with cudf::cast() (unary.hpp), which supports any target type.
    bool is_binary = args.size() == 2;
    std::vector<cudf::data_type> resolved(args.size());
    std::vector<bool> is_unresolved_na(args.size(), false);
    for (int i = 0; i < args.size(); ++i) {
        Rcpp::List a = args[i];
        is_unresolved_na[i] = ir_kind(a) == "lit" && Rf_isNull(a["type"]) && ir_lit_is_na(a);
        if (!is_unresolved_na[i]) resolved[i] = resolve_static_type(a, ctx);
    }
    for (int i = 0; i < args.size(); ++i) {
        if (!is_unresolved_na[i]) continue;
        bool found = false;
        for (int j = 0; j < args.size(); ++j) {
            if (j == i || is_unresolved_na[j]) continue;
            resolved[i] = resolved[j];
            found = true;
            break;
        }
        if (!found) resolved[i] = cudf::data_type{cudf::type_id::FLOAT64};
    }

    cudf::data_type target = resolved[0];
    if (is_binary && promotion_rank(resolved[1].id()) > promotion_rank(resolved[0].id())) {
        target = resolved[1];
    }

    // libcudf 26.x's floating-point AST functors accept only a floating-point
    // operand (25.12 let C++ convert an integer one silently), so the operand
    // is cast to FLOAT64. The node's own type is FLOAT64 already
    // (resolve_static_type()), so no parent sees a different type. abs() of a
    // logical needs a signed operand too, but that cast is made in R (the "abs"
    // parse hook wraps a BOOL8 argument in cast_int32), so the IR type, the
    // static type here and the computed column all agree.
    if (args.size() == 1 && !is_unresolved_na[0]) {
        if (op == "sqrt" || op == "exp" || op == "log" || op == "sin" || op == "cos" ||
            op == "tan" || op == "floor" || op == "ceil") {
            target = cudf::data_type{cudf::type_id::FLOAT64};
        }
    }
    // `^` is always computed in doubles (R's integer ^ integer is a double):
    // libcudf 26.x's POW on two integers is an integer power, which truncates a
    // negative exponent's result to 0 and is not defined for BOOL8 at all.
    if (op == "^") {
        target = cudf::data_type{cudf::type_id::FLOAT64};
    }
    const bool retype_unary = args.size() == 1 && !is_unresolved_na[0] &&
                              resolved[0].id() != target.id();

    // F55: the missingness-sensitive consumers (is.na() and the six comparisons)
    // read a FLOAT64 operand with NaN as null, as R does (`NaN > 1` is NA,
    // `is.na(NaN)` is TRUE). A FLOAT64 column goes through nan_as_null(); a
    // computed FLOAT64 operand is materialized first. Both stay inline when the
    // data holds no NaN, so the kernel is the non-nullable one. A NaN literal is
    // a null scalar. An in-AST guard instead would force the (much slower)
    // nullable kernel on every comparison.
    //
    // #67: `!`, `&` and `|` read a FLOAT64 operand the same way (as.logical(NaN)
    // is NA, so `!NaN` and `NaN & TRUE` are NA). Their BOOL8 operands are
    // untouched (nan_operand needs a FLOAT64 operand).
    const bool nan_sensitive = ir_op_is_comparison(op) || op == "is.na" ||
                               op == "!" || op == "&" || op == "|";

    std::vector<std::reference_wrapper<cudf::ast::expression const>> operand_refs;
    operand_refs.reserve(args.size());
    for (int i = 0; i < args.size(); ++i) {
        Rcpp::List a = args[i];
        bool needs_cast = (is_binary || retype_unary) && !is_unresolved_na[i] &&
                          resolved[i].id() != target.id();
        std::string hint = is_unresolved_na[i] || (needs_cast && ir_kind(a) == "lit")
                                ? expr_type_to_str(target)
                                : std::string();

        if (ir_kind(a) == "lit") {
            // Bare-NA adoption or a mismatched typed literal: both handled
            // by the lit branch's `hint` override -- rebuild at the target
            // type directly, no AST cast operation needed.
            if (nan_sensitive && ir_lit_is_nan(a)) {
                Rcpp::List null_lit = Rcpp::clone(a);
                null_lit["na"] = true;
                operand_refs.push_back(build_ast(null_lit, tree, scalars, ctx, hint));
            } else {
                operand_refs.push_back(build_ast(a, tree, scalars, ctx, hint));
            }
            continue;
        }

        const bool nan_operand = nan_sensitive && !is_unresolved_na[i] &&
                                 resolved[i].id() == cudf::type_id::FLOAT64;
        // A FLOAT64 operand that can only be NaN where its columns are
        // (nan_only_from_leaves()) stays inline, reading those columns with NaN
        // as null; any other computed one is materialized and then scanned.
        const bool nan_inline = nan_operand && nan_only_from_leaves(a) && ast_expressible(a, ctx);
        cudf::ast::expression const& built = nan_inline
            ? [&]() -> cudf::ast::expression const& {
                  nan_leaves_scope scope(ctx);
                  return build_ast(a, tree, scalars, ctx, hint);
              }()
            : nan_operand
                ? ast_col_ref(tree, ctx, ctx.nan_as_null(materialize(a, ctx)))
                : ast_expressible(a, ctx)
                    ? build_ast(a, tree, scalars, ctx, hint)
                    : ast_col_ref(tree, ctx, materialize(a, ctx));

        if (!needs_cast) {
            operand_refs.push_back(built);
            continue;
        }

        cudf::ast::ast_operator cast_op;
        if (ast_cast_op_for_type(target.id(), cast_op)) {
            operand_refs.push_back(tree.emplace<cudf::ast::operation>(cast_op, built));
        } else {
            // Rare fallback (e.g. BOOL8-vs-INT32 promoting to INT32, which
            // has no AST cast target): materialize the operand as a real
            // column and cast it at the column level instead, referencing
            // the result by column_reference.
            cudf::size_type idx = materialize(a, ctx);
            auto casted = cudf::cast(ctx.cols[idx], target);
            cudf::size_type casted_idx = ctx.push(std::move(casted));
            operand_refs.push_back(ast_col_ref(tree, ctx, casted_idx));
        }
    }

    // Unary `-x`: no NEG in the ast_operator enum (section 2.3); lower to
    // SUB(typed-zero, x) so INT32 stays INT32 rather than promoting to
    // FLOAT64 the way a naive "0.0 - x" would. A float must flip the sign of
    // a zero too (R: -(0) is -0, and `x / -0` is -Inf), which 0 - x does not
    // (0 - 0 is +0), so floats are multiplied by -1.0: exact for every value
    // including +-0, +-Inf and NaN. Integers have no signed zero.
    if (op == "-" && args.size() == 1) {
        std::string zero_type = expr_type_to_str(resolve_static_type(args[0], ctx));
        if (zero_type == "FLOAT64" || zero_type == "FLOAT32") {
            cudf::ast::expression const& neg_one =
                make_literal(zero_type, Rcpp::wrap(-1.0), false, tree, scalars);
            return tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::MUL, neg_one,
                                                      operand_refs[0].get());
        }
        cudf::ast::expression const& zero_lit = make_literal(zero_type, Rcpp::wrap(0), false, tree, scalars);
        return tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::SUB, zero_lit, operand_refs[0].get());
    }

    if (operand_refs.size() == 1) {
        return tree.emplace<cudf::ast::operation>(ast_op, operand_refs[0].get());
    }
    return tree.emplace<cudf::ast::operation>(ast_op, operand_refs[0].get(), operand_refs[1].get());
}

// -----------------------------------------------------------------------------
// build_join_ast() (Phase 7 J7, scratchpad/phase7_joins_design.md section
// 1.4): a sibling of build_ast() for a non-equi join_by() CONDITION IR only
// (built by R/join.R's join_cond_ir_from_spec() + ir_bind_join()). Much
// smaller than build_ast() by construction, not by omission:
//
//   - Every "col" node already carries an explicit `side` field (0 =
//     left/x, 1 = right/y -- see ir_bind_join()'s R-side docs for why this
//     is an explicit tag rather than a lookup-order convention: a self-join
//     has identical left/right schemas, so name-based single-schema
//     resolution can't tell which side a column belongs to). That resolves
//     here into a cudf::ast::column_reference(index, table_reference); the
//     table_reference is LEFT/RIGHT as cudf sees the PHYSICAL argument
//     slots this predicate will be evaluated against, which can be SWAPPED
//     from the logical left(x)/right(y) roles when `swap_sides` is true --
//     gpu_cond_join()'s right_join() route reframes a native right_join()
//     with a non-equi condition as mixed_left_join()/conditional_left_join()
//     with x and y's physical roles swapped (see that function's own
//     comment, src/ops_join.cpp, for the full derivation); `index` is
//     always that column's own position within its LOGICAL side's table
//     (x_view/y_view), unaffected by the swap -- only which AST table slot
//     it's tagged as changes.
//   - There is NO literal-node handling and no materialize()/
//     apply_handler() escape hatch at all: join_by() itself only ever
//     accepts column-to-column comparisons (`join_by(a >= 5)` is a dplyr
//     PARSE error before this package ever sees it), so a join condition IR
//     tree is, structurally, always exactly "&"-folded comparison ("==",
//     "!=", ">=", ">", "<=", "<") nodes over "col" leaves. Any other shape
//     reaching here is an internal bug (unreachable from join_by()) and
//     Rcpp::stop()s accordingly rather than silently mis-lowering it.
//   - Operand type matching reuses the exact same promotion_rank()/
//     ast_cast_op_for_type() machinery build_ast() uses just above (see its
//     own "AST operand type matching" note): an INT32 key compared against
//     a FLOAT64 key needs the INT32 side wrapped in a CAST_TO_FLOAT64
//     operation() before cudf's AST evaluator accepts the comparison (it
//     requires exactly matching operand types, unlike R/dplyr's own
//     implicit-promotion comparison semantics). A BOOL8-vs-INT32 mismatch
//     (promoting to INT32, which has no AST cast target at all, per
//     ast_cast_op_for_type()'s own doc) has no materialize-and-cudf::cast()
//     fallback here -- unreachable from any join_by() this package accepts
//     as natively supported (join_by_natively_supported(), R/join.R, only
//     screens out STRING columns; a genuine BOOL8-vs-non-INT32-numeric join
//     key is an extremely unusual shape) -- Rcpp::stop()s with a clear
//     message instead of silently misbehaving.
// -----------------------------------------------------------------------------

inline cudf::data_type join_col_type(int side, int index,
                                      const cudf::table_view& x_view,
                                      const cudf::table_view& y_view) {
    return (side == 1) ? y_view.column(index).type() : x_view.column(index).type();
}

// `na_matches_na`: dplyr's `na_matches = "na"` default (Phase 7 J7 finding,
// verified empirically against dplyr 1.2.1 -- NOT documented in the design
// doc's "NULL predicate result excludes the pair" note, which only holds
// for `na_matches = "never"`): for the equality-INCLUSIVE comparison
// operators ("==", ">=", "<="), a NA on BOTH sides is treated as a genuine
// match (`inner_join(data.frame(a=NA), data.frame(b=NA), by=join_by(a >=
// b))` returns ONE row, not zero) -- exactly as if `na_matches = "na"`
// generalizes dplyr's own equi-join NA-matching convention to every
// inclusive comparison, not just `==`. A NA on only ONE side never
// matches, and the STRICT operators (">", "<") never match NA at all
// regardless of `na_matches` (verified: `a > b` with both NA returns 0
// rows even under the default). `na_matches = "never"` (`na_matches_na =
// false` here) disables this entirely, which is exactly cudf's native
// null-propagating AST comparison behavior already (a NULL operand makes
// the comparison NULL, and mixed_join/conditional_join drop any pair whose
// predicate is NULL) -- so the fix below only ever adds work for the
// default case, and only for "==" (unreachable here in practice --
// join_cond_spec() always splits "==" into the equi-key subset instead,
// see R/join.R -- but handled defensively)/"=>"/"<=".
//
// #67: dplyr (vctrs, nan_distinct = TRUE) also matches a NaN to a NaN under the
// inclusive operators. A NaN is not null here (F55 keeps it a value), so the
// comparison is false for it; when BOTH operands are natively FLOAT64 a
// "both NaN" branch (`x != x` is the AST's NaN test) is ORed in next to the
// "both null" one. The pair is evaluated per row pair, so the branch is added
// only when `nan_pair(lhs_view_col, rhs_view_col)` says both columns hold a NaN.
using join_nan_pair_fn = std::function<bool(cudf::column_view const&, cudf::column_view const&)>;

inline cudf::ast::expression const& build_join_ast(
    Rcpp::List node,
    cudf::ast::tree& tree,
    const cudf::table_view& x_view,
    const cudf::table_view& y_view,
    bool swap_sides,
    bool na_matches_na = true,
    const join_nan_pair_fn* nan_pair = nullptr) {

    std::string kind = ir_kind(node);

    if (kind == "col") {
        int side = Rcpp::as<int>(node["side"]);
        int index = Rcpp::as<int>(node["index"]);
        bool physically_left = swap_sides ? (side == 1) : (side == 0);
        cudf::ast::table_reference tref = physically_left
            ? cudf::ast::table_reference::LEFT
            : cudf::ast::table_reference::RIGHT;
        return tree.emplace<cudf::ast::column_reference>(index, tref);
    }

    if (kind != "call") {
        Rcpp::stop("internal: unsupported join condition IR node kind '%s' "
                   "(unreachable from join_by())", kind.c_str());
    }

    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];

    cudf::ast::ast_operator ast_op;
    if (!ast_op_from_name(op, ast_op)) {
        Rcpp::stop("internal: unsupported join condition operator '%s' "
                   "(unreachable from join_by())", op.c_str());
    }

    if (op == "&") {
        cudf::ast::expression const& lhs = build_join_ast(args[0], tree, x_view, y_view, swap_sides, na_matches_na, nan_pair);
        cudf::ast::expression const& rhs = build_join_ast(args[1], tree, x_view, y_view, swap_sides, na_matches_na, nan_pair);
        return tree.emplace<cudf::ast::operation>(ast_op, lhs, rhs);
    }

    // A comparison: both args are "col" nodes (join_by() never allows a
    // literal operand -- see the file-level note above).
    Rcpp::List lhs_node = args[0];
    Rcpp::List rhs_node = args[1];
    if (ir_kind(lhs_node) != "col" || ir_kind(rhs_node) != "col") {
        Rcpp::stop("internal: join condition comparison with a non-column "
                   "operand (unreachable from join_by())");
    }

    int lhs_side = Rcpp::as<int>(lhs_node["side"]);
    int lhs_index = Rcpp::as<int>(lhs_node["index"]);
    int rhs_side = Rcpp::as<int>(rhs_node["side"]);
    int rhs_index = Rcpp::as<int>(rhs_node["index"]);

    cudf::data_type lhs_type = join_col_type(lhs_side, lhs_index, x_view, y_view);
    cudf::data_type rhs_type = join_col_type(rhs_side, rhs_index, x_view, y_view);

    cudf::ast::expression const& lhs_ref = build_join_ast(lhs_node, tree, x_view, y_view, swap_sides, na_matches_na, nan_pair);
    cudf::ast::expression const& rhs_ref = build_join_ast(rhs_node, tree, x_view, y_view, swap_sides, na_matches_na, nan_pair);

    cudf::ast::expression const* lhs_final = &lhs_ref;
    cudf::ast::expression const* rhs_final = &rhs_ref;

    if (lhs_type.id() != rhs_type.id()) {
        cudf::data_type target = (promotion_rank(rhs_type.id()) > promotion_rank(lhs_type.id()))
            ? rhs_type : lhs_type;

        cudf::ast::ast_operator cast_op;
        if (!ast_cast_op_for_type(target.id(), cast_op)) {
            Rcpp::stop("internal: join condition operand type mismatch (%s vs %s) "
                       "has no AST cast path (unreachable from a natively "
                       "supported join_by())",
                       expr_type_to_str(lhs_type).c_str(), expr_type_to_str(rhs_type).c_str());
        }

        if (lhs_type.id() != target.id()) {
            lhs_final = &tree.emplace<cudf::ast::operation>(cast_op, lhs_ref);
        }
        if (rhs_type.id() != target.id()) {
            rhs_final = &tree.emplace<cudf::ast::operation>(cast_op, rhs_ref);
        }
    }

    cudf::ast::expression const& cmp =
        tree.emplace<cudf::ast::operation>(ast_op, *lhs_final, *rhs_final);

    // NA-reflexive fix (see this function's own file-level note just
    // above): "==", ">=", "<=" additionally match when BOTH operands are
    // NULL, under na_matches = "na" (the default). cudf's AST comparison
    // already yields NULL whenever either operand is NULL (excluding the
    // pair on its own for every OTHER shape -- one-sided NULL, or a strict
    // ">"/"<" with both NULL, matches dplyr's own observed behavior with no
    // further change needed), so this only needs to OR in an extra
    // "both-null" branch for the three inclusive operators.
    bool is_inclusive_cmp = (op == "==" || op == ">=" || op == "<=");
    if (!na_matches_na || !is_inclusive_cmp) {
        return cmp;
    }

    cudf::ast::expression const& lhs_is_null =
        tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::IS_NULL, *lhs_final);
    cudf::ast::expression const& rhs_is_null =
        tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::IS_NULL, *rhs_final);
    cudf::ast::expression const& both_null = tree.emplace<cudf::ast::operation>(
        cudf::ast::ast_operator::NULL_LOGICAL_AND, lhs_is_null, rhs_is_null);

    cudf::ast::expression const& matched = tree.emplace<cudf::ast::operation>(
        cudf::ast::ast_operator::NULL_LOGICAL_OR, cmp, both_null);

    if (nan_pair != nullptr && lhs_type.id() == cudf::type_id::FLOAT64 &&
        rhs_type.id() == cudf::type_id::FLOAT64 &&
        (*nan_pair)(lhs_side == 1 ? y_view.column(lhs_index) : x_view.column(lhs_index),
                    rhs_side == 1 ? y_view.column(rhs_index) : x_view.column(rhs_index))) {
        cudf::ast::expression const& lhs_nan = tree.emplace<cudf::ast::operation>(
            cudf::ast::ast_operator::NOT_EQUAL, *lhs_final, *lhs_final);
        cudf::ast::expression const& rhs_nan = tree.emplace<cudf::ast::operation>(
            cudf::ast::ast_operator::NOT_EQUAL, *rhs_final, *rhs_final);
        cudf::ast::expression const& both_nan = tree.emplace<cudf::ast::operation>(
            cudf::ast::ast_operator::NULL_LOGICAL_AND, lhs_nan, rhs_nan);
        return tree.emplace<cudf::ast::operation>(
            cudf::ast::ast_operator::NULL_LOGICAL_OR, matched, both_nan);
    }
    return matched;
}

// -----------------------------------------------------------------------------
// apply_checked_int() (F42): see checked_int_kind().
//
// Integer +, -, * (kind 1). A chain of them (up to kMaxFusedChecked nodes) is
// two compute_column() calls, both without a null literal (the nullable AST
// path is much slower) and a reduction:
//
//   value  the chain in INT32. cudf wraps on overflow; harmless, because every
//          row where some node left the range is nulled below.
//   ok     BOOL8, the AND (NULL_LOGICAL_AND) of one range test per node,
//          ABS(r) <= .Machine$integer.max, where r is that node's exact value
//          in INT64 (a plain, unguarded INT64 subtree over CAST_TO_INT64
//          leaves).
//
// `ok` is null where an operand is null and false only where a node's operands
// were all valid and its result left the range (R's NA, with a warning), so
// `all(ok)` skipping nulls is exactly "no overflow": no null-count heuristics,
// and a null in another branch can't hide an overflow (`(x * y) + z` with z
// NA: R still warns for x * y). On overflow the null mask of `value` becomes
// bools_to_mask(ok), which is valid only where ok is true.
//
// Wrapping is benign. A wrapped value (INT32 `value`, or the INT64 `r` of a
// node above a large product) exists only in a row where some node left the
// range. The deepest such node has exact, in-range operands, so its own test
// is valid and false, which makes `ok` false and nulls the row whatever the
// wrapped tests above it say. libcudf's AST operators are precompiled code on
// runtime values and the GPU doesn't trap on signed overflow. The verb signals
// the warning (ctx.int_overflow). The AST shares no subexpressions, so the tree
// size is the sum of the node subtrees: hence the cap. Anything that is not
// such a node (columns, other ops, a node with a null literal) is a leaf,
// materialized first. A node with a null literal is NA on every row.
//
// %/% and %% (kind 2): in range iff the divisor != 0 (NA, no warning). Computed
// in INT64 (FLOOR_DIV's declared AST type isn't integral) and cast to INT32.
// -----------------------------------------------------------------------------

// Measured on 8/16/30-term chains at 5e6 rows: 3 and 4 are equally fast and
// beat 8 by 10-15% (each range test re-evaluates its node's whole INT64 subtree,
// so a group's cost grows with the square of its size).
constexpr int kMaxFusedChecked = 4;

// A literal that is NA, however the IR spells it (the na flag, a NULL value,
// or a typed NA such as NA_integer_ whose na flag is FALSE).
inline bool checked_lit_is_null(Rcpp::List a) {
    if (ir_lit_is_na(a)) return true;
    SEXP v = a["value"];
    if (Rf_isNull(v)) return true;
    // As build_scalar("INT64", ...) reads it, without building a device scalar:
    // an integer64 holds int64 bits (INT64_MIN is its NA, other bits can be a
    // NaN double).
    if (TYPEOF(v) == REALSXP && Rf_inherits(v, "integer64")) {
        if (Rf_xlength(v) < 1) return true;
        return *reinterpret_cast<const int64_t*>(REAL(v)) == std::numeric_limits<int64_t>::min();
    }
    return Rcpp::NumericVector::is_na(Rcpp::as<double>(v));
}

inline bool checked_has_null_literal(Rcpp::List node) {
    Rcpp::List args = node["args"];
    for (int i = 0; i < args.size(); ++i) {
        Rcpp::List a = args[i];
        if (ir_kind(a) == "lit" && checked_lit_is_null(a)) return true;
    }
    return false;
}

struct checked_tree {
    cudf::ast::tree tree;
    std::vector<std::unique_ptr<cudf::scalar>> scalars;
    std::vector<cudf::ast::expression const*> oks;   // one range test per fused node
    std::vector<cudf::size_type> leaf_cols;          // ctx indices of leaf columns
    int fused = 0;                                   // nodes entered as fused
    // F61: false once some node's value interval is not inside the int32 range
    // (or could not be bounded): the exact range test is then needed.
    bool proven = true;
};

struct checked_vr {
    cudf::ast::expression const* v;   // INT32 value (wraps)
    cudf::ast::expression const* r;   // exact INT64 value
    bool known = false;               // [lo, hi] bounds every valid value of r
    int64_t lo = 0;
    int64_t hi = 0;
};

constexpr int64_t kIntMax = 2147483647;

// F61: bounds of the valid values of ctx column `idx` (INT32), one cudf::minmax()
// per column per evaluation. An empty or all-null column has no valid row to
// overflow, so it is [0, 0]. A slot a checked chain landed in answers from what
// the chain filed (materialize_call(), #17), without a minmax.
inline eval_ctx::col_range checked_col_range(eval_ctx& ctx, cudf::size_type idx) {
    auto it = ctx.range_cache.find(idx);
    if (it != ctx.range_cache.end()) return it->second;
    eval_ctx::col_range r{0, 0};
    cudf::column_view col = ctx.cols[idx];
    if (col.size() > col.null_count()) {
        auto mm = cudf::minmax(col);
        auto* lo = static_cast<cudf::numeric_scalar<int32_t>*>(mm.first.get());
        auto* hi = static_cast<cudf::numeric_scalar<int32_t>*>(mm.second.get());
        if (lo->is_valid() && hi->is_valid()) {
            r.lo = lo->value();
            r.hi = hi->value();
        }
    }
    ctx.range_cache[idx] = r;
    return r;
}

// #17: the node's common-subexpression id, or -1 (unmarked, or the memo is off
// because FLOAT64 leaves are being read as NaN-as-null, F55).
inline int ir_cse_id(Rcpp::List const& node, eval_ctx const& ctx) {
    if (!ctx.cse_on || ctx.nan_leaves || !node.containsElementNamed("cse")) return -1;
    return Rcpp::as<int>(node["cse"]);
}

// Reuses of a memoized subtree, cumulative over the session (a test hook,
// read by gpu_cse_reuse_count()).
inline double& cse_reuse_counter() {
    static double n = 0;
    return n;
}

// Would fuse_checked() fuse `node` into a chain (an integer +, -, * with no
// null literal)?
inline bool checked_fusable(Rcpp::List node, eval_ctx const& ctx) {
    if (ir_kind(node) != "call") return false;
    std::string op = Rcpp::as<std::string>(node["op"]);
    return checked_int_kind(op, node, ctx) == 1 && !checked_has_null_literal(node);
}

// #17: the walks that decide whether a tagged checked subtree is shared run
// on every evaluation that tags one, so they read the IR through the C API
// (cse::scan()) rather than Rcpp's name lookups and List temporaries, which
// cost about 1.5 us per node through checked_int_kind(). They type the common
// operands themselves (a column, a literal, nested integer arithmetic) and
// hand anything else to checked_fusable(), so the answer is the evaluator's.
// (It only decides speed: a shared and a fused subtree give the same values.)

// 1: `node`'s static type (resolve_static_type()) is INT32 or BOOL8; 0: it
// is another type; -1: not typed here.
inline int cse_int_typed(SEXP node, eval_ctx const& ctx) {
    if (TYPEOF(node) != VECSXP) return -1;
    cse::node_fields f = cse::scan(node);
    if (cse::kind_is(f.kind, "col")) {
        if ((TYPEOF(f.index) != INTSXP && TYPEOF(f.index) != REALSXP) || XLENGTH(f.index) != 1) return -1;
        const int idx = Rf_asInteger(f.index);
        if (idx < 0) return -1;
        cudf::type_id t;
        if (ctx.static_types && static_cast<size_t>(idx) < ctx.static_types->size()) {
            t = (*ctx.static_types)[idx].id();
        } else if (static_cast<size_t>(idx) < ctx.cols.size()) {
            t = ctx.cols[idx].type().id();
        } else {
            return -1;
        }
        return t == cudf::type_id::INT32 || t == cudf::type_id::BOOL8;
    }
    if (cse::kind_is(f.kind, "lit")) {
        if (f.type == R_NilValue) return 0;   // FLOAT64
        if (TYPEOF(f.type) != STRSXP || XLENGTH(f.type) != 1) return -1;
        const char* t = CHAR(STRING_ELT(f.type, 0));
        return !std::strcmp(t, "INT32") || !std::strcmp(t, "BOOL8");
    }
    if (!cse::kind_is(f.kind, "call") || TYPEOF(f.args) != VECSXP) return -1;
    if (TYPEOF(f.op) != STRSXP || XLENGTH(f.op) != 1) return -1;
    const char* op = CHAR(STRING_ELT(f.op, 0));
    const R_xlen_t n = XLENGTH(f.args);
    // unary minus and abs() keep their operand's type
    if (n == 1 && (!std::strcmp(op, "-") || !std::strcmp(op, "abs"))) {
        return cse_int_typed(VECTOR_ELT(f.args, 0), ctx);
    }
    // +, -, *: INT32 when every operand but an untyped NA is INT32/BOOL8 (an
    // all-BOOL8 one too), INT64 or FLOAT64 otherwise
    if (op[1] == '\0' && (op[0] == '+' || op[0] == '-' || op[0] == '*')) {
        int out = 0;
        for (R_xlen_t i = 0; i < n; ++i) {
            SEXP a = VECTOR_ELT(f.args, i);
            cse::node_fields af = cse::scan(a);
            if (cse::kind_is(af.kind, "lit") && af.type == R_NilValue && af.na != R_NilValue) {
                // (ir_lit_is_na(): an untyped NA adopts its sibling's type)
                if (TYPEOF(af.na) != LGLSXP || XLENGTH(af.na) != 1) return -1;
                if (LOGICAL(af.na)[0] != 0) continue;
            }
            const int r = cse_int_typed(a, ctx);
            if (r == 0) return 0;
            if (r < 0) out = -1;
            else if (out == 0) out = 1;
        }
        return out;
    }
    return -1;
}

// checked_lit_is_null() of a literal node: 1 or 0, -1 when not read here.
inline int cse_lit_null(cse::node_fields const& f) {
    if (f.na != R_NilValue) {
        if (TYPEOF(f.na) != LGLSXP || XLENGTH(f.na) != 1) return -1;
        if (LOGICAL(f.na)[0] != 0) return 1;
    }
    SEXP v = f.value;
    if (v == R_NilValue) return 1;
    if (XLENGTH(v) < 1 || Rf_inherits(v, "integer64")) return -1;
    switch (TYPEOF(v)) {
    case INTSXP: return INTEGER(v)[0] == NA_INTEGER;
    case LGLSXP: return LOGICAL(v)[0] == NA_LOGICAL;
    case REALSXP: return std::isnan(REAL(v)[0]) ? 1 : 0;
    default: return -1;
    }
}

// checked_fusable() of a node, read as above.
inline bool cse_fusable(SEXP node, eval_ctx const& ctx) {
    if (TYPEOF(node) != VECSXP) return false;
    cse::node_fields f = cse::scan(node);
    if (!cse::kind_is(f.kind, "call")) return false;
    if (TYPEOF(f.op) != STRSXP || XLENGTH(f.op) != 1) return checked_fusable(Rcpp::List(node), ctx);
    const char* op = CHAR(STRING_ELT(f.op, 0));
    if (op[1] != '\0' || (op[0] != '+' && op[0] != '-' && op[0] != '*')) return false;
    if (TYPEOF(f.args) != VECSXP) return checked_fusable(Rcpp::List(node), ctx);
    if (XLENGTH(f.args) != 2) return false;
    // checked_int_kind() == 1 (every operand INT32/BOOL8, an untyped NA
    // skipped) and no operand is a null literal: any operand that isn't
    // answers no
    bool unsure = false;
    for (R_xlen_t i = 0; i < 2; ++i) {
        SEXP a = VECTOR_ELT(f.args, i);
        cse::node_fields af = cse::scan(a);
        if (cse::kind_is(af.kind, "lit")) {
            const int null = cse_lit_null(af);
            if (null == 1) return false;
            if (null < 0) unsure = true;
        }
        const int t = cse_int_typed(a, ctx);
        if (t == 0) return false;
        if (t < 0) unsure = true;
    }
    return unsure ? checked_fusable(Rcpp::List(node), ctx) : true;
}

// #17: which tagged checked subtrees some occurrence evaluates as a chain of
// its own (a top-level dot; the operand of anything but a fused +, -, *: an
// AST op such as `/` or a comparison, a handler argument, a +, -, * that a
// double operand or a null literal keeps off the checked path; or a node past
// a chain's kMaxFusedChecked). This walks every tree of the evaluation the
// way fuse_checked() charges its budget with sharing off, with each `col`
// typed as it will be when its dot runs (`ctx.cse_types` for
// gpu_mutate_expr(), whose later dots read earlier dots' outputs).
inline void cse_scan_chains(SEXP node, int* chain, eval_ctx& ctx) {
    if (TYPEOF(node) != VECSXP) return;
    cse::node_fields f = cse::scan(node);
    if (!cse::kind_is(f.kind, "call") || TYPEOF(f.args) != VECSXP) return;
    int own = 1;
    int* next = nullptr;
    if (cse_fusable(node, ctx)) {
        if (chain && *chain < kMaxFusedChecked) {
            ++*chain;
            next = chain;
        } else {
            next = &own;
            if (f.cse != R_NilValue) ctx.cse_materialized.insert(Rf_asInteger(f.cse));
        }
    }
    for (R_xlen_t i = 0; i < XLENGTH(f.args); ++i) cse_scan_chains(VECTOR_ELT(f.args, i), next, ctx);
}

inline bool cse_materialized_anyway(int id, eval_ctx& ctx) {
    if (!ctx.cse_scanned) {
        ctx.cse_scanned = true;
        if (ctx.cse_roots != R_NilValue) {
            const std::vector<cudf::data_type>* saved = ctx.static_types;
            if (!ctx.cse_types.empty()) ctx.static_types = &ctx.cse_types;
            try {
                if (ctx.cse_single) {
                    cse_scan_chains(ctx.cse_roots, nullptr, ctx);
                } else {
                    for (R_xlen_t i = 0; i < XLENGTH(ctx.cse_roots); ++i) {
                        cse_scan_chains(VECTOR_ELT(ctx.cse_roots, i), nullptr, ctx);
                    }
                }
            } catch (std::exception const&) {
                // (a tree the evaluator can't type fails there with its own
                // error; here it only means nothing is known)
                ctx.cse_materialized.clear();
            }
            ctx.static_types = saved;
        }
    }
    return ctx.cse_materialized.count(id) > 0;
}

// Does the fused chain under `node` (`node` included, nodes past the cap not
// fused) fit in `room` more nodes?
inline bool checked_chain_fits(SEXP node, eval_ctx const& ctx, int& room) {
    if (!cse_fusable(node, ctx)) return true;
    if (--room < 0) return false;
    SEXP args = cse::scan(node).args;
    for (R_xlen_t i = 0; i < XLENGTH(args); ++i) {
        if (!checked_chain_fits(VECTOR_ELT(args, i), ctx, room)) return false;
    }
    return true;
}

// A materialized leaf of a chain: the column at `idx`, as INT32 and INT64.
// `shared`: the leaf is a #17 common subexpression (see eval_ctx::cse_unbounded).
inline checked_vr checked_leaf(cudf::size_type idx, checked_tree& ct, eval_ctx& ctx,
                               bool shared = false) {
    namespace ast = cudf::ast;
    if (ctx.cols[idx].type().id() == cudf::type_id::BOOL8) {
        // The AST has no cast to INT32.
        idx = ctx.push(cudf::cast(ctx.cols[idx], cudf::data_type{cudf::type_id::INT32}));
    }
    ct.leaf_cols.push_back(idx);
    ast::expression const& ref = ct.tree.emplace<ast::column_reference>(idx);
    ast::expression const& wide = ct.tree.emplace<ast::operation>(ast::ast_operator::CAST_TO_INT64, ref);
    if (ct.proven && ctx.cols[idx].type().id() == cudf::type_id::INT32 &&
        !(shared && ctx.cse_unbounded.count(idx))) {
        auto rg = checked_col_range(ctx, idx);
        return {&ref, &wide, true, rg.lo, rg.hi};
    }
    ct.proven = false;
    return {&ref, &wide};
}

// The range tests ct.oks[oks_from..] of a chain ANDed into one BOOL8 column
// (see the comment above kMaxFusedChecked); `overflow`: some row whose
// operands were valid left the int range (also signalled on ctx).
inline std::unique_ptr<cudf::column> checked_tests(checked_tree& ct, size_t oks_from,
                                                   eval_ctx& ctx, bool& overflow) {
    namespace ast = cudf::ast;
    ast::expression const* ok = ct.oks[oks_from];
    for (size_t i = oks_from + 1; i < ct.oks.size(); ++i) {
        ok = &ct.tree.emplace<ast::operation>(ast::ast_operator::NULL_LOGICAL_AND, *ok, *ct.oks[i]);
    }
    auto in_range = cudf::compute_column(ctx.view(), *ok);
    auto all_ok = cudf::reduce(in_range->view(),
                               *cudf::make_all_aggregation<cudf::reduce_aggregation>(),
                               cudf::data_type{cudf::type_id::BOOL8});
    auto* all_ok_s = static_cast<cudf::numeric_scalar<bool>*>(all_ok.get());
    // Invalid when every row is null: nothing to report.
    overflow = all_ok_s->is_valid() && !all_ok_s->value();
    if (overflow) ctx.int_overflow = true;
    return in_range;
}

// The column of the chain in `ct` whose root is `top`: proven, the INT32 value
// alone; otherwise the value with the rows that left the range nulled.
inline std::unique_ptr<cudf::column> checked_chain_column(checked_tree& ct, checked_vr const& top,
                                                          bool proven, eval_ctx& ctx) {
    auto value = cudf::compute_column(ctx.view(), *top.v);
    if (proven) return value;
    bool overflow = false;
    auto in_range = checked_tests(ct, 0, ctx, overflow);
    if (overflow) {
        auto mask = cudf::bools_to_mask(in_range->view());
        value->set_null_mask(std::move(*mask.first), mask.second);
    }
    return value;
}

// #17: pushes the result of the tagged checked chain `id` built in `ct`
// (root `top`, its range tests ct.oks[oks_from..]) and returns its slot; the
// caller files it in the memo. Proven: the value and its interval, as for any
// chain. Otherwise the slot is unbounded for shared uses (eval_ctx::
// cse_unbounded). Where some row left the range, the slot holds R's NA there
// for every other reader, but the chains that share it read the wrapped values
// (a view without the null mask) and AND its tests into their own (eval_ctx::
// cse_wrapped): a null mask would put each of their kernels on libcudf's
// slower nullable AST path, which the fused subtree never paid (sharing an
// overflowing `bi + bj` between two chains measured 39% slower that way at
// 1e7 rows). A wrapped value is harmless there for the reason given above
// kMaxFusedChecked: its own test is false and nulls the row.
inline cudf::size_type cse_push_checked(int id, checked_tree& ct, checked_vr const& top,
                                        size_t oks_from, bool proven, eval_ctx& ctx) {
    auto value = cudf::compute_column(ctx.view(), *top.v);
    if (proven) {
        cudf::size_type idx = ctx.push(std::move(value));
        if (top.known) ctx.range_cache[idx] = eval_ctx::col_range{top.lo, top.hi};
        return idx;
    }
    bool overflow = false;
    auto in_range = checked_tests(ct, oks_from, ctx, overflow);
    if (!overflow) {
        cudf::size_type idx = ctx.push(std::move(value));
        ctx.cse_unbounded.insert(idx);
        return idx;
    }
    cudf::column_view v = value->view();
    cudf::column_view wrapped(v.type(), v.size(), v.head(), nullptr, 0);
    auto mask = cudf::bools_to_mask(in_range->view());
    value->set_null_mask(std::move(*mask.first), mask.second);
    cudf::size_type idx = ctx.push(std::move(value));
    cudf::size_type w = ctx.push_view(wrapped);
    cudf::size_type k = ctx.push(std::move(in_range));
    ctx.cse_unbounded.insert(idx);
    ctx.cse_unbounded.insert(w);
    ctx.cse_wrapped[id] = {w, k};
    return idx;
}

// A shared leaf: the slot `idx` the memo gave for tag `id`, or its wrapped
// values and tests when it has them.
inline checked_vr cse_checked_leaf(int id, cudf::size_type idx, checked_tree& ct, eval_ctx& ctx) {
    auto w = ctx.cse_wrapped.find(id);
    if (w == ctx.cse_wrapped.end()) return checked_leaf(idx, ct, ctx, /*shared=*/true);
    checked_vr out = checked_leaf(w->second.value, ct, ctx, /*shared=*/true);
    ct.oks.push_back(&ct.tree.emplace<cudf::ast::column_reference>(w->second.ok));
    return out;
}

// #17: is a tagged checked subtree `node`, met inside a chain with room left,
// a leaf (one column every use reads) instead of fused? Sharing it costs a
// column written and read, which is a loss where every use would fuse it on
// the F61 proven path (one AST kernel per use). So it is a leaf only where the
// share can't lose: the memo holds it; some occurrence evaluates it as its
// own chain anyway (cse_materialized_anyway()); or it doesn't fit the room
// left in this chain (part of it would be its own chain anyway). The last
// case, an interval the proof doesn't cover (the exact path, where each use
// would pay the range tests of the whole subtree), is only known once the
// subtree is built: fuse_checked() decides that after its walk.
inline bool cse_checked_is_leaf(Rcpp::List node, int id, checked_tree const& ct, eval_ctx& ctx) {
    if (ctx.cse_slots.count(id)) return true;
    if (cse_materialized_anyway(id, ctx)) return true;
    int room = kMaxFusedChecked - ct.fused;
    return !checked_chain_fits(node, ctx, room);
}

// `is_root`: `node` is the checked chain materialize() is evaluating, so its
// own cse id must not turn it into a leaf of itself.
inline checked_vr fuse_checked(Rcpp::List node, checked_tree& ct, eval_ctx& ctx,
                               bool is_root = false) {
    namespace ast = cudf::ast;
    std::string kind = ir_kind(node);

    if (kind == "lit") {
        double lv = Rcpp::as<double>(node["value"]);
        int64_t li = static_cast<int64_t>(lv);
        return {&make_literal("INT32", node["value"], false, ct.tree, ct.scalars),
                &make_literal("INT64", node["value"], false, ct.tree, ct.scalars),
                true, li, li};
    }

    // The budget is charged on entry (pre-order): a node's own range test is
    // only pushed after its children return, so counting finished tests would
    // let a whole left- or right-deep chain fuse, at a cost quadratic in its
    // length. Past the cap a node is a leaf: materialize() evaluates it as its
    // own fused chain, with a fresh budget.
    bool fusable = false;
    int cse = -1;
    if (kind == "call" && ct.fused < kMaxFusedChecked) {
        std::string op = Rcpp::as<std::string>(node["op"]);
        fusable = checked_int_kind(op, node, ctx) == 1 && !checked_has_null_literal(node);
        if (fusable && !is_root) {
            cse = ir_cse_id(node, ctx);
            if (cse >= 0 && cse_checked_is_leaf(node, cse, ct, ctx)) fusable = false;
        }
        if (fusable) ++ct.fused;
    }

    if (!fusable) {
        cudf::size_type idx = materialize(node, ctx);
        return cse >= 0 ? cse_checked_leaf(cse, idx, ct, ctx) : checked_leaf(idx, ct, ctx);
    }

    // (#17: where a tagged subtree's own chain starts, to undo it below)
    const size_t oks_from = ct.oks.size();
    const size_t leaves_from = ct.leaf_cols.size();
    const int fused_from = ct.fused - 1;
    const bool proven_from = ct.proven;

    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];
    checked_vr lhs = fuse_checked(args[0], ct, ctx);
    checked_vr rhs = fuse_checked(args[1], ct, ctx);
    ast::ast_operator ast_op;
    ast_op_from_name(op, ast_op);
    ast::expression const& v = ct.tree.emplace<ast::operation>(ast_op, *lhs.v, *rhs.v);
    ast::expression const& r = ct.tree.emplace<ast::operation>(ast_op, *lhs.r, *rhs.r);
    ast::expression const& absr = ct.tree.emplace<ast::operation>(ast::ast_operator::ABS, r);
    ast::expression const& maxlit = make_literal(
        "INT64", Rcpp::wrap(static_cast<double>(2147483647)), false, ct.tree, ct.scalars);
    ct.oks.push_back(&ct.tree.emplace<ast::operation>(ast::ast_operator::LESS_EQUAL, absr, maxlit));

    // F61: the interval of this node's exact value over all valid operands. The
    // operands are inside the int32 range here (a node that could leave it
    // ends the proof), so the products fit in int64.
    checked_vr out{&v, &r};
    if (ct.proven && lhs.known && rhs.known) {
        int64_t lo, hi;
        if (op == "+") {
            lo = lhs.lo + rhs.lo;
            hi = lhs.hi + rhs.hi;
        } else if (op == "-") {
            lo = lhs.lo - rhs.hi;
            hi = lhs.hi - rhs.lo;
        } else {
            int64_t p[4] = {lhs.lo * rhs.lo, lhs.lo * rhs.hi, lhs.hi * rhs.lo, lhs.hi * rhs.hi};
            lo = *std::min_element(p, p + 4);
            hi = *std::max_element(p, p + 4);
        }
        if (lo >= -kIntMax && hi <= kIntMax) {
            out.known = true;
            out.lo = lo;
            out.hi = hi;
        }
    }
    if (!out.known) ct.proven = false;

    // #17: a tagged subtree the proof doesn't cover is on the exact path, where
    // every use pays its range tests: compute it once from what was just built
    // (its value and its own tests), take its nodes back out of this chain, and
    // read it as a shared leaf, which takes the exact path as it would with the
    // subtree fused, and runs no minmax of it.
    if (cse >= 0 && !out.known) {
        cudf::size_type idx = cse_push_checked(cse, ct, out, oks_from, /*proven=*/false, ctx);
        ct.oks.resize(oks_from);
        ct.leaf_cols.resize(leaves_from);
        ct.fused = fused_from;
        ct.proven = proven_from;
        ctx.cse_slots[cse] = idx;
        return cse_checked_leaf(cse, idx, ct, ctx);
    }
    return out;
}

// `range`, when given, receives the result's interval when the F61 proof
// covers the chain (materialize_call() files it under the result's slot).
inline std::unique_ptr<cudf::column> apply_checked_int_add(
    Rcpp::List node, eval_ctx& ctx, std::optional<eval_ctx::col_range>* range = nullptr) {
    Rcpp::List args = node["args"];

    // R evaluates both operands even when one is NA: a nested node still
    // reports its own overflow. The result is NA on every row.
    if (checked_has_null_literal(node)) {
        for (int i = 0; i < args.size(); ++i) {
            Rcpp::List a = args[i];
            if (ir_kind(a) != "lit") materialize(a, ctx);
        }
        cudf::numeric_scalar<int32_t> na(0, false);
        return cudf::make_column_from_scalar(na, ctx.num_rows());
    }

    checked_tree ct;
    checked_vr top = fuse_checked(node, ct, ctx, /*is_root=*/true);
    // F61: every node's interval is inside the int32 range, so no row can
    // overflow: the INT32 value is the answer, with no range test and no
    // reduction. The interval bounds the result's valid values (a superset of
    // its minmax(): it can only send a later chain to the exact path).
    if (ct.proven && range && top.known) *range = eval_ctx::col_range{top.lo, top.hi};
    return checked_chain_column(ct, top, ct.proven, ctx);
}

inline std::unique_ptr<cudf::column> apply_checked_int_div(Rcpp::List node, eval_ctx& ctx) {
    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];

    cudf::ast::tree tree;
    std::vector<std::unique_ptr<cudf::scalar>> scalars;
    std::vector<cudf::ast::expression const*> operands;

    for (int i = 0; i < args.size(); ++i) {
        Rcpp::List a = args[i];
        if (ir_kind(a) == "lit") {
            operands.push_back(&make_literal("INT64", a["value"], ir_lit_is_na(a), tree, scalars));
        } else {
            cudf::size_type idx = materialize(a, ctx);
            cudf::ast::expression const& ref = tree.emplace<cudf::ast::column_reference>(idx);
            operands.push_back(&tree.emplace<cudf::ast::operation>(
                cudf::ast::ast_operator::CAST_TO_INT64, ref));
        }
    }

    cudf::ast::ast_operator ast_op;
    ast_op_from_name(op, ast_op);
    cudf::ast::expression const& r_raw =
        tree.emplace<cudf::ast::operation>(ast_op, *operands[0], *operands[1]);
    cudf::ast::expression const& r =
        tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::CAST_TO_INT64, r_raw);
    cudf::ast::expression const& zero = make_literal("INT64", Rcpp::wrap(0.0), false, tree, scalars);
    cudf::ast::expression const& ok = tree.emplace<cudf::ast::operation>(
        cudf::ast::ast_operator::NOT_EQUAL, *operands[1], zero);
    cudf::ast::expression const& null_bool = make_literal("BOOL8", R_NilValue, true, tree, scalars);
    cudf::ast::expression const& guard =
        tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::NULL_LOGICAL_OR, ok, null_bool);
    cudf::ast::expression const& guard64 =
        tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::CAST_TO_INT64, guard);
    cudf::ast::expression const& root =
        tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::MUL, r, guard64);

    auto wide = cudf::compute_column(ctx.view(), root);
    if (wide->null_count() == 0) {
        wide->set_null_mask(rmm::device_buffer{}, 0);
    }
    return cudf::cast(wide->view(), cudf::data_type{cudf::type_id::INT32});
}

// TRUE when every valid value of FLOAT64 column `col` (at least one) is
// finite: their sum is (a NaN or an infinity anywhere makes it non-finite,
// whatever the order; an overflow of finite values gives FALSE as well).
inline bool column_sum_is_finite(cudf::column_view col) {
    auto total = cudf::reduce(col, *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                              cudf::data_type{cudf::type_id::FLOAT64});
    auto* sum = static_cast<cudf::numeric_scalar<double>*>(total.get());
    return sum->is_valid() && std::isfinite(sum->value());
}

// F123: double %% and %/% as R computes them (arithmetic.c myfmod()/myfloor()),
// not as cudf's PYMOD (fmod(fmod(x, y) + y, y)) and FLOOR_DIV (floor(x / y)):
// those give NaN for x %% +-Inf, floor the ROUNDED quotient (1 %/% 0.1 is 10,
// R's 9), lose 6 %% 1e17 to rounding, and make NA %% 0 NA instead of NaN.
//
//   x %% y   r = fmod(x, y) (exact; NaN for a non-finite x, y == 0 or NaN y),
//            plus y where r and y have strictly different signs. That covers
//            R's branch for |y| > 1/LDBL_EPSILON and x %% +-Inf too. NA %% 0
//            is NaN.
//   x %/% y  q = x / y where y == 0, q is infinite or |q| > 2^63 (R's
//            myfloor() returns q; its threshold is 1/LDBL_EPSILON on x86-64),
//            else floor(q) + floor(t / y) with the residual t = x - floor(q) * y
//            computed exactly (R's long-double step): R's whole number, see the
//            %/% part of the body.
//
// Every arithmetic step is a node of an AST per output column (cudf's AST has
// no select, so a choice between two values is a copy_if_else): operands are
// column references (cast in the tree) or AST literals, never copies. A null
// operand makes the result null (a null mask in copy_if_else selects the
// else side, which is null itself). `+ 0.0` turns a -0 (fmod(-3, 3),
// floor(-0)) into R's +0. Where R warns "probable complete loss of accuracy"
// in %% (|x / y| > 1/LDBL_EPSILON, finite) R's long-double value can't be
// reproduced; the fmod value is returned and no warning given.
inline std::unique_ptr<cudf::column> apply_double_mod(Rcpp::List node, eval_ctx& ctx) {
    namespace ast = cudf::ast;
    using aop = ast::ast_operator;
    using expr = ast::expression;
    using col_ptr = std::unique_ptr<cudf::column>;
    bool is_mod = Rcpp::as<std::string>(node["op"]) == "%%";
    Rcpp::List args = node["args"];

    ast::tree tree;
    std::vector<std::unique_ptr<cudf::scalar>> scalars;
    auto lit = [&](double v) -> expr const& {
        return make_literal("FLOAT64", Rcpp::wrap(v), false, tree, scalars);
    };
    auto bin = [&](aop o, expr const& a, expr const& b) -> expr const& {
        return tree.emplace<ast::operation>(o, a, b);
    };
    auto un = [&](aop o, expr const& a) -> expr const& {
        return tree.emplace<ast::operation>(o, a);
    };

    // An operand: a literal (an AST literal, no column) or a column read
    // through a reference, cast to FLOAT64 in the tree when it is INT32/BOOL8.
    // A literal beside a literal is materialized, so the tree reads a column.
    struct operand {
        expr const* e;
        bool is_lit;
        bool lit_null;      // a literal that is NA
        double lit_value;
        bool may_be_null;   // a literal NA, or a column with nulls
        cudf::size_type col_idx;  // the ctx column (-1 for a literal)
    };
    // A literal, or a unary minus of one (`x %/% -2` parses as a call), folded
    // on the host so a negative divisor is a literal too. `neg` is set for the
    // folded form. (An integer64 value is left to the column path.)
    auto as_lit = [](Rcpp::List a, bool& neg) -> bool {
        neg = false;
        if (ir_kind(a) == "lit") return true;
        if (ir_kind(a) != "call" || Rcpp::as<std::string>(a["op"]) != "-") return false;
        Rcpp::List inner = a["args"];
        if (inner.size() != 1) return false;
        Rcpp::List b = inner[0];
        if (ir_kind(b) != "lit" || Rf_inherits(b["value"], "integer64")) return false;
        neg = true;
        return true;
    };
    bool neg0 = false, neg1 = false;
    bool both_lit = as_lit(args[0], neg0) && as_lit(args[1], neg1);
    auto make_operand = [&](int i) -> operand {
        Rcpp::List a = args[i];
        bool neg = false;
        if (as_lit(a, neg) && !(both_lit && i == 0)) {
            Rcpp::List l = neg ? Rcpp::List(Rcpp::List(a["args"])[0]) : a;
            // (a NaN literal is a value, as in the AST path: only NA is null)
            SEXP lv = l["value"];
            bool nan_value = !ir_lit_is_na(l) && TYPEOF(lv) == REALSXP &&
                             !Rf_inherits(lv, "integer64") && Rf_xlength(lv) >= 1 &&
                             std::isnan(REAL(lv)[0]) && !R_IsNA(REAL(lv)[0]);
            bool na = !nan_value && checked_lit_is_null(l);
            double v = na ? 0.0 : Rcpp::as<double>(l["value"]);
            // R's minus of a double 0 is -0, of an integer/logical 0 it is
            // integer 0, i.e. +0 once a double (`0 - v` keeps that +0).
            if (neg) v = TYPEOF(lv) == REALSXP ? -v : 0.0 - v;
            SEXP value = na ? R_NilValue : (neg ? Rcpp::wrap(v) : SEXP(l["value"]));
            return {&make_literal("FLOAT64", value, na, tree, scalars), true, na, v, na, -1};
        }
        cudf::size_type idx = materialize(a, ctx);
        cudf::column_view cv = ctx.cols[idx];
        expr const& ref = tree.emplace<ast::column_reference>(idx);
        expr const* e = cv.type().id() == cudf::type_id::FLOAT64
            ? &ref : &un(aop::CAST_TO_FLOAT64, ref);
        return {e, false, false, 0.0, cv.nullable() && cv.null_count() > 0, idx};
    };
    operand xo = make_operand(0);
    operand yo = make_operand(1);
    expr const& x = *xo.e;
    expr const& y = *yo.e;
    cudf::size_type nrows = ctx.num_rows();

    // x %% 0 is NaN whatever x is, NA included.
    if (is_mod && yo.is_lit && !yo.lit_null && yo.lit_value == 0.0) {
        cudf::numeric_scalar<double> nan_s(std::numeric_limits<double>::quiet_NaN(), true);
        return cudf::make_column_from_scalar(nan_s, nrows);
    }

    // Strictly different signs (so a nonzero remainder needs `+ y`). A literal
    // divisor's sign is known on the host: one comparison.
    bool y_signed = yo.is_lit && !yo.lit_null && !std::isnan(yo.lit_value) && yo.lit_value != 0.0;
    auto differs = [&](expr const& r) -> expr const& {
        if (y_signed) {
            return yo.lit_value > 0.0 ? bin(aop::LESS, r, lit(0.0)) : bin(aop::GREATER, r, lit(0.0));
        }
        return bin(aop::LOGICAL_OR,
                   bin(aop::LOGICAL_AND, bin(aop::LESS, r, lit(0.0)), bin(aop::GREATER, y, lit(0.0))),
                   bin(aop::LOGICAL_AND, bin(aop::GREATER, r, lit(0.0)), bin(aop::LESS, y, lit(0.0))));
    };
    bool y_plain = yo.is_lit && !yo.lit_null && std::isfinite(yo.lit_value) && yo.lit_value != 0.0;

    // fmod is the costly step (a loop on the GPU) and the AST shares no
    // subexpressions: where several kernels or the long sign test of a column
    // divisor read the remainder, it is one materialized column (8 B/row,
    // freed before returning). A literal divisor's one-kernel %% reads it twice
    // and recomputes it, which is cheaper than the round trip.
    size_t mark = ctx.cols.size();
    auto remainder = [&]() -> expr const& {
        cudf::size_type r_idx = ctx.push(cudf::compute_column(ctx.view(), bin(aop::MOD, x, y)));
        return tree.emplace<ast::column_reference>(r_idx);
    };

    if (is_mod) {
        // `z`, added last: +0, which turns fmod's -0 into R's +0; NaN where
        // x / y overflows (a finite x, where R's long-double step is Inf - Inf);
        // and -0 in R's branch for |y| > 1/LDBL_EPSILON (2^63 on x86-64; R's
        // q_1_eps) at x == +-0, which returns x itself. A literal |y| >= 1 or an
        // INT32/BOOL8 divisor can't overflow the quotient (|x / y| <= |x|, or
        // y == 0, where fmod is NaN already), and neither takes that branch.
        const double q_1_eps = 1.0 / static_cast<double>(std::numeric_limits<long double>::epsilon());
        bool y_known = yo.is_lit && !yo.lit_null;
        bool y_int_col = !yo.is_lit && ctx.cols[yo.col_idx].type().id() != cudf::type_id::FLOAT64;
        bool y_huge = y_known && std::fabs(yo.lit_value) > q_1_eps;   // +-Inf too
        bool y_big = (y_known && std::fabs(yo.lit_value) >= 1.0) || y_int_col;
        expr const& z0 = y_big ? lit(0.0) : bin(aop::SUB, bin(aop::TRUE_DIV, x, y), bin(aop::TRUE_DIV, x, y));
        expr const* zp = &z0;
        if ((!y_known && !y_int_col) || y_huge) {
            expr const& at0 = bin(aop::EQUAL, x, lit(0.0));
            expr const& cond = y_huge ? at0
                : bin(aop::LOGICAL_AND, at0, bin(aop::GREATER, un(aop::ABS, y), lit(q_1_eps)));
            // (a zero times 1 - 2 * cond: -0 where cond holds)
            zp = &bin(aop::MUL, z0, bin(aop::SUB, lit(1.0), bin(aop::MUL, lit(2.0), un(aop::CAST_TO_FLOAT64, cond))));
        }
        expr const& z = *zp;
        col_ptr res;
        // A FLOAT64 column divisor whose sum is finite holds no infinity or
        // NaN (an INT32/BOOL8 one never does), so the one-kernel form holds.
        bool y_finite_col = y_int_col ||
            (!yo.is_lit && column_sum_is_finite(ctx.cols[yo.col_idx]));
        if (y_plain && !y_huge) {
            // A finite literal divisor: `+ y * adj` can't make a NaN out of a 0
            // adj, and its sign test is one comparison: one kernel.
            expr const& r0 = bin(aop::MOD, x, y);
            res = cudf::compute_column(ctx.view(),
                bin(aop::ADD, bin(aop::ADD, r0, bin(aop::MUL, y, un(aop::CAST_TO_FLOAT64, differs(r0)))), z));
        } else if (y_finite_col) {
            expr const& r0 = remainder();
            expr const* one = &bin(aop::ADD, bin(aop::ADD, r0, bin(aop::MUL, y, un(aop::CAST_TO_FLOAT64, differs(r0)))), z);
            if (!y_int_col) {
                // `+ y * adj` is +0 for y > 0 at adj 0, which turns R's -0 (x == -0,
                // y > 2^63) into +0: flip that one back. For y < -2^63 it is -0 and
                // the sum keeps the -0. (1 / x tells -0.)
                expr const& neg0 = bin(aop::LOGICAL_AND,
                    bin(aop::LOGICAL_AND, bin(aop::EQUAL, x, lit(0.0)), bin(aop::LESS, bin(aop::TRUE_DIV, lit(1.0), x), lit(0.0))),
                    bin(aop::GREATER, y, lit(q_1_eps)));
                one = &bin(aop::MUL, *one, bin(aop::SUB, lit(1.0), bin(aop::MUL, lit(2.0), un(aop::CAST_TO_FLOAT64, neg0))));
            }
            res = cudf::compute_column(ctx.view(), *one);
        } else {
            // (`r0 + y` is nonzero where it is chosen: |r0| < |y|, opposite signs)
            expr const& r0 = remainder();
            auto adj = cudf::compute_column(ctx.view(), differs(r0));
            auto shifted = cudf::compute_column(ctx.view(), bin(aop::ADD, bin(aop::ADD, r0, y), z));
            auto plain = cudf::compute_column(ctx.view(), bin(aop::ADD, r0, z));
            res = cudf::copy_if_else(shifted->view(), plain->view(), adj->view());
        }
        ctx.release_from(mark);
        // NA %% 0 is NaN (fmod already gives NaN for every non-null x).
        if (xo.may_be_null && !yo.is_lit) {
            auto y_is0 = cudf::compute_column(ctx.view(), bin(aop::EQUAL, y, lit(0.0)));
            cudf::numeric_scalar<double> nan_s(std::numeric_limits<double>::quiet_NaN(), true);
            res = cudf::copy_if_else(nan_s, res->view(), y_is0->view());
        }
        return res;
    }

    // %/% (R's myfloor()). R returns q = x / y where y == 0, q is infinite or
    // |q| > 2^63, gives -1 (strictly different signs) or 0 for |q| < 1, and
    // otherwise adds floorl(T / y) to fq = floor(q), where T = x - P and
    // P = fq * y, both rounded to long double (64 bits). That is not always
    // the floor of the exact quotient (fq * y can need 106 bits): R's
    // rounding is what is reproduced.
    //
    // Every row first gets Python's float floor division, the floor of the
    // EXACT quotient (1 %/% 0.1 is 9): mod = fmod(x, y) (exact);
    // div = (x - mod) / y, minus 1 where mod and y differ in sign, rounded
    // to the nearest whole number. It also gives R's |q| < 1 branch and NaN
    // for NaN. That is R's value except where
    //   - |q| >= 2^50: `x - mod` and the division round by more than 1/2;
    //   - R's 64-bit P is off the exact product by more than the residual
    //     x - fq * y, which is mod or mod -+ y: only where that is at most
    //     2^-63 |p| (|p| ~ |x|), so a row with mod != 0 and
    //     |mod| <= 2^-61 |x|, or |y| - |mod| <= 2^-61 |x| (exact by Sterbenz
    //     where it is small), is flagged. Such a residual is a multiple of
    //     ulp(y) / 2, so it needs |fq| > 2^10;
    //   - |y| < 2^-960 (the flag's 2^-61 |x| could underflow).
    // A mask kernel and an any() look for those rows and R's "return q" rows
    // (the usual answer: none). The flagged rows are gathered and recomputed
    // the way R does (`fix` below) and scattered back; R's q is copied in
    // where R returns it. A finite literal divisor d skips the mask when x is
    // provably finite and |x| <= 2^10 |d|. A power-of-two literal divisor
    // makes x / y and every product exact: floor(x / y) (minus 1 where it
    // underflowed to 0 with signs that differ) is the whole answer.
    const double q_1_eps = 1.0 / static_cast<double>(std::numeric_limits<long double>::epsilon());
    const double two50 = std::ldexp(1.0, 50), two53 = std::ldexp(1.0, 53);
    const double y_hi = std::ldexp(1.0, 900), y_lo = std::ldexp(1.0, -960);
    const double inf = std::numeric_limits<double>::infinity();
    auto f64 = [&](expr const& b) -> expr const& { return un(aop::CAST_TO_FLOAT64, b); };
    auto plus0 = [&](expr const& e) -> expr const& { return bin(aop::ADD, e, lit(0.0)); };
    auto run = [&](eval_ctx& c, expr const& e) { return cudf::compute_column(c.view(), e); };
    auto ref = [&](eval_ctx& c, col_ptr col) -> expr const& {
        return tree.emplace<ast::column_reference>(c.push(std::move(col)));
    };
    auto any_true = [&](cudf::column_view m) -> bool {
        auto r = cudf::reduce(m, *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
                              cudf::data_type{cudf::type_id::BOOL8});
        auto* flag = static_cast<cudf::numeric_scalar<bool>*>(r.get());
        return flag->is_valid() && flag->value();
    };
    bool y_fp_col = !yo.is_lit && ctx.cols[yo.col_idx].type().id() == cudf::type_id::FLOAT64;
    expr const& q = bin(aop::TRUE_DIV, x, y);

    // A literal NA, NaN, 0 or +-Inf: every row is R's q, or for +-Inf its
    // |q| < 1 rule (q is +-0 there; -1 for strictly different signs). (An
    // infinite column divisor needs nothing: fmod(x, +-Inf) is x, so the first
    // pass below gives that rule.)
    if (yo.is_lit && !y_plain) {
        bool inf_y = !yo.lit_null && std::isinf(yo.lit_value);
        return run(ctx, inf_y ? plus0(bin(aop::SUB, q, f64(differs(x)))) : plus0(q));
    }

    // Significant bits of a literal divisor (1 for a power of two).
    int y_bits = 53;
    if (y_plain) {
        int ex;
        double m = std::frexp(std::fabs(yo.lit_value), &ex);
        auto mant = static_cast<uint64_t>(std::ldexp(m, 53));
        y_bits = 53 - __builtin_ctzll(mant);
    }
    if (y_plain && y_bits == 1) {
        // (q is exact; an underflow to 0 is the only lost sign)
        expr const& under = bin(aop::LOGICAL_AND, bin(aop::EQUAL, q, lit(0.0)), differs(x));
        return run(ctx, plus0(bin(aop::SUB, un(aop::FLOOR, q), f64(under))));
    }

    // `fix`: R's computation for the rows of `c` (X, Y over its columns; a
    // literal Y is the value yv). Exact pieces:
    //   - fq * y = p + e (Dekker's product: fq and y split into 26-bit
    //     halves, four exact partial products; the AST has no FMA). A literal
    //     y of at most 26 significant bits (3, 2.5, 1e6) needs no split:
    //     e = (fh * y - p) + fl * y.
    //   - d = x - p (Sterbenz: x and p within a factor 2 for |fq| >= 1; fq is
    //     0 or -1 otherwise, where p is 0 or -y and e = 0).
    //   - P = p + e rounded to the 64-bit grid at p, 2^-63 * ufp(p) (half that
    //     where p is a power of two and e points below it; ufp() is Rump's,
    //     |c - (1 - 2^-53) c| with c = (2^52 + 1) p), so T = d - rint(e / g) * g.
    //     Its sign is R's; from |fq| = 2^53 it is exact (14 bits of the grid).
    // Below |fq| = 2^53, floorl(T / y) is -1 or 0: the sign of T against y
    // (x itself where fq is +-0, as x * s may underflow). Above, n = rint(T / y)
    // and the exact r = T - n * y: one below n unless T / y rounds up to n in
    // 64 bits (|r| at most half a step at n, finer below a power of two). The
    // sum fq + k is rounded once, as in R. fq, e and T are materialized (the
    // AST shares no subexpressions; e is freed once T is made), and so is a
    // FLOAT64 divisor scaled by s = 2^-128 above 2^900 and 2^128 below 2^-960
    // where some row needs it (x times the same s, s = ys / y; R's long double
    // doesn't see the scale).
    const double split_c = 134217729.0;   // 2^27 + 1
    bool y_narrow = y_plain && y_bits <= 26;
    auto fix = [&](eval_ctx& c, expr const& X, expr const& Y, bool lit_y, double yv, bool y_float) {
        // v * sign(y), exact
        auto sy = [&](expr const& v) -> expr const& {
            if (lit_y) return yv > 0.0 ? v : bin(aop::MUL, v, lit(-1.0));
            expr const& sgn = bin(aop::SUB, f64(bin(aop::GREATER, Y, lit(0.0))), f64(bin(aop::LESS, Y, lit(0.0))));
            return bin(aop::MUL, v, sgn);
        };
        // strictly different signs of v and y
        auto vs_y = [&](expr const& v) -> expr const& { return bin(aop::LESS, sy(v), lit(0.0)); };
        // sign(v) differs from sign(F * y), v nonzero
        auto against_p = [&](expr const& v, expr const& F) -> expr const& {
            expr const& vs = sy(v);
            return bin(aop::LOGICAL_OR,
                       bin(aop::LOGICAL_AND, bin(aop::LESS, vs, lit(0.0)), bin(aop::GREATER, F, lit(0.0))),
                       bin(aop::LOGICAL_AND, bin(aop::GREATER, vs, lit(0.0)), bin(aop::LESS, F, lit(0.0))));
        };
        auto ufp = [&](expr const& a) -> expr const& {
            expr const& cc = bin(aop::MUL, lit(4503599627370497.0), a);   // 2^52 + 1
            return un(aop::ABS, bin(aop::SUB, cc, bin(aop::MUL, lit(1.0 - std::ldexp(1.0, -53)), cc)));
        };
        auto halve_if = [&](expr const& cond) -> expr const& {
            return bin(aop::SUB, lit(1.0), bin(aop::MUL, lit(0.5), f64(cond)));
        };
        auto split = [&](expr const& a, expr const*& hi, expr const*& lo) {
            expr const& cc = bin(aop::MUL, lit(split_c), a);
            hi = &bin(aop::SUB, cc, bin(aop::SUB, cc, a));
            lo = &bin(aop::SUB, a, *hi);
        };
        size_t fmark = c.cols.size();
        expr const& Q = bin(aop::TRUE_DIV, X, Y);
        expr const& F = ref(c, run(c, un(aop::FLOOR, Q)));
        expr const* Ys = &Y;
        expr const* Xs = &X;
        double ysv = yv;
        if (y_float) {
            expr const& ay = un(aop::ABS, Y);
            bool scaled = any_true(run(c, bin(aop::LOGICAL_OR,
                bin(aop::LOGICAL_AND, bin(aop::GREATER, ay, lit(y_hi)), bin(aop::LESS, ay, lit(inf))),
                bin(aop::LOGICAL_AND, bin(aop::LESS, ay, lit(y_lo)), bin(aop::GREATER, ay, lit(0.0)))))->view());
            if (scaled) {
                expr const& bh = f64(bin(aop::GREATER, ay, lit(y_hi)));
                expr const& bl = f64(bin(aop::LESS, ay, lit(y_lo)));
                expr const& s = bin(aop::ADD,
                    bin(aop::ADD, bin(aop::SUB, bin(aop::SUB, lit(1.0), bh), bl), bin(aop::MUL, bh, lit(std::ldexp(1.0, -128)))),
                    bin(aop::MUL, bl, lit(std::ldexp(1.0, 128))));
                Ys = &ref(c, run(c, bin(aop::MUL, Y, s)));
                Xs = &bin(aop::MUL, X, bin(aop::TRUE_DIV, *Ys, Y));
            }
        } else if (lit_y) {
            double ya = std::fabs(yv);
            double sc = ya > y_hi ? std::ldexp(1.0, -128) : ya < y_lo ? std::ldexp(1.0, 128) : 1.0;
            ysv = yv * sc;
            Ys = &lit(ysv);
            if (sc != 1.0) Xs = &bin(aop::MUL, X, lit(sc));
        }
        // the divisor's halves (a literal's on the host: hi rounded to 26 bits)
        auto y_halves = [&](expr const*& yh, expr const*& yl) {
            if (lit_y) {
                int ex;
                double m = std::frexp(ysv, &ex);
                double h = std::ldexp(std::nearbyint(std::ldexp(m, 26)), ex - 26);
                yh = &lit(h);
                yl = &lit(ysv - h);
            } else {
                split(*Ys, yh, yl);
            }
        };
        expr const& p = bin(aop::MUL, F, *Ys);
        size_t emark = c.cols.size();
        expr const *fh, *fl;
        split(F, fh, fl);
        expr const* e = nullptr;
        if (lit_y && y_narrow) {
            e = &bin(aop::ADD, bin(aop::SUB, bin(aop::MUL, *fh, *Ys), p), bin(aop::MUL, *fl, *Ys));
        } else {
            expr const *yh, *yl;
            y_halves(yh, yl);
            e = &bin(aop::ADD,
                bin(aop::ADD, bin(aop::ADD, bin(aop::SUB, bin(aop::MUL, *fh, *yh), p), bin(aop::MUL, *fh, *yl)),
                    bin(aop::MUL, *fl, *yh)),
                bin(aop::MUL, *fl, *yl));
        }
        expr const& E = ref(c, run(c, *e));
        // (p + [fq == 0]: a grid of 2^-63 where p = 0 and e = 0)
        expr const& S = ufp(bin(aop::ADD, p, f64(bin(aop::EQUAL, F, lit(0.0)))));
        expr const& down = bin(aop::LOGICAL_AND, bin(aop::EQUAL, un(aop::ABS, p), S), against_p(E, F));
        expr const& grid = bin(aop::MUL, bin(aop::MUL, S, lit(std::ldexp(1.0, -63))), halve_if(down));
        auto t_col = run(c, bin(aop::SUB, bin(aop::SUB, *Xs, p),
                                bin(aop::MUL, un(aop::RINT, bin(aop::TRUE_DIV, E, grid)), grid)));
        c.release_from(emark);
        expr const& T = ref(c, std::move(t_col));
        expr const& xy_differ = lit_y ? (yv > 0.0 ? bin(aop::LESS, X, lit(0.0)) : bin(aop::GREATER, X, lit(0.0)))
            : bin(aop::LOGICAL_OR,
                  bin(aop::LOGICAL_AND, bin(aop::LESS, X, lit(0.0)), bin(aop::GREATER, Y, lit(0.0))),
                  bin(aop::LOGICAL_AND, bin(aop::GREATER, X, lit(0.0)), bin(aop::LESS, Y, lit(0.0))));
        expr const& ks = f64(bin(aop::LOGICAL_OR, vs_y(T),
                                 bin(aop::LOGICAL_AND, bin(aop::EQUAL, F, lit(0.0)), xy_differ)));
        expr const& n = un(aop::RINT, bin(aop::TRUE_DIV, T, *Ys));
        expr const* r = nullptr;
        if (lit_y && y_narrow) {
            r = &bin(aop::SUB, T, bin(aop::MUL, n, *Ys));
        } else {
            expr const *yh, *yl;
            y_halves(yh, yl);
            r = &bin(aop::SUB, bin(aop::SUB, T, bin(aop::MUL, n, *yh)), bin(aop::MUL, n, *yl));
        }
        expr const& Sn = ufp(un(aop::ABS, n));
        expr const& half = bin(aop::MUL, bin(aop::MUL, Sn, lit(std::ldexp(1.0, -64))),
            halve_if(bin(aop::LOGICAL_AND, bin(aop::GREATER, n, lit(0.0)), bin(aop::EQUAL, un(aop::ABS, n), Sn))));
        expr const& stays = bin(aop::GREATER, un(aop::ABS, *r), bin(aop::MUL, un(aop::ABS, *Ys), half));
        expr const& kb = bin(aop::SUB, n, f64(bin(aop::LOGICAL_AND, vs_y(*r), stays)));
        expr const& big = f64(bin(aop::GREATER_EQUAL, un(aop::ABS, F), lit(two53)));
        expr const& k = bin(aop::SUB, bin(aop::MUL, big, kb), bin(aop::MUL, bin(aop::SUB, lit(1.0), big), ks));
        auto out = run(c, plus0(bin(aop::ADD, F, k)));
        c.release_from(fmark);
        return out;
    };

    // A literal divisor below 2^-960: every row is recomputed (the flag's
    // 2^-61 |x| could underflow).
    if (y_plain && std::fabs(yo.lit_value) < y_lo) {
        auto fixed = fix(ctx, x, y, true, yo.lit_value, false);
        auto use_q = run(ctx, bin(aop::GREATER, un(aop::ABS, q), lit(q_1_eps)));
        if (!any_true(use_q->view())) return fixed;
        auto quotient = run(ctx, plus0(q));
        return cudf::copy_if_else(quotient->view(), fixed->view(), use_q->view());
    }

    // The skip, for a finite literal divisor d: a finite sum of x (a NaN or
    // an infinity makes the sum non-finite in any order; an overflow only
    // fails the test), then a min/max read (min/max compare with `<`, which a
    // NaN fails, so on their own a NaN can hide an infinity) proving
    // |x| <= 2^10 |d|: then |fq| <= 2^10, and a residual at most 2^-63 |x|
    // needs |fq| >= 2^11, so no row is flagged. The bound is exact unless it
    // overflows (then no skip). An INT32/BOOL8 x needs no read when the bound
    // reaches 2^31.
    bool skip = false;
    if (y_plain && xo.col_idx >= 0) {
        cudf::column_view xv = ctx.cols[xo.col_idx];
        double bound = std::ldexp(std::fabs(yo.lit_value), 10);
        if (!std::isfinite(bound)) {
            skip = false;
        } else if (xv.type().id() != cudf::type_id::FLOAT64) {
            skip = bound >= 2147483648.0;
        } else if (xv.null_count() == xv.size()) {
            skip = true;
        } else if (column_sum_is_finite(xv)) {
            auto mm = cudf::minmax(xv);
            auto* lo = static_cast<cudf::numeric_scalar<double>*>(mm.first.get());
            auto* hi = static_cast<cudf::numeric_scalar<double>*>(mm.second.get());
            skip = lo->is_valid() && hi->is_valid() &&
                   std::max(std::fabs(lo->value()), std::fabs(hi->value())) <= bound;
        }
    }

    // The first pass. (Under the skip a literal divisor's fmod is recomputed
    // where it is read, as fast as a materialized remainder; otherwise the
    // mask reads it too, and it is materialized.)
    expr const& mod = skip ? bin(aop::MOD, x, y) : remainder();
    expr const& div = bin(aop::SUB, bin(aop::TRUE_DIV, bin(aop::SUB, x, mod), y), f64(differs(mod)));
    auto res = run(ctx, plus0(un(aop::RINT, div)));
    if (skip) return res;

    // The flagged rows (none of them R's q rows) and R's q rows (y == 0,
    // |q| > 2^63 or q infinite). One mask finds both: |q| >= 2^50 covers the
    // q tests, |y| < 2^-960 the zero.
    expr const& tiny = bin(aop::MUL, un(aop::ABS, x), lit(std::ldexp(1.0, -61)));
    expr const& near0 = bin(aop::LOGICAL_AND, bin(aop::NOT_EQUAL, mod, lit(0.0)),
                            bin(aop::LESS_EQUAL, un(aop::ABS, mod), tiny));
    expr const& near_y = bin(aop::LESS_EQUAL, bin(aop::SUB, un(aop::ABS, y), un(aop::ABS, mod)), tiny);
    expr const& amb = bin(aop::LOGICAL_OR, near0, near_y);
    expr const& big_q = bin(aop::GREATER_EQUAL, un(aop::ABS, q), lit(two50));
    expr const& odd = y_plain ? bin(aop::LOGICAL_OR, big_q, amb)
        : bin(aop::LOGICAL_OR, bin(aop::LOGICAL_OR, big_q, amb), bin(aop::LESS, un(aop::ABS, y), lit(y_lo)));
    auto odd_rows = run(ctx, odd);
    if (!any_true(odd_rows->view())) {
        ctx.release_from(mark);
        return res;
    }
    expr const& aq = un(aop::ABS, q);
    expr const& ay = un(aop::ABS, y);
    expr const& fix_q = bin(aop::LOGICAL_AND, bin(aop::GREATER_EQUAL, aq, lit(two50)), bin(aop::LESS_EQUAL, aq, lit(q_1_eps)));
    expr const& flag = y_plain ? bin(aop::LOGICAL_OR, fix_q, amb)
        : bin(aop::LOGICAL_OR, bin(aop::LOGICAL_OR, fix_q, amb),
              bin(aop::LOGICAL_AND, bin(aop::LESS, ay, lit(y_lo)), bin(aop::GREATER, ay, lit(0.0))));
    expr const& huge = bin(aop::GREATER, aq, lit(q_1_eps));
    expr const& special = y_plain ? huge : bin(aop::LOGICAL_OR, bin(aop::EQUAL, y, lit(0.0)), huge);
    // (a null row is not flagged)
    auto flagged = run(ctx, flag);
    if (flagged->has_nulls()) {
        flagged = cudf::replace_nulls(flagged->view(), cudf::numeric_scalar<bool>(false, true));
    }
    ctx.release_from(mark);
    bool has_flagged = any_true(flagged->view());
    if (has_flagged) {
        std::vector<cudf::column_view> src;
        if (xo.col_idx >= 0) src.push_back(ctx.cols[xo.col_idx]);
        if (yo.col_idx >= 0) src.push_back(ctx.cols[yo.col_idx]);
        auto rows = cuplyr::apply_retention_mask(cudf::table_view(src), flagged->view())->release();
        // (the gathered columns are the sub-context's inputs, owned here, so
        // that its release_from() frees what `fix` pushes)
        eval_ctx sub;
        for (auto& col : rows) sub.cols.push_back(col->view());
        cudf::size_type j = 0;
        auto operand_in = [&](operand const& o) -> expr const& {
            if (o.col_idx < 0) return *o.e;
            bool fp = sub.cols[j].type().id() == cudf::type_id::FLOAT64;
            expr const& r0 = tree.emplace<ast::column_reference>(j++);
            return fp ? r0 : f64(r0);
        };
        expr const& X = operand_in(xo);
        expr const& Y = operand_in(yo);
        auto fixed = fix(sub, X, Y, yo.is_lit, yo.lit_value, y_fp_col);
        res = std::move(cudf::boolean_mask_scatter(cudf::table_view({fixed->view()}),
                                                   cudf::table_view({res->view()}), flagged->view())->release()[0]);
    }
    // (with nothing flagged, the mask's rows are exactly R's q rows)
    col_ptr use_q = std::move(odd_rows);
    flagged.reset();
    if (has_flagged) {
        use_q = run(ctx, special);
        if (!any_true(use_q->view())) return res;
    }
    auto quotient = run(ctx, plus0(q));
    return cudf::copy_if_else(quotient->view(), res->view(), use_q->view());
}

inline std::unique_ptr<cudf::column> apply_checked_int(Rcpp::List node, eval_ctx& ctx, int kind) {
    if (kind == 3) return apply_double_mod(node, ctx);
    return kind == 1 ? apply_checked_int_add(node, ctx) : apply_checked_int_div(node, ctx);
}

// -----------------------------------------------------------------------------
// apply_handler(): the non-AST cuDF calls (section 2.3's second table).
// Column-producing arguments are materialize()'d; literal-only arguments
// (round()'s decimal places, %in%'s RHS set) are read directly off the IR
// node since they are host-side values, not per-row columns.
// -----------------------------------------------------------------------------

// Right-to-left chained copy_if_else shared by case_when() and
// replace_when()/replace_values(): result = cond_1 ? val_1 : (cond_2 ? val_2 :
// ... : `acc`). `acc` is the already-built default column (a view into the
// ctx or an input column). A NULL cond element takes the accumulated "else"
// side per copy_if_else()'s null-mask rule, i.e. dplyr's "NA condition is no
// match".
//
// Peak memory is O(rows), whatever the clause count (F30: a 500-key
// recode() lookup is 500 clauses): a literal value goes through the scalar
// overload instead of being expanded to a full column, each clause's scratch
// (condition mask, casted column) is released as soon as that clause is
// folded in, and the previous accumulator is freed when replaced.
inline std::unique_ptr<cudf::column> fold_clauses(
        eval_ctx& ctx, const cudf::data_type& target, cudf::column_view acc,
        const std::vector<Rcpp::List>& conds, const std::vector<Rcpp::List>& vals,
        const char* who) {
    std::string target_str = expr_type_to_str(target);
    std::unique_ptr<cudf::column> owned_acc;
    for (int i = static_cast<int>(conds.size()) - 1; i >= 0; --i) {
        size_t mark = ctx.cols.size();

        cudf::size_type cond_idx = materialize(conds[i], ctx);
        cudf::column_view cond_col = ctx.cols[cond_idx];
        if (cond_col.type().id() != cudf::type_id::BOOL8) {
            Rcpp::stop("%s: each condition must be logical, not %s",
                       who, expr_type_to_str(cond_col.type()).c_str());
        }

        Rcpp::List val_node = vals[i];
        std::unique_ptr<cudf::column> next;
        if (ir_kind(val_node) == "lit") {
            auto s = build_scalar(target_str, val_node["value"], ir_lit_is_na(val_node));
            next = cudf::copy_if_else(*s, acc, cond_col);
        } else {
            cudf::size_type val_idx = materialize(val_node, ctx);
            if (ctx.cols[val_idx].type().id() != target.id()) {
                auto casted = cudf::cast(ctx.cols[val_idx], target);
                val_idx = ctx.push(std::move(casted));
            }
            next = cudf::copy_if_else(ctx.cols[val_idx], acc, cond_col);
        }

        ctx.release_from(mark);
        owned_acc = std::move(next);  // frees the previous accumulator
        acc = owned_acc->view();
    }
    if (!owned_acc) {
        // Defensive only: the R parsers require at least one clause.
        return std::make_unique<cudf::column>(acc);
    }
    return owned_acc;
}

// The flags an R regex translated by R/regex.R runs with. DOTALL (R's `.`
// matches a newline) only when the pattern has a `.` outside brackets: libcudf
// gives a literal, `^literal` or `literal\Z` its literal fast path (contains(),
// starts_with(), ends_with(), replace()) only under DEFAULT flags, and DOTALL
// changes nothing but `.`.
inline cudf::strings::regex_flags r_regex_flags(bool dotall) {
    return dotall ? cudf::strings::regex_flags::DOTALL : cudf::strings::regex_flags::DEFAULT;
}

// #271: log10() / log2(). R calls the C library's log10()/log2(), exact at the
// powers of the base; log(x) / log(base) is often a bit off there (log10(1000)
// is 2.9999999999999996), and the device's log2() is not exact either. So q =
// log(x) / log(base) is kept (as before) and replaced by R's own answer where x
// equals one of a table of candidate powers: v sorted ascending, r = log10(v) /
// log2(v) computed on the host by the same libm R uses, so a row that takes r is
// R's answer by construction, whichever candidate set is in v. x is looked up
// with lower_bound(); a row takes r only when x EQUALS the gathered v exactly, so
// an index that is out of range, NULLified or just the wrong neighbour (NaN, null
// and huge needles included) can only mean "no hit" and the row keeps q.
// Candidates, base 10, for each k: what R parses from "1e<k>" (R_strtod, not
// always the correctly rounded value), R's own `10^k` (R_pow(10, k) and
// R_pow_di(10, k): a double or an integer exponent) and `1 / 10^-k` for k < 0;
// base 2: ldexp(1, k), k = -1074..1023 (exact, subnormals included). Only
// positive finite values are kept. An INT32 x looks up an INT32 table of the
// whole-number candidates, so no column is cast; a BOOL8 x is exact as q.
// All libcudf calls; the table's device columns live for one call only.
struct log_power_table {
    // Each is the candidates ascending followed by R's log of each, so a table
    // is one host-to-device copy: `pack` for a FLOAT64 x, `ipack` (the whole
    // numbers in 1..INT_MAX among them) for an INT32 x.
    std::vector<double> pack, ipack;
};

inline log_power_table build_log_power_table(bool base10) {
    std::vector<double> cand;
    if (base10) {
        for (int k = -323; k <= 308; ++k) {
            cand.push_back(R_strtod(("1e" + std::to_string(k)).c_str(), nullptr));
            cand.push_back(R_pow(10.0, k));
            cand.push_back(R_pow_di(10.0, k));
            if (k < 0) {
                cand.push_back(1.0 / R_pow(10.0, -k));
                cand.push_back(1.0 / R_pow_di(10.0, -k));
            }
        }
    } else {
        for (int k = -1074; k <= 1023; ++k) cand.push_back(std::ldexp(1.0, k));
    }
    cand.erase(std::remove_if(cand.begin(), cand.end(),
                              [](double d) { return !(d > 0.0 && std::isfinite(d)); }),
               cand.end());
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());

    std::vector<double> r, iv, ir;
    for (double d : cand) r.push_back(base10 ? std::log10(d) : std::log2(d));
    for (size_t i = 0; i < cand.size(); ++i) {
        if (cand[i] >= 1.0 && cand[i] <= 2147483647.0 && cand[i] == std::floor(cand[i])) {
            iv.push_back(cand[i]);
            ir.push_back(r[i]);
        }
    }
    log_power_table t;
    t.pack = cand;
    t.pack.insert(t.pack.end(), r.begin(), r.end());
    t.ipack = iv;
    t.ipack.insert(t.ipack.end(), ir.begin(), ir.end());
    return t;
}

inline std::unique_ptr<cudf::column> apply_log_exact(bool base10, cudf::size_type x_idx,
                                                     eval_ctx& ctx) {
    static const log_power_table t10 = build_log_power_table(true);
    static const log_power_table t2 = build_log_power_table(false);
    const log_power_table& t = base10 ? t10 : t2;
    using AO = cudf::ast::ast_operator;
    const double ln_b = std::log(base10 ? 10.0 : 2.0);  // R's log(10) / log(2)

    cudf::column_view x = ctx.cols[x_idx];
    if (x.size() == 0) return cudf::make_empty_column(cudf::data_type{cudf::type_id::FLOAT64});

    // any type but FLOAT64, INT32 and BOOL8 is cast (nothing else reaches here)
    std::unique_ptr<cudf::column> x_cast;
    const cudf::type_id xt = x.type().id();
    if (xt != cudf::type_id::FLOAT64 && xt != cudf::type_id::INT32 && xt != cudf::type_id::BOOL8) {
        x_cast = cudf::cast(x, cudf::data_type{cudf::type_id::FLOAT64});
        x = x_cast->view();
    }
    const bool x_is_f64 = x.type().id() == cudf::type_id::FLOAT64;
    const bool x_is_i32 = x.type().id() == cudf::type_id::INT32;

    // q = log(x) / log(base); an INT32 or BOOL8 x is promoted inside the tree
    auto quotient = [&] {
        f64_ast a;
        const auto& xd = x_is_f64 ? a.col(0) : a.op1(AO::CAST_TO_FLOAT64, a.col(0));
        return cudf::compute_column(cudf::table_view({x}),
                                    a.op2(AO::TRUE_DIV, a.op1(AO::LOG, xd), a.lit(ln_b)));
    };
    // log(1) = 0 and log(0) = -Inf: for a BOOL8 x the quotient is R's answer
    if (!x_is_f64 && !x_is_i32) return quotient();

    // one upload: the candidates, then R's answer for each
    const auto& pack = x_is_f64 ? t.pack : t.ipack;
    const cudf::size_type m = static_cast<cudf::size_type>(pack.size() / 2);
    auto packed = numeric_to_gpu(Rcpp::NumericVector(pack.begin(), pack.end()));
    auto halves = cudf::slice(packed->view(), std::vector<cudf::size_type>{0, m, m, 2 * m});
    std::unique_ptr<cudf::column> v_int;
    cudf::column_view v_col = halves[0];
    if (x_is_i32) {
        v_int = cudf::cast(halves[0], cudf::data_type{cudf::type_id::INT32});
        v_col = v_int->view();
    }
    const cudf::column_view r_col = halves[1];

    // idx in 0..m: the first candidate not below x (m: none, which NULLIFY nulls).
    // Column by column the live set is idx (4 bytes a row), g_v (8, with a
    // null mask) and hit; then g_r, hit and q; then the output: about 25 bytes
    // a row besides x.
    auto idx = cudf::lower_bound(cudf::table_view({v_col}), cudf::table_view({x}),
                                 {cudf::order::ASCENDING}, {cudf::null_order::AFTER});
    std::unique_ptr<cudf::column> hit;
    {
        auto g_v = cudf::gather(cudf::table_view({v_col}), idx->view(),
                                cudf::out_of_bounds_policy::NULLIFY)->release();
        f64_ast a;
        // (x or g_v null: a null hit, and the row keeps q)
        hit = cudf::compute_column(cudf::table_view({x, g_v[0]->view()}),
                                   a.op2(AO::EQUAL, a.col(0), a.col(1)));
    }
    auto g_r = cudf::gather(cudf::table_view({r_col}), idx->view(),
                            cudf::out_of_bounds_policy::NULLIFY)->release();
    idx.reset();
    auto q = quotient();
    return cudf::copy_if_else(g_r[0]->view(), q->view(), hit->view());
}

inline std::unique_ptr<cudf::column> apply_handler(Rcpp::List node, eval_ctx& ctx) {
    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];

    // ---- F42: integer +, -, *, %/%, %% (overflow / zero divisor -> NA) ----
    if (int kind = checked_int_kind(op, node, ctx)) {
        return apply_checked_int(node, ctx, kind);
    }

    // ---- %in%: contains(haystack, needles) + the never-NA post-step ----
    if (op == "%in%") {
        Rcpp::List x_node = args[0];
        Rcpp::List set_node = args[1];

        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];

        // Empty RHS set (`c()` parses to a NULL-valued literal; a typed
        // empty vector like `numeric(0)`/`character(0)` parses to a
        // zero-length-but-typed literal): R's `%in%` is always FALSE for
        // every element -- including NA (`NA %in% c()` is FALSE) -- with
        // no error, matching `match(x, character(0))` always returning "no
        // match". There is no haystack type to resolve or upload in this
        // case, so short-circuit before touching `set_node["type"]` at all
        // (T4 finding: this used to reach the NumericVector(NULL) coercion
        // below and throw "Not compatible with requested type").
        //
        // A BARE SCALAR NA RHS (`x %in% NA`, i.e. an isolated untyped-NA
        // literal node -- `ir_lit_from_r()`'s `na = TRUE, value = NULL`
        // shape) is a DIFFERENT case from the above and must NOT take this
        // shortcut, even though it also has a NULL `value` field: it is a
        // genuine one-element set *containing NA*, not an empty set (base
        // R: `NA %in% NA` is TRUE, `1 %in% NA` is FALSE -- distinct from
        // `1 %in% c()` also being FALSE but for an entirely different
        // reason). Phase 4 wave 2 finding: this was a real pre-existing
        // bug -- every prior caller of `%in%` always supplied a length>1 or
        // explicitly-typed RHS, so a bare scalar `NA` RHS never actually
        // reached this handler before `case_match()`/`replace_values()`'s
        // `NA ~ value` clauses started desugaring into exactly this shape
        // (see R/ir.R's `ir_parse_value_match_clauses()`). Handled in the
        // dedicated branch just below instead of falling into the vector
        // RHS switch (there is no `value` payload to convert).
        bool set_is_na_scalar = ir_lit_is_na(set_node);
        SEXP set_value_check = set_node["value"];
        bool set_is_empty = !set_is_na_scalar &&
            (Rf_isNull(set_value_check) || Rf_xlength(set_value_check) == 0);
        if (set_is_empty) {
            cudf::numeric_scalar<bool> false_scalar(false, true);
            return cudf::make_column_from_scalar(false_scalar, x_col.size());
        }

        if (set_is_na_scalar) {
            // A one-element haystack containing only NA: x's own NA rows
            // match (TRUE), every non-NA row does not (FALSE) -- no vector
            // conversion helper applies since there's no `value` to read,
            // so build the length-1 null column directly via build_scalar().
            // A DECLARED type (e.g. `NA_character_`, na=TRUE but type
            // non-NULL) is honored; a genuinely untyped bare NA adopts x's
            // own type directly (rather than the generic FLOAT64 default
            // used elsewhere) so the cast below is always a same-type
            // no-op -- a lossy cross-type cast attempt (e.g. FLOAT64 NA ->
            // STRING) could otherwise fail outright.
            SEXP set_type_sexp = set_node["type"];
            std::string set_type = Rf_isNull(set_type_sexp)
                ? expr_type_to_str(x_col.type())
                : Rcpp::as<std::string>(set_type_sexp);
            auto null_scalar = build_scalar(set_type, R_NilValue, true);
            auto haystack = cudf::make_column_from_scalar(*null_scalar, 1);
            if (haystack->type().id() != x_col.type().id()) {
                haystack = cudf::cast(haystack->view(), x_col.type());
            }
            auto contains_result = cudf::contains(haystack->view(), x_col);
            cudf::numeric_scalar<bool> fill_value(true, true);  // haystack contains NA
            return cudf::replace_nulls(contains_result->view(), fill_value);
        }

        SEXP set_type_sexp = set_node["type"];
        std::string set_type = Rf_isNull(set_type_sexp) ? "FLOAT64" : Rcpp::as<std::string>(set_type_sexp);
        SEXP set_value = set_node["value"];
        cudf::data_type set_dtype = expr_type_from_str(set_type);

        std::unique_ptr<cudf::column> haystack;
        bool set_has_na = false;
        const cudf::type_id x_id = x_col.type().id();

        switch (set_dtype.id()) {
            case cudf::type_id::FLOAT64: {
                Rcpp::NumericVector v(set_value);
                // Only NA_real_ is the null; a NaN in the set uploads as a
                // value and matches a NaN in x (match(NaN, NaN) is 1).
                for (R_xlen_t i = 0; i < v.size(); ++i) {
                    if (R_IsNA(v[i])) set_has_na = true;
                }
                // F123: match() compares in the common type, so a double set
                // beside an INT32/BOOL8 x keeps exactly the values x can hold
                // (the set is small, x is not: x stays as it is).
                if (x_id == cudf::type_id::INT32) {
                    std::vector<int> keep;
                    for (R_xlen_t i = 0; i < v.size(); ++i) {
                        if (std::isfinite(v[i]) && v[i] == std::trunc(v[i]) &&
                            std::fabs(v[i]) <= std::numeric_limits<int>::max()) {
                            keep.push_back(static_cast<int>(v[i]));
                        }
                    }
                    haystack = integer_to_gpu(Rcpp::IntegerVector(keep.begin(), keep.end()));
                } else if (x_id == cudf::type_id::BOOL8) {
                    std::vector<int> keep;
                    for (R_xlen_t i = 0; i < v.size(); ++i) {
                        if (v[i] == 0.0 || v[i] == 1.0) keep.push_back(static_cast<int>(v[i]));
                    }
                    haystack = logical_to_gpu(Rcpp::LogicalVector(keep.begin(), keep.end()));
                } else {
                    haystack = numeric_to_gpu(v);
                }
                break;
            }
            case cudf::type_id::INT32: {
                Rcpp::IntegerVector v(set_value);
                for (R_xlen_t i = 0; i < v.size(); ++i) {
                    if (Rcpp::IntegerVector::is_na(v[i])) set_has_na = true;
                }
                if (x_id == cudf::type_id::BOOL8) {  // F123: only 0L / 1L can equal a logical
                    std::vector<int> keep;
                    for (R_xlen_t i = 0; i < v.size(); ++i) {
                        if (v[i] == 0 || v[i] == 1) keep.push_back(v[i]);
                    }
                    haystack = logical_to_gpu(Rcpp::LogicalVector(keep.begin(), keep.end()));
                } else {
                    haystack = integer_to_gpu(v);
                }
                break;
            }
            case cudf::type_id::STRING: {
                Rcpp::CharacterVector v(set_value);
                for (R_xlen_t i = 0; i < v.size(); ++i) {
                    if (Rcpp::CharacterVector::is_na(v[i])) set_has_na = true;
                }
                haystack = character_to_gpu(v);
                break;
            }
            // #74: an integer64 set (int64 bits; INT64_MIN is its NA) beside an
            // INT64 x, matched exactly
            case cudf::type_id::INT64: {
                const int64_t* bits = reinterpret_cast<const int64_t*>(REAL(set_value));
                for (R_xlen_t i = 0; i < Rf_xlength(set_value); ++i) {
                    if (bits[i] == std::numeric_limits<int64_t>::min()) set_has_na = true;
                }
                haystack = int64_to_gpu(set_value);
                break;
            }
            case cudf::type_id::BOOL8: {
                Rcpp::LogicalVector v(set_value);
                for (R_xlen_t i = 0; i < v.size(); ++i) {
                    if (Rcpp::LogicalVector::is_na(v[i])) set_has_na = true;
                }
                haystack = logical_to_gpu(v);
                break;
            }
            // F41: a Date / POSIXct set (R/ir.R only lets one through when
            // its type is x's own), uploaded exactly like a column so equal
            // source values map to equal days / microseconds.
            case cudf::type_id::TIMESTAMP_DAYS:
            case cudf::type_id::TIMESTAMP_MICROSECONDS: {
                Rcpp::NumericVector v(set_value);
                for (R_xlen_t i = 0; i < v.size(); ++i) {
                    if (std::isnan(v[i])) set_has_na = true;
                }
                // Counts are ignored: a null in the set matches nothing, and
                // R's %in% is FALSE for a value that isn't in the set.
                TimestampUpload ignored;
                haystack = set_dtype.id() == cudf::type_id::TIMESTAMP_DAYS
                    ? date_to_gpu(v, ignored)
                    : posixct_to_gpu(v, ignored);
                break;
            }
            default:
                Rcpp::stop("Unsupported %%in%% set type: %s", set_type.c_str());
        }

        // Nothing in the set can equal x (every value was dropped above): FALSE,
        // or TRUE for x's NA rows when the set has an NA.
        if (haystack->size() == 0) {
            if (set_has_na) return cudf::is_null(x_col);
            cudf::numeric_scalar<bool> false_scalar(false, true);
            return cudf::make_column_from_scalar(false_scalar, x_col.size());
        }
        if (haystack->type().id() != x_col.type().id()) {
            haystack = cudf::cast(haystack->view(), x_col.type());
        }

        auto contains_result = cudf::contains(haystack->view(), x_col);

        // R's %in% never returns NA: NA %in% c(1,2) is FALSE, NA %in% c(NA,1)
        // is TRUE. contains()'s output null mask mirrors `needles`' (x_col's)
        // nulls; fill them with whether the haystack itself contained NA.
        cudf::numeric_scalar<bool> fill_value(set_has_na, true);
        return cudf::replace_nulls(contains_result->view(), fill_value);
    }

    // ---- F61: recode_lookup(x, keys, values, default, missing) ----
    //
    // recode() with literal keys: each row's key is found in one hash join
    // (keys are unique, so a row matches at most once), the matched rows take
    // the value (NA values stay null, scatter copies the source mask) and the
    // rest keep `default` (a literal, or x itself). A null x never matches
    // (null_equality::UNEQUAL), a NaN is read as null (F55: it is missing, and
    // a key is never NaN anyway). With `na_step` the missing rows then take
    // `missing`; cudf hashes -0 and 0 alike, so -0 matches the key 0.
    if (op == "recode_lookup") {
        Rcpp::List x_node = args[0];
        Rcpp::List keys_node = args[1];
        Rcpp::List vals_node = args[2];
        Rcpp::List def_node = args[3];
        Rcpp::List mis_node = args[4];
        Rcpp::List meta = node["meta"];
        bool na_step = Rcpp::as<bool>(meta["na_step"]);

        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];
        std::string out_str = Rcpp::as<std::string>(vals_node["type"]);
        cudf::data_type out_type = expr_type_from_str(out_str);

        std::unique_ptr<cudf::column> result;
        if (ir_kind(def_node) == "lit") {
            auto s = build_scalar(out_str, def_node["value"], ir_lit_is_na(def_node));
            result = cudf::make_column_from_scalar(*s, x_col.size());
        } else {
            // ir_parse_recode() only omits .default when the values have x's type.
            if (x_col.type().id() != out_type.id()) {
                Rcpp::stop("internal: recode_lookup without a default needs values of x's type");
            }
            result = std::make_unique<cudf::column>(x_col);
        }

        // Matched rows.
        if (x_col.size() > 0) {
            auto upload = [](const std::string& type, SEXP v) -> std::unique_ptr<cudf::column> {
                if (type == "STRING") return character_to_gpu(Rcpp::CharacterVector(v));
                if (type == "INT32") return integer_to_gpu(Rcpp::IntegerVector(v));
                if (type == "FLOAT64") return numeric_to_gpu(Rcpp::NumericVector(v));
                if (type == "BOOL8") return logical_to_gpu(Rcpp::LogicalVector(v));
                Rcpp::stop("recode(): unsupported type %s", type.c_str());
            };
            auto keys = upload(Rcpp::as<std::string>(keys_node["type"]), keys_node["value"]);
            auto vals = upload(out_str, vals_node["value"]);
            // ir_parse_recode() types the key literal with x's type.
            if (keys->type().id() != x_col.type().id()) {
                Rcpp::stop("internal: recode_lookup keys must have x's type");
            }

            cudf::column_view probe = ctx.cols[ctx.nan_as_null(x_idx)];
            auto [left_map, right_map] = cudf::inner_join(
                cudf::table_view({probe}), cudf::table_view({keys->view()}),
                cudf::null_equality::UNEQUAL);
            if (left_map->size() > 0) {
                cudf::column_view lm(cudf::device_span<cudf::size_type const>(
                    left_map->data(), left_map->size()));
                cudf::column_view rm(cudf::device_span<cudf::size_type const>(
                    right_map->data(), right_map->size()));
                auto picked = cudf::gather(cudf::table_view({vals->view()}), rm,
                                           cudf::out_of_bounds_policy::DONT_CHECK);
                auto scattered = cudf::scatter(picked->view(), lm,
                                               cudf::table_view({result->view()}));
                result = std::move(scattered->release()[0]);
            }
        }

        if (na_step && x_col.size() > 0) {
            auto s = build_scalar(out_str, mis_node["value"], ir_lit_is_na(mis_node));
            auto missing = cudf::is_null(ctx.cols[ctx.nan_as_null(x_idx)]);
            result = cudf::copy_if_else(*s, result->view(), missing->view());
        }
        return result;
    }

    // ---- log10(x) / log2(x) (#271): log(x) / log(base), R's own answer at the
    // exact powers of the base ----
    if (op == "log10" || op == "log2") {
        return apply_log_exact(op == "log10", materialize(args[0], ctx), ctx);
    }

    // ---- round(x) / round(x, digits): R's fround() (F67) ----
    //
    // R >= 4.0.0 does not round half-even on the scaled value (cudf::round
    // does, and 1.05 -> 1.1 where R gives 1.0): it builds the two candidates
    // xd = floor(|x| * 10^d) / 10^d and xu = ceil(|x| * 10^d) / 10^d, keeps the
    // one closer to |x| in double arithmetic, and on a tie the one whose scaled
    // value is even (src/nmath/fround.c, R 4.6.1). Reproduced here with the
    // same operations in the same order. R/ir.R's parse hook hands this
    // handler `digits` as a FLOAT64 literal holding R's raw double (a column,
    // NA or NaN digits never get here). The result is a double whatever x is.
    //
    // Host side (digits is a constant): the identity/zero/rint cases, `dig =
    // floor(digits + 0.5)`, 10^dig from R's own R_pow_di() (bit-identical to
    // R's), and the exponent `emin` that replaces fround's per-row
    // `M_LOG10_2 * (0.5 + logb(x)) + dig > DBL_DIG` test: that test is
    // monotone in logb(x) = floor(log2(x)) (exact, subnormals included), so
    // "no rounding needed" is exactly |x| >= 2^emin.
    // Device side, as compute_column() AST stages (each op is evaluated on its
    // own): the candidates xd and xu; dif = (xu - |x|) - (|x| - xd), whose sign
    // is the order of the two distances; the magnitude, xd or xu; then x's sign
    // (so -0 survives) is or-ed in from the bits, and the rows that need no
    // rounding (+-Inf, NaN, |x| >= 2^emin) take x itself. Nulls stay null.
    if (op == "round") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_in = ctx.cols[x_idx];

        double digits = 0.0;
        if (args.size() > 1) {
            Rcpp::List places_node = args[1];
            digits = Rcpp::as<double>(places_node["value"]);
        }

        // R coerces integer/logical x to double. The staged trees below read
        // x through a cast node instead, so a non-double x costs no column.
        const bool x_is_f64 = x_in.type().id() == cudf::type_id::FLOAT64;
        std::unique_ptr<cudf::column> x_cast;
        auto x_f64 = [&]() -> cudf::column_view {
            if (x_is_f64) return x_in;
            if (!x_cast) x_cast = cudf::cast(x_in, cudf::data_type{cudf::type_id::FLOAT64});
            return x_cast->view();
        };
        const double dmax = std::numeric_limits<double>::max();

        constexpr int kMaxDigits = 323;  // DBL_MAX_10_EXP + DBL_DIG
        constexpr int kMax10e = 308;     // DBL_MAX_10_EXP
        if (digits > kMaxDigits) {
            return std::make_unique<cudf::column>(x_f64());  // nothing to round
        }
        // an integer or logical x is whole: it is its own rounding at digits >= 0
        if (!x_is_f64 && digits >= 0.0) return std::move(x_cast = cudf::cast(x_in, cudf::data_type{cudf::type_id::FLOAT64}));

        // The arithmetic is cudf's AST interpreter (compute_column()): each AST
        // op is evaluated on its own, so R's operation order and rounding are
        // kept, and a stage's temporaries never exist as columns. Its cost is
        // per op (a division is worth three adds, and a node used twice in a
        // tree is evaluated twice), so the stages are cut where a value is
        // used more than once. Peak: at most four FLOAT64 columns besides x
        // (round() once held 21 temporaries at once and ran out of memory on
        // large tables).
        using AO = cudf::ast::ast_operator;
        auto xtab = [&](std::vector<cudf::column_view> cols) {
            cols.insert(cols.begin(), x_in);
            return cudf::table_view(cols);
        };
        auto X = [&](f64_ast& a) -> const cudf::ast::expression& {
            return x_is_f64 ? a.col(0) : a.op1(AO::CAST_TO_FLOAT64, a.col(0));
        };
        auto abs_x = [&](f64_ast& a) -> const cudf::ast::expression& { return a.op1(AO::ABS, X(a)); };

        if (digits < -kMax10e) {
            // +0 for every finite nonzero x; 0, +-Inf and NaN stay
            auto x = x_f64();
            f64_ast a;
            auto change = cudf::compute_column(
                cudf::table_view({x}),
                a.op2(AO::LOGICAL_AND, a.op2(AO::NOT_EQUAL, a.col(0), a.lit(0.0)),
                      a.op2(AO::LESS_EQUAL, a.op1(AO::ABS, a.col(0)), a.lit(dmax))));
            return cudf::copy_if_else(cudf::numeric_scalar<double>(0.0), x, change->view());
        }
        if (digits == 0.0) {
            return cudf::unary_operation(x_f64(), cudf::unary_operator::RINT);  // nearbyint(): half-even
        }

        const int dig = static_cast<int>(std::floor(digits + 0.5));
        // smallest e = logb(|x|) at which rounding is not needed
        constexpr double kLog10_2 = 0.301029995663981195213738894724;  // M_LOG10_2
        double emin_d = std::numeric_limits<double>::infinity();
        for (int e = -1074; e <= 1023; ++e) {
            if (kLog10_2 * (0.5 + e) + dig > 15) {
                emin_d = std::ldexp(1.0, e);
                break;
            }
        }
        const bool big = dig > kMax10e;  // 10^dig overflows: scale in two steps
        const double p = R_pow_di(10., big ? kMax10e : dig);
        const double p10 = big ? R_pow_di(10., dig - kMax10e) : 1.0;

        // |x| * 10^dig, and a value scaled back down, as fround() writes them
        auto x10_of = [&](f64_ast& a, const cudf::ast::expression& ax) -> const cudf::ast::expression& {
            const auto& t = a.op2(AO::MUL, ax, a.lit(p));
            return big ? a.op2(AO::MUL, t, a.lit(p10)) : t;
        };
        auto down = [&](f64_ast& a, const cudf::ast::expression& v) -> const cudf::ast::expression& {
            const auto& q = a.op2(AO::TRUE_DIV, v, a.lit(p));
            return big ? a.op2(AO::TRUE_DIV, q, a.lit(p10)) : q;
        };

        // Stages 1-2: the two candidates, xd = floor(|x| * 10^dig) / 10^dig and
        // xu = ceil(|x| * 10^dig) / 10^dig (equal where the scaled value is whole).
        auto xd = [&] {
            f64_ast a;
            return cudf::compute_column(
                xtab({}), down(a, a.op1(AO::FLOOR, x10_of(a, abs_x(a)))));
        }();
        auto xu = [&] {
            f64_ast a;
            return cudf::compute_column(
                xtab({}), down(a, a.op1(AO::CEIL, x10_of(a, abs_x(a)))));
        }();

        // Stage 3: dif = (xu - |x|) - (|x| - xd). Its sign is exactly the order
        // of du and dd (a - b is 0 only when a == b): du < dd is dif < 0, a tie
        // is dif == 0. Where xd == xu the row has no choice to make, so 1 is
        // added to keep it off 0 (it then reads "not less", and the pick below
        // gives xd, which is xu).
        auto dif = [&] {
            f64_ast a;
            const auto& ax = abs_x(a);
            const auto& d = a.op2(AO::SUB, a.op2(AO::SUB, a.col(2), ax), a.op2(AO::SUB, abs_x(a), a.col(1)));
            return cudf::compute_column(
                xtab({xd->view(), xu->view()}),
                a.op2(AO::ADD, d, a.op1(AO::CAST_TO_FLOAT64, a.op2(AO::EQUAL, a.col(1), a.col(2)))));
        }();

        // Stage 4: the magnitude, xd + (xu - xd) * up. xu - xd is exact (the two
        // are within a factor 2, Sterbenz) and so is the sum, so this is xd or
        // xu to the bit. up is "dif < 0", plus the tie rule of fround(): on
        // du == dd the candidate whose scaled value i10 is even. A tie needs
        // its own test of i10's parity, so that goes into the tree only when
        // some row is a tie (rare: a value exactly halfway in double arithmetic).
        const bool has_tie = cudf::contains(dif->view(), cudf::numeric_scalar<double>(0.0));
        auto up_of = [&](f64_ast& a) -> const cudf::ast::expression& {
            const auto& lt = a.op2(AO::LESS, a.col(3), a.lit(0.0));
            if (!has_tie) return lt;
            // i10 odd: half of it is not whole (i10 < 2^53 wherever it matters)
            const auto& half = a.op2(AO::MUL, a.op1(AO::FLOOR, x10_of(a, abs_x(a))), a.lit(0.5));
            return a.op2(AO::LOGICAL_OR, lt,
                         a.op2(AO::LOGICAL_AND, a.op2(AO::NOT_EQUAL, half, a.op1(AO::FLOOR, half)),
                               a.op2(AO::EQUAL, a.col(3), a.lit(0.0))));
        };
        // xu is Inf where xd + 1/10^dig overflows (digits near -308); then
        // xu - xd is Inf and 0 * Inf is NaN, so the pick is a copy_if_else.
        const bool xu_may_overflow = dig <= -290;
        std::unique_ptr<cudf::column> mag;
        if (xu_may_overflow) {
            f64_ast a;
            auto up = cudf::compute_column(xtab({xd->view(), xu->view(), dif->view()}), up_of(a));
            mag = cudf::copy_if_else(xu->view(), xd->view(), up->view());
        } else {
            f64_ast a;
            const auto& up = a.op1(AO::CAST_TO_FLOAT64, up_of(a));
            mag = cudf::compute_column(
                xtab({xd->view(), xu->view(), dif->view()}),
                a.op2(AO::ADD, a.col(1), a.op2(AO::MUL, a.op2(AO::SUB, a.col(2), a.col(1)), up)));
        }
        xd.reset();
        xu.reset();
        dif.reset();

        // Sign and the rows that are not rounded, in the bits of the double (an
        // integer AST costs the same per op but needs no division or cast):
        // out = mag | sign(x), so zero keeps its sign and a NaN keeps its
        // payload; rows are rounded when |x| < 2^emin (bits order like the
        // values; Inf and NaN sort above every finite one), the others keep x.
        auto x = x_f64();
        const cudf::data_type i64{cudf::type_id::INT64};
        auto xbits = cudf::bit_cast(x, i64);
        auto mbits = cudf::bit_cast(mag->view(), i64);
        std::deque<cudf::numeric_scalar<int64_t>> lits;
        auto i64lit = [&](cudf::ast::tree& t, int64_t v) -> const cudf::ast::expression& {
            lits.emplace_back(v, true);
            return t.emplace<cudf::ast::literal>(lits.back());
        };
        int64_t emin_bits;
        const double emin_cmp = std::isfinite(emin_d) ? emin_d : std::numeric_limits<double>::infinity();
        std::memcpy(&emin_bits, &emin_cmp, sizeof emin_bits);
        constexpr int64_t kAbsMask = 0x7fffffffffffffffLL;
        auto signed_mag = [&] {
            cudf::ast::tree t;
            const auto& s = t.emplace<cudf::ast::operation>(
                AO::BITWISE_AND, t.emplace<cudf::ast::column_reference>(1),
                i64lit(t, std::numeric_limits<int64_t>::min()));
            return cudf::compute_column(
                cudf::table_view({mbits, xbits}),
                t.emplace<cudf::ast::operation>(AO::BITWISE_OR, t.emplace<cudf::ast::column_reference>(0), s));
        }();
        mag.reset();
        auto ok = [&] {
            cudf::ast::tree t;
            const auto& m = t.emplace<cudf::ast::operation>(
                AO::BITWISE_AND, t.emplace<cudf::ast::column_reference>(0), i64lit(t, kAbsMask));
            return cudf::compute_column(
                cudf::table_view({xbits}),
                t.emplace<cudf::ast::operation>(AO::LESS, m, i64lit(t, emin_bits)));
        }();
        return cudf::copy_if_else(cudf::bit_cast(signed_mag->view(), x.type()), x, ok->view());
    }

    // ---- as_date(x) / as_posixct(x): TIMESTAMP_* -> TIMESTAMP_* cast
    // (Phase 11 L3) ----
    //
    // Backs `as.Date()`/`as.POSIXct()` applied to an EXISTING timestamp
    // COLUMN (R/ir.R's "as.Date"/"as.POSIXct" registry entries only emit
    // this op when the argument's inferred type is already one of the 5
    // TIMESTAMP_* granularities -- a STRING or numeric source returns NULL
    // at parse time instead, falling back to L1's CPU path, and a literal
    // argument is converted directly in R at parse time via
    // `ir_lit_from_r(as.Date(...))`, never reaching this handler at all).
    // `cudf::cast()` between timestamp granularities is a genuine unit
    // conversion (not a bit reinterpretation), so this is a correct,
    // single-kernel truncate/widen -- verified empirically (Rscript, no GPU
    // needed) against R's own defaults: `as.Date.POSIXct()`'s default `tz`
    // argument is the literal string `"UTC"` (NOT `attr(x, "tzone")` or
    // `Sys.timezone()`), and `as.POSIXct.Date()`'s default `tz` is also
    // `"UTC"` -- so both conversions operate on the UTC calendar day/instant
    // of the underlying value regardless of the object's own display
    // timezone. cuplyr's own POSIXct storage (`posixct_to_gpu()`,
    // `src/transfer_io.cpp`) is already UTC-normalized (R's POSIXct is
    // always epoch-seconds internally; only the `tzone` *display* attribute
    // varies), so a plain `cudf::cast()` reproduces R's exact default
    // behavior with no timezone adjustment needed on either side.
    if (op == "as_date" || op == "as_posixct") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];

        cudf::data_type target{op == "as_date" ? cudf::type_id::TIMESTAMP_DAYS
                                                : cudf::type_id::TIMESTAMP_MICROSECONDS};
        if (x_col.type().id() == target.id()) {
            return std::make_unique<cudf::column>(x_col);
        }
        // A Date holds int32 days; a POSIXct int64 microseconds only reaches
        // cuplyr::kMicrosMaxDays (R's double never overflows). A Date beyond that is
        // NA, flagged for R's warning, never a wrapped value.
        if (op == "as_posixct" && x_col.type().id() == cudf::type_id::TIMESTAMP_DAYS) {
            return cuplyr::days_to_micros(x_col, -cuplyr::kMicrosMaxDays, cuplyr::kMicrosMaxDays,
                                          &ctx.ts_out_of_range);
        }
        return cudf::cast(x_col, target);
    }

    // ---- date_add_days(d, n) / date_sub_days(d, n) (F37): a Date shifted by
    // a whole number of days. R/ir.R's "+"/"-" parse hook only builds these
    // for a TIMESTAMP_DAYS first arg and an INT32 second arg (column or
    // whole literal). The INT32 days are reinterpreted as DURATION_DAYS
    // (same 4-byte rep), so the cuDF timestamp +/- duration op gives
    // TIMESTAMP_DAYS back; a null on either side stays null.
    if (op == "date_add_days" || op == "date_sub_days") {
        Rcpp::List d_node = args[0];
        Rcpp::List n_node = args[1];
        cudf::size_type d_idx = materialize(d_node, ctx);
        cudf::size_type n_idx = materialize(n_node, ctx);
        cudf::column_view d_col = ctx.cols[d_idx];
        cudf::column_view n_col = ctx.cols[n_idx];
        auto days = cudf::bit_cast(n_col, cudf::data_type{cudf::type_id::DURATION_DAYS});
        return cudf::binary_operation(
            d_col, days,
            op == "date_add_days" ? cudf::binary_operator::ADD : cudf::binary_operator::SUB,
            cudf::data_type{cudf::type_id::TIMESTAMP_DAYS});
    }

    // ---- ts_add_us(t, n) / ts_sub_us(t, n) (F46): a POSIXct shifted by a
    // whole number of seconds; n is an INT64 literal in microseconds
    // (R/ir.R's "+"/"-" parse hook). Nulls stay null. ----
    if (op == "ts_add_us" || op == "ts_sub_us") {
        Rcpp::List t_node = args[0];
        Rcpp::List n_node = args[1];
        cudf::size_type t_idx = materialize(t_node, ctx);
        cudf::size_type n_idx = materialize(n_node, ctx);
        cudf::column_view t_col = ctx.cols[t_idx];
        auto dur = cudf::bit_cast(ctx.cols[n_idx],
                                  cudf::data_type{cudf::type_id::DURATION_MICROSECONDS});
        return cudf::binary_operation(
            t_col, dur,
            op == "ts_add_us" ? cudf::binary_operator::ADD : cudf::binary_operator::SUB,
            t_col.type());
    }

    // ---- floor_date / ceiling_date / round_date (F46). lubridate semantics:
    // floor goes toward -inf, ceiling keeps a POSIXct already on the boundary
    // but moves a Date up one unit (change_on_boundary defaults to TRUE for
    // a Date), round sends ties UP (floor(x + unit/2)) -- NOT cuDF's
    // round_datetimes (half-to-even). Scope is gated in R
    // (ir_parse_lubridate_rounding()): UTC POSIXct with second..day, Date
    // with day/week (Sunday start). ----
    if (is_round_date_op(op)) {
        const std::string fn = op.substr(0, op.find('_'));
        const std::string unit = op.substr(op.find("_date_") + 6);
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];

        if (x_col.type().id() == cudf::type_id::TIMESTAMP_DAYS) {
            if (unit == "day") {
                if (fn == "ceiling") {
                    cudf::numeric_scalar<int32_t> one(1, true);
                    auto i32 = cudf::bit_cast(x_col, cudf::data_type{cudf::type_id::INT32});
                    auto plus = cudf::binary_operation(i32, one, cudf::binary_operator::ADD,
                                                       cudf::data_type{cudf::type_id::INT32});
                    return std::make_unique<cudf::column>(
                        cudf::bit_cast(plus->view(), x_col.type()));
                }
                return std::make_unique<cudf::column>(x_col);
            }
            // week, Sunday start: k = days since Sunday = (d + 4) mod 7
            // (1970-01-01 is a Thursday)
            const cudf::data_type i32t{cudf::type_id::INT32};
            cudf::numeric_scalar<int32_t> four(4, true), seven(7, true);
            auto d = cudf::bit_cast(x_col, i32t);
            auto shifted = cudf::binary_operation(d, four, cudf::binary_operator::ADD, i32t);
            auto k = cudf::binary_operation(shifted->view(), seven,
                                            cudf::binary_operator::PYMOD, i32t);
            auto fl = cudf::binary_operation(d, k->view(), cudf::binary_operator::SUB, i32t);
            std::unique_ptr<cudf::column> res;
            if (fn == "floor") {
                res = std::move(fl);
            } else if (fn == "ceiling") {
                res = cudf::binary_operation(fl->view(), seven, cudf::binary_operator::ADD, i32t);
            } else {
                cudf::numeric_scalar<int32_t> four2(4, true);
                auto up = cudf::binary_operation(k->view(), four2,
                                                 cudf::binary_operator::GREATER_EQUAL,
                                                 cudf::data_type{cudf::type_id::BOOL8});
                auto up32 = cudf::cast(up->view(), i32t);
                auto up7 = cudf::binary_operation(up32->view(), seven,
                                                  cudf::binary_operator::MUL, i32t);
                res = cudf::binary_operation(fl->view(), up7->view(),
                                             cudf::binary_operator::ADD, i32t);
            }
            return std::make_unique<cudf::column>(cudf::bit_cast(res->view(), x_col.type()));
        }

        // POSIXct (microseconds)
        cudf::datetime::rounding_frequency freq;
        int64_t unit_us;
        if (unit == "second") { freq = cudf::datetime::rounding_frequency::SECOND; unit_us = 1000000LL; }
        else if (unit == "minute") { freq = cudf::datetime::rounding_frequency::MINUTE; unit_us = 60000000LL; }
        else if (unit == "hour") { freq = cudf::datetime::rounding_frequency::HOUR; unit_us = 3600000000LL; }
        else if (unit == "day") { freq = cudf::datetime::rounding_frequency::DAY; unit_us = 86400000000LL; }
        else Rcpp::stop("%s(): unsupported unit '%s'", fn.c_str(), unit.c_str());

        if (fn == "floor") return cudf::datetime::floor_datetimes(x_col, freq);
        if (fn == "ceiling") return cudf::datetime::ceil_datetimes(x_col, freq);
        cudf::duration_scalar<cudf::duration_us> half(
            cudf::duration_us{unit_us / 2}, true);
        auto shifted = cudf::binary_operation(x_col, half, cudf::binary_operator::ADD,
                                              x_col.type());
        return cudf::datetime::floor_datetimes(shifted->view(), freq);
    }

    // ---- toupper(x) / tolower(x): case.hpp (Phase 11 L5) ----
    if (op == "toupper" || op == "tolower") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::strings_column_view sv(ctx.cols[x_idx]);
        return (op == "toupper") ? cudf::strings::to_upper(sv) : cudf::strings::to_lower(sv);
    }

    // ---- factor_codes(f) (F50): R/ir.R's ir_bind() strips this op to its
    // column (a factor column already IS its INT32 codes), so it must never get
    // here; fail loudly rather than silently copy if a path skipped ir_bind(). ----
    if (op == "factor_codes") {
        Rcpp::stop("internal: factor_codes reached C++ (ir_bind() should have stripped it)");
    }

    // ---- factor_labels(f, levels) (F50): as.character() of a factor column.
    // Gathers the level strings by code - 1; NA codes give NA. `levels` is a
    // STRING literal node holding the whole level vector (R/ir.R,
    // ir_parse_factor_conversion()). ----
    if (op == "factor_labels") {
        Rcpp::List x_node = args[0];
        Rcpp::List lev_node = args[1];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];
        if (x_col.type().id() != cudf::type_id::INT32) {
            Rcpp::stop("factor_labels(): operand is not a factor (INT32 code) column");
        }
        SEXP lev_value = lev_node["value"];
        Rcpp::CharacterVector levels = Rf_isNull(lev_value) ? Rcpp::CharacterVector(0)
                                                            : Rcpp::CharacterVector(lev_value);
        return decode_codes_to_labels(x_col, levels);
    }

    // ---- second_dbl(x) (#197): lubridate::second() of a POSIXct, R's
    // as.POSIXlt()$sec: a double, `(floor(d) %% 60) + (d - floor(d))` for the
    // instant d in seconds. d is computed as collect() does (int64 microseconds
    // to double, then true division by 1e6) so the value is bit-for-bit what R
    // gives on the collected column. Nulls stay null. ----
    if (op == "second_dbl") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];
        if (x_col.type().id() != cudf::type_id::TIMESTAMP_MICROSECONDS) {
            Rcpp::stop("second_dbl(): operand is not a TIMESTAMP_MICROSECONDS column");
        }
        const cudf::data_type f64{cudf::type_id::FLOAT64};
        auto us = cudf::bit_cast(x_col, cudf::data_type{cudf::type_id::INT64});
        cudf::numeric_scalar<double> million(1e6, true);
        cudf::numeric_scalar<double> sixty(60.0, true);
        // Each FLOAT64 temporary is released as soon as it is dead: peak is
        // three columns (8 bytes a row each) rather than six.
        auto d = [&] {
            auto usd = cudf::cast(us, f64);
            return cudf::binary_operation(usd->view(), million, cudf::binary_operator::TRUE_DIV, f64);
        }();
        auto fl = cudf::unary_operation(d->view(), cudf::unary_operator::FLOOR);
        auto frac = cudf::binary_operation(d->view(), fl->view(), cudf::binary_operator::SUB, f64);
        d.reset();
        auto whole = cudf::binary_operation(fl->view(), sixty, cudf::binary_operator::PYMOD, f64);
        fl.reset();
        return cudf::binary_operation(whole->view(), frac->view(), cudf::binary_operator::ADD, f64);
    }

    // ---- cast_float64(x) (F50): as.numeric() of a factor's codes; nulls kept ----
    if (op == "cast_float64") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];
        if (x_col.type().id() == cudf::type_id::FLOAT64) {
            return std::make_unique<cudf::column>(x_col);
        }
        return cudf::cast(x_col, cudf::data_type{cudf::type_id::FLOAT64});
    }

    // ---- cast_int32(x) (F48): a whole-valued numeric cast to INT32, nulls
    // kept. ntile() computes its bins with dplyr's FLOAT64 formula and casts
    // once at the end (an INT32 chain would pay F42's range checks per node). ----
    if (op == "cast_int32") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];
        if (x_col.type().id() == cudf::type_id::INT32) {
            return std::make_unique<cudf::column>(x_col);
        }
        return cudf::cast(x_col, cudf::data_type{cudf::type_id::INT32});
    }

    // ---- rw_agg_i32 / rw_agg_f64 (F49): a rowwise horizontal aggregate. The
    // operands are the columns of one row (sum/mean/min/max/prod of
    // c_across(a:e), of c(a, b), of several column arguments), so the
    // aggregate is a fold over columns, not over rows. meta$fn is the function
    // and meta$na_rm its flag; `_i32` returns INT32 (sum, min and max of
    // INT32/BOOL8 operands), `_f64` returns FLOAT64 (everything else). NA
    // semantics are R's:
    //   na.rm = FALSE   any NA operand gives NA;
    //   sum / prod      NAs count as 0 / 1 (all-NA gives 0 / 1);
    //   mean            sum of the non-NA values over their count (all-NA: NaN,
    //                   0/0 is a real NaN here, not a null);
    //   min / max       the extreme of the non-NA values; an all-NA row has
    //                   none: INT32 raises flag 2 (R retypes to double), FLOAT64
    //                   gives +-Inf and raises flag 4 / 8 (R's warning).
    //                   Zero rows raise 16 / 32 (INT32) or 4 / 8 (FLOAT64).
    // FLOAT64 operands add R's NaN rules: under na.rm = TRUE a NaN is missing
    // too (the NaN-as-null mask first); under na.rm = FALSE min/max give NaN for a
    // NaN operand unless an NA is present (NA wins), whatever the operand
    // order, and sum/mean/prod propagate NaN arithmetically.
    // An INT32 sum accumulates in INT64 and raises flag 1 when a row leaves
    // +-.Machine$integer.max (R's sum() returns a double there). ----
    if (op == "rw_agg_i32" || op == "rw_agg_f64") {
        Rcpp::List meta = node["meta"];
        const std::string fn = Rcpp::as<std::string>(meta["fn"]);
        const bool na_rm = Rcpp::as<bool>(meta["na_rm"]);
        const bool as_int = (op == "rw_agg_i32");
        const int k = args.size();
        if (k < 1) Rcpp::stop("rw_agg: no operands");

        const bool is_minmax = (fn == "min" || fn == "max");
        const cudf::data_type f64{cudf::type_id::FLOAT64};
        const cudf::data_type work =
            is_minmax ? cudf::data_type{as_int ? cudf::type_id::INT32 : cudf::type_id::FLOAT64}
                      : (fn == "sum" && as_int ? cudf::data_type{cudf::type_id::INT64} : f64);

        // F67: R's sum()/mean() accumulate from +0, so all -0 operands give
        // +0 where a fold that starts from the first operand gives -0. A
        // double sum/mean starts from `first + 0` instead of a copy of the
        // first operand (same allocation; the addition changes only a -0).
        // An operand cast from an integer is never -0.
        const bool from_plus_zero =
            work.id() == cudf::type_id::FLOAT64 && (fn == "sum" || fn == "mean");
        auto load = [&](int i) -> std::unique_ptr<cudf::column> {
            Rcpp::List a = args[i];
            cudf::size_type idx = materialize(a, ctx);
            cudf::column_view c = ctx.cols[idx];
            if (c.type().id() == work.id()) {
                if (i == 0 && from_plus_zero) {
                    // an AST (one fused kernel) is ~3x faster than
                    // binary_operation() with a scalar here, close to the copy
                    f64_ast a;
                    return cudf::compute_column(
                        cudf::table_view({c}),
                        a.op2(cudf::ast::ast_operator::ADD, a.col(0), a.lit(0.0)));
                }
                return std::make_unique<cudf::column>(c);
            }
            return cudf::cast(c, work);
        };
        auto fill_scalar = [&](double v) -> std::unique_ptr<cudf::scalar> {
            if (work.id() == cudf::type_id::INT64) {
                return std::make_unique<cudf::numeric_scalar<int64_t>>(static_cast<int64_t>(v), true);
            }
            if (work.id() == cudf::type_id::INT32) {
                return std::make_unique<cudf::numeric_scalar<int32_t>>(static_cast<int32_t>(v), true);
            }
            return std::make_unique<cudf::numeric_scalar<double>>(v, true);
        };

        cudf::binary_operator fold_op = cudf::binary_operator::ADD;
        if (fn == "prod") fold_op = cudf::binary_operator::MUL;
        if (fn == "min") fold_op = cudf::binary_operator::NULL_MIN;
        if (fn == "max") fold_op = cudf::binary_operator::NULL_MAX;
        // what a NA operand counts as when na.rm = TRUE (min/max just skip it)
        const double neutral = (fn == "prod") ? 1.0 : 0.0;

        std::vector<std::unique_ptr<cudf::column>> operands;  // kept for the validity AND
        std::unique_ptr<cudf::column> acc;
        std::unique_ptr<cudf::column> count;  // mean, na.rm = TRUE: non-NA operands per row
        std::unique_ptr<cudf::column> any_nan;  // FLOAT64 min/max, na.rm = FALSE: a NaN operand
        const bool f64_work = (work.id() == cudf::type_id::FLOAT64);
        for (int i = 0; i < k; ++i) {
            auto x = load(i);
            if (is_minmax && !na_rm) {
                operands.push_back(std::make_unique<cudf::column>(x->view()));
            }
            if (f64_work && is_minmax && !na_rm) {
                // R: a NaN operand makes min()/max() NaN (an NA operand wins
                // over it, applied below through the validity AND). The fold
                // itself must not see NaN: NULL_MIN/NULL_MAX compare, and a
                // comparison with NaN depends on the operand order.
                auto nan_here = cudf::is_nan(x->view());
                any_nan = (i == 0) ? std::move(nan_here)
                                   : cudf::binary_operation(any_nan->view(), nan_here->view(),
                                                            cudf::binary_operator::LOGICAL_OR,
                                                            cudf::data_type{cudf::type_id::BOOL8});
            }
            if (f64_work && (na_rm || is_minmax)) {
                // a GPU-computed NaN is a missing value to R's na.rm = TRUE
                // (cuplyr's summarise() agrees, F22): make it null, so the
                // neutral fill, the mean's count and the min/max fold skip it
                auto nn = cuplyr::nan_null_mask(x->view());
                if (nn.second > 0 || x->null_count() > 0) {
                    x->set_null_mask(std::move(*nn.first), nn.second);
                }
            }
            if (fn == "mean" && na_rm) {
                auto valid = cudf::cast(cudf::is_valid(x->view())->view(), f64);
                count = i == 0 ? std::move(valid)
                               : cudf::binary_operation(count->view(), valid->view(),
                                                        cudf::binary_operator::ADD, f64);
            }
            if (na_rm && !is_minmax) {
                x = cudf::replace_nulls(x->view(), *fill_scalar(neutral));
            }
            acc = (i == 0) ? std::move(x)
                           : cudf::binary_operation(acc->view(), x->view(), fold_op, work);
        }

        if (is_minmax && acc->size() == 0) {
            // zero rows: dplyr still evaluates min()/max() once, on the empty
            // group (+-Inf with R's warning; a double even for INT32 operands)
            if (as_int) {
                ctx.rw_flags |= (fn == "min") ? 16 : 32;
            } else {
                ctx.rw_flags |= (fn == "min") ? 4 : 8;
            }
        }

        if (fn == "mean") {
            if (na_rm) {
                acc = cudf::binary_operation(acc->view(), count->view(),
                                             cudf::binary_operator::TRUE_DIV, f64);
            } else {
                cudf::numeric_scalar<double> kk(static_cast<double>(k), true);
                acc = cudf::binary_operation(acc->view(), kk, cudf::binary_operator::TRUE_DIV, f64);
            }
        } else if (is_minmax && !na_rm) {
            if (any_nan) {
                const cudf::numeric_scalar<double> nan_value(
                    std::numeric_limits<double>::quiet_NaN(), true);
                acc = cudf::copy_if_else(nan_value, acc->view(), any_nan->view());
            }
            std::vector<cudf::column_view> views;
            for (auto& o : operands) views.push_back(o->view());
            auto mask = cudf::bitmask_and(cudf::table_view(views));
            acc->set_null_mask(std::move(mask.first), mask.second);
        } else if (is_minmax) {
            if (acc->null_count() > 0) {
                if (as_int) {
                    ctx.rw_flags |= 2;
                } else {
                    ctx.rw_flags |= (fn == "min") ? 4 : 8;
                    acc = cudf::replace_nulls(
                        acc->view(),
                        *fill_scalar(fn == "min" ? std::numeric_limits<double>::infinity()
                                                 : -std::numeric_limits<double>::infinity()));
                }
            }
        } else if (fn == "sum" && as_int) {
            auto mm = cudf::minmax(acc->view());
            const double lim = 2147483647.0;
            if (mm.first->is_valid() && mm.second->is_valid()) {
                auto lo = static_cast<cudf::numeric_scalar<int64_t>*>(mm.first.get())->value();
                auto hi = static_cast<cudf::numeric_scalar<int64_t>*>(mm.second.get())->value();
                if (static_cast<double>(lo) < -lim || static_cast<double>(hi) > lim) {
                    ctx.rw_flags |= 1;
                }
            }
            acc = cudf::cast(acc->view(), cudf::data_type{cudf::type_id::INT32});
        }
        return acc;
    }

    // ---- is.nan(x) (F55): TRUE only for a valid NaN. A null (NA) is FALSE, and
    // the data under a null slot can hold NA_real_'s NaN payload, so
    // cudf::is_nan() alone is wrong. A non-floating column has no NaN: all FALSE.
    // Never nan_as_null(): this is the NaN test itself. ----
    if (op == "is.nan") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];
        cudf::data_type bool_t{cudf::type_id::BOOL8};
        if (x_col.type().id() == cudf::type_id::FLOAT64 ||
            x_col.type().id() == cudf::type_id::FLOAT32) {
            return valid_nan(x_col);
        }
        cudf::numeric_scalar<bool> no(false, true);
        return cudf::make_column_from_scalar(no, x_col.size());
    }

    // ---- nchar(x): attributes.hpp count_characters(), cast defensively to
    // the registry-declared INT32 (Phase 11 L5) ----
    if (op == "nchar") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::strings_column_view sv(ctx.cols[x_idx]);
        auto result = cudf::strings::count_characters(sv);
        if (result->type().id() != cudf::type_id::INT32) {
            result = cudf::cast(result->view(), cudf::data_type{cudf::type_id::INT32});
        }
        return result;
    }

    // ---- substr(x, start0, stop0): slice_strings() -- R/ir.R's
    // ir_parse_substr() already converted R's inclusive 1-based [start,
    // stop] into cuDF's exclusive 0-based [start, stop), clamped so
    // start0 >= 0 and stop0 >= start0 (Phase 11 L5) ----
    if (op == "substr") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::strings_column_view sv(ctx.cols[x_idx]);

        Rcpp::List start_node = args[1];
        Rcpp::List stop_node = args[2];
        int32_t start0 = Rcpp::as<int32_t>(start_node["value"]);
        int32_t stop0 = Rcpp::as<int32_t>(stop_node["value"]);
        return cuplyr::slice_strings_range(sv, start0, stop0);
    }

    // ---- trimws(x, which): strip.hpp (Phase 11 L5) ----
    if (op == "trimws") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::strings_column_view sv(ctx.cols[x_idx]);

        Rcpp::List which_node = args[1];
        std::string which = Rcpp::as<std::string>(which_node["value"]);
        cudf::strings::side_type side = cudf::strings::side_type::BOTH;
        if (which == "left") side = cudf::strings::side_type::LEFT;
        else if (which == "right") side = cudf::strings::side_type::RIGHT;
        return cudf::strings::strip(sv, side);
    }

    // ---- paste0(...)/paste(...): row-wise concatenate() (Phase 11 L5).
    // args = [str_col_1, ..., str_col_N, sep_literal]; narep = "NA" matches
    // R's own "a genuine NA argument becomes the literal string 'NA'" rule
    // (verified empirically: paste0("a", NA, "b") is "aNAb", not NA). ----
    if (op == "paste_cols") {
        int n = args.size();
        Rcpp::List sep_node = args[n - 1];
        std::string sep = r_scalar_utf8(Rcpp::as<SEXP>(sep_node["value"]));

        std::vector<cudf::column_view> str_cols;
        std::vector<std::unique_ptr<cudf::column>> owned_broadcasts;
        str_cols.reserve(static_cast<size_t>(n - 1));
        for (int i = 0; i < n - 1; ++i) {
            Rcpp::List a = args[i];
            if (ir_kind(a) == "lit") {
                bool na = ir_lit_is_na(a);
                std::string v = na ? std::string() : r_scalar_utf8(Rcpp::as<SEXP>(a["value"]));
                cudf::string_scalar sc(v, !na);
                auto col = cudf::make_column_from_scalar(sc, ctx.num_rows());
                str_cols.push_back(col->view());
                owned_broadcasts.push_back(std::move(col));
            } else {
                cudf::size_type idx = materialize(a, ctx);
                str_cols.push_back(ctx.cols[idx]);
            }
        }

        cudf::table_view str_table(str_cols);
        cudf::string_scalar sep_scalar(sep, true);
        cudf::string_scalar narep_scalar("NA", true);
        return cudf::strings::concatenate(str_table, sep_scalar, narep_scalar);
    }

    // ---- grepl(x, pattern, fixed, run_pattern, dotall): contains()/
    // contains_re(), NA -> FALSE (Phase 11 L5) ----
    if (op == "grepl") {
        Rcpp::List x_node = args[0];
        Rcpp::List pattern_node = args[1];
        Rcpp::List fixed_node = args[2];
        // args[1] is the pattern as the user wrote it (kept for explain());
        // the one to run is args[3]: R's regex translated to cuDF's (R/regex.R),
        // with args[4] saying whether it needs DOTALL
        Rcpp::List run_pattern_node = args[3];
        Rcpp::List dotall_node = args[4];

        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::strings_column_view sv(ctx.cols[x_idx]);
        std::string pattern = r_scalar_utf8(Rcpp::as<SEXP>(pattern_node["value"]));
        bool fixed = Rcpp::as<bool>(fixed_node["value"]);

        std::unique_ptr<cudf::column> result;
        if (fixed) {
            cudf::string_scalar target(pattern, true);
            result = cudf::strings::contains(sv, target);
        } else {
            std::string run_pattern = r_scalar_utf8(Rcpp::as<SEXP>(run_pattern_node["value"]));
            auto prog = cudf::strings::regex_program::create(
                run_pattern, r_regex_flags(Rcpp::as<bool>(dotall_node["value"])));
            result = cudf::strings::contains_re(sv, *prog);
        }

        // R's grepl() treats a NA element of x as FALSE (verified
        // empirically), unlike contains_re()/contains(), which null-
        // propagate -- fix up after the fact, exactly like %in%'s own
        // never-NA rule above.
        cudf::numeric_scalar<bool> false_scalar(false, true);
        return cudf::replace_nulls(result->view(), false_scalar);
    }

    // ---- sub(x, pattern, replacement, fixed, run_pattern, run_replacement,
    // dotall) / gsub(...): replace_re()/replace(); sub() replaces only the
    // first match per string, gsub() every match (Phase 11 L5) ----
    if (op == "sub" || op == "gsub") {
        Rcpp::List x_node = args[0];
        Rcpp::List pattern_node = args[1];
        Rcpp::List repl_node = args[2];
        Rcpp::List fixed_node = args[3];
        // args[1]/args[2] are the pattern and replacement as written (for
        // explain()); args[4]/args[5] are what runs: the translated pattern and
        // the replacement with its escapes resolved (R/regex.R); args[6] says
        // whether the pattern needs DOTALL
        Rcpp::List run_pattern_node = args[4];
        Rcpp::List run_repl_node = args[5];
        Rcpp::List dotall_node = args[6];

        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::strings_column_view sv(ctx.cols[x_idx]);
        std::string pattern = r_scalar_utf8(Rcpp::as<SEXP>(pattern_node["value"]));
        std::string repl = r_scalar_utf8(Rcpp::as<SEXP>(repl_node["value"]));
        bool fixed = Rcpp::as<bool>(fixed_node["value"]);
        cudf::size_type maxrepl = (op == "sub") ? 1 : -1;

        if (fixed) {
            cudf::string_scalar target(pattern, true);
            cudf::string_scalar repl_scalar(repl, true);
            return cudf::strings::replace(sv, target, repl_scalar, maxrepl);
        }

        std::string run_pattern = r_scalar_utf8(Rcpp::as<SEXP>(run_pattern_node["value"]));
        std::string run_repl = r_scalar_utf8(Rcpp::as<SEXP>(run_repl_node["value"]));
        auto prog = cudf::strings::regex_program::create(
            run_pattern, r_regex_flags(Rcpp::as<bool>(dotall_node["value"])));
        cudf::string_scalar repl_scalar(run_repl, true);
        std::optional<cudf::size_type> max_count =
            (op == "sub") ? std::optional<cudf::size_type>(1) : std::nullopt;
        return cudf::strings::replace_re(sv, *prog, repl_scalar, max_count);
    }

    // ---- startsWith(x, prefix) / endsWith(x, suffix): find.hpp. NA
    // propagates like R's own startsWith()/endsWith() (no fixup needed,
    // unlike grepl() above) (Phase 11 L5) ----
    if (op == "starts_with" || op == "ends_with") {
        Rcpp::List x_node = args[0];
        Rcpp::List target_node = args[1];

        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::strings_column_view sv(ctx.cols[x_idx]);
        std::string target_str = r_scalar_utf8(Rcpp::as<SEXP>(target_node["value"]));
        cudf::string_scalar target(target_str, true);

        return (op == "starts_with") ? cudf::strings::starts_with(sv, target)
                                      : cudf::strings::ends_with(sv, target);
    }

    // ---- year/month/day/hour/minute/second/quarter/yday/wday: datetime.hpp
    // (Phase 11 L6). Cast immediately to the registry-declared INT32 so
    // nested usage sees the real type (see resolve_static_type()'s matching
    // cases above for why this matters) ----
    if (op == "year" || op == "month" || op == "day" || op == "hour" ||
        op == "minute" || op == "second" || op == "quarter" || op == "yday" ||
        op == "wday") {
        Rcpp::List x_node = args[0];
        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];

        std::unique_ptr<cudf::column> result;
        if (op == "quarter") {
            result = cudf::datetime::extract_quarter(x_col);
        } else if (op == "yday") {
            result = cudf::datetime::day_of_year(x_col);
        } else {
            static const std::map<std::string, cudf::datetime::datetime_component> comp_table = {
                {"year", cudf::datetime::datetime_component::YEAR},
                {"month", cudf::datetime::datetime_component::MONTH},
                {"day", cudf::datetime::datetime_component::DAY},
                {"hour", cudf::datetime::datetime_component::HOUR},
                {"minute", cudf::datetime::datetime_component::MINUTE},
                {"second", cudf::datetime::datetime_component::SECOND},
                {"wday", cudf::datetime::datetime_component::WEEKDAY},
            };
            result = cudf::datetime::extract_datetime_component(x_col, comp_table.at(op));
        }

        if (result->type().id() != cudf::type_id::INT32) {
            result = cudf::cast(result->view(), cudf::data_type{cudf::type_id::INT32});
        }

        if (op == "wday") {
            // cuDF WEEKDAY is ISO Mon=1..Sun=7; lubridate::wday()'s default
            // (week_start = 7, i.e. Sunday) is Sun=1, Mon=2, ..., Sat=7 --
            // verified empirically (plain Rscript, no GPU): (w %% 7) + 1
            // maps cuDF's convention onto lubridate's exactly (Mon:
            // (1 %% 7) + 1 = 2; Sun: (7 %% 7) + 1 = 1). R/ir.R's
            // ir_parse_lubridate_accessor() only goes native for wday()
            // when the global lubridate.week.start option is still at its
            // own default (7), so this remap is always valid here.
            cudf::numeric_scalar<int32_t> seven(7, true);
            cudf::numeric_scalar<int32_t> one(1, true);
            auto modded = cudf::binary_operation(result->view(), seven, cudf::binary_operator::PYMOD,
                                                  cudf::data_type{cudf::type_id::INT32});
            result = cudf::binary_operation(modded->view(), one, cudf::binary_operator::ADD,
                                             cudf::data_type{cudf::type_id::INT32});
        }

        return result;
    }

    // ---- if_else(cond, yes, no, missing=): copy_if_else + a second pass
    // for NA-condition rows (Phase 4) ----
    if (op == "if_else") {
        Rcpp::List cond_node = args[0];
        Rcpp::List yes_node = args[1];
        Rcpp::List no_node = args[2];
        bool has_missing = args.size() == 4;

        cudf::size_type cond_idx = materialize(cond_node, ctx);
        cudf::column_view cond_col = ctx.cols[cond_idx];
        if (cond_col.type().id() != cudf::type_id::BOOL8) {
            Rcpp::stop("if_else(): `condition` must be logical, not %s",
                       expr_type_to_str(cond_col.type()).c_str());
        }

        // Unify yes/no/missing to one common cudf type (mirrors R/ir.R's
        // type_if_else()/ir_unify_types(), which already rejected a
        // genuinely incompatible mix -- e.g. STRING vs FLOAT64 -- at parse
        // time; this is a permissive best-effort mirror, see
        // unify_value_types()'s own doc comment).
        std::vector<cudf::data_type> value_types;
        value_types.push_back(resolve_static_type(yes_node, ctx));
        value_types.push_back(resolve_static_type(no_node, ctx));
        Rcpp::List missing_node;
        if (has_missing) {
            missing_node = args[3];
            value_types.push_back(resolve_static_type(missing_node, ctx));
        }
        cudf::data_type target = unify_value_types(value_types);
        std::string target_str = expr_type_to_str(target);

        // Build one of yes/no/missing as either a scalar (literal, built
        // directly at the target type) or a column (materialize + cast to
        // target if needed) -- picks the right one of copy_if_else()'s 4
        // scalar/column overloads (section 2.2's "dispatch on materialized
        // vs literal args").
        auto build_scalar_operand = [&](Rcpp::List node) {
            return build_scalar(target_str, node["value"], ir_lit_is_na(node));
        };
        auto build_column_operand = [&](Rcpp::List node) -> cudf::column_view {
            cudf::size_type idx = materialize(node, ctx);
            if (ctx.cols[idx].type().id() != target.id()) {
                auto casted = cudf::cast(ctx.cols[idx], target);
                idx = ctx.push(std::move(casted));
            }
            return ctx.cols[idx];
        };

        bool yes_is_lit = ir_kind(yes_node) == "lit";
        bool no_is_lit = ir_kind(no_node) == "lit";

        std::unique_ptr<cudf::scalar> yes_scalar;
        std::unique_ptr<cudf::scalar> no_scalar;
        cudf::column_view yes_col;
        cudf::column_view no_col;
        if (yes_is_lit) yes_scalar = build_scalar_operand(yes_node); else yes_col = build_column_operand(yes_node);
        if (no_is_lit) no_scalar = build_scalar_operand(no_node); else no_col = build_column_operand(no_node);

        std::unique_ptr<cudf::column> base;
        if (!yes_is_lit && !no_is_lit) {
            base = cudf::copy_if_else(yes_col, no_col, cond_col);
        } else if (!yes_is_lit && no_is_lit) {
            base = cudf::copy_if_else(yes_col, *no_scalar, cond_col);
        } else if (yes_is_lit && !no_is_lit) {
            base = cudf::copy_if_else(*yes_scalar, no_col, cond_col);
        } else {
            base = cudf::copy_if_else(*yes_scalar, *no_scalar, cond_col);
        }

        // A NULL `cond` element must produce NA (or `missing`, if supplied)
        // in the OUTPUT -- NOT silently fall through to the `no` branch the
        // way copy_if_else()'s own null-mask rule made `base` do above
        // (verified empirically: `if_else(c(TRUE,FALSE,NA), 1, 2)` is
        // `(1, 2, NA)`, not `(1, 2, 2)` -- a NA condition is genuinely
        // distinct from a FALSE one for if_else(), unlike for case_when()
        // below). `is.na(cond)` is itself always non-null/valid (IS_NULL
        // never produces a null result), so this second copy_if_else always
        // takes exactly one of its two operands per row, unconditionally
        // overwriting every NA-cond row of `base`.
        cudf::ast::column_reference cond_ref(cond_idx);
        cudf::ast::operation is_null_op(cudf::ast::ast_operator::IS_NULL, cond_ref);
        auto is_null_mask = cudf::compute_column(ctx.view(), is_null_op);

        if (has_missing) {
            bool missing_is_lit = ir_kind(missing_node) == "lit";
            if (missing_is_lit) {
                auto missing_scalar = build_scalar_operand(missing_node);
                return cudf::copy_if_else(*missing_scalar, base->view(), is_null_mask->view());
            }
            cudf::column_view missing_col = build_column_operand(missing_node);
            return cudf::copy_if_else(missing_col, base->view(), is_null_mask->view());
        }

        auto na_scalar = build_scalar(target_str, R_NilValue, true);
        return cudf::copy_if_else(*na_scalar, base->view(), is_null_mask->view());
    }

    // ---- case_when(cond1 ~ val1, ..., condN ~ valN, default): right-to-left
    // chained copy_if_else (Phase 4) ----
    if (op == "case_when") {
        int n_args = args.size();
        int n_when = (n_args - 1) / 2;

        std::vector<cudf::data_type> value_types;
        for (int i = 0; i < n_when; ++i) {
            Rcpp::List val_node = args[2 * i + 1];
            value_types.push_back(resolve_static_type(val_node, ctx));
        }
        Rcpp::List default_node = args[n_args - 1];
        value_types.push_back(resolve_static_type(default_node, ctx));
        cudf::data_type target = unify_value_types(value_types);
        std::string target_str = expr_type_to_str(target);

        auto value_as_column = [&](Rcpp::List node) -> cudf::column_view {
            if (ir_kind(node) == "lit") {
                auto s = build_scalar(target_str, node["value"], ir_lit_is_na(node));
                auto col = cudf::make_column_from_scalar(*s, ctx.num_rows());
                return ctx.cols[ctx.push(std::move(col))];
            }
            cudf::size_type idx = materialize(node, ctx);
            if (ctx.cols[idx].type().id() != target.id()) {
                auto casted = cudf::cast(ctx.cols[idx], target);
                idx = ctx.push(std::move(casted));
            }
            return ctx.cols[idx];
        };

        cudf::column_view acc = value_as_column(default_node);

        // Right-to-left chained copy_if_else (design doc section 6): a NULL
        // cond element automatically takes the accumulated "else" side per
        // copy_if_else's documented null-mask rule ("output[i] =
        // (mask.valid(i) and mask[i]) ? lhs : rhs[i]", cudf/copying.hpp) --
        // exactly dplyr's "NA condition treated as no match, fall through
        // to the next clause (or default)" semantics. Verified empirically
        // this needs NO replace_nulls(cond, FALSE) adjustment, unlike
        // if_else() above (whose NA-condition rows must become a DISTINCT
        // NA/missing value, not fall through).
        std::vector<Rcpp::List> conds, vals;
        for (int i = 0; i < n_when; ++i) {
            conds.push_back(args[2 * i]);
            vals.push_back(args[2 * i + 1]);
        }
        return fold_clauses(ctx, target, acc, conds, vals, "case_when()");
    }

    // ---- coalesce(...): left-folded replace_nulls (Phase 4) ----
    if (op == "coalesce") {
        int n = args.size();
        std::vector<cudf::data_type> value_types;
        for (int i = 0; i < n; ++i) value_types.push_back(resolve_static_type(args[i], ctx));
        cudf::data_type target = unify_value_types(value_types);
        std::string target_str = expr_type_to_str(target);

        // F55: NaN is missing in every argument (dplyr's coalesce() uses
        // vec_detect_missing()), so a FLOAT64 argument is read with NaN as null.
        // Where every argument is missing the result is therefore NA, not NaN.
        auto value_as_column = [&](Rcpp::List node) -> cudf::column_view {
            if (ir_kind(node) == "lit") {
                auto s = build_scalar(target_str, node["value"],
                                      ir_lit_is_na(node) || ir_lit_is_nan(node));
                auto col = cudf::make_column_from_scalar(*s, ctx.num_rows());
                return ctx.cols[ctx.push(std::move(col))];
            }
            cudf::size_type idx = materialize(node, ctx);
            if (ctx.cols[idx].type().id() != target.id()) {
                auto casted = cudf::cast(ctx.cols[idx], target);
                idx = ctx.push(std::move(casted));
            }
            return ctx.cols[ctx.nan_as_null(idx)];
        };

        cudf::column_view acc = value_as_column(args[0]);
        if (n == 1) {
            return std::make_unique<cudf::column>(acc);  // nothing to fold; still a fresh column
        }

        std::unique_ptr<cudf::column> result;
        for (int i = 1; i < n; ++i) {
            cudf::column_view next = value_as_column(args[i]);
            result = cudf::replace_nulls(i == 1 ? acc : result->view(), next);
        }
        return result;
    }

    // ---- na_if(x, y): x with NA wherever x == y (Phase 4) ----
    if (op == "na_if") {
        Rcpp::List x_node = args[0];
        Rcpp::List y_node = args[1];

        cudf::size_type x_idx = materialize(x_node, ctx);
        cudf::column_view x_col = ctx.cols[x_idx];
        cudf::data_type x_type = x_col.type();
        std::string x_type_str = expr_type_to_str(x_type);

        // na_if()'s output ALWAYS keeps x's own type (verified empirically:
        // na_if(1:3, 2) -- an integer x against a double literal y -- stays
        // integer); y is cast to match x for the comparison, never the
        // other way around.
        //
        // F55: na_if() compares with vec_equal(na_equal = TRUE), where NaN
        // equals NaN (and not NA), so for a floating x the IEEE EQUAL (false
        // for NaN) is OR-ed with "both are a valid NaN". na_if(x, NaN) is how
        // dplyr standardises NaN to NA.
        bool x_float = x_type.id() == cudf::type_id::FLOAT64;
        std::unique_ptr<cudf::column> mask;
        if (ir_kind(y_node) == "lit") {
            bool y_nan = false;
            if (x_float && !ir_lit_is_na(y_node) && !Rf_isNull(y_node["value"])) {
                double yv = Rcpp::as<double>(y_node["value"]);
                y_nan = std::isnan(yv) && !R_IsNA(yv);
            }
            if (y_nan) {
                mask = valid_nan(x_col);
            } else {
                auto y_scalar = build_scalar(x_type_str, y_node["value"], ir_lit_is_na(y_node));
                mask = cudf::binary_operation(x_col, *y_scalar, cudf::binary_operator::EQUAL,
                                               cudf::data_type{cudf::type_id::BOOL8});
            }
        } else {
            cudf::size_type y_idx = materialize(y_node, ctx);
            cudf::column_view y_col = ctx.cols[y_idx];
            if (y_col.type().id() != x_type.id()) {
                auto casted = cudf::cast(y_col, x_type);
                y_idx = ctx.push(std::move(casted));
                y_col = ctx.cols[y_idx];
            }
            mask = cudf::binary_operation(x_col, y_col, cudf::binary_operator::EQUAL,
                                           cudf::data_type{cudf::type_id::BOOL8});
            if (x_float) {
                auto both_nan = cudf::binary_operation(valid_nan(x_col)->view(), valid_nan(y_col)->view(),
                                                       cudf::binary_operator::LOGICAL_AND,
                                                       cudf::data_type{cudf::type_id::BOOL8});
                mask = cudf::binary_operation(mask->view(), both_nan->view(),
                                              cudf::binary_operator::NULL_LOGICAL_OR,
                                              cudf::data_type{cudf::type_id::BOOL8});
            }
        }

        // Wherever x == y (mask TRUE): NA of x's own type. A NULL mask
        // (either side null, including x already being NA) automatically
        // takes the rhs (x itself) per copy_if_else's null-mask rule --
        // exactly na_if()'s "pre-existing NA rows in x stay NA; a
        // comparison against NA is never TRUE" behavior (verified
        // empirically: na_if(c(1,NA,3), 3) is (1, NA, NA)).
        auto na_scalar = build_scalar(x_type_str, R_NilValue, true);
        return cudf::copy_if_else(*na_scalar, x_col, mask->view());
    }

    // ---- replace_when(x, cond1 ~ val1, ..., condN ~ valN): right-to-left
    // chained copy_if_else, TYPE STABLE to `x` (Phase 4 wave 2) ----
    //
    // Backs BOTH replace_when() (boolean conditions, built directly by
    // R/ir.R's ir_parse_replace_when()) and replace_values() (value-match
    // conditions desugared to `x %in% old_values_i` by
    // ir_parse_replace_values()) -- both produce the exact same
    // "replace_when" node shape: `args = [x, cond_1, val_1, ..., cond_N,
    // val_N]`, x doubling as both the initial accumulator ("default" for
    // unmatched rows) and the type target every val_i is cast to. This is
    // structurally identical to case_when()'s own handler above, with two
    // differences: (1) no unify_value_types() call -- the target type is
    // simply x's own (resolve_static_type(args[0])), never promoted; (2)
    // there's no separate "default" argument at the end of `args` -- x
    // itself (args[0]) serves as both.
    if (op == "replace_when") {
        Rcpp::List x_node = args[0];
        int n_args = args.size();
        int n_when = (n_args - 1) / 2;

        cudf::data_type target = resolve_static_type(x_node, ctx);
        std::string target_str = expr_type_to_str(target);

        auto value_as_column = [&](Rcpp::List node) -> cudf::column_view {
            if (ir_kind(node) == "lit") {
                auto s = build_scalar(target_str, node["value"], ir_lit_is_na(node));
                auto col = cudf::make_column_from_scalar(*s, ctx.num_rows());
                return ctx.cols[ctx.push(std::move(col))];
            }
            cudf::size_type idx = materialize(node, ctx);
            if (ctx.cols[idx].type().id() != target.id()) {
                auto casted = cudf::cast(ctx.cols[idx], target);
                idx = ctx.push(std::move(casted));
            }
            return ctx.cols[idx];
        };

        cudf::column_view acc = value_as_column(x_node);

        // Right-to-left chained copy_if_else, exactly case_when()'s own
        // fold: a NULL cond element automatically falls through to the
        // accumulated "else" side per copy_if_else()'s documented null-mask
        // rule -- matches both replace_when()'s own docs ("NA values in the
        // LHS conditions are treated like FALSE") and replace_values()'s
        // %in%-desugared conditions (which are themselves already never-NA,
        // see the %in% handler above).
        std::vector<Rcpp::List> conds, vals;
        for (int i = 0; i < n_when; ++i) {
            conds.push_back(args[2 * i + 1]);
            vals.push_back(args[2 * i + 2]);
        }
        return fold_clauses(ctx, target, acc, conds, vals, "replace_when()/replace_values()");
    }

    // ---- string ==/!=/</<=/>/>=: binary_operation + get_compare_op() ----
    if (ir_op_is_comparison(op)) {
        Rcpp::List lhs_node = args[0];
        Rcpp::List rhs_node = args[1];
        cudf::binary_operator bop = get_compare_op(op);
        cudf::data_type out_type{cudf::type_id::BOOL8};

        bool lhs_is_lit = ir_kind(lhs_node) == "lit";
        bool rhs_is_lit = ir_kind(rhs_node) == "lit";

        if (!lhs_is_lit && !rhs_is_lit) {
            cudf::size_type li = materialize(lhs_node, ctx);
            cudf::size_type ri = materialize(rhs_node, ctx);
            return cudf::binary_operation(ctx.cols[li], ctx.cols[ri], bop, out_type);
        }
        if (rhs_is_lit && !lhs_is_lit) {
            cudf::size_type li = materialize(lhs_node, ctx);
            bool na = ir_lit_string_is_na(rhs_node);
            std::string s = na ? std::string() : r_scalar_utf8(Rcpp::as<SEXP>(rhs_node["value"]));
            cudf::string_scalar sc(s, !na);
            return cudf::binary_operation(ctx.cols[li], sc, bop, out_type);
        }
        if (lhs_is_lit && !rhs_is_lit) {
            cudf::size_type ri = materialize(rhs_node, ctx);
            bool na = ir_lit_string_is_na(lhs_node);
            std::string s = na ? std::string() : r_scalar_utf8(Rcpp::as<SEXP>(lhs_node["value"]));
            cudf::string_scalar sc(s, !na);
            return cudf::binary_operation(sc, ctx.cols[ri], bop, out_type);
        }
        // both literal: degenerate, but still well-defined
        bool lna = ir_lit_string_is_na(lhs_node);
        bool rna = ir_lit_string_is_na(rhs_node);
        std::string ls = lna ? std::string() : r_scalar_utf8(Rcpp::as<SEXP>(lhs_node["value"]));
        std::string rs = rna ? std::string() : r_scalar_utf8(Rcpp::as<SEXP>(rhs_node["value"]));
        cudf::string_scalar lsc(ls, !lna);
        cudf::string_scalar rsc(rs, !rna);
        // No scalar-scalar binary_operation overload; broadcast lhs to a
        // 1-row column-esque comparison via make_column_from_scalar is
        // overkill for a constant fold that should never reach C++ (R
        // constant-folds subtrees with no column reference, section 1.2).
        Rcpp::stop("Both operands of a string comparison were literals; this should have been constant-folded on the R side.");
    }

    Rcpp::stop("No handler implemented for op: %s", op.c_str());
}

// -----------------------------------------------------------------------------
// materialize(): returns an index into ctx.cols for `node`.
//   - col:  the column's own index (no computation, no new entry)
//   - lit:  broadcast to a full-size column (make_column_from_scalar) -- the
//           rare case of a literal needing to stand alone as a column, e.g.
//           round()'s value argument being itself a bare literal
//   - call: op_dispatches_to_ast() -> one build_ast() + one compute_column()
//           call (build_ast() internally materializes any non-expressible
//           descendants and references them by column_reference, so this
//           branch is taken whenever the *node's own* op is AST-native, even
//           if some descendant isn't -- see op_dispatches_to_ast()'s comment
//           for why this differs from ast_expressible()); otherwise ->
//           apply_handler(). Either way, pushed as a new ctx column so later
//           references see it as a proper materialized column.
// -----------------------------------------------------------------------------

inline cudf::size_type materialize(Rcpp::List node, eval_ctx& ctx) {
    std::string kind = ir_kind(node);

    if (kind == "col") {
        return Rcpp::as<cudf::size_type>(node["index"]);
    }

    if (kind == "lit") {
        bool na = ir_lit_is_na(node);
        SEXP type_sexp = node["type"];
        std::string type_str = Rf_isNull(type_sexp) ? "FLOAT64" : Rcpp::as<std::string>(type_sexp);
        auto s = build_scalar(type_str, node["value"], na);
        auto col = cudf::make_column_from_scalar(*s, ctx.num_rows());
        return ctx.push(std::move(col));
    }

    // kind == "call"
    // #17: a subtree the R side marked as repeated is evaluated once.
    const int cse = ir_cse_id(node, ctx);
    if (cse >= 0) {
        auto hit = ctx.cse_slots.find(cse);
        if (hit != ctx.cse_slots.end()) {
            ++cse_reuse_counter();
            return hit->second;
        }
    }
    cudf::size_type out = materialize_call(node, ctx);
    if (cse >= 0) ctx.cse_slots[cse] = out;
    return out;
}

inline cudf::size_type materialize_call(Rcpp::List node, eval_ctx& ctx) {
    // A call evaluated inside build_ast() numbers its own AST's columns, and
    // nothing but an AST built right here may see an outer one's numbering.
    struct refs_guard {
        eval_ctx& c;
        eval_ctx::ast_cols* saved;
        explicit refs_guard(eval_ctx& c_) : c(c_), saved(c_.ast_refs) { c.ast_refs = nullptr; }
        ~refs_guard() { c.ast_refs = saved; }
    } guard(ctx);
    std::string op = Rcpp::as<std::string>(node["op"]);
    if (op_dispatches_to_ast(op, node, ctx)) {
        cudf::ast::tree tree;
        std::vector<std::unique_ptr<cudf::scalar>> scalars;
        eval_ctx::ast_cols refs;
        ctx.ast_refs = &refs;  // (the guard above puts the outer one back)
        cudf::ast::expression const* root_ptr = &build_ast(node, tree, scalars, ctx, "");
        ctx.ast_refs = nullptr;
        auto result = cudf::compute_column(ctx.ast_refs_view(refs), *root_ptr);

        // xor() lowers to NOT_EQUAL on its two BOOL8 operands (ir_parse_xor()
        // guarantees them): for booleans `a != b` is `xor(a, b)`, a null operand
        // makes the result null in both, and the output is BOOL8. It used to
        // lower to BITWISE_XOR, whose AST output type was INT32 for two BOOL8
        // operands (C++ integer-promotes bool before `^`), so the result was cast
        // back to BOOL8; libcudf 26.x rejects BITWISE_XOR on BOOL8 operands
        // altogether ("Invalid binary operation").
        return ctx.push(std::move(result));
    }

    // F61 x #17: a checked +, -, * chain the proof covers files its interval
    // under its slot, so a chain that reads the slot (a shared `a + b`) takes
    // its bounds from the proof, with no cudf::minmax() and host read of its
    // own. A tagged one leaves what its shared uses read (cse_push_checked()).
    if (checked_int_kind(op, node, ctx) == 1) {
        const int cse = ir_cse_id(node, ctx);
        if (cse >= 0 && !checked_has_null_literal(node)) {
            checked_tree ct;
            checked_vr top = fuse_checked(node, ct, ctx, /*is_root=*/true);
            return cse_push_checked(cse, ct, top, 0, ct.proven, ctx);
        }
        std::optional<eval_ctx::col_range> range;
        cudf::size_type out = ctx.push(apply_checked_int_add(node, ctx, &range));
        if (range) ctx.range_cache[out] = *range;
        return out;
    }

    auto result = apply_handler(node, ctx);
    return ctx.push(std::move(result));
}

// -----------------------------------------------------------------------------
// materialize_top_level(): used only for a mutate/compute-column's top-level
// expression, where -- unlike materialize()'s generic "a bare col reference
// needs no new column" shortcut -- the result MUST always land at a fresh
// ctx index, even for a straight column copy (`mutate(y = x)`). This keeps
// gpu_mutate_expr()'s sequential index bookkeeping (section 2.2: "R side
// mirrors this with a running name -> index map") in lockstep with the
// running schema the R side binds each expression's `col` indices against:
// expression i's output always occupies ctx index `n_input + i`, matching
// what ops_mutate_batch.cpp's "copy" case did by deep-copying rather than
// aliasing (ops_mutate_batch.cpp:72-79).
// -----------------------------------------------------------------------------

inline cudf::size_type materialize_top_level(Rcpp::List node, eval_ctx& ctx,
                                             bool alias_ok = false) {
    if (ir_kind(node) == "col") {
        int idx = Rcpp::as<int>(node["index"]);
        // gpu_mutate_expr() shares the source column instead (F57).
        if (alias_ok) return ctx.push_alias(idx);
        auto copy = std::make_unique<cudf::column>(ctx.cols[idx]);
        return ctx.push(std::move(copy));
    }
    return materialize(node, ctx);
}

} // namespace cuplyr

#endif // CUPLYR_EXPR_EVAL_HPP
