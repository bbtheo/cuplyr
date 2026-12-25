// expr_eval.hpp
//
// The expression evaluator: the IR built by R/ir.R (nested Rcpp::List nodes of kind
// "col", "lit" or "call") -> cudf::compute_column() for the ops libcudf's AST has,
// cuDF calls (apply_handler()) for the rest.
//
// A `col` node carries only its name and index, so whatever needs its type reads
// `ctx.cols[index].type()`. A literal without a type of its own (a bare NA, the
// constant behind a unary minus) is typed by resolve_static_type(), which infers
// types as ir_infer_type() does in R, without calling back into it. It is exact for
// columns, literals and most ops, and approximate for nested arithmetic; the output
// type R declares stays the authority (gpu_mutate_expr() casts to it).
#ifndef CUPLYR_EXPR_EVAL_HPP
#define CUPLYR_EXPR_EVAL_HPP

#include <unordered_map>
#include <variant>  // libcudf 26.10's cudf/ast/expressions.hpp uses std::variant without including it
#include "ast_builder.hpp"
#include "column_utils.hpp"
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
#include <utility>
#include <vector>

namespace cuplyr {

// GPU type string <-> cudf::data_type
constexpr std::pair<const char*, cudf::type_id> kExprTypes[] = {
    {"FLOAT64", cudf::type_id::FLOAT64},
    {"FLOAT32", cudf::type_id::FLOAT32},
    {"INT64", cudf::type_id::INT64},
    {"INT32", cudf::type_id::INT32},
    {"INT16", cudf::type_id::INT16},
    {"INT8", cudf::type_id::INT8},
    {"BOOL8", cudf::type_id::BOOL8},
    {"STRING", cudf::type_id::STRING},
    // A literal is only ever TIMESTAMP_DAYS (Date) or TIMESTAMP_MICROSECONDS (POSIXct), but
    // it takes the type of the column beside it, which can be any of the five.
    {"TIMESTAMP_DAYS", cudf::type_id::TIMESTAMP_DAYS},
    {"TIMESTAMP_SECONDS", cudf::type_id::TIMESTAMP_SECONDS},
    {"TIMESTAMP_MILLISECONDS", cudf::type_id::TIMESTAMP_MILLISECONDS},
    {"TIMESTAMP_MICROSECONDS", cudf::type_id::TIMESTAMP_MICROSECONDS},
    {"TIMESTAMP_NANOSECONDS", cudf::type_id::TIMESTAMP_NANOSECONDS},
};

inline cudf::data_type expr_type_from_str(const std::string& type_str) {
    for (auto const& [name, id] : kExprTypes) {
        if (type_str == name) return cudf::data_type{id};
    }
    Rcpp::stop("Unsupported GPU type string: %s", type_str.c_str());
}

inline std::string expr_type_to_str(cudf::data_type type) {
    for (auto const& [name, id] : kExprTypes) {
        if (type.id() == id) return name;
    }
    return "FLOAT64";
}

// The working table of one evaluation. `cols` starts as the input table's column
// views; every intermediate result is appended by push(), which keeps `owned` (the
// storage) and `cols` (views into it, indexed by column_reference) in step. Nothing
// is reordered or removed, so an index stays valid for the life of the ctx. A slot
// whose data another slot owns (push_view(), push_alias(), nan_as_null()) has a
// nullptr in `owned`; a top-level result must be an owned column, which the entry
// points in ops_expr.cpp check.
struct eval_ctx {
    std::vector<cudf::column_view> cols;
    std::vector<std::unique_ptr<cudf::column>> owned;
    // A checked integer +, -, * left R's integer range (the value became NA): R
    // warns.
    bool int_overflow = false;
    // as.POSIXct() of a Date beyond the int64-microsecond range (the value became
    // NA): R warns.
    bool ts_out_of_range = false;
    // What the rowwise aggregates (rw_agg_*) report to R, one bit each: 1 an integer
    // sum left R's integer range; 2 an integer min()/max() (na.rm = TRUE) had an
    // all-NA row (R's +-Inf is a double); 4 / 8 a double min() / max() had one, or
    // ran on zero rows (+-Inf with R's warning); 16 / 32 an integer min() / max() ran
    // on zero rows (dplyr evaluates it once on the empty group: +-Inf, a double,
    // with R's warning).
    int rw_flags = 0;
    // nan_as_null()'s cache: ctx index -> index of its NaN-as-null view.
    std::map<cudf::size_type, cudf::size_type> nan_null_cache;
    // The null masks of those views, by the view's ctx index (the data is shared).
    std::map<cudf::size_type, std::unique_ptr<rmm::device_buffer>> nan_masks;
    // While set, build_ast() reads every FLOAT64 column through nan_as_null()
    // (see nan_only_from_leaves()).
    bool nan_leaves = false;

    // [min, max] of the valid values of an INT32 column, by ctx index ([0, 0] when it
    // has none): the proof that a checked integer chain cannot overflow. A chain the
    // proof covers files its interval under its own slot, so a chain that reads the
    // slot runs no cudf::minmax().
    struct col_range {
        int64_t lo;
        int64_t hi;
    };
    std::map<cudf::size_type, col_range> range_cache;

    // Common subexpressions: the id of a repeated call node (its `cse` field, see
    // expr_cse.hpp) -> the slot that holds its value. An entry dies with its slot
    // (release_from()). The memo holds for one set of rows: a context over other rows
    // must not share it.
    std::map<int, cudf::size_type> cse_slots;
    // Whether the marking pass tagged anything (if not, no node is searched for a tag).
    bool cse_on = false;
    // The tagged trees, kept alive by the entry point (a list of trees, or one tree
    // when `cse_single`), and for gpu_mutate_expr() the type of every index they bind
    // (the input columns, then each dot's declared output type). Read once, by
    // cse_materialized_anyway().
    SEXP cse_roots = R_NilValue;
    bool cse_single = false;
    std::vector<cudf::data_type> cse_types;
    bool cse_scanned = false;
    // The tagged checked subtrees some use evaluates as its own chain (see
    // cse_materialized_anyway()).
    std::set<int> cse_materialized;
    // Slots of tagged checked chains the overflow proof did not cover. A shared use of
    // one takes the exact path, as it would with the subtree fused, instead of a
    // cudf::minmax() (a `col` that names the slot, in a later dot, still gets one).
    std::set<cudf::size_type> cse_unbounded;
    // A tagged checked chain that left the int range in some row: its wrapped values
    // (the result's data without its null mask) and its range tests (BOOL8). A chain
    // that shares it reads these and ANDs the tests into its own (push_checked()).
    struct cse_wrapped_cols {
        cudf::size_type value;
        cudf::size_type ok;
    };
    std::map<int, cse_wrapped_cols> cse_wrapped;
    // While set, resolve_static_type() reads a `col` node's type from here
    // (indices of IR that remap_virtual_col_indices() has not rewritten).
    const std::vector<cudf::data_type>* static_types = nullptr;

    // Slots that alias another one (a bare column copy in gpu_mutate_expr()): ctx index
    // -> aliased index. The result shares that column instead of copying it.
    std::map<cudf::size_type, cudf::size_type> alias_of;

    cudf::table_view view() const { return cudf::table_view(cols); }

    cudf::size_type num_rows() const { return cols.empty() ? 0 : cols[0].size(); }

    // The columns the AST under construction reads, numbered by first use. libcudf
    // prepares every column of the table an AST runs on (a device view each), so a
    // tree over all of `cols` costs O(columns) and a mutate() of k dots is quadratic.
    // While `ast_refs` is set, build_ast() records its column references here
    // (ast_col_ref()) and the tree runs on just those columns (ast_refs_view()).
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

    // A fresh ctx index whose view is column `idx` itself (no copy).
    cudf::size_type push_alias(cudf::size_type idx) {
        cudf::size_type out = push_view(cols[idx]);
        alias_of[out] = idx;
        return out;
    }

    // Frees the storage of every column pushed at or after `mark` (an earlier
    // cols.size()), for a handler that must not keep each iteration's scratch. Indices
    // don't shift: a freed slot is re-pointed at input column 0, so view() stays a
    // table of equal height. Nothing may use a released index afterwards.
    void release_from(size_t mark) {
        size_t base = cols.size() - owned.size();  // push() keeps these in lockstep
        if (base == 0) return;
        for (size_t k = std::max(mark, base); k < cols.size(); ++k) {
            owned[k - base].reset();
            cols[k] = cols[0];
        }
        auto freed = [mark](cudf::size_type i) { return static_cast<size_t>(i) >= mark; };
        std::erase_if(nan_null_cache, [&](auto const& e) { return freed(e.second); });
        std::erase_if(nan_masks, [&](auto const& e) { return freed(e.first); });
        std::erase_if(range_cache, [&](auto const& e) { return freed(e.first); });
        std::erase_if(cse_slots, [&](auto const& e) { return freed(e.second); });
        std::erase_if(cse_unbounded, freed);
        std::erase_if(cse_wrapped, [&](auto const& e) {
            return freed(std::min(e.second.value, e.second.ok));
        });
    }

    // The index of column `idx` read with NaN as null: `idx` itself when it isn't
    // FLOAT64 or holds no NaN. Cached, so `x > 1 & x < 5` scans x once. The new slot is
    // a view of the same data with its mask in `nan_masks`; only a sliced column
    // (offset != 0) is copied.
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
                    out = push_view(v);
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

// Sets ctx.nan_leaves for one build_ast() call and restores it on every exit.
struct nan_leaves_scope {
    eval_ctx& ctx;
    bool saved;
    explicit nan_leaves_scope(eval_ctx& c) : ctx(c), saved(c.nan_leaves) { ctx.nan_leaves = true; }
    ~nan_leaves_scope() { ctx.nan_leaves = saved; }
    nan_leaves_scope(const nan_leaves_scope&) = delete;
    nan_leaves_scope& operator=(const nan_leaves_scope&) = delete;
};

// TRUE where a floating column holds a valid NaN (BOOL8, no nulls). cudf::is_nan()
// reads the data only, and the data under a null is R's NA_real_ payload, a NaN.
inline std::unique_ptr<cudf::column> valid_nan(cudf::column_view col) {
    auto nan = cudf::is_nan(col);
    auto valid = cudf::is_valid(col);
    return cudf::binary_operation(nan->view(), valid->view(),
                                  cudf::binary_operator::LOGICAL_AND,
                                  cudf::data_type{cudf::type_id::BOOL8});
}

// Fields of an IR node (R/ir.R)

inline std::string ir_kind(Rcpp::List node) {
    return Rcpp::as<std::string>(node["kind"]);
}

inline bool ir_lit_is_na(Rcpp::List node) {
    SEXP na_sexp = node["na"];
    return !Rf_isNull(na_sexp) && Rcpp::as<bool>(na_sexp);
}

// A double literal that is NaN but not NA_real_: null to whatever tests for missing
// values, a value everywhere else.
inline bool ir_lit_is_nan(Rcpp::List node) {
    if (ir_lit_is_na(node)) return false;
    SEXP v = node["value"];
    if (TYPEOF(v) != REALSXP || Rf_xlength(v) != 1) return false;
    // an integer64 holds int64 bits, many of which are NaN doubles
    if (Rf_inherits(v, "integer64")) return false;
    double d = REAL(v)[0];
    return std::isnan(d) && !R_IsNA(d);
}

// A STRING literal whose value is NA_character_: R's folds (lag() of a scalar) make
// them with the IR `na` flag still FALSE, and Rcpp::as<std::string>(NA_STRING) is "NA".
inline bool sexp_is_na_string(SEXP v) {
    return TYPEOF(v) == STRSXP && Rf_xlength(v) == 1 && STRING_ELT(v, 0) == NA_STRING;
}

// The literal `node` as an NA of its type.
inline Rcpp::List ir_as_na(Rcpp::List node) {
    Rcpp::List out = Rcpp::clone(node);
    out["na"] = true;
    return out;
}

// A literal NA without a type of its own (a bare `NA`).
inline bool ir_is_bare_na(Rcpp::List node) {
    return ir_kind(node) == "lit" && Rf_isNull(node["type"]) && ir_lit_is_na(node);
}

// The ops libcudf's AST has. Any other op needs a case in apply_handler().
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
        {"xor", cudf::ast::ast_operator::NOT_EQUAL},  // (libcudf has no BITWISE_XOR of BOOL8)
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

inline bool ir_op_is_comparison(const std::string& op) {
    static const std::set<std::string> cmp = {"==", "!=", "<", "<=", ">", ">="};
    return cmp.count(op) > 0;
}

// Defined below.
inline cudf::data_type resolve_static_type(Rcpp::List node, const eval_ctx& ctx);
// 0 = ordinary node, 1 = integer +, -, * (overflow checked), 2 = integer %/% or %% (a
// zero divisor gives NA), 3 = double %/% or %%.
inline int checked_int_kind(const std::string& op, Rcpp::List node, const eval_ctx& ctx);

// Does materialize() build an AST for this call node, or call apply_handler()? Not the
// question ast_expressible() answers (does the WHOLE subtree fit one kernel):
// `(x %in% c(1, 2)) & (y > 0)` has an AST op, and build_ast() materializes its %in%
// operand itself. The exceptions are the checked arithmetic ops and a comparison with a
// STRING operand, which have handlers.
inline bool op_dispatches_to_ast(const std::string& op, Rcpp::List node, const eval_ctx& ctx) {
    cudf::ast::ast_operator dummy;
    if (!ast_op_from_name(op, dummy)) return false;
    if (checked_int_kind(op, node, ctx) != 0) return false;

    // a comparison with a STRING operand has a handler
    if (ir_op_is_comparison(op)) {
        Rcpp::List args = node["args"];
        for (int i = 0; i < args.size(); ++i) {
            if (resolve_static_type(args[i], ctx).id() == cudf::type_id::STRING) return false;
        }
    }
    return true;
}

// The widening casts the AST offers.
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

// Mutual recursion

inline bool ast_expressible(Rcpp::List node, const eval_ctx& ctx);
inline AstBuilder::Expr const& build_ast(Rcpp::List node, AstBuilder& b, eval_ctx& ctx,
                                         const std::string& type_hint = "");
inline cudf::size_type materialize(Rcpp::List node, eval_ctx& ctx);

// The promotion ladder: BOOL8 < INT32 < INT64 < FLOAT64.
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

// The common type of the value arguments of if_else() / case_when() / coalesce():
// copy_if_else() and replace_nulls() need operands of exactly one type. R's
// ir_unify_types() has rejected the incompatible mixes already, so this never errors (a
// mix with a STRING gives STRING).
inline cudf::data_type unify_value_types(const std::vector<cudf::data_type>& types) {
    // one type throughout (a timestamp column, say): the ladder only knows numbers
    auto is_first = [&](cudf::data_type t) { return t == types[0]; };
    if (!types.empty() && std::all_of(types.begin(), types.end(), is_first)) return types[0];

    int best = 0;
    for (const auto& t : types) {
        if (t.id() == cudf::type_id::STRING) return t;
        best = std::max(best, promotion_rank(t.id()));
    }
    return cudf::data_type{type_by_promotion_rank(best)};
}

// Static type inference, mirroring R/ir.R's registry `type` functions (see the top of
// this file).

// "floor_date_<unit>", "ceiling_date_<unit>", "round_date_<unit>" (R/ir.R's ir_round_ops)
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

    // The ops of one result type. An op missing here (or below) reads as FLOAT64, and
    // build_ast() would cast a sibling operand wrongly or not at all (cudf: "non-matching
    // operand types").
    static const std::unordered_map<std::string, cudf::type_id> fixed_types = [] {
        std::unordered_map<std::string, cudf::type_id> out;
        for (const char* name : {"==", "!=", "<", "<=", ">", ">=", "&", "|", "!", "xor", "is.na",
                                 "is.nan", "%in%", "between", "grepl", "starts_with", "ends_with"}) {
            out[name] = cudf::type_id::BOOL8;
        }
        for (const char* name : {"toupper", "tolower", "substr", "trimws", "sub", "gsub",
                                 "paste_cols", "factor_labels"}) {
            out[name] = cudf::type_id::STRING;
        }
        for (const char* name : {"nchar", "year", "month", "day", "hour", "minute", "second",
                                 "quarter", "yday", "wday", "cast_int32", "rw_agg_i32"}) {
            out[name] = cudf::type_id::INT32;
        }
        for (const char* name : {"date_add_days", "date_sub_days", "as_date"}) {
            out[name] = cudf::type_id::TIMESTAMP_DAYS;
        }
        out["as_posixct"] = cudf::type_id::TIMESTAMP_MICROSECONDS;
        return out;
    }();
    auto fixed = fixed_types.find(op);
    if (fixed != fixed_types.end()) return cudf::data_type{fixed->second};

    const bool unary_minus = op == "-" && args.size() == 1;
    if (op == "+" || (op == "-" && !unary_minus) || op == "*" || op == "%%" || op == "%/%") {
        // Used only to type an intermediate literal. A bare NA adopts its sibling's
        // type, so it doesn't count; logical operands give an integer, as in R.
        int best = -1;
        for (int i = 0; i < args.size(); ++i) {
            Rcpp::List a = args[i];
            if (ir_is_bare_na(a)) continue;
            best = std::max(best, promotion_rank(resolve_static_type(a, ctx).id()));
        }
        if (best < 0) return cudf::data_type{cudf::type_id::FLOAT64};
        return cudf::data_type{type_by_promotion_rank(std::max(best, 1))};
    }

    // the common type of the value arguments (never of a condition)
    if (op == "if_else" || op == "case_when" || op == "coalesce") {
        const int n = args.size();
        std::vector<cudf::data_type> value_types;
        for (int i = 0; i < n; ++i) {
            const bool is_condition = op == "if_else" ? i == 0
                                    : op == "case_when" && i % 2 == 0 && i < n - 1;
            if (!is_condition) value_types.push_back(resolve_static_type(args[i], ctx));
        }
        return unify_value_types(value_types);
    }

    // the ops that keep the type of their first argument
    static const std::set<std::string> first_arg_ops = {
        "abs", "na_if", "replace_when", "ts_add_us", "ts_sub_us"
    };
    if (unary_minus || first_arg_ops.count(op) || is_round_date_op(op)) {
        return resolve_static_type(args[0], ctx);
    }

    // recode_lookup(x, keys, values, default, missing) has the values' type
    if (op == "recode_lookup") return resolve_static_type(args[2], ctx);

    // `/`, `^`, sqrt(), round(), second_dbl(), ...: a double whatever the operands are
    return cudf::data_type{cudf::type_id::FLOAT64};
}

// Integer semantics. R's integer +, -, * give NA with a warning beyond
// +-.Machine$integer.max, and %/% and %% by 0L give NA, where INT32 arithmetic on the GPU
// wraps or returns garbage. So a binary node of those ops over INT32/BOOL8 operands is
// not an AST op: its own kernel checks it, and its ancestors still fuse into one AST
// that reads the result like a column. Unary minus and abs() can't overflow.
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
        if (ir_is_bare_na(a)) continue;
        any_operand = true;
        cudf::type_id id = resolve_static_type(a, ctx).id();
        if (id == cudf::type_id::FLOAT64 && kind == 2) has_f64 = true;
        else if (id != cudf::type_id::INT32 && id != cudf::type_id::BOOL8) return 0;
    }
    // a double %% / %/% follows R's myfmod() / myfloor() (apply_double_mod())
    if (has_f64) return 3;
    return any_operand ? kind : 0;
}

// A FLOAT64 scalar that really holds `v` on the device. cudf's numeric_scalar memsets a
// value that is == 0, so it stores -0 as +0, and so would every literal, fill column and
// copy_if_else operand taken from it. A -0 is built from a placeholder and its bits
// copied in.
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

// The POSIXct literal `value_sexp` (seconds) as a scalar of timestamp type T, which has
// `per_second` ticks to the second; null where it is not finite or beyond int64.
template <typename T>
inline std::unique_ptr<cudf::scalar> build_posixct_scalar(SEXP value_sexp, bool is_na,
                                                          double per_second) {
    int64_t v = 0;
    if (!is_na) {
        double ticks = Rcpp::as<double>(value_sexp) * per_second;
        if (ticks >= -9223372036854775808.0 && ticks < 9223372036854775808.0) {
            v = static_cast<int64_t>(std::llround(ticks));
        } else {
            is_na = true;
        }
    }
    return std::make_unique<cudf::timestamp_scalar<T>>(typename T::duration{v}, !is_na);
}

// The R value `value_sexp` as a scalar of type `type_str`; null for `force_na` or an NA.
inline std::unique_ptr<cudf::scalar> build_scalar(const std::string& type_str,
                                                   SEXP value_sexp,
                                                   bool force_na) {
    cudf::data_type dtype = expr_type_from_str(type_str);
    bool is_na = force_na || Rf_isNull(value_sexp);

    // an integer64 holds int64 bits, which only an INT64 target reads
    if (!is_na && dtype.id() != cudf::type_id::INT64 && TYPEOF(value_sexp) == REALSXP &&
        Rf_inherits(value_sexp, "integer64")) {
        Rcpp::stop("internal error: an integer64 value cannot be built as a %s scalar", type_str);
    }

    switch (dtype.id()) {
        case cudf::type_id::FLOAT64: {
            // only NA_real_ is null; a NaN literal is a value, as on upload
            double v = is_na ? NA_REAL : Rcpp::as<double>(value_sexp);
            is_na = R_IsNA(v);
            return make_f64_scalar(is_na ? 0.0 : v, !is_na);
        }
        case cudf::type_id::INT32: {
            int v = is_na ? NA_INTEGER : Rcpp::as<int>(value_sexp);
            is_na = v == NA_INTEGER;
            return std::make_unique<cudf::numeric_scalar<int32_t>>(is_na ? 0 : v, !is_na);
        }
        case cudf::type_id::INT64: {
            int64_t v = 0;
            if (!is_na && TYPEOF(value_sexp) == REALSXP && Rf_inherits(value_sexp, "integer64")) {
                // a bit64::integer64 literal holds the int64 bits; INT64_MIN is its NA
                if (Rf_xlength(value_sexp) < 1) {
                    is_na = true;
                } else {
                    v = *reinterpret_cast<const int64_t*>(REAL(value_sexp));
                    is_na = v == std::numeric_limits<int64_t>::min();
                }
            } else if (!is_na) {
                double rv = Rcpp::as<double>(value_sexp);
                is_na = std::isnan(rv);
                if (!is_na) v = static_cast<int64_t>(rv);
            }
            return std::make_unique<cudf::numeric_scalar<int64_t>>(v, !is_na);
        }
        case cudf::type_id::BOOL8: {
            int v = is_na ? NA_LOGICAL : Rcpp::as<int>(value_sexp);
            is_na = v == NA_LOGICAL;
            return std::make_unique<cudf::numeric_scalar<bool>>(!is_na && v != 0, !is_na);
        }
        case cudf::type_id::STRING: {
            is_na = is_na || sexp_is_na_string(value_sexp);
            return std::make_unique<cudf::string_scalar>(
                is_na ? std::string() : r_scalar_utf8(value_sexp), !is_na);
        }
        // A Date literal holds whole days, a POSIXct one seconds, scaled to the target's
        // unit as posixct_to_gpu() does.
        case cudf::type_id::TIMESTAMP_DAYS: {
            int32_t v = 0;
            if (!is_na) {
                double rv = Rcpp::as<double>(value_sexp);
                // non-finite or beyond int32 days: null, not an undefined cast
                if (rv >= -2147483648.0 && rv < 2147483648.0) {
                    v = static_cast<int32_t>(rv);
                } else {
                    is_na = true;
                }
            }
            return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_D>>(
                cudf::duration_D{v}, !is_na);
        }
        case cudf::type_id::TIMESTAMP_SECONDS:
            return build_posixct_scalar<cudf::timestamp_s>(value_sexp, is_na, 1.0);
        case cudf::type_id::TIMESTAMP_MILLISECONDS:
            return build_posixct_scalar<cudf::timestamp_ms>(value_sexp, is_na, 1e3);
        case cudf::type_id::TIMESTAMP_MICROSECONDS:
            return build_posixct_scalar<cudf::timestamp_us>(value_sexp, is_na, 1e6);
        case cudf::type_id::TIMESTAMP_NANOSECONDS:
            return build_posixct_scalar<cudf::timestamp_ns>(value_sexp, is_na, 1e9);
        default:
            Rcpp::stop("Unsupported literal type: %s", type_str.c_str());
    }
}

// The literal node `node` as a scalar of type `type_str`.
inline std::unique_ptr<cudf::scalar> literal_scalar(Rcpp::List node, const std::string& type_str) {
    return build_scalar(type_str, node["value"], ir_lit_is_na(node));
}

// `s`, whose class is S, as a literal of the AST in `b`.
template <typename S>
inline AstBuilder::Expr const& add_literal(AstBuilder& b, std::unique_ptr<cudf::scalar> s) {
    return b.literal(std::unique_ptr<S>(static_cast<S*>(s.release())));
}

// build_scalar() as a literal of the AST in `b`.
inline AstBuilder::Expr const& make_literal(const std::string& type_str, SEXP value_sexp,
                                            bool force_na, AstBuilder& b) {
    auto s = build_scalar(type_str, value_sexp, force_na);
    switch (s->type().id()) {
        case cudf::type_id::FLOAT64:
            return add_literal<cudf::numeric_scalar<double>>(b, std::move(s));
        case cudf::type_id::INT32:
            return add_literal<cudf::numeric_scalar<int32_t>>(b, std::move(s));
        case cudf::type_id::INT64:
            return add_literal<cudf::numeric_scalar<int64_t>>(b, std::move(s));
        case cudf::type_id::BOOL8:
            return add_literal<cudf::numeric_scalar<bool>>(b, std::move(s));
        case cudf::type_id::STRING:
            return add_literal<cudf::string_scalar>(b, std::move(s));
        case cudf::type_id::TIMESTAMP_DAYS:
            return add_literal<cudf::timestamp_scalar<cudf::timestamp_D>>(b, std::move(s));
        case cudf::type_id::TIMESTAMP_SECONDS:
            return add_literal<cudf::timestamp_scalar<cudf::timestamp_s>>(b, std::move(s));
        case cudf::type_id::TIMESTAMP_MILLISECONDS:
            return add_literal<cudf::timestamp_scalar<cudf::timestamp_ms>>(b, std::move(s));
        case cudf::type_id::TIMESTAMP_MICROSECONDS:
            return add_literal<cudf::timestamp_scalar<cudf::timestamp_us>>(b, std::move(s));
        case cudf::type_id::TIMESTAMP_NANOSECONDS:
            return add_literal<cudf::timestamp_scalar<cudf::timestamp_ns>>(b, std::move(s));
        default:
            Rcpp::stop("Unsupported literal scalar type");
    }
}

// Does `node` fit, whole, in one compute_column() kernel?
inline bool ast_expressible(Rcpp::List node, const eval_ctx& ctx) {
    // (a column, or a literal; a bare NA gets its type at build time)
    if (ir_kind(node) != "call") return resolve_static_type(node, ctx).id() != cudf::type_id::STRING;

    // kind == "call"
    std::string op = Rcpp::as<std::string>(node["op"]);
    cudf::ast::ast_operator dummy;
    if (!ast_op_from_name(op, dummy)) return false;
    // its own kernel, which build_ast() reads like a column
    if (checked_int_kind(op, node, ctx) != 0) return true;

    Rcpp::List args = node["args"];
    for (int i = 0; i < args.size(); ++i) {
        if (!ast_expressible(args[i], ctx)) return false;
    }
    return true;
}

// Can the FLOAT64 expression `node` only be NaN where a column it reads is NaN? Then
// is.na() or a comparison can read the columns through nan_as_null() and keep the
// expression inline, instead of materializing it to look for NaN. True for a column, for
// abs/floor/ceil/exp/unary minus of such an expression, and for +, -, * of one with a
// finite literal (not zero for *). False where non-NaN inputs can make a NaN: x / y,
// x ^ y, x %% y, sqrt/log/sin/cos/tan, and +, -, * of two expressions (Inf - Inf,
// 0 * Inf).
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
inline AstBuilder::Expr const& ast_col_ref(AstBuilder& b, eval_ctx& ctx, cudf::size_type idx) {
    if (ctx.ast_refs) {
        auto it = ctx.ast_refs->pos.find(idx);
        if (it == ctx.ast_refs->pos.end()) {
            it = ctx.ast_refs->pos.emplace(idx, static_cast<int>(ctx.ast_refs->used.size())).first;
            ctx.ast_refs->used.push_back(idx);
        }
        return b.col(it->second);
    }
    return b.col(idx);
}

// Builds `node` into `b`; a descendant the AST can't express is materialize()'d and
// read as a column. `type_hint` (a GPU type, or "") is the type a literal takes.
inline AstBuilder::Expr const& build_ast(Rcpp::List node, AstBuilder& b, eval_ctx& ctx,
                                         const std::string& type_hint) {
    using aop = AstBuilder::Op;
    std::string kind = ir_kind(node);

    if (kind == "col") {
        int idx = Rcpp::as<int>(node["index"]);
        if (ctx.nan_leaves) idx = ctx.nan_as_null(idx);
        return ast_col_ref(b, ctx, idx);
    }

    if (kind == "lit") {
        // a bare NA takes its sibling's type, a mismatched literal the type it is matched
        // to (see the operand types below); an isolated bare NA is a FLOAT64
        std::string type_str = "FLOAT64";
        if (!type_hint.empty()) type_str = type_hint;
        else if (!Rf_isNull(node["type"])) type_str = Rcpp::as<std::string>(node["type"]);
        return make_literal(type_str, node["value"], ir_lit_is_na(node), b);
    }

    // kind == "call"
    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];

    // an op with a kernel of its own is read as a column
    aop ast_op;
    if (!ast_op_from_name(op, ast_op) || checked_int_kind(op, node, ctx) != 0) {
        return ast_col_ref(b, ctx, materialize(node, ctx));
    }

    // Operand types. libcudf's AST needs a binary operation's operands to have exactly
    // the same type (an INT32 column / a FLOAT64 literal throws), though it does promote
    // the output (INT32 / INT32 is FLOAT64). So where the two types differ, the narrower
    // operand is brought to the wider type (promotion_rank()): a literal is rebuilt at
    // that type, anything else is wrapped in an AST cast, or materialized and cast with
    // cudf::cast() where the AST has no such cast (BOOL8 to INT32).
    std::vector<cudf::data_type> resolved(args.size());
    std::vector<bool> is_bare_na(args.size());
    std::optional<cudf::data_type> typed;  // of the first operand that has a type
    for (int i = 0; i < args.size(); ++i) {
        is_bare_na[i] = ir_is_bare_na(args[i]);
        if (is_bare_na[i]) continue;
        resolved[i] = resolve_static_type(args[i], ctx);
        if (!typed) typed = resolved[i];
    }
    for (int i = 0; i < args.size(); ++i) {
        if (is_bare_na[i]) resolved[i] = typed.value_or(cudf::data_type{cudf::type_id::FLOAT64});
    }

    cudf::data_type target = resolved[0];
    if (args.size() == 2 && promotion_rank(resolved[1].id()) > promotion_rank(resolved[0].id())) {
        target = resolved[1];
    }

    // libcudf's floating-point AST functors accept only a floating-point operand, and its
    // POW on integers is an integer power, which truncates a negative exponent's result to
    // 0 and is not defined for BOOL8. The node's own type is FLOAT64 already, so no parent
    // sees a change. abs() of a logical needs a cast too, but R adds that one (cast_int32),
    // so the IR type, the static type here and the computed column all agree.
    static const std::set<std::string> f64_operand_ops = {
        "^", "sqrt", "exp", "log", "sin", "cos", "tan", "floor", "ceil"
    };
    if (f64_operand_ops.count(op)) target = cudf::data_type{cudf::type_id::FLOAT64};

    // is.na(), the comparisons, `!`, `&` and `|` read a FLOAT64 operand with NaN as null,
    // as R does (`NaN > 1`, `!NaN` and `NaN & TRUE` are NA): a column through
    // nan_as_null(), a computed operand once materialized, a NaN literal as a null scalar.
    // Without a NaN in the data the kernel stays the non-nullable one; a guard inside the
    // AST would force the much slower nullable kernel on every comparison.
    const bool nan_sensitive = ir_op_is_comparison(op) || op == "is.na" ||
                               op == "!" || op == "&" || op == "|";

    std::vector<AstBuilder::Expr const*> operands;
    for (int i = 0; i < args.size(); ++i) {
        Rcpp::List a = args[i];
        const bool needs_cast = !is_bare_na[i] && resolved[i].id() != target.id();

        if (ir_kind(a) == "lit") {
            // (the type hint does the retyping: no AST cast needed)
            const std::string hint = is_bare_na[i] || needs_cast ? expr_type_to_str(target) : "";
            if (nan_sensitive && ir_lit_is_nan(a)) a = ir_as_na(a);
            operands.push_back(&build_ast(a, b, ctx, hint));
            continue;
        }

        const bool nan_operand = nan_sensitive && resolved[i].id() == cudf::type_id::FLOAT64;
        AstBuilder::Expr const* built;
        if (nan_operand && nan_only_from_leaves(a) && ast_expressible(a, ctx)) {
            // It can only be NaN where its columns are, so it stays inline, reading those
            // with NaN as null; any other computed one is materialized and scanned.
            nan_leaves_scope scope(ctx);
            built = &build_ast(a, b, ctx);
        } else if (nan_operand) {
            built = &ast_col_ref(b, ctx, ctx.nan_as_null(materialize(a, ctx)));
        } else if (ast_expressible(a, ctx)) {
            built = &build_ast(a, b, ctx);
        } else {
            built = &ast_col_ref(b, ctx, materialize(a, ctx));
        }

        aop cast_op;
        if (needs_cast && ast_cast_op_for_type(target.id(), cast_op)) {
            built = &b.op(cast_op, *built);
        } else if (needs_cast) {
            // (BOOL8 to INT32)
            cudf::size_type idx = materialize(a, ctx);
            built = &ast_col_ref(b, ctx, ctx.push(cudf::cast(ctx.cols[idx], target)));
        }
        operands.push_back(built);
    }

    if (operands.size() == 2) return b.op(ast_op, *operands[0], *operands[1]);
    if (op != "-") return b.op(ast_op, *operands[0]);

    // Unary minus has no AST operator. An integer is 0 - x, with a typed zero so INT32
    // stays INT32. A double is x * -1, exact for every value: 0 - x would lose the sign of
    // a zero (R's -(0) is -0, and `x / -0` is -Inf).
    const bool fp = target.id() == cudf::type_id::FLOAT64 || target.id() == cudf::type_id::FLOAT32;
    auto const& by = make_literal(expr_type_to_str(target), Rcpp::wrap(fp ? -1.0 : 0.0), false, b);
    return b.op(fp ? aop::MUL : aop::SUB, by, *operands[0]);
}

// build_ast() for the condition of a non-equi join_by(), built by join_cond_ir_from_spec()
// and ir_bind_join() (R/join.R). join_by() only accepts comparisons of two columns, so the
// tree is always comparisons over `col` leaves folded with "&", and any other shape is an
// internal error.
//
// A `col` node carries its `side` (0 = x, 1 = y), because a self-join has the same names on
// both sides. `swap_sides`: the predicate runs with x and y in swapped physical slots
// (gpu_cond_join() runs a right_join() as a left join); only the LEFT/RIGHT tag of a
// reference changes, never its column index.
//
// Operand types are matched as in build_ast(), except that a BOOL8 against an INT32 key,
// which has no AST cast, is an error.

// `na_matches_na` (dplyr's na_matches = "na"): the inclusive operators ("==", ">=", "<=")
// also match an NA with an NA, as dplyr does. An NA on one side only never matches, nor
// does any NA under ">" or "<": the AST's comparison is null there, which drops the pair.
//
// dplyr (vctrs, nan_distinct = TRUE) matches a NaN with a NaN there too. A NaN is a value
// here, so when both operands are FLOAT64 a "both NaN" test (`x != x`) is ORed in. It would
// run on every row pair, so only when `nan_pair(lhs_col, rhs_col)` says both hold a NaN.
using join_nan_pair_fn = std::function<bool(cudf::column_view const&, cudf::column_view const&)>;

inline cudf::ast::expression const& build_join_ast(
    Rcpp::List node,
    cudf::ast::tree& tree,
    const cudf::table_view& x_view,
    const cudf::table_view& y_view,
    bool swap_sides,
    bool na_matches_na,
    const join_nan_pair_fn* nan_pair) {
    using expr = cudf::ast::expression;
    using aop = cudf::ast::ast_operator;

    if (ir_kind(node) != "call") {
        Rcpp::stop("internal: unsupported join condition IR node kind '%s' "
                   "(unreachable from join_by())", ir_kind(node).c_str());
    }
    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];

    aop ast_op;
    if (!ast_op_from_name(op, ast_op)) {
        Rcpp::stop("internal: unsupported join condition operator '%s' "
                   "(unreachable from join_by())", op.c_str());
    }
    auto un = [&](aop o, expr const& a) -> expr const& {
        return tree.emplace<cudf::ast::operation>(o, a);
    };
    auto bin = [&](aop o, expr const& a, expr const& b) -> expr const& {
        return tree.emplace<cudf::ast::operation>(o, a, b);
    };

    if (op == "&") {
        auto side = [&](int i) -> expr const& {
            return build_join_ast(args[i], tree, x_view, y_view, swap_sides, na_matches_na, nan_pair);
        };
        expr const& lhs = side(0);
        expr const& rhs = side(1);
        return bin(ast_op, lhs, rhs);
    }

    struct operand {
        cudf::column_view col;
        expr const* e;
    };
    auto operand_of = [&](Rcpp::List a) -> operand {
        if (ir_kind(a) != "col") {
            Rcpp::stop("internal: join condition comparison with a non-column "
                       "operand (unreachable from join_by())");
        }
        const bool is_y = Rcpp::as<int>(a["side"]) == 1;
        const int index = Rcpp::as<int>(a["index"]);
        auto table = is_y == swap_sides ? cudf::ast::table_reference::LEFT
                                        : cudf::ast::table_reference::RIGHT;
        return {(is_y ? y_view : x_view).column(index),
                &tree.emplace<cudf::ast::column_reference>(index, table)};
    };
    operand lhs = operand_of(args[0]);
    operand rhs = operand_of(args[1]);
    const cudf::type_id lhs_id = lhs.col.type().id();
    const cudf::type_id rhs_id = rhs.col.type().id();

    if (lhs_id != rhs_id) {
        const bool widen_lhs = promotion_rank(rhs_id) > promotion_rank(lhs_id);
        aop cast_op;
        if (!ast_cast_op_for_type(widen_lhs ? rhs_id : lhs_id, cast_op)) {
            Rcpp::stop("internal: join condition operand type mismatch (%s vs %s) "
                       "has no AST cast path (unreachable from a natively "
                       "supported join_by())",
                       expr_type_to_str(lhs.col.type()).c_str(),
                       expr_type_to_str(rhs.col.type()).c_str());
        }
        expr const*& narrow = widen_lhs ? lhs.e : rhs.e;
        narrow = &un(cast_op, *narrow);
    }

    expr const& cmp = bin(ast_op, *lhs.e, *rhs.e);
    if (!na_matches_na || (op != "==" && op != ">=" && op != "<=")) return cmp;

    // an NA with an NA (see above)
    expr const& both_null = bin(aop::NULL_LOGICAL_AND, un(aop::IS_NULL, *lhs.e), un(aop::IS_NULL, *rhs.e));
    expr const& matched = bin(aop::NULL_LOGICAL_OR, cmp, both_null);
    if (lhs_id != cudf::type_id::FLOAT64 || rhs_id != cudf::type_id::FLOAT64 ||
        nan_pair == nullptr || !(*nan_pair)(lhs.col, rhs.col)) {
        return matched;
    }
    expr const& both_nan = bin(aop::NULL_LOGICAL_AND, bin(aop::NOT_EQUAL, *lhs.e, *lhs.e),
                               bin(aop::NOT_EQUAL, *rhs.e, *rhs.e));
    return bin(aop::NULL_LOGICAL_OR, matched, both_nan);
}

// Checked integer +, -, * (kind 1 of checked_int_kind()). A chain of up to
// kMaxFusedChecked nodes is two compute_column() calls without a null literal (the
// nullable AST path is much slower) and a reduction:
//
//   value  the chain in INT32, which wraps on overflow; every row where some node left
//          the range is nulled below.
//   ok     BOOL8, the AND (NULL_LOGICAL_AND) of one range test per node,
//          ABS(r) <= .Machine$integer.max, r being the node's exact value in INT64.
//
// `ok` is null where an operand is null and false only where a node's operands were all
// valid and its result left the range (R's NA, with a warning), so all(ok) skipping nulls
// is exactly "no overflow", and a null in another branch can't hide one (`(x * y) + z`
// with z NA: R still warns for x * y). On overflow the null mask of `value` becomes
// bools_to_mask(ok).
//
// A wrapped value is harmless: it exists only in a row where some node left the range,
// and the deepest such node has exact, in-range operands, so its own test is false and
// nulls the row whatever the wrapped tests above it say. The AST shares no
// subexpressions, so the tree size is the sum of the node subtrees: hence the cap.
// Anything that is not such a node is a leaf, materialized first. A node with a null
// literal is NA on every row.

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
    // As build_scalar("INT64", ...) reads it, without building a device scalar.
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
    AstBuilder b;
    std::vector<cudf::ast::expression const*> oks;   // one range test per fused node
    int fused = 0;                                   // nodes entered as fused
    // false once some node's value interval is not known to be inside the int32 range:
    // the exact range test is then needed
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

// The bounds of the valid values of ctx column `idx` (INT32), one cudf::minmax() per column
// per evaluation; [0, 0] when it has none (no valid row can overflow).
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

// The node's common-subexpression id, or -1 (untagged, or the memo is off because FLOAT64
// leaves are being read with NaN as null).
inline int ir_cse_id(Rcpp::List const& node, eval_ctx const& ctx) {
    if (!ctx.cse_on || ctx.nan_leaves || !node.containsElementNamed("cse")) return -1;
    return Rcpp::as<int>(node["cse"]);
}

// Reuses of a memoized subtree in this session (gpu_cse_reuse_count(), a test hook).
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

// The walks that decide whether a tagged checked subtree is shared run on every evaluation
// that tags one, so they read the IR through the C API (cse::scan()): Rcpp's name lookups
// and List temporaries cost about 1.5 us per node. They type the common operands themselves
// (a column, a literal, nested integer arithmetic) and hand anything else to
// checked_fusable(). (The answer only decides speed: a shared and a fused subtree give the
// same values.)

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
    // checked_int_kind() == 1 (every operand INT32/BOOL8, an untyped NA skipped) and no
    // operand is a null literal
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

// Which tagged checked subtrees some use evaluates as a chain of its own: a top-level dot,
// the operand of anything but a fused +, -, *, or a node past a chain's kMaxFusedChecked.
// Walks every tree of the evaluation the way fuse_checked() charges its budget with sharing
// off, with each `col` typed as it will be when its dot runs (`ctx.cse_types`).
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
                // (a tree the evaluator can't type fails there with its own error)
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

// A materialized leaf of a chain: the column at `idx`, as INT32 and INT64. `shared`: the
// leaf is a common subexpression (see eval_ctx::cse_unbounded).
inline checked_vr checked_leaf(cudf::size_type idx, checked_tree& ct, eval_ctx& ctx,
                               bool shared = false) {
    if (ctx.cols[idx].type().id() == cudf::type_id::BOOL8) {
        // the AST has no cast to INT32
        idx = ctx.push(cudf::cast(ctx.cols[idx], cudf::data_type{cudf::type_id::INT32}));
    }
    auto const& ref = ct.b.col(idx);
    auto const& wide = ct.b.op(AstBuilder::Op::CAST_TO_INT64, ref);
    if (ct.proven && ctx.cols[idx].type().id() == cudf::type_id::INT32 &&
        !(shared && ctx.cse_unbounded.count(idx))) {
        auto rg = checked_col_range(ctx, idx);
        return {&ref, &wide, true, rg.lo, rg.hi};
    }
    ct.proven = false;
    return {&ref, &wide};
}

// The range tests ct.oks[oks_from..] of a chain ANDed into one BOOL8 column. `overflow`
// (also signalled on ctx): some row whose operands were valid left the int range.
inline std::unique_ptr<cudf::column> checked_tests(checked_tree& ct, size_t oks_from,
                                                   eval_ctx& ctx, bool& overflow) {
    cudf::ast::expression const* ok = ct.oks[oks_from];
    for (size_t i = oks_from + 1; i < ct.oks.size(); ++i) {
        ok = &ct.b.op(AstBuilder::Op::NULL_LOGICAL_AND, *ok, *ct.oks[i]);
    }
    auto in_range = cudf::compute_column(ctx.view(), *ok);
    auto all_ok = cudf::reduce(in_range->view(),
                               *cudf::make_all_aggregation<cudf::reduce_aggregation>(),
                               cudf::data_type{cudf::type_id::BOOL8});
    auto* all_ok_s = static_cast<cudf::numeric_scalar<bool>*>(all_ok.get());
    // (invalid when every row is null)
    overflow = all_ok_s->is_valid() && !all_ok_s->value();
    if (overflow) ctx.int_overflow = true;
    return in_range;
}

// Pushes the result of the checked chain built in `ct` (root `top`, its range tests
// ct.oks[oks_from..]) and returns its slot: the INT32 value alone when the overflow proof
// covers the chain (its interval then goes to the range cache), otherwise with the rows
// that left the range nulled.
//
// `id`: the chain's common-subexpression tag, or -1. Where some row of a tagged chain left
// the range, the slot holds R's NA for every other reader, but the chains that share it
// read the wrapped values (a view without the null mask) and AND its tests into their own
// (eval_ctx::cse_wrapped): a null mask would put each of their kernels on libcudf's slower
// nullable AST path, which the fused subtree never paid (39% slower at 1e7 rows for an
// overflowing `bi + bj` shared by two chains).
inline cudf::size_type push_checked(int id, checked_tree& ct, checked_vr const& top,
                                    size_t oks_from, eval_ctx& ctx) {
    auto value = cudf::compute_column(ctx.view(), *top.v);
    if (ct.proven) {
        // (the interval may be wider than the values: that can only send a later chain to
        // the exact path)
        cudf::size_type idx = ctx.push(std::move(value));
        ctx.range_cache[idx] = eval_ctx::col_range{top.lo, top.hi};
        return idx;
    }
    bool overflow = false;
    auto in_range = checked_tests(ct, oks_from, ctx, overflow);
    if (overflow) {
        auto mask = cudf::bools_to_mask(in_range->view());
        value->set_null_mask(std::move(*mask.first), mask.second);
    }
    cudf::size_type idx = ctx.push(std::move(value));
    if (id < 0) return idx;
    ctx.cse_unbounded.insert(idx);
    if (overflow) {
        cudf::column_view v = ctx.cols[idx];
        cudf::size_type w = ctx.push_view({v.type(), v.size(), v.head(), nullptr, 0});
        cudf::size_type k = ctx.push(std::move(in_range));
        ctx.cse_unbounded.insert(w);
        ctx.cse_wrapped[id] = {w, k};
    }
    return idx;
}

// A shared leaf: the slot `idx` the memo gave for tag `id`, or its wrapped
// values and tests when it has them.
inline checked_vr cse_checked_leaf(int id, cudf::size_type idx, checked_tree& ct, eval_ctx& ctx) {
    auto w = ctx.cse_wrapped.find(id);
    if (w == ctx.cse_wrapped.end()) return checked_leaf(idx, ct, ctx, /*shared=*/true);
    checked_vr out = checked_leaf(w->second.value, ct, ctx, /*shared=*/true);
    ct.oks.push_back(&ct.b.col(w->second.ok));
    return out;
}

// Is the tagged checked subtree `node`, met inside a chain with room left, a leaf (one
// column every use reads) instead of fused? Sharing writes and reads a column, a loss where
// every use could fuse it into its one proven kernel. So it is a leaf only where the share
// can't lose: the memo holds it; some use evaluates it as its own chain anyway; or it
// doesn't fit the room left. The last case, a subtree the overflow proof doesn't cover, is
// only known once it is built: fuse_checked() decides that after its walk.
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
    using aop = AstBuilder::Op;

    if (ir_kind(node) == "lit") {
        SEXP value = node["value"];
        int64_t li = static_cast<int64_t>(Rcpp::as<double>(value));
        auto const& v = make_literal("INT32", value, false, ct.b);
        auto const& r = make_literal("INT64", value, false, ct.b);
        return {&v, &r, true, li, li};
    }

    // The budget is charged on entry: counting nodes as they finish would let a whole
    // left- or right-deep chain fuse, at a cost quadratic in its length. Past the cap a
    // node is a leaf, which materialize() evaluates as a chain with a fresh budget.
    bool fusable = ct.fused < kMaxFusedChecked && checked_fusable(node, ctx);
    int cse = -1;
    if (fusable && !is_root) {
        cse = ir_cse_id(node, ctx);
        if (cse >= 0 && cse_checked_is_leaf(node, cse, ct, ctx)) fusable = false;
    }
    if (!fusable) {
        cudf::size_type idx = materialize(node, ctx);
        return cse >= 0 ? cse_checked_leaf(cse, idx, ct, ctx) : checked_leaf(idx, ct, ctx);
    }

    // (where a tagged subtree's own chain starts, to undo it below)
    const size_t oks_from = ct.oks.size();
    const int fused_from = ct.fused;
    const bool proven_from = ct.proven;
    ++ct.fused;

    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];
    checked_vr lhs = fuse_checked(args[0], ct, ctx);
    checked_vr rhs = fuse_checked(args[1], ct, ctx);
    aop ast_op;
    ast_op_from_name(op, ast_op);
    auto const& v = ct.b.op(ast_op, *lhs.v, *rhs.v);
    auto const& r = ct.b.op(ast_op, *lhs.r, *rhs.r);
    ct.oks.push_back(&ct.b.op(aop::LESS_EQUAL, ct.b.op(aop::ABS, r), ct.b.llit(kIntMax)));

    // The interval of this node's exact value. The operands are inside the int32 range here
    // (a node that could leave it ends the proof), so the products fit in int64.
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

    // A tagged subtree the proof doesn't cover is on the exact path, where every use pays
    // its range tests: compute it once from what was just built, take its nodes back out of
    // this chain and read it as a shared leaf.
    if (cse >= 0 && !out.known) {
        cudf::size_type idx = push_checked(cse, ct, out, oks_from, ctx);
        ct.oks.resize(oks_from);
        ct.fused = fused_from;
        ct.proven = proven_from;
        ctx.cse_slots[cse] = idx;
        return cse_checked_leaf(cse, idx, ct, ctx);
    }
    return out;
}

// Integer +, -, * (kind 1): the slot of its value.
inline cudf::size_type materialize_checked(Rcpp::List node, eval_ctx& ctx) {
    // R evaluates both operands even when one is NA: a nested node still
    // reports its own overflow. The result is NA on every row.
    if (checked_has_null_literal(node)) {
        Rcpp::List args = node["args"];
        for (int i = 0; i < args.size(); ++i) {
            Rcpp::List a = args[i];
            if (ir_kind(a) != "lit") materialize(a, ctx);
        }
        cudf::numeric_scalar<int32_t> na(0, false);
        return ctx.push(cudf::make_column_from_scalar(na, ctx.num_rows()));
    }

    checked_tree ct;
    checked_vr top = fuse_checked(node, ct, ctx, /*is_root=*/true);
    return push_checked(ir_cse_id(node, ctx), ct, top, 0, ctx);
}

// Integer %/% and %% (kind 2): NA where the divisor is 0, without a warning. Computed in
// INT64 (FLOOR_DIV's declared AST type isn't integral) and cast to INT32.
inline std::unique_ptr<cudf::column> apply_checked_int_div(Rcpp::List node, eval_ctx& ctx) {
    using aop = AstBuilder::Op;
    Rcpp::List args = node["args"];
    aop ast_op;
    ast_op_from_name(Rcpp::as<std::string>(node["op"]), ast_op);

    AstBuilder b;
    auto operand = [&](int i) -> AstBuilder::Expr const& {
        Rcpp::List a = args[i];
        if (ir_kind(a) == "lit") return make_literal("INT64", a["value"], ir_lit_is_na(a), b);
        return b.op(aop::CAST_TO_INT64, b.col(materialize(a, ctx)));
    };
    auto const& x = operand(0);
    auto const& y = operand(1);
    auto const& r = b.op(aop::CAST_TO_INT64, b.op(ast_op, x, y));
    // `y != 0 | NA` is TRUE or NA, so the product is r or NA
    auto const& guard = b.op(aop::NULL_LOGICAL_OR, b.op(aop::NOT_EQUAL, y, b.llit(0)),
                             make_literal("BOOL8", R_NilValue, true, b));

    auto wide = cudf::compute_column(ctx.view(), b.op(aop::MUL, r, b.op(aop::CAST_TO_INT64, guard)));
    if (wide->null_count() == 0) {
        wide->set_null_mask(rmm::device_buffer{}, 0);
    }
    return cudf::cast(wide->view(), cudf::data_type{cudf::type_id::INT32});
}

// Double %% and %/% (kind 3) as R computes them (arithmetic.c myfmod() / myfloor()). cudf's
// PYMOD (fmod(fmod(x, y) + y, y)) and FLOOR_DIV (floor(x / y)) give NaN for x %% +-Inf,
// floor the ROUNDED quotient (1 %/% 0.1 is 10, R's 9), lose 6 %% 1e17 to rounding, and make
// NA %% 0 NA instead of NaN.
//
//   x %% y   r = fmod(x, y) (exact; NaN for a non-finite x, y == 0 or NaN y), plus y where
//            r and y have strictly different signs. That covers R's branch for
//            |y| > 1/LDBL_EPSILON and x %% +-Inf too. NA %% 0 is NaN.
//   x %/% y  q = x / y where y == 0, q is infinite or |q| > 2^63 (R's 1/LDBL_EPSILON on
//            x86-64), else floor(q) + floor(t / y) with the residual t = x - floor(q) * y
//            of R's long-double step: see the %/% part of the body.
//
// Each output column is one AST over column references and literals (the AST has no select,
// so a choice between two values is a copy_if_else). A null operand makes the result null.
// `+ 0.0` turns a -0 (fmod(-3, 3), floor(-0)) into R's +0. Where R warns "probable complete
// loss of accuracy" in %% (|x / y| > 1/LDBL_EPSILON, finite) its long-double value can't be
// reproduced; the fmod value is returned and no warning given.
inline std::unique_ptr<cudf::column> apply_double_mod(Rcpp::List node, eval_ctx& ctx) {
    using aop = AstBuilder::Op;
    using expr = AstBuilder::Expr;
    using col_ptr = std::unique_ptr<cudf::column>;
    bool is_mod = Rcpp::as<std::string>(node["op"]) == "%%";
    Rcpp::List args = node["args"];

    AstBuilder b;
    auto lit = [&](double v) -> expr const& { return b.lit(v); };
    auto un = [&](aop o, expr const& e) -> expr const& { return b.op(o, e); };
    auto bin = [&](aop o, expr const& l, expr const& r) -> expr const& { return b.op(o, l, r); };
    auto f64 = [&](expr const& e) -> expr const& { return b.to_f64(e); };

    // An AST literal, or a column read through a reference, cast to FLOAT64 in the tree. A
    // literal beside a literal is materialized, so the tree reads a column.
    struct operand {
        expr const* e;
        bool is_lit;
        bool lit_null;      // a literal that is NA
        double lit_value;
        bool may_be_null;   // a literal NA, or a column with nulls
        cudf::size_type col_idx;  // the ctx column (-1 for a literal)
    };
    // A literal, or a unary minus of one (`x %/% -2` parses as a call; sets `neg`), folded
    // on the host so a negative divisor is a literal too. (Not of an integer64.)
    auto as_lit = [](Rcpp::List a, bool& neg) -> bool {
        neg = false;
        if (ir_kind(a) == "lit") return true;
        if (ir_kind(a) != "call" || Rcpp::as<std::string>(a["op"]) != "-") return false;
        Rcpp::List inner = a["args"];
        if (inner.size() != 1) return false;
        Rcpp::List v = inner[0];
        if (ir_kind(v) != "lit" || Rf_inherits(v["value"], "integer64")) return false;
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
            SEXP lv = l["value"];
            // (a NaN literal is a value: only NA is null)
            bool na = !ir_lit_is_nan(l) && checked_lit_is_null(l);
            double v = na ? 0.0 : Rcpp::as<double>(lv);
            // R's minus of a double 0 is -0; of an integer or logical 0 it is +0 (`0 - v`)
            if (neg) v = TYPEOF(lv) == REALSXP ? -v : 0.0 - v;
            SEXP value = na ? R_NilValue : (neg ? Rcpp::wrap(v) : lv);
            return {&make_literal("FLOAT64", value, na, b), true, na, v, na, -1};
        }
        cudf::size_type idx = materialize(a, ctx);
        cudf::column_view cv = ctx.cols[idx];
        expr const* e = &b.col(idx);
        if (cv.type().id() != cudf::type_id::FLOAT64) e = &f64(*e);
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

    // Strictly different signs of v and d. A divisor whose sign is known on the host
    // (`d_sign` 1 or -1, else 0) takes one comparison.
    auto signs_differ = [&](expr const& v, expr const& d, int d_sign) -> expr const& {
        if (d_sign != 0) return bin(d_sign > 0 ? aop::LESS : aop::GREATER, v, lit(0.0));
        return bin(aop::LOGICAL_OR,
                   bin(aop::LOGICAL_AND, bin(aop::LESS, v, lit(0.0)), bin(aop::GREATER, d, lit(0.0))),
                   bin(aop::LOGICAL_AND, bin(aop::GREATER, v, lit(0.0)), bin(aop::LESS, d, lit(0.0))));
    };
    auto sign_of = [](double v) { return v > 0.0 ? 1 : v < 0.0 ? -1 : 0; };
    const int y_sign = yo.is_lit && !yo.lit_null ? sign_of(yo.lit_value) : 0;
    // (a nonzero remainder r needs `+ y` where this holds)
    auto differs = [&](expr const& r) -> expr const& { return signs_differ(r, y, y_sign); };
    bool y_plain = yo.is_lit && !yo.lit_null && std::isfinite(yo.lit_value) && yo.lit_value != 0.0;
    // R's q_1_eps, 2^63 on x86-64
    const double q_1_eps = 1.0 / static_cast<double>(std::numeric_limits<long double>::epsilon());

    // fmod is the costly step (a loop on the GPU) and the AST shares no subexpressions:
    // where several kernels or the long sign test of a column divisor read the remainder,
    // it is one materialized column. A literal divisor's one-kernel %% recomputes it, which
    // is cheaper than the round trip.
    size_t mark = ctx.cols.size();
    auto remainder = [&]() -> expr const& {
        return b.col(ctx.push(cudf::compute_column(ctx.view(), bin(aop::MOD, x, y))));
    };

    if (is_mod) {
        // `z`, added last: +0, which turns fmod's -0 into R's +0; NaN where x / y overflows
        // (a finite x, where R's long-double step is Inf - Inf); and -0 in R's branch for
        // |y| > q_1_eps at x == +-0, which returns x itself. A literal |y| >= 1 or an
        // INT32/BOOL8 divisor can't overflow the quotient (|x / y| <= |x|, or y == 0, where
        // fmod is NaN already), and neither takes that branch.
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
            zp = &bin(aop::MUL, z0, bin(aop::SUB, lit(1.0), bin(aop::MUL, lit(2.0), f64(cond))));
        }
        expr const& z = *zp;
        // r0, plus y where the signs differ, plus z, in one tree
        auto adjusted = [&](expr const& r0) -> expr const& {
            return bin(aop::ADD, bin(aop::ADD, r0, bin(aop::MUL, y, f64(differs(r0)))), z);
        };
        col_ptr res;
        // A FLOAT64 column divisor whose sum is finite holds no infinity or
        // NaN (an INT32/BOOL8 one never does), so the one-kernel form holds.
        bool y_finite_col = y_int_col ||
            (!yo.is_lit && column_sum_is_finite(ctx.cols[yo.col_idx]));
        if (y_plain && !y_huge) {
            // A finite literal divisor: `+ y * adj` can't make a NaN out of a 0
            // adj, and its sign test is one comparison: one kernel.
            res = cudf::compute_column(ctx.view(), adjusted(bin(aop::MOD, x, y)));
        } else if (y_finite_col) {
            expr const* one = &adjusted(remainder());
            if (!y_int_col) {
                // `+ y * adj` is +0 for y > 0 at adj 0, which turns R's -0 (x == -0,
                // y > 2^63) into +0: flip that one back. For y < -2^63 it is -0 and
                // the sum keeps the -0. (1 / x tells -0.)
                expr const& neg0 = bin(aop::LOGICAL_AND,
                    bin(aop::LOGICAL_AND, bin(aop::EQUAL, x, lit(0.0)), bin(aop::LESS, bin(aop::TRUE_DIV, lit(1.0), x), lit(0.0))),
                    bin(aop::GREATER, y, lit(q_1_eps)));
                one = &bin(aop::MUL, *one, bin(aop::SUB, lit(1.0), bin(aop::MUL, lit(2.0), f64(neg0))));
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

    // %/% (R's myfloor()). R returns q = x / y where y == 0, q is infinite or |q| > 2^63,
    // gives -1 (strictly different signs) or 0 for |q| < 1, and otherwise adds floorl(T / y)
    // to fq = floor(q), where T = x - P and P = fq * y, both rounded to long double (64 bits).
    // That is not always the floor of the exact quotient (fq * y can need 106 bits): R's
    // rounding is what is reproduced.
    //
    // Every row first gets Python's float floor division, the floor of the EXACT quotient
    // (1 %/% 0.1 is 9): mod = fmod(x, y) (exact); div = (x - mod) / y, minus 1 where mod and y
    // differ in sign, rounded to the nearest whole number. It also gives R's |q| < 1 branch and
    // NaN for NaN. That is R's value except where
    //   - |q| >= 2^50: `x - mod` and the division round by more than 1/2;
    //   - R's 64-bit P is off the exact product by more than the residual x - fq * y, which is
    //     mod or mod -+ y: only where that is at most 2^-63 |p| (|p| ~ |x|), so a row with
    //     mod != 0 and |mod| <= 2^-61 |x|, or |y| - |mod| <= 2^-61 |x| (exact by Sterbenz where
    //     it is small), is flagged. Such a residual is a multiple of ulp(y) / 2, so it needs
    //     |fq| > 2^10;
    //   - |y| < 2^-960 (the flag's 2^-61 |x| could underflow).
    // A mask kernel and an any() look for those rows and R's "return q" rows (the usual answer:
    // none). The flagged rows are gathered, recomputed the way R does (`fix` below) and
    // scattered back; R's q is copied in where R returns it. A finite literal divisor d skips the
    // mask when x is provably finite and |x| <= 2^10 |d|. A power-of-two literal divisor makes
    // x / y and every product exact: floor(x / y) (minus 1 where it underflowed to 0 with signs
    // that differ) is the whole answer.
    const double two50 = std::ldexp(1.0, 50), two53 = std::ldexp(1.0, 53);
    const double y_hi = std::ldexp(1.0, 900), y_lo = std::ldexp(1.0, -960);
    const double inf = std::numeric_limits<double>::infinity();
    auto plus0 = [&](expr const& e) -> expr const& { return bin(aop::ADD, e, lit(0.0)); };
    auto run = [&](eval_ctx& c, expr const& e) { return cudf::compute_column(c.view(), e); };
    auto ref = [&](eval_ctx& c, col_ptr col) -> expr const& { return b.col(c.push(std::move(col))); };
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
            return signs_differ(sy(v), F, 0);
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
        expr const& xy_differ = signs_differ(X, Y, lit_y ? sign_of(yv) : 0);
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
            expr const& r0 = b.col(j++);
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

// A copy of `col`, cast to `type` where its own differs.
inline std::unique_ptr<cudf::column> cast_or_copy(cudf::column_view col, cudf::data_type type) {
    if (col.type().id() == type.id()) return std::make_unique<cudf::column>(col);
    return cudf::cast(col, type);
}

// The index in ctx.cols of `node`'s value as `type`: a literal is built at that type and
// broadcast, anything else is materialized and cast where its type differs.
inline cudf::size_type materialize_as(Rcpp::List node, cudf::data_type type, eval_ctx& ctx) {
    if (ir_kind(node) == "lit") {
        auto s = literal_scalar(node, expr_type_to_str(type));
        return ctx.push(cudf::make_column_from_scalar(*s, ctx.num_rows()));
    }
    cudf::size_type idx = materialize(node, ctx);
    if (ctx.cols[idx].type().id() == type.id()) return idx;
    return ctx.push(cudf::cast(ctx.cols[idx], type));
}

// An operand of cudf::copy_if_else(): a literal stays a scalar, anything else is a column.
struct select_operand {
    std::unique_ptr<cudf::scalar> scalar;
    cudf::column_view col;
};

inline select_operand make_select_operand(Rcpp::List node, cudf::data_type type, eval_ctx& ctx) {
    if (ir_kind(node) == "lit") return {literal_scalar(node, expr_type_to_str(type)), {}};
    return {nullptr, ctx.cols[materialize_as(node, type, ctx)]};
}

inline std::unique_ptr<cudf::column> select_rows(cudf::column_view cond, select_operand const& yes,
                                                 select_operand const& no) {
    if (yes.scalar && no.scalar) return cudf::copy_if_else(*yes.scalar, *no.scalar, cond);
    if (yes.scalar) return cudf::copy_if_else(*yes.scalar, no.col, cond);
    if (no.scalar) return cudf::copy_if_else(yes.col, *no.scalar, cond);
    return cudf::copy_if_else(yes.col, no.col, cond);
}

// Right-to-left chained copy_if_else for case_when() and replace_when():
// cond_1 ? val_1 : (cond_2 ? val_2 : ... : `acc`), `acc` being the default column and the
// (condition, value) pairs being `args` from `first` on. A null condition takes the else
// side, i.e. dplyr's "NA condition is no match".
//
// Peak memory is O(rows) whatever the clause count (a 500-key recode() is 500 clauses): a
// literal value goes through the scalar overload, and each clause's scratch and the previous
// accumulator are freed as soon as the clause is folded in.
inline std::unique_ptr<cudf::column> fold_clauses(eval_ctx& ctx, cudf::data_type target,
                                                  cudf::column_view acc, Rcpp::List args,
                                                  int first, const char* who) {
    std::unique_ptr<cudf::column> owned_acc;
    for (int i = (args.size() - 1) / 2 - 1; i >= 0; --i) {
        size_t mark = ctx.cols.size();

        cudf::column_view cond_col = ctx.cols[materialize(args[first + 2 * i], ctx)];
        if (cond_col.type().id() != cudf::type_id::BOOL8) {
            Rcpp::stop("%s: each condition must be logical, not %s",
                       who, expr_type_to_str(cond_col.type()).c_str());
        }
        auto next = select_rows(cond_col, make_select_operand(args[first + 2 * i + 1], target, ctx),
                                {nullptr, acc});

        ctx.release_from(mark);
        owned_acc = std::move(next);  // frees the previous accumulator
        acc = owned_acc->view();
    }
    // (the R parsers require at least one clause)
    if (!owned_acc) return std::make_unique<cudf::column>(acc);
    return owned_acc;
}

// The flags a translated R regex (R/regex.R) runs with. DOTALL (R's `.` matches a newline)
// only when the pattern has a `.` outside brackets: libcudf's fast paths for a literal,
// `^literal` or `literal\Z` need DEFAULT flags.
inline cudf::strings::regex_flags r_regex_flags(bool dotall) {
    return dotall ? cudf::strings::regex_flags::DOTALL : cudf::strings::regex_flags::DEFAULT;
}

// The ops the AST doesn't have. Column arguments are materialize()'d; literal-only arguments
// (round()'s digits, %in%'s set) are host values, read off the IR node.
inline std::unique_ptr<cudf::column> apply_handler(Rcpp::List node, eval_ctx& ctx) {
    std::string op = Rcpp::as<std::string>(node["op"]);
    Rcpp::List args = node["args"];

    // (integer +, -, * never get here: materialize_checked())
    const int kind = checked_int_kind(op, node, ctx);
    if (kind == 2) return apply_checked_int_div(node, ctx);
    if (kind == 3) return apply_double_mod(node, ctx);

    const cudf::data_type bool8{cudf::type_id::BOOL8};
    const cudf::data_type i32{cudf::type_id::INT32};
    const cudf::data_type i64{cudf::type_id::INT64};
    const cudf::data_type f64{cudf::type_id::FLOAT64};

    // argument i as a column, and the host value of a literal one
    auto arg = [&](int i) -> cudf::column_view { return ctx.cols[materialize(args[i], ctx)]; };
    auto lit_value = [&](int i) -> SEXP { return Rcpp::List(args[i])["value"]; };
    auto lit_text = [&](int i) -> std::string { return r_scalar_utf8(lit_value(i)); };
    auto lit_flag = [&](int i) -> bool { return Rcpp::as<bool>(lit_value(i)); };

    // x %in% set, which is never NA
    if (op == "%in%") {
        cudf::column_view x_col = arg(0);
        const cudf::type_id x_id = x_col.type().id();
        Rcpp::List set_node = args[1];
        SEXP set_type_sexp = set_node["type"];
        SEXP set_value = set_node["value"];

        // An empty set (`c()`, `character(0)`) matches nothing, NA included. It may have no
        // type, and leaves `haystack` null. A bare NA set (`x %in% NA`) also has a NULL
        // `value`, but it is a set that holds an NA: `NA %in% NA` is TRUE.
        std::unique_ptr<cudf::column> haystack;
        bool set_has_na = ir_lit_is_na(set_node);

        // the 0s and 1s of a numeric set, the only values that can equal a logical
        auto zeros_and_ones = [](auto const& v) {
            std::vector<int> keep;
            for (auto e : v) {
                if (e == 0 || e == 1) keep.push_back(static_cast<int>(e));
            }
            return logical_to_gpu(Rcpp::LogicalVector(keep.begin(), keep.end()));
        };
        auto any_na = [](auto const& v) -> bool { return Rcpp::is_true(Rcpp::any(Rcpp::is_na(v))); };

        if (set_has_na) {
            // One null: x's NA rows match it, no other row does. An untyped NA takes x's
            // type, so that the cast below is a no-op (a FLOAT64 NA has no cast to STRING).
            auto na = build_scalar(Rf_isNull(set_type_sexp) ? expr_type_to_str(x_col.type())
                                                            : Rcpp::as<std::string>(set_type_sexp),
                                   R_NilValue, true);
            haystack = cudf::make_column_from_scalar(*na, 1);
        } else if (!Rf_isNull(set_value) && Rf_xlength(set_value) > 0) {
            const std::string set_type =
                Rf_isNull(set_type_sexp) ? "FLOAT64" : Rcpp::as<std::string>(set_type_sexp);
            const cudf::type_id set_id = expr_type_from_str(set_type).id();
            switch (set_id) {
                case cudf::type_id::FLOAT64: {
                    Rcpp::NumericVector v(set_value);
                    // only NA_real_ is the null: a NaN in the set is a value, and matches one in x
                    set_has_na = std::any_of(v.begin(), v.end(), [](double e) { return R_IsNA(e); });
                    // match() compares in the common type, so a double set beside an INT32/BOOL8 x
                    // keeps exactly the values x can hold (the set is small, x is not)
                    if (x_id == cudf::type_id::INT32) {
                        std::vector<int> keep;
                        for (double e : v) {
                            if (e == std::trunc(e) && std::fabs(e) <= std::numeric_limits<int>::max()) {
                                keep.push_back(static_cast<int>(e));
                            }
                        }
                        haystack = integer_to_gpu(Rcpp::IntegerVector(keep.begin(), keep.end()));
                    } else {
                        haystack = x_id == cudf::type_id::BOOL8 ? zeros_and_ones(v) : numeric_to_gpu(v);
                    }
                    break;
                }
                case cudf::type_id::INT32: {
                    Rcpp::IntegerVector v(set_value);
                    set_has_na = any_na(v);
                    haystack = x_id == cudf::type_id::BOOL8 ? zeros_and_ones(v) : integer_to_gpu(v);
                    break;
                }
                case cudf::type_id::STRING: {
                    Rcpp::CharacterVector v(set_value);
                    set_has_na = any_na(v);
                    haystack = character_to_gpu(v);
                    break;
                }
                // int64 bits (INT64_MIN is the NA) beside an INT64 x, matched exactly
                case cudf::type_id::INT64: {
                    const int64_t* bits = reinterpret_cast<const int64_t*>(REAL(set_value));
                    const int64_t* end = bits + Rf_xlength(set_value);
                    set_has_na = std::find(bits, end, std::numeric_limits<int64_t>::min()) != end;
                    haystack = int64_to_gpu(set_value);
                    break;
                }
                case cudf::type_id::BOOL8: {
                    Rcpp::LogicalVector v(set_value);
                    set_has_na = any_na(v);
                    haystack = logical_to_gpu(v);
                    break;
                }
                // R/ir.R only lets a Date / POSIXct set through when its type is x's own; it is
                // uploaded like a column, so equal values map to equal days / microseconds
                case cudf::type_id::TIMESTAMP_DAYS:
                case cudf::type_id::TIMESTAMP_MICROSECONDS: {
                    Rcpp::NumericVector v(set_value);
                    set_has_na = any_na(v);
                    // (counts ignored: a null in the set matches nothing)
                    TimestampUpload ignored;
                    haystack = set_id == cudf::type_id::TIMESTAMP_DAYS ? date_to_gpu(v, ignored)
                                                                       : posixct_to_gpu(v, ignored);
                    break;
                }
                default:
                    Rcpp::stop("Unsupported %%in%% set type: %s", set_type.c_str());
            }
        }

        // Nothing in the set can equal x (it is empty, or every value was dropped above):
        // FALSE, or TRUE for x's NA rows when the set has an NA.
        if (!haystack || haystack->size() == 0) {
            if (set_has_na) return cudf::is_null(x_col);
            return cudf::make_column_from_scalar(cudf::numeric_scalar<bool>(false), x_col.size());
        }
        haystack = as_type(std::move(haystack), x_col.type());

        // contains() is null where x is: TRUE there when the set holds an NA, else FALSE
        auto found = cudf::contains(haystack->view(), x_col);
        return cudf::replace_nulls(found->view(), cudf::numeric_scalar<bool>(set_has_na));
    }

    // recode_lookup(x, keys, values, default, missing): recode() with literal keys. One hash
    // join finds each row's key (keys are unique), the matched rows take its value (an NA value
    // stays null, scatter copies the source mask) and the rest keep `default` (a literal, or x).
    // A missing x, NaN included, never matches; with `na_step` it then takes `missing`. cudf
    // hashes -0 and 0 alike, so -0 matches the key 0.
    if (op == "recode_lookup") {
        Rcpp::List keys_node = args[1];
        Rcpp::List vals_node = args[2];
        Rcpp::List def_node = args[3];
        Rcpp::List meta = node["meta"];
        bool na_step = Rcpp::as<bool>(meta["na_step"]);

        cudf::size_type x_idx = materialize(args[0], ctx);
        cudf::column_view x_col = ctx.cols[x_idx];
        std::string out_str = Rcpp::as<std::string>(vals_node["type"]);

        std::unique_ptr<cudf::column> result;
        if (ir_kind(def_node) == "lit") {
            result = cudf::make_column_from_scalar(*literal_scalar(def_node, out_str), x_col.size());
        } else {
            // ir_parse_recode() only omits .default when the values have x's type.
            if (x_col.type().id() != expr_type_from_str(out_str).id()) {
                Rcpp::stop("internal: recode_lookup without a default needs values of x's type");
            }
            result = std::make_unique<cudf::column>(x_col);
        }
        if (x_col.size() == 0) return result;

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
            cudf::column_view lm{cudf::device_span<cudf::size_type const>(*left_map)};
            cudf::column_view rm{cudf::device_span<cudf::size_type const>(*right_map)};
            auto picked = cudf::gather(cudf::table_view({vals->view()}), rm,
                                       cudf::out_of_bounds_policy::DONT_CHECK);
            auto scattered = cudf::scatter(picked->view(), lm, cudf::table_view({result->view()}));
            result = std::move(scattered->release()[0]);
        }

        if (na_step) {
            auto missing = cudf::is_null(probe);
            result = cudf::copy_if_else(*literal_scalar(args[4], out_str), result->view(),
                                        missing->view());
        }
        return result;
    }

    // round(x, digits): R's fround() (src/nmath/fround.c), which does not round half-even on the
    // scaled value as cudf::round does (1.05 -> 1.1 where R gives 1.0). It builds the candidates
    // xd = floor(|x| * 10^d) / 10^d and xu = ceil(|x| * 10^d) / 10^d, keeps the one closer to |x|
    // in double arithmetic, and on a tie the one whose scaled value is even. The same operations
    // run here in the same order. `digits` is a FLOAT64 literal holding R's raw double; the
    // result is a double whatever x is.
    //
    // Host side: the identity/zero/rint cases, dig = floor(digits + 0.5), 10^dig from R's own
    // R_pow_di(), and `emin`, which replaces fround's per-row test
    // `M_LOG10_2 * (0.5 + logb(x)) + dig > DBL_DIG`: that is monotone in logb(x) = floor(log2(x)),
    // so "no rounding needed" is exactly |x| >= 2^emin.
    // Device side, in compute_column() stages: xd and xu; dif = (xu - |x|) - (|x| - xd), whose sign
    // is the order of the two distances; the magnitude, xd or xu; then x's sign is or-ed in from
    // the bits (so -0 survives), and the rows that need no rounding (+-Inf, NaN, |x| >= 2^emin)
    // take x itself.
    if (op == "round") {
        using aop = AstBuilder::Op;
        using expr = AstBuilder::Expr;
        cudf::column_view x_in = arg(0);
        const double digits = args.size() > 1 ? Rcpp::as<double>(lit_value(1)) : 0.0;
        constexpr int kMaxDigits = 323;  // DBL_MAX_10_EXP + DBL_DIG
        constexpr int kMax10e = 308;     // DBL_MAX_10_EXP

        // The staged trees below read a non-double x through a cast node, so it costs no column.
        const bool x_is_f64 = x_in.type().id() == cudf::type_id::FLOAT64;
        // an integer or logical x is whole: it is its own rounding at digits >= 0
        if (!x_is_f64 && digits >= 0.0) return cudf::cast(x_in, f64);
        if (digits > kMaxDigits) return std::make_unique<cudf::column>(x_in);  // nothing to round
        std::unique_ptr<cudf::column> x_cast;
        auto x_f64 = [&]() -> cudf::column_view {
            if (x_is_f64) return x_in;
            if (!x_cast) x_cast = cudf::cast(x_in, f64);
            return x_cast->view();
        };

        // Each AST op is evaluated on its own, so R's operation order and rounding are kept. The
        // cost is per op (a division is worth three adds, and a node used twice is evaluated
        // twice), so the stages are cut where a value is used more than once. Peak: at most four
        // FLOAT64 columns besides x.
        //
        // `e` over x (column 0) and `cols` (from 1 on).
        auto run = [&](std::vector<cudf::column_view> cols, expr const& e) {
            cols.insert(cols.begin(), x_in);
            return cudf::compute_column(cudf::table_view(cols), e);
        };
        auto abs_x = [&](AstBuilder& a) -> expr const& {
            return a.op(aop::ABS, x_is_f64 ? a.col(0) : a.to_f64(a.col(0)));
        };

        if (digits < -kMax10e) {
            // +0 for every finite nonzero x; 0, +-Inf and NaN stay
            auto x = x_f64();
            AstBuilder a;
            auto change = cudf::compute_column(
                cudf::table_view({x}),
                a.op(aop::LOGICAL_AND, a.op(aop::NOT_EQUAL, a.col(0), a.lit(0.0)),
                     a.op(aop::LESS_EQUAL, a.op(aop::ABS, a.col(0)),
                          a.lit(std::numeric_limits<double>::max()))));
            return cudf::copy_if_else(cudf::numeric_scalar<double>(0.0), x, change->view());
        }
        if (digits == 0.0) {
            return cudf::unary_operation(x_in, cudf::unary_operator::RINT);  // nearbyint(): half-even
        }

        const int dig = static_cast<int>(std::floor(digits + 0.5));
        // smallest e = logb(|x|) at which rounding is not needed
        constexpr double kLog10_2 = 0.301029995663981195213738894724;  // M_LOG10_2
        double emin = std::numeric_limits<double>::infinity();
        for (int e = -1074; e <= 1023; ++e) {
            if (kLog10_2 * (0.5 + e) + dig > 15) {
                emin = std::ldexp(1.0, e);
                break;
            }
        }
        const bool big = dig > kMax10e;  // 10^dig overflows: scale in two steps
        const double p = R_pow_di(10., big ? kMax10e : dig);
        const double p10 = big ? R_pow_di(10., dig - kMax10e) : 1.0;

        // |x| * 10^dig, and a value scaled back down, as fround() writes them
        auto x10_of = [&](AstBuilder& a, expr const& ax) -> expr const& {
            const auto& t = a.op(aop::MUL, ax, a.lit(p));
            return big ? a.op(aop::MUL, t, a.lit(p10)) : t;
        };
        auto down = [&](AstBuilder& a, expr const& v) -> expr const& {
            const auto& q = a.op(aop::TRUE_DIV, v, a.lit(p));
            return big ? a.op(aop::TRUE_DIV, q, a.lit(p10)) : q;
        };

        // The two candidates (equal where the scaled value is whole).
        auto candidate = [&](aop to_whole) {
            AstBuilder a;
            return run({}, down(a, a.op(to_whole, x10_of(a, abs_x(a)))));
        };
        auto xd = candidate(aop::FLOOR);
        auto xu = candidate(aop::CEIL);

        // dif < 0: xu is closer; dif == 0: a tie (a - b is 0 only when a == b). Where xd == xu
        // there is no choice to make, so 1 is added to keep the row off 0; the pick below then
        // gives xd.
        auto dif = [&] {
            AstBuilder a;
            const auto& d = a.op(aop::SUB, a.op(aop::SUB, a.col(2), abs_x(a)),
                                 a.op(aop::SUB, abs_x(a), a.col(1)));
            return run({xd->view(), xu->view()},
                       a.op(aop::ADD, d, a.to_f64(a.op(aop::EQUAL, a.col(1), a.col(2)))));
        }();

        // The magnitude, xd + (xu - xd) * up: both steps are exact (xu and xd are within a factor
        // 2, Sterbenz), so this is xd or xu to the bit. `up` is "dif < 0", plus on a tie the
        // candidate whose scaled value i10 is even; that parity test goes into the tree only when
        // some row is a tie (rare).
        const bool has_tie = cudf::contains(dif->view(), cudf::numeric_scalar<double>(0.0));
        auto up_of = [&](AstBuilder& a) -> expr const& {
            const auto& lt = a.op(aop::LESS, a.col(3), a.lit(0.0));
            if (!has_tie) return lt;
            // i10 odd: half of it is not whole (i10 < 2^53 wherever it matters)
            const auto& half = a.op(aop::MUL, a.op(aop::FLOOR, x10_of(a, abs_x(a))), a.lit(0.5));
            return a.op(aop::LOGICAL_OR, lt,
                        a.op(aop::LOGICAL_AND, a.op(aop::NOT_EQUAL, half, a.op(aop::FLOOR, half)),
                             a.op(aop::EQUAL, a.col(3), a.lit(0.0))));
        };
        std::unique_ptr<cudf::column> mag;
        {
            AstBuilder a;
            const std::vector<cudf::column_view> stages = {xd->view(), xu->view(), dif->view()};
            if (dig <= -290) {
                // xu is Inf where xd + 1/10^dig overflows (digits near -308); then
                // xu - xd is Inf and 0 * Inf is NaN, so the pick is a copy_if_else.
                auto up = run(stages, up_of(a));
                mag = cudf::copy_if_else(xu->view(), xd->view(), up->view());
            } else {
                const auto& step = a.op(aop::MUL, a.op(aop::SUB, a.col(2), a.col(1)), a.to_f64(up_of(a)));
                mag = run(stages, a.op(aop::ADD, a.col(1), step));
            }
        }
        xd.reset();
        xu.reset();
        dif.reset();

        // The sign and the rows that are not rounded, in the bits of the double: mag | sign(x)
        // keeps a zero's sign and a NaN's payload, and |x| < 2^emin compares as integers (bits
        // order like the values; Inf and NaN sort above every finite one).
        auto x = x_f64();
        auto xbits = cudf::bit_cast(x, i64);
        auto mbits = cudf::bit_cast(mag->view(), i64);
        int64_t emin_bits;
        std::memcpy(&emin_bits, &emin, sizeof emin_bits);
        auto signed_mag = [&] {
            AstBuilder a;
            const auto& sign = a.op(aop::BITWISE_AND, a.col(1),
                                    a.llit(std::numeric_limits<int64_t>::min()));
            return cudf::compute_column(cudf::table_view({mbits, xbits}),
                                        a.op(aop::BITWISE_OR, a.col(0), sign));
        }();
        mag.reset();
        auto ok = [&] {
            AstBuilder a;
            const auto& abs_bits = a.op(aop::BITWISE_AND, a.col(0),
                                        a.llit(std::numeric_limits<int64_t>::max()));
            return cudf::compute_column(cudf::table_view({xbits}),
                                        a.op(aop::LESS, abs_bits, a.llit(emin_bits)));
        }();
        return cudf::copy_if_else(cudf::bit_cast(signed_mag->view(), x.type()), x, ok->view());
    }

    // Casts. as_date(x) / as_posixct(x) are of a timestamp column (any other source is converted
    // in R or on the CPU): cudf::cast() converts the unit. R's as.Date() and as.POSIXct() use
    // tz = "UTC" by default, whatever x's own zone, and the GPU holds UTC instants: no zone
    // adjustment. cast_float64(x) is as.numeric() of a factor's codes. cast_int32(x): ntile()
    // computes its bins with dplyr's FLOAT64 formula and casts once at the end (an INT32 chain
    // would pay the overflow checks per node).
    if (op == "as_date" || op == "as_posixct" || op == "cast_float64" || op == "cast_int32") {
        cudf::column_view x_col = arg(0);
        // An int64-microsecond POSIXct ends at kMicrosMaxDays (R's double doesn't): a Date beyond
        // that is NA, flagged for R's warning, never a wrapped value.
        if (op == "as_posixct" && x_col.type().id() == cudf::type_id::TIMESTAMP_DAYS) {
            return cuplyr::days_to_micros(x_col, -cuplyr::kMicrosMaxDays, cuplyr::kMicrosMaxDays,
                                          &ctx.ts_out_of_range);
        }
        return cast_or_copy(x_col, resolve_static_type(node, ctx));
    }

    // R/ir.R's "+" and "-" of a Date and whole INT32 days, or of a POSIXct and whole seconds (an
    // INT64 literal in microseconds). The integers are reinterpreted as durations of the same
    // width; a null on either side stays null.
    if (op == "date_add_days" || op == "date_sub_days" || op == "ts_add_us" || op == "ts_sub_us") {
        cudf::column_view x_col = arg(0);
        cudf::column_view n_col = arg(1);
        const bool days = op == "date_add_days" || op == "date_sub_days";
        const bool add = op == "date_add_days" || op == "ts_add_us";
        auto by = cudf::bit_cast(n_col, cudf::data_type{days ? cudf::type_id::DURATION_DAYS
                                                             : cudf::type_id::DURATION_MICROSECONDS});
        return cudf::binary_operation(
            x_col, by, add ? cudf::binary_operator::ADD : cudf::binary_operator::SUB, x_col.type());
    }

    // lubridate's floor_date() / ceiling_date() / round_date(): floor goes toward -inf; ceiling
    // keeps a POSIXct already on the boundary but moves a Date up one unit (change_on_boundary);
    // round sends ties UP (floor(x + unit/2)), not to even like cudf's round_datetimes(). R only
    // sends UTC POSIXct with second..day, and Date with day/week (Sunday start).
    if (is_round_date_op(op)) {
        const std::string fn = op.substr(0, op.find('_'));
        const std::string unit = op.substr(op.find("_date_") + 6);
        cudf::column_view x_col = arg(0);

        if (x_col.type().id() == cudf::type_id::TIMESTAMP_DAYS) {
            if (unit == "day" && fn != "ceiling") return std::make_unique<cudf::column>(x_col);
            auto bin = [&](cudf::column_view l, auto const& r, cudf::binary_operator o) {
                return cudf::binary_operation(l, r, o, i32);
            };
            auto d = cudf::bit_cast(x_col, i32);
            std::unique_ptr<cudf::column> res;
            if (unit == "day") {
                res = bin(d, cudf::numeric_scalar<int32_t>(1), cudf::binary_operator::ADD);
            } else {
                // week, Sunday start: k = days since Sunday = (d + 4) mod 7
                // (1970-01-01 is a Thursday)
                cudf::numeric_scalar<int32_t> four(4), seven(7);
                auto shifted = bin(d, four, cudf::binary_operator::ADD);
                auto k = bin(shifted->view(), seven, cudf::binary_operator::PYMOD);
                res = bin(d, k->view(), cudf::binary_operator::SUB);
                if (fn == "ceiling") {
                    res = bin(res->view(), seven, cudf::binary_operator::ADD);
                } else if (fn == "round") {
                    auto up = cudf::binary_operation(k->view(), four,
                                                     cudf::binary_operator::GREATER_EQUAL, bool8);
                    auto up32 = cudf::cast(up->view(), i32);
                    auto up7 = bin(up32->view(), seven, cudf::binary_operator::MUL);
                    res = bin(res->view(), up7->view(), cudf::binary_operator::ADD);
                }
            }
            return std::make_unique<cudf::column>(cudf::bit_cast(res->view(), x_col.type()));
        }

        // POSIXct (microseconds)
        using cudf::datetime::rounding_frequency;
        rounding_frequency freq;
        int64_t unit_us;
        if (unit == "second") { freq = rounding_frequency::SECOND; unit_us = 1000000LL; }
        else if (unit == "minute") { freq = rounding_frequency::MINUTE; unit_us = 60000000LL; }
        else if (unit == "hour") { freq = rounding_frequency::HOUR; unit_us = 3600000000LL; }
        else if (unit == "day") { freq = rounding_frequency::DAY; unit_us = 86400000000LL; }
        else Rcpp::stop("%s(): unsupported unit '%s'", fn.c_str(), unit.c_str());

        if (fn == "floor") return cudf::datetime::floor_datetimes(x_col, freq);
        if (fn == "ceiling") return cudf::datetime::ceil_datetimes(x_col, freq);
        cudf::duration_scalar<cudf::duration_us> half(cudf::duration_us{unit_us / 2}, true);
        auto shifted = cudf::binary_operation(x_col, half, cudf::binary_operator::ADD, x_col.type());
        return cudf::datetime::floor_datetimes(shifted->view(), freq);
    }

    if (op == "toupper") return cudf::strings::to_upper(cudf::strings_column_view(arg(0)));
    if (op == "tolower") return cudf::strings::to_lower(cudf::strings_column_view(arg(0)));

    // factor_labels(f, levels): as.character() of a factor column; `levels` is a STRING literal
    // holding the whole level vector.
    if (op == "factor_labels") {
        cudf::column_view x_col = arg(0);
        if (x_col.type().id() != cudf::type_id::INT32) {
            Rcpp::stop("factor_labels(): operand is not a factor (INT32 code) column");
        }
        SEXP levels = lit_value(1);
        return decode_codes_to_labels(x_col, Rf_isNull(levels) ? Rcpp::CharacterVector(0)
                                                               : Rcpp::CharacterVector(levels));
    }

    // second_dbl(x): lubridate::second() of a POSIXct, as.POSIXlt()$sec:
    // (floor(d) %% 60) + (d - floor(d)) for the instant d in seconds. d is computed as collect()
    // does (int64 microseconds to double, then / 1e6), so the value is R's bit for bit.
    if (op == "second_dbl") {
        cudf::column_view x_col = arg(0);
        if (x_col.type().id() != cudf::type_id::TIMESTAMP_MICROSECONDS) {
            Rcpp::stop("second_dbl(): operand is not a TIMESTAMP_MICROSECONDS column");
        }
        cudf::numeric_scalar<double> million(1e6, true);
        cudf::numeric_scalar<double> sixty(60.0, true);
        // (each temporary is released once dead: peak is three FLOAT64 columns, not six)
        auto d = [&] {
            auto usd = cudf::cast(cudf::bit_cast(x_col, i64), f64);
            return cudf::binary_operation(usd->view(), million, cudf::binary_operator::TRUE_DIV, f64);
        }();
        auto fl = cudf::unary_operation(d->view(), cudf::unary_operator::FLOOR);
        auto frac = cudf::binary_operation(d->view(), fl->view(), cudf::binary_operator::SUB, f64);
        d.reset();
        auto whole = cudf::binary_operation(fl->view(), sixty, cudf::binary_operator::PYMOD, f64);
        fl.reset();
        return cudf::binary_operation(whole->view(), frac->view(), cudf::binary_operator::ADD, f64);
    }

    // rw_agg_i32 / rw_agg_f64: a rowwise sum/mean/min/max/prod, folded over columns (the operands
    // are the columns of one row). meta$fn is the function, meta$na_rm its flag; _i32 returns INT32
    // (sum, min and max of INT32/BOOL8 operands), _f64 FLOAT64. The rules are R's:
    //   na.rm = FALSE   any NA operand gives NA; min/max give NaN for a NaN operand unless an NA is
    //                   present, whatever the operand order
    //   na.rm = TRUE    a NaN is missing too; sum / prod count a missing value as 0 / 1, mean
    //                   divides by the number of others (all missing: a real NaN), min / max skip
    //                   it (for an all-missing row see eval_ctx::rw_flags)
    // An INT32 sum accumulates in INT64 and raises flag 1 when a row leaves the int range (R's sum()
    // returns a double there).
    if (op == "rw_agg_i32" || op == "rw_agg_f64") {
        Rcpp::List meta = node["meta"];
        const std::string fn = Rcpp::as<std::string>(meta["fn"]);
        const bool na_rm = Rcpp::as<bool>(meta["na_rm"]);
        const bool as_int = (op == "rw_agg_i32");
        const int k = args.size();
        if (k < 1) Rcpp::stop("rw_agg: no operands");

        const bool is_minmax = (fn == "min" || fn == "max");
        const cudf::data_type work = !as_int ? f64 : is_minmax ? i32 : fn == "sum" ? i64 : f64;
        const bool f64_work = (work.id() == cudf::type_id::FLOAT64);

        // R accumulates sum()/mean() from +0, so all -0 operands give +0, where a fold from the
        // first operand gives -0: a double sum/mean starts from `first + 0`. An operand cast from
        // an integer is never -0.
        const bool from_plus_zero = f64_work && (fn == "sum" || fn == "mean");
        auto load = [&](int i) -> std::unique_ptr<cudf::column> {
            cudf::column_view c = arg(i);
            if (i == 0 && from_plus_zero && c.type().id() == cudf::type_id::FLOAT64) {
                // (one AST kernel: ~3x faster than binary_operation() with a scalar here)
                AstBuilder a;
                return cudf::compute_column(cudf::table_view({c}),
                                            a.op(AstBuilder::Op::ADD, a.col(0), a.lit(0.0)));
            }
            return cast_or_copy(c, work);
        };

        cudf::binary_operator fold_op = cudf::binary_operator::ADD;
        if (fn == "prod") fold_op = cudf::binary_operator::MUL;
        if (fn == "min") fold_op = cudf::binary_operator::NULL_MIN;
        if (fn == "max") fold_op = cudf::binary_operator::NULL_MAX;
        // what a NA operand counts as when na.rm = TRUE (min/max just skip it)
        std::unique_ptr<cudf::scalar> neutral;
        if (na_rm && !is_minmax && f64_work) {
            neutral = std::make_unique<cudf::numeric_scalar<double>>(fn == "prod" ? 1.0 : 0.0);
        } else if (na_rm && !is_minmax) {
            neutral = std::make_unique<cudf::numeric_scalar<int64_t>>(0);
        }

        std::vector<std::unique_ptr<cudf::column>> operands;  // kept for the validity AND
        std::unique_ptr<cudf::column> acc;
        std::unique_ptr<cudf::column> count;  // mean, na.rm = TRUE: non-NA operands per row
        std::unique_ptr<cudf::column> any_nan;  // FLOAT64 min/max, na.rm = FALSE: a NaN operand
        for (int i = 0; i < k; ++i) {
            auto x = load(i);
            if (is_minmax && !na_rm) {
                operands.push_back(std::make_unique<cudf::column>(x->view()));
            }
            if (f64_work && is_minmax && !na_rm) {
                // applied below; the fold itself must not see a NaN (NULL_MIN/NULL_MAX compare,
                // and a comparison with NaN depends on the operand order)
                auto nan_here = cudf::is_nan(x->view());
                any_nan = (i == 0) ? std::move(nan_here)
                                   : cudf::binary_operation(any_nan->view(), nan_here->view(),
                                                            cudf::binary_operator::LOGICAL_OR, bool8);
            }
            if (f64_work && (na_rm || is_minmax)) {
                // NaN as null, so the neutral fill, the mean's count and the fold skip it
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
            if (neutral) x = cudf::replace_nulls(x->view(), *neutral);
            acc = (i == 0) ? std::move(x)
                           : cudf::binary_operation(acc->view(), x->view(), fold_op, work);
        }

        // the flag of a double min() / max() without a value (see eval_ctx::rw_flags)
        const int no_value_flag = (fn == "min") ? 4 : 8;
        if (is_minmax && acc->size() == 0) {
            // zero rows: dplyr evaluates min()/max() once, on the empty group
            ctx.rw_flags |= as_int ? 4 * no_value_flag : no_value_flag;
        }

        if (fn == "mean") {
            acc = na_rm ? cudf::binary_operation(acc->view(), count->view(),
                                                 cudf::binary_operator::TRUE_DIV, f64)
                        : cudf::binary_operation(acc->view(), cudf::numeric_scalar<double>(k),
                                                 cudf::binary_operator::TRUE_DIV, f64);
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
        } else if (is_minmax && acc->null_count() > 0) {
            if (as_int) {
                ctx.rw_flags |= 2;
            } else {
                const double inf = std::numeric_limits<double>::infinity();
                ctx.rw_flags |= no_value_flag;
                acc = cudf::replace_nulls(acc->view(),
                                          cudf::numeric_scalar<double>(fn == "min" ? inf : -inf));
            }
        } else if (fn == "sum" && as_int) {
            if (leaves_r_int_range(acc->view())) ctx.rw_flags |= 1;
            acc = cudf::cast(acc->view(), i32);
        }
        return acc;
    }

    // is.nan(x): FALSE for an NA, and for every value of a non-floating column
    if (op == "is.nan") {
        cudf::column_view x_col = arg(0);
        if (x_col.type().id() == cudf::type_id::FLOAT64 ||
            x_col.type().id() == cudf::type_id::FLOAT32) {
            return valid_nan(x_col);
        }
        return cudf::make_column_from_scalar(cudf::numeric_scalar<bool>(false), x_col.size());
    }

    if (op == "nchar") {
        return as_type(cudf::strings::count_characters(cudf::strings_column_view(arg(0))), i32);
    }

    // substr(x, start0, stop0): 0-based, half-open and clamped by ir_parse_substr()
    if (op == "substr") {
        cudf::strings_column_view sv(arg(0));
        return cuplyr::slice_strings_range(sv, Rcpp::as<int32_t>(lit_value(1)),
                                           Rcpp::as<int32_t>(lit_value(2)));
    }

    if (op == "trimws") {
        cudf::strings_column_view sv(arg(0));
        const std::string which = Rcpp::as<std::string>(lit_value(1));
        return cudf::strings::strip(sv, which == "left"    ? cudf::strings::side_type::LEFT
                                        : which == "right" ? cudf::strings::side_type::RIGHT
                                                           : cudf::strings::side_type::BOTH);
    }

    // paste0() / paste(): args = [columns..., sep]. narep = "NA": R pastes an NA as the text "NA".
    if (op == "paste_cols") {
        const int n = args.size() - 1;
        std::vector<cudf::column_view> str_cols;
        std::vector<std::unique_ptr<cudf::column>> owned_broadcasts;
        for (int i = 0; i < n; ++i) {
            Rcpp::List a = args[i];
            if (ir_kind(a) == "lit") {
                owned_broadcasts.push_back(
                    cudf::make_column_from_scalar(*literal_scalar(a, "STRING"), ctx.num_rows()));
                str_cols.push_back(owned_broadcasts.back()->view());
            } else {
                str_cols.push_back(arg(i));
            }
        }
        return cudf::strings::concatenate(cudf::table_view(str_cols), cudf::string_scalar(lit_text(n)),
                                          cudf::string_scalar("NA"));
    }

    // grepl(x, pattern, fixed, run_pattern, dotall). `pattern` is as the user wrote it (explain()
    // prints it); a regex runs as `run_pattern`, translated by R/regex.R, with `dotall` saying
    // whether it needs DOTALL. An NA in x gives FALSE, as in R.
    if (op == "grepl") {
        cudf::strings_column_view sv(arg(0));
        std::unique_ptr<cudf::column> result;
        if (lit_flag(2)) {
            result = cudf::strings::contains(sv, cudf::string_scalar(lit_text(1)));
        } else {
            auto prog = cudf::strings::regex_program::create(lit_text(3), r_regex_flags(lit_flag(4)));
            result = cudf::strings::contains_re(sv, *prog);
        }
        return cudf::replace_nulls(result->view(), cudf::numeric_scalar<bool>(false));
    }

    // sub() / gsub()(x, pattern, replacement, fixed, run_pattern, run_replacement, dotall): as
    // grepl(), and `run_replacement` has its escapes resolved. sub() replaces the first match only.
    if (op == "sub" || op == "gsub") {
        cudf::strings_column_view sv(arg(0));
        const bool first_only = op == "sub";
        if (lit_flag(3)) {
            return cudf::strings::replace(sv, cudf::string_scalar(lit_text(1)),
                                          cudf::string_scalar(lit_text(2)), first_only ? 1 : -1);
        }
        auto prog = cudf::strings::regex_program::create(lit_text(4), r_regex_flags(lit_flag(6)));
        std::optional<cudf::size_type> max_count;
        if (first_only) max_count = 1;
        return cudf::strings::replace_re(sv, *prog, cudf::string_scalar(lit_text(5)), max_count);
    }

    // (an NA stays NA, as in R)
    if (op == "starts_with" || op == "ends_with") {
        cudf::strings_column_view sv(arg(0));
        cudf::string_scalar target(lit_text(1));
        return (op == "starts_with") ? cudf::strings::starts_with(sv, target)
                                      : cudf::strings::ends_with(sv, target);
    }

    if (op == "quarter") return as_type(cudf::datetime::extract_quarter(arg(0)), i32);
    if (op == "yday") return as_type(cudf::datetime::day_of_year(arg(0)), i32);

    static const std::map<std::string, cudf::datetime::datetime_component> components = {
        {"year", cudf::datetime::datetime_component::YEAR},
        {"month", cudf::datetime::datetime_component::MONTH},
        {"day", cudf::datetime::datetime_component::DAY},
        {"hour", cudf::datetime::datetime_component::HOUR},
        {"minute", cudf::datetime::datetime_component::MINUTE},
        {"second", cudf::datetime::datetime_component::SECOND},
        {"wday", cudf::datetime::datetime_component::WEEKDAY},
    };
    auto component = components.find(op);
    if (component != components.end()) {
        auto result = as_type(cudf::datetime::extract_datetime_component(arg(0), component->second), i32);
        if (op != "wday") return result;
        // cudf's WEEKDAY is Mon = 1..Sun = 7, lubridate's wday() Sun = 1..Sat = 7 with its
        // default week start, the only one ir_parse_lubridate_accessor() sends here
        auto from_sunday = cudf::binary_operation(result->view(), cudf::numeric_scalar<int32_t>(7),
                                                  cudf::binary_operator::PYMOD, i32);
        return cudf::binary_operation(from_sunday->view(), cudf::numeric_scalar<int32_t>(1),
                                      cudf::binary_operator::ADD, i32);
    }

    // if_else(cond, yes, no[, missing])
    if (op == "if_else") {
        cudf::size_type cond_idx = materialize(args[0], ctx);
        cudf::column_view cond_col = ctx.cols[cond_idx];
        if (cond_col.type().id() != cudf::type_id::BOOL8) {
            Rcpp::stop("if_else(): `condition` must be logical, not %s",
                       expr_type_to_str(cond_col.type()).c_str());
        }

        const cudf::data_type target = resolve_static_type(node, ctx);
        select_operand yes = make_select_operand(args[1], target, ctx);
        select_operand no = make_select_operand(args[2], target, ctx);
        auto base = select_rows(cond_col, yes, no);

        // An NA condition gives NA (or `missing`), where the line above took `no`.
        cudf::ast::column_reference cond_ref(cond_idx);
        cudf::ast::operation is_null_op(cudf::ast::ast_operator::IS_NULL, cond_ref);
        auto is_null_mask = cudf::compute_column(ctx.view(), is_null_op);
        select_operand missing;
        if (args.size() == 4) missing = make_select_operand(args[3], target, ctx);
        else missing.scalar = build_scalar(expr_type_to_str(target), R_NilValue, true);
        return select_rows(is_null_mask->view(), missing, {nullptr, base->view()});
    }

    // case_when(cond1 ~ val1, ..., condN ~ valN, default)
    if (op == "case_when") {
        const cudf::data_type target = resolve_static_type(node, ctx);
        cudf::column_view acc = ctx.cols[materialize_as(args[args.size() - 1], target, ctx)];
        return fold_clauses(ctx, target, acc, args, 0, "case_when()");
    }

    // coalesce(...): replace_nulls() folded from the left
    if (op == "coalesce") {
        const cudf::data_type target = resolve_static_type(node, ctx);

        // NaN is missing in every argument (vec_detect_missing()), so where all of them are
        // missing the result is NA, not NaN.
        auto value_as_column = [&](Rcpp::List a) -> cudf::column_view {
            const bool is_lit = ir_kind(a) == "lit";
            if (is_lit && ir_lit_is_nan(a)) a = ir_as_na(a);
            cudf::size_type idx = materialize_as(a, target, ctx);
            return ctx.cols[is_lit ? idx : ctx.nan_as_null(idx)];
        };

        cudf::column_view acc = value_as_column(args[0]);
        std::unique_ptr<cudf::column> result;
        for (int i = 1; i < args.size(); ++i) {
            cudf::column_view next = value_as_column(args[i]);
            result = cudf::replace_nulls(acc, next);
            acc = result->view();
        }
        if (!result) return std::make_unique<cudf::column>(acc);  // one argument
        return result;
    }

    // na_if(x, y): NA wherever x == y. Keeps x's type; y is cast to it for the comparison.
    if (op == "na_if") {
        cudf::column_view x_col = arg(0);
        const std::string x_type = expr_type_to_str(x_col.type());
        Rcpp::List y_node = args[1];

        // It compares with vec_equal(na_equal = TRUE), where NaN equals NaN (and not NA), so for a
        // double x the IEEE EQUAL is OR-ed with "both are a valid NaN".
        const bool x_float = x_col.type().id() == cudf::type_id::FLOAT64;
        std::unique_ptr<cudf::column> mask;
        if (ir_kind(y_node) == "lit") {
            mask = x_float && ir_lit_is_nan(y_node)
                       ? valid_nan(x_col)
                       : cudf::binary_operation(x_col, *literal_scalar(y_node, x_type),
                                                cudf::binary_operator::EQUAL, bool8);
        } else {
            cudf::column_view y_col = ctx.cols[materialize_as(y_node, x_col.type(), ctx)];
            mask = cudf::binary_operation(x_col, y_col, cudf::binary_operator::EQUAL, bool8);
            if (x_float) {
                auto both_nan = cudf::binary_operation(valid_nan(x_col)->view(), valid_nan(y_col)->view(),
                                                       cudf::binary_operator::LOGICAL_AND, bool8);
                mask = cudf::binary_operation(mask->view(), both_nan->view(),
                                              cudf::binary_operator::NULL_LOGICAL_OR, bool8);
            }
        }

        // (a null mask, an NA on either side, keeps x)
        return cudf::copy_if_else(*build_scalar(x_type, R_NilValue, true), x_col, mask->view());
    }

    // replace_when(x, cond_1, val_1, ..., cond_N, val_N), and replace_values() (whose conditions
    // are `x %in% old_values_i`): case_when() with x as the default and x's type as the target.
    if (op == "replace_when") {
        const cudf::data_type target = resolve_static_type(node, ctx);
        cudf::column_view acc = ctx.cols[materialize_as(args[0], target, ctx)];
        return fold_clauses(ctx, target, acc, args, 1, "replace_when()/replace_values()");
    }

    // a comparison of strings (any other comparison is an AST op)
    if (ir_op_is_comparison(op)) {
        Rcpp::List lhs_node = args[0];
        Rcpp::List rhs_node = args[1];
        cudf::binary_operator bop = get_compare_op(op);
        const bool lhs_is_lit = ir_kind(lhs_node) == "lit";
        const bool rhs_is_lit = ir_kind(rhs_node) == "lit";

        if (lhs_is_lit && rhs_is_lit) {
            Rcpp::stop("Both operands of a string comparison were literals; this should have been constant-folded on the R side.");
        }
        if (rhs_is_lit) {
            return cudf::binary_operation(arg(0), *literal_scalar(rhs_node, "STRING"), bop, bool8);
        }
        if (lhs_is_lit) {
            return cudf::binary_operation(*literal_scalar(lhs_node, "STRING"), arg(1), bop, bool8);
        }
        cudf::column_view lhs = arg(0);
        cudf::column_view rhs = arg(1);
        return cudf::binary_operation(lhs, rhs, bop, bool8);
    }

    Rcpp::stop("No handler implemented for op: %s", op.c_str());
}

// Evaluates a call and pushes its value.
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
        AstBuilder b;
        eval_ctx::ast_cols refs;
        ctx.ast_refs = &refs;  // (the guard above puts the outer one back)
        auto const& root = build_ast(node, b, ctx);
        ctx.ast_refs = nullptr;
        return ctx.push(cudf::compute_column(ctx.ast_refs_view(refs), root));
    }
    if (checked_int_kind(op, node, ctx) == 1) return materialize_checked(node, ctx);
    return ctx.push(apply_handler(node, ctx));
}

// The index in ctx.cols of `node`'s value: a column's own index, a literal broadcast to a full
// column, or a call computed and pushed.
inline cudf::size_type materialize(Rcpp::List node, eval_ctx& ctx) {
    std::string kind = ir_kind(node);

    if (kind == "col") {
        return Rcpp::as<cudf::size_type>(node["index"]);
    }

    if (kind == "lit") {
        SEXP type_sexp = node["type"];
        auto s = literal_scalar(node, Rf_isNull(type_sexp) ? "FLOAT64" : Rcpp::as<std::string>(type_sexp));
        return ctx.push(cudf::make_column_from_scalar(*s, ctx.num_rows()));
    }

    // kind == "call"
    // a subtree the marking pass found repeated is evaluated once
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

// materialize() for a top-level expression, whose value always gets a fresh slot, a bare column
// included: gpu_mutate_expr() takes each dot's result from its own slot. `alias_ok`: a bare column
// may share the source instead of copying it.
inline cudf::size_type materialize_top_level(Rcpp::List node, eval_ctx& ctx,
                                             bool alias_ok = false) {
    if (ir_kind(node) == "col") {
        int idx = Rcpp::as<int>(node["index"]);
        if (alias_ok) return ctx.push_alias(idx);
        return ctx.push(std::make_unique<cudf::column>(ctx.cols[idx]));
    }
    return materialize(node, ctx);
}

} // namespace cuplyr

#endif // CUPLYR_EXPR_EVAL_HPP
