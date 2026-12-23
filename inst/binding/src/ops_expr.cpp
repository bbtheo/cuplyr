// ops_expr.cpp: the entry points of the expression evaluator (expr_eval.hpp). The IR
// arrives bound: ir_bind() gave every `col` node its 0-based column index.
#include "cuplyr_compat.hpp"
#include "expr_cse.hpp"
#include "expr_eval.hpp"
#include "gpu_table.hpp"

#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <Rcpp.h>

using namespace Rcpp;

// R binds a column made by expression k of a mutate() to index n_input + k, as if every
// expression left exactly one column behind. An evaluation can push scratch columns before
// its result (a nested %in%, if_else(), case_when() or column cast), so the indices of the
// later expressions are mapped here to the slots the results really landed in
// (`logical_to_real`). Returns a new tree: the R side still holds `node`.
static Rcpp::List remap_virtual_col_indices(Rcpp::List node,
                                             int n_input,
                                             const std::vector<cudf::size_type>& logical_to_real) {
    using namespace cuplyr;
    std::string kind = ir_kind(node);

    if (kind == "lit") {
        return node;
    }

    if (kind == "col") {
        int idx = Rcpp::as<int>(node["index"]);
        if (idx >= n_input) {
            size_t logical_k = static_cast<size_t>(idx - n_input);
            if (logical_k < logical_to_real.size()) {
                Rcpp::List remapped = Rcpp::clone(node);
                remapped["index"] = logical_to_real[logical_k];
                return remapped;
            }
        }
        return node;
    }

    // kind == "call": remap every argument recursively.
    Rcpp::List args = node["args"];
    Rcpp::List new_args(args.size());
    for (int i = 0; i < args.size(); ++i) {
        new_args[i] = remap_virtual_col_indices(args[i], n_input, logical_to_real);
    }
    Rcpp::List new_node = Rcpp::clone(node);
    new_node["args"] = new_args;
    return new_node;
}

// Attaches what the evaluation has to tell R to the result pointer: "int_overflow" (a
// checked integer +, -, * became NA), "ts_out_of_range" and "rw_flags" (see eval_ctx). The R
// side signals the warnings: one turned into an error by options(warn = 2) would longjmp
// past C++ destructors here.
static SEXP finish_expr_result(SEXP out, cuplyr::eval_ctx const& ctx) {
    Rcpp::Shield<SEXP> keep(out);
    auto set_flag = [&](const char* name, SEXP value) {
        Rcpp::Shield<SEXP> keep_value(value);
        Rf_setAttrib(out, Rf_install(name), value);
    };
    if (ctx.int_overflow) set_flag("int_overflow", Rf_ScalarLogical(TRUE));
    if (ctx.ts_out_of_range) set_flag("ts_out_of_range", Rf_ScalarLogical(TRUE));
    if (ctx.rw_flags != 0) set_flag("rw_flags", Rf_ScalarInteger(ctx.rw_flags));
    return out;
}

// Hands the trees marked by expr_cse.hpp to the context of their evaluation (the caller
// keeps `marked` alive). Returns whether any subtree is tagged: marking returns its input
// when nothing repeats.
static bool cse_begin(cuplyr::eval_ctx& ctx, Rcpp::List const& marked, SEXP unmarked, bool single) {
    ctx.cse_on = SEXP(marked) != unmarked;
    if (ctx.cse_on) {
        ctx.cse_roots = marked;
        ctx.cse_single = single;
    }
    return ctx.cse_on;
}

// Test hook: how many times a memoized common subexpression was reused, cumulative over the
// session.
// [[Rcpp::export]]
double gpu_cse_reuse_count() {
    return cuplyr::cse_reuse_counter();
}

// Measurement hook: switches the memo off (nothing is tagged) to time a build without it.
// Returns the previous setting.
// [[Rcpp::export]]
bool gpu_cse_enable(bool on) {
    bool& flag = cuplyr::cse::enabled();
    bool previous = flag;
    flag = on;
    return previous;
}

// Test hook: compiles a translated R regex on the host with the flags of the grepl/sub/gsub
// handlers and reports libcudf's literal fast path for it. No kernel runs; libcudf's compile
// does, so only call it with patterns R/regex.R admits.
// [[Rcpp::export]]
Rcpp::List gpu_regex_fast_path(SEXP pattern, bool dotall) {
    auto prog = cudf::strings::regex_program::create(cuplyr::r_scalar_utf8(pattern),
                                                     cuplyr::r_regex_flags(dotall));
    auto [kind, literal] = prog->get_literal_fast_path();
    std::string kind_name = "NONE";
    switch (kind) {
        case cudf::strings::literal_fast_path::LITERAL_ONLY: kind_name = "LITERAL_ONLY"; break;
        case cudf::strings::literal_fast_path::STARTS_WITH: kind_name = "STARTS_WITH"; break;
        case cudf::strings::literal_fast_path::ENDS_WITH: kind_name = "ENDS_WITH"; break;
        default: break;
    }
    Rcpp::CharacterVector lit(1);
    lit[0] = Rf_mkCharCE(literal.c_str(), CE_UTF8);
    return Rcpp::List::create(
        Rcpp::Named("kind") = kind_name,
        Rcpp::Named("literal") = lit,
        Rcpp::Named("dotall") = prog->flags() == cudf::strings::regex_flags::DOTALL,
        Rcpp::Named("instructions") = prog->instructions_count());
}

// [[Rcpp::export]]
SEXP gpu_compute_column(SEXP xptr, Rcpp::List ir) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    eval_ctx ctx;
    ctx.cols.assign(view.begin(), view.end());

    Rcpp::List marked = cse::mark_one(ir);
    cse_begin(ctx, marked, ir, /*single=*/true);
    // (materialize_top_level() always pushes a fresh entry, never an alias of an input)
    cudf::size_type idx = materialize_top_level(marked, ctx);
    size_t owned_idx = static_cast<size_t>(idx - view.num_columns());
    if (!ctx.owned[owned_idx]) {
        Rcpp::stop("internal: top-level result is a NaN-as-null view, not an owned column");
    }

    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(std::move(ctx.owned[owned_idx]));
    return finish_expr_result(make_gpu_table_xptr(std::make_unique<cudf::table>(std::move(cols))), ctx);
}

// [[Rcpp::export]]
SEXP gpu_filter_expr(SEXP xptr, Rcpp::List ir) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    eval_ctx ctx;
    ctx.cols.assign(view.begin(), view.end());

    Rcpp::List marked = cse::mark_one(ir);
    cse_begin(ctx, marked, ir, /*single=*/true);
    cudf::size_type idx = materialize(marked, ctx);
    cudf::column_view mask = ctx.cols[idx];

    if (mask.type().id() != cudf::type_id::BOOL8) {
        Rcpp::stop("filter() expressions must be logical");
    }

    return finish_expr_result(make_gpu_table_xptr(cuplyr::apply_retention_mask(view, mask)), ctx);
}

// [[Rcpp::export]]
SEXP gpu_mutate_expr(SEXP xptr,
                     Rcpp::List exprs,
                     Rcpp::CharacterVector out_names,
                     Rcpp::CharacterVector out_types,
                     Rcpp::CharacterVector input_names) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    int n_input = view.num_columns();
    int n_expr = exprs.size();

    if (out_names.size() != n_expr || out_types.size() != n_expr) {
        Rcpp::stop("gpu_mutate_expr: exprs/out_names/out_types must have the same length");
    }
    if (input_names.size() != n_input) {
        Rcpp::stop("gpu_mutate_expr: input_names must have one entry per input column");
    }

    eval_ctx ctx;
    ctx.cols.assign(view.begin(), view.end());

    std::map<std::string, cudf::size_type> output_col_indices;
    std::vector<cudf::size_type> logical_to_real;   // see remap_virtual_col_indices()
    logical_to_real.reserve(static_cast<size_t>(n_expr));

    // The indices in `marked` bind the input columns and then the expressions' results, whose
    // types are the declared ones (each result is cast to its own below).
    Rcpp::List marked = cse::mark_list(exprs);
    if (cse_begin(ctx, marked, exprs, /*single=*/false)) {
        ctx.cse_types.reserve(static_cast<size_t>(n_input + n_expr));
        for (int i = 0; i < n_input; ++i) ctx.cse_types.push_back(view.column(i).type());
        for (int i = 0; i < n_expr; ++i) {
            ctx.cse_types.push_back(expr_type_from_str(Rcpp::as<std::string>(out_types[i])));
        }
    }

    for (int i = 0; i < n_expr; ++i) {
        Rcpp::List node = remap_virtual_col_indices(marked[i], n_input, logical_to_real);
        cudf::size_type idx = materialize_top_level(node, ctx, /*alias_ok=*/true);

        // The R schema is authoritative: a result of another type is cast to it.
        cudf::data_type want = expr_type_from_str(Rcpp::as<std::string>(out_types[i]));
        if (ctx.cols[idx].type().id() != want.id()) {
            idx = ctx.push(cudf::cast(ctx.cols[idx], want));
        }

        logical_to_real.push_back(idx);
        output_col_indices[Rcpp::as<std::string>(out_names[i])] = idx;
    }

    // Replaced columns keep their position, new ones follow. Columns are shared, never
    // copied: an unmodified input (or a bare copy of one, `a = x`) shares the input table's
    // column, and a computed slot moves into one shared pointer, whatever number of names
    // end up on it.
    std::map<size_t, SharedColumn> taken;
    auto take_col = [&](cudf::size_type idx) -> SharedColumn {
        for (auto a = ctx.alias_of.find(idx); a != ctx.alias_of.end();
             a = ctx.alias_of.find(idx)) {
            idx = a->second;
        }
        if (idx < n_input) {
            return get_shared_column(ptr, idx);
        }
        size_t owned_idx = static_cast<size_t>(idx - n_input);
        auto hit = taken.find(owned_idx);
        if (hit != taken.end()) return hit->second;
        if (!ctx.owned[owned_idx]) {
            Rcpp::stop("internal: mutate result is a NaN-as-null view, not an owned column");
        }
        SharedColumn col = share_column(std::move(ctx.owned[owned_idx]));
        taken[owned_idx] = col;
        return col;
    };

    std::vector<SharedColumn> final_columns;
    final_columns.reserve(static_cast<size_t>(n_input + n_expr));
    std::set<std::string> added;

    for (int i = 0; i < n_input; ++i) {
        std::string name = Rcpp::as<std::string>(input_names[i]);
        auto it = output_col_indices.find(name);
        if (it != output_col_indices.end()) {
            final_columns.push_back(take_col(it->second));
            added.insert(name);
        } else {
            final_columns.push_back(get_shared_column(ptr, i));
        }
    }

    for (int i = 0; i < n_expr; ++i) {
        std::string name = Rcpp::as<std::string>(out_names[i]);
        if (!added.count(name)) {
            final_columns.push_back(take_col(output_col_indices[name]));
            added.insert(name);
        }
    }

    return finish_expr_result(make_gpu_table_xptr(std::move(final_columns)), ctx);
}
