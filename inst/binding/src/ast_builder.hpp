// ast_builder.hpp
#ifndef CUPLYR_AST_BUILDER_HPP
#define CUPLYR_AST_BUILDER_HPP

#include <variant>  // libcudf 26.10's cudf/ast/expressions.hpp uses std::variant without including it
#include <cudf/ast/expressions.hpp>
#include <cudf/scalar/scalar.hpp>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace cuplyr {

// A libcudf AST with the literals it points at kept alive next to it. A node used twice
// is evaluated twice (the AST has no common subexpressions), so a value needed more than
// once and costing more than a few operations belongs in a column of its own.
struct AstBuilder {
    using Expr = cudf::ast::expression;
    using Op = cudf::ast::ast_operator;

    cudf::ast::tree tree;
    std::vector<std::unique_ptr<cudf::scalar>> scalars;

    const Expr& col(cudf::size_type i) { return tree.emplace<cudf::ast::column_reference>(i); }

    // `s` (some typed scalar class) as a literal.
    template <typename S>
    const Expr& literal(std::unique_ptr<S> s) {
        const Expr& out = tree.emplace<cudf::ast::literal>(*s);
        scalars.push_back(std::move(s));
        return out;
    }
    const Expr& lit(double v) { return literal(std::make_unique<cudf::numeric_scalar<double>>(v)); }
    const Expr& ilit(int32_t v) { return literal(std::make_unique<cudf::numeric_scalar<int32_t>>(v)); }
    const Expr& llit(int64_t v) { return literal(std::make_unique<cudf::numeric_scalar<int64_t>>(v)); }

    const Expr& op(Op o, const Expr& a) { return tree.emplace<cudf::ast::operation>(o, a); }
    const Expr& op(Op o, const Expr& a, const Expr& b) {
        return tree.emplace<cudf::ast::operation>(o, a, b);
    }
    const Expr& to_f64(const Expr& a) { return op(Op::CAST_TO_FLOAT64, a); }
};

} // namespace cuplyr

#endif // CUPLYR_AST_BUILDER_HPP
