// CSV read on the GPU. R/io-csv.R owns the semantics (the scan record, type
// guessing, every error and warning); this file is the libcudf glue.
//
// libcudf's read_csv() only finds the fields: every column is read as STRING, and
// readr's own rules are applied on the GPU, column by column (clean_text(),
// null_na(), convert_text()). The conversions are written here, not taken from
// libcudf's typed parse, because readr's differ from it in ways a column of data
// shows: its doubles are not correctly rounded (to_double()), a text with a stray
// character is NA where libcudf may keep a prefix, a logical takes readr's
// spellings only, a date is YYYY-MM-DD or YYYY/MM/DD with a day that exists.
//
// A conversion does the common case in a few kernels and sends only the rows that miss it
// down a general path: doubles and integers by what libcudf's own parse gets right, date-times
// by the shape of their first text. Every fast path is exact: a row it does not know goes on.
// A column is converted a slice of rows at a time, which bounds its memory.
//
// An eager read that guesses types parses the file once: gpu_csv_sample() hands the text it
// parsed back (`keep`), and gpu_csv_convert() converts it. A lazy table parses twice, at the
// guess and when the plan runs.
//
// C++ never raises a condition R classifies: what R must report (a value that
// could not be converted) is counted in attributes on the returned pointer and R
// warns. libcudf's own exceptions pass through as C++ errors and R maps them.

#include "cuplyr_compat.hpp"
#include <variant>  // libcudf 26.10's cudf/ast/expressions.hpp uses std::variant without including it
#include "ast_builder.hpp"
#include "column_utils.hpp"
#include "gpu_table.hpp"
#include "io_common.hpp"
#include "ops_common.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/csv.hpp>
#include <cudf/io/types.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/aggregation.hpp>
#include <cudf/replace.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/char_types/char_types.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/convert/convert_datetime.hpp>
#include <cudf/strings/convert/convert_floats.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/strings/findall.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/padding.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/replace.hpp>
#include <cudf/strings/replace_re.hpp>
#include <cudf/strings/slice.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/strip.hpp>
#include <cudf/strings/translate.hpp>
#include <cudf/table/table.hpp>
#include <cudf/wrappers/durations.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/span.hpp>

#include <Rcpp.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <vector>

using namespace Rcpp;
using cuplyr::utf8_vector;

namespace {

using ColPtr = std::unique_ptr<cudf::column>;
using Op = cudf::binary_operator;
using cuplyr::AstBuilder;
using AstOp = AstBuilder::Op;
using AstExpr = AstBuilder::Expr;

cudf::data_type dt(cudf::type_id id) { return cudf::data_type{id}; }

// `a <op> b` as a column of type `out`; `b` is a column or a scalar.
template <typename B>
ColPtr binop(const cudf::column_view& a, Op op, const B& b, cudf::type_id out) {
    return cudf::binary_operation(a, b, op, dt(out));
}

template <typename B>
ColPtr int32_op(const cudf::column_view& a, Op op, const B& b) {
    return binop(a, op, b, cudf::type_id::INT32);
}

// A BOOL8 column with null as false.
ColPtr no_nulls(ColPtr b) {
    if (!b->has_nulls()) return b;
    return cudf::replace_nulls(b->view(), cudf::numeric_scalar<bool>(false));
}

// `a <op> b` as BOOL8, false where either is null.
template <typename B>
ColPtr compare(const cudf::column_view& a, Op op, const B& b) {
    return no_nulls(binop(a, op, b, cudf::type_id::BOOL8));
}

cudf::numeric_scalar<int32_t> i32scalar(int32_t v) { return cudf::numeric_scalar<int32_t>(v); }
cudf::numeric_scalar<int64_t> iscalar(int64_t v) { return cudf::numeric_scalar<int64_t>(v); }

ColPtr cast(const cudf::column_view& c, cudf::type_id id) { return cudf::cast(c, dt(id)); }

// `yes` where `mask` is true, else `no` (columns or scalars of one type).
template <typename Yes, typename No>
ColPtr pick(const Yes& yes, const No& no, const cudf::column_view& mask) {
    return cudf::copy_if_else(yes, no, mask);
}

cudf::column_view rows_view(const cudf::column_view& c, int64_t from, int64_t to) {
    return cudf::slice(c, std::vector<cudf::size_type>{static_cast<cudf::size_type>(from),
                                                       static_cast<cudf::size_type>(to)})[0];
}

// The column with its null mask set to `valid` (a null `valid` row is null).
void set_valid(cudf::column& col, const cudf::column_view& valid) {
    auto mask = cudf::bools_to_mask(valid);
    col.set_null_mask(std::move(*mask.first), mask.second);
}

// Rows of `strs` that match `pattern` (an anchored regex); a null row is false.
ColPtr matches(const cudf::column_view& strs, const std::string& pattern) {
    auto prog = cudf::strings::regex_program::create(pattern);
    return no_nulls(cudf::strings::matches_re(cudf::strings_column_view(strs), *prog));
}

// A BOOL8 column of `n` identical values.
ColPtr all_bool(cudf::size_type n, bool v) {
    return cudf::make_column_from_scalar(cudf::numeric_scalar<bool>(v), n);
}

ColPtr land(const cudf::column_view& a, const cudf::column_view& b) {
    return binop(a, Op::LOGICAL_AND, b, cudf::type_id::BOOL8);
}

ColPtr lor(const cudf::column_view& a, const cudf::column_view& b) {
    return binop(a, Op::LOGICAL_OR, b, cudf::type_id::BOOL8);
}

// ---- Cleaning: trim, then the `na` strings ----

// readr (vroom) trims spaces and tabs around a field, a quoted one too.
ColPtr trim_ws(const cudf::column_view& strs) {
    return cudf::strings::strip(cudf::strings_column_view(strs), cudf::strings::side_type::BOTH,
                                cudf::string_scalar(" \t"));
}

// Is the text of column 0 one of `texts` (at least one)? One expression, so one kernel
// however many texts there are.
const AstExpr& text_in(AstBuilder& b, const std::vector<std::string>& texts) {
    const AstExpr* any = nullptr;
    for (const auto& s : texts) {
        const auto& hit = b.op(AstOp::EQUAL, b.col(0), b.literal(std::make_unique<cudf::string_scalar>(s)));
        any = any ? &b.op(AstOp::LOGICAL_OR, *any, hit) : &hit;
    }
    return *any;
}

// `strs` (trimmed, no nulls) with a null wherever the text is one of `na`.
ColPtr null_na(ColPtr strs, const std::vector<std::string>& na) {
    if (na.empty()) return strs;
    AstBuilder b;
    const auto& is_na = text_in(b, na);
    auto keep = cudf::compute_column(cudf::table_view({strs->view()}), b.op(AstOp::NOT, is_na));
    set_valid(*strs, keep->view());
    return strs;
}

// Conversions: the text of a column (trimmed, null where it is an `na` string)
// to the type R asked for. A text that is not of that type gives null.

ColPtr not_(const cudf::column_view& b) { return cudf::unary_operation(b, cudf::unary_operator::NOT); }

// A copy of the strings column `c`, null as "".
ColPtr fill_empty(const cudf::column_view& c) {
    if (!c.has_nulls()) return std::make_unique<cudf::column>(c);
    return cudf::replace_nulls(c, cudf::string_scalar(""));
}

// Does `txt` hold the text `s`?
ColPtr equals(const cudf::column_view& txt, const std::string& s) {
    return compare(txt, Op::EQUAL, cudf::string_scalar(s));
}

struct Converted {
    ColPtr col;
    int64_t bad = 0;       // a text that is not of the type: null here
    int64_t int_over = 0;  // an integer text outside the type's range: null here
};

int64_t valid_count(const cudf::column_view& c) { return c.size() - c.null_count(); }

// `col` with the rows where `ok` is false made null. `ok` is true only where `txt` has a value.
Converted finish(ColPtr col, const cudf::column_view& txt, const cudf::column_view& ok) {
    Converted out;
    set_valid(*col, ok);
    out.bad = valid_count(txt) - valid_count(col->view());
    out.col = std::move(col);
    return out;
}

// readr: T t True TRUE true F f False FALSE false, and 1 / 0.
Converted to_logical(const cudf::column_view& txt) {
    AstBuilder b;
    const auto& is_true = text_in(b, {"T", "t", "True", "TRUE", "true", "1"});
    auto yes = cudf::compute_column(cudf::table_view({txt}), is_true);
    // (ok: true, or false; the true texts are not compared again)
    AstBuilder f;
    const auto& is_false = text_in(f, {"F", "f", "False", "FALSE", "false", "0"});
    auto ok = cudf::compute_column(cudf::table_view({txt, yes->view()}), f.op(AstOp::LOGICAL_OR, f.col(1), is_false));
    return finish(std::move(yes), txt, ok->view());
}

// The number of true rows of `b` (no nulls).
int64_t count_true(const cudf::column_view& b) {
    if (b.size() == 0) return 0;
    auto n = cudf::reduce(b, *cudf::make_sum_aggregation<cudf::reduce_aggregation>(), dt(cudf::type_id::INT64));
    return static_cast<cudf::numeric_scalar<int64_t>*>(n.get())->value();
}

// The first true row of `b` (no nulls), or `b.size()` when none is.
cudf::size_type first_true(const cudf::column_view& b) {
    const auto n = b.size();
    if (n == 0) return 0;
    auto at = pick(cudf::sequence(n, i32scalar(0))->view(), i32scalar(n), b);
    auto lo = cudf::reduce(at->view(), *cudf::make_min_aggregation<cudf::reduce_aggregation>(), dt(cudf::type_id::INT32));
    return static_cast<cudf::numeric_scalar<int32_t>*>(lo.get())->value();
}

// readr's integer, of any text: [-]digits that fit R's integer (INT32 without its NA, INT_MIN),
// or with `wide` (integer64) INT64 without its NA. vroom's integer parser reads a lone "-" as 0.
// The general path: several passes, and a regex.
Converted integer_any(const cudf::column_view& in, bool wide) {
    ColPtr minus_zero;
    if (!wide) minus_zero = pick(cudf::string_scalar("0"), in, equals(in, "-")->view());
    const cudf::column_view txt = wide ? in : minus_zero->view();
    auto shape = matches(txt, "^-?[0-9]+$");
    auto fits = no_nulls(cudf::strings::is_integer(cudf::strings_column_view(txt), dt(cudf::type_id::INT64)));
    auto parsable = land(shape->view(), fits->view());
    // (a text that doesn't parse is replaced by "0", so that the parse sees digits only)
    auto safe = pick(txt, cudf::string_scalar("0"), parsable->view());
    auto v = cudf::strings::to_integers(cudf::strings_column_view(safe->view()), dt(cudf::type_id::INT64));
    ColPtr in_range;
    if (wide) {
        in_range = compare(v->view(), Op::NOT_EQUAL, iscalar(std::numeric_limits<int64_t>::min()));
    } else {
        auto lo = compare(v->view(), Op::GREATER_EQUAL, iscalar(-2147483647));
        auto hi = compare(v->view(), Op::LESS_EQUAL, iscalar(2147483647));
        in_range = land(lo->view(), hi->view());
    }
    auto ok = land(parsable->view(), in_range->view());
    // a whole number that R (or the INT64) cannot hold is counted apart from a text that is no number
    auto over = land(shape->view(), not_(ok->view())->view());
    auto out = finish(wide ? std::move(v) : cast(v->view(), cudf::type_id::INT32), txt, ok->view());
    out.int_over = count_true(over->view());
    return out;
}

// readr's integer. An ordinary integer, an optional "-" and then 1 to 9 digits (18 for
// `wide`), is in range whatever its digits, and libcudf's to_integers() reads it as readr
// does (leading zeros too): those rows are taken from one pass over the column. A text
// outside that class ("+5", "-", a number past 9 digits, a stray character) goes through
// integer_any(), which tells a number too large from a text that is no number.
Converted to_integer(const cudf::column_view& txt, bool wide) {
    const cudf::strings_column_view sv(txt);
    auto value = cudf::strings::to_integers(sv, dt(cudf::type_id::INT64));
    // (is_integer() takes a "+" and a lone "-" too, so those are looked at apart)
    auto is_int = no_nulls(cudf::strings::is_integer(sv, dt(cudf::type_id::INT64)));
    auto plus = no_nulls(cudf::strings::starts_with(sv, cudf::string_scalar("+")));
    auto minus = no_nulls(cudf::strings::starts_with(sv, cudf::string_scalar("-")));
    auto bytes = cudf::strings::count_bytes(sv);
    AstBuilder a;
    const auto& digits = a.op(AstOp::SUB, a.op(AstOp::CAST_TO_INT64, a.col(2)), a.op(AstOp::CAST_TO_INT64, a.col(1)));
    const auto& ordinary = a.op(AstOp::LOGICAL_AND, a.op(AstOp::GREATER_EQUAL, digits, a.llit(1)),
                                a.op(AstOp::LESS_EQUAL, digits, a.llit(wide ? 18 : 9)));
    const auto& fast = a.op(AstOp::LOGICAL_AND, a.op(AstOp::LOGICAL_AND, a.col(0), a.op(AstOp::NOT, a.col(3))), ordinary);
    auto known = no_nulls(cudf::compute_column(cudf::table_view({is_int->view(), minus->view(), bytes->view(), plus->view()}), fast));

    Converted out;
    out.col = wide ? std::move(value) : cast(value->view(), cudf::type_id::INT32);
    if (valid_count(txt) == count_true(known->view())) return out;
    // the rows left, with their text, through the general path
    auto rest = not_(known->view());
    if (txt.has_nulls()) rest = land(rest->view(), cudf::is_valid(txt)->view());
    auto rows = cuplyr::apply_retention_mask(cudf::table_view({txt}), rest->view());
    auto conv = integer_any(rows->view().column(0), wide);
    conv.col = std::move(cudf::boolean_mask_scatter(cudf::table_view({conv.col->view()}), cudf::table_view({out.col->view()}),
                                                    rest->view())->release()[0]);
    return conv;
}

ColPtr i32_const(cudf::size_type n, int32_t v) {
    return cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>(v), n);
}

// ---- Doubles: readr's own arithmetic ----

// vroom's bsd_strtod(), the parser behind readr's doubles, on the GPU column by column. It is not
// correctly rounded: it reads at most 18 digits (zeros in front count) as two integers of 9, makes
// `1e9 * frac1 + frac2` in double and multiplies or divides by a power of ten that is a product of
// binary powers, so the value of a text with many digits can differ in the last bits from the nearest
// double. That sum is exact until its one rounding (1e9 is 2^9 times a 21-bit number, frac1 has 30
// bits), so it is the integer of the 18 digits, cast from INT64; the power depends on the exponent
// alone and is looked up in a table built the way vroom builds it. vroom's quirks are kept: an
// exponent over 307 is clamped to 307 (1e400 is 1e307), the exponent letters are e, s, f, d, l in
// either case, and no digit after the letter is a zero exponent.
Converted parse_double(const cudf::column_view& in, char decimal) {
    const std::string dm = decimal == ',' ? "[,]" : "[.]";
    const auto n = in.size();
    auto shape = matches(in, "^[+-]?(?:[0-9]+" + dm + "?[0-9]*|" + dm +
                                 "[0-9]+)(?:[eEsSfFdDlL][+-]?[0-9]*)?$");
    auto special = matches(in, "^[+-]?(?:[iI][nN][fF]|[nN][aA][nN])$");
    ColPtr filled;  // (slice_strings() takes no null position)
    if (in.has_nulls()) filled = cudf::replace_nulls(in, cudf::string_scalar(""));
    const cudf::strings_column_view txt(filled ? filled->view() : in);

    // the mantissa's text and the written exponent
    ColPtr cut, e, e_neg;
    auto e_at = cudf::strings::find_re(txt, *cudf::strings::regex_program::create("[eEsSfFdDlL]"));  // -1: none
    auto no_e = compare(e_at->view(), Op::LESS, i32scalar(0));
    if (count_true(no_e->view()) < n) {
        cut = cudf::strings::slice_strings(txt, i32_const(n, 0)->view(), e_at->view());  // (to the end for -1)
        auto from = pick(i32scalar(1 << 30), int32_op(e_at->view(), Op::ADD, i32scalar(1))->view(), no_e->view());
        auto written = cudf::strings::slice_strings(txt, from->view(), i32_const(n, std::numeric_limits<int32_t>::max())->view());
        e_neg = cudf::strings::starts_with(cudf::strings_column_view(written->view()), cudf::string_scalar("-"));
        // the sign apart, then the zeros in front: they are not digits of the exponent. The first 18
        // digits left (what INT64 holds) make a number past 1e17 when there are more: a huge exponent
        auto digits_of = cudf::strings::filter_characters(
            cudf::strings_column_view(written->view()), std::vector<std::pair<cudf::char_utf8, cudf::char_utf8>>{{'0', '9'}},
            cudf::strings::filter_type::KEEP);
        auto stripped = cudf::strings::strip(cudf::strings_column_view(digits_of->view()), cudf::strings::side_type::LEFT,
                                             cudf::string_scalar("0"));
        auto head = cudf::strings::slice_strings(cudf::strings_column_view(stripped->view()), i32_const(n, 0)->view(),
                                                 i32_const(n, 18)->view());
        e = cudf::strings::to_integers(cudf::strings_column_view(head->view()), dt(cudf::type_id::INT64));
    }
    const cudf::strings_column_view mant(cut ? cut->view() : txt.parent());
    auto digits = cudf::strings::filter_characters(
        mant, std::vector<std::pair<cudf::char_utf8, cudf::char_utf8>>{{'0', '9'}}, cudf::strings::filter_type::KEEP);
    auto n_digits = cudf::strings::count_bytes(cudf::strings_column_view(digits->view()));
    auto n_mant = cudf::strings::count_bytes(mant);
    auto point = cudf::strings::find(mant, cudf::string_scalar(std::string(1, decimal)));
    auto neg = cudf::strings::starts_with(mant, cudf::string_scalar("-"));
    auto kept = cudf::strings::slice_strings(cudf::strings_column_view(digits->view()), i32_const(n, 0)->view(),
                                             i32_const(n, 18)->view());
    auto whole = cudf::strings::to_integers(cudf::strings_column_view(kept->view()), dt(cudf::type_id::INT64));

    // the exponent: the digits before the point, less those kept, plus the written one; as the row of
    // the table, -307 to 307 (in INT64: a written exponent has up to 18 digits)
    AstBuilder a;
    auto i64 = [&](const AstExpr& x) -> const AstExpr& { return a.op(AstOp::CAST_TO_INT64, x); };
    auto over = [&](const AstExpr& x, int64_t top) -> const AstExpr& {  // max(x - top, 0)
        return a.op(AstOp::MUL, i64(a.op(AstOp::GREATER, x, a.llit(top))), a.op(AstOp::SUB, x, a.llit(top)));
    };
    const auto& at = i64(a.col(2));
    const auto& after = a.op(AstOp::MUL, i64(a.op(AstOp::GREATER_EQUAL, at, a.llit(0))),
                             a.op(AstOp::SUB, a.op(AstOp::SUB, i64(a.col(1)), at), a.llit(1)));
    const AstExpr* ex = &a.op(AstOp::SUB, over(i64(a.col(0)), 18), after);
    std::vector<cudf::column_view> cols{n_digits->view(), n_mant->view(), point->view()};
    if (e) {
        const auto& sign_of_e = a.op(AstOp::SUB, a.llit(1), a.op(AstOp::MUL, a.llit(2), i64(a.col(4))));
        ex = &a.op(AstOp::ADD, *ex, a.op(AstOp::MUL, a.col(3), sign_of_e));
        cols.push_back(e->view());
        cols.push_back(e_neg->view());
    }
    const auto& top = a.op(AstOp::SUB, *ex, over(*ex, 307));
    const auto& row = a.op(AstOp::ADD, a.op(AstOp::ADD, top, over(a.op(AstOp::SUB, a.llit(0), top), 307)), a.llit(307));
    auto index = cudf::compute_column(cudf::table_view(cols), row);

    static const std::pair<std::vector<double>, std::vector<double>> powers = [] {
        static const double p[] = {1e1, 1e2, 1e4, 1e8, 1e16, 1e32, 1e64, 1e128, 1e256};
        std::vector<double> times(615, 1.0), by(615, 1.0);
        for (int k = 0; k <= 307; ++k) {
            double d = 1.0;
            for (int i = 0; i < 9; ++i) if (k >> i & 1) d *= p[i];
            times[307 + k] = d;
            by[307 - k] = d;
        }
        return std::make_pair(times, by);
    }();
    auto times = cuplyr::column_from_host(cudf::type_id::FLOAT64, powers.first, "csv powers of ten upload");
    auto by = cuplyr::column_from_host(cudf::type_id::FLOAT64, powers.second, "csv powers of ten upload");
    auto scale = cudf::gather(cudf::table_view({times->view(), by->view()}), index->view());
    AstBuilder b;
    const auto& scaled = b.op(AstOp::TRUE_DIV, b.op(AstOp::MUL, b.to_f64(b.col(0)), b.col(1)), b.col(2));
    const auto& sign = b.op(AstOp::SUB, b.lit(1.0), b.op(AstOp::MUL, b.lit(2.0), b.to_f64(b.col(3))));
    auto value = cudf::compute_column(
        cudf::table_view({whole->view(), scale->view().column(0), scale->view().column(1), neg->view()}),
        b.op(AstOp::MUL, scaled, sign));
    if (count_true(special->view()) > 0) {
        auto s = cudf::strings::to_floats(txt, dt(cudf::type_id::FLOAT64));
        value = pick(s->view(), value->view(), special->view());
    }
    auto ok = lor(shape->view(), special->view());
    return finish(std::move(value), in, ok->view());
}

// The largest class of texts on which libcudf's own to_floats() gives vroom's bits: at most
// 18 digits (vroom drops the 19th) and a decimal exponent (the written one less the digits
// after the point) of at most 28 either way. Both then make the same double of the digits
// (one rounding) and multiply or divide it once by 10^k, and libcudf's exp10(k) is, for
// k <= 28, the same double as vroom's product of binary powers (from 29 on it is not always).
constexpr double kSafeDigits = 18;
constexpr double kSafeMax = 1e28;   // over this the exponent may be 29
constexpr double kSafeMin = 2e-11;  // under this it may be -29: 18 digits are less than 1e18

// The rows known to be in the class from the value, is_float() and the length in bytes alone
// (columns 0, 1, 2): the text has a digit for each byte, less one for the sign of a value under 0
// and one for a value that isn't whole (it has a point, or an exponent, which is longer).
// NaN is only made from the text "nan". (0 is left out: "." and "e5" give 0 too.)
ColPtr safe_by_value(const cudf::table_view& in) {
    AstBuilder a;
    const auto& v = a.col(0);
    const auto& size = a.op(AstOp::ABS, v);
    const auto& digits = a.op(AstOp::SUB, a.op(AstOp::SUB, a.to_f64(a.col(2)), a.to_f64(a.op(AstOp::LESS, v, a.lit(0.0)))),
                              a.to_f64(a.op(AstOp::NOT_EQUAL, v, a.op(AstOp::FLOOR, v))));
    const auto& in_range = a.op(AstOp::LOGICAL_AND, a.op(AstOp::GREATER_EQUAL, size, a.lit(kSafeMin)),
                                a.op(AstOp::LESS_EQUAL, size, a.lit(kSafeMax)));
    const auto& known = a.op(AstOp::LOGICAL_AND, in_range, a.op(AstOp::LESS_EQUAL, digits, a.lit(kSafeDigits)));
    const auto& ok = a.op(AstOp::LOGICAL_AND, a.col(1), a.op(AstOp::LOGICAL_OR, known, a.op(AstOp::NOT_EQUAL, v, v)));
    return no_nulls(cudf::compute_column(in, ok));
}

// The same for the rows that are left, from the text (column 3) too: a zero that is written with
// a 0 (whatever its exponent), "inf", and a number whose digits end at its "e".
ColPtr safe_by_text(const cudf::table_view& in) {
    const cudf::strings_column_view txt(in.column(3));
    auto zero = matches(in.column(3), "^[+.\\-]*0[0.]*(?:[eE]|$)");
    auto e_at = cudf::strings::find(txt, cudf::string_scalar("e"));  // -1: none
    const cudf::table_view cols({in.column(0), in.column(1), in.column(2), zero->view(), e_at->view()});
    AstBuilder a;
    const auto& v = a.col(0);
    const auto& size = a.op(AstOp::ABS, v);
    const auto& neg = a.to_f64(a.op(AstOp::LESS, v, a.lit(0.0)));
    const auto& has_e = a.op(AstOp::GREATER_EQUAL, a.col(4), a.ilit(0));
    const auto& whole_text = a.op(AstOp::SUB, a.op(AstOp::SUB, a.to_f64(a.col(2)), neg),
                                  a.to_f64(a.op(AstOp::NOT_EQUAL, v, a.op(AstOp::FLOOR, v))));
    const auto& to_e = a.op(AstOp::SUB, a.to_f64(a.col(4)), neg);
    // `digits` <= 18, and no exponent under -28: the value is at least 10^(digits - 28.5)
    auto known = [&](const AstExpr& digits) -> const AstExpr& {
        const auto& low = a.op(AstOp::POW, a.lit(10.0), a.op(AstOp::SUB, digits, a.lit(28.5)));
        return a.op(AstOp::LOGICAL_AND, a.op(AstOp::LESS_EQUAL, digits, a.lit(kSafeDigits)),
                    a.op(AstOp::GREATER_EQUAL, size, low));
    };
    const auto& number = a.op(AstOp::LOGICAL_AND,
                              a.op(AstOp::LOGICAL_AND, a.op(AstOp::GREATER, size, a.lit(0.0)),
                                   a.op(AstOp::LESS_EQUAL, size, a.lit(kSafeMax))),
                              a.op(AstOp::LOGICAL_OR, a.op(AstOp::LOGICAL_AND, has_e, known(to_e)), known(whole_text)));
    // (a number of 4 bytes is at most 9e99)
    const auto& inf = a.op(AstOp::LOGICAL_AND, a.op(AstOp::LESS_EQUAL, a.col(2), a.ilit(4)),
                           a.op(AstOp::GREATER, size, a.lit(1e300)));
    const auto& ok = a.op(AstOp::LOGICAL_AND, a.col(1), a.op(AstOp::LOGICAL_OR, a.col(3), a.op(AstOp::LOGICAL_OR, number, inf)));
    return no_nulls(cudf::compute_column(cols, ok));
}

// Texts to doubles with readr's bits: libcudf's to_floats() for every row where the two are known
// to agree (all of them, in most files), parse_double() for the rest.
Converted to_double(const cudf::column_view& txt, char decimal) {
    Converted out;
    const int64_t values = valid_count(txt);
    if (values == 0) {
        out.col = cudf::make_column_from_scalar(cudf::numeric_scalar<double>(0.0, false), txt.size());
        return out;
    }
    ColPtr pointed;  // the text with "." for the decimal comma
    if (decimal == ',') {
        pointed = cudf::strings::replace(cudf::strings_column_view(txt), cudf::string_scalar(","), cudf::string_scalar("."));
    }
    const cudf::column_view num = pointed ? pointed->view() : txt;
    const cudf::strings_column_view sv(num);
    auto value = cudf::strings::to_floats(sv, dt(cudf::type_id::FLOAT64));
    auto is_num = cudf::strings::is_float(sv);
    if (pointed) {
        // a "." in the text is no decimal mark there
        auto has_point = cudf::strings::contains(cudf::strings_column_view(txt), cudf::string_scalar("."));
        is_num = binop(is_num->view(), Op::GREATER, has_point->view(), cudf::type_id::BOOL8);
    }
    auto bytes = cudf::strings::count_bytes(sv);
    auto safe = safe_by_value(cudf::table_view({value->view(), is_num->view(), bytes->view()}));
    const int64_t left = values - count_true(safe->view());
    if (left > 0) {
        // the rows left, looked at again with their text; those that are still not known go to parse_double()
        auto rest = not_(safe->view());
        if (txt.has_nulls()) rest = land(rest->view(), cudf::is_valid(txt)->view());
        std::vector<cudf::column_view> cols{value->view(), is_num->view(), bytes->view(), num};
        if (pointed) cols.push_back(txt);
        auto r = cuplyr::apply_retention_mask(cudf::table_view(cols), rest->view())->release();
        auto slow = not_(safe_by_text(cudf::table_view({r[0]->view(), r[1]->view(), r[2]->view(), r[3]->view()}))->view());
        const int64_t n_slow = count_true(slow->view());
        if (n_slow > 0) {
            const auto r_txt = r.back()->view();
            Converted conv;
            if (n_slow == left) {
                conv = parse_double(r_txt, decimal);
            } else {
                auto t = cuplyr::apply_retention_mask(cudf::table_view({r_txt}), slow->view());
                conv = parse_double(t->view().column(0), decimal);
                conv.col = std::move(cudf::boolean_mask_scatter(cudf::table_view({conv.col->view()}),
                                                                cudf::table_view({r[0]->view()}), slow->view())->release()[0]);
            }
            out.bad = conv.bad;
            value = std::move(cudf::boolean_mask_scatter(cudf::table_view({conv.col->view()}), cudf::table_view({value->view()}),
                                                         rest->view())->release()[0]);
        }
    }
    out.col = std::move(value);
    return out;
}

// ---- Dates and date-times ----

// The days (TIMESTAMP_DAYS) of "YYYY-MM-DD" texts and whether each is a day that
// exists. A text that is not in that shape is not parsed (`shape` false).
struct Days {
    ColPtr days;
    ColPtr ok;  // BOOL8, no nulls
};

Days parse_days(const cudf::column_view& iso /* "YYYY-MM-DD" where shape, any text elsewhere */,
                const cudf::column_view& shape) {
    auto safe = pick(iso, cudf::string_scalar("1970-01-01"), shape);
    auto days = cudf::strings::to_timestamps(cudf::strings_column_view(safe->view()),
                                             dt(cudf::type_id::TIMESTAMP_DAYS), "%Y-%m-%d");
    // libcudf reads a day past the end of a month (2021-02-29) as the next one;
    // writing it back and comparing finds those
    auto back = cudf::strings::from_timestamps(days->view(), "%Y-%m-%d");
    auto same = compare(back->view(), Op::EQUAL, safe->view());
    return {std::move(days), land(shape, same->view())};
}

// readr's date: YYYY-MM-DD or YYYY/MM/DD, two digits for month and day, a day that exists.
Converted to_date(const cudf::column_view& txt) {
    auto shape = matches(txt, "^[0-9]{4}[-/][0-9]{2}[-/][0-9]{2}$");
    auto iso = cudf::strings::replace(cudf::strings_column_view(txt), cudf::string_scalar("/"),
                                      cudf::string_scalar("-"));
    auto parsed = parse_days(iso->view(), shape->view());
    return finish(std::move(parsed.days), txt, parsed.ok->view());
}

// readr's ISO 8601 date-time: YYYY-MM-DD, then optionally T or a space and HH, HH:MM,
// HH:MM:SS or HH:MM:SS.fraction, then optionally Z, +HH, +HHMM or +HH:MM. The hour is
// at most 23, the minute 59, the second 60; that the day exists is for the caller to
// check. Groups: the clock (all but the offset), the offset.
// (The compact 20200101T100000 is not read.)
std::string datetime_pattern(const std::string& fraction) {
    return "^([0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ](?:[01][0-9]|2[0-3])(?::[0-5][0-9](?::(?:[0-5][0-9]|60)(?:[.][0-9]" +
           fraction + ")?)?)?)?)(Z|[+-][0-9]{2}(?::?[0-9]{2})?)?$";
}
const std::string kDatetime = datetime_pattern("+");

ColPtr parse_time(const cudf::column_view& txt, cudf::type_id unit, const std::string& format) {
    return cudf::strings::to_timestamps(cudf::strings_column_view(txt), dt(unit), format);
}

// Date-times of any shapes, mixed, as UTC microseconds: checked by the regex, then cut in
// two where the offset starts (regex groups would cost six times the check). to_timestamps()
// reads what is there: a clock that stops early has zeros for the rest, a second of 60
// carries into the next minute (as readr has it) and a fraction is cut at its sixth digit.
Converted datetime_any(const cudf::column_view& in) {
    const auto n = in.size();
    auto shape = matches(in, kDatetime);
    if (count_true(shape->view()) == 0) {
        // no row is a date-time (a lone bad text left after the shape rounds, say): all null
        const cudf::timestamp_scalar<cudf::timestamp_us> none(cudf::timestamp_us{}, false);
        Converted out;
        out.col = cudf::make_column_from_scalar(none, n);
        out.bad = valid_count(in);
        return out;
    }
    // (a text that is no date-time is replaced, so that the steps below see date-times only)
    auto safe = pick(in, cudf::string_scalar("1970-01-01"), shape->view());
    const cudf::strings_column_view txt(safe->view());
    // where the offset starts: the Z or the sign after the day, or the end
    auto cut = cudf::strings::find(txt, cudf::string_scalar("Z"), 10);
    for (const char* sign : {"+", "-"}) {
        cut = int32_op(cut->view(), Op::NULL_MAX, cudf::strings::find(txt, cudf::string_scalar(sign), 10)->view());
    }
    auto none = compare(cut->view(), Op::LESS, i32scalar(0));
    auto size = cudf::strings::count_bytes(txt);
    cut = pick(size->view(), cut->view(), none->view());
    auto clock = cudf::strings::slice_strings(txt, i32_const(n, 0)->view(), cut->view());
    auto utc = parse_time(clock->view(), cudf::type_id::TIMESTAMP_MICROSECONDS, "%Y-%m-%dT%H:%M:%S.%6f");
    auto real_day = cudf::strings::is_timestamp(cudf::strings_column_view(clock->view()), "%Y-%m-%d");
    // the offset as +HHMM, which %z reads as the time to add to get to UTC ("Z0000", "00000": 0)
    auto zone = cudf::strings::slice_strings(txt, cut->view(), size->view());
    zone = cudf::strings::replace(cudf::strings_column_view(zone->view()), cudf::string_scalar(":"),
                                  cudf::string_scalar(""));
    zone = cudf::strings::pad(cudf::strings_column_view(zone->view()), 5, cudf::strings::side_type::RIGHT, "0");
    auto to_utc = parse_time(zone->view(), cudf::type_id::TIMESTAMP_MICROSECONDS, "%z");
    utc = binop(utc->view(), Op::ADD, cudf::bit_cast(to_utc->view(), dt(cudf::type_id::DURATION_MICROSECONDS)),
                cudf::type_id::TIMESTAMP_MICROSECONDS);
    auto ok = land(shape->view(), real_day->view());
    return finish(std::move(utc), in, ok->view());
}

// The shape of one date-time text: the format that reads it and writes it back to the
// letter, its offset as plain characters.
struct DatetimeShape {
    std::string format;
    int64_t offset_secs = 0;
    cudf::type_id unit = cudf::type_id::TIMESTAMP_MICROSECONDS;  // holds every digit of the fraction
};

// nullopt for a text that is no date-time, or has more than nine fraction digits.
std::optional<DatetimeShape> datetime_shape(const std::string& s) {
    static const std::regex re(kDatetime);
    // (35 characters are the longest: the day, T, the clock to 9 fraction digits, +HH:MM)
    if (s.size() > 35) return std::nullopt;
    std::smatch m;
    if (!std::regex_match(s, m, re)) return std::nullopt;
    const auto clock = m[1].length();  // 10, 13, 16, 19, or 20 + the digits of the fraction
    const std::string zone = m[2].str();
    DatetimeShape out;
    out.format = "%Y-%m-%d";
    if (clock > 10) out.format += s[10] + std::string("%H");
    if (clock > 13) out.format += ":%M";
    if (clock > 16) out.format += ":%S";
    if (clock > 19) {
        const auto digits = clock - 20;
        if (digits > 9) return std::nullopt;
        if (digits > 6) out.unit = cudf::type_id::TIMESTAMP_NANOSECONDS;
        out.format += ".%" + std::to_string(digits) + "f";
    }
    out.format += zone;
    if (zone.size() > 1) {
        const int64_t minutes = zone.size() > 3 ? std::stoi(zone.substr(zone.size() - 2)) : 0;
        out.offset_secs = (std::stoi(zone.substr(1, 2)) * 60 + minutes) * (zone[0] == '-' ? -60 : 60);
    }
    return out;
}

// readr's date-times as UTC microseconds. Most columns have one shape or a few: the shape
// of the first text is read off on the host, the whole column parsed by its format and
// written back, and a row whose text comes back is that date-time (a day that does not
// exist, another shape or a stray character does not come back). The rows left over go
// round again, `rounds` times at most, and what is left then through datetime_any().
Converted to_datetime(const cudf::column_view& txt, std::vector<std::string> tried = {}) {
    constexpr size_t rounds = 3;
    if (valid_count(txt) == 0 || tried.size() == rounds) return datetime_any(txt);
    auto first = cudf::reduce(txt, *cudf::make_nth_element_aggregation<cudf::reduce_aggregation>(
                                       0, cudf::null_policy::EXCLUDE), dt(cudf::type_id::STRING));
    auto shape = datetime_shape(static_cast<cudf::string_scalar*>(first.get())->to_string());
    if (!shape) {
        // the first text is not a date-time (or has a fraction of over 9 digits): the rounds start from
        // the first text that has a shape, if there is one
        static const std::string capped = datetime_pattern("{1,9}");
        const auto at = first_true(matches(txt, capped)->view());
        if (at < txt.size()) {
            auto text = cudf::get_element(txt, at);
            shape = datetime_shape(static_cast<cudf::string_scalar*>(text.get())->to_string());
        }
    }
    if (!shape || std::find(tried.begin(), tried.end(), shape->format) != tried.end()) return datetime_any(txt);

    auto utc = parse_time(txt, cudf::type_id::TIMESTAMP_MICROSECONDS, shape->format);
    ColPtr fine;  // (nanoseconds hold the years 1677 to 2262 only: another year does not come back)
    if (shape->unit != cudf::type_id::TIMESTAMP_MICROSECONDS) fine = parse_time(txt, shape->unit, shape->format);
    auto back = cudf::strings::from_timestamps(fine ? fine->view() : utc->view(), shape->format);
    auto same = binop(back->view(), Op::EQUAL, txt, cudf::type_id::BOOL8);  // null where `txt` is
    back.reset();
    if (shape->offset_secs != 0) {
        const cudf::duration_scalar<cudf::duration_us> offset(cudf::duration_us{shape->offset_secs * 1000000});
        utc = binop(utc->view(), Op::SUB, offset, cudf::type_id::TIMESTAMP_MICROSECONDS);
    }
    auto out = finish(std::move(utc), txt, same->view());
    if (out.bad == 0) return out;

    auto left = not_(same->view());
    auto rest = cuplyr::apply_retention_mask(cudf::table_view({txt}), left->view());
    tried.push_back(shape->format);
    auto conv = to_datetime(rest->view().column(0), std::move(tried));
    auto all = cudf::boolean_mask_scatter(cudf::table_view({conv.col->view()}), cudf::table_view({out.col->view()}),
                                          left->view());
    conv.col = std::move(all->release()[0]);
    return conv;
}

// ---- Quotes ----

// `c` as a regex that matches that byte and nothing else.
std::string regex_literal(char c) {
    const bool plain = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    return plain ? std::string(1, c) : std::string("\\") + c;
}

// The bytes of text in `c` (a strings column, maybe a slice): one or two of its offsets,
// read back.
int64_t text_bytes(const cudf::column_view& c) {
    if (c.size() == 0) return 0;
    const auto offsets = cudf::strings_column_view(c).offsets();
    const bool wide = offsets.type().id() == cudf::type_id::INT64;
    const auto stream = cuplyr::raw_stream(cudf::get_default_stream());
    auto at = [&](cudf::size_type i) -> int64_t {
        int64_t v64 = 0;
        int32_t v32 = 0;
        const void* from = wide ? static_cast<const void*>(offsets.data<int64_t>() + i) : offsets.data<int32_t>() + i;
        cuplyr::check_cuda(cudaMemcpyAsync(wide ? static_cast<void*>(&v64) : &v32, from, wide ? sizeof v64 : sizeof v32,
                                           cudaMemcpyDeviceToHost, stream), "csv text size");
        cuplyr::check_cuda(cudaStreamSynchronize(stream), "csv text size");
        return wide ? v64 : v32;
    };
    return at(c.offset() + c.size()) - (c.offset() == 0 ? 0 : at(c.offset()));
}

// The text of fields as readr reads them, from what libcudf made of them (`raw`). A field
// the row doesn't have (null: `na_filter` is off) is empty. Spaces and tabs are trimmed,
// and the quotes taken off a quoted field that has spaces or tabs outside its quotes
// (` "x" `), which libcudf leaves as it is because the field does not start with the quote
// (libcudf's flag that would take them off reads one byte before a lone quote's field and
// faults the GPU). Such a field is taken to be quoted only when every quote between its
// quotes is doubled; a doubled quote is then one quote, and the text is trimmed again. A
// field with a single quote inside is one libcudf has already unquoted (write.csv()'s
// `" ""a"" and ""b"""` is ` "a" and "b"` here) and is left alone, so readr's ` "x"y"`
// (`xy`) reads as `"x"y"`. A field that is the quote alone, between spaces (` " `, a ditto
// mark), is empty, as in readr. (`"""Yes"" "`, which libcudf has unquoted to `"Yes" `,
// loses those quotes too: it can't be told from ` "Yes" `.)
ColPtr clean_text(const cudf::column_view& raw, const std::string& quote) {
    ColPtr filled;
    cudf::column_view src = raw;
    if (raw.has_nulls()) {
        filled = cudf::replace_nulls(raw, cudf::string_scalar(""));
        src = filled->view();
    }
    auto trimmed = trim_ws(src);
    // (most files: no byte was trimmed anywhere, so there is nothing to look at)
    if (quote.empty() || text_bytes(src) == text_bytes(trimmed->view())) return trimmed;
    filled.reset();
    const cudf::string_scalar q(quote);
    const cudf::strings_column_view tv(trimmed->view());
    // (a null `raw` row is "" trimmed: its byte counts are null, not padded)
    auto padded = compare(cudf::strings::count_bytes(cudf::strings_column_view(raw))->view(), Op::NOT_EQUAL,
                          cudf::strings::count_bytes(tv)->view());
    auto quoted = land(no_nulls(cudf::strings::starts_with(tv, q))->view(),
                       no_nulls(cudf::strings::ends_with(tv, q))->view());
    auto chars = cudf::strings::count_characters(tv);
    auto two = compare(chars->view(), Op::GREATER_EQUAL, i32scalar(2));
    auto strip = land(land(padded->view(), quoted->view())->view(), two->view());
    auto lone = land(padded->view(), equals(trimmed->view(), quote)->view());
    if (count_true(strip->view()) > 0) {
        // the characters 1 .. n - 2 of a row that may be stripped; "" for the others, so the
        // copies below cost only those rows
        auto stop = pick(int32_op(chars->view(), Op::SUB, i32scalar(1))->view(), i32scalar(1), strip->view());
        auto inner = cudf::strings::slice_strings(tv, i32_const(raw.size(), 1)->view(), stop->view());
        const std::string ql = regex_literal(quote[0]);
        auto prog = cudf::strings::regex_program::create(ql + "(" + ql + "?)");
        auto unescaped = cudf::strings::replace_with_backrefs(cudf::strings_column_view(inner->view()), *prog, "\\1");
        // every quote doubled: the regex made one of each two, so `inner` has twice the quotes
        // `unescaped` has (a single quote is dropped, and makes the counts differ)
        auto one = cudf::strings::regex_program::create(ql);
        auto doubled = compare(
            int32_op(cudf::strings::count_re(cudf::strings_column_view(unescaped->view()), *one)->view(), Op::MUL,
                     i32scalar(2))->view(),
            Op::EQUAL, cudf::strings::count_re(cudf::strings_column_view(inner->view()), *one)->view());
        strip = land(strip->view(), doubled->view());
        if (count_true(strip->view()) > 0) {
            auto retrimmed = trim_ws(unescaped->view());
            trimmed = pick(retrimmed->view(), trimmed->view(), strip->view());
        }
    }
    if (count_true(lone->view()) > 0) trimmed = pick(cudf::string_scalar(""), trimmed->view(), lone->view());
    return trimmed;
}

// ---- The read ----

// A file of at most `small_file_bytes` is read into host memory here, not by libcudf: a look at
// its bytes then says that no field needs trimming, or that no quote is doubled, which on the
// GPU costs several kernels and round trips per column (most of a small read's time). (Past
// 4 MB, the default, the copy from pageable memory costs more than that saves.)
struct FileText {
    std::vector<char> bytes;  // the file; empty: libcudf reads it from the path
    bool trimmed = false;     // no field starts or ends with a space or tab
    bool quotes = true;       // the file may have a quote character in it
};

// Does a space or tab in `b` touch a delimiter, a quote, a line end or an end of the file?
// Without one no field starts or ends with a blank, whatever the fields are.
bool blank_at_edge(const std::vector<char>& b, char delim, const std::string& quote) {
    if (delim == ' ' || delim == '\t') return true;
    const auto edge = [&](char ch) {
        return ch == delim || ch == '\n' || ch == '\r' || (!quote.empty() && ch == quote[0]);
    };
    const bool bom = b.size() >= 3 && std::memcmp(b.data(), "\xEF\xBB\xBF", 3) == 0;
    const char* const begin = b.data() + (bom ? 3 : 0);
    const char* const end = b.data() + b.size();
    // (of a run of blanks the first and the last one tell)
    for (const char blank : {' ', '\t'}) {
        for (const char* p = begin; (p = static_cast<const char*>(std::memchr(p, blank, end - p))) != nullptr; ++p) {
            if (p == begin || p + 1 == end || edge(p[-1]) || edge(p[1])) return true;
        }
    }
    return false;
}

// (A file that can't be read here is left to libcudf, whose error R reports.)
FileText small_file(const std::string& path, char delim, const std::string& quote, double small_file_bytes) {
    FileText out;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = in ? static_cast<std::streamoff>(in.tellg()) : -1;
    if (size <= 0 || static_cast<double>(size) > small_file_bytes) return out;
    std::vector<char> bytes(static_cast<size_t>(size));
    if (!in.seekg(0) || !in.read(bytes.data(), size)) return out;
    out.bytes = std::move(bytes);
    out.trimmed = !blank_at_edge(out.bytes, delim, quote);
    out.quotes = !quote.empty() && std::memchr(out.bytes.data(), quote[0], out.bytes.size()) != nullptr;
    return out;
}

// The libcudf read of `use_cols`, every one as STRING, in file order. `names` are
// the file's columns, all of them, maybe with one or more past them (see read_raw());
// `skiprows` records come before the first row, which is the header when `header`
// is true (libcudf drops it). R counts the records (a quoted field with a line end
// in it is one) and the lines of only spaces or tabs before the header, which
// libcudf would take for the header. With `skip_blank` libcudf skips a line whose
// first byte is a line end (and adds an empty field to the row before it for each);
// without, such a line is a row. libcudf is not given the decimal mark: it reads
// text, and refuses a mark equal to the delimiter.
cudf::io::table_with_metadata read_text(const std::string& path, const FileText& file,
                                        const std::vector<std::string>& names,
                                        const std::vector<std::string>& use_cols, bool header,
                                        double skiprows, double nrows, const std::string& delim,
                                        const std::string& quote, bool skip_blank) {
    cuplyr::kvikio_defaults();
    std::map<std::string, cudf::data_type> types;
    for (const auto& c : use_cols) types[c] = dt(cudf::type_id::STRING);
    const auto source = file.bytes.empty()
        ? cudf::io::source_info(path)
        : cudf::io::source_info(cudf::host_span<std::byte const>(
              reinterpret_cast<std::byte const*>(file.bytes.data()), file.bytes.size()));
    auto builder = cudf::io::csv_reader_options::builder(source)
                       .names(names)
                       .header(header ? 0 : -1)
                       .skiprows(static_cast<cudf::size_type>(skiprows))
                       .delimiter(delim[0])
                       .compression(cudf::io::compression_type::NONE)
                       .keep_default_na(false)
                       .na_filter(false)
                       .mangle_dupe_cols(false)
                       .skip_blank_lines(skip_blank)
                       .dtypes(types)
                       .use_cols_names(use_cols);
    if (quote.empty()) {
        builder.quoting(cudf::io::quote_style::NONE);
    } else {
        builder.quotechar(quote[0]).doublequote(file.quotes);
    }
    if (nrows >= 0) builder.nrows(static_cast<cudf::size_type>(nrows));
    return cudf::io::read_csv(builder.build());
}

struct RawRead {
    std::vector<cuplyr::SharedColumn> cols;  // the columns of `want`, in that order, as text; no blank lines
    int64_t rows = 0;
    bool trimmed = false;  // no text starts or ends with a space or tab (false: some may)
};

// A text of one or more spaces and tabs (no nulls). (A cheap pass over every row finds a text
// of any white space; the exact test is made only when it finds one.)
ColPtr spaces_only(const cudf::column_view& c) {
    auto space = no_nulls(cudf::strings::all_characters_of_type(cudf::strings_column_view(c),
                                                                cudf::strings::string_character_types::SPACE));
    if (count_true(space->view()) == 0) return space;
    return land(space->view(), matches(c, "^[ \\t]+$")->view());
}

// A text that is missing, empty or only spaces and tabs.
ColPtr blank_or_null(const cudf::column_view& c) {
    auto empty = compare(cudf::strings::count_bytes(cudf::strings_column_view(c))->view(), Op::EQUAL, i32scalar(0));
    auto missing = lor(cudf::is_null(c)->view(), empty->view());
    return lor(missing->view(), spaces_only(c)->view());
}

// Columns of the file read at a time when every field of some rows must be looked at: the
// first batch, which doubles up to the last size (a wide file costs a few parses, not one
// per eight columns).
constexpr size_t kBlankBatch = 8;
constexpr size_t kBlankBatchMax = 64;

// `limit` as the row limit of a read; -1 (every row) when libcudf can't take the number.
double row_limit(double limit) {
    return limit >= static_cast<double>(std::numeric_limits<cudf::size_type>::max()) ? -1 : limit;
}

bool has_name(const std::vector<std::string>& names, const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

// The read of `want`, as libcudf parsed them (not trimmed, no `na`), without the lines that
// readr skips: a line of nothing but spaces and tabs. Which rows those are depends on the
// line alone, never on the columns the caller wants. libcudf (`na_filter` off) reads a field
// a line doesn't have as null and an empty one as "", so a line of several fields is told
// from one of one field by its second field (a column past the file's is read where the
// file has too few):
//   * one column: libcudf skips the empty lines; a row whose field is only spaces or tabs goes.
//   * several columns: empty lines are rows too (libcudf would otherwise add their line ends
//     to the row before as empty fields, which hides how many fields it had); a row goes when
//     its first field is only spaces or tabs (or empty) and it has no second field. A line
//     ending in CR LF has one more empty field after its last one (`crlf`, the line end of
//     the header): there the row goes when the second field is absent, or empty with no third.
//   * a space or tab delimiter: a line of only spaces and tabs has as many fields as it has
//     delimiters, every one blank; the row goes when every field is blank or absent (the other
//     columns are read in batches, only while the ones read leave candidates).
//     With one column: a first field of spaces and tabs and nothing in the second, or an empty
//     first field (the line starts with the delimiter) and a blank second.
//   * readr reads a file that does not end in a line end (`open_end` 1, or 2 when its last
//     byte is the delimiter) through a connection, which keeps the last line as a row only
//     when it has as many fields as the file has columns, blank or not: always with one
//     column; with several, the file's last column is read too (and the one before it:
//     libcudf has no field after a delimiter that is the file's last byte, so there the line
//     has one more field than it shows).
// `nrows` counts the rows that are left: when lines were dropped from the first `nrows`, more
// are read, twice as many each time.
RawRead read_raw(const std::string& path, const std::vector<std::string>& file_names,
                 const std::vector<std::string>& want, bool header, double skiprows, double nrows,
                 const std::string& delim, const std::string& quote, bool crlf, int open_end,
                 double small_file_bytes) {
    const FileText file = small_file(path, delim[0], quote, small_file_bytes);
    const size_t nf = file_names.size();
    const bool one_col = nf == 1;
    const bool ws_delim = delim == " " || delim == "\t";
    std::vector<std::string> names = file_names;
    // the columns the rule looks at, read with the ones wanted in the same pass
    auto column = [&names](size_t k) {
        while (names.size() <= k) {
            std::string extra = "\x01past";
            while (has_name(names, extra)) extra += "_";
            names.push_back(extra);
        }
        return names[k];
    };
    std::vector<std::string> probe;
    if (nf > 0) probe.push_back(names[0]);
    if (nf > 0 && (!one_col || ws_delim)) probe.push_back(column(1));
    if (nf > 0 && !one_col && crlf) probe.push_back(column(2));
    std::vector<std::string> use = want;
    std::vector<std::string> tail;
    if (open_end > 0 && nf >= 2) {
        tail.push_back(names[nf - 1]);
        if (open_end == 2) tail.push_back(names[nf - 2]);
    }
    for (const auto* extra : {&probe, &tail}) {
        for (const auto& p : *extra) {
            if (!has_name(use, p)) use.push_back(p);
        }
    }
    // (one row past `nrows` when the file has no line end at its end: whether the last line
    // was read decides whether it is a row)
    double limit = row_limit(nrows >= 0 && open_end > 0 ? nrows + 1 : nrows);
    for (;;) {
        auto res = read_text(path, file, names, use, header, skiprows, limit, delim, quote, one_col);
        const auto& info = res.metadata.schema_info;
        auto cols = res.tbl->release();
        if (cols.size() != use.size() || info.size() != use.size()) {
            Rcpp::stop("csv read returned %d columns, expected %d", static_cast<int>(cols.size()),
                       static_cast<int>(use.size()));
        }
        auto find = [&](const std::string& name) {
            size_t j = 0;
            while (j < info.size() && info[j].name != name) ++j;
            if (j == info.size()) Rcpp::stop("csv read did not return column '%s'", name.c_str());
            return j;
        };
        const int64_t rows = cols.empty() ? 0 : cols[0]->size();
        ColPtr drop;
        if (one_col && !ws_delim) {
            if (!file.trimmed) drop = spaces_only(cols[find(names[0])]->view());
        } else if (one_col) {
            const auto first = cols[find(names[0])]->view();
            const auto second = cols[find(probe[1])]->view();
            auto spaces = land(spaces_only(first)->view(), blank_or_null(second)->view());
            auto delims = land(land(equals(first, "")->view(), cudf::is_valid(second)->view())->view(),
                               blank_or_null(second)->view());
            drop = lor(spaces->view(), delims->view());
        } else if (nf > 0 && ws_delim) {
            drop = blank_or_null(cols[find(names[0])]->view());
            for (size_t k = 1; k < probe.size(); ++k) {
                drop = land(drop->view(), blank_or_null(cols[find(probe[k])]->view())->view());
            }
            // the columns read already, then the others a batch at a time while rows are left
            std::vector<std::string> rest;
            for (size_t k = 0; k < nf; ++k) {
                if (has_name(probe, names[k])) continue;
                if (has_name(use, names[k])) {
                    drop = land(drop->view(), blank_or_null(cols[find(names[k])]->view())->view());
                } else {
                    rest.push_back(names[k]);
                }
            }
            size_t size = kBlankBatch;
            for (size_t from = 0; from < rest.size() && count_true(drop->view()) > 0;
                 from += size, size = std::min(2 * size, kBlankBatchMax)) {
                std::vector<std::string> batch(rest.begin() + from,
                                               rest.begin() + std::min(rest.size(), from + size));
                auto more = read_text(path, file, names, batch, header, skiprows, limit, delim, quote, false);
                auto more_cols = more.tbl->release();
                for (size_t j = 0; j < more_cols.size(); ++j) {
                    if (more_cols[j]->size() != rows) {
                        Rcpp::stop("csv read returned %d rows, expected %d", static_cast<int>(more_cols[j]->size()),
                                   static_cast<int>(rows));
                    }
                    drop = land(drop->view(), blank_or_null(more_cols[j]->view())->view());
                }
            }
        } else if (nf > 0) {
            // (a short row is rare, and the reader has counted the absent fields: only when there
            // is one are the rows looked at)
            const auto second = cols[find(names[1])]->view();
            if (second.has_nulls() || (crlf && cols[find(names[2])]->has_nulls())) {
                ColPtr alone = cudf::is_null(second);
                if (crlf) {
                    auto cr_end = land(equals(second, "")->view(), cudf::is_null(cols[find(names[2])]->view())->view());
                    alone = lor(alone->view(), cr_end->view());
                }
                if (count_true(alone->view()) > 0) {
                    drop = land(blank_or_null(cols[find(names[0])]->view())->view(), alone->view());
                }
            }
        }
        // the file's last line, with no line end after it (the read was not cut short)
        const bool whole = limit < 0 || static_cast<double>(rows) < limit;
        if (open_end > 0 && whole && rows > 0 && (drop || !tail.empty())) {
            // kept when it has a field in the last column (or, after a final delimiter, in the
            // one before), dropped otherwise, blank or not (one column: kept)
            const auto last = static_cast<cudf::size_type>(rows - 1);
            auto has = [&](const std::string& name) {
                return cudf::get_element(cols[find(name)]->view(), last)->is_valid();
            };
            const bool full = tail.empty() || has(tail[0]) || (tail.size() > 1 && has(tail[1]));
            ColPtr before = drop ? std::move(drop) : all_bool(static_cast<cudf::size_type>(rows), false);
            auto head = rows_view(before->view(), 0, last);
            auto flag = all_bool(1, !full);
            drop = cudf::concatenate(std::vector<cudf::column_view>{head, flag->view()});
        }
        const int64_t dropped = drop ? count_true(drop->view()) : 0;
        const int64_t kept = rows - dropped;
        // with no line end at the end, one row past `nrows` too: a row `nrows` that may be the
        // file's last line is known to be a row only once the read reaches the end or a row after it
        const double need = open_end > 0 && nrows > 0 ? nrows + 1 : nrows;
        if (nrows >= 0 && kept < need && limit >= 0 && static_cast<double>(rows) >= limit && dropped > 0) {
            // the limit cut into rows that are there: read twice as many (a run of such lines
            // costs a number of reads logarithmic in its length)
            limit = row_limit(std::max(2 * limit, limit + 4096));
            continue;
        }
        RawRead out;
        out.trimmed = file.trimmed;
        std::vector<size_t> at;
        for (const auto& w : want) at.push_back(find(w));
        if (dropped == 0) {
            for (size_t j : at) out.cols.push_back(cuplyr::share_column(std::move(cols[j])));
            out.rows = rows;
        } else {
            std::vector<cudf::column_view> views;
            for (size_t j : at) views.push_back(cols[j]->view());
            auto keep = not_(drop->view());
            auto filtered = cuplyr::apply_retention_mask(cudf::table_view(views), keep->view());
            for (auto& c : filtered->release()) out.cols.push_back(cuplyr::share_column(std::move(c)));
            out.rows = kept;
        }
        cols.clear();
        if (nrows >= 0 && out.rows > static_cast<int64_t>(nrows)) {
            out.rows = static_cast<int64_t>(nrows);
            for (auto& c : out.cols) c = cuplyr::share_column(std::make_unique<cudf::column>(rows_view(c.view(), 0, out.rows)));
        }
        return out;
    }
}

// The rows readr looks at to guess a type (vroom's resolve_collectors()): `min(rows,
// guess_max)` of them, rows 0, step, 2 * step, ... (step = rows %/% that) and always
// the last one. 0-based.
std::vector<cudf::size_type> guess_rows(double rows, double guess_max) {
    std::vector<cudf::size_type> out;
    const double num = std::min(rows, guess_max);
    if (num <= 0) return out;
    const double step = std::floor(rows / num);
    for (double j = 0; j < num - 1; ++j) out.push_back(static_cast<cudf::size_type>(j * step));
    out.push_back(static_cast<cudf::size_type>(rows - 1));
    return out;
}

// ---- One column, from text to its type ----

// The text of the column `raw` as readr has it, null where it is one of `nas`. `trimmed` (see
// RawRead): there is nothing to trim.
ColPtr read_as_text(const cudf::column_view& raw, const std::vector<std::string>& nas, const std::string& quote,
                    bool trimmed) {
    return null_na(trimmed ? fill_empty(raw) : clean_text(raw, quote), nas);
}

Converted convert_text(const std::string& kind, const cudf::column_view& txt, char decimal) {
    if (kind == "FLOAT64") return to_double(txt, decimal);
    if (kind == "INT32") return to_integer(txt, false);
    if (kind == "INT64") return to_integer(txt, true);
    if (kind == "BOOL8") return to_logical(txt);
    if (kind == "TIMESTAMP_DAYS") return to_date(txt);
    if (kind == "TIMESTAMP_MICROSECONDS") return to_datetime(txt);
    Rcpp::stop("unknown csv column type '%s'", kind.c_str());
}

// `raw` (as libcudf parsed it) as `kind`: cleaned, the `na` strings missing, converted. The
// conversions of a double or a date-time hold dozens of columns the length of what they
// convert, so a column is converted `slice_rows` rows at a time and the pieces joined: the
// memory is bounded by the slice, not by the file. `raw` is released as soon as it is converted.
Converted convert_column(cuplyr::SharedColumn& raw, const std::string& kind, const std::vector<std::string>& nas,
                         char decimal, const std::string& quote, bool trimmed, int64_t slice_rows) {
    Converted out;
    if (kind == "STRING") {
        out.col = read_as_text(raw.view(), nas, quote, trimmed);
        raw = cuplyr::SharedColumn();
        return out;
    }
    const int64_t n = raw.size();
    std::vector<ColPtr> parts;
    for (int64_t from = 0; from == 0 || from < n; from += slice_rows) {
        auto txt = read_as_text(rows_view(raw.view(), from, std::min(from + slice_rows, n)), nas, quote, trimmed);
        auto conv = convert_text(kind, txt->view(), decimal);
        out.bad += conv.bad;
        out.int_over += conv.int_over;
        parts.push_back(std::move(conv.col));
    }
    raw = cuplyr::SharedColumn();
    if (parts.size() == 1) {
        out.col = std::move(parts[0]);
    } else {
        std::vector<cudf::column_view> views;
        for (const auto& p : parts) views.push_back(p->view());
        out.col = cudf::concatenate(views);
    }
    return out;
}

// The rows converted at a time, from the R setting (a double, so that `Inf` is one slice).
int64_t slice_limit(double slice_rows) {
    return static_cast<int64_t>(std::clamp(slice_rows, 1.0, static_cast<double>(std::numeric_limits<cudf::size_type>::max())));
}

// Every column of `raw` as its type in `targets`, each one released once it is converted.
// The counts R warns about are attributes of the result.
SEXP convert_table(std::vector<cuplyr::SharedColumn>& raw, const CharacterVector& targets, const CharacterVector& na,
                   char decimal, const std::string& quote, bool trimmed, double slice_rows) {
    using namespace cuplyr;
    const auto nas = utf8_vector(na);
    const auto kinds = utf8_vector(targets);
    if (kinds.size() != raw.size()) Rcpp::stop("one target type per column");
    std::vector<SharedColumn> out;
    out.reserve(raw.size());
    NumericVector bad(raw.size());
    NumericVector over(raw.size());
    for (size_t k = 0; k < raw.size(); ++k) {
        auto conv = convert_column(raw[k], kinds[k], nas, decimal, quote, trimmed, slice_limit(slice_rows));
        bad[k] = static_cast<double>(conv.bad);
        over[k] = static_cast<double>(conv.int_over);
        out.push_back(share_column(std::move(conv.col)));
    }
    auto xp = make_gpu_table_xptr(std::move(out));
    SEXP result = xp;
    Rf_setAttrib(result, Rf_install("bad"), bad);
    Rf_setAttrib(result, Rf_install("int_over"), over);
    return result;
}

}  // namespace

// [[Rcpp::export]]
NumericVector gpu_csv_guess_rows(double rows, double guess_max) {
    const auto idx = guess_rows(rows, guess_max);
    return NumericVector(idx.begin(), idx.end());
}

// Read `use_cols` of the CSV file `path` and return them, in the order of
// `use_cols`, as a table of the types in `targets`. `slice_rows` and `small_file_bytes`
// are the settings of csv_slice_rows() and csv_small_file_bytes().
// [[Rcpp::export]]
SEXP gpu_csv_read(std::string path, CharacterVector names, CharacterVector use_cols,
                  CharacterVector targets, bool header, double skiprows, double nrows,
                  std::string delim, std::string quote, CharacterVector na, std::string decimal,
                  bool crlf, int open_end, double slice_rows, double small_file_bytes) {
    auto raw = read_raw(path, utf8_vector(names), utf8_vector(use_cols), header, skiprows, nrows, delim, quote,
                        crlf, open_end, small_file_bytes);
    return convert_table(raw.cols, targets, na, decimal[0], quote, raw.trimmed, slice_rows);
}

// The rows of `use_cols` readr samples to guess a type (see guess_rows()), as text
// (cleaned, the `na` strings missing), with the number of rows of the file in the
// attribute `rows`. The whole file is parsed, to know how many rows there are, and
// only the sample leaves this function, unless `keep` names columns: then those are
// parsed (`use_cols` is among them) and their text is the attribute `text`, a table
// that gpu_csv_convert() turns into the read of the file.
// [[Rcpp::export]]
SEXP gpu_csv_sample(std::string path, CharacterVector names, CharacterVector use_cols, CharacterVector keep,
                    bool header, double skiprows, double nrows, std::string delim, std::string quote,
                    CharacterVector na, double guess_max, bool crlf, int open_end, double small_file_bytes) {
    using namespace cuplyr;
    const auto want = utf8_vector(use_cols);
    const bool keeps = keep.size() > 0;
    const auto parsed = keeps ? utf8_vector(keep) : want;
    auto raw = read_raw(path, utf8_vector(names), parsed, header, skiprows, nrows, delim, quote, crlf, open_end,
                        small_file_bytes);
    const auto nas = utf8_vector(na);
    const auto idx = guess_rows(static_cast<double>(raw.rows), guess_max);
    std::vector<cudf::column_view> views;
    for (const auto& w : want) {
        const auto at = std::find(parsed.begin(), parsed.end(), w);
        if (at == parsed.end()) Rcpp::stop("column '%s' is sampled but not kept", w.c_str());
        views.push_back(raw.cols[at - parsed.begin()]->view());
    }
    const cudf::table_view all(views);
    auto sample = idx.empty() ? cudf::empty_like(all)
                              : gather_host_rows(all, idx.data(), idx.size(), cudf::out_of_bounds_policy::DONT_CHECK,
                                                 "csv sample gather map upload");
    if (!keeps) raw.cols.clear();
    std::vector<SharedColumn> out;
    for (cudf::size_type j = 0; j < sample->num_columns(); ++j) {
        out.push_back(share_column(read_as_text(sample->view().column(j), nas, quote, raw.trimmed)));
    }
    auto xp = make_gpu_table_xptr(std::move(out));
    SEXP result = xp;
    Rf_setAttrib(result, Rf_install("rows"), Rf_ScalarReal(static_cast<double>(raw.rows)));
    if (keeps) {
        auto text = make_gpu_table_xptr(std::move(raw.cols));
        Rf_setAttrib(text, Rf_install("trimmed"), Rf_ScalarLogical(raw.trimmed));
        Rf_setAttrib(result, Rf_install("text"), text);
    }
    return result;
}

// The table gpu_csv_read() would return, from the text gpu_csv_sample() kept. The text is
// used up: each column is freed as soon as it is converted, and `text` is a released table after.
// [[Rcpp::export]]
SEXP gpu_csv_convert(SEXP text, CharacterVector targets, CharacterVector na, std::string decimal,
                     std::string quote, double slice_rows) {
    using namespace cuplyr;
    Rcpp::XPtr<GpuTablePtr> xp(text);
    get_gpu_table(xp);  // (an error when it is gone or used up)
    const bool trimmed = Rf_asLogical(Rf_getAttrib(text, Rf_install("trimmed"))) == TRUE;
    auto raw = std::move((*xp)->columns);
    (*xp)->columns.clear();
    (*xp)->released = true;
    return convert_table(raw, targets, na, decimal[0], quote, trimmed, slice_rows);
}
