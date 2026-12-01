// src/io_csv.cpp
//
// CSV read on the GPU (#226). R/io-csv.R owns the semantics (the scan record,
// type guessing, every error and warning); this file is the libcudf glue:
//
//   gpu_csv_read()   one libcudf read_csv() of the requested columns, every
//                    one as STRING (libcudf finds the fields: delimiters,
//                    quotes, line ends, the byte order mark), without the
//                    lines of only spaces readr skips (read_raw()), then
//                    readr's own rules on the GPU, column by column: spaces
//                    around a field are trimmed, a field that is one of the
//                    `na` strings is missing, and the text is converted to the
//                    type R asked for (a text that is not of that type is
//                    missing), a slice of rows at a time so that what a
//                    conversion holds is bounded by the slice. The
//                    conversions are written here, not taken from libcudf's
//                    typed parse, because readr's differ from it in ways a
//                    column of data shows: its doubles come from bsd_strtod
//                    (not correctly rounded: bit for bit the same value needs
//                    the same arithmetic, see to_double()), a text with a
//                    stray character is NA where libcudf may keep a prefix, a
//                    logical takes readr's spellings only, a date is
//                    YYYY-MM-DD or YYYY/MM/DD with a day that exists.
//   gpu_csv_sample() the same read as text, of which only the rows readr
//                    samples to guess a type leave (so the guess never holds
//                    the whole file's text on the device after it returns).
//
// C++ never raises a condition R classifies: what R must report (a value that
// could not be converted) is counted in attributes on the returned pointer
// and R warns. libcudf's own exceptions pass through as C++ errors and R maps
// them.

#include "cuplyr_compat.hpp"
#include <variant>  // libcudf 26.10's cudf/ast/expressions.hpp uses std::variant without including it
#include "gpu_table.hpp"
#include "r_strings.hpp"
#include "cuda_utils.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/csv.hpp>
#include <cudf/io/types.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/aggregation.hpp>
#include <cudf/replace.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/char_types/char_types.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/convert/convert_datetime.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/strings/extract.hpp>
#include <cudf/strings/padding.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/replace.hpp>
#include <cudf/strings/slice.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/strip.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <Rcpp.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using namespace Rcpp;

namespace {

using ColPtr = std::unique_ptr<cudf::column>;

// kvikio's compatibility mode: see kvikio_defaults() in src/io_parquet.cpp (the
// same variable, set once, never over a value the user chose).
void csv_kvikio_defaults() {
    static std::once_flag once;
    std::call_once(once, [] { setenv("KVIKIO_COMPAT_MODE", "ON", 0); });
}

std::vector<std::string> utf8_vector(const CharacterVector& x) {
    std::vector<std::string> out;
    out.reserve(x.size());
    for (R_xlen_t i = 0; i < x.size(); ++i) out.push_back(cuplyr::r_string_utf8(STRING_ELT(x, i)));
    return out;
}

// -----------------------------------------------------------------------------
// Small column helpers
// -----------------------------------------------------------------------------

cudf::data_type dt(cudf::type_id id) { return cudf::data_type{id}; }

ColPtr binop(const cudf::column_view& a, const cudf::column_view& b, cudf::binary_operator op,
             cudf::type_id out) {
    return cudf::binary_operation(a, b, op, dt(out));
}

ColPtr binop(const cudf::column_view& a, const cudf::scalar& b, cudf::binary_operator op,
             cudf::type_id out) {
    return cudf::binary_operation(a, b, op, dt(out));
}

cudf::numeric_scalar<double> dscalar(double v) { return cudf::numeric_scalar<double>(v); }
cudf::numeric_scalar<int64_t> iscalar(int64_t v) { return cudf::numeric_scalar<int64_t>(v); }

ColPtr cast(const cudf::column_view& c, cudf::type_id id) { return cudf::cast(c, dt(id)); }

// The same bytes as another type of the same width (a timestamp is its integer
// count; cudf::cast() only makes a timestamp from a duration). Copies, so the
// result owns its data.
ColPtr reinterpret(const cudf::column_view& c, cudf::type_id id) {
    return std::make_unique<cudf::column>(cudf::bit_cast(c, dt(id)));
}

// `rows` where `mask` is true, else `otherwise` (a column of the same type).
ColPtr pick(const cudf::column_view& yes, const cudf::column_view& no, const cudf::column_view& mask) {
    return cudf::copy_if_else(yes, no, mask);
}

ColPtr pick(const cudf::scalar& yes, const cudf::column_view& no, const cudf::column_view& mask) {
    return cudf::copy_if_else(yes, no, mask);
}

ColPtr pick(const cudf::column_view& yes, const cudf::scalar& no, const cudf::column_view& mask) {
    return cudf::copy_if_else(yes, no, mask);
}

// The column with its null mask set to `valid` (a null `valid` row is null).
void set_valid(cudf::column& col, const cudf::column_view& valid) {
    auto mask = cudf::bools_to_mask(valid);
    col.set_null_mask(std::move(*mask.first), mask.second);
}

// Rows of `strs` that match `pattern` (an anchored regex): a BOOL8 column, no nulls
// for a non-null input (a null row is false: callers only match non-null rows).
ColPtr matches(const cudf::column_view& strs, const std::string& pattern) {
    auto prog = cudf::strings::regex_program::create(pattern);
    auto out = cudf::strings::matches_re(cudf::strings_column_view(strs), *prog);
    if (out->has_nulls()) {
        auto zero = cudf::numeric_scalar<bool>(false);
        out = cudf::replace_nulls(out->view(), zero);
    }
    return out;
}

// A BOOL8 column of `n` identical values.
ColPtr all_bool(cudf::size_type n, bool v) {
    return cudf::make_column_from_scalar(cudf::numeric_scalar<bool>(v), n);
}

ColPtr land(const cudf::column_view& a, const cudf::column_view& b) {
    return binop(a, b, cudf::binary_operator::LOGICAL_AND, cudf::type_id::BOOL8);
}

ColPtr lor(const cudf::column_view& a, const cudf::column_view& b) {
    return binop(a, b, cudf::binary_operator::LOGICAL_OR, cudf::type_id::BOOL8);
}

// -----------------------------------------------------------------------------
// Cleaning: trim, then the `na` strings
// -----------------------------------------------------------------------------

// readr (vroom) trims spaces and tabs around a field, a quoted one too.
ColPtr trim_ws(const cudf::column_view& strs) {
    return cudf::strings::strip(cudf::strings_column_view(strs), cudf::strings::side_type::BOTH,
                                cudf::string_scalar(" \t"));
}

// `strs` (trimmed) with a null wherever the text is one of `na`.
ColPtr null_na(ColPtr strs, const std::vector<std::string>& na) {
    if (na.empty()) return strs;
    ColPtr is_na;
    for (const auto& s : na) {
        auto hit = binop(strs->view(), cudf::string_scalar(s), cudf::binary_operator::EQUAL,
                         cudf::type_id::BOOL8);
        is_na = is_na ? lor(is_na->view(), hit->view()) : std::move(hit);
    }
    auto keep = cudf::unary_operation(is_na->view(), cudf::unary_operator::NOT);
    set_valid(*strs, keep->view());
    return strs;
}

// -----------------------------------------------------------------------------
// Conversions: the text of a column (trimmed, null where it is an `na` string)
// to the type R asked for. A text that is not of that type gives null.
// -----------------------------------------------------------------------------

ColPtr str_const(cudf::size_type n, const std::string& v) {
    return cudf::make_column_from_scalar(cudf::string_scalar(v), n);
}

// `valid` with a null (a null text) counted as false.
ColPtr no_nulls(ColPtr b) {
    if (!b->has_nulls()) return b;
    return cudf::replace_nulls(b->view(), cudf::numeric_scalar<bool>(false));
}

ColPtr not_(const cudf::column_view& b) { return cudf::unary_operation(b, cudf::unary_operator::NOT); }

// The strings column `c` with null as "".
ColPtr fill_empty(ColPtr c) {
    if (!c->has_nulls()) return c;
    return cudf::replace_nulls(c->view(), cudf::string_scalar(""));
}

// Digits "123" (no sign, no nulls, possibly "") as INT64: "0" is put in front so
// that "" is 0 (leading zeros are harmless, up to INT64's 18 safe digits).
ColPtr digits_to_int64(const cudf::column_view& digits) {
    auto zero = str_const(digits.size(), "0");
    auto joined = cudf::strings::concatenate(cudf::table_view({zero->view(), digits}), cudf::string_scalar(""));
    return cudf::strings::to_integers(cudf::strings_column_view(joined->view()), dt(cudf::type_id::INT64));
}

// Does `txt` hold the text `s`?
ColPtr equals(const cudf::column_view& txt, const std::string& s) {
    return no_nulls(binop(txt, cudf::string_scalar(s), cudf::binary_operator::EQUAL, cudf::type_id::BOOL8));
}

// `n` valid rows of `txt` that are one of `spellings`.
ColPtr one_of(const cudf::column_view& txt, const std::vector<std::string>& spellings) {
    ColPtr any = all_bool(txt.size(), false);
    for (const auto& s : spellings) any = lor(any->view(), equals(txt, s)->view());
    return any;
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
    auto yes = one_of(txt, {"T", "t", "True", "TRUE", "true", "1"});
    auto no = one_of(txt, {"F", "f", "False", "FALSE", "false", "0"});
    auto ok = lor(yes->view(), no->view());
    return finish(std::move(yes), txt, ok->view());
}

// The number of true rows of `b` (no nulls).
int64_t count_true(const cudf::column_view& b) {
    if (b.size() == 0) return 0;
    auto n = cudf::reduce(b, *cudf::make_sum_aggregation<cudf::reduce_aggregation>(), dt(cudf::type_id::INT64));
    return static_cast<cudf::numeric_scalar<int64_t>*>(n.get())->value();
}

// readr's integer: [-]digits that fit R's integer (INT32 without its NA, INT_MIN),
// or with `wide` (integer64) INT64 without its NA.
Converted to_integer(const cudf::column_view& txt, bool wide) {
    auto shape = matches(txt, "^-?[0-9]+$");
    auto fits = no_nulls(cudf::strings::is_integer(cudf::strings_column_view(txt), dt(cudf::type_id::INT64)));
    auto parsable = land(shape->view(), fits->view());
    // (a text that doesn't parse is replaced by "0", so that the parse sees digits only)
    auto safe = pick(txt, cudf::string_scalar("0"), parsable->view());
    auto v = cudf::strings::to_integers(cudf::strings_column_view(safe->view()), dt(cudf::type_id::INT64));
    ColPtr in_range;
    if (wide) {
        in_range = no_nulls(binop(v->view(), iscalar(std::numeric_limits<int64_t>::min()),
                                  cudf::binary_operator::NOT_EQUAL, cudf::type_id::BOOL8));
    } else {
        auto lo = no_nulls(binop(v->view(), iscalar(-2147483647), cudf::binary_operator::GREATER_EQUAL,
                                 cudf::type_id::BOOL8));
        auto hi = no_nulls(binop(v->view(), iscalar(2147483647), cudf::binary_operator::LESS_EQUAL,
                                 cudf::type_id::BOOL8));
        in_range = land(lo->view(), hi->view());
    }
    auto ok = land(parsable->view(), in_range->view());
    // a whole number that R (or the INT64) cannot hold is counted apart from a text that is no number
    auto over = land(shape->view(), not_(ok->view())->view());
    auto out = finish(wide ? std::move(v) : cast(v->view(), cudf::type_id::INT32), txt, ok->view());
    out.int_over = count_true(over->view());
    return out;
}

// The groups of `pattern` in the rows of `txt` that match it, as strings with "" for a
// group that did not take part (a row that does not match: all "").
std::vector<ColPtr> groups_of(const cudf::column_view& txt, const std::string& pattern) {
    auto prog = cudf::strings::regex_program::create(pattern);
    auto tbl = cudf::strings::extract(cudf::strings_column_view(txt), *prog);
    std::vector<ColPtr> out;
    for (auto& c : tbl->release()) out.push_back(fill_empty(std::move(c)));
    return out;
}

ColPtr i32_const(cudf::size_type n, int32_t v) {
    return cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>(v), n);
}

// min(col, v) and max(col, v) of a column without nulls.
ColPtr min_with(const cudf::column_view& col, const cudf::scalar& v) {
    auto over = no_nulls(binop(col, v, cudf::binary_operator::GREATER, cudf::type_id::BOOL8));
    return pick(v, col, over->view());
}

ColPtr max_with(const cudf::column_view& col, const cudf::scalar& v) {
    auto under = no_nulls(binop(col, v, cudf::binary_operator::LESS, cudf::type_id::BOOL8));
    return pick(v, col, under->view());
}

// -----------------------------------------------------------------------------
// Doubles: readr's own arithmetic
// -----------------------------------------------------------------------------

// vroom's bsd_strtod(), the parser behind readr's doubles, on the GPU column by
// column. It is not correctly rounded: it reads at most 18 digits as two
// integers, makes `1e9 * frac1 + frac2` in double, multiplies or divides by a
// power of ten built from a table, and so for a text with many digits its
// value can differ in the last bit from the nearest double. The same
// operations in the same order give the same bits (IEEE double on the device;
// no multiply-add is fused because each step is one libcudf kernel). Quirks it
// has are kept: an exponent over 307 is clamped to 307 (1e400 is 1e307), the
// exponent letters are e, s, f, d, l in either case, and no digit after the
// letter is a zero exponent.
Converted to_double(const cudf::column_view& txt, char decimal) {
    const std::string dm = decimal == ',' ? "[,]" : "[.]";
    const auto n = txt.size();
    auto shape = matches(txt, "^[+-]?(?:[0-9]+" + dm + "?[0-9]*|" + dm +
                                  "[0-9]+)(?:[eEsSfFdDlL][+-]?[0-9]*)?$");
    auto special = matches(txt, "^[+-]?(?:[iI][nN][fF]|[nN][aA][nN])$");

    // groups: sign, integer digits, fraction digits, exponent sign, exponent digits
    auto g = groups_of(txt, "^([+-]?)([0-9]*)(?:" + dm + "([0-9]*))?(?:[eEsSfFdDlL]([+-]?)([0-9]*))?$");
    auto digits = cudf::strings::concatenate(cudf::table_view({g[1]->view(), g[2]->view()}),
                                             cudf::string_scalar(""));
    auto total = cudf::strings::count_characters(cudf::strings_column_view(digits->view()));
    auto int_len = cudf::strings::count_characters(cudf::strings_column_view(g[1]->view()));
    // the mantissa keeps 18 digits at most, the first (mant - 9) of them, if
    // there are more than 9, are frac1 and the next (up to) 9 frac2
    auto mant = min_with(total->view(), cudf::numeric_scalar<int32_t>(18));
    auto n1 = max_with(binop(mant->view(), cudf::numeric_scalar<int32_t>(9), cudf::binary_operator::SUB,
                             cudf::type_id::INT32)->view(),
                       cudf::numeric_scalar<int32_t>(0));
    auto zero = i32_const(n, 0);
    auto d1 = cudf::strings::slice_strings(cudf::strings_column_view(digits->view()), zero->view(), n1->view());
    auto d2 = cudf::strings::slice_strings(cudf::strings_column_view(digits->view()), n1->view(), mant->view());
    auto f1 = cast(digits_to_int64(d1->view())->view(), cudf::type_id::FLOAT64);
    auto f2 = cast(digits_to_int64(d2->view())->view(), cudf::type_id::FLOAT64);
    auto fraction = binop(*binop(f1->view(), dscalar(1000000000.0), cudf::binary_operator::MUL,
                                 cudf::type_id::FLOAT64),
                          f2->view(), cudf::binary_operator::ADD, cudf::type_id::FLOAT64);

    // the decimal exponent: what the point and the dropped digits move, plus the written one
    auto e = digits_to_int64(g[4]->view());
    e = min_with(max_with(e->view(), iscalar(0))->view(), iscalar(100000));
    auto e_neg = equals(g[3]->view(), "-");
    auto e_signed = pick(*binop(e->view(), iscalar(-1), cudf::binary_operator::MUL, cudf::type_id::INT64), e->view(),
                         e_neg->view());
    auto frac_exp = cast(binop(int_len->view(), mant->view(), cudf::binary_operator::SUB,
                               cudf::type_id::INT32)->view(), cudf::type_id::INT64);
    auto exp_total = binop(frac_exp->view(), e_signed->view(), cudf::binary_operator::ADD, cudf::type_id::INT64);
    auto shrinks = no_nulls(binop(exp_total->view(), iscalar(0), cudf::binary_operator::LESS, cudf::type_id::BOOL8));
    auto abs_exp = pick(*binop(exp_total->view(), iscalar(-1), cudf::binary_operator::MUL, cudf::type_id::INT64),
                        exp_total->view(), shrinks->view());
    abs_exp = min_with(abs_exp->view(), iscalar(307));

    // 10^exp by binary powers, in the table's order
    static const double powers[] = {1e1, 1e2, 1e4, 1e8, 1e16, 1e32, 1e64, 1e128, 1e256};
    ColPtr scale = cudf::make_column_from_scalar(dscalar(1.0), n);
    for (int i = 0; i < 9; ++i) {
        auto shifted = binop(abs_exp->view(), iscalar(i), cudf::binary_operator::SHIFT_RIGHT, cudf::type_id::INT64);
        auto bit = binop(shifted->view(), iscalar(1), cudf::binary_operator::BITWISE_AND, cudf::type_id::INT64);
        auto set = no_nulls(binop(bit->view(), iscalar(1), cudf::binary_operator::EQUAL, cudf::type_id::BOOL8));
        auto factor = cudf::copy_if_else(dscalar(powers[i]), dscalar(1.0), set->view());
        scale = binop(scale->view(), factor->view(), cudf::binary_operator::MUL, cudf::type_id::FLOAT64);
    }
    auto divided = binop(fraction->view(), scale->view(), cudf::binary_operator::TRUE_DIV, cudf::type_id::FLOAT64);
    auto multiplied = binop(fraction->view(), scale->view(), cudf::binary_operator::MUL, cudf::type_id::FLOAT64);
    auto magnitude = pick(divided->view(), multiplied->view(), shrinks->view());
    auto negative = equals(g[0]->view(), "-");
    auto value = binop(magnitude->view(),
                       *cudf::copy_if_else(dscalar(-1.0), dscalar(1.0), negative->view()),
                       cudf::binary_operator::MUL, cudf::type_id::FLOAT64);

    // Inf, -Inf and NaN, any case
    auto is_nan = matches(txt, "^[+-]?[nN][aA][nN]$");
    auto txt_neg = matches(txt, "^-");
    auto inf_val = cudf::copy_if_else(dscalar(-std::numeric_limits<double>::infinity()),
                                      dscalar(std::numeric_limits<double>::infinity()), txt_neg->view());
    auto special_val = pick(*cudf::make_column_from_scalar(dscalar(std::numeric_limits<double>::quiet_NaN()), n),
                            inf_val->view(), is_nan->view());
    value = pick(special_val->view(), value->view(), special->view());

    auto ok = lor(shape->view(), special->view());
    return finish(std::move(value), txt, ok->view());
}

// -----------------------------------------------------------------------------
// Dates and date-times
// -----------------------------------------------------------------------------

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
    auto same = no_nulls(binop(back->view(), safe->view(), cudf::binary_operator::EQUAL, cudf::type_id::BOOL8));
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

// readr's ISO 8601 date-time as UTC microseconds: YYYY-MM-DD, then optionally T or
// a space and HH, HH:MM, HH:MM:SS or HH:MM:SS.fraction, then optionally Z, +HH,
// +HHMM or +HH:MM. A second of 60 carries into the next minute, as readr has it.
// A fraction past microseconds is cut. (The compact 20200101T100000 is not read.)
Converted to_datetime(const cudf::column_view& txt) {
    const auto n = txt.size();
    const std::string pattern =
        "^([0-9]{4})-([0-9]{2})-([0-9]{2})(?:[T ]([0-9]{2})(?::([0-9]{2})(?::([0-9]{2})(?:[.]([0-9]+))?)?)?)?"
        "(Z|[+-][0-9]{2}(?::?[0-9]{2})?)?$";
    auto shape = matches(txt, pattern);
    auto g = groups_of(txt, pattern);  // Y M D h m s fraction offset
    auto date_text = cudf::strings::concatenate(cudf::table_view({g[0]->view(), g[1]->view(), g[2]->view()}),
                                                cudf::string_scalar("-"));
    auto parsed = parse_days(date_text->view(), shape->view());
    auto days = cast(reinterpret(parsed.days->view(), cudf::type_id::INT32)->view(), cudf::type_id::INT64);

    auto hh = digits_to_int64(g[3]->view());
    auto mm = digits_to_int64(g[4]->view());
    auto ss = digits_to_int64(g[5]->view());
    auto in_range = land(
        land(no_nulls(binop(hh->view(), iscalar(23), cudf::binary_operator::LESS_EQUAL, cudf::type_id::BOOL8))->view(),
             no_nulls(binop(mm->view(), iscalar(59), cudf::binary_operator::LESS_EQUAL, cudf::type_id::BOOL8))->view())->view(),
        no_nulls(binop(ss->view(), iscalar(60), cudf::binary_operator::LESS_EQUAL, cudf::type_id::BOOL8))->view());

    // the fraction: its first six digits, "5" is .500000
    auto frac_padded = cudf::strings::concatenate(cudf::table_view({g[6]->view(), str_const(n, "000000")->view()}),
                                                  cudf::string_scalar(""));
    auto frac6 = cudf::strings::slice_strings(cudf::strings_column_view(frac_padded->view()), i32_const(n, 0)->view(),
                                              i32_const(n, 6)->view());
    auto micros = digits_to_int64(frac6->view());

    // the offset: Z or empty is 0; +HH, +HHMM, +HH:MM
    auto o = groups_of(g[7]->view(), "^(?:([+-])([0-9]{2}):?([0-9]{2})?)?$");
    auto oh = digits_to_int64(o[1]->view());
    auto om = digits_to_int64(o[2]->view());
    auto off_secs = binop(*binop(oh->view(), iscalar(3600), cudf::binary_operator::MUL, cudf::type_id::INT64),
                          *binop(om->view(), iscalar(60), cudf::binary_operator::MUL, cudf::type_id::INT64),
                          cudf::binary_operator::ADD, cudf::type_id::INT64);
    auto off_signed = binop(off_secs->view(),
                            *cudf::copy_if_else(iscalar(-1), iscalar(1), equals(o[0]->view(), "-")->view()),
                            cudf::binary_operator::MUL, cudf::type_id::INT64);

    auto day_secs = binop(days->view(), iscalar(86400), cudf::binary_operator::MUL, cudf::type_id::INT64);
    auto clock = binop(*binop(hh->view(), iscalar(3600), cudf::binary_operator::MUL, cudf::type_id::INT64),
                       *binop(mm->view(), iscalar(60), cudf::binary_operator::MUL, cudf::type_id::INT64),
                       cudf::binary_operator::ADD, cudf::type_id::INT64);
    clock = binop(clock->view(), ss->view(), cudf::binary_operator::ADD, cudf::type_id::INT64);
    auto secs = binop(*binop(day_secs->view(), clock->view(), cudf::binary_operator::ADD, cudf::type_id::INT64),
                      off_signed->view(), cudf::binary_operator::SUB, cudf::type_id::INT64);
    auto total = binop(*binop(secs->view(), iscalar(1000000), cudf::binary_operator::MUL, cudf::type_id::INT64),
                       micros->view(), cudf::binary_operator::ADD, cudf::type_id::INT64);
    auto ok = land(parsed.ok->view(), in_range->view());
    return finish(reinterpret(total->view(), cudf::type_id::TIMESTAMP_MICROSECONDS), txt, ok->view());
}

// The libcudf read of `use_cols`, every one as STRING, in file order.
// `names` are the file's columns, all of them (the header is read in the
// calling language, which repairs the names); `skiprows` records come before
// the first row, which is the header when `header` is true (libcudf drops it).
// R counts the records (a quoted field with a line end in it is one) and the
// lines of only spaces or tabs before the header, which libcudf would take for
// the header. (The decimal mark is not given to libcudf: it reads text, and
// refuses a mark equal to the delimiter.)
cudf::io::table_with_metadata read_text(const std::string& path, const std::vector<std::string>& names,
                                        const std::vector<std::string>& use_cols, bool header,
                                        double skiprows, double nrows, const std::string& delim,
                                        const std::string& quote) {
    csv_kvikio_defaults();
    std::map<std::string, cudf::data_type> types;
    for (const auto& c : use_cols) types[c] = dt(cudf::type_id::STRING);
    auto builder = cudf::io::csv_reader_options::builder(cudf::io::source_info(path))
                       .names(names)
                       .header(header ? 0 : -1)
                       .skiprows(static_cast<cudf::size_type>(skiprows))
                       .delimiter(delim[0])
                       .compression(cudf::io::compression_type::NONE)
                       .keep_default_na(false)
                       .na_filter(false)
                       .mangle_dupe_cols(false)
                       .dtypes(types)
                       .use_cols_names(use_cols);
    if (quote.empty()) {
        builder.quoting(cudf::io::quote_style::NONE);
    } else {
        // libcudf takes the quotes off a field that is quoted from its first to its last
        // byte; with detect_whitespace_around_quotes also off one with spaces outside them
        // (` "x" `), as readr does (the header of libcudf says it has no effect with
        // doublequote on: on 26.10 it does)
        builder.quotechar(quote[0]).doublequote(true).detect_whitespace_around_quotes(true);
    }
    if (nrows >= 0) builder.nrows(static_cast<cudf::size_type>(nrows));
    return cudf::io::read_csv(builder.build());
}

struct RawRead {
    std::vector<ColPtr> cols;  // the columns of `want`, in that order, as text; no blank lines
    int64_t rows = 0;
};

// A text that is missing or only spaces and tabs.
ColPtr blank_or_null(const cudf::column_view& c) {
    return lor(cudf::is_null(c)->view(), matches(c, "^[ \\t]*$")->view());
}

// The read of `want`, as libcudf parsed them (not trimmed, no `na`), without the lines of
// only spaces and tabs, which readr skips and libcudf reads as a row (it skips only a line
// whose first byte is a line end). Such a row has a first field of spaces and nothing in
// the others. libcudf can't tell a field that is absent from an empty one (before a line end
// it skips, it reads an absent field as empty), so "nothing" is missing, empty or spaces,
// and a row like `  ,` goes too. This reads the first column, and when one of its fields
// is only spaces the second and the last too: a column that is not read is not looked at.
// `nrows` counts the rows that are left: when lines were dropped from the first `nrows`, more
// are read.
RawRead read_raw(const std::string& path, const std::vector<std::string>& names,
                 const std::vector<std::string>& want, bool header, double skiprows, double nrows,
                 const std::string& delim, const std::string& quote) {
    std::vector<std::string> use = want;
    auto add = [&use](const std::string& name) {
        if (std::find(use.begin(), use.end(), name) == use.end()) {
            use.push_back(name);
            return true;
        }
        return false;
    };
    if (!names.empty()) add(names[0]);
    bool widened = false;
    double limit = nrows;
    for (;;) {
        auto res = read_text(path, names, use, header, skiprows, limit, delim, quote);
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
        if (!names.empty()) {
            // (one cheap pass over every row, which finds a field of any white space; the exact
            // test, spaces and tabs, is made on the few it finds)
            const auto first = cols[find(names[0])]->view();
            drop = cudf::strings::all_characters_of_type(cudf::strings_column_view(first),
                                                         cudf::strings::string_character_types::SPACE);
            drop = no_nulls(std::move(drop));
            if (count_true(drop->view()) == 0) {
                drop.reset();
            } else if (!widened) {
                widened = true;
                bool grew = names.size() > 1 && add(names[1]);
                grew = add(names.back()) || grew;
                if (grew) continue;
            }
        }
        if (drop) {
            drop = land(drop->view(), matches(cols[find(names[0])]->view(), "^[ \\t]+$")->view());
            for (size_t j = 0; j < cols.size(); ++j) {
                if (info[j].name != names[0]) drop = land(drop->view(), blank_or_null(cols[j]->view())->view());
            }
        }
        const int64_t dropped = drop ? count_true(drop->view()) : 0;
        const int64_t kept = rows - dropped;
        if (nrows >= 0 && kept < nrows && static_cast<double>(rows) >= limit && dropped > 0) {
            limit += static_cast<double>(nrows - kept);  // the limit cut into rows that are there
            continue;
        }
        RawRead out;
        std::vector<size_t> at;
        for (const auto& w : want) at.push_back(find(w));
        if (dropped == 0) {
            for (size_t j : at) out.cols.push_back(std::move(cols[j]));
            out.rows = rows;
        } else {
            std::vector<cudf::column_view> views;
            for (size_t j : at) views.push_back(cols[j]->view());
            auto keep = not_(drop->view());
            auto filtered = cudf::apply_boolean_mask(cudf::table_view(views), keep->view());
            for (auto& c : filtered->release()) out.cols.push_back(std::move(c));
            out.rows = kept;
        }
        cols.clear();
        if (nrows >= 0 && out.rows > static_cast<int64_t>(nrows)) {
            for (auto& c : out.cols) {
                auto head = cudf::slice(c->view(), std::vector<cudf::size_type>{0, static_cast<cudf::size_type>(nrows)})[0];
                c = std::make_unique<cudf::column>(head);
            }
            out.rows = static_cast<int64_t>(nrows);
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

// -----------------------------------------------------------------------------
// One column, from text to its type
// -----------------------------------------------------------------------------

// Rows converted at a time. The conversions of a double or a date-time hold dozens
// of columns the length of what they convert, so a column is converted in slices
// of this many rows and the pieces joined: the memory is bounded by the slice, not
// by the file.
constexpr cudf::size_type kSliceRows = 1 << 20;

Converted convert_text(const std::string& kind, const cudf::column_view& txt, char decimal) {
    if (kind == "FLOAT64") return to_double(txt, decimal);
    if (kind == "INT32") return to_integer(txt, false);
    if (kind == "INT64") return to_integer(txt, true);
    if (kind == "BOOL8") return to_logical(txt);
    if (kind == "TIMESTAMP_DAYS") return to_date(txt);
    if (kind == "TIMESTAMP_MICROSECONDS") return to_datetime(txt);
    Rcpp::stop("unknown csv column type '%s'", kind.c_str());
}

// `raw` (as libcudf parsed it) as `kind`: trimmed, the `na` strings missing, converted.
// `raw` is released as soon as it is not needed.
Converted convert_column(ColPtr& raw, const std::string& kind, const std::vector<std::string>& nas,
                         char decimal) {
    Converted out;
    if (kind == "STRING") {
        out.col = null_na(trim_ws(raw->view()), nas);
        raw.reset();
        return out;
    }
    const int64_t n = raw->size();
    std::vector<ColPtr> parts;
    for (int64_t from = 0; from == 0 || from < n; from += kSliceRows) {
        const int64_t to = std::min<int64_t>(from + kSliceRows, n);
        auto piece = cudf::slice(raw->view(), std::vector<cudf::size_type>{static_cast<cudf::size_type>(from),
                                                                           static_cast<cudf::size_type>(to)})[0];
        auto txt = null_na(trim_ws(piece), nas);
        auto conv = convert_text(kind, txt->view(), decimal);
        out.bad += conv.bad;
        out.int_over += conv.int_over;
        parts.push_back(std::move(conv.col));
    }
    raw.reset();
    if (parts.size() == 1) {
        out.col = std::move(parts[0]);
    } else {
        std::vector<cudf::column_view> views;
        for (const auto& p : parts) views.push_back(p->view());
        out.col = cudf::concatenate(views);
    }
    return out;
}

}  // namespace

// [[Rcpp::export]]
NumericVector gpu_csv_guess_rows(double rows, double guess_max) {
    const auto idx = guess_rows(rows, guess_max);
    return NumericVector(idx.begin(), idx.end());
}

// Read `use_cols` of the CSV file `path` and return them, in the order of
// `use_cols`, as a table of the types in `targets` (see the top of this file).
// [[Rcpp::export]]
SEXP gpu_csv_read(std::string path, CharacterVector names, CharacterVector use_cols,
                  CharacterVector targets, bool header, double skiprows, double nrows,
                  std::string delim, std::string quote, CharacterVector na, std::string decimal) {
    using namespace cuplyr;
    const auto want = utf8_vector(use_cols);
    auto raw = read_raw(path, utf8_vector(names), want, header, skiprows, nrows, delim, quote);
    const auto nas = utf8_vector(na);
    const auto kinds = utf8_vector(targets);
    if (kinds.size() != want.size()) Rcpp::stop("one target type per column");
    std::vector<SharedColumn> out;
    out.reserve(want.size());
    NumericVector bad(want.size());
    NumericVector over(want.size());
    for (size_t k = 0; k < want.size(); ++k) {
        auto conv = convert_column(raw.cols[k], kinds[k], nas, decimal[0]);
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

// The rows of `use_cols` readr samples to guess a type (see guess_rows()), as text
// (trimmed, the `na` strings missing), with the number of rows of the file in the
// attribute `rows`. The whole file is parsed, to know how many rows there are, and
// only the sample leaves this function.
// [[Rcpp::export]]
SEXP gpu_csv_sample(std::string path, CharacterVector names, CharacterVector use_cols, bool header,
                    double skiprows, double nrows, std::string delim, std::string quote,
                    CharacterVector na, double guess_max) {
    using namespace cuplyr;
    const auto want = utf8_vector(use_cols);
    auto raw = read_raw(path, utf8_vector(names), want, header, skiprows, nrows, delim, quote);
    const auto nas = utf8_vector(na);
    const auto idx = guess_rows(static_cast<double>(raw.rows), guess_max);
    std::vector<cudf::column_view> views;
    for (const auto& c : raw.cols) views.push_back(c->view());
    std::unique_ptr<cudf::table> sample;
    if (idx.empty()) {
        sample = cudf::empty_like(cudf::table_view(views));
    } else {
        auto stream = cudf::get_default_stream();
        rmm::device_uvector<cudf::size_type> d_idx(idx.size(), stream);
        check_cuda(cudaMemcpy(d_idx.data(), idx.data(), idx.size() * sizeof(cudf::size_type),
                              cudaMemcpyHostToDevice),
                   "csv sample gather map upload");
        cudf::column_view gather_map(cudf::device_span<cudf::size_type const>(d_idx.data(), d_idx.size()));
        sample = cudf::gather(cudf::table_view(views), gather_map, cudf::out_of_bounds_policy::DONT_CHECK,
                              stream, rmm::mr::get_current_device_resource_ref());
    }
    raw.cols.clear();
    std::vector<SharedColumn> out;
    for (auto& c : sample->release()) {
        out.push_back(share_column(null_na(trim_ws(c->view()), nas)));
    }
    auto xp = make_gpu_table_xptr(std::move(out));
    SEXP result = xp;
    Rf_setAttrib(result, Rf_install("rows"), Rf_ScalarReal(static_cast<double>(raw.rows)));
    return result;
}
