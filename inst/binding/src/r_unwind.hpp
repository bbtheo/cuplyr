// R errors without a leak: R API calls that can jump (longjmp) while C++ objects are alive.
#ifndef CUPLYR_R_UNWIND_HPP
#define CUPLYR_R_UNWIND_HPP

#include <Rcpp.h>

#include <csetjmp>

namespace cuplyr {

// R_UnwindProtect() with a continuation token made in advance.
//
// An R error inside a region does not longjmp past this frame: R_UnwindProtect stops
// it, and run_protected() throws it on as Rcpp::LongjumpException, so the C++ frames
// above unwind (their destructors run) and Rcpp's END_RCPP resumes R's error.
// Rcpp::unwindProtect() does the same but makes its token, itself an R allocation, on
// entry, while the caller already holds C++ objects; this token is made first in the
// export. It stays preserved until R's error has resumed (END_RCPP releases it) or,
// without a jump, until the destructor. It serves any number of regions in turn: a
// region's value is kept in the token (R_UnwindProtect stores it there), so it stays
// protected only until the next region ends. The caller stores it in a protected
// result (or a Shield) before it runs another R call.
//
// The function under run_protected() must not throw and must hold nothing with a
// destructor: a C++ exception must not cross R_UnwindProtect's C frames, and an R
// error skips that function's own frame.
class UnwindToken {
public:
    UnwindToken() {
        token_ = PROTECT(R_MakeUnwindCont());
        R_PreserveObject(token_);
        UNPROTECT(1);
    }
    ~UnwindToken() {
        if (!jumped_) R_ReleaseObject(token_);
    }
    UnwindToken(const UnwindToken&) = delete;
    UnwindToken& operator=(const UnwindToken&) = delete;

    // f() under R_UnwindProtect (a region). Its value is kept in the token until the
    // next region ends.
    template <typename F>
    SEXP run_protected(F& f) {
        Jump jump;
        if (setjmp(jump.buf)) {
            jumped_ = true;
            throw Rcpp::LongjumpException(token_);
        }
        return R_UnwindProtect(&call<F>, &f, &jump_back, &jump, token_);
    }

private:
    struct Jump { std::jmp_buf buf; };
    template <typename F>
    static SEXP call(void* f) { return (*static_cast<F*>(f))(); }
    // R calls this once the region is left; after an R error, back to run_protected()
    static void jump_back(void* data, Rboolean jump) {
        if (jump) std::longjmp(static_cast<Jump*>(data)->buf, 1);
    }

    SEXP token_;
    bool jumped_ = false;
};

}  // namespace cuplyr

#endif  // CUPLYR_R_UNWIND_HPP
