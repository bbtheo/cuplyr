## Test environments

* GitHub Actions, without network access and without a GPU:
  * ubuntu-latest, R release
  * ubuntu-latest, R devel
  * macos-latest, R release
* Local Linux with an NVIDIA GPU, R release (the full test suite runs here,
  against the GPU binding)

The GitHub runs use `R CMD check --as-cran --no-manual` with the remote part
of the incoming checks (URL validity, the names CRAN already holds) switched
off (`_R_CHECK_CRAN_INCOMING_REMOTE_=false`), because the check runs without a
network. Before a submission, `urlchecker::url_check()` and the incoming
check with the network on have to be run by hand.

This is a new submission.

## R CMD check results

0 errors | 0 warnings | 2 notes

* checking CRAN incoming feasibility ... NOTE

  `New submission`: this is the package's first submission.

  `Version contains large components (0.2.0.9000)`. This is a development
  version. A release has a 3-part version number, and the note goes away with
  it.

* checking foreign function calls ... NOTE

  `Registration problems: Evaluating '.cuplyr_native$...' during check gives
  error`. The package's native routines are not compiled into the package.
  They live in a separately built binding library that is loaded at run time
  (it needs an NVIDIA GPU and the RAPIDS libcudf library). `R CMD check`
  evaluates the `.Call()` targets on a machine that has no binding, so each of
  them is reported as a registration problem. Every call is guarded: without
  the binding it stops with an error that says how to get it. The package
  itself loads without it (`has_gpu()` is `FALSE`), and the examples, tests
  and vignettes skip what needs a GPU.
