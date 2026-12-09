#!/usr/bin/env bash

# install.sh - no longer installs anything (cuplyr 0.3.0)
#
# It used to build and install cuplyr from source. It now only prints the
# notice below and exits with status 1, whatever its arguments and also when
# piped into bash (`curl ... | bash`), so an old command line explains itself.

cat >&2 <<'DEPRECATED'
install.sh no longer installs anything as of cuplyr 0.3.0.
Install the package with install.packages("cuplyr"), then run cuplyr_install()
in R to download the GPU runtime (no compiler needed). To build the binding
against your own RAPIDS, run cuplyr_install(source = TRUE, prefix = ...) in R;
the prefix needs the CUDA compiler and headers (cuda-nvcc, cuda-cudart-dev).
Until cuplyr 0.3.0 is on CRAN, use the conda package r-cuplyr from the bbtheo
channel (conda install -c bbtheo -c rapidsai -c conda-forge -c nvidia
r-cuplyr), or install the package from GitHub with pak::pak("bbtheo/cuplyr")
and build the binding with cuplyr_install(source = TRUE, prefix = ...).
DEPRECATED
exit 1
