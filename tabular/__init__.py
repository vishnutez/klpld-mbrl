"""Tabular comparison of transition smoothers on var-gaus (notes/experiment_plan_klpld.md).

The matrices here are small (256 x 256), where multithreaded BLAS is many times slower than one
thread, so the package pins BLAS to one thread unless the caller already chose. Parallelism comes
from running independent fits in separate processes.
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
