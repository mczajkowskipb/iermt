"""NumPy orders tied values differently on processors with vectorised sorting. The recorded numbers of the tests come from a processor
where NumPy does not use it, so it is switched off here, before NumPy is imported (see "Exact reproduction" in the README)."""
import os
import sys

if "numpy" not in sys.modules:
    os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "AVX2,FMA3,AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL")
