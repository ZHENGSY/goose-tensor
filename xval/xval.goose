// xval/xval.goose -- package entry for the cross-validation ABI.
//
// This package is not part of the library's public API; it exists so that an
// independent implementation (NumPy under Python, in `ref/`) can drive the
// operators over its own buffers. Keeping it outside `tensor/` means the
// shipped package carries no C-ABI surface it does not need.

namespace xval;

import std;
import tensor from "../tensor";
import capi;
