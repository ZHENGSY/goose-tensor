// xval/host.goose -- root file for the C ABI build.
//
//   goose --standalone -o build/capi.c --header build/capi.h xval/host.goose
//
// No main runs: the emitted `xt_*` exports are called from `ref/xt.py`.

import std;
import tensor from "../tensor";
import xval from ".";

fn main() {}
