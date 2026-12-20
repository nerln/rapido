#!/bin/sh
# The Python binding loads this specific local filename on both platforms.
set -eu
case "$(uname -s)" in
  Darwin) sh ./compile.sh ;;
  Linux) "${CXX:-c++}" -std=c++17 -O3 -fno-fast-math -ffp-contract=off -fPIC -shared \
           -Wall -Wextra -Werror mesh_render.cpp -o mesh_render.dylib ;;
  *) echo 'Use macOS or Linux (including WSL2)' >&2; exit 1 ;;
esac
