set -eu
export CLANG_MODULE_CACHE_PATH="$PWD/.cache/clang"
mkdir -p "$CLANG_MODULE_CACHE_PATH"
clang++ -O3 -std=c++17 -fno-fast-math -ffp-contract=off -fPIC -dynamiclib -Wall -Wextra -Werror mesh_render.cpp -o mesh_render.dylib
