#!/bin/bash
# The KoreGP test programs on libkoregp_vk.so (KoreGP over Vulkan), on
# whatever Vulkan driver the system loader finds: with nvidia bound, the
# proprietary driver. Needs no window and changes nothing on the host.
#
#   layered-suite.sh            every test, pass/fail per test
#   layered-suite.sh bench      the CPU-cost benchmarks (release flavor)
#   layered-suite.sh bench-nvk  record cost on NVK on the DRM shim, where
#                               nothing executes: native KoreGP, KoreGP on
#                               the layer, and plain Vulkan, all three on
#                               the same driver code
#
# KGP_VK_CACHED=1 puts CPU-mapped memory in cached system memory (kgp_vk.c,
# kgpMalloc): the layer reads the texture heap at every submit.
# KGP_VK_DEVICE picks the device by name (default NVIDIA, so that a software
# rasterizer listed beside the GPU is not picked).
set -u
. "$(dirname "$0")/env.sh"
export KGP_VK_DEVICE="${KGP_VK_DEVICE:-NVIDIA}"
unset KGP_TEST_OFFLINE

run() { LD_LIBRARY_PATH="$KGP_PREFIX/lib/x86_64-linux-gnu" timeout 120 "$@"; }

SCENES='200 400 64 1024|200 2000 256 16384|200 20000 256 16384'

if [ "${1:-}" = bench ]; then
   REL="$KGP_ROOT/prefix-release"
   rel() { LD_LIBRARY_PATH="$REL/lib/x86_64-linux-gnu" "$@"; }
   for shape in "2000 100" "200 1000"; do
      echo "dispatch, $shape:"
      kgp_med layered rel "$REL/bin/bench_dispatch_vk" kgp $shape
      kgp_med vulkan rel "$REL/bin/bench_dispatch_vk" vk $shape
   done
   for shape in "2000 100" "500 1000"; do
      echo "draw, $shape:"
      kgp_med layered rel "$REL/bin/kgp_triangle_vk" bench $shape
      kgp_med vulkan rel "$REL/bin/vk_baseline" triangle bench $shape
   done
   echo "$SCENES" | tr '|' '
' | while read -r shape; do
      echo "layered:"; rel "$REL/bin/kgp_scene_vk" $shape
      echo "layered, KGP_VK_CACHED=1:"
      KGP_VK_CACHED=1 rel "$REL/bin/kgp_scene_vk" $shape
      echo "vulkan:"; rel "$REL/bin/vk_scene" $shape 2>/dev/null
   done
   for depth in 1 3; do
      echo "layered, KGP_VK_CACHED=1, $depth in flight:"
      KGP_VK_CACHED=1 rel "$REL/bin/kgp_scene_vk" 200 20000 256 16384 $depth
      echo "vulkan, $depth in flight:"
      rel "$REL/bin/vk_scene" 200 20000 256 16384 $depth 2>/dev/null
   done
   echo "== GPU time on the layer"
   rel "$REL/bin/bench_gpu_vk" saxpy
   exit 0
fi

if [ "${1:-}" = bench-nvk ]; then
   KGP_FLAVOR=release; . "$(dirname "$0")/env.sh"
   export KGP_TEST_OFFLINE=1
   unset KGP_VK_DEVICE   # the only driver listed is NVK, under another name
   export VK_DRIVER_FILES="$KGP_PREFIX/share/vulkan/icd.d/nouveau_icd.x86_64.json"
   B="$KGP_PREFIX/bin"
   for shape in "2000 100" "200 1000"; do
      echo "dispatch, $shape:"
      kgp_med native kgp_offline "$B/bench_dispatch" kgp $shape
      kgp_med layered kgp_offline "$B/bench_dispatch_vk" kgp $shape
      kgp_med vulkan kgp_offline "$B/bench_dispatch" vk $shape
   done
   for shape in "2000 100" "500 1000"; do
      echo "draw, $shape:"
      kgp_med native kgp_offline "$B/kgp_triangle" bench $shape
      kgp_med layered kgp_offline "$B/kgp_triangle_vk" bench $shape
      kgp_med vulkan kgp_offline "$B/vk_baseline" triangle bench $shape
   done
   # The frame time means nothing here: nothing executes on the shim.
   echo "$SCENES" | tr '|' '
' | while read -r shape; do
      echo "native:";  kgp_offline "$B/kgp_scene" $shape | grep -v "frame "
      echo "layered:"; kgp_offline "$B/kgp_scene_vk" $shape | grep -v "frame "
      echo "vulkan:";  kgp_offline "$B/vk_scene" $shape 2>/dev/null | grep -v "frame "
   done
   exit 0
fi

pass=0 fail=0 na=0 failed=""
# A test of something Vulkan cannot express (or of the native frontend's
# own shader checks): expected to fail here, and said so.
x() {   # <reason> <program> [args]
   local reason="$1"; shift
   if run "$KGP_PREFIX/bin/$1_vk" "${@:2}" >/dev/null 2>&1; then
      fail=$((fail + 1)); failed="$failed\n   $* (passed, but is listed as not expressible)"
      echo "FAIL  $* (unexpected pass)"
   else
      na=$((na + 1)); echo "n/a   $*: $reason"
   fi
}
# A test of the native frontend's own checks: not run. Without those checks
# its deliberately wrong programs execute (kgp_validate_vk faulted on the
# GPU and had its channel killed in the sixteenth and seventeenth windows).
skip() {   # <reason> <program> [args]
   na=$((na + 1)); echo "n/a   ${*:2}: $1 (not run)"
}
t() {   # <program> [args]
   local name="$*" out
   if out=$(run "$KGP_PREFIX/bin/$1_vk" "${@:2}" 2>&1); then
      pass=$((pass + 1)); echo "ok    $name"
   else
      fail=$((fail + 1)); failed="$failed\n   $name"
      echo "FAIL  $name"; echo "$out" | tail -4 | sed 's/^/         /'
   fi
}

t kgp_info
t kgp_saxpy
t kgp_prefix_sum
t kgp_scratch
t kgp_indirect
t kgp_spec
skip "the native frontend's shader checks" kgp_reject
skip "the native frontend's validation mode" kgp_validate
x "heap entries written by a shader" kgp_heap
x "heap entries written by a shader" kgp_heap linear
t kgp_copy;  t kgp_copy linear
for v in mip layer 3d; do t kgp_copy $v; done
skip "the native frontend's shader checks" kgp_gfx_pipeline
t kgp_triangle
x "per-draw root pointers in a multi-draw" kgp_triangle multi
x "per-draw root pointers in a multi-draw" kgp_triangle multigpu
for v in indirect depth stencil state mrt srgb rgba16f \
         rgba32f r32f mesh meshindirect task msaa; do
   t kgp_triangle $v
done
t kgp_textured
t kgp_present
t kgp_noapi; t kgp_noapi compute; t kgp_noapi playground
x "split barriers" kgp_split
t kgp_scene 20

echo
echo "$pass passed, $fail failed, $na not expressible in Vulkan"
[ "$fail" = 0 ] || { printf "failed:$failed\n"; exit 1; }
