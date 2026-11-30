# N1 results (compute, proposal M0)

State on 2026-11-21. **N1's exit criteria are met on the TU104.** The
hardware results come from one nouveau window (2026-11-21 07:54, nouveau
with GSP firmware 570.144; logs in `~/koregp/logs/20261121-075415` on the
host). The offline results further down were measured on Mesa's nouveau DRM
shim with the proprietary driver still bound, and are kept because they are
what can be re-run without a window.

A second window (2026-11-22 08:35, logs in `~/koregp/logs/20261122-083504`)
reran everything on the channel as it is now and ran copies and raster for
the first time; see "Second window" below.

An earlier window (2026-11-20 23:46) ran no test; see `test-host.md`.

Pin: Mesa 26.3.1, host kernel 7.0.0-38, Ryzen 7 2700X, RTX 2070 SUPER.

## Terms used in the tables

- **Native**: KoreGP implemented inside the driver (`libkoregp.so`, a Mesa
  frontend on NVK's internals). A KoreGP call writes GPU commands; there
  is no Vulkan in the path.
- **Layered**: the same header implemented on top of Vulkan
  (`libkoregp_vk.so`). The program is unchanged; each KoreGP call becomes
  Vulkan calls into whatever Vulkan driver is underneath (NVK or the
  proprietary NVIDIA driver; the table says which).
- **Vulkan** (or "plain Vulkan", "NVK (Vulkan)"): the same work written by
  hand against Vulkan, without KoreGP (`tests/vk_baseline.c`,
  `bench_dispatch vk`). The baseline.

Unless a table says otherwise all three run on the same NVK build, kernel
driver and shader compiler, so what differs is the API path.

## Exit criteria

| Criterion | Offline | Hardware |
|---|---|---|
| saxpy and prefix sum correct | compile, record and submit cleanly | **correct**, as are scratch and indirect dispatch |
| dispatch CPU cost at parity or better against NVK-Vulkan | better, see below | **better**: 83 – 110 ns against 429 – 610 ns per recorded dispatch |
| a submit carries only pushbuf address ranges; no per-submit bind | VA binds independent of submit count | **confirmed by `strace`**: 8 `VM_BIND` whether 8 or 800 command buffers are submitted |

## On hardware (window of 2026-11-21)

`scripts/host/hardware-suite.sh`, every step passed, no nouveau or GSP
message in the kernel log beyond start-up. Tests ran on the debug build with
result checks on (each compares the GPU's output with a CPU computation);
benchmarks on the release build.

| Step | Result |
|---|---|
| NVK through Vulkan: `vk_saxpy`, `vk_prefix_sum`, `vk_scratch`, `vk_indirect` | pass |
| `kgp_reject`, `kgp_saxpy`, `kgp_prefix_sum`, `kgp_scratch`, `kgp_indirect` | pass |
| the four GPU tests under root convention v1 | pass |
| `kgp_heap linear`, `kgp_heap` (N2: textures through the heap) | pass, both layouts |

Three risks listed in `plan.md` for the first run are settled by this:

- **A compute-only channel works.** KoreGP allocates the compute engine
  alone, which NVK never does; the fallback (`KGP_DEBUG=nvkchan`) was not
  needed.
- **Shader-local memory works** as set up (`kgp_scratch`).
- **A tiled colour texture works in ordinary memory** (delta D4). The tiled
  `kgp_heap` puts 96×40 RGBA8 textures at plain `kgpMalloc` addresses, PTE
  kind 0, where NVK would use a kind-6 alias; CPU upload, texel fetch,
  storage-image write, nearest and linear sampling all return the right
  texels. Not covered: other formats, mips, arrays, 3D, and depth or
  multisampled surfaces, which have their own kinds.

### Dispatch cost

`bench_dispatch`, release build, CPU time of recording only (see "Dispatch
cost" below for the method), alternating the two APIs:

| Run | KoreGP, ns per dispatch | NVK through Vulkan, ns per dispatch |
|---|---|---|
| 2000 buffers × 100 dispatches | 87.2 | 609.9 |
| same | 98.6 | 457.6 |
| same | 109.7 | 448.5 |
| 200 buffers × 1000 dispatches | 83.3 | 429.2 |

Between four and seven times less CPU per dispatch across the runs, about
five in the longest. Both sides cost about
twice what they do on the shim, where upload memory is ordinary RAM.
Other jobs were running on the host during the window, so the spread
between runs is wider than offline. Instruction counts were not taken in the
window; the offline figures stand for those.

Submission costs the same through either API, 8 – 13 µs per command buffer:
it is the kernel's `EXEC` path, which KoreGP does not change.

### What a submit is, to the kernel

`strace` of the benchmark with 8 and with 800 command buffers:

| | `VM_BIND` | `EXEC` |
|---|---|---|
| 8 command buffers | 8 | 27 |
| 800 command buffers | 8 | 819 |

792 more command buffers, 792 more `EXEC` calls, no additional bind and no
other nouveau ioctl whose count changes.

### GPU time of the two root conventions

`bench_gpu`: one saxpy over 16,777,216 elements, wall clock from submit to
the semaphore, 21 runs each, twice.

| Root convention | Best | Median |
|---|---|---|
| v0 | 0.530 ms | 0.532 ms |
| v1 (`KGP_DEBUG=rootv1`) | 0.529 – 0.530 ms | 0.532 ms |

No difference. That is about 380 GB/s of memory traffic (two reads and a
write of 64 MiB each), against a nominal 448 GB/s for this card's memory bus
(my arithmetic from its 256-bit, 14 Gbit/s GDDR6), so this shader is limited
by memory and the nine instructions v1 removes do not show. The benchmark
answers "does v1 cost GPU time" (no) but cannot answer "does v1 save any".
`bench_gpu` does not check its output; the correctness of the same shader is
what `kgp_saxpy` establishes.

## Second window (2026-11-22)

The channel now has the 3D, compute and copy engines (the first window
verified compute alone), so the whole suite ran again. 19 of 20 steps
passed; the one failure was a bug in the test, not in the library.

| Step | Result |
|---|---|
| everything the first window ran (Vulkan twins, N1 tests, root v1, heap in both layouts) | pass |
| `vk_copy`, `vk_copy_linear` (NVK's transfer queue) | pass |
| `kgp_copy_linear`, `kgp_copy` (T7: `kgpMemCpy`, copy to and from a texture, both layouts) | **pass** |
| `kgp_gfx_pipeline` | pass |
| `vk_triangle`, `vk_triangle_indirect` | pass |
| `kgp_triangle` (R6: clear, two instanced indexed quads, both root pointers, readback through the copy engine) | **pass**, all 64×64 pixels |
| `kgp_textured` (R8: a heap texture sampled in the pixel shader) | **pass** |
| `kgp_triangle_indirect` (R9a) | **fail: test bug**, below |

What this settles: the 3D init, the shader binaries and program headers
with roots from `c[31]`, the interface between the two stages, the wait
before the readback and the copy engine reading a render target all work on
the TU104. None of that was visible to the offline comparison.

The indirect failure: the test freed its draw-arguments buffer after
recording the draw and before `kgpSubmit`. `kgpFree` defers against what has
been *submitted*; nothing was in flight, so the buffer was unmapped at once
and the 3D engine's read of it faulted (`fault_addr 0x3ffffdf000`, which is
the buffer's address in the `KGP_DEBUG=vm` log; channel killed, image left
untouched). The library did what `kgp.h` says. The test now frees after the
submit. The indirect draw itself is therefore still unverified on hardware.
The episode also answers an open question from N1: a killed channel does
not affect later tests in the same window (`kgp_textured`, the benchmarks
and the restore all ran clean after it).

`strace`: 12 `VM_BIND` for 8 and for 800 command buffers (four more buffers
at queue creation than before), 27 and 819 `EXEC`.

Dispatch cost, same method as above:

| Run | KoreGP, ns per dispatch | NVK through Vulkan, ns per dispatch |
|---|---|---|
| 2000 buffers × 100 dispatches | 127.6 | 791.7 |
| same | 122.7 | 788.3 |
| same | 144.4 | 788.0 |
| 200 buffers × 1000 dispatches | 108.4 | 789.7 |

Both sides are slower than in the first window by a similar factor (the
host's load differs between windows); the ratio is 5.5 to 7.3. Submission
7 – 11 µs either way.

### Root conventions, second measurement

`bench_gpu`, best / median in ms, 21 runs each:

| Workload | v0 | v1 |
|---|---|---|
| saxpy, 16M elements, 1 dispatch | 5.027 / 5.038 | 0.812 / 0.843 |
| saxpy, 4M elements, 1 dispatch | 0.211 / 0.213 | 0.201 / 0.202 |
| saxpy, 16M elements, 1024 dispatches | 0.696 / 0.723 | 0.636 / 0.665 |
| loop, 1M elements, 1 dispatch | 0.176 / 0.178 | 0.220 / 0.221 |
| loop, 1M elements, 1024 dispatches | 0.245 / 0.249 | 0.444 / 0.448 |

- The first row's v0 figure is an unexplained outlier: the same work took
  0.530 ms in the first window and takes 0.696 ms here when cut into 1024
  dispatches. It was the first GPU benchmark of the window, so order is as
  likely a cause as the convention. The suite now repeats that workload
  last to tell the two apart. Not a basis for any conclusion. (The third
  window showed it is the order.)
- On saxpy, v1 is 5 to 9 % faster.
- On the shader built to favour it (root fields read inside a loop, 26
  instructions against 53), v1 is 25 % *slower* in one dispatch and 81 %
  slower in 1024. The second matches the expected cost of invalidating the
  constant cache on every dispatch; the first is not explained and was not
  investigated.

Nothing here argues for making v1 the default, and one result argues
against. v0 stays.

## Third window (2026-11-22 12:44)

Logs in `~/koregp/logs/20261122-124415`. **Every step passed**, including
`kgp_triangle_indirect` with the test's free moved after the submit, which
closes R9a: the indirect draw is correct on hardware. No fault or killed
channel in the kernel log.

`strace` as before (12 `VM_BIND` either way, 27 and 819 `EXEC`). Dispatch
cost: 109 – 127 ns against 444 – 469 ns over 2000 × 100, 61 ns against
687 ns over 200 × 1000; submission 8 – 12 µs either way.

`bench_gpu`, best / median in ms, in the order run:

| Workload | v0 | v1 |
|---|---|---|
| saxpy, 16M elements, 1 dispatch (first) | 4.916 / 4.927 | 5.061 / 5.088 |
| saxpy, 4M elements, 1 dispatch | 0.167 / 0.169 | 0.166 / 0.170 |
| saxpy, 16M elements, 1024 dispatches | 0.616 / 0.628 | 0.517 / 0.522 |
| loop, 1M elements, 1 dispatch | 0.153 / 0.156 | 0.184 / 0.190 |
| loop, 1M elements, 1024 dispatches | 0.227 / 0.232 | 0.386 / 0.388 |
| saxpy, 16M elements, 1 dispatch (again, last) | 0.599 / 0.601 | 0.593 / 0.598 |

The second window's outlier is an order effect, not a convention effect:
the first GPU benchmark of a window runs about eight times slower under
either convention, and the same workload run last is back at 0.6 ms. The
cause was not investigated (the card's clocks after the swap are the
obvious suspect; the first window did not show it). First-run figures are
to be discarded.

The root-convention picture is the same as in the second window: equal on
a single saxpy dispatch, v1 16 % faster on saxpy in 1024 dispatches, 20 %
slower on the loop shader in one dispatch and 70 % slower in 1024. v0
stays.

## What the offline suite establishes

`meson test --suite koregp-offline`, 38 tests, all passing: the 15 below,
four of them repeated under root convention v1, ten for N2 (`kgp_heap`
and `kgp_copy` in their tiled, linear and root-v1 forms, and for the copies
two Vulkan twins and two pushbuf comparisons), and five for N3
(`init3d_matches_nvk`, `kgp_gfx_pipeline`, `kgp_triangle`, `vk_triangle`,
`triangle_matches_nvk`, and the indirect and textured variants); see
`plan.md`. The hardware
window above ran the 22 that existed then, on a channel with the compute
engine only; everything added since, and the channel as it is now, has not
run on hardware.

| Test | Shows |
|---|---|
| `kgp_info` | device open through nvkmd with no Vulkan object (D8) |
| `kgp_saxpy`, `kgp_prefix_sum`, `kgp_scratch`, `kgp_indirect` | SPIR-V → NIR → NAK with the root convention; memory, pointers, pipelines, recording, barriers, indirect dispatch, multi-buffer submit, semaphores all run |
| `kgp_reject` | bad SPIR-V, an oversized push-constant block, descriptor-set resources, bad sizes, pointers and submits are refused with an error, not a crash |
| `kgp_validate` | (Since 2026-11-24 also the shader-side heap bounds check, correct on the GPU in the twelfth window.) Under `KGP_DEBUG=1`: a CPU pointer as a root, a misaligned root, copies one byte past an allocation, a heap larger than its memory, barriers with empty or unknown stages, a texture over memory too small for it and a command buffer whose memory was freed before submit are all refused; correct use of the same calls is not |
| `vk_saxpy`, `vk_prefix_sum`, `vk_scratch`, `vk_indirect` | the Vulkan twins build and run on the same NVK |
| `push_matches_nvk_*` (4) | **KoreGP pushes exactly what NVK pushes** |
| `no_bind_per_submit` | 4 VA binds whether 8 or 800 command buffers are submitted |
| `kgp_triangle state`, `vk_triangle_state`, `triangle_matches_nvk_state` | added 2026-11-24, offline only so far. Depth bias, a colour write mask and a blend with constant factors, set for the first draw and unset for the second; from the render pass to the first draw KoreGP's methods are NVK's, the bias, the factors, the mask and the constant included |
| `kgp_copy mip`, `layer`, `3d`, their `vk_copy_*` twins and `push_matches_nvk_copy_*` | added 2026-11-24, offline only so far. The copy chain on mip level 1 of a three-level texture, on layer 2 of a three-layer array and on all four slices of a 3D texture. The copy engine's methods are NVK's in each case (50, 50 and 146 of them); addresses are masked in that comparison, so where a level or a layer starts is checked only on hardware, by a shader reading the texture through its own type (`texture2DArray`, `texture3D`, or a one-level view) |
| `kgp_triangle srgb`, `rgba16f`, `rgba32f`, `r32f`, their `vk_triangle_*` twins and `triangle_matches_nvk_*` | added 2026-11-24, offline only so far. The plain triangle scene into a render target of each format, read back at its own texel size; from the render pass to the draw KoreGP's methods are NVK's, the target format among them |
| `kgp_triangle mrt`, `vk_triangle_mrt`, `triangle_matches_nvk_mrt` | added 2026-11-24, offline only so far, and the first test to draw into more than one colour target. Two targets, a pixel shader with two outputs, the second target through a per-target write mask (`KgpRasterDesc::colorWrite`); KoreGP's methods are NVK's, the six unused target slots, the target selection and the combined mask among them |
| `kgp_triangle multigpu` | added 2026-11-24, offline only so far. A compute shader turns four candidate draws into the three records, the count and the per-draw root structs of a multi-draw later in the same command buffer; recorded and submitted. No twin: Vulkan has no spelling for per-draw root data |
| `kgp_triangle mesh`, `meshindirect`, their `vk_triangle_*` twins and `triangle_matches_nvk_*` | added after the twelfth window, correct on the GPU in the thirteenth. The plain scene from a mesh shader, one workgroup per quad, with a per-primitive output; direct and with the group counts read by the GPU. 324 and 326 methods from render pass to draw, identical to NVK's, the mesh shader's block and its geometry-stage header included |
| `kgp_triangle msaa`, `vk_triangle_msaa`, `triangle_matches_nvk_msaa` | added after the twelfth window, correct on the GPU in the thirteenth. Four samples, the quads' edges through the middle of a pixel column, read back by a shader that averages the samples through the heap. 325 methods identical to NVK's, sample layout and locations included |
| `kgp_triangle task`, `vk_triangle_task`, `triangle_matches_nvk_task` | added 2026-11-25, correct on the GPU in the fourteenth window. The mesh scene behind a task shader, one task workgroup per quad, the quad's offset in the payload. 329 methods identical to NVK's |
| `kgp_noapi`, `kgp_noapi compute`, `kgp_noapi playground` | added 2026-11-25, correct on the GPU in the fourteenth window, headless and on the monitor. The three no_api examples (the proposal's M2 exit test), presenting to a swapchain; the first frame is read back and checked |
| `kgp_split never` | added 2026-11-25 (offline it records and submits). On hardware an observation of what a never-satisfied wait does, not a test; what it showed is under the fourteenth window |
| `kgp_split` | added after the twelfth window, correct on the GPU in the thirteenth (offline it records and submits). `kgpSignalAfter` (SET, MAX), `kgpWaitBefore` on a value signalled earlier, and a command buffer the CPU releases by writing the value. No twin |

Every dispatch in the suite also checks, by assertion, that the QMD built
from the pipeline's template is byte-identical to the one NAK builds.

### The differential check

`tests/push_matches_nvk.sh` runs one test through KoreGP and its twin through
Vulkan, dumps both pushbuf streams, keeps the compute subchannel, and diffs
them. Method for method and value for value they are identical:

| Test | Compute methods | Covers |
|---|---|---|
| saxpy | 18 | channel init, per-buffer prologue, dispatch |
| prefix_sum | 98 | 17 dispatches with a compute→compute barrier between each |
| scratch | 28 | shader-local memory setup (same sizes), two buffers in one submit |
| indirect | 40 | a dispatch whose group counts an earlier dispatch wrote: the barrier for indirect arguments, the two GPU-side copies, the pushbuf continuing in caller memory |

Masked, because they legitimately differ: QMD and shader-local-memory
addresses, the destinations of the indirect copies, and the texture/sampler
pool location (NVK points the pools at its descriptor tables; KoreGP has no
heap until N2 and programs a NULL pool, which is what NVK does when it has
nothing to bind). One method is dropped from both sides: the channel-level
`SET_REFERENCE` in the indirect barrier, which NVK sends on its 3D subchannel
and a compute-only KoreGP channel sends on the compute one.

This does not show the shaders compute the right answer — nothing executes on
the shim — but it removes "KoreGP sends the GPU something NVK would not" as a
cause when the first hardware run happens. The QMD contents and the shader
binaries are not in the pushbuf and are not compared; they differ by design
(different root data layout).

## Dispatch cost, offline

`tests/bench_dispatch.c`: N command buffers of M dispatches each of the saxpy
shader over zero elements. Recording (begin … last dispatch) is timed with the
thread CPU clock, separately from submission; waiting is not timed. The
Vulkan side is `vkCmdPushConstants` + `vkCmdDispatch` per dispatch with the
pipeline bound once — the Vulkan spelling of `kgpDispatch(cb, root, groups)`.

Release build (`KGP_FLAVOR=release`: `-Dbuildtype=release -Db_ndebug=true`),
same Mesa tree, same machine, one API per process.

| | Record, ns per dispatch | User instructions per dispatch (marginal) |
|---|---|---|
| NVK through Vulkan | 330 – 350 | 3308 |
| KoreGP, QMD filled per dispatch like NVK | 270 – 280 | not measured |
| KoreGP, QMD from the pipeline's template | 41 – 53 | 240 |

Instructions are the stable figure (the host runs the `schedutil` governor, so
times move a few percent between runs). They are marginal: the difference
between 2000×600 and 2000×100 dispatches, divided by the million extra
dispatches, which cancels start-up and per-buffer costs.

Where it comes from (`perf record` on both):

- In NVK most of a dispatch is NAK packing the QMD field by field through a
  generic bit-field writer (`set_bit_range_u64`, `to_field_bits`), plus
  copying the root descriptor table.
- KoreGP's first version called the same `nak_fill_qmd` and was about 20 %
  cheaper: a 64-byte root record instead of the root table, and no descriptor
  state to flush.
- The rest is the QMD template. A KoreGP pipeline's constant-buffer bindings
  are fixed by convention, not by descriptor state, so everything in the QMD
  except the group counts and the root record's address is known at pipeline
  creation. `kgpDispatch` copies 256 bytes and patches five words, using the
  layout queries NAK already exports for indirect dispatch.

That last point is the proposal's argument in miniature: the saving is not
cleverness in the frontend, it is state the API no longer has.

### Caveats

- **Shim, not hardware.** Upload memory is ordinary RAM here; on the card
  both APIs cost about twice as much and the ratio drops from about seven to
  about five (table above).
- **Submit figures are meaningless offline** (the ioctl is a no-op, and the
  shim's emulation runs in userspace), so they are reported only for
  hardware.
- NVK could cache QMDs too; it does not, and with descriptor-dependent cbuf
  bindings it would need to key the cache on more than the pipeline. The
  comparison is against the driver as it is.
- One shader, one shape. No statement yet about anything but compute dispatch.

## Draw cost, offline

Measured 2026-11-24, on the shim, release build. On hardware: "Twelfth
window" below, 65 - 73 ns against 103 - 106 ns at 100 draws per buffer.

`kgp_triangle bench` and `vk_baseline triangle bench` (`tests/tri_scene.h`):
N command buffers, each one render pass with a clear, the pipeline set
once and M draws of the triangle test's quad, every draw with its own pair
of root pointers. A Vulkan draw is `vkCmdPushConstants` (the two pointers)
plus `vkCmdDrawIndexed`, with the index buffer bound once. Timed like the
dispatch benchmark.

| | Record, ns per draw (500 x 1000) | User instructions per draw (marginal) |
|---|---|---|
| NVK through Vulkan | 58.9 - 59.4 | 660 |
| KoreGP | 18.9 - 19.0 | 218 |

Instructions are marginal as above: 2000 command buffers of 600 draws
against 2000 of 100. At 100 draws per command buffer the per-buffer work
(render pass, state, shaders) is a larger share and the times are 29 - 44
ns against 80 - 112 ns.

The ratio is about three, less than for dispatches, and for a different
reason. Per draw the two send the GPU almost the same thing: the draw
macro with its five parameters, and the root pointers into a hardware root
table (KoreGP one load of four words, NVK two loads of six). Nothing like
the QMD is rebuilt per draw on either side. What NVK executes and KoreGP
does not is bookkeeping: the push constants go into a shadow of the root
descriptor table that is flushed at the draw, and every draw asks whether
any dynamic state, descriptor set or vertex buffer is dirty. KoreGP's draw
has one flag to look at.

One change came out of the measurement. KoreGP rebound the index buffer on
every draw (five more words and a macro call); it now binds it when the
address changes or a draw reads further than the last bind allowed, as an
application calling `vkCmdBindIndexBuffer` once would. That took a draw
from about 30 ns to about 19.

The figures are of the tree as it stood at the end of 2026-11-24, with the
validation mode's branch in the draw path (three instructions; the first
version of the heap bounds checks cost four nanoseconds more by making
the root write variable-sized, found by this benchmark and undone). A
dispatch on the same build is 48 ns and 263 instructions, up from the 240
of the table above by what has been added to it since: the validation
branch and the two heap counts in the root record.

## Root convention v1 (experimental, removed)

The code was deleted on 2026-11-24 at the owner's decision, with its tests
and the suite steps that ran it; commit `23992ca` is the last tree that has
it. This section and the two measurements above are the record of what it
was and why it was not adopted.

Plan task N1.H, implemented behind `KGP_DEBUG=rootv1` so both conventions
could be measured in one hardware window. v0 gives the shader the root *pointer*
(in constant buffer 0) and lets it chase it; v1 additionally binds the
caller's root struct itself as constant buffer 2, and reads of root fields
at constant offsets become constant-buffer loads
(`kgp_nir_lower_root.c:kgp_nir_lower_root_v1`).

On NVIDIA a constant-buffer value can be an instruction operand, so the root
fields stop being loads at all. Static effect, same shaders, from NAK:

| Shader | Instructions, v0 | Instructions, v1 |
|---|---|---|
| saxpy | 25 | 16 |
| prefix_sum | 38 | 26 |
| scratch | 44 | 35 |

saxpy under v1 has no load of the root struct left: the bounds test is
`isetp.lt.u32 r0 c[0x2][0x14]`, the multiply-add takes `a` as
`c[0x2][0x10]`. This is the NVIDIA counterpart of the register-preload
optimization the proposal describes for AMD.

Costs, which are why it is not the default yet:

- the root pointer must be 64-byte aligned (the tests' root structs are
  padded to 64 bytes for this), and only the first 64 KiB of the struct and
  only `readonly` root blocks benefit;
- rewriting a root struct between dispatches now races the hardware's
  constant-buffer cache. The v1 QMD asks for the constant cache to be
  invalidated on every dispatch, which is the safe setting and may cost what
  the saved loads gained.

Whether it is a net win is a GPU-time question the shim cannot answer, and
the first hardware measurement did not answer it either: `tests/bench_gpu.c`
shows the two conventions equal on a shader that turned out to be limited by
memory (see "GPU time of the two root conventions" above). All four GPU
tests pass under v1 on hardware. v0 stays the default; settling v1 needs a
shader whose time is in arithmetic or in many small dispatches, not in
memory traffic. `bench_gpu loop` and its dispatch-count argument were added
for that and ran in the second window ("Root conventions, second
measurement"): v1 is a few percent faster on saxpy and markedly slower on
the loop shader. v0 stays the default.

## Fourth window (2026-11-22 16:25)

Logs in `~/koregp/logs/20261122-162557`. Every step passed. New in it:
`kgp_triangle depth` and its Vulkan twin (R7), correct over all 64×64
pixels: depth clear, depth test and write, additive blending, and the
depth-stencil and blend state objects changed between draws of one
pipeline.

That answers delta D4 for depth as it did for colour: a `D32_FLOAT` depth
target works at an ordinary `kgpMalloc` address (PTE kind 0), where NVK maps
depth through a range tagged with the format's own kind. The fallback
(`KGP_DEBUG=ptekind`) was not needed and did not run. Not covered: depth
formats with stencil, sampling a depth texture, multisampling.

Dispatch cost 95 – 110 ns against 442 – 788 ns; `strace` unchanged;
`bench_gpu` as in the third window (the first-run effect showed again, the
repeated run is at 0.60 ms under both conventions).

## Fifth window (2026-11-23 09:13)

Logs in `~/koregp/logs/20261123-091347`. Every step passed except
`stencil`. New in it:

- `kgp_triangle multi` (R9b): correct over all 64×64 pixels. KoreGP's own
  macro, the 32nd in the macro memory, read the draw count and three
  argument records from GPU memory and stepped both root pointers per draw.
  It had only run on Mesa's simulator before.
- `kgp_triangle stencil` (R7b) with the `D24_UNORM_S8_UINT` texture at an
  ordinary address: **failed**. The clear and both draws produced nothing
  (the image read back all zero), the kernel logged `Xid:13 Graphics
  Exception ... 3D-Z KIND Violation` on six GPCs and killed the channel.
- The same test with the texture mapped a second time through a range
  tagged with NIL's PTE kind for the format (`KGP_DEBUG=ptekind`, as it
  then was): correct over all pixels, stencil clear, write and test.
- The Vulkan twin of the stencil scene passed.

So delta D4 has a split answer on this card: colour and `D32_FLOAT` work at
kind-0 addresses, `D24_UNORM_S8_UINT` does not and needs its kind. The alias
mapping is now what `kgpCreateTexture` does for that format, the debug flag
is gone, and the format requires `KGP_MEMORY_GPU` memory starting on a page
of its allocation (refused otherwise). That change was made after the
window and has run offline only; the code path is the one that passed.

Dispatch cost 95 – 121 ns against 443 – 790 ns; `strace` unchanged. No
first-run outlier in `bench_gpu` this time (saxpy 16M in one dispatch 0.61 ms
first and last), so that effect does not show in every window.

## Sixth window (2026-11-23 09:50)

Logs in `~/koregp/logs/20261123-095013`. Every step passed, `stencil` now
as a plain step: `kgpCreateTexture` maps `D24_UNORM_S8_UINT` under its PTE
kind by itself. Dispatch cost 111 – 135 ns against 789 – 815 ns.

## Seventh window (2026-11-23 11:46)

Logs in `~/koregp/logs/20261123-114623`. Every step passed, two of them
for the first time on the GPU, and the kernel log has no GPU error from
the window:

- `kgp_spec`: specialization constants. The shader computes 10.5 with its
  defaults and -42.25 with three constants replaced.
- `present`: `kgp_present` on a headless swapchain. The frame KoreGP drew
  into the acquired swapchain texture reads back correct, so memory
  allocated by the hidden NVK device, exported as a dma-buf and imported
  into KoreGP's device is the memory KoreGP rendered to, and a render
  target laid out by NVK's NIL and mapped under its PTE kind works as a
  KoreGP colour target. Nothing was shown anywhere: the window had no
  modesetting, so `present_display` was skipped by the suite.

It was also the first run of the edited `to-nvidia.sh` (console unbind
before unloading nouveau): no framebuffer console was bound to nouveau, so
it did nothing, and the host came back as before.

Dispatch cost 83 – 136 ns against 434 – 790 ns. The Vulkan figure moved
more than in earlier windows (790 ns in the first run, 434 – 492 ns in the
other three); nothing in KoreGP explains a change in NVK's number, so read
it as noise of this run until a window repeats it.

## Eighth window (2026-11-23 15:00): display shakedown

`w0.sh display`: nouveau loaded with `modeset=1 config=NvGspRm=1`, nothing
of KoreGP run, output kept in the session only (no log directory). It
passed, and the host came back exactly as before:

- nouveau saw the monitor and lit it: `card0-HDMI-A-2: connected enabled
  3840x2160`, and the kernel console moved to its framebuffer (`fbcon:
  nouveaudrmfb (fb0) is primary device`).
- With the console bound there, nouveau's use count was 0: the console
  holds the DRM framebuffer helper, not the driver (the same reason
  `nvidia_drm` unloads with the console on it). So the unload this window
  was opened to test is not blocked by the console. `to-nvidia.sh` unbinds
  it first all the same.
- `snd_hda_intel` bound the card's HDMI audio to nouveau (`ops
  nv50_audio_component_bind_ops`), which ordinary windows never see; it
  did not hold the module either.
- nouveau unloaded, nvidia loaded, gdm restarted; the console is back on
  `nvidia-drmdrmfb`; no warning, oops or Xid in the kernel log. The card
  was on nouveau for about three seconds.

## Ninth window (2026-11-23 16:54): the suite in a display window

`w0.sh present`, logs `~/koregp/logs/20261123-165430`. Every step passed
except the one the window was opened for; the host came back as before
(about 23 seconds on nouveau, no warning, oops or Xid).

- `kgp_validate` ran on the GPU for the first time and passed.
- The whole suite is unchanged by modesetting being on: compute, copies,
  heaps, triangles, depth, stencil, multi-draw, headless present.
- `kgp_present display` did not reach the monitor. `kgpCreateSwapchain`
  was refused because NVK listed no display, although the connector was
  connected. NVK's WSI lists displays only if the DRM primary node opened
  and made it DRM master, and does not say which failed. Nothing else
  held the node (gdm was stopped, the journal shows no other client), so
  the suspect is the open: `to-nouveau.sh` chowns `card0` to the test
  user, and udev resets a node's owner on its next change event, which a
  connector hotplug is. Not proven; the node was not looked at in the
  window.
- Changed for the next attempt: `kgpCreateSwapchain` now repeats the open
  and names the reason (cannot open, another DRM master, or no display
  connected), and `hardware-suite.sh` logs the node's ownership as found
  and re-chowns it before the display test.
- Dispatch recording, release flavor: KoreGP 91-113 ns, NVK 443-813 ns.

## Tenth window (2026-11-23 18:39): the same, and the suspicion was wrong

`w0.sh present` again, logs `~/koregp/logs/20261123-183927`. The same
result: everything passed but `kgp_present display`, nothing on the
monitor, host restored (no warning, oops or Xid).

- The ownership theory of the ninth window is disproved. `card0` was the
  test user's when the display test started, and the repeated open in
  `kgpCreateSwapchain` succeeded and became DRM master. Its message, "no
  display is connected", was wrong too: the connector was connected.
- The cause, read from the source and matching every observation: Mesa's
  display WSI drives the screen through atomic modesetting only
  (`wsi_common_display.c`: `drmModeAtomicCommit`, no `drmModeSetCrtc`), and
  it drops a connector whose atomic properties (`CRTC_ID`) it cannot find.
  nouveau does not expose the atomic ioctl to user space unless loaded
  with `atomic=1` ("Expose atomic ioctl (default: disabled)"), so the
  properties were hidden, the connector was dropped, and no display was
  listed. Not yet confirmed by a run.
- Changed: `w0.sh present` loads nouveau with `modeset=1 atomic=1`;
  `kgpCreateSwapchain` tests for atomic modesetting and says so; the
  ownership repair is removed from `hardware-suite.sh`.
- `atomic=1` is new for the host. nouveau uses the atomic helpers inside
  the kernel either way (the console did in the eighth to tenth windows);
  the parameter only lets user space issue atomic commits, which is what
  Mesa will do. The unload path is the one already exercised.
- Dispatch recording, release flavor: KoreGP 61-132 ns, NVK 442-792 ns.

## Eleventh window (2026-11-23 19:17): presentation on the display

`w0.sh present` with nouveau loaded `modeset=1 atomic=1`, logs
`~/koregp/logs/20261123-191726`. Every step passed, `kgp_present display`
included, which confirms the cause found after the tenth window.

- `kgp_present display` created a swapchain on the connected display at
  its own mode, rendered and presented 120 frames through NVK's
  `VK_KHR_display` path, and the first frame, read back from the
  swapchain texture, has the scene in it. It ran 4.4 seconds. This is the
  first time a KoreGP program held the display as DRM master.
- The monitor showed it: the owner saw the two red rectangles appear.
  The test itself cannot check that.
- The restore went through with a display client having held the card
  node: nouveau unloaded, nvidia loaded, gdm active, console on
  `nvidia-drmdrmfb`, "host state restored"; no warning, oops or Xid in
  the kernel log.
- Dispatch recording, release flavor: KoreGP 108-133 ns, NVK 790-794 ns.

## Twelfth window (2026-11-24 18:06): everything added since the eleventh

Commit `26f0c8d`. Every step passed, and the host was restored cleanly.
First time on the GPU, all correct:

- `kgp_triangle state` (depth bias, blend constants and constant factors,
  colour write masks), `mrt` (two colour targets), `srgb`, `rgba16f`,
  `rgba32f`, `r32f`, each with its Vulkan twin;
- `kgp_triangle multigpu`: a multi-draw whose arguments, count and per-draw
  roots a compute shader wrote earlier in the same command buffer;
- `kgp_copy mip`, `layer` and `3d`, which is the first check of the mip and
  layer start offsets (the offline comparison masks addresses);
- the shader-side heap bounds check in `kgp_validate`: the fetch inside the
  declared count returns the texel, the one past it returns zero;
- the suite without root convention v1.

Draw cost, release build, 2000 command buffers of 100 draws, three runs
alternating the two APIs:

| | Record, ns per draw | Submit, us per command buffer |
|---|---|---|
| KoreGP | 64.5 - 73.3 | 7.8 - 8.8 |
| NVK through Vulkan | 103.3 - 105.7 | 8.4 - 8.6 |

About 1.6 times less CPU per draw. Offline the same shape gives 29 - 44 ns
against 80 - 112 ns: on the card both sides pay about 35 to 40 ns more per
draw, which is writing the pushbuf into write-combined memory instead of
RAM, so the difference between the two is about what it is offline and the
ratio is smaller. At 100 draws per command buffer the figure also includes
the per-buffer work (render pass, state, shaders). The 500 x 1000 shape of
the offline table was not run in the window.

Dispatch cost, same method as before: KoreGP 90.4, 95.2, 108.9 and 140.0 ns
against NVK's 444.4, 560.9, 811.0 and 838.2 ns, between 4.7 and 7.4 times.

`strace`: 12 `VM_BIND` with 8 command buffers and 12 with 800 (27 and 819
`EXEC`). The count was 8 in the first window; the device makes more
allocations at start-up now. It still does not depend on the number of
submits, which is the claim.

`bench_gpu`: the first run after the swap is again the slow one (saxpy
over 16M elements 0.790 ms first, 0.599 ms when repeated last).

## Thirteenth window (2026-11-24 23:56): mesh shaders, MSAA, split barriers

The tree was commit `7951ec0` plus the three features, not yet committed
when the window ran. Every step passed, and the host was restored cleanly.
First time on the GPU, all correct:

- `kgp_triangle mesh` and `meshindirect`, with their Vulkan twins: the
  mesh shader NAK produces under KoreGP's lowering runs, per-primitive
  output and GPU-read group counts included;
- `kgp_triangle msaa`: four samples rendered, and read back by a compute
  shader fetching each sample through the heap, so a multisampled texture
  works as a heap entry;
- `kgp_split`: signals (set and maximum) store what they should, a wait
  on a value signalled earlier passes, and a command buffer that starts
  with a wait on an unwritten value did not run for the 200 ms the test
  gives it, then ran when the CPU wrote the value. nouveau's channel
  holding an unsatisfied acquire that long did no harm; nothing longer
  was tried.

Draw cost, release build, three runs of 2000 command buffers of 100 draws
alternating the two APIs, then one of 500 x 1000:

| | Record, ns per draw | Submit, us per command buffer |
|---|---|---|
| KoreGP, 2000 x 100 | 58.2 - 64.9 | 6.4 - 8.3 |
| NVK through Vulkan, 2000 x 100 | 99.3 - 110.1 | 8.5 - 8.8 |
| KoreGP, 500 x 1000 | 26.6 | 7.6 |
| NVK through Vulkan, 500 x 1000 | 63.0 | 8.6 |

The 500 x 1000 shape is the per-draw cost nearly on its own: 2.4 times
less CPU per draw on the card (one run).

Dispatch cost: KoreGP 129.2, 130.4, 135.5 and 61.3 ns (the last at 200 x
1000) against NVK's 816.6, 485.3, 816.7 and 430.4 ns.

`strace`: 12 `VM_BIND` with 8 command buffers and 12 with 800 (27 and 819
`EXEC`), as in the twelfth window.

`bench_gpu`: the first run after the swap was much slower this time (saxpy
over 16M elements 5.038 ms first, 0.633 ms when repeated last).

## Fourteenth window (2026-11-25 11:26): task shaders, the no_api examples, a wait nothing satisfies

A display window (`w0.sh present`). The tree was commit `54c4a14` plus
the work listed in `plan.md` under "Added after the thirteenth window",
not yet committed when the window ran. Every step passed, and the host
was restored cleanly. First time on the GPU, all correct:

- `kgp_triangle task` and its Vulkan twin: a task shader in front of the
  mesh shader, the payload carrying each quad's offset;
- `kgp_noapi`, all three examples, on a headless swapchain and on the
  monitor: the proposal's M2 exit test. A compute shader stores into the
  BGRA8 swapchain texture through the heap, and the playground draws
  over what compute wrote in the same command buffer.

The wait nothing satisfies (`kgp_split never`, an observation):

- the submit is accepted, and nothing happens for 10.48 s; then nouveau
  reports `job timeout, channel 3 killed!` and the command buffer
  *counts as complete*: `kgpWait` returns as if it had run;
- the next `kgpSubmit` on that device fails ("the device is lost"), so
  writing the value late or submitting again does nothing;
- `kgp_saxpy` and `kgp_triangle` in new processes right after pass, and
  the kernel log has the one timeout line and nothing else.

So the cost of an unsatisfied wait is that process's device, after 10 s,
and the completion of the waiting command buffer is not evidence that it
ran: only the failed submit after it says so. `kgp.h` now says this.

`bench_gpu`: the 5 ms first run of the thirteenth window did not come
back. Saxpy over 16M elements, three processes at the start: 0.826,
0.821 and 0.787 ms; the same workload last: 0.615 ms. So it is not the
first process that is slow but the first while after the swap (the
twelfth window's 0.790 against 0.599 ms is the same picture), and the
5 ms was a one-off this window does not explain.

Draw cost, release build, 2000 x 100 three times, then 500 x 1000:
KoreGP 62.7, 77.9, 59.8 and 40.3 ns per draw against NVK's 105.1, 109.4,
113.6 and 74.1. Dispatch cost: KoreGP 105.4, 95.0, 106.3 and 61.9 ns
(the last at 200 x 1000) against NVK's 446.5, 467.7, 444.4 and 429.2.
The 1000-draw figures are higher for both than in the thirteenth window
(26.6 and 63.0); each is one run.

`strace`: 12 `VM_BIND` with 8 command buffers and 12 with 800 (27 and 819
`EXEC`), unchanged.

## Fifteenth window (2026-11-25 12:37): the same tree, for the owner to watch the monitor

A display window on commit `1e75265`. Every step passed and the host was
restored cleanly. The never-satisfied wait behaved as in the fourteenth
window (killed after 10.36 s, the next submit refused, new processes
fine).

The owner watched the monitor: hello_triangle was a blue triangle on
red, so the colour order reaching the panel is right, and the other two
examples appeared as well. That is one person's look at a few seconds
per example; no recording was made, so tearing and frame pacing are not
checked beyond "nothing looked wrong".

`bench_gpu` corrects the fourteenth window's reading of the slow first
run: it is not a one-off. The first process after the swap reported best
0.821 ms but median 4.974 ms for saxpy over 16M elements; the second and
third processes 0.831 / 0.860 and 0.836 / 0.867 ms; the same workload
last 0.653 / 0.658 ms. So some first processes run most of their
iterations at about 5 ms (thirteenth and fifteenth windows) and some do
not (twelfth, fourteenth); the following processes are never affected.
Not explained; a GPU clock or power state that takes a while to leave
after the driver swap is a guess, nothing here tests it.

Draw cost: KoreGP 70.7, 70.0, 58.5 ns and 28.4 at 500 x 1000 against
NVK's 96.6, 105.1, 101.0 and 69.1. Dispatch cost: KoreGP 94.9, 88.5,
96.3 ns and 106.8 at 200 x 1000 against NVK's 450.4, 487.3, 450.4 and
428.9; the 200 x 1000 KoreGP figure was 61 to 62 ns in the two windows
before, so single runs of that shape move by nearly a factor of two.

## Start-up, code size, and the outlier (2026-11-30, no window)

**Start-up.** The four scene programs now print `start` lines
(`scene_mark` in `tests/scene.h`): wall and process CPU time for creating
the device, uploading (the real scene only), the rest of the set-up
(pipelines, targets, roots) and the first frame. Reading the scene file
is not counted. Release build on the shim, so this is the CPU's side
only; nothing executes. Three runs, all within a few percent:

| Bistro, ms of CPU | Native | Plain Vulkan (NVK) |
|---|---|---|
| device | 2.0 | 7.3 |
| upload (277 MB staged and copied) | 55 | 62 |
| set-up, two pipelines | 11 | 7 (11 with `MESA_SHADER_CACHE_DISABLE=true`) |
| first frame | 0.27 | 0.46 |
| sum | 68 | 77 (81) |

The generated scene, four pipelines: native device 2.9, set-up 8.2; NVK
device 8.8, set-up 2.3 (9.8 with the cache off).

Start-up is the same to within a tenth, and it is the copying of the
assets, which no API changes. Native creates its device 5 ms sooner.
NVK compiles a pipeline no faster, but it has Mesa's disk cache and
`libkoregp.so` has none, so on a second run NVK's pipelines cost a
quarter (generated scene) to two thirds (Bistro) of native's. That is
the one place native is behind, and it is a missing feature, not a
property of the API. For scale, the proprietary driver executing the
same Vulkan program: device 240 to 300 ms, upload 181 ms, set-up 13 ms.

**Code size.** Lines of the test programs, each pair drawing the same
frame:

| | Native | Plain Vulkan |
|---|---|---|
| `kgp_real.c` / `vk_real.c` | 328 | 643 |
| `kgp_scene.c` / `vk_scene.c` | 237 | 486 |

About half, the same factor as the recording time. The driver is not
smaller: `libkoregp.so` is 23.65 MB and `libvulkan_nouveau.so` 23.62 MB,
release build, because both carry the same compiler and image library.

**The outlier** (one native run of the twenty-first window recording in
105 us instead of 58, at one frame in flight): CPU frequency scaling,
not the driver. The host runs the `schedutil` governor between 2.2 and
4.0 GHz, and at one frame in flight the recording thread works for a
tenth of the frame and sleeps for the rest, so the governor sometimes
leaves its core at the low end; 105/58 is the ratio of the two
frequencies. Reproduced without a window with `vk_real 300 1 1` on the
proprietary driver, pinned to one core: six runs gave record medians of
106, 118, 119, 133, 192 and 193 us; with a `nice -n 19` busy loop on the
same core to hold its frequency up, six runs gave 105.2 to 105.4 us and
the frame went from 0.84-0.94 ms to 0.80 ms. So: with frames in flight
the figures are steady and are the ones to quote; at one in flight the
low figure of a set is the true one, and a spread of up to 1.8 times is
the governor. The suite does not hold the frequency up; the governor is
the owner's setting and is left alone.

## Twenty-first window (2026-11-30 16:10): the real scene on the card

`w0.sh swap`, all hardware steps passed, host restored. New in this window
is `bench_real`: Bistro's exterior (next section) through `kgp_real`
(native) and `vk_real` (NVK), release build, 300 frames, three runs each.

**The picture is the same.** Native and NVK frames, 1920x1080: 0 of
6,220,800 channel values differ by more than 2. The scene covers 98% of
the frame.

| in flight, threads | | Native | Plain Vulkan (NVK) |
|---|---|---|---|
| 1, 1 | frame | 0.83, 0.87 ms (one run 1.06) | 0.88, 0.89, 0.91 ms |
| 3, 1 | frame | 0.742, 0.742, 0.743 ms | 0.745, 0.745, 0.749 ms |
| 3, 4 | frame | 0.764 to 0.768 ms | 0.764 to 0.765 ms |
| any, 1 | record | 58 us | 108 us |
| 3, 4 | record | 77 to 80 us | 68 to 89 us |

The prediction held. With frames in flight the GPU sets the rate, about
0.74 ms (1,350 frames a second), and the two are equal to within a
percent. Native records the frame in half the CPU time, 0.05 ms less on
one core, and that shows in the frame time only when the program waits
for each frame (one in flight), where native is about 0.05 ms faster.
Four recording threads make both slower: 1,591 draws are too few to
split. One native run at one in flight recorded in 105 us and ran at
1.06 ms; the other two did not. It is CPU frequency scaling: see the
section above.

The other steps repeat the earlier windows: 20,000 generated draws at
three in flight, native 0.71 ms against NVK 1.54 ms on one thread, equal
from four threads up.

What it says about usefulness: on a scene of the size renderers are
benchmarked with, drawn in one pass, the native path gives the same
frame rate as Vulkan and saves a twentieth of a millisecond of one core
per frame. The saving grows with the draw count, not with the scene's
triangles or pixels.

## A real scene (2026-11-26, before the window)

`kgp_real` and `vk_real` draw the exterior of Amazon Lumberyard Bistro
(`scene.md`: where it comes from, its licence, what the bake drops):
2,829,226 triangles in 1,591 draws, 132 mip-mapped textures through the
two heaps, 189 draws alpha-tested, a depth target, 1920x1080, and a camera
that turns, so that every draw's vertex root (its matrix) is rewritten
every frame. That write is part of "record" in both programs.

Run on the card in the twenty-first window, above. What was measured before it, without a window:

**It draws, and the layer draws the same picture.** On the proprietary
driver `vk_real` and `kgp_real_vk` (the same source as `kgp_real`, on the
layer) produce the same 1920x1080 frame, byte for byte. That checks the
layer and both programs against each other; the native path's picture
waits for a window (`bench_real` compares it with `vk_real`'s).

**Recording CPU, release build, on the shim** (nothing executes, nvidia
bound, load about 1.7):

| | Native | Plain Vulkan |
|---|---|---|
| record one frame, one thread | 55 us | 108 us |
| per draw | 35 ns | 68 ns |
| four recording threads | 51 us | 75 us |

The same factor of two as the generated scene. With 1,591 draws threads
gain little: the frame is too short to split.

**The frame on the proprietary driver, plain Vulkan:** 0.61 ms with three
frames in flight (about 1,600 frames a second), on one recording thread
or four alike; recording takes 0.11 to 0.2 ms of it. The GPU sets the
rate.

What this predicts for the card, to be confirmed in a window: the frame
is GPU-bound by a wide margin, so native and plain Vulkan will show the
same frame time, and native will spend about 0.05 ms less CPU per frame
on one core. A scene of this kind, drawn once per frame, is not where the
recording cost matters; it would take about six times the draws at no extra
GPU cost before one thread of plain Vulkan recording caught up with this
GPU, and more passes or a bigger world add GPU cost as well.

## Twentieth window (2026-11-26 00:17): recording threads, on the card

Run by the agent on the owner's instruction once the host was quiet
(load 1.4 - 1.7, all of it one `Xorg` process that has used a full core
since it started on 2026-11-20 23:49; no GPU processes). All steps
passed, host restored.

The 20000-draw frame, three frames in flight, time per frame:

| Recording threads | Native | Plain Vulkan |
|---|---|---|
| 1 | 0.71 - 0.85 ms | 1.37 ms |
| 2 | 0.69 ms | 0.75 ms |
| 4 | 0.67 ms | 0.65 ms |
| 8 | 0.68 ms | 0.66 ms |

(One thread native: 0.85 ms in this window with a median record time of
0.80 ms and a minimum of 0.60; 0.71 ms in the two windows before.)

The GPU's limit for this frame on nouveau is about 0.65 - 0.69 ms. One
native thread is at or near it; plain Vulkan needs two to four threads to
reach it, and beyond that the two are the same. So on this frame the
native path does not raise the frame rate a multi-threaded Vulkan
renderer reaches: it reaches the same rate with one core instead of two
to four. A renderer that records on one thread gets the factor of two of
the eighteenth window.

Recording time alone (wall, median): native 0.42 / 0.41 / 0.31 ms at
2 / 4 / 8 threads, Vulkan 0.70 / 0.39 / 0.53 ms; noisier than on the shim,
with maxima above 1 ms.

## Nineteenth window (2026-11-25 23:30): recording threads; timings void

All steps passed, host restored, and both scene programs drew the frame
correctly from 2, 4 and 8 recording threads on the card. **The timings of
this window are not usable**: another user's compile was running on the
host (load average 5.5, four compiler processes at 100% a minute after
the suite ended). Plain Vulkan's single-thread rate for the 20000-draw
frame read 2.75 ms where it had read 1.39 ms ten minutes earlier, and the
threaded runs were slower than one thread for both libraries with
maxima of 4 to 8 ms. The hardware suite now prints the load before the
benchmarks.

What stands, from the DRM shim on a quiet host (recording throughput
only, three frames in flight, 20000 draws):

| Recording threads | Native | Plain Vulkan |
|---|---|---|
| 1 | 0.61 ms | 1.44 ms |
| 2 | 0.38 ms | 0.72 ms |
| 4 | 0.23 ms | 0.37 ms |
| 8 | 0.23 ms | 0.40 ms |

and on the proprietary driver, executing, plain Vulkan: 1.36 ms with one
thread, 0.97 ms with two, four and eight (the GPU's limit there). The
native frontend showed no sanitizer finding recording on four threads.
To do: the threaded runs on the card on a quiet host.

## Eighteenth window (2026-11-25 23:20): the CPU-bound frame

All steps passed, host restored; no fault in the kernel log from the
layered step now that it skips the native-only tests.

Both scene programs take a fifth argument, frames in flight. With three,
the CPU records the next frame while the GPU draws the earlier ones, and
the rate (wall time for the 200 timed frames, per frame) is set by the
slower of the two. The frame: 20000 draws, 256 textures, a heap of 16384,
800 pipeline changes, on the same NVK, executing.

| | Native | Plain Vulkan | Layered, `KGP_VK_CACHED=1` |
|---|---|---|---|
| record one frame (CPU) | 0.61 ms | 1.36 ms | 4.1 ms |
| rate, waiting for each frame | 1.55 ms | 2.00 ms | 18.3 ms |
| **rate, three frames in flight** | **0.71 ms** | **1.39 ms** | 14.6 ms |

With frames in flight both native and plain Vulkan are CPU-bound (the
rate is the recording time plus submit), and the native frame takes half
as long: about 1400 against 720 frames a second. That is the first
frame-rate difference measured, and it is exactly the recording-CPU
ratio; the GPU keeps up with either. For the 400- and 2000-draw frames
of the earlier windows the GPU does not, and the rates are equal.

The layer on NVK is ten times slower than plain Vulkan here. Its
cached-memory setting has the GPU fetch every draw's vertices and roots
from system memory, and with 20000 draws that is the whole frame; its
recording time was also unsteady (2.2 to 10 ms). On the proprietary
driver the same run is 2.77 ms against 1.34 ms for plain Vulkan. The
layer needs per-allocation memory placement before its figures on NVK
mean anything; as it stands it is a correctness tool there.

What this frame is: one thread, small quads, nothing else on the CPU. A
renderer that records on several threads, or spends its CPU elsewhere,
moves the point at which recording is the limit.

## Seventeenth window (2026-11-25 22:35)

All steps passed, host restored. `vk_scene` correct on the card; the scene
three ways on the same NVK, executing, median of 200 frames:

| Frame | | Native | Layered, `KGP_VK_CACHED=1` | Plain Vulkan |
|---|---|---|---|---|
| 400 draws, heap of 1024 | record | 15.5 us | 51.8 us | 35.8 us |
| | submit | 6.1 us | 13.2 us | 9.0 us |
| | frame, to GPU idle | 85 us | 428 us | 99 us |
| 2000 draws, heap of 16384 | record | 79.3 us | 228 us | 137 us |
| | submit | 10.4 us | 52.3 us | 9.2 us |
| | frame, to GPU idle | 247 us | 1902 us | 238 us |

Recording the frame costs 1.7 to 2.3 times the CPU in plain Vulkan and
2.9 to 3.3 times on the layer. **The frame time, native against plain
Vulkan, is the same within the noise**: this frame is waiting for the GPU,
and the CPU saved does not shorten it. The layer's longer frame is its
cached-memory setting (above), not Vulkan.

The layer with default memory: submit 56 us for the heap of 1024 (869 us
before the streaming-load copy) but 43.7 ms for 16384 (22.4 ms before):
on NVK's mapping the copy is slower than the plain read for the large
heap. Not investigated; the cached setting is the one to use.

Loop benchmarks, median of seven (native / layered / Vulkan): dispatch
94.0 / 654 / 446 ns and 83.6 / 493 / 440 ns; draw 60.3 / 186 / 104 ns and
26.7 / 107 / 63.1 ns. Saxpy over 16M: 0.569 - 0.575 ms in every process.

**A fault we caused:** the kernel log shows `kgp_validate_vk` taking an
MMU fault at address 0x2000 and having its channel killed, in this window
and the sixteenth. That program tests the native validation mode with
deliberately wrong calls; on the layer, which has no validation mode, the
wrong calls execute. It was listed as expected to fail, and later steps
were unaffected, but it should not have been run. The same program
on the proprietary driver, in every run of the layered suite outside a
window that day, logged an `Xid 109` (context switch timeout) against its
own channel: 13 in all, every one named `kgp_validate_vk`, the desktop
session unaffected. The layered suite now
skips the three tests of native-only checks instead of running them.

## The scene three ways (2026-11-25, after the sixteenth window; no window)

`tests/vk_scene.c` is the scene written against Vulkan as a bindless
renderer would write it: the same two shaders, one descriptor set with
the texture array bound once, per draw two root pointers as push
constants and `vkCmdDrawIndexed`. Checked on the GPU on the proprietary
driver. Offline suite 90.

CPU time per frame on NVK on the DRM shim, median of 200 frames:

| Frame | | Native | Layered | Plain Vulkan |
|---|---|---|---|---|
| 400 draws, heap of 1024 | record | 16.9 us | 56.7 us | 34.5 us |
| | submit | 2.8 us | 5.8 us | 3.2 us |
| 2000 draws, heap of 16384 | record | 60.6 us | 231 us | 135 us |
| | submit | 2.4 us | 48.6 us | 2.9 us |

So for this frame, recording through Vulkan costs about twice the CPU of
native (67 - 86 ns per draw against 30 - 42), and the layer about 1.7
times plain Vulkan. The loop benchmarks' larger ratios (3 for draws) came
from a draw with nothing else in the command buffer.

On the proprietary driver, executing (layered with `KGP_VK_CACHED=1`
against plain Vulkan): record 59.6 against 31.7 us and frame 151 against
95 us for 400 draws; record 292 against 139 us and frame 537 against
314 us for 2000.

The layer now copies the heap out with streaming loads before comparing
it (`heap_read` in `kgp_vk.c`). With default (write-combined) memory on
the proprietary driver its submit went from 713 to 44 us for a heap of
1024, and from 11.4 ms to a best of 0.67 ms for 16384, but that case is
unstable with the desktop running (median 4.5 ms, maximum 22 ms).
`KGP_VK_CACHED=1` remains the setting to measure with; with it the copy
costs about 25 us for 16384 entries.

Where the layered frame time on the card goes (figures from the sixteenth
window, frame minus record minus submit = waiting for the GPU): native
67 us and 163 us; layered with default memory 96 us and 387 us; layered
with cached memory 367 us and 1520 us. So most of the cached setting's
frame time is the GPU fetching vertices and roots from system memory
(about 0.55 us per draw), and the layer has to choose between that and
the slow heap read. The remaining gap to native (96 against 67, 387
against 163) has not been split between the layer and Vulkan on the
card: `vk_scene` has not run there.

## Sixteenth window (2026-11-25 14:30, tree `754653d`)

All steps passed, host restored. New in this window: `kgp_scene` correct
on the card; **the layer on NVK on the card: 31 pass, 8 not expressible**,
the same list as on the proprietary driver; the benchmarks as seven-run
medians, three ways on the same NVK, executing.

| ns per dispatch or draw, median (range) | Native | Layered | Plain Vulkan |
|---|---|---|---|
| dispatch, 2000 x 100 | 96.5 (90.2 - 113.7) | 661.0 (470.7 - 731.3) | 445.2 (442.7 - 480.3) |
| dispatch, 200 x 1000 | 82.3 (60.8 - 96.8) | 533.1 (434.5 - 634.5) | 429.3 (428.9 - 482.1) |
| draw, 2000 x 100 | 63.0 (56.5 - 81.5) | 175.5 (164.1 - 201.0) | 103.2 (99.8 - 107.4) |
| draw, 500 x 1000 | 27.7 (23.2 - 36.0) | 100.0 (99.4 - 124.5) | 66.7 (61.9 - 73.5) |

The scene, median of 200 frames, on the card:

| Frame | | Native | Layered | Layered, `KGP_VK_CACHED=1` |
|---|---|---|---|---|
| 400 draws, heap of 1024 | record | 15.5 us | 50.8 us | 55.1 us |
| | submit | 7.9 us | 869 us | 10.7 us |
| | frame, to GPU idle | 90 us | 1016 us | 433 us |
| 2000 draws, heap of 16384 | record | 79.2 us | 226 us | 227 us |
| | submit | 8.2 us | 22.4 ms | 28.1 us |
| | frame, to GPU idle | 250 us | 23.0 ms | 1777 us |

Recording a textured frame costs about 3 times the CPU through the layer,
on the card as on the shim. NVK's mapping is slow to read too (1.4 us per
heap entry without the cached setting). The frame time with the cached
setting is still 5 to 7 times the native one with CPU time of well under
0.3 ms in it; the rest is not attributed. Candidates: the GPU reading
vertices and roots from system memory, the layer's wait, NVK's submit
path. Do not quote the frame-time ratio until it is.

Saxpy over 16M elements: 0.563 - 0.582 ms in every process, the first
included; the slow first process did not occur in this window.

## The Vulkan layer (2026-11-25, no window)

`libkoregp_vk.so` is the same header over Vulkan 1.3
(`src/koregp_vk/kgp_vk.c`). `scripts/host/layered-suite.sh` runs the test
programs on it, on the proprietary NVIDIA driver 580.159.03 with the
desktop session live: **31 pass with their results checked on the GPU**
(compute, indirect dispatch, specialization, copies in all five variants,
the triangle in fourteen variants including mesh, task and MSAA, the
textured quad, headless presentation, the three no_api examples). Eight
are listed as not expressible and fail as expected:

| Test | Why |
|---|---|
| `kgp_split` | Vulkan has no GPU-side wait on a value in memory |
| `kgp_triangle multi`, `multigpu` | one set of push constants for all draws of a multi-draw |
| `kgp_heap`, `kgp_heap linear` | the GPU writes two heap entries; descriptors are written by the CPU through the API |
| `kgp_reject`, `kgp_validate`, `kgp_gfx_pipeline` | tests of the native frontend's shader checks and validation mode, which the layer does not have |

The proprietary driver places no image in CPU-mapped memory, so there the
layer gives a texture created over `KGP_MEMORY_DEFAULT` memory private
memory of its own; the caller's range goes unused.

Record cost, release build, three runs each (`layered-suite.sh
bench-nvk`): the same benchmark source against the native library and
against the layer, both on this build's NVK on the DRM shim, with the
Vulkan twin beside them. Nothing executes on the shim; the recording code
is what runs on the card.

| | Native | On the layer, over NVK | Plain Vulkan on NVK |
|---|---|---|---|
| dispatch, 2000 x 100 | 49.5 - 58.7 ns | 373.5 - 409.5 ns | 332.6 - 345.4 ns |
| dispatch, 200 x 1000 | 52.6 - 52.8 ns | 340.9 - 351.0 ns | 319.5 - 333.0 ns |
| draw, 2000 x 100 | 30.1 - 38.5 ns | 142.0 - 148.2 ns | 80.7 - 86.0 ns |
| draw, 500 x 1000 | 19.7 - 29.3 ns | 99.1 - 111.2 ns | 67.8 - 71.9 ns |

On the proprietary driver (`layered-suite.sh bench`; noisy, the desktop
is running on it): a dispatch through the layer 304 - 465 ns against
281 - 377 ns for plain Vulkan; a draw 95 - 282 ns against 70 - 173 ns.
Saxpy over 16M elements through the layer: 0.555 ms.

What these do not show: the layer mirrors the texture heap into a
descriptor set by reading all of it at every submit, and no benchmark
here uses a texture. The layer's figures are a floor.

An artefact worth knowing: on the shim `vkGetSemaphoreCounterValue` never
advances, so a first version of the layer that used it to recycle command
buffers never recycled any and recorded at 3,000 - 4,900 ns per dispatch,
all of it page faults on fresh memory. It now uses a zero-timeout wait.

## A frame instead of a loop (2026-11-25, no window)

`tests/kgp_scene.c`: one command buffer per frame, every draw with its own
root structs and its own texture through the heap, four pipelines of one
specialized shader changed every 25 draws; the last frame is read back and
every object's colour checked. Generated geometry and flat 16x16 textures,
no depth target: it stands for the API boundary, not for a renderer.
Figures are medians over 200 frames, release build. The benchmark scripts
now also run each record-cost benchmark seven times and print median and
range (`kgp_med` in `env.sh`).

Record and submit, CPU time per frame, on NVK on the DRM shim
(`layered-suite.sh bench-nvk`):

| Frame | | Native | On the layer, over NVK |
|---|---|---|---|
| 400 draws, 64 textures, heap of 1024 | record | 13.5 us | 49.8 us |
| | submit | 2.4 us | 3.9 us |
| 2000 draws, 256 textures, heap of 16384 | record | 64.1 us | 228.0 us |
| | submit | 2.5 us | 17.6 us |

Per draw that is 32 - 34 ns native and 114 - 125 ns layered: the loop
benchmarks' ratio holds with textures and pipeline changes in. Native
submit does not grow with the heap; the layer's does (it reads the heap).

The layer on the proprietary driver, executing on the GPU, all objects
correct (`layered-suite.sh bench`):

| Frame | | Default | `KGP_VK_CACHED=1` |
|---|---|---|---|
| 400 draws, heap of 1024 | record | 62.5 us | 57.7 us |
| | submit | 713 us | 6.9 us |
| | frame, to GPU idle | 842 us | 148 us |
| 2000 draws, heap of 16384 | record | 265 us | 259 us |
| | submit | 11.4 ms | 24.5 us |
| | frame, to GPU idle | 11.8 ms | 481 us |

The default column is one cause: the driver's mapping of device-local
memory is write-combined, and the layer reads the heap from it at every
submit at about 0.7 us per entry. `KGP_VK_CACHED=1` puts all CPU-mapped
`KGP_MEMORY_DEFAULT` memory in cached system memory instead (the GPU then
reads vertices and roots across the bus). A layer cannot know which
allocation will hold a heap, so it has to choose one for all of them; the
native frontend never reads the heap. Quote the cached column for the
layer; the default one is an avoidable choice, not Vulkan's cost.

Not measured: the native frontend's frame on the card (needs a window;
`bench_scene` in the hardware suite), and a plain-Vulkan version of the
scene.

The seven-run medians of the loop benchmarks, on the shim (ns per
dispatch or draw; native / layered / plain Vulkan):

| | Native | Layered | Vulkan |
|---|---|---|---|
| dispatch, 2000 x 100 | 49.5 (49.1 - 50.2) | 371.1 (369.9 - 388.1) | 329.5 (328.5 - 379.9) |
| dispatch, 200 x 1000 | 43.8 (43.5 - 47.4) | 342.9 (340.3 - 394.4) | 319.8 (319.6 - 320.2) |
| draw, 2000 x 100 | 30.5 (30.4 - 39.8) | 143.7 (141.9 - 167.1) | 81.2 (79.4 - 91.7) |
| draw, 500 x 1000 | 19.8 (19.7 - 20.5) | 99.7 (99.5 - 116.5) | 58.3 (56.7 - 59.9) |

and on the proprietary driver (layered / plain Vulkan): dispatch 351.8
(340.9 - 484.1) / 326.0 (302.4 - 352.5) and 306.9 / 286.0; draw 165.3
(160.8 - 213.9) / 143.1 (114.6 - 171.5) and 93.4 (92.8 - 98.5) / 101.1
(61.0 - 102.9). On that driver the layer's draw is within the noise of
plain Vulkan's.

## Memory safety

The `asan` flavor (AddressSanitizer + UBSan + leak check) runs every test
program on the shim, in both root conventions. Nothing is reported in KoreGP
or by AddressSanitizer or the leak check. UBSan prints one non-fatal report
per run from upstream Mesa: a signed left shift in
`winsys/nouveau_context.c:233` (`(0xbeef + channel) << 16`), on the
video-decode probe path. `meson test` cannot drive that flavor (the sanitizer
runtime must be preloaded ahead of the shim); `kgp_offline` in `env.sh` does
it for a single command.

## Reproducing

```
scripts/push.sh
ssh argon-isotopia ~/koregp/KoreGP/scripts/host/build-mesa.sh
ssh argon-isotopia 'cd ~/koregp/build && meson test --suite koregp-offline'

# benchmark (release flavor)
ssh argon-isotopia 'KGP_FLAVOR=release ~/koregp/KoreGP/scripts/host/build-mesa.sh'
ssh argon-isotopia 'export KGP_FLAVOR=release KGP_TEST_OFFLINE=1
   . ~/koregp/KoreGP/scripts/host/env.sh
   kgp_offline $KGP_PREFIX/bin/bench_dispatch kgp 5000 100
   kgp_offline $KGP_PREFIX/bin/bench_dispatch vk  5000 100'
```

`perf` on this host needs root (`perf_event_paranoid` is 4); the instruction
counts were taken with `sudo env … perf stat -e instructions:u`.

On hardware everything above runs from one command, which opens a window,
runs the suite and restores the proprietary driver: `scripts/host/w0.sh
swap`. It needs the owner's go-ahead each time (`test-host.md`).
