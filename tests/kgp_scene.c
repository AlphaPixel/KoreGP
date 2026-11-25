/* A frame instead of a loop of identical draws: OBJECTS quads, each with
 * its own pair of root structs and its own texture through the heap, the
 * pipeline changing every RUN draws (four pipelines, one source,
 * specialized). Each frame is one command buffer; the program reports the
 * CPU time to record and to submit it and the wall time until the GPU has
 * finished it, as median and range over the frames, then draws one more
 * frame, reads it back and checks every object's colour.
 *
 *   kgp_scene [frames [objects [textures [heap entries]]]]
 *
 * The same source is built against libkoregp_vk.so (kgp_scene_vk), which
 * is what the figures are for: one program, native and layered. The heap
 * size matters to the layer, which reads all of it at every submit.
 *
 * ponytail: generated geometry and flat 16x16 textures, no depth target,
 * no per-frame data. Load a real scene when a figure has to stand for a
 * renderer rather than for the API boundary.
 */
#include "kgp_test.h"

#include "scene_ps_spv.h"
#include "tri_scene.h"
#include "tri_vs_spv.h"

#include <string.h>

#define SPAN(a) ((KgpByteSpan) { a, sizeof(a) })
#define CELL 16u     /* pixels per object, and the texture's size */
#define MODES 4u
#define RUN 25u      /* draws between pipeline changes */
#define WARMUP 16u

struct scene_ps_root {
   uint32_t texture_index;
   uint32_t pad[15];
};

/* Texture t's one colour, as RGBA8 bytes in memory order. */
static uint32_t
tex_color(uint32_t t)
{
   return ((t * 37 + 11) & 0xff) | ((t * 59 + 23) & 0xff) << 8 |
          ((t * 83 + 5) & 0xff) << 16 | 0xff000000u;
}

/* What scene.frag makes of it. */
static uint32_t
expected(uint32_t c, unsigned mode)
{
   const uint32_t r = c & 0xff, g = c >> 8 & 0xff, b = c >> 16 & 0xff;
   const uint32_t a = c & 0xff000000u;
   switch (mode) {
   case 1: return g | b << 8 | r << 16 | a;
   case 2: return b | r << 8 | g << 16 | a;
   case 3: return (255 - r) | (255 - g) << 8 | (255 - b) << 16 | a;
   default: return c;
   }
}

static int
cmp_u64(const void *a, const void *b)
{
   const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
   return (x > y) - (x < y);
}

static void
report(const char *what, uint64_t *ns, uint32_t n)
{
   qsort(ns, n, sizeof(*ns), cmp_u64);
   printf("   %-7s median %9.1f us  (min %.1f, max %.1f)\n", what,
          ns[n / 2] / 1000.0, ns[0] / 1000.0, ns[n - 1] / 1000.0);
}

static uint64_t
wall_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

int
main(int argc, char **argv)
{
   const uint32_t frames = argc > 1 ? strtoul(argv[1], NULL, 0) : 100;
   const uint32_t objects = argc > 2 ? strtoul(argv[2], NULL, 0) : 400;
   const uint32_t textures = argc > 3 ? strtoul(argv[3], NULL, 0) : 64;
   const uint32_t heap_n = argc > 4 ? strtoul(argv[4], NULL, 0) : 1024;
   CHECK(frames >= 1 && objects >= 1 && objects <= 65536);
   CHECK(textures >= 1 && textures <= heap_n && heap_n <= 65536);

   uint32_t side = 1;
   while (side * side < objects)
      side++;
   const uint32_t size = side * CELL;

   KgpDevice dev = kgpCreateDevice(0);
   CHECK(dev);
   KgpQueue queue = kgpGetQueue(dev);

   /* The textures: one allocation, a texture every `stride` bytes. */
   const KgpTextureDesc tex_desc = {
      .format = KGP_FORMAT_RGBA8_UNORM, .width = CELL, .height = CELL,
   };
   KgpSizeAlign sa;
   CHECK(kgpTextureSizeAlign(dev, &tex_desc, &sa));
   const size_t stride = (sa.size + sa.align - 1) / sa.align * sa.align;
   char *tex_mem = kgpMalloc(dev, stride * textures, sa.align,
                             KGP_MEMORY_DEFAULT);
   KgpDescriptor256 *heap =
      kgpMalloc(dev, heap_n * sizeof(*heap), 64, KGP_MEMORY_DEFAULT);
   KgpTexture *tex = calloc(textures, sizeof(*tex));
   CHECK(tex_mem && heap && tex);
   memset(heap, 0, heap_n * sizeof(*heap));
   for (uint32_t t = 0; t < textures; t++) {
      uint32_t pixels[CELL * CELL];
      for (unsigned i = 0; i < CELL * CELL; i++)
         pixels[i] = tex_color(t);
      tex[t] = kgpCreateTexture(
         dev, &tex_desc, kgpHostToDevicePointer(dev, tex_mem + t * stride));
      CHECK(tex[t]);
      CHECK(kgpWriteTexture(tex[t], tex_mem + t * stride, 0, 0, pixels,
                            CELL * 4));
      /* Spread over the heap, as the entries of a real one are. */
      CHECK(kgpTextureViewDescriptor(
         tex[t], NULL, &heap[(uint64_t)t * heap_n / textures]));
   }

   const KgpTextureDesc target_desc = {
      .format = KGP_FORMAT_RGBA8_UNORM, .width = size, .height = size,
   };
   CHECK(kgpTextureSizeAlign(dev, &target_desc, &sa));
   void *target_mem = kgpMalloc(dev, sa.size, sa.align, KGP_MEMORY_GPU);
   uint32_t *out = kgpMalloc(dev, (size_t)size * size * 4, 64,
                             KGP_MEMORY_READBACK);
   CHECK(target_mem && out);
   memset(out, 0, (size_t)size * size * 4);
   KgpTexture target = kgpCreateTexture(dev, &target_desc, target_mem);
   CHECK(target);

   /* Geometry and roots: four vertices and two root structs per object. */
   struct tri_vertex *vertices = kgpMalloc(
      dev, (size_t)objects * 4 * sizeof(*vertices), 64, KGP_MEMORY_DEFAULT);
   uint32_t *indices = kgpMalloc(dev, 6 * sizeof(*indices), 64,
                                 KGP_MEMORY_DEFAULT);
   struct tri_vs_root *vs_root = kgpMalloc(
      dev, (size_t)objects * sizeof(*vs_root), 64, KGP_MEMORY_DEFAULT);
   struct scene_ps_root *ps_root = kgpMalloc(
      dev, (size_t)objects * sizeof(*ps_root), 64, KGP_MEMORY_DEFAULT);
   CHECK(vertices && indices && vs_root && ps_root);
   memcpy(indices, (uint32_t[]) { 0, 1, 2, 0, 2, 3 }, 6 * sizeof(*indices));
   for (uint32_t i = 0; i < objects; i++) {
      /* The cell's inner 12x12 pixels. */
      const float x0 = (i % side * CELL + 2) * 2.0f / size - 1.0f;
      const float y0 = (i / side * CELL + 2) * 2.0f / size - 1.0f;
      const float d = (CELL - 4) * 2.0f / size;
      const float corners[4][2] = {
         { x0, y0 }, { x0 + d, y0 }, { x0 + d, y0 + d }, { x0, y0 + d },
      };
      for (unsigned v = 0; v < 4; v++) {
         vertices[i * 4 + v] = (struct tri_vertex) {
            .pos = { corners[v][0], corners[v][1] },
            .color = { 1.0f, 1.0f, 1.0f, 1.0f },
         };
      }
      vs_root[i] = (struct tri_vs_root) {
         .vertices = (uintptr_t)kgpHostToDevicePointer(dev, &vertices[i * 4]),
      };
      ps_root[i] = (struct scene_ps_root) {
         .texture_index = (uint64_t)(i % textures) * heap_n / textures,
      };
   }
   char *vs_gpu = kgpHostToDevicePointer(dev, vs_root);
   char *ps_gpu = kgpHostToDevicePointer(dev, ps_root);
   void *indices_gpu = kgpHostToDevicePointer(dev, indices);
   void *heap_gpu = kgpHostToDevicePointer(dev, heap);

   const KgpRasterDesc raster = {
      .colorTargetCount = 1,
      .colorFormats = { KGP_FORMAT_RGBA8_UNORM },
   };
   KgpPipeline pipeline[MODES];
   for (unsigned m = 0; m < MODES; m++) {
      const KgpSpecConstant mode = { .id = 0, .value = m };
      pipeline[m] = kgpCreateGraphicsPipeline(
         dev, SPAN(tri_vs_spv), SPAN(scene_ps_spv), &raster,
         &(KgpSpecialization) { &mode, 1 });
      CHECK(pipeline[m]);
   }
   KgpSemaphore done = kgpCreateSemaphore(dev, 0);
   CHECK(done);

   const KgpRenderPassDesc pass = {
      .colorTargetCount = 1,
      .colorTargets = { { .texture = target, .load = KGP_LOAD_CLEAR } },
   };
   uint64_t *record = calloc(frames * 3, sizeof(*record));
   CHECK(record);
   uint64_t *submit = record + frames, *frame = submit + frames;

   /* The last frame is the one read back; it is not timed. */
   for (uint32_t f = 0; f < WARMUP + frames + 1; f++) {
      const bool last = f == WARMUP + frames;
      const uint64_t w0 = wall_ns(), t0 = tri_cpu_ns();
      KgpCommandBuffer cb = kgpStartCommandRecording(queue);
      CHECK(cb);
      kgpSetActiveTextureHeapPtr(cb, heap_gpu, heap_n);
      kgpBeginRenderPass(cb, &pass);
      for (uint32_t i = 0; i < objects; i++) {
         if (i % RUN == 0)
            kgpSetPipeline(cb, pipeline[i / RUN % MODES]);
         kgpDrawIndexedInstanced(cb, vs_gpu + i * sizeof(*vs_root),
                                 ps_gpu + i * sizeof(*ps_root),
                                 indices_gpu, 6, 1);
      }
      kgpEndRenderPass(cb);
      if (last) {
         kgpBarrier(cb, KGP_STAGE_RASTER_COLOR_OUT, KGP_STAGE_TRANSFER,
                    KGP_HAZARD_NONE);
         kgpCopyFromTexture(cb, target, 0, 0,
                            kgpHostToDevicePointer(dev, out), size * 4);
      }
      const uint64_t t1 = tri_cpu_ns();
      CHECK(kgpSubmit(queue, &cb, 1, done, f + 1));
      const uint64_t t2 = tri_cpu_ns();
      CHECK(kgpWaitSemaphore(dev, done, f + 1, KGP_TEST_TIMEOUT_NS));
      if (f >= WARMUP && !last) {
         record[f - WARMUP] = t1 - t0;
         submit[f - WARMUP] = t2 - t1;
         frame[f - WARMUP] = wall_ns() - w0;
      }
   }

   printf("scene: %u frames of %u draws, %u textures in a heap of %u, "
          "%u pipeline changes\n", frames, objects, textures, heap_n,
          (objects + RUN - 1) / RUN);
   report("record", record, frames);
   report("submit", submit, frames);
   report("frame", frame, frames);

   int ret = 0;
   if (kgp_test_offline()) {
      printf("scene: recorded and submitted (offline, results not "
             "checked)\n");
   } else {
      for (uint32_t i = 0; i < objects && ret == 0; i++) {
         const uint32_t x = i % side * CELL + CELL / 2;
         const uint32_t y = i / side * CELL + CELL / 2;
         const uint32_t want = expected(tex_color(i % textures),
                                        i / RUN % MODES);
         if (out[y * size + x] != want) {
            fprintf(stderr, "object %u at (%u, %u): 0x%08x, expected "
                    "0x%08x\n", i, x, y, out[y * size + x], want);
            ret = 1;
         }
      }
      if (ret == 0)
         printf("scene: all %u objects have their texture's colour\n",
                objects);
   }

   free(record);
   kgpDestroySemaphore(dev, done);
   for (unsigned m = 0; m < MODES; m++)
      kgpDestroyPipeline(dev, pipeline[m]);
   kgpDestroyTexture(dev, target);
   for (uint32_t t = 0; t < textures; t++)
      kgpDestroyTexture(dev, tex[t]);
   free(tex);
   kgpFree(dev, ps_root);
   kgpFree(dev, vs_root);
   kgpFree(dev, indices);
   kgpFree(dev, vertices);
   kgpFree(dev, out);
   kgpFree(dev, target_mem);
   kgpFree(dev, heap);
   kgpFree(dev, tex_mem);
   kgpDestroyDevice(dev);
   return ret;
}
