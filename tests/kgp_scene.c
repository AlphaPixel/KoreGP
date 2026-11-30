/* A frame instead of a loop of identical draws: OBJECTS quads, each with
 * its own pair of root structs and its own texture through the heap, the
 * pipeline changing every SCENE_RUN draws (four pipelines, one source,
 * specialized). Each frame is one command buffer; the program reports the
 * CPU time to record and to submit it and the wall time until the GPU has
 * finished it, as median and range over the frames, then draws one more
 * frame, reads it back and checks every object's colour.
 *
 *   kgp_scene [frames [objects [textures [heap entries [in flight
 *              [threads]]]]]]
 *
 * With more than one frame in flight the CPU records the next frame while
 * the GPU draws the previous ones, as a renderer does; the rate is then
 * set by whichever of the two is slower. With several threads each
 * records a share of the draws into a command buffer of its own, with
 * its own render pass over the same target, and the command buffers are
 * submitted together in order. (Not for kgp_scene_vk: the layer is not
 * written for several recording threads.)
 *
 * The same source is built against libkoregp_vk.so (kgp_scene_vk), and
 * vk_scene.c is the same frame written against Vulkan: one scene, native,
 * layered and plain Vulkan. The heap size matters to the layer, which
 * reads all of it at every submit.
 *
 * ponytail: generated geometry and flat 16x16 textures, no depth target,
 * no per-frame data. Load a real scene when a figure has to stand for a
 * renderer rather than for the API boundary.
 */
#include "kgp_test.h"

#include "scene.h"
#include "scene_ps_spv.h"
#include "tri_vs_spv.h"

#include <string.h>

#define SPAN(a) ((KgpByteSpan) { a, sizeof(a) })

struct recording {
   const struct scene *s;
   KgpQueue queue;
   KgpRenderPassDesc pass;
   KgpPipeline *pipeline;
   void *heap_gpu, *indices_gpu;
   char *vs_gpu, *ps_gpu;
   KgpCommandBuffer cbs[SCENE_MAX_THREADS];
};

/* Thread k's share of the frame. */
static void
record_part(void *p, uint32_t k)
{
   struct recording *r = p;
   const struct scene *s = r->s;
   const uint32_t begin = scene_begin(s, k), end = scene_begin(s, k + 1);

   KgpCommandBuffer cb = kgpStartCommandRecording(r->queue);
   CHECK(cb);
   kgpSetActiveTextureHeapPtr(cb, r->heap_gpu, s->heap_n);
   KgpRenderPassDesc pass = r->pass;
   if (k > 0)
      pass.colorTargets[0].load = KGP_LOAD_KEEP;
   kgpBeginRenderPass(cb, &pass);
   for (uint32_t i = begin; i < end; i++) {
      if (i == begin || i % SCENE_RUN == 0)
         kgpSetPipeline(cb, r->pipeline[i / SCENE_RUN % SCENE_MODES]);
      kgpDrawIndexedInstanced(cb,
                              r->vs_gpu + i * sizeof(struct tri_vs_root),
                              r->ps_gpu + i * sizeof(struct scene_ps_root),
                              r->indices_gpu, 6, 1);
   }
   kgpEndRenderPass(cb);
   r->cbs[k] = cb;
}

int
main(int argc, char **argv)
{
   const struct scene s = scene_args(argc, argv);

   scene_mark(NULL);
   KgpDevice dev = kgpCreateDevice(0);
   scene_mark("device");
   CHECK(dev);
   KgpQueue queue = kgpGetQueue(dev);

   /* The textures: one allocation, a texture every `stride` bytes. */
   const KgpTextureDesc tex_desc = {
      .format = KGP_FORMAT_RGBA8_UNORM,
      .width = SCENE_CELL, .height = SCENE_CELL,
   };
   KgpSizeAlign sa;
   CHECK(kgpTextureSizeAlign(dev, &tex_desc, &sa));
   const size_t stride = (sa.size + sa.align - 1) / sa.align * sa.align;
   char *tex_mem = kgpMalloc(dev, stride * s.textures, sa.align,
                             KGP_MEMORY_DEFAULT);
   KgpDescriptor256 *heap =
      kgpMalloc(dev, s.heap_n * sizeof(*heap), 64, KGP_MEMORY_DEFAULT);
   KgpTexture *tex = calloc(s.textures, sizeof(*tex));
   CHECK(tex_mem && heap && tex);
   memset(heap, 0, s.heap_n * sizeof(*heap));
   for (uint32_t t = 0; t < s.textures; t++) {
      uint32_t pixels[SCENE_CELL * SCENE_CELL];
      for (unsigned i = 0; i < SCENE_CELL * SCENE_CELL; i++)
         pixels[i] = scene_tex_color(t);
      tex[t] = kgpCreateTexture(
         dev, &tex_desc, kgpHostToDevicePointer(dev, tex_mem + t * stride));
      CHECK(tex[t]);
      CHECK(kgpWriteTexture(tex[t], tex_mem + t * stride, 0, 0, pixels,
                            SCENE_CELL * 4));
      CHECK(kgpTextureViewDescriptor(tex[t], NULL,
                                     &heap[scene_slot(&s, t)]));
   }

   const KgpTextureDesc target_desc = {
      .format = KGP_FORMAT_RGBA8_UNORM, .width = s.size, .height = s.size,
   };
   CHECK(kgpTextureSizeAlign(dev, &target_desc, &sa));
   void *target_mem = kgpMalloc(dev, sa.size, sa.align, KGP_MEMORY_GPU);
   uint32_t *out = kgpMalloc(dev, (size_t)s.size * s.size * 4, 64,
                             KGP_MEMORY_READBACK);
   CHECK(target_mem && out);
   memset(out, 0, (size_t)s.size * s.size * 4);
   KgpTexture target = kgpCreateTexture(dev, &target_desc, target_mem);
   CHECK(target);

   struct tri_vertex *vertices = kgpMalloc(
      dev, (size_t)s.objects * 4 * sizeof(*vertices), 64, KGP_MEMORY_DEFAULT);
   uint32_t *indices = kgpMalloc(dev, 6 * sizeof(*indices), 64,
                                 KGP_MEMORY_DEFAULT);
   struct tri_vs_root *vs_root = kgpMalloc(
      dev, (size_t)s.objects * sizeof(*vs_root), 64, KGP_MEMORY_DEFAULT);
   struct scene_ps_root *ps_root = kgpMalloc(
      dev, (size_t)s.objects * sizeof(*ps_root), 64, KGP_MEMORY_DEFAULT);
   CHECK(vertices && indices && vs_root && ps_root);
   memcpy(indices, (uint32_t[]) { 0, 1, 2, 0, 2, 3 }, 6 * sizeof(*indices));
   scene_fill(&s, vertices,
              (uintptr_t)kgpHostToDevicePointer(dev, vertices),
              vs_root, ps_root);
   char *vs_gpu = kgpHostToDevicePointer(dev, vs_root);
   char *ps_gpu = kgpHostToDevicePointer(dev, ps_root);
   void *indices_gpu = kgpHostToDevicePointer(dev, indices);
   void *heap_gpu = kgpHostToDevicePointer(dev, heap);

   const KgpRasterDesc raster = {
      .colorTargetCount = 1,
      .colorFormats = { KGP_FORMAT_RGBA8_UNORM },
   };
   KgpPipeline pipeline[SCENE_MODES];
   for (unsigned m = 0; m < SCENE_MODES; m++) {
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
   uint64_t *record = calloc(s.frames * 3, sizeof(*record));
   CHECK(record);
   uint64_t *submit = record + s.frames, *frame = submit + s.frames;
   uint64_t start = 0, total = 0;

   struct recording rec = {
      .s = &s, .queue = queue, .pass = pass, .pipeline = pipeline,
      .heap_gpu = heap_gpu, .indices_gpu = indices_gpu,
      .vs_gpu = vs_gpu, .ps_gpu = ps_gpu,
   };
   struct scene_pool pool;
   scene_mark("setup");
   scene_pool_start(&pool, s.threads, record_part, &rec);

   /* The last frame is the one read back; it is not timed. */
   for (uint32_t f = 0; f < SCENE_WARMUP + s.frames + 1; f++) {
      const bool last = f == SCENE_WARMUP + s.frames;
      const uint64_t w0 = scene_wall_ns(), t0 = scene_clock(&s);
      if (f == SCENE_WARMUP)
         start = w0;
      scene_pool_run(&pool);
      KgpCommandBuffer cb = rec.cbs[s.threads - 1];
      if (last) {
         kgpBarrier(cb, KGP_STAGE_RASTER_COLOR_OUT, KGP_STAGE_TRANSFER,
                    KGP_HAZARD_NONE);
         kgpCopyFromTexture(cb, target, 0, 0,
                            kgpHostToDevicePointer(dev, out), s.size * 4);
      }
      const uint64_t t1 = scene_clock(&s);
      CHECK(kgpSubmit(queue, rec.cbs, s.threads, done, f + 1));
      const uint64_t t2 = scene_clock(&s);
      /* Frame f signals f + 1. Keep `depth` frames in flight, except at
       * the end of the timed frames and of the program.
       */
      const uint64_t wait_for =
         f + 1 >= SCENE_WARMUP + s.frames ? f + 1 :
         f + 2 > s.depth ? f + 2 - s.depth : 0;
      if (wait_for)
         CHECK(kgpWaitSemaphore(dev, done, wait_for, KGP_TEST_TIMEOUT_NS));
      if (f + 1 == SCENE_WARMUP + s.frames)
         total = scene_wall_ns() - start;
      if (f == 0)
         scene_mark("frame 1");
      if (f >= SCENE_WARMUP && !last) {
         record[f - SCENE_WARMUP] = t1 - t0;
         submit[f - SCENE_WARMUP] = t2 - t1;
         frame[f - SCENE_WARMUP] = scene_wall_ns() - w0;
      }
   }
   scene_pool_stop(&pool);
   scene_report(&s, record, submit, frame, total);

   int ret = 0;
   if (kgp_test_offline()) {
      printf("scene: recorded and submitted (offline, results not "
             "checked)\n");
   } else {
      ret = scene_check(&s, out);
   }

   free(record);
   kgpDestroySemaphore(dev, done);
   for (unsigned m = 0; m < SCENE_MODES; m++)
      kgpDestroyPipeline(dev, pipeline[m]);
   kgpDestroyTexture(dev, target);
   for (uint32_t t = 0; t < s.textures; t++)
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
