/* A scene somebody else made (tests/real_scene.h, docs/scene.md) drawn
 * the way kgp_scene.c draws its generated one: every draw of the scene
 * every frame, with a depth target, mip-mapped textures through the two
 * heaps, and per-frame data: the camera turns, so each draw's vertex root
 * is rewritten each frame. Reports as kgp_scene does; "record" includes
 * writing the roots.
 *
 * Geometry and textures lie in KGP_MEMORY_GPU memory and are filled by GPU
 * copies from a staging buffer, as a renderer's are. vk_real.c is the same
 * frame in plain Vulkan.
 */
#include "kgp_test.h"

#include "real_scene.h"
#include "real_ps_spv.h"
#include "real_vs_spv.h"

#define SPAN(a) ((KgpByteSpan) { a, sizeof(a) })
#define STAGE_BYTES ((size_t)32 << 20)

/* Copies into GPU-only memory through one staging buffer, submitting and
 * waiting whenever it is full.
 */
struct upload {
   KgpDevice dev;
   KgpQueue queue;
   KgpSemaphore done;
   uint64_t value;
   char *stage;
   size_t used;
   KgpCommandBuffer cb;
};

static void
upload_flush(struct upload *u)
{
   if (!u->cb)
      return;
   kgpBarrier(u->cb, KGP_STAGE_TRANSFER,
              KGP_STAGE_VERTEX_SHADER | KGP_STAGE_PIXEL_SHADER,
              KGP_HAZARD_NONE);
   CHECK(kgpSubmit(u->queue, &u->cb, 1, u->done, ++u->value));
   CHECK(kgpWaitSemaphore(u->dev, u->done, u->value, KGP_TEST_TIMEOUT_NS));
   u->cb = NULL;
   u->used = 0;
}

/* `bytes` (at most STAGE_BYTES) of src in the staging buffer: its GPU
 * pointer, good until the next call.
 */
static void *
upload_stage(struct upload *u, const void *src, size_t bytes)
{
   CHECK(bytes <= STAGE_BYTES);
   if (u->used + bytes > STAGE_BYTES)
      upload_flush(u);
   if (!u->cb) {
      u->cb = kgpStartCommandRecording(u->queue);
      CHECK(u->cb);
   }
   char *at = u->stage + u->used;
   memcpy(at, src, bytes);
   u->used += (bytes + 63) & ~(size_t)63;
   return kgpHostToDevicePointer(u->dev, at);
}

static void *
upload_buffer(struct upload *u, const void *src, size_t bytes)
{
   char *gpu = kgpMalloc(u->dev, bytes, 4096, KGP_MEMORY_GPU);
   CHECK(gpu);
   for (size_t at = 0; at < bytes; at += STAGE_BYTES) {
      const size_t n = bytes - at < STAGE_BYTES ? bytes - at : STAGE_BYTES;
      void *staged = upload_stage(u, (const char *)src + at, n);
      kgpMemCpy(u->cb, gpu + at, staged, n);
   }
   return gpu;
}

struct recording {
   const struct real *r;
   KgpQueue queue;
   KgpRenderPassDesc pass;
   KgpPipeline pipeline[2];
   KgpDepthStencilState less;
   void *heap_gpu, *samplers_gpu;
   char *vertices_gpu, *indices_gpu, *ps_gpu;
   struct real_vs_root *vs_roots;   /* this frame's, and where the GPU */
   char *vs_gpu;                    /* sees them */
   float vp[4][4];
   KgpCommandBuffer cbs[SCENE_MAX_THREADS];
};

/* Thread k's share of the frame. */
static void
record_part(void *p, uint32_t k)
{
   struct recording *rec = p;
   const struct real *r = rec->r;
   const uint32_t begin = scene_begin(&r->s, k), end = scene_begin(&r->s, k + 1);

   KgpCommandBuffer cb = kgpStartCommandRecording(rec->queue);
   CHECK(cb);
   kgpSetActiveTextureHeapPtr(cb, rec->heap_gpu, r->s.heap_n);
   kgpSetActiveSamplerHeapPtr(cb, rec->samplers_gpu, 1);
   KgpRenderPassDesc pass = rec->pass;
   if (k > 0) {
      pass.colorTargets[0].load = KGP_LOAD_KEEP;
      pass.depthTarget.load = KGP_LOAD_KEEP;
   }
   kgpBeginRenderPass(cb, &pass);
   kgpSetDepthStencilState(cb, rec->less);
   for (uint32_t i = begin; i < end; i++) {
      const struct real_draw *d = &r->draws[i];
      if (i == begin || d->flags != d[-1].flags)
         kgpSetPipeline(cb, rec->pipeline[d->flags & REAL_ALPHA_TEST]);
      real_vs_root_write(&rec->vs_roots[i], (uintptr_t)rec->vertices_gpu,
                         d, rec->vp);
      kgpDrawIndexedInstanced(
         cb, rec->vs_gpu + i * sizeof(struct real_vs_root),
         rec->ps_gpu + i * sizeof(struct real_ps_root),
         rec->indices_gpu + (size_t)d->first_index * sizeof(uint32_t),
         d->index_count, 1);
   }
   kgpEndRenderPass(cb);
   rec->cbs[k] = cb;
}

int
main(int argc, char **argv)
{
   const struct real r = real_open(argc, argv);
   const struct scene s = r.s;
   const struct real_header *h = r.h;

   scene_mark(NULL);
   KgpDevice dev = kgpCreateDevice(0);
   scene_mark("device");
   CHECK(dev);
   KgpQueue queue = kgpGetQueue(dev);

   struct upload up = {
      .dev = dev, .queue = queue, .done = kgpCreateSemaphore(dev, 0),
      .stage = kgpMalloc(dev, STAGE_BYTES, 4096, KGP_MEMORY_READBACK),
   };
   CHECK(up.done && up.stage);

   char *vertices_gpu = upload_buffer(
      &up, r.vertices, (size_t)h->vertex_count * sizeof(*r.vertices));
   char *indices_gpu = upload_buffer(
      &up, r.indices, (size_t)h->index_count * sizeof(*r.indices));

   /* The textures and the two heaps. */
   KgpDescriptor256 *heap =
      kgpMalloc(dev, s.heap_n * sizeof(*heap), 64, KGP_MEMORY_DEFAULT);
   KgpDescriptor256 *samplers =
      kgpMalloc(dev, sizeof(*samplers), 64, KGP_MEMORY_DEFAULT);
   KgpTexture *tex = calloc(s.textures, sizeof(*tex));
   void **tex_mem = calloc(s.textures, sizeof(*tex_mem));
   CHECK(heap && samplers && tex && tex_mem);
   for (uint32_t t = 0; t < s.textures; t++) {
      const struct real_texture *rt = &r.textures[t];
      const KgpTextureDesc desc = {
         .format = KGP_FORMAT_RGBA8_SRGB,
         .width = rt->width, .height = rt->height, .mipCount = rt->mips,
      };
      KgpSizeAlign sa;
      CHECK(kgpTextureSizeAlign(dev, &desc, &sa));
      tex_mem[t] = kgpMalloc(dev, sa.size, sa.align, KGP_MEMORY_GPU);
      CHECK(tex_mem[t]);
      tex[t] = kgpCreateTexture(dev, &desc, tex_mem[t]);
      CHECK(tex[t]);
      const uint8_t *pixels = r.pixels + rt->offset;
      for (uint32_t m = 0; m < rt->mips; m++) {
         const uint32_t w = rt->width >> m ? rt->width >> m : 1;
         const uint32_t hh = rt->height >> m ? rt->height >> m : 1;
         void *staged = upload_stage(&up, pixels, (size_t)w * hh * 4);
         kgpCopyToTexture(up.cb, tex[t], m, 0, staged, w * 4);
         pixels += (size_t)w * hh * 4;
      }
      CHECK(kgpTextureViewDescriptor(tex[t], NULL, &heap[t]));
   }
   upload_flush(&up);
   scene_mark("upload");
   CHECK(kgpSamplerDescriptor(dev, &(KgpSamplerDesc) {
      .minFilter = KGP_FILTER_LINEAR, .magFilter = KGP_FILTER_LINEAR,
      .mipFilter = KGP_FILTER_LINEAR, .maxLod = 16.0f,
   }, &samplers[0]));

   const KgpTextureDesc target_desc = {
      .format = KGP_FORMAT_RGBA8_UNORM,
      .width = REAL_WIDTH, .height = REAL_HEIGHT,
   };
   const KgpTextureDesc depth_desc = {
      .format = KGP_FORMAT_D32_FLOAT,
      .width = REAL_WIDTH, .height = REAL_HEIGHT,
   };
   KgpSizeAlign sa;
   CHECK(kgpTextureSizeAlign(dev, &target_desc, &sa));
   void *target_mem = kgpMalloc(dev, sa.size, sa.align, KGP_MEMORY_GPU);
   CHECK(kgpTextureSizeAlign(dev, &depth_desc, &sa));
   void *depth_mem = kgpMalloc(dev, sa.size, sa.align, KGP_MEMORY_GPU);
   const size_t out_bytes = (size_t)REAL_WIDTH * REAL_HEIGHT * 4;
   uint32_t *out = kgpMalloc(dev, out_bytes, 64, KGP_MEMORY_READBACK);
   CHECK(target_mem && depth_mem && out);
   memset(out, 0, out_bytes);
   KgpTexture target = kgpCreateTexture(dev, &target_desc, target_mem);
   KgpTexture depth = kgpCreateTexture(dev, &depth_desc, depth_mem);
   CHECK(target && depth);

   /* The pixel roots are written once; the vertex roots every frame, a
    * set for each frame in flight.
    */
   struct real_ps_root *ps_roots = kgpMalloc(
      dev, (size_t)s.objects * sizeof(*ps_roots), 64, KGP_MEMORY_DEFAULT);
   struct real_vs_root *vs_roots = kgpMalloc(
      dev, (size_t)s.depth * s.objects * sizeof(*vs_roots), 64,
      KGP_MEMORY_DEFAULT);
   CHECK(ps_roots && vs_roots);
   for (uint32_t i = 0; i < s.objects; i++)
      ps_roots[i] = (struct real_ps_root) { .texture_index = r.draws[i].texture };

   struct recording rec = {
      .r = &r, .queue = queue,
      .pass = {
         .colorTargetCount = 1,
         .colorTargets = { {
            .texture = target, .load = KGP_LOAD_CLEAR,
            .clearColor = REAL_CLEAR_RGBA,
         } },
         .depthTarget = {
            .texture = depth, .load = KGP_LOAD_CLEAR, .clearDepth = 1.0f,
         },
      },
      .heap_gpu = kgpHostToDevicePointer(dev, heap),
      .samplers_gpu = kgpHostToDevicePointer(dev, samplers),
      .vertices_gpu = vertices_gpu, .indices_gpu = indices_gpu,
      .ps_gpu = kgpHostToDevicePointer(dev, ps_roots),
   };
   for (unsigned m = 0; m < 2; m++) {
      const KgpSpecConstant alpha_test = { .id = 0, .value = m };
      rec.pipeline[m] = kgpCreateGraphicsPipeline(
         dev, SPAN(real_vs_spv), SPAN(real_ps_spv),
         &(KgpRasterDesc) {
            /* Cut-outs are leaves and the like: both sides. */
            .cull = m ? KGP_CULL_NONE : KGP_CULL_CW,
            .colorTargetCount = 1,
            .colorFormats = { KGP_FORMAT_RGBA8_UNORM },
            .depthFormat = KGP_FORMAT_D32_FLOAT,
         },
         &(KgpSpecialization) { &alpha_test, 1 });
      CHECK(rec.pipeline[m]);
   }
   rec.less = kgpCreateDepthStencilState(dev, &(KgpDepthStencilDesc) {
      .depthTest = true, .depthWrite = true, .depthCompare = KGP_COMPARE_LESS,
   });
   KgpSemaphore done = kgpCreateSemaphore(dev, 0);
   CHECK(rec.less && done);

   uint64_t *record = calloc(s.frames * 3, sizeof(*record));
   CHECK(record);
   uint64_t *submit = record + s.frames, *frame = submit + s.frames;
   uint64_t start = 0, total = 0;
   struct scene_pool pool;
   scene_mark("setup");
   scene_pool_start(&pool, s.threads, record_part, &rec);

   /* The last frame is the one read back; it is not timed. */
   for (uint32_t f = 0; f < SCENE_WARMUP + s.frames + 1; f++) {
      const bool last = f == SCENE_WARMUP + s.frames;
      const uint64_t w0 = scene_wall_ns(), t0 = scene_clock(&s);
      if (f == SCENE_WARMUP)
         start = w0;
      rec.vs_roots = vs_roots + (size_t)(f % s.depth) * s.objects;
      rec.vs_gpu = kgpHostToDevicePointer(dev, rec.vs_roots);
      real_viewproj(&r, f, rec.vp);
      scene_pool_run(&pool);
      KgpCommandBuffer cb = rec.cbs[s.threads - 1];
      if (last) {
         kgpBarrier(cb, KGP_STAGE_RASTER_COLOR_OUT, KGP_STAGE_TRANSFER,
                    KGP_HAZARD_NONE);
         kgpCopyFromTexture(cb, target, 0, 0,
                            kgpHostToDevicePointer(dev, out), REAL_WIDTH * 4);
      }
      const uint64_t t1 = scene_clock(&s);
      CHECK(kgpSubmit(queue, rec.cbs, s.threads, done, f + 1));
      const uint64_t t2 = scene_clock(&s);
      /* As kgp_scene.c: `depth` frames in flight. */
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
   real_report(&r, record, submit, frame, total);
   const int ret = real_check(out);

   free(record);
   kgpDestroySemaphore(dev, done);
   kgpDestroySemaphore(dev, up.done);
   kgpDestroyDepthStencilState(dev, rec.less);
   for (unsigned m = 0; m < 2; m++)
      kgpDestroyPipeline(dev, rec.pipeline[m]);
   kgpDestroyTexture(dev, depth);
   kgpDestroyTexture(dev, target);
   for (uint32_t t = 0; t < s.textures; t++) {
      kgpDestroyTexture(dev, tex[t]);
      kgpFree(dev, tex_mem[t]);
   }
   free(tex_mem);
   free(tex);
   kgpFree(dev, vs_roots);
   kgpFree(dev, ps_roots);
   kgpFree(dev, out);
   kgpFree(dev, depth_mem);
   kgpFree(dev, target_mem);
   kgpFree(dev, samplers);
   kgpFree(dev, heap);
   kgpFree(dev, indices_gpu);
   kgpFree(dev, vertices_gpu);
   kgpFree(dev, up.stage);
   kgpDestroyDevice(dev);
   return ret;
}
