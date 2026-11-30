/* What kgp_scene.c and its Vulkan twin vk_scene.c share: the scene's
 * contents, the check of the image and the report.
 */
#ifndef SCENE_H
#define SCENE_H

#include "tri_scene.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define SCENE_CELL 16u     /* pixels per object, and the texture's size */
#define SCENE_MODES 4u
#define SCENE_RUN 25u      /* draws between pipeline changes */
#define SCENE_WARMUP 16u
#define SCENE_MAX_THREADS 16u

struct scene_ps_root {
   uint32_t texture_index;
   uint32_t pad[15];
};

struct scene {
   uint32_t frames, objects, textures, heap_n;
   uint32_t depth;         /* frames in flight; 1 waits for each frame */
   uint32_t threads;       /* recording threads, a command buffer each */
   uint32_t side, size;    /* objects per row; the target's edge in pixels */
};

static inline struct scene
scene_args(int argc, char **argv)
{
   struct scene s = {
      .frames = argc > 1 ? strtoul(argv[1], NULL, 0) : 100,
      .objects = argc > 2 ? strtoul(argv[2], NULL, 0) : 400,
      .textures = argc > 3 ? strtoul(argv[3], NULL, 0) : 64,
      .heap_n = argc > 4 ? strtoul(argv[4], NULL, 0) : 1024,
      .depth = argc > 5 ? strtoul(argv[5], NULL, 0) : 1,
      .threads = argc > 6 ? strtoul(argv[6], NULL, 0) : 1,
      .side = 1,
   };
   if (s.frames < 1 || s.objects < 1 || s.objects > 65536 ||
       s.textures < 1 || s.textures > s.heap_n || s.heap_n > 65536 ||
       s.depth < 1 || s.depth > 8 ||
       s.threads < 1 || s.threads > SCENE_MAX_THREADS ||
       s.threads > s.objects) {
      fprintf(stderr, "usage: %s [frames [objects [textures "
              "[heap entries [frames in flight [threads]]]]]]\n", argv[0]);
      exit(1);
   }
   /* At most 64 x 64 cells (a 1024-pixel target); further objects are
    * drawn over earlier ones.
    */
   while (s.side * s.side < s.objects && s.side < 64)
      s.side++;
   s.size = s.side * SCENE_CELL;
   return s;
}

/* Texture t's one colour, as RGBA8 bytes in memory order. */
static inline uint32_t
scene_tex_color(uint32_t t)
{
   return ((t * 37 + 11) & 0xff) | ((t * 59 + 23) & 0xff) << 8 |
          ((t * 83 + 5) & 0xff) << 16 | 0xff000000u;
}

/* Texture t's place in the heap: spread, as a real heap's entries are. */
static inline uint32_t
scene_slot(const struct scene *s, uint32_t t)
{
   return (uint64_t)t * s->heap_n / s->textures;
}

/* Four vertices and two root structs per object; `vertices_gpu` is the
 * vertex array's GPU address.
 */
static inline void
scene_fill(const struct scene *s, struct tri_vertex *vertices,
           uint64_t vertices_gpu, struct tri_vs_root *vs_root,
           struct scene_ps_root *ps_root)
{
   for (uint32_t i = 0; i < s->objects; i++) {
      /* The cell's inner 12x12 pixels. */
      const uint32_t cell = i % (s->side * s->side);
      const float x0 = (cell % s->side * SCENE_CELL + 2) * 2.0f / s->size - 1.0f;
      const float y0 = (cell / s->side * SCENE_CELL + 2) * 2.0f / s->size - 1.0f;
      const float d = (SCENE_CELL - 4) * 2.0f / s->size;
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
         .vertices = vertices_gpu + (uint64_t)i * 4 * sizeof(*vertices),
      };
      ps_root[i] = (struct scene_ps_root) {
         .texture_index = scene_slot(s, i % s->textures),
      };
   }
}

/* What scene.frag makes of a texture's colour. */
static inline uint32_t
scene_expected(uint32_t c, unsigned mode)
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

/* `out`: the target read back, size x size RGBA8. */
static inline int
scene_check(const struct scene *s, const uint32_t *out)
{
   for (uint32_t i = 0; i < s->objects; i++) {
      const uint32_t cells = s->side * s->side, cell = i % cells;
      if ((uint64_t)i + cells < s->objects)
         continue;   /* drawn over by a later object */
      const uint32_t x = cell % s->side * SCENE_CELL + SCENE_CELL / 2;
      const uint32_t y = cell / s->side * SCENE_CELL + SCENE_CELL / 2;
      const uint32_t want = scene_expected(scene_tex_color(i % s->textures),
                                           i / SCENE_RUN % SCENE_MODES);
      if (out[y * s->size + x] != want) {
         fprintf(stderr, "object %u at (%u, %u): 0x%08x, expected 0x%08x\n",
                 i, x, y, out[y * s->size + x], want);
         return 1;
      }
   }
   printf("scene: all %u objects have their texture's colour\n", s->objects);
   return 0;
}

static inline uint64_t
scene_wall_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

/* Start-up: prints the wall time and the process's CPU time (all its
 * threads, the driver's included) since the previous call. NULL starts
 * the clock.
 */
static inline void
scene_mark(const char *what)
{
   static uint64_t wall, cpu;
   struct timespec ts;
   clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
   const uint64_t c = (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
   const uint64_t w = scene_wall_ns();
   if (what)
      printf("   start   %-10s %9.2f ms wall, %9.2f ms cpu\n", what,
             (w - wall) / 1e6, (c - cpu) / 1e6);
   wall = w;
   cpu = c;
}

/* The clock for "record" and "submit": this thread's CPU time, or with
 * several recording threads the wall time, which is what the frame waits
 * for.
 */
static inline uint64_t
scene_clock(const struct scene *s)
{
   return s->threads > 1 ? scene_wall_ns() : tri_cpu_ns();
}

/* Thread k of `threads` draws objects [scene_begin(k), scene_begin(k + 1))
 * into a command buffer of its own; they are submitted in order.
 */
static inline uint32_t
scene_begin(const struct scene *s, uint32_t k)
{
   return (uint64_t)s->objects * k / s->threads;
}

/* fn(ctx, k) for every k below `n`, each on its own thread, the threads
 * kept between runs. With n == 1 it is a plain call.
 */
struct scene_pool {
   pthread_t thread[SCENE_MAX_THREADS];
   struct scene_pool_arg {
      struct scene_pool *pool;
      uint32_t k;
   } arg[SCENE_MAX_THREADS];
   pthread_barrier_t go, done;
   void (*fn)(void *ctx, uint32_t k);
   void *ctx;
   uint32_t n;
   bool quit;
};

static void *
scene_pool_main(void *p)
{
   struct scene_pool_arg *arg = p;
   for (;;) {
      pthread_barrier_wait(&arg->pool->go);
      if (arg->pool->quit)
         return NULL;
      arg->pool->fn(arg->pool->ctx, arg->k);
      pthread_barrier_wait(&arg->pool->done);
   }
}

static inline void
scene_pool_start(struct scene_pool *pool, uint32_t n,
                 void (*fn)(void *ctx, uint32_t k), void *ctx)
{
   pool->fn = fn;
   pool->ctx = ctx;
   pool->n = n;
   pool->quit = false;
   if (n == 1)
      return;
   pthread_barrier_init(&pool->go, NULL, n + 1);
   pthread_barrier_init(&pool->done, NULL, n + 1);
   for (uint32_t k = 0; k < n; k++) {
      pool->arg[k] = (struct scene_pool_arg) { pool, k };
      if (pthread_create(&pool->thread[k], NULL, scene_pool_main,
                         &pool->arg[k]) != 0) {
         fprintf(stderr, "pthread_create failed\n");
         exit(1);
      }
   }
}

static inline void
scene_pool_run(struct scene_pool *pool)
{
   if (pool->n == 1) {
      pool->fn(pool->ctx, 0);
      return;
   }
   pthread_barrier_wait(&pool->go);
   pthread_barrier_wait(&pool->done);
}

static inline void
scene_pool_stop(struct scene_pool *pool)
{
   if (pool->n == 1)
      return;
   pool->quit = true;
   pthread_barrier_wait(&pool->go);
   for (uint32_t k = 0; k < pool->n; k++)
      pthread_join(pool->thread[k], NULL);
   pthread_barrier_destroy(&pool->go);
   pthread_barrier_destroy(&pool->done);
}

static inline int
scene_cmp_u64(const void *a, const void *b)
{
   const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
   return (x > y) - (x < y);
}

static inline void
scene_report_one(const char *what, uint64_t *ns, uint32_t n)
{
   qsort(ns, n, sizeof(*ns), scene_cmp_u64);
   printf("   %-7s median %9.1f us  (min %.1f, max %.1f)\n", what,
          ns[n / 2] / 1000.0, ns[0] / 1000.0, ns[n - 1] / 1000.0);
}

/* Three arrays of `frames` samples each, in nanoseconds, and the wall time
 * of all the timed frames from the first one's start to the last one's
 * completion. With frames in flight that total is what counts: it is
 * bounded by the slower of the CPU and the GPU.
 */
static inline void
scene_report(const struct scene *s, uint64_t *record, uint64_t *submit,
             uint64_t *frame, uint64_t total)
{
   printf("scene: %u frames of %u draws, %u textures in a heap of %u, "
          "%u pipeline changes\n", s->frames, s->objects, s->textures,
          s->heap_n, (s->objects + SCENE_RUN - 1) / SCENE_RUN);
   scene_report_one("record", record, s->frames);
   scene_report_one("submit", submit, s->frames);
   scene_report_one("frame", frame, s->frames);
   printf("   rate    %16.1f us per frame, %u in flight, %u recording "
          "thread%s\n", total / 1000.0 / s->frames, s->depth, s->threads,
          s->threads == 1 ? "" : "s");
}

#endif
