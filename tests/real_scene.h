/* A scene somebody else made, for kgp_real.c and vk_real.c: the blob
 * scripts/bake_scene.py writes (docs/scene.md says which scene and where
 * it comes from), the camera, the root structs of real.vert and real.frag,
 * and what both programs do with the frame they read back.
 *
 *   kgp_real [frames [in flight [threads]]]      scene: $KGP_REAL_SCENE
 *
 * Without KGP_REAL_SCENE the programs exit 77 (meson: skipped).
 * KGP_REAL_PPM=path writes the last frame there. KGP_REAL_EYE="x y z"
 * moves the camera, which stands in one place and turns.
 *
 * ponytail: every draw every frame, no culling on the CPU, base colour
 * only and one light. A renderer culls, and draws shadows and several
 * passes; the draw list here is one pass over the whole scene.
 */
#ifndef REAL_SCENE_H
#define REAL_SCENE_H

#include "scene.h"

#include <math.h>
#include <string.h>

#define REAL_WIDTH 1920u
#define REAL_HEIGHT 1080u
#define REAL_CLEAR_RGBA { 0.45f, 0.6f, 0.8f, 1.0f }
#define REAL_ALPHA_TEST 1u   /* real_draw::flags */

struct real_header {
   char magic[8];             /* "KGPSCN01" */
   uint32_t vertex_count, index_count, draw_count, texture_count, pad[2];
   /* Byte offsets from the start of the file. */
   uint64_t vertices, indices, draws, textures, pixels;
   float lo[3], hi[3];        /* world bounds; z is up */
};

/* real.vert: struct Vertex { vec3 pos; vec3 normal; vec2 uv; }, scalar */
struct real_vertex {
   float pos[3], normal[3], uv[2];
};

/* Sorted by flags, then texture. Indices are relative to first_vertex. */
struct real_draw {
   float model[12];           /* object to world, three rows of four */
   uint32_t first_vertex, first_index, index_count, texture, flags, pad;
};

/* RGBA8, sRGB-encoded, rows bottom-up as the UVs expect; the levels follow
 * one another from `offset` in the pixel section.
 */
struct real_texture {
   uint32_t width, height, mips, pad;
   uint64_t offset;
};

/* The roots. The vertex root is written for every draw of every frame. */
struct real_vs_root {
   uint64_t vertices;
   uint32_t pad[2];
   float mvp[16];             /* column-major, as GLSL's mat4 */
};
struct real_ps_root {
   uint32_t texture_index, sampler_index, pad[2];
};
_Static_assert(sizeof(struct real_header) == 96 &&
               sizeof(struct real_vertex) == 32 &&
               sizeof(struct real_draw) == 72 &&
               sizeof(struct real_texture) == 24 &&
               sizeof(struct real_vs_root) == 80, "layouts of bake_scene.py");

struct real {
   struct scene s;            /* objects: draws; for scene.h's helpers */
   const struct real_header *h;
   const struct real_vertex *vertices;
   const uint32_t *indices;
   const struct real_draw *draws;
   const struct real_texture *textures;
   const uint8_t *pixels;
   uint32_t switches;         /* pipeline changes in a frame */
   float eye[3];
};

static inline struct real
real_open(int argc, char **argv)
{
   const char *path = getenv("KGP_REAL_SCENE");
   FILE *f = path ? fopen(path, "rb") : NULL;
   if (!f) {
      printf("real: no scene (KGP_REAL_SCENE; docs/scene.md), skipped\n");
      exit(77);
   }
   CHECK(fseek(f, 0, SEEK_END) == 0);
   const long size = ftell(f);
   rewind(f);
   char *blob = malloc(size);
   CHECK(blob && fread(blob, 1, size, f) == (size_t)size);
   fclose(f);

   struct real r = { .h = (const struct real_header *)blob };
   const struct real_header *h = r.h;
   CHECK(size >= (long)sizeof(*h) && memcmp(h->magic, "KGPSCN01", 8) == 0);
   CHECK(h->draw_count && h->texture_count &&
         h->vertices + (uint64_t)h->vertex_count * sizeof(*r.vertices) <= (uint64_t)size &&
         h->indices + (uint64_t)h->index_count * 4 <= (uint64_t)size &&
         h->draws + (uint64_t)h->draw_count * sizeof(*r.draws) <= (uint64_t)size &&
         h->textures + (uint64_t)h->texture_count * sizeof(*r.textures) <= h->pixels &&
         h->pixels <= (uint64_t)size);
   r.vertices = (const void *)(blob + h->vertices);
   r.indices = (const void *)(blob + h->indices);
   r.draws = (const void *)(blob + h->draws);
   r.textures = (const void *)(blob + h->textures);
   r.pixels = (const uint8_t *)blob + h->pixels;
   for (uint32_t i = 0; i < h->draw_count; i++) {
      const struct real_draw *d = &r.draws[i];
      CHECK(d->texture < h->texture_count &&
            (uint64_t)d->first_index + d->index_count <= h->index_count &&
            d->first_vertex < h->vertex_count);
      r.switches += i == 0 || d->flags != d[-1].flags;
   }

   r.s = (struct scene) {
      .frames = argc > 1 ? strtoul(argv[1], NULL, 0) : 100,
      .objects = h->draw_count,
      .textures = h->texture_count,
      .heap_n = h->texture_count,
      .depth = argc > 2 ? strtoul(argv[2], NULL, 0) : 1,
      .threads = argc > 3 ? strtoul(argv[3], NULL, 0) : 1,
   };
   if (r.s.frames < 1 || r.s.depth < 1 || r.s.depth > 8 ||
       r.s.threads < 1 || r.s.threads > SCENE_MAX_THREADS ||
       r.s.threads > r.s.objects) {
      fprintf(stderr, "usage: %s [frames [frames in flight [threads]]]\n",
              argv[0]);
      exit(1);
   }
   /* Default: over the middle of the scene, a tenth of the way up. */
   for (unsigned i = 0; i < 3; i++)
      r.eye[i] = h->lo[i] + (h->hi[i] - h->lo[i]) * (i == 2 ? 0.1f : 0.5f);
   const char *eye = getenv("KGP_REAL_EYE");
   if (eye)
      CHECK(sscanf(eye, "%f %f %f", &r.eye[0], &r.eye[1], &r.eye[2]) == 3);
   return r;
}

/* Frame f's view-projection, four rows: the camera turns a little each
 * frame. Clip space as kgp.h has it: y down, z from 0 to 1.
 */
static inline void
real_viewproj(const struct real *r, uint32_t f, float vp[4][4])
{
   const float yaw = 0.7f + f * 0.004f;
   const float fwd[3] = { cosf(yaw), sinf(yaw), 0.0f };
   const float right[3] = { fwd[1], -fwd[0], 0.0f };
   const float t = 0.577f;    /* tan(30 degrees): 60 degrees top to bottom */
   const float aspect = (float)REAL_WIDTH / REAL_HEIGHT;
   const float near = 0.1f;
   float far = 0.0f;
   for (unsigned i = 0; i < 3; i++)
      far += (r->h->hi[i] - r->h->lo[i]) * (r->h->hi[i] - r->h->lo[i]);
   far = sqrtf(far);
   const float a = far / (far - near), b = -far * near / (far - near);
   const float rows[4][3] = {
      { right[0] / (t * aspect), right[1] / (t * aspect), 0.0f },
      { 0.0f, 0.0f, -1.0f / t },
      { fwd[0] * a, fwd[1] * a, 0.0f },
      { fwd[0], fwd[1], 0.0f },
   };
   for (unsigned i = 0; i < 4; i++) {
      vp[i][3] = i == 2 ? b : 0.0f;
      for (unsigned j = 0; j < 3; j++) {
         vp[i][j] = rows[i][j];
         vp[i][3] -= rows[i][j] * r->eye[j];
      }
   }
}

/* What a frame costs the CPU per draw besides the API: the draw's vertex
 * root, with vp * model.
 */
static inline void
real_vs_root_write(struct real_vs_root *root, uint64_t vertices_gpu,
                   const struct real_draw *d, const float vp[4][4])
{
   struct real_vs_root v = {
      .vertices = vertices_gpu +
                  (uint64_t)d->first_vertex * sizeof(struct real_vertex),
   };
   for (unsigned row = 0; row < 4; row++) {
      for (unsigned col = 0; col < 4; col++) {
         v.mvp[col * 4 + row] = vp[row][0] * d->model[col] +
                                vp[row][1] * d->model[4 + col] +
                                vp[row][2] * d->model[8 + col] +
                                (col == 3 ? vp[row][3] : 0.0f);
      }
   }
   *root = v;   /* one pass over write-combined memory */
}

static inline void
real_report(const struct real *r, uint64_t *record, uint64_t *submit,
            uint64_t *frame, uint64_t total)
{
   const struct scene *s = &r->s;
   printf("real: %u frames of %u draws, %u triangles, %u textures, "
          "%u pipeline changes, %ux%u\n", s->frames, s->objects,
          r->h->index_count / 3, s->textures, r->switches,
          REAL_WIDTH, REAL_HEIGHT);
   scene_report_one("record", record, s->frames);
   scene_report_one("submit", submit, s->frames);
   scene_report_one("frame", frame, s->frames);
   printf("   rate    %16.1f us per frame, %u in flight, %u recording "
          "thread%s\n", total / 1000.0 / s->frames, s->depth, s->threads,
          s->threads == 1 ? "" : "s");
}

/* `out`: the last frame, RGBA8. The picture itself is compared between
 * the programs (scripts/host/compare-ppm.py); here only that the scene
 * covers most of it.
 */
static inline int
real_check(const uint32_t *out)
{
   const char *ppm = getenv("KGP_REAL_PPM");
   if (ppm) {
      FILE *f = fopen(ppm, "wb");
      CHECK(f);
      fprintf(f, "P6\n%u %u\n255\n", REAL_WIDTH, REAL_HEIGHT);
      for (uint32_t i = 0; i < REAL_WIDTH * REAL_HEIGHT; i++)
         fwrite(&out[i], 1, 3, f);
      fclose(f);
   }
   if (kgp_test_offline()) {
      printf("real: recorded and submitted (offline, results not checked)\n");
      return 0;
   }
   const float clear[4] = REAL_CLEAR_RGBA;
   uint32_t drawn = 0;
   for (uint32_t i = 0; i < REAL_WIDTH * REAL_HEIGHT; i++) {
      bool differs = false;
      for (unsigned ch = 0; ch < 3; ch++) {
         const int d = (int)(out[i] >> (8 * ch) & 0xff) -
                       (int)(clear[ch] * 255.0f + 0.5f);
         differs |= d < -1 || d > 1;
      }
      drawn += differs;
   }
   printf("real: the scene covers %u%% of the frame\n",
          drawn / (REAL_WIDTH * REAL_HEIGHT / 100));
   return drawn > REAL_WIDTH * REAL_HEIGHT / 4 ? 0 : 1;
}

#endif
