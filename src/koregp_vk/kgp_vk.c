/*
 * KoreGP over Vulkan: the proposal's section 9 portability backend,
 * libkoregp_vk.so. The same header as libkoregp.so, implemented on any
 * Vulkan 1.3 driver, so that one KoreGP program can be measured natively
 * and layered, and run where there is no native backend (the proprietary
 * NVIDIA driver, for one).
 *
 * What the layer has to do that the native frontend does not is the point
 * of having it, so it is marked where it happens:
 *   - a GPU pointer is turned back into VkBuffer + offset (find());
 *   - the texture heap, which is plain caller memory, is mirrored into a
 *     descriptor set by scanning it at every submit (heap_sync());
 *   - storage images get their own binding: one Vulkan binding has one
 *     descriptor type, so the SPIR-V is patched (spv_scan());
 *   - every image stays in VK_IMAGE_LAYOUT_GENERAL, since kgpBarrier names
 *     no resources.
 *
 * Not expressible in Vulkan, and refused: split barriers
 * (kgpSignalAfter/kgpWaitBefore), per-draw root pointers in a multi-draw,
 * heap entries written by a shader, a heap in memory that is not
 * CPU-mapped. Not written: KGP_PRESENT_DISPLAY, the validation mode.
 *
 * ponytail: single-threaded (one VkCommandPool and unlocked lists, so it
 * does not meet kgp.h's threading rule; a pool per thread and a device
 * lock would), one file, and kgpFree waits for the queue
 * instead of deferring. Split it and defer properly if this becomes more
 * than a measuring instrument.
 *
 * SPDX-License-Identifier: MIT
 */
#include <koregp/kgp.h>

#include <vulkan/vulkan.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ponytail: the header allows 2^20 texture heap entries; a descriptor set
 * that size per heap is the cost. Raise it when something needs it.
 */
#define MAX_TEX 65536u
#define MAX_SAMP 4096u
#define MAX_SETS 8u
#define MAGIC_TEX 0x5647504bu  /* "KPGV" */
#define MAGIC_SAMP 0x5347504bu

#define ERR(...) do {                         \
   fprintf(stderr, "koregp-vk: " __VA_ARGS__); \
   fputc('\n', stderr);                       \
} while (0)

struct alloc {
   uint64_t gpu;       /* the buffer's device address */
   uint64_t size;
   void *cpu;          /* mapping of the whole buffer, or NULL */
   void *ret;          /* what kgpMalloc returned */
   VkBuffer buf;
   VkDeviceMemory mem;
   uint32_t mem_type;
};

struct heapset {
   uint64_t tex, samp;
   VkDescriptorSet set;
   uint32_t *tshadow, *sshadow;   /* what each descriptor was last written from */
};

struct view {
   VkImageView view;
   VkImageUsageFlags usage;
};

struct KgpTexture_T {
   KgpDevice dev;
   KgpTextureDesc d;
   VkImage img;
   VkFormat fmt;
   VkImageAspectFlags aspect;
   VkImageUsageFlags usage;
   void *owned;        /* swapchain textures own their memory */
   VkDeviceMemory private_mem;   /* see kgpCreateTexture */
   struct { KgpViewDesc key; uint32_t id; } *desc_views;
   uint32_t ndesc_views;
   struct { uint32_t mip, layer; VkImageView view; } *att_views;
   uint32_t natt_views;
};

struct KgpPipeline_T {
   VkPipeline p;
   VkPipelineBindPoint bp;
   bool mesh;
   uint32_t ncolor;
   uint32_t write[KGP_MAX_COLOR_TARGETS];
   KGP_FORMAT color[KGP_MAX_COLOR_TARGETS], depth;
};

struct KgpDepthStencilState_T { KgpDepthStencilDesc d; };
struct KgpBlendState_T { KgpBlendDesc d; };

struct KgpCommandBuffer_T {
   KgpDevice dev;
   VkCommandBuffer cb;
   uint64_t seq;
   struct KgpCommandBuffer_T *next;
   KgpPipeline pipe;
   uint64_t tex, samp;
   uint32_t ntex, nsamp;
   struct heapset *set;
   bool set_dirty[2];
   bool dyn_dirty;
   KgpDepthStencilState ds;
   KgpBlendState blend;
   bool failed;
   bool in_pass;
   uint32_t pass_ncolor;
   KGP_FORMAT pass_color[KGP_MAX_COLOR_TARGETS], pass_depth;
   struct { struct heapset *set; uint32_t ntex, nsamp; } used[MAX_SETS];
   uint32_t nused;
};

struct KgpSwapchain_T {
   KgpDevice dev;
   KgpTexture tex[2];
   uint32_t next;
   bool acquired;
};

struct KgpDevice_T {
   VkInstance inst;
   VkPhysicalDevice pdev;
   VkDevice dev;
   VkQueue queue;
   VkCommandPool pool;
   VkDescriptorPool dpool;
   VkDescriptorSetLayout dsl;
   VkPipelineLayout layout;
   VkShaderStageFlags push_stages;
   bool mesh, eds3;
   VkPhysicalDeviceProperties props;
   VkPhysicalDeviceMemoryProperties memprops;
   VkSemaphore done;           /* timeline: one tick per submit */
   uint64_t seq;
   struct alloc *allocs;       /* sorted by gpu */
   uint32_t nallocs, last;
   struct view *views;         /* descriptor id - 1 indexes this */
   uint32_t nviews;
   VkSampler samplers[MAX_SAMP];
   KgpSamplerDesc sdesc[MAX_SAMP];
   uint32_t nsamplers;
   struct heapset sets[MAX_SETS];
   uint32_t nsets;
   uint64_t tex, samp;         /* the queue's active heaps */
   uint32_t ntex, nsamp;
   struct KgpCommandBuffer_T *free_cbs, *pending;
   /* Extension entry points: the loader does not export them. */
   PFN_vkCmdSetColorBlendEnableEXT SetColorBlendEnable;
   PFN_vkCmdSetColorBlendEquationEXT SetColorBlendEquation;
   PFN_vkCmdSetColorWriteMaskEXT SetColorWriteMask;
   PFN_vkCmdDrawMeshTasksEXT DrawMeshTasks;
   PFN_vkCmdDrawMeshTasksIndirectEXT DrawMeshTasksIndirect;
};

/* Memory ------------------------------------------------------------------ */

/* The layering tax in one function: the caller has an address, Vulkan wants
 * the buffer it came from. The driver turns it back into the address.
 */
static struct alloc *
find(KgpDevice dev, const void *gpu_ptr, uint64_t *off)
{
   const uint64_t a = (uintptr_t)gpu_ptr;
   if (dev->last < dev->nallocs) {
      struct alloc *l = &dev->allocs[dev->last];
      if (a >= l->gpu && a - l->gpu < l->size) {
         *off = a - l->gpu;
         return l;
      }
   }
   uint32_t lo = 0, hi = dev->nallocs;
   while (lo < hi) {
      const uint32_t mid = (lo + hi) / 2;
      if (dev->allocs[mid].gpu <= a)
         lo = mid + 1;
      else
         hi = mid;
   }
   if (lo == 0 || a - dev->allocs[lo - 1].gpu >= dev->allocs[lo - 1].size)
      return NULL;
   dev->last = lo - 1;
   *off = a - dev->allocs[lo - 1].gpu;
   return &dev->allocs[lo - 1];
}

/* Misuse fails the command buffer, not the process: nothing more is
 * recorded into it and kgpSubmit refuses it.
 */
#define LIVE(cb) do { if ((cb)->failed) return; } while (0)
#define FAIL(cb, ...) do { ERR(__VA_ARGS__); (cb)->failed = true; return; } while (0)

static struct alloc *
find_cb(KgpCommandBuffer cb, const void *gpu_ptr, uint64_t *off, const char *what)
{
   struct alloc *a = find(cb->dev, gpu_ptr, off);
   if (!a) {
      ERR("%s: %p is not a GPU pointer into a kgpMalloc allocation",
          what, gpu_ptr);
      cb->failed = true;
   }
   return a;
}

static void
settle(KgpDevice dev)
{
   vkWaitSemaphores(dev->dev, &(VkSemaphoreWaitInfo) {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1,
      .pSemaphores = &dev->done,
      .pValues = &dev->seq,
   }, UINT64_MAX);
}

KGP_API void *
kgpMalloc(KgpDevice dev, size_t bytes, size_t align, KGP_MEMORY type)
{
   if (align == 0)
      align = 1;
   if (bytes == 0 || (align & (align - 1))) {
      ERR("kgpMalloc: bad size or alignment");
      return NULL;
   }
   struct alloc a = { .size = bytes + align };
   if (vkCreateBuffer(dev->dev, &(VkBufferCreateInfo) {
          .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
          .size = a.size,
          .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                   VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                   VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
       }, NULL, &a.buf) != VK_SUCCESS)
      return NULL;
   VkMemoryRequirements reqs;
   vkGetBufferMemoryRequirements(dev->dev, a.buf, &reqs);

   const VkMemoryPropertyFlags host =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   const VkMemoryPropertyFlags local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
   /* First choice, then what will do. */
   VkMemoryPropertyFlags want[3][2][2] = {
      [KGP_MEMORY_DEFAULT]  = { { host | local, cached }, { host, 0 } },
      [KGP_MEMORY_GPU]      = { { local, host }, { local, 0 } },
      [KGP_MEMORY_READBACK] = { { host | cached, 0 }, { host, 0 } },
   };
   /* The layer reads the texture heap at every submit (heap_sync), and what
    * a discrete GPU's driver maps for device-local memory is write-combined:
    * reads of it take about 0.7 us per heap entry on the proprietary NVIDIA
    * driver. KGP_VK_CACHED=1 puts all DEFAULT memory in cached system memory
    * instead, which the GPU then reads across the bus. The layer cannot
    * know which allocation will hold a heap, so it is one or the other.
    */
   if (getenv("KGP_VK_CACHED")) {
      want[KGP_MEMORY_DEFAULT][0][0] = host | cached;
      want[KGP_MEMORY_DEFAULT][0][1] = 0;
   }
   a.mem_type = UINT32_MAX;
   for (unsigned pass = 0; pass < 2 && a.mem_type == UINT32_MAX; pass++) {
      for (uint32_t i = 0; i < dev->memprops.memoryTypeCount; i++) {
         const VkMemoryPropertyFlags f = dev->memprops.memoryTypes[i].propertyFlags;
         if ((reqs.memoryTypeBits & (1u << i)) &&
             (f & want[type][pass][0]) == want[type][pass][0] &&
             !(f & want[type][pass][1])) {
            a.mem_type = i;
            break;
         }
      }
   }
   if (a.mem_type == UINT32_MAX ||
       vkAllocateMemory(dev->dev, &(VkMemoryAllocateInfo) {
          .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
          .pNext = &(VkMemoryAllocateFlagsInfo) {
             .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
             .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
          },
          .allocationSize = reqs.size,
          .memoryTypeIndex = a.mem_type,
       }, NULL, &a.mem) != VK_SUCCESS) {
      ERR("kgpMalloc: no memory for %zu bytes", bytes);
      vkDestroyBuffer(dev->dev, a.buf, NULL);
      return NULL;
   }
   vkBindBufferMemory(dev->dev, a.buf, a.mem, 0);
   a.gpu = vkGetBufferDeviceAddress(dev->dev, &(VkBufferDeviceAddressInfo) {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = a.buf,
   });
   const uint64_t pad = (0 - a.gpu) & (align - 1);
   if (type != KGP_MEMORY_GPU) {
      vkMapMemory(dev->dev, a.mem, 0, VK_WHOLE_SIZE, 0, &a.cpu);
      a.ret = (char *)a.cpu + pad;
   } else {
      a.ret = (void *)(uintptr_t)(a.gpu + pad);
   }

   dev->allocs = realloc(dev->allocs, (dev->nallocs + 1) * sizeof(a));
   uint32_t i = dev->nallocs++;
   for (; i > 0 && dev->allocs[i - 1].gpu > a.gpu; i--)
      dev->allocs[i] = dev->allocs[i - 1];
   dev->allocs[i] = a;
   return a.ret;
}

KGP_API void
kgpFree(KgpDevice dev, void *ptr)
{
   for (uint32_t i = 0; i < dev->nallocs; i++) {
      struct alloc *a = &dev->allocs[i];
      if (a->ret != ptr)
         continue;
      settle(dev);
      vkDestroyBuffer(dev->dev, a->buf, NULL);
      vkFreeMemory(dev->dev, a->mem, NULL);
      memmove(a, a + 1, (--dev->nallocs - i) * sizeof(*a));
      return;
   }
   ERR("kgpFree: %p was not returned by kgpMalloc", ptr);
}

KGP_API void *
kgpHostToDevicePointer(KgpDevice dev, void *p)
{
   for (uint32_t i = 0; i < dev->nallocs; i++) {
      const struct alloc *a = &dev->allocs[i];
      const uintptr_t base = (uintptr_t)(a->cpu ? a->cpu : (void *)(uintptr_t)a->gpu);
      if ((uintptr_t)p >= base && (uintptr_t)p - base < a->size)
         return (void *)(uintptr_t)(a->gpu + ((uintptr_t)p - base));
   }
   return NULL;
}

/* Internal one-shot command buffers --------------------------------------- */

static VkCommandBuffer
now_begin(KgpDevice dev)
{
   VkCommandBuffer cb;
   vkAllocateCommandBuffers(dev->dev, &(VkCommandBufferAllocateInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = dev->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   }, &cb);
   vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   });
   return cb;
}

static void
now_end(KgpDevice dev, VkCommandBuffer cb)
{
   vkEndCommandBuffer(cb);
   vkQueueSubmit(dev->queue, 1, &(VkSubmitInfo) {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   }, VK_NULL_HANDLE);
   vkQueueWaitIdle(dev->queue);
   vkFreeCommandBuffers(dev->dev, dev->pool, 1, &cb);
}

/* Textures ---------------------------------------------------------------- */

static const struct {
   VkFormat vk;
   uint32_t texel;
   VkImageAspectFlags aspect;
} formats[] = {
   [KGP_FORMAT_RGBA8_UNORM] = { VK_FORMAT_R8G8B8A8_UNORM, 4, VK_IMAGE_ASPECT_COLOR_BIT },
   [KGP_FORMAT_RGBA8_SRGB] = { VK_FORMAT_R8G8B8A8_SRGB, 4, VK_IMAGE_ASPECT_COLOR_BIT },
   [KGP_FORMAT_R32_UINT] = { VK_FORMAT_R32_UINT, 4, VK_IMAGE_ASPECT_COLOR_BIT },
   [KGP_FORMAT_R32_FLOAT] = { VK_FORMAT_R32_SFLOAT, 4, VK_IMAGE_ASPECT_COLOR_BIT },
   [KGP_FORMAT_RGBA16_FLOAT] = { VK_FORMAT_R16G16B16A16_SFLOAT, 8, VK_IMAGE_ASPECT_COLOR_BIT },
   [KGP_FORMAT_RGBA32_FLOAT] = { VK_FORMAT_R32G32B32A32_SFLOAT, 16, VK_IMAGE_ASPECT_COLOR_BIT },
   [KGP_FORMAT_D32_FLOAT] = { VK_FORMAT_D32_SFLOAT, 4, VK_IMAGE_ASPECT_DEPTH_BIT },
   [KGP_FORMAT_D24_UNORM_S8_UINT] = { VK_FORMAT_D24_UNORM_S8_UINT, 4,
                                      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT },
   [KGP_FORMAT_BGRA8_UNORM] = { VK_FORMAT_B8G8R8A8_UNORM, 4, VK_IMAGE_ASPECT_COLOR_BIT },
};

static bool
format_ok(KGP_FORMAT f)
{
   return f > KGP_FORMAT_NONE && f < sizeof(formats) / sizeof(formats[0]);
}

static VkImageUsageFlags
format_usage(KgpDevice dev, VkFormat fmt, bool linear, uint32_t samples)
{
   VkFormatProperties p;
   vkGetPhysicalDeviceFormatProperties(dev->pdev, fmt, &p);
   const VkFormatFeatureFlags f =
      linear ? p.linearTilingFeatures : p.optimalTilingFeatures;
   VkImageUsageFlags u = 0;
   if (samples <= 1)
      u |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)
      u |= VK_IMAGE_USAGE_SAMPLED_BIT;
   if ((f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) && samples <= 1)
      u |= VK_IMAGE_USAGE_STORAGE_BIT;
   if (f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)
      u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   if (f & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
      u |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   return u;
}

static bool
image_info(KgpDevice dev, const KgpTextureDesc *in, KgpTextureDesc *d,
           VkImageCreateInfo *ci)
{
   *d = *in;
   if (!format_ok(d->format) || !d->width || !d->height) {
      ERR("texture: bad format or extent");
      return false;
   }
   if (d->depth == 0) d->depth = 1;
   if (d->layerCount == 0) d->layerCount = 1;
   if (d->mipCount == 0) d->mipCount = 1;
   if (d->sampleCount == 0) d->sampleCount = 1;
   uint32_t big = d->width > d->height ? d->width : d->height, max_mips = 1;
   if (d->depth > big) big = d->depth;
   while (big >>= 1) max_mips++;
   if (d->mipCount > max_mips) {
      ERR("texture: more mip levels than the extent has");
      return false;
   }
   const bool linear = d->flags & KGP_TEXTURE_LINEAR;
   const VkFormat fmt = formats[d->format].vk;
   VkImageUsageFlags usage = format_usage(dev, fmt, linear, d->sampleCount);
   VkImageCreateFlags flags = 0;
   /* The one pair of formats a KgpViewDesc can move between. */
   const VkFormat other =
      fmt == VK_FORMAT_R8G8B8A8_UNORM ? VK_FORMAT_R8G8B8A8_SRGB :
      fmt == VK_FORMAT_R8G8B8A8_SRGB ? VK_FORMAT_R8G8B8A8_UNORM : 0;
   if (other && !linear) {
      usage |= format_usage(dev, other, linear, d->sampleCount);
      flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
              VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
   }
   *ci = (VkImageCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = flags,
      .imageType = d->depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = { d->width, d->height, d->depth },
      .mipLevels = d->mipCount,
      .arrayLayers = d->layerCount,
      .samples = (VkSampleCountFlagBits)d->sampleCount,
      .tiling = linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   return true;
}

KGP_API bool
kgpTextureSizeAlign(KgpDevice dev, const KgpTextureDesc *desc, KgpSizeAlign *out)
{
   KgpTextureDesc d;
   VkImageCreateInfo ci;
   VkImage img;
   if (!image_info(dev, desc, &d, &ci) ||
       vkCreateImage(dev->dev, &ci, NULL, &img) != VK_SUCCESS) {
      ERR("kgpTextureSizeAlign: the driver refuses this texture");
      return false;
   }
   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(dev->dev, img, &reqs);
   vkDestroyImage(dev->dev, img, NULL);
   *out = (KgpSizeAlign) { reqs.size, reqs.alignment };
   return true;
}

static void
to_general(KgpDevice dev, KgpTexture t)
{
   VkCommandBuffer cb = now_begin(dev);
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL,
                        1, &(VkImageMemoryBarrier) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = t->img,
      .subresourceRange = { t->aspect, 0, VK_REMAINING_MIP_LEVELS, 0,
                            VK_REMAINING_ARRAY_LAYERS },
   });
   now_end(dev, cb);
}

KGP_API KgpTexture
kgpCreateTexture(KgpDevice dev, const KgpTextureDesc *desc, void *gpuPtr)
{
   KgpTexture t = calloc(1, sizeof(*t));
   VkImageCreateInfo ci;
   t->dev = dev;
   if (!image_info(dev, desc, &t->d, &ci) ||
       vkCreateImage(dev->dev, &ci, NULL, &t->img) != VK_SUCCESS) {
      ERR("kgpCreateTexture: the driver refuses this texture");
      free(t);
      return NULL;
   }
   t->fmt = ci.format;
   t->usage = ci.usage;
   t->aspect = formats[t->d.format].aspect;

   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(dev->dev, t->img, &reqs);
   uint64_t off;
   struct alloc *a = find(dev, gpuPtr, &off);
   const char *why =
      !a ? "gpuPtr is not a GPU pointer into a kgpMalloc allocation" :
      (uintptr_t)gpuPtr % reqs.alignment ?
         "gpuPtr is not aligned as kgpTextureSizeAlign said" :
      off + reqs.size > a->size ? "the allocation is too small" :
      /* The header's rule, kept so programs behave the same on both. */
      a->cpu && (t->d.sampleCount > 1 ||
                 t->d.format == KGP_FORMAT_D24_UNORM_S8_UINT) ?
         "this texture must lie in KGP_MEMORY_GPU memory" : NULL;
   bool ok = !why;
   /* Vulkan aligns the offset into the memory object, KoreGP the address;
    * they agree only if the driver put the buffer on such an address.
    */
   if (ok && (reqs.memoryTypeBits & (1u << a->mem_type)) &&
       off % reqs.alignment == 0) {
      ok = vkBindImageMemory(dev->dev, t->img, a->mem, off) == VK_SUCCESS;
   } else if (ok) {
      /* The driver will not put an image there: in that kind of memory
       * (the proprietary NVIDIA driver: none that is CPU-mapped), or at
       * that offset.
       * The texture then gets memory of its own and the caller's range
       * goes unused: "a texture is a layout over memory the caller owns"
       * cannot be kept, only imitated.
       */
      uint32_t type = 0;
      while (type < 32 && !(reqs.memoryTypeBits & (1u << type)))
         type++;
      ok = vkAllocateMemory(dev->dev, &(VkMemoryAllocateInfo) {
              .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
              .allocationSize = reqs.size,
              .memoryTypeIndex = type,
           }, NULL, &t->private_mem) == VK_SUCCESS &&
           vkBindImageMemory(dev->dev, t->img, t->private_mem, 0) == VK_SUCCESS;
   }
   if (!ok) {
      ERR("kgpCreateTexture: %s", why ? why : "no memory the driver accepts");
      vkDestroyImage(dev->dev, t->img, NULL);
      if (t->private_mem)
         vkFreeMemory(dev->dev, t->private_mem, NULL);
      free(t);
      return NULL;
   }
   /* ponytail: one submit and wait per texture. Batch into the next
    * user submit if texture creation ever shows up in a profile.
    */
   to_general(dev, t);
   return t;
}

KGP_API void
kgpDestroyTexture(KgpDevice dev, KgpTexture t)
{
   settle(dev);
   for (uint32_t i = 0; i < t->ndesc_views; i++) {
      struct view *v = &dev->views[t->desc_views[i].id - 1];
      vkDestroyImageView(dev->dev, v->view, NULL);
      v->view = VK_NULL_HANDLE;
   }
   for (uint32_t i = 0; i < t->natt_views; i++)
      vkDestroyImageView(dev->dev, t->att_views[i].view, NULL);
   vkDestroyImage(dev->dev, t->img, NULL);
   if (t->private_mem)
      vkFreeMemory(dev->dev, t->private_mem, NULL);
   free(t->desc_views);
   free(t->att_views);
   free(t);
}

static VkImageView
make_view(KgpTexture t, VkFormat fmt, VkImageViewType type, uint32_t mip,
          uint32_t mips, uint32_t layer, uint32_t layers,
          VkImageUsageFlags *usage_out)
{
   KgpDevice dev = t->dev;
   VkImageUsageFlags usage = t->usage &
      format_usage(dev, fmt, t->d.flags & KGP_TEXTURE_LINEAR, t->d.sampleCount);
   if (usage_out)
      *usage_out = usage;
   VkImageView view = VK_NULL_HANDLE;
   vkCreateImageView(dev->dev, &(VkImageViewCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &(VkImageViewUsageCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = usage,
      },
      .image = t->img,
      .viewType = type,
      .format = fmt,
      /* A shader reads depth; stencil has no heap spelling. */
      .subresourceRange = {
         usage_out && (t->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ?
            VK_IMAGE_ASPECT_DEPTH_BIT : t->aspect,
         mip, mips, layer, layers,
      },
   }, NULL, &view);
   return view;
}

KGP_API bool
kgpTextureViewDescriptor(KgpTexture t, const KgpViewDesc *vd, KgpDescriptor256 *out)
{
   KgpDevice dev = t->dev;
   KgpViewDesc v = vd ? *vd : (KgpViewDesc) { 0 };
   if (v.format == KGP_FORMAT_NONE) v.format = t->d.format;
   if (v.mipCount == 0) v.mipCount = t->d.mipCount - v.baseMip;
   if (v.layerCount == 0) v.layerCount = t->d.layerCount - v.baseLayer;
   if (!format_ok(v.format) || v.baseMip >= t->d.mipCount ||
       v.baseLayer >= t->d.layerCount ||
       v.baseMip + v.mipCount > t->d.mipCount ||
       v.baseLayer + v.layerCount > t->d.layerCount) {
      ERR("kgpTextureViewDescriptor: view outside the texture");
      return false;
   }
   uint32_t id = 0;
   for (uint32_t i = 0; i < t->ndesc_views && !id; i++) {
      if (!memcmp(&t->desc_views[i].key, &v, sizeof(v)))
         id = t->desc_views[i].id;
   }
   if (!id) {
      struct view nv;
      nv.view = make_view(t, formats[v.format].vk,
                          t->d.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D :
                          v.layerCount > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY :
                          VK_IMAGE_VIEW_TYPE_2D,
                          v.baseMip, v.mipCount, v.baseLayer, v.layerCount,
                          &nv.usage);
      if (!nv.view) {
         ERR("kgpTextureViewDescriptor: the driver refuses this view");
         return false;
      }
      dev->views = realloc(dev->views, (dev->nviews + 1) * sizeof(nv));
      dev->views[dev->nviews++] = nv;
      id = dev->nviews;
      t->desc_views = realloc(t->desc_views,
                              (t->ndesc_views + 1) * sizeof(*t->desc_views));
      t->desc_views[t->ndesc_views].key = v;
      t->desc_views[t->ndesc_views++].id = id;
   }
   /* The entry is a name for the view, not hardware state: the descriptor
    * the hardware reads is written by heap_sync().
    */
   *out = (KgpDescriptor256) { { MAGIC_TEX, id } };
   return true;
}

static VkImageView
att_view(KgpTexture t, uint32_t mip, uint32_t layer)
{
   for (uint32_t i = 0; i < t->natt_views; i++) {
      if (t->att_views[i].mip == mip && t->att_views[i].layer == layer)
         return t->att_views[i].view;
   }
   VkImageView v = make_view(t, t->fmt, VK_IMAGE_VIEW_TYPE_2D, mip, 1,
                             t->d.depth > 1 ? 0 : layer, 1, NULL);
   t->att_views = realloc(t->att_views,
                          (t->natt_views + 1) * sizeof(*t->att_views));
   t->att_views[t->natt_views].mip = mip;
   t->att_views[t->natt_views].layer = layer;
   t->att_views[t->natt_views++].view = v;
   return v;
}

static uint32_t
mip_dim(uint32_t v, uint32_t mip)
{
   return (v >> mip) ? (v >> mip) : 1;
}

static VkBufferImageCopy
copy_region(KgpTexture t, uint32_t mip, uint32_t layer, uint64_t off,
            size_t row_stride)
{
   return (VkBufferImageCopy) {
      .bufferOffset = off,
      .bufferRowLength = (uint32_t)(row_stride / formats[t->d.format].texel),
      .imageSubresource = {
         t->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                               : t->aspect,
         mip, layer, 1,
      },
      .imageExtent = { mip_dim(t->d.width, mip), mip_dim(t->d.height, mip),
                       mip_dim(t->d.depth, mip) },
   };
}

/* The native frontend writes the tiled layout from the CPU. A Vulkan image's
 * layout is the driver's secret, so this goes through a staging buffer and
 * the GPU, and waits.
 */
KGP_API bool
kgpWriteTexture(KgpTexture t, void *textureCpu, uint32_t mip, uint32_t layer,
                const void *pixels, size_t rowStride)
{
   (void)textureCpu;
   KgpDevice dev = t->dev;
   if (mip >= t->d.mipCount || layer >= t->d.layerCount) {
      ERR("kgpWriteTexture: no such mip level or layer");
      return false;
   }
   const size_t row = (size_t)mip_dim(t->d.width, mip) * formats[t->d.format].texel;
   const size_t rows = (size_t)mip_dim(t->d.height, mip) * mip_dim(t->d.depth, mip);
   char *staging = kgpMalloc(dev, row * rows, 16, KGP_MEMORY_DEFAULT);
   if (!staging)
      return false;
   for (size_t y = 0; y < rows; y++)
      memcpy(staging + y * row, (const char *)pixels + y * rowStride, row);
   uint64_t off;
   struct alloc *a = find(dev, kgpHostToDevicePointer(dev, staging), &off);
   const VkBufferImageCopy region = copy_region(t, mip, layer, off, row);
   settle(dev);
   VkCommandBuffer cb = now_begin(dev);
   vkCmdCopyBufferToImage(cb, a->buf, t->img, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
   now_end(dev, cb);
   kgpFree(dev, staging);
   return true;
}

KGP_API bool
kgpSamplerDescriptor(KgpDevice dev, const KgpSamplerDesc *d, KgpDescriptor256 *out)
{
   if (d->maxAnisotropy > 16 || d->minFilter > KGP_FILTER_LINEAR ||
       d->magFilter > KGP_FILTER_LINEAR || d->mipFilter > KGP_FILTER_LINEAR ||
       d->addressU > KGP_ADDRESS_CLAMP_TO_BORDER ||
       d->addressV > KGP_ADDRESS_CLAMP_TO_BORDER ||
       d->addressW > KGP_ADDRESS_CLAMP_TO_BORDER) {
      ERR("kgpSamplerDescriptor: bad sampler desc");
      return false;
   }
   uint32_t i = 0;
   while (i < dev->nsamplers && memcmp(&dev->sdesc[i], d, sizeof(*d)))
      i++;
   if (i == dev->nsamplers) {
      if (i == MAX_SAMP) {
         ERR("kgpSamplerDescriptor: more than %u distinct samplers", MAX_SAMP);
         return false;
      }
      static const VkSamplerAddressMode modes[] = {
         VK_SAMPLER_ADDRESS_MODE_REPEAT,
         VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
         VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      };
      /* ponytail: the three stock border colours; anything else needs
       * VK_EXT_custom_border_color.
       */
      const float *b = d->borderColor;
      const VkBorderColor border =
         b[3] == 0 ? VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK :
         b[0] == 0 ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK :
                     VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
      if (vkCreateSampler(dev->dev, &(VkSamplerCreateInfo) {
             .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
             .magFilter = (VkFilter)d->magFilter,
             .minFilter = (VkFilter)d->minFilter,
             .mipmapMode = (VkSamplerMipmapMode)d->mipFilter,
             .addressModeU = modes[d->addressU],
             .addressModeV = modes[d->addressV],
             .addressModeW = modes[d->addressW],
             .mipLodBias = d->mipLodBias,
             .anisotropyEnable = d->maxAnisotropy > 1,
             .maxAnisotropy = d->maxAnisotropy > 1 ? d->maxAnisotropy : 1,
             .minLod = d->minLod,
             .maxLod = d->maxLod,
             .borderColor = border,
          }, NULL, &dev->samplers[i]) != VK_SUCCESS) {
         ERR("kgpSamplerDescriptor: the driver refuses this sampler");
         return false;
      }
      dev->sdesc[i] = *d;
      dev->nsamplers++;
   }
   *out = (KgpDescriptor256) { { MAGIC_SAMP, i + 1 } };
   return true;
}

/* Heaps ------------------------------------------------------------------- */

static struct heapset *
heap_set(KgpCommandBuffer cb)
{
   KgpDevice dev = cb->dev;
   for (uint32_t i = 0; i < dev->nsets; i++) {
      if (dev->sets[i].tex == cb->tex && dev->sets[i].samp == cb->samp)
         return &dev->sets[i];
   }
   if (dev->nsets == MAX_SETS) {
      ERR("more than %u distinct pairs of heaps", MAX_SETS);
      return NULL;
   }
   struct heapset *s = &dev->sets[dev->nsets];
   if (vkAllocateDescriptorSets(dev->dev, &(VkDescriptorSetAllocateInfo) {
          .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
          .descriptorPool = dev->dpool,
          .descriptorSetCount = 1,
          .pSetLayouts = &dev->dsl,
       }, &s->set) != VK_SUCCESS) {
      ERR("no descriptor set for the heaps");
      return NULL;
   }
   s->tex = cb->tex;
   s->samp = cb->samp;
   s->tshadow = calloc(MAX_TEX, sizeof(uint32_t));
   s->sshadow = calloc(MAX_SAMP, sizeof(uint32_t));
   dev->nsets++;
   return s;
}

/* The heap usually lies in the driver's write-combined mapping of GPU
 * memory, where an ordinary read costs about a microsecond per entry.
 * Streaming loads read such memory a cache line at a time, so the heap is
 * copied out with them and compared from the copy.
 * ponytail: x86-64 with SSE4.1 only (plain reads elsewhere), and one
 * buffer per thread that is never freed (2 MB at most).
 */
#if defined(__x86_64__)
#include <smmintrin.h>
__attribute__((target("sse4.1")))
static void
stream_copy(void *dst, const void *src, size_t bytes)
{
   for (size_t i = 0; i < bytes; i += 16) {
      _mm_storeu_si128((__m128i *)((char *)dst + i),
                       _mm_stream_load_si128((__m128i *)((char *)src + i)));
   }
}
#endif

static const KgpDescriptor256 *
heap_read(const void *src, uint32_t n)
{
#if defined(__x86_64__)
   static __thread void *buf;
   static __thread size_t cap;
   const size_t bytes = (size_t)n * sizeof(KgpDescriptor256);
   if ((uintptr_t)src % 16 == 0 && __builtin_cpu_supports("sse4.1")) {
      if (bytes > cap) {
         free(buf);
         buf = malloc(bytes);
         cap = buf ? bytes : 0;
      }
      if (buf) {
         stream_copy(buf, src, bytes);
         return buf;
      }
   }
#endif
   return src;
}

/* The other half of the tax: the heap is memory the caller writes freely,
 * and Vulkan wants to be told about every entry. Read all of it at every
 * submit and tell Vulkan what changed.
 */
static bool
heap_sync(KgpDevice dev, struct heapset *s, uint32_t ntex, uint32_t nsamp)
{
   uint64_t off;
   struct alloc *a;
   if (s->tex) {
      a = find(dev, (void *)(uintptr_t)s->tex, &off);
      if (!a || !a->cpu) {
         ERR("the texture heap must lie in CPU-mapped kgpMalloc memory");
         return false;
      }
      const KgpDescriptor256 *e = heap_read((char *)a->cpu + off, ntex);
      for (uint32_t i = 0; i < ntex; i++) {
         const uint32_t id = e[i].bits[0] == MAGIC_TEX ? e[i].bits[1] : 0;
         if (id == s->tshadow[i])
            continue;
         s->tshadow[i] = id;
         if (id == 0 || id > dev->nviews || !dev->views[id - 1].view)
            continue;
         const struct view *v = &dev->views[id - 1];
         const VkDescriptorImageInfo info = {
            .imageView = v->view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         };
         VkWriteDescriptorSet w[2];
         uint32_t n = 0;
         if (v->usage & VK_IMAGE_USAGE_SAMPLED_BIT) {
            w[n++] = (VkWriteDescriptorSet) {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = s->set, .dstBinding = 0, .dstArrayElement = i,
               .descriptorCount = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               .pImageInfo = &info,
            };
         }
         if (v->usage & VK_IMAGE_USAGE_STORAGE_BIT) {
            w[n++] = (VkWriteDescriptorSet) {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = s->set, .dstBinding = 2, .dstArrayElement = i,
               .descriptorCount = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .pImageInfo = &info,
            };
         }
         vkUpdateDescriptorSets(dev->dev, n, w, 0, NULL);
      }
   }
   if (s->samp) {
      a = find(dev, (void *)(uintptr_t)s->samp, &off);
      if (!a || !a->cpu) {
         ERR("the sampler heap must lie in CPU-mapped kgpMalloc memory");
         return false;
      }
      const KgpDescriptor256 *e = heap_read((char *)a->cpu + off, nsamp);
      for (uint32_t i = 0; i < nsamp; i++) {
         const uint32_t id = e[i].bits[0] == MAGIC_SAMP ? e[i].bits[1] : 0;
         if (id == s->sshadow[i])
            continue;
         s->sshadow[i] = id;
         if (id == 0 || id > dev->nsamplers)
            continue;
         vkUpdateDescriptorSets(dev->dev, 1, &(VkWriteDescriptorSet) {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = s->set, .dstBinding = 1, .dstArrayElement = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
            .pImageInfo = &(VkDescriptorImageInfo) {
               .sampler = dev->samplers[id - 1],
            },
         }, 0, NULL);
      }
   }
   return true;
}

KGP_API void
kgpSetActiveTextureHeapPtr(KgpCommandBuffer cb, void *heapGpu, uint32_t count)
{
   LIVE(cb);
   if (count > MAX_TEX) {
      ERR("kgpSetActiveTextureHeapPtr: this layer takes at most %u entries", MAX_TEX);
      cb->failed = true;
      return;
   }
   cb->tex = cb->dev->tex = (uintptr_t)heapGpu;
   cb->ntex = cb->dev->ntex = count;
   cb->set = NULL;
}

KGP_API void
kgpSetActiveSamplerHeapPtr(KgpCommandBuffer cb, void *heapGpu, uint32_t count)
{
   LIVE(cb);
   if (count > MAX_SAMP) {
      ERR("kgpSetActiveSamplerHeapPtr: at most %u entries", MAX_SAMP);
      cb->failed = true;
      return;
   }
   cb->samp = cb->dev->samp = (uintptr_t)heapGpu;
   cb->nsamp = cb->dev->nsamp = count;
   cb->set = NULL;
}

/* Pipelines --------------------------------------------------------------- */

struct spv_info {
   uint32_t ids[64], sizes[64];
   uint32_t n;
   uint32_t model;     /* the entry point's execution model */
};

/* Finds the module's specialization constants and their sizes, and moves
 * storage-image arrays from binding 0 to binding 2: KoreGP has one heap for
 * both uses of a texture, a Vulkan binding has one descriptor type.
 */
static bool
spv_scan(uint32_t *w, size_t nwords, struct spv_info *info)
{
   enum { STORAGE = 1 };
   info->n = 0;
   info->model = UINT32_MAX;
   if (nwords < 5 || w[0] != 0x07230203)
      return false;
   const uint32_t bound = w[3];
   struct idinfo { uint8_t width, flags; uint32_t spec, binding_word; } *ids =
      calloc(bound, sizeof(*ids));
   bool ok = true;
   /* One pass: SPIR-V orders decorations, then types, then variables. */
   {
      for (size_t i = 5; i < nwords;) {
         const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
         if (len == 0 || i + len > nwords) {
            ok = false;
            break;
         }
         const uint32_t *o = &w[i + 1];
#define ID(x) ((x) < bound ? &ids[x] : &ids[0])
         {
            switch (op) {
            case 15: /* OpEntryPoint */
               info->model = o[0];
               break;
            case 71: /* OpDecorate */
               if (len >= 4 && o[1] == 1 /* SpecId */)
                  ID(o[0])->spec = o[2] + 1;
               if (len >= 4 && o[1] == 33 /* Binding */)
                  ID(o[0])->binding_word = (uint32_t)(i + 3);
               break;
            case 20: ID(o[0])->width = 4; break;            /* OpTypeBool */
            case 21: case 22:                                /* Int, Float */
               ID(o[0])->width = (uint8_t)(o[1] / 8);
               break;
            case 25: /* OpTypeImage: Sampled == 2 is a storage image */
               if (len >= 9 && o[6] == 2)
                  ID(o[0])->flags = STORAGE;
               break;
            case 28: case 29: /* OpTypeArray, OpTypeRuntimeArray */
               ID(o[0])->flags = ID(o[1])->flags;
               break;
            case 32: /* OpTypePointer */
               ID(o[0])->flags = ID(o[2])->flags;
               break;
            case 59: /* OpVariable */
               ID(o[1])->flags = ID(o[0])->flags;
               break;
            case 48: case 49: case 50: /* OpSpecConstant{True,False,} */
               ID(o[1])->width = ID(o[0])->width;
               break;
            }
         }
         i += len;
      }
   }
   for (uint32_t id = 0; id < bound && ok; id++) {
      if ((ids[id].flags & STORAGE) && ids[id].binding_word &&
          w[ids[id].binding_word] == 0)
         w[ids[id].binding_word] = 2;
      if (ids[id].spec && info->n < 64) {
         info->ids[info->n] = ids[id].spec - 1;
         info->sizes[info->n++] = ids[id].width;
      }
   }
#undef ID
   free(ids);
   return ok;
}

struct stage {
   VkShaderModule module;
   VkSpecializationMapEntry entries[64];
   VkSpecializationInfo spec;
};

static bool
make_stage(KgpDevice dev, KgpByteSpan spirv, VkShaderStageFlagBits bit,
           const KgpSpecialization *c, bool *used, struct stage *s)
{
   const uint32_t model =
      bit == VK_SHADER_STAGE_VERTEX_BIT ? 0 :
      bit == VK_SHADER_STAGE_FRAGMENT_BIT ? 4 :
      bit == VK_SHADER_STAGE_COMPUTE_BIT ? 5 :
      bit == VK_SHADER_STAGE_TASK_BIT_EXT ? 5364 : 5365;
   if (c && c->count && !c->constants) {
      ERR("specialization: a count without constants");
      return false;
   }
   const size_t nwords = spirv.size / 4;
   uint32_t *w = malloc(spirv.size + 4);
   memcpy(w, spirv.data, nwords * 4);
   struct spv_info info;
   bool ok = spirv.data && spv_scan(w, nwords, &info) && info.model == model;
   if (!ok) {
      ERR("not SPIR-V for this stage");
      free(w);
      return false;
   }
   ok = vkCreateShaderModule(dev->dev, &(VkShaderModuleCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = nwords * 4,
         .pCode = w,
      }, NULL, &s->module) == VK_SUCCESS;
   free(w);
   if (!ok) {
      ERR("the driver refuses this SPIR-V");
      return false;
   }
   uint32_t n = 0;
   for (uint32_t i = 0; c && i < c->count; i++) {
      for (uint32_t j = 0; j < info.n; j++) {
         if (info.ids[j] != c->constants[i].id)
            continue;
         /* Little-endian: the low bytes of `value` are the constant. */
         s->entries[n++] = (VkSpecializationMapEntry) {
            .constantID = c->constants[i].id,
            .offset = (uint32_t)((const char *)&c->constants[i].value -
                                 (const char *)c->constants),
            .size = info.sizes[j],
         };
         used[i] = true;
      }
   }
   s->spec = (VkSpecializationInfo) {
      .mapEntryCount = n,
      .pMapEntries = s->entries,
      .dataSize = c ? c->count * sizeof(*c->constants) : 0,
      .pData = c ? c->constants : NULL,
   };
   return true;
}

static bool
spec_all_used(const KgpSpecialization *c, const bool *used)
{
   for (uint32_t i = 0; c && i < c->count; i++) {
      if (!used[i]) {
         ERR("specialization constant %u is declared by no shader",
             c->constants[i].id);
         return false;
      }
   }
   return true;
}

KGP_API KgpPipeline
kgpCreateComputePipeline(KgpDevice dev, KgpByteSpan spirv,
                         const KgpSpecialization *c)
{
   struct stage s;
   bool *used = calloc(c ? c->count + 1 : 1, 1);
   KgpPipeline p = calloc(1, sizeof(*p));
   p->bp = VK_PIPELINE_BIND_POINT_COMPUTE;
   bool ok = make_stage(dev, spirv, VK_SHADER_STAGE_COMPUTE_BIT, c, used, &s);
   if (ok) {
      ok = spec_all_used(c, used) &&
         vkCreateComputePipelines(dev->dev, VK_NULL_HANDLE, 1,
            &(VkComputePipelineCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
               .stage = {
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = s.module,
                  .pName = "main",
                  .pSpecializationInfo = &s.spec,
               },
               .layout = dev->layout,
            }, NULL, &p->p) == VK_SUCCESS;
      vkDestroyShaderModule(dev->dev, s.module, NULL);
   }
   free(used);
   if (!ok) {
      ERR("kgpCreateComputePipeline failed");
      free(p);
      return NULL;
   }
   return p;
}

static bool
write_ok(uint32_t w)
{
   return w <= KGP_COLOR_WRITE_NONE;   /* NONE alone, or channel bits */
}

static KgpPipeline
raster_pipeline(KgpDevice dev, const KgpByteSpan *spirv,
                const VkShaderStageFlagBits *bits, uint32_t nstages,
                const KgpRasterDesc *r, const KgpSpecialization *c)
{
   if (!dev->eds3) {
      ERR("raster needs VK_EXT_extended_dynamic_state3 in this layer");
      return NULL;
   }
   if (!r || r->colorTargetCount < 1 ||
       r->colorTargetCount > KGP_MAX_COLOR_TARGETS) {
      ERR("a raster desc with 1 to %d colour targets is needed",
          KGP_MAX_COLOR_TARGETS);
      return NULL;
   }
   for (uint32_t i = 0; i < r->colorTargetCount; i++) {
      if (!write_ok(r->colorWrite[i]) || !format_ok(r->colorFormats[i]) ||
          formats[r->colorFormats[i]].aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
         ERR("bad colour format or write mask for target %u", i);
         return NULL;
      }
   }
   if (r->depthFormat != KGP_FORMAT_NONE &&
       (!format_ok(r->depthFormat) ||
        !(formats[r->depthFormat].aspect & VK_IMAGE_ASPECT_DEPTH_BIT))) {
      ERR("depthFormat is not a depth format");
      return NULL;
   }
   struct stage *s = calloc(nstages, sizeof(*s));
   VkPipelineShaderStageCreateInfo stages[3];
   bool *used = calloc(c ? c->count + 1 : 1, 1);
   uint32_t made = 0;
   bool ok = true;
   for (; made < nstages && ok; made++) {
      ok = make_stage(dev, spirv[made], bits[made], c, used, &s[made]);
      if (!ok)
         break;
      stages[made] = (VkPipelineShaderStageCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = bits[made],
         .module = s[made].module,
         .pName = "main",
         .pSpecializationInfo = &s[made].spec,
      };
   }
   ok = ok && spec_all_used(c, used);

   KgpPipeline p = calloc(1, sizeof(*p));
   p->bp = VK_PIPELINE_BIND_POINT_GRAPHICS;
   p->mesh = bits[nstages - 2] == VK_SHADER_STAGE_MESH_BIT_EXT;
   p->ncolor = r->colorTargetCount;
   VkFormat color[KGP_MAX_COLOR_TARGETS];
   VkPipelineColorBlendAttachmentState blend[KGP_MAX_COLOR_TARGETS] = { 0 };
   for (uint32_t i = 0; i < p->ncolor && ok; i++) {
      ok = format_ok(r->colorFormats[i]);
      if (ok)
         color[i] = formats[r->colorFormats[i]].vk;
      p->write[i] = r->colorWrite[i] ? r->colorWrite[i] & 0xf : 0xf;
      p->color[i] = r->colorFormats[i];
   }
   p->depth = r->depthFormat;
   const bool has_depth = r->depthFormat != KGP_FORMAT_NONE;
   ok = ok && (!has_depth || format_ok(r->depthFormat));
   if (ok) {
      static const VkDynamicState dyn[] = {
         VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
         VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
         VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
         VK_DYNAMIC_STATE_STENCIL_OP, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
         VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
         VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE, VK_DYNAMIC_STATE_DEPTH_BIAS,
         VK_DYNAMIC_STATE_BLEND_CONSTANTS,
         VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
         VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
         VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
      };
      const VkFormat depth = has_depth ? formats[r->depthFormat].vk : 0;
      const bool stencil = has_depth &&
         (formats[r->depthFormat].aspect & VK_IMAGE_ASPECT_STENCIL_BIT);
      ok = vkCreateGraphicsPipelines(dev->dev, VK_NULL_HANDLE, 1,
         &(VkGraphicsPipelineCreateInfo) {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &(VkPipelineRenderingCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
               .colorAttachmentCount = p->ncolor,
               .pColorAttachmentFormats = color,
               .depthAttachmentFormat = depth,
               .stencilAttachmentFormat = stencil ? depth : 0,
            },
            .stageCount = nstages,
            .pStages = stages,
            .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            },
            .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = r->topology == KGP_TOPOLOGY_TRIANGLE_STRIP ?
                  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP :
                  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            },
            .pViewportState = &(VkPipelineViewportStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1,
               .scissorCount = 1,
            },
            .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .polygonMode = VK_POLYGON_MODE_FILL,
               /* Counter-clockwise is the front face. */
               .cullMode = r->cull == KGP_CULL_CW ? VK_CULL_MODE_BACK_BIT :
                           r->cull == KGP_CULL_CCW ? VK_CULL_MODE_FRONT_BIT :
                           VK_CULL_MODE_NONE,
               .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
               .lineWidth = 1.0f,
            },
            .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = (VkSampleCountFlagBits)
                  (r->sampleCount ? r->sampleCount : 1),
               .alphaToCoverageEnable = r->alphaToCoverage,
            },
            .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            },
            .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = p->ncolor,
               .pAttachments = blend,
            },
            .pDynamicState = &(VkPipelineDynamicStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
               .dynamicStateCount = sizeof(dyn) / sizeof(dyn[0]),
               .pDynamicStates = dyn,
            },
            .layout = dev->layout,
         }, NULL, &p->p) == VK_SUCCESS;
   }
   for (uint32_t i = 0; i < nstages; i++) {
      if (s[i].module)
         vkDestroyShaderModule(dev->dev, s[i].module, NULL);
   }
   free(s);
   free(used);
   if (!ok) {
      ERR("raster pipeline creation failed");
      free(p);
      return NULL;
   }
   return p;
}

KGP_API KgpPipeline
kgpCreateGraphicsPipeline(KgpDevice dev, KgpByteSpan vs, KgpByteSpan ps,
                          const KgpRasterDesc *r, const KgpSpecialization *c)
{
   return raster_pipeline(dev, (KgpByteSpan[]) { vs, ps },
      (VkShaderStageFlagBits[]) { VK_SHADER_STAGE_VERTEX_BIT,
                                  VK_SHADER_STAGE_FRAGMENT_BIT }, 2, r, c);
}

KGP_API KgpPipeline
kgpCreateMeshPipeline(KgpDevice dev, KgpByteSpan ts, KgpByteSpan ms,
                      KgpByteSpan ps, const KgpRasterDesc *r,
                      const KgpSpecialization *c)
{
   if (!dev->mesh) {
      ERR("kgpCreateMeshPipeline: the driver has no VK_EXT_mesh_shader");
      return NULL;
   }
   const KgpByteSpan spirv[] = { ts, ms, ps };
   const VkShaderStageFlagBits bits[] = {
      VK_SHADER_STAGE_TASK_BIT_EXT, VK_SHADER_STAGE_MESH_BIT_EXT,
      VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const unsigned skip = ts.size ? 0 : 1;
   return raster_pipeline(dev, spirv + skip, bits + skip, 3 - skip, r, c);
}

KGP_API void
kgpDestroyPipeline(KgpDevice dev, KgpPipeline p)
{
   settle(dev);
   vkDestroyPipeline(dev->dev, p->p, NULL);
   free(p);
}

KGP_API KgpDepthStencilState
kgpCreateDepthStencilState(KgpDevice dev, const KgpDepthStencilDesc *d)
{
   (void)dev;
   if (d->depthCompare > KGP_COMPARE_ALWAYS ||
       d->stencilFront.compare > KGP_COMPARE_ALWAYS ||
       d->stencilBack.compare > KGP_COMPARE_ALWAYS ||
       d->stencilFront.fail > KGP_STENCIL_DECR_WRAP ||
       d->stencilFront.depthFail > KGP_STENCIL_DECR_WRAP ||
       d->stencilFront.pass > KGP_STENCIL_DECR_WRAP ||
       d->stencilBack.fail > KGP_STENCIL_DECR_WRAP ||
       d->stencilBack.depthFail > KGP_STENCIL_DECR_WRAP ||
       d->stencilBack.pass > KGP_STENCIL_DECR_WRAP) {
      ERR("kgpCreateDepthStencilState: bad desc");
      return NULL;
   }
   KgpDepthStencilState s = malloc(sizeof(*s));
   s->d = *d;
   return s;
}

KGP_API void
kgpDestroyDepthStencilState(KgpDevice dev, KgpDepthStencilState s)
{
   (void)dev;
   free(s);
}

KGP_API KgpBlendState
kgpCreateBlendState(KgpDevice dev, const KgpBlendDesc *d)
{
   (void)dev;
   if (d->srcColor > KGP_BLEND_INV_CONSTANT_ALPHA ||
       d->dstColor > KGP_BLEND_INV_CONSTANT_ALPHA ||
       d->srcAlpha > KGP_BLEND_INV_CONSTANT_ALPHA ||
       d->dstAlpha > KGP_BLEND_INV_CONSTANT_ALPHA ||
       d->colorOp > KGP_BLEND_OP_MAX || d->alphaOp > KGP_BLEND_OP_MAX ||
       !write_ok(d->colorWrite)) {
      ERR("kgpCreateBlendState: bad desc");
      return NULL;
   }
   KgpBlendState s = malloc(sizeof(*s));
   s->d = *d;
   return s;
}

KGP_API void
kgpDestroyBlendState(KgpDevice dev, KgpBlendState s)
{
   (void)dev;
   free(s);
}

/* Commands ---------------------------------------------------------------- */

KGP_API KgpCommandBuffer
kgpStartCommandRecording(KgpQueue queue)
{
   KgpDevice dev = (KgpDevice)queue;
   /* Recycle what has finished. */
   {
      /* A zero-timeout wait, not vkGetSemaphoreCounterValue: Mesa's DRM
       * shim answers the wait and not the query, and without recycling
       * every command buffer pays page faults on fresh memory.
       */
      for (KgpCommandBuffer *pp = &dev->pending; *pp;) {
         KgpCommandBuffer c = *pp;
         if (vkWaitSemaphores(dev->dev, &(VkSemaphoreWaitInfo) {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                .semaphoreCount = 1,
                .pSemaphores = &dev->done,
                .pValues = &c->seq,
             }, 0) == VK_SUCCESS) {
            *pp = c->next;
            c->next = dev->free_cbs;
            dev->free_cbs = c;
         } else {
            pp = &c->next;
         }
      }
   }
   KgpCommandBuffer cb = dev->free_cbs;
   VkCommandBuffer vk;
   if (cb) {
      dev->free_cbs = cb->next;
      vk = cb->cb;
      vkResetCommandBuffer(vk, 0);
   } else {
      cb = malloc(sizeof(*cb));
      if (vkAllocateCommandBuffers(dev->dev, &(VkCommandBufferAllocateInfo) {
             .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
             .commandPool = dev->pool,
             .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
             .commandBufferCount = 1,
          }, &vk) != VK_SUCCESS) {
         free(cb);
         return NULL;
      }
   }
   *cb = (struct KgpCommandBuffer_T) {
      .dev = dev, .cb = vk,
      .tex = dev->tex, .samp = dev->samp,
      .ntex = dev->ntex, .nsamp = dev->nsamp,
      .set_dirty = { true, true }, .dyn_dirty = true,
   };
   vkBeginCommandBuffer(vk, &(VkCommandBufferBeginInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   });
   return cb;
}

KGP_API void
kgpSetPipeline(KgpCommandBuffer cb, KgpPipeline p)
{
   LIVE(cb);
   cb->pipe = p;
   cb->dyn_dirty = true;
   vkCmdBindPipeline(cb->cb, p->bp, p->p);
}

KGP_API void
kgpSetDepthStencilState(KgpCommandBuffer cb, KgpDepthStencilState s)
{
   cb->ds = s;
   cb->dyn_dirty = true;
}

KGP_API void
kgpSetBlendState(KgpCommandBuffer cb, KgpBlendState s)
{
   cb->blend = s;
   cb->dyn_dirty = true;
}

static void
flush_heaps(KgpCommandBuffer cb, VkPipelineBindPoint bp)
{
   if (!cb->tex && !cb->samp)
      return;
   if (!cb->set) {
      cb->set = heap_set(cb);
      if (!cb->set) {
         cb->failed = true;
         return;
      }
      cb->set_dirty[0] = cb->set_dirty[1] = true;
   }
   uint32_t i = 0;
   while (i < cb->nused && cb->used[i].set != cb->set)
      i++;
   if (i == cb->nused) {
      cb->nused++;
      cb->used[i].set = cb->set;
      cb->used[i].ntex = cb->used[i].nsamp = 0;
   }
   if (cb->ntex > cb->used[i].ntex) cb->used[i].ntex = cb->ntex;
   if (cb->nsamp > cb->used[i].nsamp) cb->used[i].nsamp = cb->nsamp;
   if (cb->set_dirty[bp]) {
      vkCmdBindDescriptorSets(cb->cb, bp, cb->dev->layout, 0, 1,
                              &cb->set->set, 0, NULL);
      cb->set_dirty[bp] = false;
   }
}

static VkStencilOpState
stencil_face(const KgpStencilFace *f)
{
   return (VkStencilOpState) {
      .failOp = (VkStencilOp)f->fail,
      .passOp = (VkStencilOp)f->pass,
      .depthFailOp = (VkStencilOp)f->depthFail,
      .compareOp = (VkCompareOp)f->compare,
   };
}

/* KgpDepthStencilState and KgpBlendState are set between draws, so in
 * Vulkan they are dynamic state, all of it re-sent when any of it changes.
 */
static void
flush_draw(KgpCommandBuffer cb)
{
   flush_heaps(cb, VK_PIPELINE_BIND_POINT_GRAPHICS);
   if (!cb->dyn_dirty || !cb->pipe)
      return;
   cb->dyn_dirty = false;
   VkCommandBuffer c = cb->cb;
   static const KgpDepthStencilDesc no_ds;
   const KgpDepthStencilDesc *d = cb->ds ? &cb->ds->d : &no_ds;
   vkCmdSetDepthTestEnable(c, d->depthTest);
   vkCmdSetDepthWriteEnable(c, d->depthWrite);
   vkCmdSetDepthCompareOp(c, (VkCompareOp)d->depthCompare);
   vkCmdSetStencilTestEnable(c, d->stencilTest);
   const VkStencilOpState f = stencil_face(&d->stencilFront);
   const VkStencilOpState b = stencil_face(&d->stencilBack);
   vkCmdSetStencilOp(c, VK_STENCIL_FACE_FRONT_BIT, f.failOp, f.passOp,
                     f.depthFailOp, f.compareOp);
   vkCmdSetStencilOp(c, VK_STENCIL_FACE_BACK_BIT, b.failOp, b.passOp,
                     b.depthFailOp, b.compareOp);
   vkCmdSetStencilCompareMask(c, VK_STENCIL_FACE_FRONT_AND_BACK, d->stencilReadMask);
   vkCmdSetStencilWriteMask(c, VK_STENCIL_FACE_FRONT_AND_BACK, d->stencilWriteMask);
   vkCmdSetStencilReference(c, VK_STENCIL_FACE_FRONT_AND_BACK, d->stencilReference);
   vkCmdSetDepthBiasEnable(c, d->depthBias != 0 || d->depthBiasSlope != 0);
   vkCmdSetDepthBias(c, d->depthBias, d->depthBiasClamp, d->depthBiasSlope);

   static const KgpBlendDesc no_blend = {
      .srcColor = KGP_BLEND_ONE, .srcAlpha = KGP_BLEND_ONE,
   };
   const KgpBlendDesc *bl = cb->blend ? &cb->blend->d : &no_blend;
   static const VkBlendFactor factors[] = {
      VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE,
      VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
      VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
      VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
      VK_BLEND_FACTOR_CONSTANT_COLOR, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
      VK_BLEND_FACTOR_CONSTANT_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
   };
   const bool enable =
      bl->srcColor != KGP_BLEND_ONE || bl->dstColor != KGP_BLEND_ZERO ||
      bl->srcAlpha != KGP_BLEND_ONE || bl->dstAlpha != KGP_BLEND_ZERO ||
      bl->colorOp != KGP_BLEND_OP_ADD || bl->alphaOp != KGP_BLEND_OP_ADD;
   VkBool32 enables[KGP_MAX_COLOR_TARGETS];
   VkColorBlendEquationEXT eqs[KGP_MAX_COLOR_TARGETS];
   VkColorComponentFlags masks[KGP_MAX_COLOR_TARGETS];
   const uint32_t n = cb->pipe->ncolor;
   for (uint32_t i = 0; i < n; i++) {
      enables[i] = enable;
      /* VkBlendOp's first five values are KGP_BLEND_OP's. */
      eqs[i] = (VkColorBlendEquationEXT) {
         factors[bl->srcColor], factors[bl->dstColor], (VkBlendOp)bl->colorOp,
         factors[bl->srcAlpha], factors[bl->dstAlpha], (VkBlendOp)bl->alphaOp,
      };
      masks[i] = (bl->colorWrite ? bl->colorWrite & 0xf : 0xf) & cb->pipe->write[i];
   }
   vkCmdSetBlendConstants(c, bl->constant);
   cb->dev->SetColorBlendEnable(c, 0, n, enables);
   cb->dev->SetColorBlendEquation(c, 0, n, eqs);
   cb->dev->SetColorWriteMask(c, 0, n, masks);
}

static bool
dispatch_ok(KgpCommandBuffer cb)
{
   if (cb->failed)
      return false;
   if (!cb->pipe || cb->pipe->bp != VK_PIPELINE_BIND_POINT_COMPUTE || cb->in_pass) {
      ERR("dispatch: needs a compute pipeline, outside a render pass");
      cb->failed = true;
      return false;
   }
   return true;
}

KGP_API void
kgpDispatch(KgpCommandBuffer cb, void *dataGpu, KgpUvec3 g)
{
   if (!dispatch_ok(cb))
      return;
   flush_heaps(cb, VK_PIPELINE_BIND_POINT_COMPUTE);
   vkCmdPushConstants(cb->cb, cb->dev->layout, cb->dev->push_stages, 0, 8, &dataGpu);
   vkCmdDispatch(cb->cb, g.x, g.y, g.z);
}

KGP_API void
kgpDispatchIndirect(KgpCommandBuffer cb, void *dataGpu, void *groupsGpu)
{
   uint64_t off;
   if (!dispatch_ok(cb))
      return;
   struct alloc *a = find_cb(cb, groupsGpu, &off, "kgpDispatchIndirect");
   if (!a)
      return;
   flush_heaps(cb, VK_PIPELINE_BIND_POINT_COMPUTE);
   vkCmdPushConstants(cb->cb, cb->dev->layout, cb->dev->push_stages, 0, 8, &dataGpu);
   vkCmdDispatchIndirect(cb->cb, a->buf, off);
}

static VkPipelineStageFlags
stages(KgpDevice dev, uint32_t s, uint32_t hazards)
{
   VkPipelineStageFlags f = 0;
   if (s & KGP_STAGE_TRANSFER) f |= VK_PIPELINE_STAGE_TRANSFER_BIT;
   if (s & KGP_STAGE_COMPUTE) f |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
   if (s & KGP_STAGE_VERTEX_SHADER) {
      f |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
      if (dev->mesh)
         f |= VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT |
              VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT;
   }
   if (s & KGP_STAGE_PIXEL_SHADER) f |= VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
   if (s & KGP_STAGE_RASTER_COLOR_OUT)
      f |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
   if (s & KGP_STAGE_RASTER_DEPTH_OUT)
      f |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
   if (hazards & KGP_HAZARD_DRAW_ARGUMENTS)
      f |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
   return f;
}

/* The one call that is simpler here than in Vulkan proper: no resource
 * list, so one global memory barrier.
 */
KGP_API void
kgpBarrier(KgpCommandBuffer cb, KGP_STAGE src, KGP_STAGE dst, KGP_HAZARD hazards)
{
   LIVE(cb);
   const VkPipelineStageFlags s = stages(cb->dev, src, 0);
   const VkPipelineStageFlags d = stages(cb->dev, dst, hazards);
   if (!s || !d)
      return;
   vkCmdPipelineBarrier(cb->cb, s, d, 0, 1, &(VkMemoryBarrier) {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
   }, 0, NULL, 0, NULL);
}

KGP_API void
kgpSignalAfter(KgpCommandBuffer cb, KGP_STAGE src, void *valueGpu,
               uint64_t value, KGP_SIGNAL op)
{
   (void)src; (void)valueGpu; (void)value; (void)op;
   ERR("kgpSignalAfter: Vulkan has no GPU-side signal into memory");
   cb->failed = true;
}

KGP_API void
kgpWaitBefore(KgpCommandBuffer cb, KGP_STAGE dst, void *valueGpu,
              uint64_t value, KGP_WAIT op, KGP_HAZARD hazards)
{
   (void)dst; (void)valueGpu; (void)value; (void)op; (void)hazards;
   ERR("kgpWaitBefore: Vulkan has no GPU-side wait on memory");
   cb->failed = true;
}

KGP_API void
kgpBeginRenderPass(KgpCommandBuffer cb, const KgpRenderPassDesc *rp)
{
   LIVE(cb);
   if (cb->in_pass || rp->colorTargetCount < 1 ||
       rp->colorTargetCount > KGP_MAX_COLOR_TARGETS)
      FAIL(cb, "kgpBeginRenderPass: a pass is open, or bad target count");
   cb->in_pass = true;
   cb->pass_ncolor = rp->colorTargetCount;
   cb->pass_depth = rp->depthTarget.texture ?
      rp->depthTarget.texture->d.format : KGP_FORMAT_NONE;
   VkRenderingAttachmentInfo color[KGP_MAX_COLOR_TARGETS], depth;
   uint32_t w = 0, h = 0;
   for (uint32_t i = 0; i < rp->colorTargetCount; i++) {
      const KgpColorTarget *t = &rp->colorTargets[i];
      cb->pass_color[i] = t->texture->d.format;
      color[i] = (VkRenderingAttachmentInfo) {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = att_view(t->texture, t->mip, t->layer),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = t->load == KGP_LOAD_CLEAR ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                             : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      memcpy(color[i].clearValue.color.float32, t->clearColor, 16);
      w = mip_dim(t->texture->d.width, t->mip);
      h = mip_dim(t->texture->d.height, t->mip);
   }
   const KgpDepthTarget *dt = &rp->depthTarget;
   if (dt->texture) {
      depth = (VkRenderingAttachmentInfo) {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = att_view(dt->texture, dt->mip, dt->layer),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = dt->load == KGP_LOAD_CLEAR ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                              : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue.depthStencil = { dt->clearDepth, dt->clearStencil },
      };
   }
   vkCmdBeginRendering(cb->cb, &(VkRenderingInfo) {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { w, h } },
      .layerCount = 1,
      .colorAttachmentCount = rp->colorTargetCount,
      .pColorAttachments = color,
      .pDepthAttachment = dt->texture ? &depth : NULL,
      .pStencilAttachment =
         dt->texture && (dt->texture->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) ?
         &depth : NULL,
   });
   vkCmdSetViewport(cb->cb, 0, 1, &(VkViewport) { 0, 0, (float)w, (float)h, 0, 1 });
   vkCmdSetScissor(cb->cb, 0, 1, &(VkRect2D) { { 0, 0 }, { w, h } });
}

KGP_API void
kgpEndRenderPass(KgpCommandBuffer cb)
{
   LIVE(cb);
   if (!cb->in_pass)
      FAIL(cb, "kgpEndRenderPass: no render pass is open");
   cb->in_pass = false;
   vkCmdEndRendering(cb->cb);
}

static bool
draw_setup(KgpCommandBuffer cb, void *vs, void *ps, void *indices, const char *what)
{
   if (cb->failed)
      return false;
   KgpPipeline p = cb->pipe;
   const KgpDepthStencilDesc *ds = cb->ds ? &cb->ds->d : NULL;
   const char *why =
      !cb->in_pass ? "no render pass is open" :
      !p || p->bp != VK_PIPELINE_BIND_POINT_GRAPHICS ? "no graphics pipeline is set" :
      p->mesh != !indices ? "the pipeline is for the other kind of draw" :
      p->ncolor != cb->pass_ncolor || p->depth != cb->pass_depth ||
      memcmp(p->color, cb->pass_color, p->ncolor * sizeof(p->color[0])) ?
         "the pipeline was made for other targets than the render pass has" :
      ds && (ds->depthTest || ds->depthWrite) && cb->pass_depth == KGP_FORMAT_NONE ?
         "depth state without a depth target" :
      ds && ds->stencilTest && cb->pass_depth != KGP_FORMAT_D24_UNORM_S8_UINT ?
         "stencil state without a stencil target" : NULL;
   if (why) {
      ERR("%s: %s", what, why);
      cb->failed = true;
      return false;
   }
   if (indices) {
      uint64_t off;
      struct alloc *a = find_cb(cb, indices, &off, what);
      if (!a)
         return false;
      vkCmdBindIndexBuffer(cb->cb, a->buf, off, VK_INDEX_TYPE_UINT32);
   }
   flush_draw(cb);
   const void *roots[2] = { vs, ps };
   vkCmdPushConstants(cb->cb, cb->dev->layout, cb->dev->push_stages, 0, 16, roots);
   return true;
}

KGP_API void
kgpDrawIndexedInstanced(KgpCommandBuffer cb, void *vsData, void *psData,
                        void *indicesGpu, uint32_t indexCount,
                        uint32_t instanceCount)
{
   if (draw_setup(cb, vsData, psData, indicesGpu, "kgpDrawIndexedInstanced"))
      vkCmdDrawIndexed(cb->cb, indexCount, instanceCount, 0, 0, 0);
}

KGP_API void
kgpDrawIndexedInstancedIndirect(KgpCommandBuffer cb, void *vsData, void *psData,
                                void *indicesGpu, void *argsGpu)
{
   uint64_t off;
   LIVE(cb);
   struct alloc *a = find_cb(cb, argsGpu, &off, "kgpDrawIndexedInstancedIndirect");
   if (a && draw_setup(cb, vsData, psData, indicesGpu,
                       "kgpDrawIndexedInstancedIndirect"))
      vkCmdDrawIndexedIndirect(cb->cb, a->buf, off, 1, sizeof(KgpDrawIndexedArgs));
}

KGP_API void
kgpDrawIndexedInstancedIndirectMulti(KgpCommandBuffer cb, void *vsData,
                                     uint32_t vsStride, void *psData,
                                     uint32_t psStride, void *indicesGpu,
                                     void *argsGpu, void *countGpu,
                                     uint32_t maxDrawCount)
{
   static const char *what = "kgpDrawIndexedInstancedIndirectMulti";
   LIVE(cb);
   if (vsStride || psStride) {
      ERR("%s: Vulkan has one set of push constants for all the draws of a "
          "multi-draw; per-draw root pointers need both strides 0", what);
      cb->failed = true;
      return;
   }
   uint64_t aoff, coff;
   struct alloc *a = find_cb(cb, argsGpu, &aoff, what);
   struct alloc *c = find_cb(cb, countGpu, &coff, what);
   if (a && c && draw_setup(cb, vsData, psData, indicesGpu, what))
      vkCmdDrawIndexedIndirectCount(cb->cb, a->buf, aoff, c->buf, coff,
                                    maxDrawCount, sizeof(KgpDrawIndexedArgs));
}

KGP_API void
kgpDrawMeshlets(KgpCommandBuffer cb, void *msData, void *psData, KgpUvec3 g)
{
   if (draw_setup(cb, msData, psData, NULL, "kgpDrawMeshlets"))
      cb->dev->DrawMeshTasks(cb->cb, g.x, g.y, g.z);
}

KGP_API void
kgpDrawMeshletsIndirect(KgpCommandBuffer cb, void *msData, void *psData,
                        void *groupsGpu)
{
   uint64_t off;
   LIVE(cb);
   struct alloc *a = find_cb(cb, groupsGpu, &off, "kgpDrawMeshletsIndirect");
   if (a && draw_setup(cb, msData, psData, NULL, "kgpDrawMeshletsIndirect"))
      cb->dev->DrawMeshTasksIndirect(cb->cb, a->buf, off, 1, sizeof(KgpUvec3));
}

KGP_API void
kgpMemCpy(KgpCommandBuffer cb, void *dstGpu, void *srcGpu, uint64_t bytes)
{
   uint64_t doff, soff;
   LIVE(cb);
   struct alloc *d = find_cb(cb, dstGpu, &doff, "kgpMemCpy");
   struct alloc *s = find_cb(cb, srcGpu, &soff, "kgpMemCpy");
   if (d && s)
      vkCmdCopyBuffer(cb->cb, s->buf, d->buf, 1,
                      &(VkBufferCopy) { soff, doff, bytes });
}

static bool
copy_ok(KgpCommandBuffer cb, KgpTexture t, uint32_t mip, uint32_t layer,
        size_t row_stride)
{
   if (cb->failed)
      return false;
   const uint32_t texel = formats[t->d.format].texel;
   if (mip >= t->d.mipCount || layer >= t->d.layerCount ||
       t->d.sampleCount > 1 || row_stride % texel ||
       row_stride < (size_t)mip_dim(t->d.width, mip) * texel || cb->in_pass) {
      ERR("texture copy: no such mip level or layer, a row stride shorter "
          "than a row, a multisampled texture, or inside a render pass");
      cb->failed = true;
      return false;
   }
   return true;
}

KGP_API void
kgpCopyToTexture(KgpCommandBuffer cb, KgpTexture t, uint32_t mip,
                 uint32_t layer, void *srcGpu, size_t rowStride)
{
   uint64_t off;
   if (!copy_ok(cb, t, mip, layer, rowStride))
      return;
   struct alloc *a = find_cb(cb, srcGpu, &off, "kgpCopyToTexture");
   if (!a)
      return;
   const VkBufferImageCopy r = copy_region(t, mip, layer, off, rowStride);
   vkCmdCopyBufferToImage(cb->cb, a->buf, t->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
}

KGP_API void
kgpCopyFromTexture(KgpCommandBuffer cb, KgpTexture t, uint32_t mip,
                   uint32_t layer, void *dstGpu, size_t rowStride)
{
   uint64_t off;
   if (!copy_ok(cb, t, mip, layer, rowStride))
      return;
   struct alloc *a = find_cb(cb, dstGpu, &off, "kgpCopyFromTexture");
   if (!a)
      return;
   const VkBufferImageCopy r = copy_region(t, mip, layer, off, rowStride);
   vkCmdCopyImageToBuffer(cb->cb, t->img, VK_IMAGE_LAYOUT_GENERAL, a->buf, 1, &r);
}

/* Submission -------------------------------------------------------------- */

KGP_API bool
kgpSubmit(KgpQueue queue, const KgpCommandBuffer *cbs, uint32_t n,
          KgpSemaphore signal, uint64_t value)
{
   KgpDevice dev = (KgpDevice)queue;
   VkCommandBuffer stack[64], *vk = n <= 64 ? stack : malloc(n * sizeof(*vk));
   bool ok = true;
   for (uint32_t i = 0; i < n; i++) {
      KgpCommandBuffer cb = cbs[i];
      vk[i] = cb->cb;
      if (cb->failed || cb->in_pass) {
         ERR("kgpSubmit: command buffer %u failed during recording%s", i,
             cb->failed ? "" : " (a render pass is still open)");
         ok = false;
      } else {
         vkEndCommandBuffer(cb->cb);
      }
      for (uint32_t j = 0; j < cb->nused && ok; j++)
         ok = heap_sync(dev, cb->used[j].set, cb->used[j].ntex, cb->used[j].nsamp);
      /* Recycled once the queue has passed it, submitted or not. */
      cb->seq = dev->seq + 1;
      cb->next = dev->pending;
      dev->pending = cb;
   }
   if (ok) {
      const VkSemaphore sems[2] = { dev->done, (VkSemaphore)(uintptr_t)signal };
      const uint64_t values[2] = { dev->seq + 1, value };
      const uint32_t nsems = signal ? 2 : 1;
      ok = vkQueueSubmit(dev->queue, 1, &(VkSubmitInfo) {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .pNext = &(VkTimelineSemaphoreSubmitInfo) {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .signalSemaphoreValueCount = nsems,
            .pSignalSemaphoreValues = values,
         },
         .commandBufferCount = n,
         .pCommandBuffers = vk,
         .signalSemaphoreCount = nsems,
         .pSignalSemaphores = sems,
      }, VK_NULL_HANDLE) == VK_SUCCESS;
      if (ok)
         dev->seq++;
      else
         ERR("kgpSubmit: vkQueueSubmit failed");
   }
   if (!ok) {
      /* Nothing will tick the timeline for these. */
      for (uint32_t i = 0; i < n; i++)
         cbs[i]->seq = dev->seq;
   }
   if (vk != stack)
      free(vk);
   return ok;
}

KGP_API KgpSemaphore
kgpCreateSemaphore(KgpDevice dev, uint64_t initialValue)
{
   VkSemaphore s = VK_NULL_HANDLE;
   vkCreateSemaphore(dev->dev, &(VkSemaphoreCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &(VkSemaphoreTypeCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
         .initialValue = initialValue,
      },
   }, NULL, &s);
   return (KgpSemaphore)(uintptr_t)s;
}

KGP_API void
kgpDestroySemaphore(KgpDevice dev, KgpSemaphore s)
{
   settle(dev);
   vkDestroySemaphore(dev->dev, (VkSemaphore)(uintptr_t)s, NULL);
}

KGP_API bool
kgpWaitSemaphore(KgpDevice dev, KgpSemaphore s, uint64_t value, uint64_t timeoutNs)
{
   const VkSemaphore vk = (VkSemaphore)(uintptr_t)s;
   return vkWaitSemaphores(dev->dev, &(VkSemaphoreWaitInfo) {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1,
      .pSemaphores = &vk,
      .pValues = &value,
   }, timeoutNs) == VK_SUCCESS;
}

/* Presentation ------------------------------------------------------------ */

KGP_API KgpSwapchain
kgpCreateSwapchain(KgpDevice dev, const KgpSwapchainDesc *d, KgpSwapchainInfo *info)
{
   if (d->target != KGP_PRESENT_HEADLESS || !d->width || !d->height) {
      ERR("kgpCreateSwapchain: this layer presents headless only, and that "
          "needs a size");
      return NULL;
   }
   KgpSwapchain sc = calloc(1, sizeof(*sc));
   sc->dev = dev;
   const KgpTextureDesc td = {
      .format = KGP_FORMAT_BGRA8_UNORM, .width = d->width, .height = d->height,
   };
   KgpSizeAlign sa;
   if (!kgpTextureSizeAlign(dev, &td, &sa)) {
      free(sc);
      return NULL;
   }
   for (unsigned i = 0; i < 2; i++) {
      void *mem = kgpMalloc(dev, sa.size, sa.align, KGP_MEMORY_GPU);
      sc->tex[i] = mem ? kgpCreateTexture(dev, &td, mem) : NULL;
      if (!sc->tex[i]) {
         ERR("kgpCreateSwapchain: no texture");
         return NULL;
      }
      sc->tex[i]->owned = mem;
   }
   *info = (KgpSwapchainInfo) { td.format, d->width, d->height };
   return sc;
}

KGP_API void
kgpDestroySwapchain(KgpSwapchain sc)
{
   for (unsigned i = 0; i < 2; i++) {
      void *mem = sc->tex[i]->owned;
      kgpDestroyTexture(sc->dev, sc->tex[i]);
      kgpFree(sc->dev, mem);
   }
   free(sc);
}

KGP_API KgpTexture
kgpAcquireSwapchainTexture(KgpSwapchain sc)
{
   if (sc->acquired) {
      ERR("kgpAcquireSwapchainTexture: one is already acquired");
      return NULL;
   }
   sc->acquired = true;
   return sc->tex[sc->next];
}

KGP_API bool
kgpPresent(KgpSwapchain sc)
{
   if (!sc->acquired) {
      ERR("kgpPresent: nothing is acquired");
      return false;
   }
   sc->acquired = false;
   sc->next ^= 1;
   return true;
}

/* Device ------------------------------------------------------------------ */

KGP_API KgpDevice
kgpCreateDevice(uint32_t index)
{
   KgpDevice dev = calloc(1, sizeof(*dev));
   if (vkCreateInstance(&(VkInstanceCreateInfo) {
          .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
          .pApplicationInfo = &(VkApplicationInfo) {
             .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
             .apiVersion = VK_API_VERSION_1_3,
          },
       }, NULL, &dev->inst) != VK_SUCCESS) {
      ERR("kgpCreateDevice: no Vulkan instance");
      free(dev);
      return NULL;
   }
   /* The index'th device, or with KGP_VK_DEVICE=<text> the index'th whose
    * name contains the text (a machine with a software rasterizer beside
    * its GPU lists both).
    */
   VkPhysicalDevice pdevs[16];
   uint32_t count = 16;
   vkEnumeratePhysicalDevices(dev->inst, &count, pdevs);
   const char *want = getenv("KGP_VK_DEVICE");
   for (uint32_t i = 0; i < count && !dev->pdev; i++) {
      vkGetPhysicalDeviceProperties(pdevs[i], &dev->props);
      if (want && !strstr(dev->props.deviceName, want))
         continue;
      if (index-- == 0)
         dev->pdev = pdevs[i];
   }
   if (!dev->pdev) {
      ERR("kgpCreateDevice: no such Vulkan device");
      goto fail;
   }
   vkGetPhysicalDeviceMemoryProperties(dev->pdev, &dev->memprops);

   VkExtensionProperties exts[512];
   uint32_t next = 512;
   vkEnumerateDeviceExtensionProperties(dev->pdev, NULL, &next, exts);
   for (uint32_t i = 0; i < next; i++) {
      if (!strcmp(exts[i].extensionName, VK_EXT_MESH_SHADER_EXTENSION_NAME))
         dev->mesh = true;
      if (!strcmp(exts[i].extensionName,
                  VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME))
         dev->eds3 = true;
   }
   const char *ext_names[2];
   uint32_t next_names = 0;

   /* ponytail: every feature the driver has, switched on. A product would
    * name the ones it needs.
    */
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
   };
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &f12,
   };
   VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f11,
   };
   if (dev->mesh) {
      mesh.pNext = f13.pNext;
      f13.pNext = &mesh;
      ext_names[next_names++] = VK_EXT_MESH_SHADER_EXTENSION_NAME;
   }
   if (dev->eds3) {
      eds3.pNext = f13.pNext;
      f13.pNext = &eds3;
      ext_names[next_names++] = VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME;
   }
   vkGetPhysicalDeviceFeatures2(dev->pdev, &f2);
   mesh.multiviewMeshShader = VK_FALSE;
   mesh.primitiveFragmentShadingRateMeshShader = VK_FALSE;
   f12.bufferDeviceAddressCaptureReplay = VK_FALSE;
   if (!f12.bufferDeviceAddress || !f12.timelineSemaphore ||
       !f12.runtimeDescriptorArray || !f12.descriptorBindingPartiallyBound ||
       !f12.descriptorBindingSampledImageUpdateAfterBind ||
       !f12.descriptorBindingStorageImageUpdateAfterBind ||
       !f13.dynamicRendering) {
      ERR("kgpCreateDevice: %s lacks buffer device addresses, timeline "
          "semaphores, descriptor indexing or dynamic rendering",
          dev->props.deviceName);
      goto fail;
   }

   VkQueueFamilyProperties families[16];
   uint32_t nfamilies = 16, family = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(dev->pdev, &nfamilies, families);
   const VkQueueFlags need = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
   while (family < nfamilies && (families[family].queueFlags & need) != need)
      family++;
   if (family == nfamilies ||
       vkCreateDevice(dev->pdev, &(VkDeviceCreateInfo) {
          .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
          .pNext = &f2,
          .enabledExtensionCount = next_names,
          .ppEnabledExtensionNames = ext_names,
          .queueCreateInfoCount = 1,
          .pQueueCreateInfos = &(VkDeviceQueueCreateInfo) {
             .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
             .queueFamilyIndex = family,
             .queueCount = 1,
             .pQueuePriorities = &(float) { 1.0f },
          },
       }, NULL, &dev->dev) != VK_SUCCESS) {
      ERR("kgpCreateDevice: vkCreateDevice failed");
      goto fail;
   }
   vkGetDeviceQueue(dev->dev, family, 0, &dev->queue);
#define PROC(field, name)    dev->field = (PFN_##name)vkGetDeviceProcAddr(dev->dev, #name)
   PROC(SetColorBlendEnable, vkCmdSetColorBlendEnableEXT);
   PROC(SetColorBlendEquation, vkCmdSetColorBlendEquationEXT);
   PROC(SetColorWriteMask, vkCmdSetColorWriteMaskEXT);
   PROC(DrawMeshTasks, vkCmdDrawMeshTasksEXT);
   PROC(DrawMeshTasksIndirect, vkCmdDrawMeshTasksIndirectEXT);
#undef PROC

   vkCreateCommandPool(dev->dev, &(VkCommandPoolCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = family,
   }, NULL, &dev->pool);
   vkCreateSemaphore(dev->dev, &(VkSemaphoreCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &(VkSemaphoreTypeCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      },
   }, NULL, &dev->done);

   /* One layout for every pipeline: the two root pointers as push
    * constants, and the heaps as three arrays.
    */
   dev->push_stages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT |
                      VK_SHADER_STAGE_FRAGMENT_BIT;
   if (dev->mesh)
      dev->push_stages |= VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_TASK_BIT_EXT;
   const VkDescriptorSetLayoutBinding bindings[3] = {
      { 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MAX_TEX, dev->push_stages, NULL },
      { 1, VK_DESCRIPTOR_TYPE_SAMPLER, MAX_SAMP, dev->push_stages, NULL },
      { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MAX_TEX, dev->push_stages, NULL },
   };
   const VkDescriptorBindingFlags bflag =
      VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
      VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
   const VkDescriptorBindingFlags bflags[3] = { bflag, bflag, bflag };
   const VkDescriptorPoolSize sizes[3] = {
      { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MAX_TEX * MAX_SETS },
      { VK_DESCRIPTOR_TYPE_SAMPLER, MAX_SAMP * MAX_SETS },
      { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MAX_TEX * MAX_SETS },
   };
   if (vkCreateDescriptorSetLayout(dev->dev, &(VkDescriptorSetLayoutCreateInfo) {
          .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
          .pNext = &(VkDescriptorSetLayoutBindingFlagsCreateInfo) {
             .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
             .bindingCount = 3,
             .pBindingFlags = bflags,
          },
          .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
          .bindingCount = 3,
          .pBindings = bindings,
       }, NULL, &dev->dsl) != VK_SUCCESS ||
       vkCreatePipelineLayout(dev->dev, &(VkPipelineLayoutCreateInfo) {
          .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
          .setLayoutCount = 1,
          .pSetLayouts = &dev->dsl,
          .pushConstantRangeCount = 1,
          .pPushConstantRanges = &(VkPushConstantRange) { dev->push_stages, 0, 16 },
       }, NULL, &dev->layout) != VK_SUCCESS ||
       vkCreateDescriptorPool(dev->dev, &(VkDescriptorPoolCreateInfo) {
          .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
          .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
          .maxSets = MAX_SETS,
          .poolSizeCount = 3,
          .pPoolSizes = sizes,
       }, NULL, &dev->dpool) != VK_SUCCESS) {
      ERR("kgpCreateDevice: no layout for the heaps on %s", dev->props.deviceName);
      vkDestroyDevice(dev->dev, NULL);
      goto fail;
   }
   return dev;

fail:
   vkDestroyInstance(dev->inst, NULL);
   free(dev);
   return NULL;
}

KGP_API void
kgpDestroyDevice(KgpDevice dev)
{
   vkDeviceWaitIdle(dev->dev);
   for (KgpCommandBuffer c = dev->pending, n; c; c = n) { n = c->next; free(c); }
   for (KgpCommandBuffer c = dev->free_cbs, n; c; c = n) { n = c->next; free(c); }
   for (uint32_t i = 0; i < dev->nsets; i++) {
      free(dev->sets[i].tshadow);
      free(dev->sets[i].sshadow);
   }
   for (uint32_t i = 0; i < dev->nsamplers; i++)
      vkDestroySampler(dev->dev, dev->samplers[i], NULL);
   for (uint32_t i = 0; i < dev->nallocs; i++) {
      vkDestroyBuffer(dev->dev, dev->allocs[i].buf, NULL);
      vkFreeMemory(dev->dev, dev->allocs[i].mem, NULL);
   }
   vkDestroyDescriptorPool(dev->dev, dev->dpool, NULL);
   vkDestroyPipelineLayout(dev->dev, dev->layout, NULL);
   vkDestroyDescriptorSetLayout(dev->dev, dev->dsl, NULL);
   vkDestroySemaphore(dev->dev, dev->done, NULL);
   vkDestroyCommandPool(dev->dev, dev->pool, NULL);
   vkDestroyDevice(dev->dev, NULL);
   vkDestroyInstance(dev->inst, NULL);
   free(dev->allocs);
   free(dev->views);
   free(dev);
}

KGP_API void
kgpGetDeviceProperties(KgpDevice dev, KgpDeviceProperties *out)
{
   memset(out, 0, sizeof(*out));
   snprintf(out->deviceName, sizeof(out->deviceName), "%s", dev->props.deviceName);
   out->vendorId = dev->props.vendorID;
   out->deviceId = dev->props.deviceID;
   for (uint32_t i = 0; i < dev->memprops.memoryHeapCount; i++) {
      if ((dev->memprops.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
          dev->memprops.memoryHeaps[i].size > out->vramBytes)
         out->vramBytes = dev->memprops.memoryHeaps[i].size;
   }
   /* Vulkan does not say how much of it can be mapped at once. */
   out->mappedVramBytes = out->vramBytes;
}

KGP_API KgpQueue
kgpGetQueue(KgpDevice dev)
{
   return (KgpQueue)dev;
}
