/* kgp_real.c's frame written against Vulkan, as vk_scene.c is kgp_scene.c's:
 * the same two shaders, one descriptor set with the texture array and the
 * sampler, the index buffer bound once, and per draw the two root pointers
 * as push constants and vkCmdDrawIndexed. Geometry and textures in
 * device-local memory, filled through a staging buffer. Same arguments,
 * same report, same picture.
 *
 * ponytail: one VkDeviceMemory per texture and buffer.
 */
#include "kgp_test.h"

#include "real_scene.h"
#include "real_ps_spv.h"
#include "real_vs_spv.h"
#include "vk_compute.h"

#define STAGE_BYTES ((size_t)32 << 20)
#define ROOT_STAGES (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)

static VkDeviceMemory
local_memory(struct vkc *c, VkMemoryRequirements reqs, bool address)
{
   VkPhysicalDeviceMemoryProperties mem;
   vkGetPhysicalDeviceMemoryProperties(c->pdev, &mem);
   uint32_t type = 0;
   while (type < mem.memoryTypeCount &&
          (!(reqs.memoryTypeBits & (1u << type)) ||
           !(mem.memoryTypes[type].propertyFlags &
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
      type++;
   CHECK(type < mem.memoryTypeCount);
   VkDeviceMemory memory;
   VK_OK(vkAllocateMemory(c->dev, &(VkMemoryAllocateInfo) {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &(VkMemoryAllocateFlagsInfo) {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = address ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0,
      },
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   }, NULL, &memory));
   return memory;
}

struct image {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static struct image
image_create(struct vkc *c, VkFormat format, uint32_t width, uint32_t height,
             uint32_t mips, VkImageUsageFlags usage)
{
   const VkImageAspectFlags aspect = format == VK_FORMAT_D32_SFLOAT ?
      VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
   struct image im;
   VK_OK(vkCreateImage(c->dev, &(VkImageCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = { width, height, 1 },
      .mipLevels = mips,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = usage,
   }, NULL, &im.image));
   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(c->dev, im.image, &reqs);
   im.memory = local_memory(c, reqs, false);
   VK_OK(vkBindImageMemory(c->dev, im.image, im.memory, 0));
   VK_OK(vkCreateImageView(c->dev, &(VkImageViewCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = im.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = { aspect, 0, mips, 0, 1 },
   }, NULL, &im.view));
   return im;
}

static void
image_destroy(struct vkc *c, struct image *im)
{
   vkDestroyImageView(c->dev, im->view, NULL);
   vkDestroyImage(c->dev, im->image, NULL);
   vkFreeMemory(c->dev, im->memory, NULL);
}

static void
barrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
        VkImageLayout from, VkImageLayout to)
{
   vkCmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1,
      &(VkImageMemoryBarrier) {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT |
                          VK_ACCESS_MEMORY_WRITE_BIT,
         .oldLayout = from,
         .newLayout = to,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = image,
         .subresourceRange = { aspect, 0, VK_REMAINING_MIP_LEVELS, 0, 1 },
      });
}

/* Copies into device-local memory through one staging buffer, submitting
 * and waiting whenever it is full.
 */
struct upload {
   struct vkc *c;
   struct vkc_buffer stage;
   size_t used;
   VkCommandBuffer cmd;
   bool recording;
};

static void
upload_flush(struct upload *u)
{
   if (!u->recording)
      return;
   vkc_cmd_submit(u->c, u->cmd);
   VK_OK(vkQueueWaitIdle(u->c->queue));
   u->recording = false;
   u->used = 0;
}

/* The offset in the staging buffer of `bytes` of src. */
static VkDeviceSize
upload_stage(struct upload *u, const void *src, size_t bytes)
{
   CHECK(bytes <= STAGE_BYTES);
   if (u->used + bytes > STAGE_BYTES)
      upload_flush(u);
   if (!u->recording) {
      vkc_cmd_begin(u->cmd);
      u->recording = true;
   }
   const VkDeviceSize at = u->used;
   memcpy((char *)u->stage.map + at, src, bytes);
   u->used += (bytes + 63) & ~(size_t)63;
   return at;
}

struct local_buffer {
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkDeviceAddress addr;
};

static struct local_buffer
upload_buffer(struct upload *u, const void *src, size_t bytes)
{
   struct vkc *c = u->c;
   struct local_buffer b;
   VK_OK(vkCreateBuffer(c->dev, &(VkBufferCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = bytes,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   }, NULL, &b.buffer));
   VkMemoryRequirements reqs;
   vkGetBufferMemoryRequirements(c->dev, b.buffer, &reqs);
   b.memory = local_memory(c, reqs, true);
   VK_OK(vkBindBufferMemory(c->dev, b.buffer, b.memory, 0));
   b.addr = vkGetBufferDeviceAddress(c->dev, &(VkBufferDeviceAddressInfo) {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = b.buffer,
   });
   for (size_t at = 0; at < bytes; at += STAGE_BYTES) {
      const size_t n = bytes - at < STAGE_BYTES ? bytes - at : STAGE_BYTES;
      const VkDeviceSize staged = upload_stage(u, (const char *)src + at, n);
      vkCmdCopyBuffer(u->cmd, u->stage.buffer, b.buffer, 1,
                      &(VkBufferCopy) { staged, at, n });
   }
   return b;
}

struct recording {
   const struct real *r;
   VkCommandBuffer *cmds;     /* this frame's, one per thread */
   bool first, last;
   VkImage target, depth;
   VkImageView target_view, depth_view;
   VkPipelineLayout layout;
   VkDescriptorSet set;
   VkBuffer ib;
   VkPipeline pipeline[2];
   VkDeviceAddress vertices, ps_roots;
   struct real_vs_root *vs_roots;   /* this frame's, and where the GPU */
   VkDeviceAddress vs_addr;         /* sees them */
   float vp[4][4];
};

/* Thread k's share of the frame. */
static void
record_part(void *p, uint32_t k)
{
   struct recording *rec = p;
   const struct real *r = rec->r;
   const uint32_t begin = scene_begin(&r->s, k), end = scene_begin(&r->s, k + 1);
   VkCommandBuffer cmd = rec->cmds[k];

   vkc_cmd_begin(cmd);
   if (rec->first && k == 0) {   /* the layouts, once; not timed */
      barrier(cmd, rec->target, VK_IMAGE_ASPECT_COLOR_BIT,
              VK_IMAGE_LAYOUT_UNDEFINED,
              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
      barrier(cmd, rec->depth, VK_IMAGE_ASPECT_DEPTH_BIT,
              VK_IMAGE_LAYOUT_UNDEFINED,
              VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
   }
   const VkAttachmentLoadOp load = k == 0 ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                          : VK_ATTACHMENT_LOAD_OP_LOAD;
   vkCmdBeginRendering(cmd, &(VkRenderingInfo) {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { .extent = { REAL_WIDTH, REAL_HEIGHT } },
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo) {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rec->target_view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = load,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = { .color = { .float32 = REAL_CLEAR_RGBA } },
      },
      .pDepthAttachment = &(VkRenderingAttachmentInfo) {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rec->depth_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         .loadOp = load,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = { .depthStencil = { .depth = 1.0f } },
      },
   });
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rec->layout,
                           0, 1, &rec->set, 0, NULL);
   vkCmdBindIndexBuffer(cmd, rec->ib, 0, VK_INDEX_TYPE_UINT32);
   for (uint32_t i = begin; i < end; i++) {
      const struct real_draw *d = &r->draws[i];
      if (i == begin || d->flags != d[-1].flags) {
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                           rec->pipeline[d->flags & REAL_ALPHA_TEST]);
      }
      real_vs_root_write(&rec->vs_roots[i], rec->vertices, d, rec->vp);
      const VkDeviceAddress roots[2] = {
         rec->vs_addr + (VkDeviceSize)i * sizeof(struct real_vs_root),
         rec->ps_roots + (VkDeviceSize)i * sizeof(struct real_ps_root),
      };
      vkCmdPushConstants(cmd, rec->layout, ROOT_STAGES, 0, sizeof(roots), roots);
      vkCmdDrawIndexed(cmd, d->index_count, 1, d->first_index, 0, 0);
   }
   vkCmdEndRendering(cmd);
   /* The last frame's last command buffer gets the readback appended. */
   if (!(rec->last && k == r->s.threads - 1))
      VK_OK(vkEndCommandBuffer(cmd));
}

static VkShaderModule
module_create(struct vkc *c, const uint32_t *spirv, size_t size)
{
   VkShaderModule module;
   VK_OK(vkCreateShaderModule(c->dev, &(VkShaderModuleCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = spirv,
   }, NULL, &module));
   return module;
}

int
main(int argc, char **argv)
{
   const struct real r = real_open(argc, argv);
   const struct scene s = r.s;
   const struct real_header *h = r.h;
   struct vkc c;
   scene_mark(NULL);
   vkc_init(&c, false);
   scene_mark("device");

   VkCommandPool pools[SCENE_MAX_THREADS];
   for (uint32_t k = 0; k < s.threads; k++) {
      VK_OK(vkCreateCommandPool(c.dev, &(VkCommandPoolCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = c.family,
      }, NULL, &pools[k]));
   }
   VkCommandBuffer cmds[8][SCENE_MAX_THREADS];
   VkFence fences[8];
   bool pending[8] = { false };
   for (uint32_t d = 0; d < s.depth; d++) {
      for (uint32_t k = 0; k < s.threads; k++) {
         VK_OK(vkAllocateCommandBuffers(c.dev, &(VkCommandBufferAllocateInfo) {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pools[k],
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
         }, &cmds[d][k]));
      }
      VK_OK(vkCreateFence(c.dev, &(VkFenceCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
      }, NULL, &fences[d]));
   }

   struct upload up = {
      .c = &c, .stage = vkc_buffer_create(&c, STAGE_BYTES),
      .cmd = vkc_cmd_alloc(&c),
   };
   struct local_buffer vb = upload_buffer(
      &up, r.vertices, (size_t)h->vertex_count * sizeof(*r.vertices));
   struct local_buffer ib = upload_buffer(
      &up, r.indices, (size_t)h->index_count * sizeof(*r.indices));

   struct image *tex = calloc(s.textures, sizeof(*tex));
   CHECK(tex);
   for (uint32_t t = 0; t < s.textures; t++) {
      const struct real_texture *rt = &r.textures[t];
      tex[t] = image_create(&c, VK_FORMAT_R8G8B8A8_SRGB, rt->width,
                            rt->height, rt->mips,
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT);
      const uint8_t *pixels = r.pixels + rt->offset;
      for (uint32_t m = 0; m < rt->mips; m++) {
         const uint32_t w = rt->width >> m ? rt->width >> m : 1;
         const uint32_t hh = rt->height >> m ? rt->height >> m : 1;
         const VkDeviceSize staged =
            upload_stage(&up, pixels, (size_t)w * hh * 4);
         if (m == 0) {
            barrier(up.cmd, tex[t].image, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
         }
         vkCmdCopyBufferToImage(
            up.cmd, up.stage.buffer, tex[t].image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &(VkBufferImageCopy) {
               .bufferOffset = staged,
               .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1 },
               .imageExtent = { w, hh, 1 },
            });
         pixels += (size_t)w * hh * 4;
      }
   }
   upload_flush(&up);
   scene_mark("upload");
   /* ponytail: the layouts in a second pass, because a flush may fall
    * between a texture's levels.
    */
   vkc_cmd_begin(up.cmd);
   for (uint32_t t = 0; t < s.textures; t++) {
      barrier(up.cmd, tex[t].image, VK_IMAGE_ASPECT_COLOR_BIT,
              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   }
   vkc_cmd_submit(&c, up.cmd);
   VK_OK(vkQueueWaitIdle(c.queue));

   VkSampler sampler;
   VK_OK(vkCreateSampler(c.dev, &(VkSamplerCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .maxLod = 16.0f,
   }, NULL, &sampler));

   struct image target = image_create(
      &c, VK_FORMAT_R8G8B8A8_UNORM, REAL_WIDTH, REAL_HEIGHT, 1,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
   struct image depth = image_create(
      &c, VK_FORMAT_D32_SFLOAT, REAL_WIDTH, REAL_HEIGHT, 1,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
   const size_t out_bytes = (size_t)REAL_WIDTH * REAL_HEIGHT * 4;
   struct vkc_buffer out = vkc_buffer_create(&c, out_bytes);
   memset(out.map, 0, out_bytes);

   /* KoreGP's two heaps, as Vulkan spells them. */
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = s.textures,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
   };
   VkDescriptorSetLayout set_layout;
   VK_OK(vkCreateDescriptorSetLayout(c.dev, &(VkDescriptorSetLayoutCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = bindings,
   }, NULL, &set_layout));
   VkDescriptorPool pool;
   VK_OK(vkCreateDescriptorPool(c.dev, &(VkDescriptorPoolCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = (VkDescriptorPoolSize[]) {
         { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, s.textures },
         { VK_DESCRIPTOR_TYPE_SAMPLER, 1 },
      },
   }, NULL, &pool));
   VkDescriptorSet set;
   VK_OK(vkAllocateDescriptorSets(c.dev, &(VkDescriptorSetAllocateInfo) {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   }, &set));
   for (uint32_t t = 0; t < s.textures; t++) {
      vkUpdateDescriptorSets(c.dev, 1, &(VkWriteDescriptorSet) {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .dstBinding = 0,
         .dstArrayElement = t,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &(VkDescriptorImageInfo) {
            .imageView = tex[t].view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         },
      }, 0, NULL);
   }
   vkUpdateDescriptorSets(c.dev, 1, &(VkWriteDescriptorSet) {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .dstBinding = 1,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .pImageInfo = &(VkDescriptorImageInfo) { .sampler = sampler },
   }, 0, NULL);

   VkPipelineLayout layout;
   VK_OK(vkCreatePipelineLayout(c.dev, &(VkPipelineLayoutCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange) {
         .stageFlags = ROOT_STAGES,
         .size = 2 * sizeof(VkDeviceAddress),
      },
   }, NULL, &layout));

   struct vkc_buffer prb =
      vkc_buffer_create(&c, (size_t)s.objects * sizeof(struct real_ps_root));
   struct vkc_buffer vrb = vkc_buffer_create(
      &c, (size_t)s.depth * s.objects * sizeof(struct real_vs_root));
   for (uint32_t i = 0; i < s.objects; i++) {
      ((struct real_ps_root *)prb.map)[i] =
         (struct real_ps_root) { .texture_index = r.draws[i].texture };
   }

   struct recording rec = {
      .r = &r, .target = target.image, .target_view = target.view,
      .depth = depth.image, .depth_view = depth.view,
      .layout = layout, .set = set, .ib = ib.buffer,
      .vertices = vb.addr, .ps_roots = prb.addr,
   };
   VkShaderModule vs = module_create(&c, real_vs_spv, sizeof(real_vs_spv));
   VkShaderModule ps = module_create(&c, real_ps_spv, sizeof(real_ps_spv));
   const VkRect2D area = { .extent = { REAL_WIDTH, REAL_HEIGHT } };
   for (uint32_t m = 0; m < 2; m++) {
      const VkPipelineShaderStageCreateInfo stages[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vs,
            .pName = "main",
         },
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = ps,
            .pName = "main",
            .pSpecializationInfo = &(VkSpecializationInfo) {
               .mapEntryCount = 1,
               .pMapEntries = &(VkSpecializationMapEntry) { 0, 0, 4 },
               .dataSize = 4,
               .pData = &m,
            },
         },
      };
      VK_OK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1,
         &(VkGraphicsPipelineCreateInfo) {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &(VkPipelineRenderingCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
               .colorAttachmentCount = 1,
               .pColorAttachmentFormats = &(VkFormat) { VK_FORMAT_R8G8B8A8_UNORM },
               .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
            },
            .stageCount = 2,
            .pStages = stages,
            .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            },
            .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            },
            .pViewportState = &(VkPipelineViewportStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1,
               .pViewports = &(VkViewport) {
                  .width = REAL_WIDTH, .height = REAL_HEIGHT, .maxDepth = 1.0f,
               },
               .scissorCount = 1,
               .pScissors = &area,
            },
            .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .polygonMode = VK_POLYGON_MODE_FILL,
               /* kgp_real.c: KGP_CULL_NONE for cut-outs, else KGP_CULL_CW. */
               .cullMode = m ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT,
               .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
               .lineWidth = 1.0f,
            },
            .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            },
            .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
               .depthTestEnable = VK_TRUE,
               .depthWriteEnable = VK_TRUE,
               .depthCompareOp = VK_COMPARE_OP_LESS,
            },
            .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = 1,
               .pAttachments = &(VkPipelineColorBlendAttachmentState) {
                  .colorWriteMask = 0xf,
               },
            },
            .layout = layout,
         }, NULL, &rec.pipeline[m]));
   }

   struct scene_pool workers;
   scene_mark("setup");
   scene_pool_start(&workers, s.threads, record_part, &rec);
   uint64_t *record = calloc(s.frames * 3, sizeof(*record));
   CHECK(record);
   uint64_t *submit = record + s.frames, *frame = submit + s.frames;
   uint64_t start = 0, total = 0;

   /* The last frame is the one read back; it is not timed. */
   for (uint32_t f = 0; f < SCENE_WARMUP + s.frames + 1; f++) {
      const bool last = f == SCENE_WARMUP + s.frames;
      const uint64_t w0 = scene_wall_ns(), t0 = scene_clock(&s);
      if (f == SCENE_WARMUP)
         start = w0;
      const uint32_t slot = f % s.depth;
      rec.cmds = cmds[slot];
      rec.first = f == 0;
      rec.last = last;
      rec.vs_roots = (struct real_vs_root *)vrb.map + (size_t)slot * s.objects;
      rec.vs_addr = vrb.addr +
                    (VkDeviceSize)slot * s.objects * sizeof(struct real_vs_root);
      real_viewproj(&r, f, rec.vp);
      scene_pool_run(&workers);
      VkCommandBuffer cmd = rec.cmds[s.threads - 1];
      if (last) {
         barrier(cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
         vkCmdCopyImageToBuffer(
            cmd, target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            out.buffer, 1, &(VkBufferImageCopy) {
               .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
               .imageExtent = { REAL_WIDTH, REAL_HEIGHT, 1 },
            });
         VK_OK(vkEndCommandBuffer(cmd));
      }
      const uint64_t t1 = scene_clock(&s);
      VK_OK(vkQueueSubmit(c.queue, 1, &(VkSubmitInfo) {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = s.threads,
         .pCommandBuffers = rec.cmds,
      }, fences[slot]));
      pending[slot] = true;
      const uint64_t t2 = scene_clock(&s);
      /* As vk_scene.c. */
      const bool all = f + 1 >= SCENE_WARMUP + s.frames;
      for (uint32_t d = 0; d < s.depth; d++) {
         if (pending[d] && (all || d == (f + 1) % s.depth)) {
            VK_OK(vkWaitForFences(c.dev, 1, &fences[d], VK_TRUE, UINT64_MAX));
            VK_OK(vkResetFences(c.dev, 1, &fences[d]));
            pending[d] = false;
         }
      }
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
   scene_pool_stop(&workers);
   real_report(&r, record, submit, frame, total);
   const int ret = real_check(out.map);

   free(record);
   for (uint32_t d = 0; d < s.depth; d++)
      vkDestroyFence(c.dev, fences[d], NULL);
   for (uint32_t k = 0; k < s.threads; k++)
      vkDestroyCommandPool(c.dev, pools[k], NULL);
   for (unsigned m = 0; m < 2; m++)
      vkDestroyPipeline(c.dev, rec.pipeline[m], NULL);
   vkDestroyShaderModule(c.dev, ps, NULL);
   vkDestroyShaderModule(c.dev, vs, NULL);
   vkDestroyPipelineLayout(c.dev, layout, NULL);
   vkDestroyDescriptorPool(c.dev, pool, NULL);
   vkDestroyDescriptorSetLayout(c.dev, set_layout, NULL);
   vkDestroySampler(c.dev, sampler, NULL);
   vkc_buffer_destroy(&c, &vrb);
   vkc_buffer_destroy(&c, &prb);
   vkc_buffer_destroy(&c, &out);
   image_destroy(&c, &depth);
   image_destroy(&c, &target);
   for (uint32_t t = 0; t < s.textures; t++)
      image_destroy(&c, &tex[t]);
   free(tex);
   vkDestroyBuffer(c.dev, ib.buffer, NULL);
   vkFreeMemory(c.dev, ib.memory, NULL);
   vkDestroyBuffer(c.dev, vb.buffer, NULL);
   vkFreeMemory(c.dev, vb.memory, NULL);
   vkc_buffer_destroy(&c, &up.stage);
   vkc_finish(&c);
   return ret;
}
