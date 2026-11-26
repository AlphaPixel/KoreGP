/* kgp_scene.c's frame written against Vulkan, the way a bindless Vulkan
 * renderer would: the same two shaders, one descriptor set holding the
 * texture array (bound once), the index buffer bound once, and per draw
 * the two root pointers as push constants and vkCmdDrawIndexed. Same
 * arguments, same check, same report.
 *
 * ponytail: one VkDeviceMemory per texture; fine for the few hundred
 * textures the benchmark uses.
 */
#include "kgp_test.h"

#include "scene.h"
#include "scene_ps_spv.h"
#include "tri_vs_spv.h"
#include "vk_compute.h"

#include <string.h>

#define FORMAT VK_FORMAT_R8G8B8A8_UNORM

struct image {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static struct image
image_create(struct vkc *c, uint32_t size, VkImageUsageFlags usage)
{
   struct image im;
   VK_OK(vkCreateImage(c->dev, &(VkImageCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = { size, size, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = usage,
   }, NULL, &im.image));
   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(c->dev, im.image, &reqs);
   VkPhysicalDeviceMemoryProperties mem;
   vkGetPhysicalDeviceMemoryProperties(c->pdev, &mem);
   uint32_t type = 0;
   while (type < mem.memoryTypeCount &&
          (!(reqs.memoryTypeBits & (1u << type)) ||
           !(mem.memoryTypes[type].propertyFlags &
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
      type++;
   CHECK(type < mem.memoryTypeCount);
   VK_OK(vkAllocateMemory(c->dev, &(VkMemoryAllocateInfo) {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   }, NULL, &im.memory));
   VK_OK(vkBindImageMemory(c->dev, im.image, im.memory, 0));
   VK_OK(vkCreateImageView(c->dev, &(VkImageViewCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = im.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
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
barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from,
        VkImageLayout to)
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
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      });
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
   const struct scene s = scene_args(argc, argv);
   const VkImageSubresourceLayers layers = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
   struct vkc c;
   vkc_init(&c, false);
   VkCommandBuffer cmd = vkc_cmd_alloc(&c);
   /* One command buffer and fence per frame in flight. */
   VkCommandBuffer cmds[8];
   VkFence fences[8];
   bool pending[8] = { false };
   for (uint32_t d = 0; d < s.depth; d++) {
      cmds[d] = vkc_cmd_alloc(&c);
      VK_OK(vkCreateFence(c.dev, &(VkFenceCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
      }, NULL, &fences[d]));
   }

   /* The textures, uploaded through one staging buffer. */
   const size_t tex_bytes = SCENE_CELL * SCENE_CELL * 4;
   struct vkc_buffer staging = vkc_buffer_create(&c, tex_bytes * s.textures);
   struct image *tex = calloc(s.textures, sizeof(*tex));
   CHECK(tex);
   vkc_cmd_begin(cmd);
   for (uint32_t t = 0; t < s.textures; t++) {
      uint32_t *pixels = (uint32_t *)((char *)staging.map + t * tex_bytes);
      for (unsigned i = 0; i < SCENE_CELL * SCENE_CELL; i++)
         pixels[i] = scene_tex_color(t);
      tex[t] = image_create(&c, SCENE_CELL, VK_IMAGE_USAGE_SAMPLED_BIT |
                                            VK_IMAGE_USAGE_TRANSFER_DST_BIT);
      barrier(cmd, tex[t].image, VK_IMAGE_LAYOUT_UNDEFINED,
              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      vkCmdCopyBufferToImage(cmd, staging.buffer, tex[t].image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                             &(VkBufferImageCopy) {
                                .bufferOffset = t * tex_bytes,
                                .imageSubresource = layers,
                                .imageExtent = { SCENE_CELL, SCENE_CELL, 1 },
                             });
      barrier(cmd, tex[t].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   }
   vkc_cmd_submit(&c, cmd);
   VK_OK(vkQueueWaitIdle(c.queue));

   struct image target = image_create(&c, s.size,
                                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
   struct vkc_buffer out = vkc_buffer_create(&c, (size_t)s.size * s.size * 4);
   memset(out.map, 0, (size_t)s.size * s.size * 4);

   /* The texture array: KoreGP's heap, as Vulkan spells it. */
   VkDescriptorSetLayout set_layout;
   VK_OK(vkCreateDescriptorSetLayout(c.dev, &(VkDescriptorSetLayoutCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &(VkDescriptorSetLayoutBindingFlagsCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 1,
         .pBindingFlags = &(VkDescriptorBindingFlags) {
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
         },
      },
      .bindingCount = 1,
      .pBindings = &(VkDescriptorSetLayoutBinding) {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = s.heap_n,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
   }, NULL, &set_layout));
   VkDescriptorPool pool;
   VK_OK(vkCreateDescriptorPool(c.dev, &(VkDescriptorPoolCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &(VkDescriptorPoolSize) {
         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, s.heap_n,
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
         .dstArrayElement = scene_slot(&s, t),
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &(VkDescriptorImageInfo) {
            .imageView = tex[t].view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         },
      }, 0, NULL);
   }

   const VkShaderStageFlags root_stages =
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   VkPipelineLayout layout;
   VK_OK(vkCreatePipelineLayout(c.dev, &(VkPipelineLayoutCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange) {
         .stageFlags = root_stages,
         .size = 2 * sizeof(VkDeviceAddress),
      },
   }, NULL, &layout));

   VkShaderModule vs = module_create(&c, tri_vs_spv, sizeof(tri_vs_spv));
   VkShaderModule ps = module_create(&c, scene_ps_spv, sizeof(scene_ps_spv));
   const VkRect2D area = { .extent = { s.size, s.size } };
   VkPipeline pipeline[SCENE_MODES];
   for (uint32_t m = 0; m < SCENE_MODES; m++) {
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
               .pColorAttachmentFormats = &(VkFormat) { FORMAT },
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
                  .width = s.size, .height = s.size, .maxDepth = 1.0f,
               },
               .scissorCount = 1,
               .pScissors = &area,
            },
            .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .polygonMode = VK_POLYGON_MODE_FILL,
               .cullMode = VK_CULL_MODE_NONE,
               .lineWidth = 1.0f,
            },
            .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            },
            .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo) {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = 1,
               .pAttachments = &(VkPipelineColorBlendAttachmentState) {
                  .colorWriteMask = 0xf,
               },
            },
            .layout = layout,
         }, NULL, &pipeline[m]));
   }

   const size_t vertex_bytes = (size_t)s.objects * 4 * sizeof(struct tri_vertex);
   struct vkc_buffer vb = vkc_buffer_create(&c, vertex_bytes);
   struct vkc_buffer ib = vkc_buffer_create(&c, 6 * sizeof(uint32_t));
   struct vkc_buffer vrb =
      vkc_buffer_create(&c, (size_t)s.objects * sizeof(struct tri_vs_root));
   struct vkc_buffer prb =
      vkc_buffer_create(&c, (size_t)s.objects * sizeof(struct scene_ps_root));
   memcpy(ib.map, (uint32_t[]) { 0, 1, 2, 0, 2, 3 }, 6 * sizeof(uint32_t));
   scene_fill(&s, vb.map, vb.addr, vrb.map, prb.map);

   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = area,
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo) {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = target.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   uint64_t *record = calloc(s.frames * 3, sizeof(*record));
   CHECK(record);
   uint64_t *submit = record + s.frames, *frame = submit + s.frames;
   uint64_t start = 0, total = 0;

   /* The last frame is the one read back; it is not timed. */
   for (uint32_t f = 0; f < SCENE_WARMUP + s.frames + 1; f++) {
      const bool last = f == SCENE_WARMUP + s.frames;
      const uint64_t w0 = scene_wall_ns(), t0 = tri_cpu_ns();
      if (f == SCENE_WARMUP)
         start = w0;
      const uint32_t slot = f % s.depth;
      cmd = cmds[slot];
      vkc_cmd_begin(cmd);
      if (f == 0) {   /* the layout, once; not timed */
         barrier(cmd, target.image, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
      }
      vkCmdBeginRendering(cmd, &rendering);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                              0, 1, &set, 0, NULL);
      vkCmdBindIndexBuffer(cmd, ib.buffer, 0, VK_INDEX_TYPE_UINT32);
      for (uint32_t i = 0; i < s.objects; i++) {
         if (i % SCENE_RUN == 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              pipeline[i / SCENE_RUN % SCENE_MODES]);
         }
         const VkDeviceAddress roots[2] = {
            vrb.addr + (VkDeviceSize)i * sizeof(struct tri_vs_root),
            prb.addr + (VkDeviceSize)i * sizeof(struct scene_ps_root),
         };
         vkCmdPushConstants(cmd, layout, root_stages, 0, sizeof(roots), roots);
         vkCmdDrawIndexed(cmd, 6, 1, 0, 0, 0);
      }
      vkCmdEndRendering(cmd);
      if (last) {
         barrier(cmd, target.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
         vkCmdCopyImageToBuffer(cmd, target.image,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                out.buffer, 1, &(VkBufferImageCopy) {
                                   .imageSubresource = layers,
                                   .imageExtent = { s.size, s.size, 1 },
                                });
      }
      VK_OK(vkEndCommandBuffer(cmd));
      const uint64_t t1 = tri_cpu_ns();
      VK_OK(vkQueueSubmit(c.queue, 1, &(VkSubmitInfo) {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      }, fences[slot]));
      pending[slot] = true;
      const uint64_t t2 = tri_cpu_ns();
      /* Wait for the frame whose command buffer is needed next; for all
       * of them at the end of the timed frames and of the program.
       */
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
      if (f >= SCENE_WARMUP && !last) {
         record[f - SCENE_WARMUP] = t1 - t0;
         submit[f - SCENE_WARMUP] = t2 - t1;
         frame[f - SCENE_WARMUP] = scene_wall_ns() - w0;
      }
   }
   scene_report(&s, record, submit, frame, total);

   int ret = 0;
   if (kgp_test_offline()) {
      printf("scene: recorded and submitted (offline, results not "
             "checked)\n");
   } else {
      ret = scene_check(&s, out.map);
   }

   free(record);
   for (uint32_t d = 0; d < s.depth; d++)
      vkDestroyFence(c.dev, fences[d], NULL);
   for (unsigned m = 0; m < SCENE_MODES; m++)
      vkDestroyPipeline(c.dev, pipeline[m], NULL);
   vkDestroyShaderModule(c.dev, ps, NULL);
   vkDestroyShaderModule(c.dev, vs, NULL);
   vkDestroyPipelineLayout(c.dev, layout, NULL);
   vkDestroyDescriptorPool(c.dev, pool, NULL);
   vkDestroyDescriptorSetLayout(c.dev, set_layout, NULL);
   vkc_buffer_destroy(&c, &prb);
   vkc_buffer_destroy(&c, &vrb);
   vkc_buffer_destroy(&c, &ib);
   vkc_buffer_destroy(&c, &vb);
   vkc_buffer_destroy(&c, &out);
   image_destroy(&c, &target);
   for (uint32_t t = 0; t < s.textures; t++)
      image_destroy(&c, &tex[t]);
   free(tex);
   vkc_buffer_destroy(&c, &staging);
   vkc_finish(&c);
   return ret;
}
