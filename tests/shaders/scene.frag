#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require

// kgp_scene's pixel shader: the object's texture, through the heap, tiled
// over the object. MODE makes four pipelines of one source.

layout(constant_id = 0) const uint MODE = 0u;

layout(set = 0, binding = 0) uniform texture2D kgpTextures[];

layout(buffer_reference, scalar) readonly buffer ScenePsRoot {
   uint textureIndex;
};

layout(push_constant, scalar) uniform Push {
   layout(offset = 8) ScenePsRoot root;
};

layout(location = 0) in vec4 color;
layout(location = 0) out vec4 outColor;

void main()
{
   vec4 c = texelFetch(kgpTextures[nonuniformEXT(root.textureIndex)],
                       ivec2(gl_FragCoord.xy) & 15, 0) * color;
   if (MODE == 1u)
      c = c.gbra;
   else if (MODE == 2u)
      c = c.brga;
   else if (MODE == 3u)
      c = vec4(1.0 - c.rgb, c.a);
   outColor = c;
}
