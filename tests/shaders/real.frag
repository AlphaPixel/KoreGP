#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require

// kgp_real's pixel shader: the material's base colour through the two
// heaps, one light. ALPHA_TEST makes the cut-out pipeline.

layout(constant_id = 0) const uint ALPHA_TEST = 0u;

layout(set = 0, binding = 0) uniform texture2D kgpTextures[];
layout(set = 0, binding = 1) uniform sampler kgpSamplers[];

layout(buffer_reference, scalar) readonly buffer RealPsRoot {
   uint textureIndex;
   uint samplerIndex;
};

layout(push_constant, scalar) uniform Push {
   layout(offset = 8) RealPsRoot root;
};

layout(location = 0) in vec2 uv;
layout(location = 1) in vec3 normal;
layout(location = 0) out vec4 outColor;

void main()
{
   vec4 c = texture(sampler2D(kgpTextures[nonuniformEXT(root.textureIndex)],
                              kgpSamplers[nonuniformEXT(root.samplerIndex)]),
                    uv);
   if (ALPHA_TEST != 0u && c.a < 0.5)
      discard;
   float light = 0.35 + 0.65 * abs(dot(normalize(normal),
                                       normalize(vec3(0.3, 0.5, 0.8))));
   // The texture is sRGB; the target is not.
   outColor = vec4(sqrt(c.rgb * light), 1.0);
}
