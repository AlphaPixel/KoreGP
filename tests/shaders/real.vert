#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require

// kgp_real's vertex shader (tests/real_scene.h): the mesh's vertices
// through the root pointer, and the draw's matrix.

struct Vertex {
   vec3 pos;
   vec3 normal;
   vec2 uv;
};

layout(buffer_reference, scalar) readonly buffer VertexArray { Vertex v[]; };

layout(buffer_reference, scalar) readonly buffer RealVsRoot {
   VertexArray vertices;
   uint pad0, pad1;
   mat4 mvp;
};

layout(push_constant, scalar) uniform Push { RealVsRoot root; };

layout(location = 0) out vec2 uv;
layout(location = 1) out vec3 normal;

void main()
{
   Vertex v = root.vertices.v[gl_VertexIndex];
   gl_Position = root.mvp * vec4(v.pos, 1.0);
   uv = v.uv;
   // In object space: wrong for a turned instance, and it only shades.
   normal = v.normal;
}
