# The real scene

`kgp_real` and `vk_real` draw a scene that was not made for this project,
so that a figure can stand for a renderer's frame rather than for the API
boundary. The scene is not in the repository; this page says how to get it.

## Which scene

Amazon Lumberyard Bistro, the exterior, from NVIDIA's Open Research Content
Archive: <https://developer.nvidia.com/orca/amazon-lumberyard-bistro>.
Licence: Creative Commons CC-BY 4.0 (`LICENSE.txt` in the archive). Cite it
as the archive's page asks when a picture or a figure from it is published:

> Amazon Lumberyard, *Amazon Lumberyard Bistro*, Open Research Content
> Archive (ORCA), July 2017.

Why this one: it is the scene renderers are usually measured on, it is a
single download with no login (`Bistro_v5_2.zip`, 894 MB), and the licence
allows use and publication with attribution. Considered and not taken:
Sponza from the glTF sample assets (103 draws, too small to say anything,
and under Crytek's own agreement); Intel's Sponza (3.7 GB, terms
restricted to research and education).

What is in it, as baked: 2,829,226 triangles, 1,591 draws (one per object
and material; 1,296 distinct meshes), 132 base-colour textures, 189 of the
draws alpha-tested.

## Getting it onto the host

On the workstation (Blender 4.1 or later; 5.2 was used):

```
mkdir -p assets/bistro && cd assets/bistro
curl -L -A Mozilla/5.0 -o Bistro_v5_2.zip https://developer.nvidia.com/bistro
unzip -q Bistro_v5_2.zip
blender -b --python ../../scripts/bake_scene.py -- \
   "$PWD/Bistro_v5_2/BistroExterior.fbx" "$PWD/exterior.kscene"
ssh argon-isotopia 'mkdir -p ~/koregp/assets'
scp exterior.kscene argon-isotopia:koregp/assets/
```

`assets/` is git-ignored. `scripts/host/env.sh` exports `KGP_REAL_SCENE`
and the camera position when the file is there; without it the two
programs exit 77 and the suites skip them.

## What the bake keeps and drops

`scripts/bake_scene.py` writes one flat file (`tests/real_scene.h` has the
layout): vertices (position, normal, UV), 32-bit indices, the draw list
sorted by pipeline and texture, and the textures as RGBA8 with mip chains.

- Base colour only: no normal, specular or emissive maps, one fixed light.
- Textures are scaled to at most 512 on a side (third argument of the
  script), because `kgp.h` has no block-compressed formats and the
  originals uncompressed would not leave room on an 8 GB card. This
  lowers the GPU's work per pixel, not the CPU's per draw.
- Every draw is submitted every frame: no culling, no shadow or depth
  pre-pass. A renderer would cull some draws and add passes; the count
  here is one pass over everything.

## Running

```
kgp_real [frames [frames in flight [recording threads]]]
vk_real  [frames [frames in flight [recording threads]]]
```

`KGP_REAL_PPM=file` writes the last frame; `scripts/host/compare-ppm.py`
compares two. `KGP_REAL_EYE="x y z"` moves the camera (z is up, metres).
In a hardware window the `bench_real` step of `hardware-suite.sh` does all
of it.
