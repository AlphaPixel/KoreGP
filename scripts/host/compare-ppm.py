#!/usr/bin/env python3
"""compare-ppm.py a.ppm b.ppm: fails unless the two pictures agree.

For kgp_real and vk_real, which draw the same frame through different
front ends of one driver: a channel may differ by 2, and one pixel in a
thousand by more (an edge that fell the other way).
"""
import sys


def pixels(path):
    data = open(path, "rb").read()
    # "P6\n<w> <h>\n255\n", as tests/real_scene.h writes it.
    head = data.split(b"\n", 3)
    assert head[0] == b"P6" and head[2] == b"255", path
    return head[1], head[3]


(size_a, a), (size_b, b) = pixels(sys.argv[1]), pixels(sys.argv[2])
if size_a != size_b or len(a) != len(b):
    sys.exit("different sizes: %r, %r" % (size_a, size_b))
off = sum(1 for x, y in zip(a, b) if abs(x - y) > 2)
limit = len(a) // 3 // 1000
print("%d of %d channel values differ by more than 2 (limit %d)"
      % (off, len(a), limit))
sys.exit(off > limit)
