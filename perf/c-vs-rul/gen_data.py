#!/usr/bin/env python3
"""Generate data/arena_0.bin: a flat little-endian f64 column for the C-vs-Rul bench.

Same file is consumed by both implementations:
  - C:      fread() the raw bytes as double[]
  - Rul:    `arena 0` + ArenaInput tok=read(0,1) expects exactly len*8 bytes

Usage: python3 gen_data.py [N]   (default N = 8_388_608 -> 64 MiB)
"""
import array
import os
import sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8_388_608
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "arena_0.bin")

# Deterministic pseudo-random-ish column: ~80% of values land above the
# pipeline threshold (100.0), rest below -> exercises both mask sides.
col = array.array("d", ((i * 2654435761 % 1000) * 0.5 for i in range(N)))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "wb") as f:
    col.tofile(f)

print(f"wrote {OUT} ({N} x f64 = {os.path.getsize(OUT)} bytes)")
