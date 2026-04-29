"""
export_weights.py
-----------------
Serialise every learned parameter from best_model.pt into a
self-describing binary file (weights.bin) that infer.c can read.

File format
-----------
Header:
  [4B magic "WBIN"] [4B uint32 version=1] [4B uint32 num_tensors]

For each tensor:
  [64B name, null-padded]   – e.g. "conv1.weight"
  [4B uint32 ndim]
  [ndim × 4B uint32 shape]  – up to 4 dims
  [4B uint32 num_elements]
  [num_elements × 4B float32 data, row-major]
"""

import os, sys, struct, json
import torch

# --------------------------------------------------------------------------- #

MAGIC   = b"WBIN"
VERSION = 1
MAX_DIMS = 4

# --------------------------------------------------------------------------- #

def write_weights(model_path: str, out_path: str):
    state = torch.load(model_path, map_location="cpu")
    tensors = {k: v.float().numpy() for k, v in state.items()}

    print(f"[export] {len(tensors)} tensors → {out_path}")

    with open(out_path, "wb") as f:
        # ── Global header ────────────────────────────────────────────────────
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<I", len(tensors)))

        # ── Per-tensor blocks ────────────────────────────────────────────────
        for name, arr in tensors.items():
            # 64-byte name field
            name_bytes = name.encode("ascii")[:63]
            name_field = name_bytes + b"\x00" * (64 - len(name_bytes))
            f.write(name_field)

            ndim   = arr.ndim
            shape  = list(arr.shape) + [0] * (MAX_DIMS - ndim)
            nelems = arr.size

            f.write(struct.pack("<I", ndim))
            for s in shape:
                f.write(struct.pack("<I", s))
            f.write(struct.pack("<I", nelems))

            arr_c = arr.flatten().astype("float32")
            f.write(arr_c.tobytes())

            print(f"  {name:45s}  shape={list(arr.shape):<20}  n={nelems}")

    size_kb = os.path.getsize(out_path) / 1024
    print(f"[export] Done – {out_path} ({size_kb:.1f} KB)")

    # ── Also dump a JSON manifest for easy inspection ────────────────────────
    manifest = {k: list(v.shape) for k, v in tensors.items()}
    manifest_path = out_path.replace(".bin", "_manifest.json")
    with open(manifest_path, "w") as mf:
        json.dump(manifest, mf, indent=2)
    print(f"[export] Manifest → {manifest_path}")


# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    model_path = sys.argv[1] if len(sys.argv) > 1 else "best_model.pt"
    out_path   = sys.argv[2] if len(sys.argv) > 2 else "weights.bin"

    if not os.path.exists(model_path):
        print(f"[error] {model_path} not found.  Run train.py first.")
        sys.exit(1)

    write_weights(model_path, out_path)
