"""
export_embeddings.py - Phase 3 handoff: node embeddings [N, 128] from a trained Phase 2 checkpoint.

The encoder sees every snapshot edge (train + validation), with edge ages taken at
the snapshot's reference_time.  N is the CURRENT snapshot's node count (8,599),
not the 9,417 of the old snapshot.

Usage:
    python export_embeddings.py [--checkpoint runs/main/seed0/model.pt] [--out runs/main/phase3_node_embeddings.pt]
"""

import argparse
import os

import torch

from phase2_data import enc_graph_from_tkg, load_tkg
from train_tgn import HERE, load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=os.path.join(HERE, "runs", "main", "seed0", "model.pt"))
    p.add_argument("--out", default=os.path.join(HERE, "runs", "main", "phase3_node_embeddings.pt"))
    a = p.parse_args()
    tkg = load_tkg()
    model, fz, ck = load_checkpoint(a.checkpoint, tkg)
    model.eval()
    X = fz(tkg.node_names, tkg.node_labels)
    g = enc_graph_from_tkg(tkg, torch.arange(tkg.num_edges), tkg.reference_time)
    with torch.no_grad():
        h = model.encode(X, g)
    assert h.shape == (tkg.num_nodes, model.config["hidden_dim"]) and torch.isfinite(h).all()
    torch.save({"embeddings": h, "node_ids": tkg.node_ids, "node_labels": tkg.node_labels,
                "snapshot_sha256": tkg.snapshot_sha256, "checkpoint": os.path.relpath(a.checkpoint, HERE),
                "encoded_with": "all snapshot edges, ages at reference_time",
                "reference_time": tkg.reference_time}, a.out)
    print(f"saved {a.out}: embeddings {tuple(h.shape)}")


if __name__ == "__main__":
    main()
