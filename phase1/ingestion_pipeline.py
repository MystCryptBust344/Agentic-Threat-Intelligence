"""
ingestion_pipeline.py — Phase 1: Streaming Ingestion Simulation
================================================================
Simulates a continuous stream of CTI reports feeding the TKG.

Architecture:
  ┌───────────────────────────────────────────────────────────────┐
  │  Stream Source (TIRE samples / synthetic threat reports)      │
  │         ↓  text passages                                      │
  │  TripletExtractor  →  (s, r, o, c_NLP)                       │
  │         ↓                                                     │
  │  DualLayerTKG.ingest_triplet()                                │
  │    ├── threshold filter → ACCEPTED / FLAGGED / REJECTED       │
  │    ├── compute bounded metrics:                               │
  │    │     effective_confidence = c_NLP * exp(-λ * Δt)         │
  │    │     threat_reliability   = (ec + reputation) / 2        │
  │    └── write → InMemoryGraphStore → auto-flush → JSONL/Neo4j  │
  │         ↓                                                     │
  │  Telemetry Console + final report + PyG graph export          │
  └───────────────────────────────────────────────────────────────┘

Run modes:
    python ingestion_pipeline.py                    # Simulate 50 samples
    python ingestion_pipeline.py --samples 200      # More samples
    python ingestion_pipeline.py --seed-mitre       # Pre-seed MITRE first
    python ingestion_pipeline.py --export-pyg       # Export PyG graph at end
    python ingestion_pipeline.py --seed-mitre --raw-text reports.txt
                                                    # Raw text: tiered NER + classifier
    python ingestion_pipeline.py --seed-mitre --no-entity-linking
                                                    # Disable linking (before/after)
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn

from tkg_store import (
    DualLayerTKG,
    TKGNode,
    build_persistent_store,
    graph_content_digest,
    LAMBDA_DECAY,
    parse_mitre_bundle,
)
from triplet_extractor import TripletExtractor, ExtractedTriplet, NER_MODEL_DIR
from entity_linking import EntityLinker

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
_HERE         = Path(__file__).resolve().parent
TIRE_JSON     = str(_HERE / "../TIRE/dnrti_aug_stix2_je.json")
MITRE_JSON    = str(_HERE / "../enterprise-attack.json")
MODEL_PKL     = str(_HERE / "models/fast_extractor.pkl")
OOF_JSON      = str(_HERE / "models/tire_oof_scores.json")
LINK_DICT_JSON = str(_HERE / "models/link_mentions.json")
LINK_FUZZY_THRESHOLD = 0.8   # chosen on AnnoCTR dev (research/stage4_linking.py), F1 0.559
OUTPUT_DIR    = str(_HERE / "phase1_output")
SEED          = 42
# Simulated stream start for TIRE samples (TIRE has no timestamps).
# Fixed value = Enterprise ATT&CK 19.1 collection release time, so runs do
# not depend on the day they are executed. Each sample adds +300 s.
SIM_START_ISO = "2026-05-12T14:00:00+00:00"
SIM_STEP_S    = 300
FLUSH_INTERVAL = 10        # Flush every N seconds (reduced for demo)
console       = Console()


# ──────────────────────────────────────────────────────────────────────────────
# Telemetry Helpers
# ──────────────────────────────────────────────────────────────────────────────
def _make_summary_table(accepted: int, flagged: int, rejected: int,
                         total_nodes: int, total_edges: int,
                         elapsed: float,
                         conf_stats: dict = None,
                         dup_merged: int = 0) -> Table:
    t = Table(title="Phase 1 v2 — Ingestion Summary", show_header=True,
              header_style="bold magenta", border_style="bright_blue")
    t.add_column("Metric",  style="cyan",  no_wrap=True)
    t.add_column("Value",   style="green", justify="right")
    total = accepted + flagged + rejected
    t.add_row("Triplets ACCEPTED",       str(accepted))
    t.add_row("Triplets FLAGGED",        f"[yellow]{flagged}[/yellow]")
    t.add_row("Triplets REJECTED",       f"[red]{rejected}[/red]")
    t.add_row("Accept rate",             f"{100*accepted/max(total,1):.1f}%")
    t.add_row("Flag rate",               f"{100*flagged/max(total,1):.1f}%")
    t.add_row("Reject rate",             f"{100*rejected/max(total,1):.1f}%")
    t.add_row("TKG Nodes",               str(total_nodes))
    t.add_row("TKG Edges (unique)",      str(total_edges))
    t.add_row("Duplicate edges merged",  f"[dim]{dup_merged}[/dim]")
    t.add_row("Elapsed (s)",             f"{elapsed:.2f}")
    t.add_row("Throughput (triplets/s)", f"{total/max(elapsed,1):.1f}")
    if conf_stats:
        t.add_row("", "")
        t.add_row("c_NLP min",           f"{conf_stats['min']:.4f}")
        t.add_row("c_NLP max",           f"{conf_stats['max']:.4f}")
        t.add_row("c_NLP mean",          f"{conf_stats['mean']:.4f}")
        t.add_row("c_NLP std",           f"{conf_stats['std']:.4f}")
        t.add_row("Unique c_NLP (3dp)",  str(conf_stats['unique']))
        collapsed = conf_stats.get('std', 0) < 0.01
        t.add_row("UQ signal",
                  "[red]COLLAPSED[/red]" if collapsed else "[green]VARYING[/green]")
    return t


def _triplet_row(t: ExtractedTriplet) -> str:
    """One-line console log for a triplet."""
    color = {"ACCEPTED": "green", "FLAGGED": "yellow", "REJECTED": "red"}[t.status]
    return (
        f"[{color}][{t.status}][/{color}] "
        f"[bold]{t.subject}[/bold] ({t.subject_label}) "
        f"—[{t.relation}]→ "
        f"[bold]{t.object_}[/bold] ({t.object_label}) "
        f"c_NLP={t.c_nlp:.3f}"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Node Auto-registration
# ──────────────────────────────────────────────────────────────────────────────
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


_DATE_LINE = re.compile(r"^DATE:\s*(\S+)\s*$", re.IGNORECASE)


def parse_raw_blocks(text: str):
    """Split a raw-text file into documents (blank-line separated blocks).

    A block may start with a line 'DATE: <ISO 8601 date or datetime>' giving the
    report's publication time. Returns a list of (body, epoch_seconds or None).
    A date without a time zone is taken as UTC midnight / UTC.
    """
    docs = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        block = block.strip()
        if not block:
            continue
        first, _, rest = block.partition("\n")
        m = _DATE_LINE.match(first.strip())
        ts = None
        if m:
            dt = datetime.fromisoformat(m.group(1).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            ts = dt.timestamp()
            block = rest.strip()
            if not block:
                continue
        docs.append((block, ts))
    return docs


def _split_sentences(text: str):
    """Split a document into sentences (simple rule: end punctuation + space +
    capital/digit/quote). Deterministic; no external model."""
    return [s.strip() for s in _SENT_RE.split(" ".join(text.split())) if s.strip()]


def _node_id(name: str, label: str, linker) -> str:
    """Node id for an extracted entity: the MITRE node id if the entity
    links unambiguously (issue 7), else 'LABEL::name'."""
    if linker is not None:
        mitre_id = linker.resolve(name, label)
        if mitre_id:
            return mitre_id
    return f"{label}::{name}"


def _ensure_nodes(tkg: DualLayerTKG, entities, known_nodes: set, timestamp: float) -> None:
    """Register subject and object nodes if not already in the graph.
    entities: [(node_id, name, label)]. Linked entities already exist (MITRE).
    Node timestamp = first time the entity is observed (deterministic)."""
    for node_id, entity_name, entity_label in entities:
        if node_id not in known_nodes:
            tkg.ingest_node(TKGNode(
                node_id=node_id,
                label=entity_label,
                name=entity_name,
                properties={"auto_registered": True},
                timestamp=timestamp,
            ))
            known_nodes.add(node_id)


# ──────────────────────────────────────────────────────────────────────────────
# MITRE Seeding via DualLayerTKG (both layers)
# ──────────────────────────────────────────────────────────────────────────────
def _seed_mitre_through_tkg(tkg: DualLayerTKG, bundle: dict) -> dict:
    """
    Seed ALL MITRE nodes + edges through the DualLayerTKG so that BOTH the
    in-memory graph and the persistent backend receive them.
    Uses tkg_store.parse_mitre_bundle (single shared parser; node ids are
    'LABEL::stix-id'; timestamps are each STIX object's 'modified' time).
    Returns bundle metadata (version, counts) for the run manifest.
    """
    for node in bundle["nodes"]:
        tkg.ingest_node(node)
    for e in bundle["edges"]:
        tkg.ingest_triplet(
            source_id=e["source_id"], relation=e["relation"], target_id=e["target_id"],
            c_nlp=1.0, source_name="mitre-attack",
            timestamp=e["timestamp"], edge_id=e["edge_id"],
        )
    console.print(f"  MITRE parsed: [cyan]{len(bundle['nodes']):,}[/cyan] nodes + "
                  f"[cyan]{len(bundle['edges']):,}[/cyan] edges queued "
                  f"(ATT&CK v{bundle['version']})")
    return {"version": bundle["version"], "collection_modified": bundle["modified"],
            "nodes": len(bundle["nodes"]), "edges": len(bundle["edges"])}


# ──────────────────────────────────────────────────────────────────────────────
# Reproducible runs (issue 15)
# ──────────────────────────────────────────────────────────────────────────────
def prepare_fresh_output_dir(output_dir: str) -> str:
    """
    Guarantee every run starts with an EMPTY output directory and node index.
    If output_dir already holds files, it is MOVED (never deleted) to
    <parent>/phase1_output_backups/<name>_<UTC timestamp>/.
    Returns the backup path ('' if nothing was backed up).
    """
    out = Path(output_dir)
    backup = ""
    if out.exists() and any(out.iterdir()):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = out.parent / "phase1_output_backups" / f"{out.name}_{stamp}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(dest))
        backup = str(dest)
        console.print(f"  [dim]Previous output moved to {dest}[/dim]")
    out.mkdir(parents=True, exist_ok=True)
    return backup


def _sha256_file(path: str) -> str:
    if not os.path.exists(path):
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_HERE,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=_HERE, capture_output=True, text=True,
                               check=True).stdout.strip() != ""
        return {"commit": sha, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError) as e:
        return {"commit": "unknown", "dirty": None, "error": str(e)}


def _show_decay_demo():
    console.print("\n[bold cyan]Confidence Decay Demo  (lambda=0.01/hour, starting c_NLP=0.92)[/bold cyan]")
    t = Table(show_header=True, header_style="bold", border_style="dim")
    t.add_column("Delta-t (hours)", justify="right")
    t.add_column("effective_confidence", justify="right")
    t.add_column("threat_reliability (rep=0.80)", justify="right")
    lambda_h = LAMBDA_DECAY   # per hour, identical to tkg_store
    for hours in [0, 1, 6, 12, 24, 72, 168, 336, 720]:
        ec = 0.92 * math.exp(-lambda_h * hours)
        ec = max(0.0, min(1.0, ec))
        tr = (ec + 0.80) / 2.0
        t.add_row(str(hours), f"{ec:.4f}", f"{tr:.4f}")
    console.print(t)



# ──────────────────────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────────────────────
def run_pipeline(args):
    console.print(Panel.fit(
        "[bold magenta]Phase 1 — Agentic TI Ingestion Pipeline[/bold magenta]\n"
        "Temporal Knowledge Graph Construction with Uncertainty Quantification",
        border_style="magenta"
    ))

    # ── Step 0: Setup Store + TKG ─────────────────────────────────────────────
    random.seed(SEED)
    np.random.seed(SEED)
    backup_path = prepare_fresh_output_dir(args.output_dir)

    # Inputs are loaded up front so the decay reference time is known before
    # the first edge is written (issue 4).
    bundle = None
    if args.seed_mitre:
        if not os.path.exists(MITRE_JSON):
            raise FileNotFoundError(f"--seed-mitre given but {MITRE_JSON} is missing")
        bundle = parse_mitre_bundle(MITRE_JSON)
    if args.raw_text:
        # Raw-text mode (issue 6): one document per blank-line separated block.
        with open(args.raw_text, "r", encoding="utf-8") as f:
            docs = parse_raw_blocks(f.read())[:args.samples]
        samples = [d[0] for d in docs]
        doc_times = [d[1] for d in docs]
        source_name, id_prefix = "extracted", "raw"
    else:
        with open(TIRE_JSON, "r", encoding="utf-8") as f:
            tire_samples = json.load(f)
        samples = tire_samples[:args.samples]
        doc_times = [None] * len(samples)          # TIRE has no timestamps
        source_name, id_prefix = "tire", "tire"

    sim_start = datetime.fromisoformat(SIM_START_ISO).timestamp()
    latest = sim_start + max(len(samples) - 1, 0) * SIM_STEP_S
    real_times = [t for t in doc_times if t is not None]
    if real_times:
        latest = max([latest] + real_times)
    n_real_time_docs = len(real_times)
    if bundle:
        latest = max([latest] + [e["timestamp"] for e in bundle["edges"]]
                     + [n.timestamp for n in bundle["nodes"]])
    if args.reference_time:
        reference_time = datetime.fromisoformat(args.reference_time).timestamp()
        if reference_time < latest:
            raise ValueError(f"--reference-time {args.reference_time} is earlier than the latest "
                             f"input timestamp {datetime.fromtimestamp(latest, timezone.utc).isoformat()}")
    else:
        reference_time = latest
    console.print(f"[bold]Decay reference time:[/bold] "
                  f"{datetime.fromtimestamp(reference_time, timezone.utc).isoformat()} "
                  f"(dt in hours, lambda={LAMBDA_DECAY}/h)")

    persistent = build_persistent_store(
        output_dir=args.output_dir,
        neo4j_uri=args.neo4j_uri or None
    )
    tkg = DualLayerTKG(persistent, flush_interval=FLUSH_INTERVAL,
                       reference_time=reference_time)
    # NER for raw text: the fine-tuned CySecBERT tagger when it has been trained
    # (train_ner_tagger.py), else the rule-based tiers. TIRE uses gold entities.
    ner_mode = args.ner
    if ner_mode == "auto":
        ner_mode = ("cysecbert" if args.raw_text and os.path.exists(os.path.join(NER_MODEL_DIR, "config.json"))
                    else "rules")
    if ner_mode == "cysecbert" and not os.path.exists(os.path.join(NER_MODEL_DIR, "config.json")):
        raise FileNotFoundError(f"--ner cysecbert but no tagger at {NER_MODEL_DIR}; "
                                f"run: python -X utf8 train_ner_tagger.py")
    extractor = TripletExtractor(ner=ner_mode if args.raw_text else "rules")
    if args.raw_text:
        console.print(f"[bold]Raw-text NER:[/bold] {ner_mode}")

    # Out-of-fold TIRE scores (issue 3): no sentence is scored by a model trained on it.
    oof_scores = None
    if not args.raw_text:
        if not os.path.exists(OOF_JSON):
            raise FileNotFoundError(f"{OOF_JSON} missing: run train_relation_extractor.py first")
        with open(OOF_JSON, "r", encoding="utf-8") as f:
            oof = json.load(f)
        if oof.get("dataset_sha256") != _sha256_file(TIRE_JSON):
            raise ValueError("tire_oof_scores.json was computed on a different TIRE file; retrain")
        oof_scores = oof["scores"]
        console.print(f"[bold]TIRE confidence:[/bold] out-of-fold P(gold), {oof['k']} folds grouped by sentence")
    else:
        console.print("[bold]Raw-text confidence:[/bold] P(predicted relation), capped by NER tier")

    console.print(f"\n[bold]Store Backend:[/bold] [green]{type(persistent).__name__}[/green]")
    console.print(f"[bold]Extractor Mode:[/bold] [green]{'Model' if extractor._model_loaded else 'Heuristic fallback'}[/green]")

    # ── Step 1: Seed MITRE ATT&CK through DualLayerTKG ───────────────────────
    mitre_meta = None
    known_nodes: set = set()
    linker = None
    if bundle:
        known_nodes.update(n.node_id for n in bundle["nodes"])
        if not args.no_entity_linking:
            mention_dict, fuzzy = None, None
            if args.link_mode in ("dictionary", "fuzzy"):
                if os.path.exists(LINK_DICT_JSON):
                    mention_dict = json.load(open(LINK_DICT_JSON, encoding="utf-8"))["entries"]
                else:
                    console.print(f"  [yellow]no {LINK_DICT_JSON}: run build_link_dictionary.py; "
                                  f"dictionary tier off[/yellow]")
            if args.link_mode == "fuzzy":
                fuzzy = LINK_FUZZY_THRESHOLD
            linker = EntityLinker(bundle["nodes"], mention_dict, fuzzy)
        console.print("\n[bold yellow]Seeding MITRE ATT&CK through TKG (nodes + edges -> both layers)...[/bold yellow]")
        t0 = time.time()
        mitre_meta = _seed_mitre_through_tkg(tkg, bundle)
        # Flush MITRE batch immediately so it persists before streaming starts
        tkg.flush()
        console.print(f"  [green]done[/green] MITRE seeded in {time.time()-t0:.1f}s  "
                      f"| in-memory: {tkg.memory.stats['nodes']} nodes, "
                      f"{tkg.memory.stats['edges']} edges")

    # ── Step 2: Load TIRE stream ──────────────────────────────────────────────
    console.print(f"\n[bold yellow]⟳ TIRE dataset stream...[/bold yellow]")
    console.print(f"  Loaded [bold]{len(samples):,}[/bold] CTI report samples for simulation.")

    # ── Step 3: Show decay math ───────────────────────────────────────────────
    _show_decay_demo()

    # ── Step 4: Streaming ingestion ───────────────────────────────────────────
    console.print(f"\n[bold yellow]⟳ Starting streaming ingestion...[/bold yellow]")

    accepted_count = 0
    flagged_count  = 0
    rejected_count = 0
    self_loops = []            # triples whose two ends are the same node (not ingested)
    all_confs: list = []       # RAW c_NLP per triplet (before any weighting)
    rejected_samples: list = []  # for REJECTED spot-check (up to 10)

    t_start = time.time()
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.1f}%"),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        task = progress.add_task("Ingesting CTI reports…", total=len(samples))

        for idx, sample in enumerate(samples):
            if args.raw_text:
                # Raw text: tiered NER + relation classifier (issue 6). Entities
                # are paired only within a sentence, as in TIRE training data.
                triplets = [t for sent in _split_sentences(sample) for t in extractor.extract(sent)]
            else:
                # TIRE: gold entities and relations, out-of-fold confidence
                triplets = extractor.extract_from_tire_sample(sample, sample_idx=idx,
                                                              oof_scores=oof_scores)

            # Real publication time when the document carries one (DATE: header);
            # otherwise simulated: fixed start + 5 minutes per sample.
            if doc_times[idx] is not None:
                sim_time, time_is_simulated = doc_times[idx], False
            else:
                sim_time, time_is_simulated = sim_start + idx * SIM_STEP_S, True

            for rel_no, tri in enumerate(triplets):
                # Issue 7: entities that match exactly one MITRE node use its id
                src_id = _node_id(tri.subject, tri.subject_label, linker)
                tgt_id = _node_id(tri.object_, tri.object_label, linker)

                # Both ends are one node: two mentions of one entity, or two aliases
                # that entity linking merged (e.g. TIRE 'APT1 affiliatedWith Comment
                # Crew' once both link to the same ATT&CK group). Such an edge says
                # nothing about the graph, so it is logged, not ingested.
                if src_id == tgt_id:
                    self_loops.append({"edge_id": f"{id_prefix}:{idx}:{rel_no}", "node_id": src_id,
                                       "subject": tri.subject, "relation": tri.relation,
                                       "object": tri.object_, "c_nlp": tri.c_nlp})
                    continue

                # Issue 5: gate BEFORE creating nodes. A rejected triple is
                # recorded in the audit log by ingest_triplet but creates no node.
                if DualLayerTKG._apply_threshold(tri.c_nlp) is not None:
                    _ensure_nodes(tkg, [(src_id, tri.subject, tri.subject_label),
                                        (tgt_id, tri.object_, tri.object_label)],
                                  known_nodes, sim_time)

                # Pass RAW c_nlp to ingest_triplet (threshold applied once inside)
                edge = tkg.ingest_triplet(
                    source_id=src_id,
                    relation=tri.relation,
                    target_id=tgt_id,
                    c_nlp=tri.c_nlp,    # tri.c_nlp is now RAW (not weighted)
                    source_name=source_name,
                    timestamp=sim_time,
                    edge_id=f"{id_prefix}:{idx}:{rel_no}",
                    time_simulated=time_is_simulated,
                )

                # Count from actual TKG routing (not from tri.status)
                if edge is None:
                    rejected_count += 1
                    if len(rejected_samples) < 10:
                        rejected_samples.append(tri)
                elif edge.threshold_weight == 0.3:
                    flagged_count += 1
                else:
                    accepted_count += 1

                # Collect RAW confidence for histogram (all triples, zeros included)
                all_confs.append(tri.c_nlp)

                # Verbose output for first 5 samples
                if idx < 5:
                    console.print(f"  {_triplet_row(tri)}")

            progress.advance(task)

    elapsed = time.time() - t_start

    # ── Step 5: Final flush ───────────────────────────────────────────────────
    console.print("\n[bold yellow]⟳ Flushing final batch to persistent store…[/bold yellow]")
    tkg.flush()

    # ── Step 6: Confidence stats ──────────────────────────────────────────────
    conf_stats = None
    if all_confs:
        ca = np.array(all_confs)
        conf_stats = {
            "min": float(ca.min()),
            "max": float(ca.max()),
            "mean": float(ca.mean()),
            "std": float(ca.std()),
            "unique": len(set(ca.round(3))),
        }

    # ── Step 7: Summary Table ─────────────────────────────────────────────────
    mem_stats = tkg.memory.stats
    console.print("\n")
    console.print(_make_summary_table(
        accepted_count, flagged_count, rejected_count,
        mem_stats["nodes"], mem_stats["edges"], elapsed, conf_stats,
        dup_merged=mem_stats.get("dup_edges_merged", 0)
    ))

    # Reconciliation check
    tire_in_tkg = accepted_count + flagged_count  # both go to memory
    dup = mem_stats.get("dup_edges_merged", 0)
    console.print(
        f"\n  [dim]Edge reconciliation: {accepted_count} ACCEPTED + {flagged_count} FLAGGED"
        f" = {tire_in_tkg} stream writes; {dup} duplicate (src,tgt,relation) merged"
        f" → {mem_stats['edges']} unique TKG edges (including MITRE)[/dim]"
    )

    # Confidence histogram — bins on RAW c_NLP (tri.c_nlp is now raw)
    if conf_stats and all_confs:
        ca = np.array(all_confs)
        console.print("\n  [bold]c_NLP distribution (raw, before threshold weighting):[/bold]")
        buckets = [(0.0, 0.50), (0.50, 0.70), (0.70, 0.90), (0.90, 1.01)]
        labels  = ["<0.50 REJECTED", "0.50-0.70 FLAGGED",
                   "0.70-0.90 ACCEPT-partial", ">=0.90 ACCEPT-full"]
        for (lo, hi), lbl in zip(buckets, labels):
            count = int(((ca >= lo) & (ca < hi)).sum())
            bar   = "█" * min(30, int(30 * count / max(len(ca), 1)))
            pct   = 100 * count / max(len(ca), 1)
            console.print(f"  [{lbl:24s}] {bar:<30s}  {pct:5.1f}%  ({count:,})")

    # REJECTED spot-check
    if rejected_samples:
        console.print(f"\n  [bold red]REJECTED triplet spot-check[/bold red]"
                      f" (raw c_NLP below 0.50 — excluded from TKG):")
        from rich.table import Table as RichTable
        rt = RichTable(show_header=True, header_style="bold", border_style="dim")
        rt.add_column("Subject",  max_width=22)
        rt.add_column("Relation", max_width=18)
        rt.add_column("Object",   max_width=22)
        rt.add_column("c_NLP",    justify="right")
        rt.add_column("Snippet",  max_width=40)
        for tri in rejected_samples:
            rt.add_row(
                tri.subject[:22],
                tri.relation,
                tri.object_[:22],
                f"{tri.c_nlp:.3f}",
                (tri.source_text or "")[:40].replace("\n", " ")
            )
        console.print(rt)

    # ── Step 7: Export PyG (optional) ────────────────────────────────────────
    if args.export_pyg:
        console.print("\n[bold yellow]⟳ Exporting PyG graph for Phase 2 TGN...[/bold yellow]")
        pyg_data = tkg.to_pyg()
        if pyg_data is not None:
            import torch
            out_path = os.path.join(args.output_dir, "tkg_pyg_snapshot.pt")
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save(pyg_data, out_path)
            console.print(f"  [green]✓[/green] PyG snapshot saved: {out_path}")
            if hasattr(pyg_data, "edge_index"):
                console.print(
                    f"  Nodes: {pyg_data.num_nodes}  "
                    f"Edges: {pyg_data.edge_index.shape[1]}  "
                    f"Edge features: {pyg_data.edge_attr.shape}"
                )

    # ── Step 8: Subgraph Demo ─────────────────────────────────────────────────
    console.print("\n[bold yellow]⟳ Demo: Multi-hop influence subgraph query...[/bold yellow]")
    # Take first known node for demo
    if known_nodes:
        demo_node = sorted(known_nodes)[0]
        sg = tkg.get_subgraph_for_phase2([demo_node], hops=2)
        console.print(
            f"  Query node: [bold]{demo_node}[/bold]\n"
            f"  Subgraph: [green]{sg.number_of_nodes()} nodes, "
            f"{sg.number_of_edges()} edges[/green] within 2 hops"
        )

    tkg.shutdown()
    audit = tkg.write_audit_logs(args.output_dir)
    link_summary = None
    if linker is not None:
        linker.write(os.path.join(args.output_dir, "entity_links.jsonl"),
                     os.path.join(args.output_dir, "entity_links_ambiguous.json"))
        link_summary = linker.summary()
        console.print(f"  Entity linking: {link_summary}")
    import networkx as nx
    wcc = nx.number_weakly_connected_components(tkg.memory._graph)

    # ── Step 9: Run manifest (issue 15) ──────────────────────────────────────
    manifest = {
        "seed": SEED,
        "args": {k: v for k, v in vars(args).items() if k != "output_dir"},
        "inputs": {
            "tire_json": {"path": os.path.relpath(TIRE_JSON, _HERE),
                          "sha256": _sha256_file(TIRE_JSON) if not args.raw_text else "not used"},
            "raw_text": ({"path": os.path.abspath(args.raw_text), "sha256": _sha256_file(args.raw_text)}
                         if args.raw_text else None),
            "mitre_json": {"path": os.path.relpath(MITRE_JSON, _HERE),
                           "sha256": _sha256_file(MITRE_JSON) if args.seed_mitre else "not used"},
            "model_pkl": {"path": os.path.relpath(MODEL_PKL, _HERE), "sha256": _sha256_file(MODEL_PKL)},
            "oof_scores": {"path": os.path.relpath(OOF_JSON, _HERE),
                           "sha256": _sha256_file(OOF_JSON) if not args.raw_text else "not used"},
        },
        "attack_version": mitre_meta["version"] if mitre_meta else None,
        "attack_collection_modified": mitre_meta["collection_modified"] if mitre_meta else None,
        "code": _git_commit(),
        "simulated_time": {"tire_start": SIM_START_ISO, "step_seconds": SIM_STEP_S,
                           "documents_with_real_time": n_real_time_docs,
                           "documents_with_simulated_time": len(samples) - n_real_time_docs,
                           "note": ("Documents with a 'DATE:' header use their real publication time "
                                    "(edge_time_simulated=False); TIRE and undated raw text use "
                                    "simulated times (edge_time_simulated=True). MITRE edges use "
                                    "the STIX object's own modified time.")},
        "stream_source": source_name,
        "ner": ({"mode": ner_mode,
                 "model_metrics": (json.load(open(os.path.join(NER_MODEL_DIR, "ner_metrics.json"), encoding="utf-8"))
                                   if ner_mode == "cysecbert" and os.path.exists(os.path.join(NER_MODEL_DIR, "ner_metrics.json"))
                                   else None)}
                if args.raw_text else "gold entities (TIRE)"),
        "entity_linking": ({**link_summary, "mode": args.link_mode,
                             "fuzzy_threshold": LINK_FUZZY_THRESHOLD if args.link_mode == "fuzzy" else None,
                             "dictionary_sha256": (_sha256_file(LINK_DICT_JSON)
                                                   if args.link_mode != "exact" and os.path.exists(LINK_DICT_JSON)
                                                   else None)}
                           if linker is not None else "disabled"),
        "decay": {"lambda_per_hour": LAMBDA_DECAY, "dt_unit": "hours",
                  "reference_time_epoch_s": reference_time,
                  "reference_time_iso": datetime.fromtimestamp(reference_time, timezone.utc).isoformat()},
        "counts": {
            "nodes": mem_stats["nodes"], "edges": mem_stats["edges"],
            "mitre_nodes": mitre_meta["nodes"] if mitre_meta else 0,
            "mitre_edges_in": mitre_meta["edges"] if mitre_meta else 0,
            "tire_samples": len(samples),
            "tire_triples_scored": accepted_count + flagged_count + rejected_count,
            "accepted": accepted_count, "flagged": flagged_count, "rejected": rejected_count,
            "dup_edges_merged": mem_stats.get("dup_edges_merged", 0),
            "pairs_with_multiple_relations": mem_stats.get("pairs_with_multiple_relations", 0),
            "mitre_values_kept_on_repeat": mem_stats.get("mitre_values_kept_on_repeat", 0),
            "mitre_edges_restated_by_other_sources": mem_stats.get("mitre_edges_restated_by_other_sources", 0),
            "rejected_logged": audit["rejected"], "flagged_logged": audit["flagged"],
            "self_loops_skipped": len(self_loops),
            "weakly_connected_components": wcc,
        },
        "c_nlp_stats": conf_stats,
        "graph_digest": graph_content_digest(tkg.memory._graph),
        "backup_of_previous_output": backup_path or None,
    }
    with open(os.path.join(args.output_dir, "self_loops_skipped.jsonl"), "w", encoding="utf-8") as f:
        for r in self_loops:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.output_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    console.print(f"  Run manifest: {os.path.join(args.output_dir, 'run_manifest.json')}")

    console.print("\n[bold green]✓ Phase 1 pipeline complete![/bold green]")
    console.print(f"  Output artifacts: [bold]{os.path.abspath(args.output_dir)}/[/bold]\n")


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1: Streaming Ingestion Pipeline")
    parser.add_argument("--samples",    type=int,  default=50,
                        help="Number of TIRE samples to simulate (default: 50)")
    parser.add_argument("--seed-mitre", action="store_true",
                        help="Pre-seed MITRE ATT&CK before streaming")
    parser.add_argument("--export-pyg", action="store_true",
                        help="Export final graph as PyG .pt file for Phase 2")
    parser.add_argument("--neo4j-uri",  type=str,  default=None,
                        help="Neo4j URI (e.g. bolt://localhost:7687); uses JSONL if omitted")
    parser.add_argument("--reference-time", type=str, default=None,
                        help="Fixed ISO-8601 'now' for decay (default: latest input timestamp; "
                             "must not be earlier than it)")
    parser.add_argument("--raw-text", type=str, default=None,
                        help="Ingest a raw-text file instead of TIRE (documents separated by "
                             "blank lines); entities from the tiered NER")
    parser.add_argument("--ner", choices=["rules", "cysecbert", "auto"], default="rules",
                        help="raw-text NER: rule-based tiers (default; high precision, low recall) or "
                             "the fine-tuned CySecBERT tagger (models/ner_cysecbert, train_ner_tagger.py; "
                             "high recall, low precision outside TIRE); auto = tagger if trained")
    parser.add_argument("--no-entity-linking", action="store_true",
                        help="Do not link extracted entities to MITRE nodes (default: link "
                             "when --seed-mitre is given)")
    parser.add_argument("--link-mode", choices=["exact", "dictionary", "fuzzy"], default="fuzzy",
                        help="Entity-linking tiers: exact names/aliases only; + learned mention "
                             "dictionary (models/link_mentions.json); + fuzzy names (threshold "
                             f"{0.8} chosen on AnnoCTR dev). Default: fuzzy (all three)")
    parser.add_argument("--output-dir", type=str,  default=OUTPUT_DIR,
                        help="Directory to store output artifacts (default: phase1_output)")
    args = parser.parse_args()
    run_pipeline(args)
