"""Top-level toy-dataset builder for CITADEL-DoH.

Generates the reproducible 50 000-sample corpus described in
``config/simulation_config.yaml`` with the exact 60/15/25 split, and
writes ``train.npz``, ``val.npz``, ``test.npz``, ``benign_baseline.npz``,
and ``manifest.json``.

CLI:
    python datasets/generate_toy_dataset.py \
        --config config/simulation_config.yaml \
        --output datasets/ \
        --seed 42 \
        --verbose

The output is deterministic given (config, seed) — running twice
produces byte-identical .npz files (modulo the manifest's timestamp,
which is informational).

Layout of each .npz:
    qname_emb      (N, 32)  float32   hashed-ngram embedding (shared with TDA)
    traffic        (N, 7)   float32   log1p-scaled query features
    labels         (N,)     int32     0 = benign, 1 = malicious
    family_ids     (N,)     int32     DGA family id, -1 for benign
    entropies      (N,)     float32   Shannon entropy of the qname label
    qnames         (N,)     object    raw qname strings
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from src import get_logger
from src.detection.tda_anomaly import HashedNGramEmbedder, TDAAnomalyDetector
from .dga_simulator import DGASimulator, shannon_entropy
from .traffic_generator import TrafficGenerator, TrafficWindow

_log = get_logger("datasets.builder")


# =============================================================================
# Configuration dataclass
# =============================================================================

@dataclass
class BuilderConfig:
    """Resolved configuration for the toy-dataset build."""
    total_samples: int
    train_frac: float
    val_frac: float
    test_frac: float
    benign_fraction: float
    embed_dim: int
    ngram_sizes: Tuple[int, int, int]
    hash_bits: int
    anomaly_threshold_sigma: float
    seed: int
    output_dir: Path

    @classmethod
    def from_yaml(
        cls, path: Path, output_dir: Optional[Path] = None, seed: Optional[int] = None,
    ) -> "BuilderConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        ds = data["dataset"]
        split = ds["split"]
        emb = ds["embedding"]
        tda = data.get("tda", {})
        meta = data.get("meta", {})

        out = output_dir or Path(ds.get("output_dir", "datasets"))
        sd = seed if seed is not None else int(meta.get("random_seed", 42))

        cfg = cls(
            total_samples=int(ds["total_samples"]),
            train_frac=float(split["train"]),
            val_frac=float(split["val"]),
            test_frac=float(split["test"]),
            benign_fraction=float(ds["benign_fraction"]),
            embed_dim=int(emb["dim"]),
            ngram_sizes=tuple(int(n) for n in emb["ngram"]),
            hash_bits=int(emb["hash_bits"]),
            anomaly_threshold_sigma=float(tda.get("anomaly_threshold_sigma", 3.0)),
            seed=int(sd),
            output_dir=Path(out),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.total_samples < 100:
            raise ValueError(
                f"total_samples must be >= 100 for a meaningful dataset, "
                f"got {self.total_samples}"
            )
        split_sum = self.train_frac + self.val_frac + self.test_frac
        if abs(split_sum - 1.0) > 1e-6:
            raise ValueError(
                f"split fractions must sum to 1.0, got {split_sum:.6f}"
            )
        if not (0.0 < self.benign_fraction < 1.0):
            raise ValueError(
                f"benign_fraction must be in (0,1), got {self.benign_fraction}"
            )
        if self.embed_dim != 2 ** int(np.log2(self.embed_dim)):
            # Not strictly required, but recommended for consistent hashing
            _log.warning(
                "embed_dim=%d is not a power of two", self.embed_dim,
            )


# =============================================================================
# Builder
# =============================================================================

@dataclass
class ToyDatasetBuilder:
    """End-to-end corpus generator.

    Usage::

        cfg = BuilderConfig.from_yaml(Path("config/simulation_config.yaml"))
        builder = ToyDatasetBuilder(cfg)
        manifest = builder.build()

    The builder performs these steps in order:
        1. Generate benign qnames (short, common-pattern names)
        2. Generate malicious qnames via ``DGASimulator``
        3. Sample traffic features for each
        4. Compute hashed-ngram embeddings
        5. Split 60/15/25 (stratified by label)
        6. Fit TDA baseline on benign training qnames, save
        7. Write train/val/test .npz and manifest.json
    """
    cfg: BuilderConfig
    config_path: Optional[Path] = None
    dga_config_path: Optional[Path] = None
    verbose: bool = False

    def __post_init__(self) -> None:
        if not self.verbose:
            _log.setLevel(logging.INFO)

    # ------------------------------------------------------------------
    def build(self) -> Dict[str, object]:
        t_start = time.perf_counter()
        rng_master = np.random.SeedSequence(self.cfg.seed)

        # Deterministic sub-seeds
        (seed_benign, seed_dga, seed_traffic,
         seed_split) = rng_master.spawn(4)

        rng_benign = np.random.default_rng(int(seed_benign.generate_state(1)[0]))
        split_seed = int(seed_split.generate_state(1)[0])
        traffic_seed = int(seed_traffic.generate_state(1)[0])

        n_benign = int(round(self.cfg.total_samples * self.cfg.benign_fraction))
        n_mal = self.cfg.total_samples - n_benign
        _log.info(
            "generating %d samples (benign=%d, malicious=%d)",
            self.cfg.total_samples, n_benign, n_mal,
        )

        # ---- 1. Benign qnames ----
        benign_qnames = self._generate_benign_qnames(n_benign, rng_benign)

        # ---- 2. Malicious qnames (5 DGA families) ----
        dga_cfg_path = self.dga_config_path or Path("config/simulation_config.yaml")
        simulator = DGASimulator.from_config(
            dga_cfg_path,
            seed=int(seed_dga.generate_state(1)[0]),
            benign_reference_qnames=benign_qnames[:200],
        )
        mal_qnames, mal_family_ids = simulator.generate_balanced(n_mal)

        # ---- 3. Traffic features ----
        traffic_gen = TrafficGenerator(seed=traffic_seed)
        benign_tw = traffic_gen.sample(n_benign, is_malicious=False)
        mal_tw = traffic_gen.sample(n_mal, is_malicious=True)
        benign_traffic = benign_tw.to_feature_matrix()
        mal_traffic = mal_tw.to_feature_matrix()

        # ---- 4. Embeddings (shared with TDA) ----
        embedder = HashedNGramEmbedder(
            dim=self.cfg.embed_dim, ngram_sizes=self.cfg.ngram_sizes,
            hash_bits=self.cfg.hash_bits,
        )
        qnames_all = benign_qnames + mal_qnames
        labels_all = np.concatenate([
            np.zeros(n_benign, dtype=np.int32),
            np.ones(n_mal, dtype=np.int32),
        ])
        family_ids_all = np.concatenate([
            np.full(n_benign, -1, dtype=np.int32),
            np.asarray(mal_family_ids, dtype=np.int32),
        ])
        embeddings_all = embedder.embed(qnames_all)
        traffic_all = np.vstack([benign_traffic, mal_traffic])
        entropies_all = np.asarray(
            [shannon_entropy(q.split(".")[0]) for q in qnames_all],
            dtype=np.float32,
        )

        # ---- 5. Split (stratified by label) ----
        train_idx, val_idx, test_idx = self._stratified_split(
            labels_all,
            train_frac=self.cfg.train_frac,
            val_frac=self.cfg.val_frac,
            seed=split_seed,
        )

        # ---- 6. TDA baseline on benign train qnames ----
        benign_train_qnames = [
            qnames_all[i] for i in train_idx if labels_all[i] == 0
        ]
        tda_det = TDAAnomalyDetector(
            max_dim=2, anomaly_threshold_sigma=self.cfg.anomaly_threshold_sigma,
            embedder_dim=self.cfg.embed_dim, ngram_sizes=self.cfg.ngram_sizes,
        )
        tda_det.fit(benign_train_qnames)

        # ---- 7. Persist ----
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)
        self._save_split(
            self.cfg.output_dir / "train.npz",
            train_idx, embeddings_all, traffic_all,
            labels_all, family_ids_all, entropies_all, qnames_all,
        )
        self._save_split(
            self.cfg.output_dir / "val.npz",
            val_idx, embeddings_all, traffic_all,
            labels_all, family_ids_all, entropies_all, qnames_all,
        )
        self._save_split(
            self.cfg.output_dir / "test.npz",
            test_idx, embeddings_all, traffic_all,
            labels_all, family_ids_all, entropies_all, qnames_all,
        )
        tda_det.save_baseline(self.cfg.output_dir / "benign_baseline.npz")

        elapsed_s = time.perf_counter() - t_start
        manifest = {
            "config": {
                "total_samples": self.cfg.total_samples,
                "n_benign": int(n_benign),
                "n_malicious": int(n_mal),
                "embed_dim": self.cfg.embed_dim,
                "ngram_sizes": list(self.cfg.ngram_sizes),
                "hash_bits": self.cfg.hash_bits,
                "seed": self.cfg.seed,
                "split": {
                    "train": int(len(train_idx)),
                    "val": int(len(val_idx)),
                    "test": int(len(test_idx)),
                },
            },
            "families": {
                int(fid): family.cfg.family_name
                for fid, family in simulator.families.items()
            },
            "traffic_summary": {
                "benign": benign_tw.summary(),
                "malicious": mal_tw.summary(),
            },
            "tda_baseline_scores": {
                "mean": float(tda_det.score_mean),
                "std": float(tda_det.score_std),
            },
            "elapsed_seconds": float(elapsed_s),
            "sha256": {
                "train.npz": self._sha256(self.cfg.output_dir / "train.npz"),
                "val.npz": self._sha256(self.cfg.output_dir / "val.npz"),
                "test.npz": self._sha256(self.cfg.output_dir / "test.npz"),
                "benign_baseline.npz": self._sha256(self.cfg.output_dir / "benign_baseline.npz"),
            },
        }
        (self.cfg.output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8",
        )

        _log.info(
            "wrote %d/%d/%d (train/val/test) to %s in %.2f s",
            len(train_idx), len(val_idx), len(test_idx),
            self.cfg.output_dir, elapsed_s,
        )
        return manifest

    # ------------------------------------------------------------------
    # Benign qname generator
    # ------------------------------------------------------------------
    @staticmethod
    def _generate_benign_qnames(
        n: int, rng: np.random.Generator,
    ) -> List[str]:
        """Generate realistic benign qnames.

        Real benign DNS is dominated by a small set of common patterns
        (short tokens, common services, tracking subdomains). We mimic
        this with 4 templates so the empirical entropy distribution has
        a realistic mode around ~2-3 bits per char.
        """
        templates = [
            # (weight, format template)
            (0.35, "www.{tok}.{tld}"),
            (0.20, "api.{tok}.{tld}"),
            (0.15, "cdn.{tok}.{tld}"),
            (0.15, "{tok}.{tld}"),
            (0.10, "mail.{tok}.{tld}"),
            (0.05, "analytics.{tok}.{tld}"),
        ]
        tlds = ["com", "net", "org", "io", "co"]
        words, weights = zip(*templates)
        weights = np.asarray(weights) / sum(weights)

        # Short, common tokens — mix of brandy/english-ish tokens
        common = [
            "google", "amazon", "cloudflare", "facebook", "twitter",
            "github", "stackoverflow", "wikipedia", "reddit", "nytimes",
            "shop", "store", "blog", "news", "mail", "drive", "docs",
            "static", "assets", "images", "media", "video", "app",
        ]

        out: List[str] = []
        for _ in range(n):
            t_idx = int(rng.choice(len(templates), p=weights))
            tmpl = templates[t_idx][1]
            tok = common[int(rng.integers(0, len(common)))]
            if rng.random() < 0.15:
                # short numeric suffix (e.g. srv1, mail2)
                tok = tok + str(int(rng.integers(0, 99)))
            tld = tlds[int(rng.integers(0, len(tlds)))]
            out.append(tmpl.format(tok=tok, tld=tld))
        return out

    # ------------------------------------------------------------------
    # Stratified split
    # ------------------------------------------------------------------
    @staticmethod
    def _stratified_split(
        labels: np.ndarray, train_frac: float, val_frac: float, seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not (0 < train_frac < 1) or not (0 < val_frac < 1):
            raise ValueError("split fractions must be in (0,1)")
        if train_frac + val_frac >= 1.0:
            raise ValueError("train + val fractions must be < 1.0")
        rng = np.random.default_rng(seed)
        train_idx: List[int] = []
        val_idx: List[int] = []
        test_idx: List[int] = []
        for cls in np.unique(labels):
            idxs = np.where(labels == cls)[0]
            rng.shuffle(idxs)
            n = len(idxs)
            n_train = int(round(n * train_frac))
            n_val = int(round(n * val_frac))
            train_idx.extend(idxs[:n_train].tolist())
            val_idx.extend(idxs[n_train : n_train + n_val].tolist())
            test_idx.extend(idxs[n_train + n_val :].tolist())
        return (
            np.array(sorted(train_idx), dtype=np.int64),
            np.array(sorted(val_idx), dtype=np.int64),
            np.array(sorted(test_idx), dtype=np.int64),
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _save_split(
        path: Path,
        idx: np.ndarray,
        qname_emb: np.ndarray,
        traffic: np.ndarray,
        labels: np.ndarray,
        family_ids: np.ndarray,
        entropies: np.ndarray,
        qnames: List[str],
    ) -> None:
        np.savez_compressed(
            path,
            qname_emb=qname_emb[idx].astype(np.float32),
            traffic=traffic[idx].astype(np.float32),
            labels=labels[idx].astype(np.int32),
            family_ids=family_ids[idx].astype(np.int32),
            entropies=entropies[idx].astype(np.float32),
            qnames=np.asarray([qnames[i] for i in idx], dtype=object),
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()


# =============================================================================
# CLI
# =============================================================================

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate the CITADEL-DoH toy corpus",
    )
    p.add_argument(
        "--config", type=Path, default=Path("config/simulation_config.yaml"),
        help="simulation_config.yaml path",
    )
    p.add_argument(
        "--output", type=Path, default=None,
        help="output directory (default: from config or 'datasets/')",
    )
    p.add_argument(
        "--seed", type=int, default=None,
        help="override the config's random_seed",
    )
    p.add_argument(
        "--verbose", action="store_true",
        help="increase log verbosity",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    if args.verbose:
        _log.setLevel(logging.DEBUG)

    cfg = BuilderConfig.from_yaml(args.config, output_dir=args.output, seed=args.seed)
    builder = ToyDatasetBuilder(cfg, config_path=args.config, verbose=args.verbose)
    manifest = builder.build()

    print(json.dumps({
        "status": "ok",
        "output_dir": str(cfg.output_dir),
        "samples": manifest["config"],
        "elapsed_seconds": manifest["elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
