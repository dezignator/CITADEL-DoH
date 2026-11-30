"""CITADEL-DoH reproducible dataset generators.

Public API:
    DGAConfig, DGASimulator, DGAFamily       -- datasets.dga_simulator
    TrafficWindow, TrafficGenerator          -- datasets.traffic_generator
    ToyDatasetBuilder                        -- datasets.generate_toy_dataset

Run the top-level generator:
    python datasets/generate_toy_dataset.py --config config/simulation_config.yaml

Outputs (written to ``datasets/`` by default):
    train.npz  val.npz  test.npz
    benign_baseline.npz  manifest.json
"""

from .dga_simulator import (
    DGAConfig,
    DGAFamily,
    DGASimulator,
    CryptolockerFamily,
    MatsnuFamily,
    NecursFamily,
    DictionaryFamily,
    AdaptiveAdversarialFamily,
    shannon_entropy,
    zipf_probabilities,
)
from .traffic_generator import (
    TrafficWindow,
    TrafficGenerator,
    BENIGN_QTYPE_CODES,
    MALICIOUS_QTYPE_CODES,
    TLS_FINGERPRINT_BENIGN,
    TLS_FINGERPRINT_MALICIOUS,
)
from .generate_toy_dataset import ToyDatasetBuilder

__all__ = [
    # DGA
    "DGAConfig", "DGAFamily", "DGASimulator",
    "CryptolockerFamily", "MatsnuFamily", "NecursFamily",
    "DictionaryFamily", "AdaptiveAdversarialFamily",
    "shannon_entropy", "zipf_probabilities",
    # Traffic
    "TrafficWindow", "TrafficGenerator",
    "BENIGN_QTYPE_CODES", "MALICIOUS_QTYPE_CODES",
    "TLS_FINGERPRINT_BENIGN", "TLS_FINGERPRINT_MALICIOUS",
    # Top-level builder
    "ToyDatasetBuilder",
]
