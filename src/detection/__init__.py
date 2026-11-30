"""CITADEL-DoH anomaly-detection layer (Section 3.3–3.6, 3.12)."""
from .tda_anomaly import TDAAnomalyDetector, PersistenceScorer
from .ltc_model import LTCAnomalyModel, LiquidTimeConstantCell
from .adversarial_training import (
    AdversarialTrainer, PGDAttacker, SimulatedBifurcation, QAOAInteractionMatrix,
)

__all__ = [
    "TDAAnomalyDetector", "PersistenceScorer",
    "LTCAnomalyModel", "LiquidTimeConstantCell",
    "AdversarialTrainer", "PGDAttacker", "SimulatedBifurcation",
    "QAOAInteractionMatrix",
]
