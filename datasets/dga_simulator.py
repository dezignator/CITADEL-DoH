"""DGA family simulators for the CITADEL-DoH benchmark.

Implements the five families declared in ``config/simulation_config.yaml``:

    1. cryptolocker_style     — random alphanumeric (entropy 4.20)
    2. matsnu_style           — dictionary-driven, character-biased (4.05)
    3. necurs_style           — consonant-heavy, moderate length (4.15)
    4. dictionary_dga         — pure dictionary concatenation (3.60)
    5. adaptive_adversarial   — cryptolocker → benign mimicry at p60

Every family is *deterministic* given (family_seed, n) via
``numpy.random.Generator``. The per-family char distribution is tuned
via a Zipf-exponent binary search so the *distribution-level* Shannon
entropy matches the config's ``entropy_target`` to within 1e-3 bits.

The adaptive family (§2 threat model, capability (i)) is the crucial
one — it explicitly mimics benign qname statistics at the 60th
percentile after ``evasion_head_start = 5000`` samples, forcing any
static detector to miss half its samples while the LTC's continuous-
time dynamics should still separate them.
"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src import get_logger

_log = get_logger("datasets.dga")


# =============================================================================
# Entropy helpers
# =============================================================================

def shannon_entropy(s: str) -> float:
    """Shannon entropy of a string, in bits per character."""
    if not s:
        return 0.0
    counts = Counter(s)
    total = float(len(s))
    p = np.array([c / total for c in counts.values()])
    return float(-np.sum(p * np.log2(p + 1e-12)))


def zipf_probabilities(
    alphabet_size: int, target_entropy: float,
) -> np.ndarray:
    """Return a Zipf-shaped distribution matching ``target_entropy``.

    Weights are ``w_i ∝ 1/i^s`` for ``i = 1..alphabet_size``. The
    exponent ``s`` is found by binary search so that the resulting
    distribution's Shannon entropy equals ``target_entropy`` to within
    ``1e-3`` bits. For ``target_entropy ≥ log2(alphabet_size)`` we
    return the uniform distribution; for ``target_entropy ≤ 0`` we
    return a degenerate one-hot.

    Parameters
    ----------
    alphabet_size : int
    target_entropy : float
        Desired entropy in bits per character.

    Returns
    -------
    np.ndarray
        Probability vector of shape ``(alphabet_size,)``.
    """
    if alphabet_size < 2:
        raise ValueError(f"alphabet_size must be >= 2, got {alphabet_size}")
    max_entropy = float(np.log2(alphabet_size))
    if target_entropy >= max_entropy - 1e-6:
        return np.full(alphabet_size, 1.0 / alphabet_size)
    if target_entropy <= 1e-6:
        p = np.zeros(alphabet_size)
        p[0] = 1.0
        return p

    def entropy_of(s: float) -> float:
        if s < 1e-9:
            return max_entropy
        w = 1.0 / (np.arange(1, alphabet_size + 1, dtype=np.float64) ** s)
        p = w / w.sum()
        return float(-np.sum(p * np.log2(p + 1e-12)))

    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if entropy_of(mid) > target_entropy:
            lo = mid
        else:
            hi = mid
    s = (lo + hi) / 2.0
    w = 1.0 / (np.arange(1, alphabet_size + 1, dtype=np.float64) ** s)
    return w / w.sum()


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class DGAConfig:
    """One DGA family's configuration (from simulation_config.yaml)."""
    family_name: str
    family_id: int
    seed_length: Tuple[int, int]
    alphabet: str
    tld: List[str]
    entropy_target: float
    # Adaptive-only
    base_family: Optional[int] = None
    mutation_rate: float = 0.0
    evasion_head_start: int = 0
    mimic_benign_percentile: float = 0.0
    # Dictionary-only
    dictionary_path: Optional[str] = None

    def __post_init__(self) -> None:
        if not (0 <= self.family_id):
            raise ValueError(f"family_id must be >= 0, got {self.family_id}")
        lo, hi = self.seed_length
        if lo < 1 or hi < lo:
            raise ValueError(
                f"seed_length must be (lo, hi) with 1 <= lo <= hi, got {self.seed_length}"
            )
        if len(self.alphabet) < 2:
            raise ValueError(f"alphabet must have >= 2 chars, got {self.alphabet!r}")
        if not self.tld:
            raise ValueError("tld list must be non-empty")
        if not (0.0 <= self.entropy_target <= np.log2(len(self.alphabet)) + 1e-6):
            raise ValueError(
                f"entropy_target {self.entropy_target} exceeds "
                f"log2(|alphabet|) = {np.log2(len(self.alphabet)):.3f}"
            )
        if self.family_name == "adaptive_adversarial":
            if self.base_family is None:
                raise ValueError("adaptive_adversarial requires base_family")
            if not (0.0 <= self.mutation_rate <= 1.0):
                raise ValueError(
                    f"mutation_rate must be in [0,1], got {self.mutation_rate}"
                )
            if self.evasion_head_start < 0:
                raise ValueError("evasion_head_start must be >= 0")
            if not (0.0 < self.mimic_benign_percentile < 1.0):
                raise ValueError(
                    f"mimic_benign_percentile must be in (0,1), "
                    f"got {self.mimic_benign_percentile}"
                )


# =============================================================================
# Base class
# =============================================================================

class DGAFamily(ABC):
    """Abstract DGA family.

    Subclasses implement ``_generate_one`` (a single qname) and inherit
    ``generate`` (a batch with a per-family deterministic seed).
    """

    def __init__(self, cfg: DGAConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        # Per-family probability vector over alphabet positions; deterministic.
        self._char_probs = zipf_probabilities(
            len(cfg.alphabet), cfg.entropy_target,
        )
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Public batch API
    # ------------------------------------------------------------------
    def generate(self, n: int, **kwargs) -> List[str]:
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        return [self._generate_one(**kwargs) for _ in range(n)]

    # ------------------------------------------------------------------
    # Per-family internals
    # ------------------------------------------------------------------
    def _sample_label_length(self) -> int:
        lo, hi = self.cfg.seed_length
        return int(self._rng.integers(lo, hi + 1))

    def _sample_tld(self) -> str:
        idx = int(self._rng.integers(0, len(self.cfg.tld)))
        return self.cfg.tld[idx]

    def _sample_label(self) -> str:
        """Sample one label from the family's char distribution."""
        length = self._sample_label_length()
        # Shuffle alphabet per-sample so the rank-1 char is not always 'a'.
        idx_perm = self._rng.permutation(len(self.cfg.alphabet))
        alphabet_arr = np.frombuffer(self.cfg.alphabet.encode("ascii"), dtype=np.uint8)
        # Inverse map: prob at position i → char at position idx_perm[i]
        choose_pos = self._rng.choice(
            len(self.cfg.alphabet), size=length, p=self._char_probs,
        )
        char_idx = idx_perm[choose_pos]
        return alphabet_arr[char_idx].tobytes().decode("ascii")

    @abstractmethod
    def _generate_one(self, **kwargs) -> str:
        """Produce a single qname for this family."""
        ...

    # ------------------------------------------------------------------
    def family_stats(self, n_samples: int = 200) -> Dict[str, float]:
        """Return empirical entropy / length stats for the family."""
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        sample = [self._generate_one() for _ in range(n_samples)]
        labels = [q.split(".")[0] for q in sample]
        entropies = np.array([shannon_entropy(l) for l in labels])
        lengths = np.array([len(l) for l in labels])
        return {
            "n_samples": float(n_samples),
            "entropy_mean": float(entropies.mean()),
            "entropy_target": float(self.cfg.entropy_target),
            "entropy_abs_error": float(abs(entropies.mean() - self.cfg.entropy_target)),
            "length_mean": float(lengths.mean()),
        }


# =============================================================================
# Concrete families
# =============================================================================

class CryptolockerFamily(DGAFamily):
    """Random alphanumeric DGA (CryptoLocker-style)."""

    def _generate_one(self, **kwargs) -> str:
        label = self._sample_label()
        return f"{label}.{self._sample_tld()}"


class MatsnuFamily(DGAFamily):
    """Dictionary-word DGA with character-level entropy bias (Matsnu-style).

    Real Matsnu concatenates English words. We simulate by biasing
    toward common English letter combinations using the family's Zipf
    distribution (which naturally produces more 'a'/'e'/'t' patterns)
    while keeping the config's declared alphabet.
    """

    # A small built-in "common English bigrams" seed that biases sampling
    _BIGRAMS = (
        "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
        "ti", "es", "or", "te", "of", "ed", "is", "it", "al", "ar",
    )

    def _generate_one(self, **kwargs) -> str:
        length = self._sample_label_length()
        label_parts = []
        while sum(len(p) for p in label_parts) < length:
            if self._rng.random() < 0.65:
                label_parts.append(self._BIGRAMS[int(self._rng.integers(0, len(self._BIGRAMS)))])
            else:
                label_parts.append(self._sample_label()[:1])
        label = "".join(label_parts)[:length]
        return f"{label}.{self._sample_tld()}"


class NecursFamily(DGAFamily):
    """Consonant-heavy DGA (Necurs-style).

    Necurs historically produces patterns with more consonants and
    avoided vowels at even positions — a bias we mimic with a
    rejection sampler that penalises vowel-heavy candidates.
    """

    _VOWELS = set("aeiou")

    def _generate_one(self, **kwargs) -> str:
        # Reject 3 candidates that are too vowel-heavy, keep the 4th
        best_label = None
        best_vowel_frac = 1.0
        for _ in range(4):
            label = self._sample_label()
            vowel_count = sum(1 for c in label.lower() if c in self._VOWELS)
            vowel_frac = vowel_count / max(len(label), 1)
            if vowel_frac < best_vowel_frac:
                best_label = label
                best_vowel_frac = vowel_frac
        assert best_label is not None
        return f"{best_label}.{self._sample_tld()}"


class DictionaryFamily(DGAFamily):
    """Pure dictionary DGA — concatenation of English words.

    Loads ``dictionary_path`` when present; otherwise falls back to a
    built-in list of ~200 common English words (shipped with the
    generator so the repo is self-contained for CI).
    """

    # ~200 common English words; short, lowercase, suitable for
    # dictionary-style DGA concatenation.
    _BUILTIN_WORDS: Tuple[str, ...] = (
        "apple", "tree", "house", "water", "fire", "earth", "wind", "stone",
        "river", "mountain", "sun", "moon", "star", "cloud", "rain", "snow",
        "horse", "tiger", "eagle", "wolf", "bear", "deer", "fish", "bird",
        "book", "pen", "paper", "letter", "word", "story", "page", "note",
        "city", "town", "road", "street", "bridge", "tower", "castle", "garden",
        "light", "dark", "shadow", "bright", "shade", "colour", "glass", "metal",
        "gold", "silver", "copper", "iron", "wood", "paper", "cloth", "cotton",
        "green", "blue", "red", "yellow", "orange", "purple", "black", "white",
        "north", "south", "east", "west", "up", "down", "left", "right",
        "happy", "sad", "strong", "weak", "fast", "slow", "high", "low",
        "warm", "cold", "wet", "dry", "young", "old", "large", "small",
        "one", "two", "three", "four", "five", "six", "seven", "eight",
        "king", "queen", "knight", "bishop", "soldier", "farmer", "doctor", "teacher",
        "walk", "run", "jump", "swim", "sing", "dance", "laugh", "cry",
        "read", "write", "draw", "paint", "build", "break", "open", "close",
        "push", "pull", "lift", "drop", "throw", "catch", "hold", "release",
        "morning", "evening", "noon", "night", "today", "tomorrow", "yesterday", "now",
        "here", "there", "somewhere", "anywhere", "everywhere", "nowhere", "near", "far",
        "table", "chair", "bed", "door", "window", "roof", "floor", "wall",
        "brother", "sister", "father", "mother", "uncle", "aunt", "cousin", "friend",
        "music", "song", "dance", "drum", "flute", "violin", "guitar", "piano",
        "dream", "hope", "fear", "joy", "anger", "peace", "war", "love",
        "tea", "coffee", "bread", "butter", "cheese", "meat", "rice", "soup",
        "salt", "sugar", "spice", "honey", "cream", "milk", "juice", "wine",
    )

    def __init__(self, cfg: DGAConfig, seed: int = 42) -> None:
        super().__init__(cfg, seed)
        self._words = self._load_words()
        # Sample labels by concatenating 1-2 words until reaching target length.

    def _load_words(self) -> List[str]:
        if self.cfg.dictionary_path is None:
            return list(self._BUILTIN_WORDS)
        path = Path(self.cfg.dictionary_path)
        if not path.exists():
            _log.warning(
                "dictionary file not found at %s — using built-in %d-word list",
                path, len(self._BUILTIN_WORDS),
            )
            return list(self._BUILTIN_WORDS)
        try:
            words = [
                w.strip().lower() for w in path.read_text(encoding="utf-8").splitlines()
                if w.strip().isalpha()
            ]
            if not words:
                raise ValueError("dictionary file contains no alphabetic words")
            return words
        except Exception as exc:
            _log.warning(
                "failed to load dictionary (%s) — using built-in list", exc,
            )
            return list(self._BUILTIN_WORDS)

    def _generate_one(self, **kwargs) -> str:
        lo, hi = self.cfg.seed_length
        target_length = int(self._rng.integers(lo, hi + 1))
        label = ""
        n_words = 0
        while len(label) < target_length and n_words < 4:
            w = self._words[int(self._rng.integers(0, len(self._words)))]
            label += w
            n_words += 1
        label = label[:target_length]
        return f"{label}.{self._sample_tld()}"


class AdaptiveAdversarialFamily(DGAFamily):
    """Adaptive DGA that mimics benign statistics after a warm-up (family 5).

    Implements the paper's Section 2 threat-model capability (i):
    an adversary that *starts* behaving like a standard DGA and then
    gradually morphs its qnames toward benign statistics to evade
    static detectors.

    Parameters (from ``config/simulation_config.yaml``):
        base_family           = 1 (cryptolocker)
        mutation_rate         = 0.35
        evasion_head_start    = 5000
        mimic_benign_percentile = 0.60

    Phase 1 (samples 0 .. evasion_head_start):
        Pure cryptolocker — the detector *can* learn this signature.
    Phase 2 (samples >= evasion_head_start):
        With probability ``mutation_rate``, produce a qname whose label
        length and character distribution match the *60th-percentile*
        benign qname. Otherwise, fall back to cryptolocker.

    Because half the samples (mutation_rate-weighted) look benign to a
    static detector, only a model that *learns the temporal transition*
    (i.e., the LTC's continuous-time adaptation) can catch this family.
    """

    def __init__(
        self,
        cfg: DGAConfig,
        seed: int = 42,
        benign_reference_qnames: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(cfg, seed)
        self._sample_counter = 0
        self._benign_stats = self._compute_benign_stats(benign_reference_qnames)

    def _compute_benign_stats(
        self, ref: Optional[Sequence[str]],
    ) -> Dict[str, float]:
        """Compute the benign statistics the adversary mimics."""
        if ref is None or len(ref) < 10:
            # Sensible fallback: benign qnames are short, lower entropy.
            _log.warning(
                "adaptive_adversarial: no benign reference passed — "
                "using fallback benign statistics (length=8, entropy=3.2)"
            )
            return {"length_p60": 8, "entropy_p60": 3.2}
        lengths = np.array([len(q.split(".")[0]) for q in ref])
        entropies = np.array([shannon_entropy(q.split(".")[0]) for q in ref])
        return {
            "length_p60": float(np.percentile(lengths, 100 * self.cfg.mimic_benign_percentile)),
            "entropy_p60": float(np.percentile(entropies, 100 * self.cfg.mimic_benign_percentile)),
        }

    def generate(self, n: int, **kwargs) -> List[str]:
        """Generate ``n`` samples; the family tracks its own phase."""
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        out: List[str] = []
        for _ in range(n):
            out.append(self._generate_one())
            self._sample_counter += 1
        return out

    def _generate_one(self, **kwargs) -> str:
        in_phase_1 = self._sample_counter < self.cfg.evasion_head_start
        if in_phase_1 or self._rng.random() >= self.cfg.mutation_rate:
            # Cryptolocker-style base behaviour
            label = self._sample_label()
            return f"{label}.{self._sample_tld()}"

        # ---- Mimic benign ----
        target_len = int(self._benign_stats["length_p60"])
        target_entropy = self._benign_stats["entropy_p60"]
        # Generate using a benign-tuned Zipf distribution (low entropy)
        base_probs = zipf_probabilities(
            len(self.cfg.alphabet), max(target_entropy, 1e-3),
        )
        idx_perm = self._rng.permutation(len(self.cfg.alphabet))
        alphabet_arr = np.frombuffer(self.cfg.alphabet.encode("ascii"), dtype=np.uint8)
        choose_pos = self._rng.choice(
            len(self.cfg.alphabet), size=target_len, p=base_probs,
        )
        char_idx = idx_perm[choose_pos]
        label = alphabet_arr[char_idx].tobytes().decode("ascii")
        # Prefer the most common benign TLD (usually com)
        return f"{label}.{self.cfg.tld[0]}"


# =============================================================================
# Top-level simulator
# =============================================================================

_FAMILY_CLS = {
    "cryptolocker_style": CryptolockerFamily,
    "matsnu_style": MatsnuFamily,
    "necurs_style": NecursFamily,
    "dictionary_dga": DictionaryFamily,
    "adaptive_adversarial": AdaptiveAdversarialFamily,
}


class DGASimulator:
    """Load all DGA families from a config dict and generate batches."""

    def __init__(
        self,
        configs: Sequence[DGAConfig],
        seed: int = 42,
        benign_reference_qnames: Optional[Sequence[str]] = None,
    ) -> None:
        if not configs:
            raise ValueError("at least one DGAConfig is required")
        self.seed = int(seed)
        self.configs = list(configs)
        self.benign_reference = benign_reference_qnames

        # Separate seed sequences per family for determinism.
        ss = np.random.SeedSequence(self.seed)
        family_seeds = ss.spawn(len(self.configs))

        self.families: Dict[int, DGAFamily] = {}
        for cfg, fs in zip(self.configs, family_seeds):
            cls = _FAMILY_CLS.get(cfg.family_name)
            if cls is None:
                raise ValueError(f"unknown DGA family: {cfg.family_name!r}")
            family_seed = int(fs.generate_state(1)[0])
            if cfg.family_name == "adaptive_adversarial":
                self.families[cfg.family_id] = cls(
                    cfg, seed=family_seed,
                    benign_reference_qnames=benign_reference_qnames,
                )
            else:
                self.families[cfg.family_id] = cls(cfg, seed=family_seed)

    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        config: Union[str, Path, Dict],
        seed: int = 42,
        benign_reference_qnames: Optional[Sequence[str]] = None,
    ) -> "DGASimulator":
        import yaml
        if isinstance(config, (str, Path)):
            with open(config, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        else:
            data = dict(config)
        families = data.get("dga_families", [])
        if not families:
            raise ValueError("config has no dga_families section")
        configs: List[DGAConfig] = []
        for fam in families:
            configs.append(DGAConfig(
                family_name=fam["name"],
                family_id=int(fam["family_id"]),
                seed_length=tuple(fam["seed_length"]),
                alphabet=fam["alphabet"],
                tld=list(fam["tld"]),
                entropy_target=float(fam["entropy_target"]),
                base_family=fam.get("base_family"),
                mutation_rate=float(fam.get("mutation_rate", 0.0)),
                evasion_head_start=int(fam.get("evasion_head_start", 0)),
                mimic_benign_percentile=float(fam.get("mimic_benign_percentile", 0.0)),
                dictionary_path=fam.get("dictionary"),
            ))
        return cls(configs, seed=seed, benign_reference_qnames=benign_reference_qnames)

    # ------------------------------------------------------------------
    def generate_balanced(
        self, total_malicious: int,
    ) -> Tuple[List[str], List[int]]:
        """Generate ``total_malicious`` qnames, evenly split across families."""
        n_families = len(self.families)
        base = total_malicious // n_families
        remainder = total_malicious - base * n_families

        qnames: List[str] = []
        family_ids: List[int] = []
        for i, (fid, family) in enumerate(sorted(self.families.items())):
            n_i = base + (1 if i < remainder else 0)
            batch = family.generate(n_i)
            qnames.extend(batch)
            family_ids.extend([fid] * len(batch))
        return qnames, family_ids


# =============================================================================
# Self-check
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)

    sim = DGASimulator.from_config(
        "config/simulation_config.yaml", seed=42,
        benign_reference_qnames=[f"shop{i}.example.com" for i in range(100)],
    )
    qnames, ids = sim.generate_balanced(500)
    print(f"[dga] generated {len(qnames)} qnames across {len(set(ids))} families")
    for fid, family in sim.families.items():
        stats = family.family_stats(n_samples=100)
        print(f"  family {fid} ({family.cfg.family_name}): {stats}")
