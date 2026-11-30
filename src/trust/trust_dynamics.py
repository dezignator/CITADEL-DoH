"""Gaussian-kernel trust dynamics for CITADEL-DoH (Eq. 11).

Equation anchor
---------------
    τ_i^{(t+1)} = α · τ_i^{(t)}
                + (1 − α) · Σ_{j∈N(i)} w_ij · τ_j^{(t)} / Σ_{j∈N(i)} w_ij
    w_ij = exp(−β · ‖τ_i − τ_j‖₂)

Properties
----------
* **Scalar trust** (``trust_dim = 1``) treats τ_i ∈ [0,1]; the L2 norm
  collapses to |τ_i − τ_j|. This is the paper's nominal configuration.
* **Vector trust** (``trust_dim > 1``) keeps the full L2 norm — useful when
  trust is decomposed into (honesty, latency, accuracy) dimensions.
* **Isolated nodes** (no in-neighbours after adjacency masking) keep
  their current trust; the update is a no-op for them.
* α controls inertia: α → 1 preserves prior trust; α → 0 makes trust
  purely neighbour-driven. The paper fixes α = 0.7.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from src import get_logger

_log = get_logger("trust.dynamics")


# =============================================================================
# TrustDynamics
# =============================================================================

@dataclass
class TrustDynamics:
    """N-resolver trust update governed by Eq. 11.

    Parameters
    ----------
    n_resolvers
        Number of resolvers in the federation.
    alpha
        Inertia coefficient in Eq. 11.
    beta
        Gaussian-kernel bandwidth in Eq. 11.
    trust_dim
        1 for scalar trust; >1 for vector-valued trust.
    initial_trust
        Starting trust value; paper uses 0.5 as the neutral prior.
    seed
        RNG seed used only when the caller requests randomised initialisation.
    """

    n_resolvers: int
    alpha: float = 0.7
    beta: float = 2.0
    trust_dim: int = 1
    initial_trust: float = 0.5
    seed: Optional[int] = None
    # Set after __post_init__ — kept out of dataclass signature
    tau: np.ndarray = field(init=False)
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_resolvers < 2:
            raise ValueError("n_resolvers must be >= 2")
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must be in [0,1], got {self.alpha}")
        if self.beta < 0.0:
            raise ValueError(f"beta must be >= 0, got {self.beta}")
        if self.trust_dim < 1:
            raise ValueError(f"trust_dim must be >= 1, got {self.trust_dim}")
        if not (0.0 <= self.initial_trust <= 1.0):
            raise ValueError(
                f"initial_trust must be in [0,1], got {self.initial_trust}"
            )

        self.rng = np.random.default_rng(self.seed)
        if self.trust_dim == 1:
            self.tau = np.full(self.n_resolvers, self.initial_trust, dtype=np.float64)
        else:
            self.tau = np.full(
                (self.n_resolvers, self.trust_dim), self.initial_trust,
                dtype=np.float64,
            )

    # ------------------------------------------------------------------
    # Eq. 11 — kernel weights
    # ------------------------------------------------------------------
    def gaussian_kernel_weights(self, tau: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute ``w_ij = exp(−β ‖τ_i − τ_j‖₂)`` for all pairs.

        Returns an ``(n, n)`` matrix. The diagonal is always 1.0 (nodes
        are distance zero from themselves), but the row-sum denominator
        uses adjacency masking so self-loops are typically excluded.
        """
        t = self.tau if tau is None else np.asarray(tau, dtype=np.float64)
        if t.shape[0] != self.n_resolvers:
            raise ValueError(
                f"tau length {t.shape[0]} != n_resolvers {self.n_resolvers}"
            )
        if t.ndim == 1:
            diff = np.abs(t[:, None] - t[None, :])
        else:
            diff = np.linalg.norm(t[:, None, :] - t[None, :, :], axis=-1)
        return np.exp(-self.beta * diff)

    # ------------------------------------------------------------------
    # Eq. 11 — single update step
    # ------------------------------------------------------------------
    def step(
        self,
        adjacency: np.ndarray,
        tau: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Apply one Eq. 11 update.

        Parameters
        ----------
        adjacency
            Boolean/float matrix of shape ``(n, n)``; ``A[i, j] = 1`` iff
            resolver ``j`` is in resolver ``i``'s neighbour set ``N(i)``.
        tau
            Optional current trust vector; defaults to ``self.tau``.

        Returns
        -------
        new_tau
            Updated trust vector (new array; ``self.tau`` is not mutated).
        """
        t = self.tau if tau is None else np.asarray(tau, dtype=np.float64)
        if t.shape[0] != self.n_resolvers:
            raise ValueError(
                f"tau length {t.shape[0]} != n_resolvers {self.n_resolvers}"
            )
        A = np.asarray(adjacency, dtype=np.float64)
        if A.shape != (self.n_resolvers, self.n_resolvers):
            raise ValueError(
                f"adjacency must be ({self.n_resolvers},{self.n_resolvers}), "
                f"got {A.shape}"
            )

        # 1. w_ij = exp(-β ||τ_i - τ_j||₂)
        W = self.gaussian_kernel_weights(t)

        # 2. Mask by adjacency
        W_masked = W * A

        # 3. Neighbour-weighted average (Eq. 11 middle term)
        row_sums = W_masked.sum(axis=1)                    # (n,)
        safe_denom = np.where(row_sums > 0.0, row_sums, 1.0)
        neighbour_avg = (W_masked @ t) / safe_denom        # (n,) or (n, d)

        # 4. Isolated nodes: no in-edges ⇒ keep their own trust
        if t.ndim == 1:
            neighbour_avg = np.where(row_sums > 0.0, neighbour_avg, t)
        else:
            mask = (row_sums > 0.0)[:, None]
            neighbour_avg = np.where(mask, neighbour_avg, t)

        # 5. τ^{(t+1)} = α·τ^{(t)} + (1-α)·neighbour_avg
        new_tau = self.alpha * t + (1.0 - self.alpha) * neighbour_avg
        return new_tau

    # ------------------------------------------------------------------
    # Multi-step evolution
    # ------------------------------------------------------------------
    def evolve(
        self,
        adjacency: np.ndarray,
        n_steps: int,
        tau: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run ``n_steps`` Eq. 11 iterations, returning final state + history.

        Returns
        -------
        final : np.ndarray
            Trust after ``n_steps`` iterations.
        history : np.ndarray
            Array of shape ``(n_steps+1,) + tau.shape``; ``history[0]`` is
            the initial state, ``history[-1]`` is ``final``.
        """
        if n_steps < 0:
            raise ValueError("n_steps must be >= 0")
        t = self.tau if tau is None else np.asarray(tau, dtype=np.float64).copy()
        history = [t.copy()]
        for _ in range(n_steps):
            t = self.step(adjacency, t)
            history.append(t.copy())
        return t, np.asarray(history)

    def commit(self, new_tau: np.ndarray) -> None:
        """Persist ``new_tau`` as the current trust vector."""
        new_tau = np.asarray(new_tau, dtype=np.float64)
        if new_tau.shape != self.tau.shape:
            raise ValueError(
                f"commit shape mismatch: got {new_tau.shape}, "
                f"expected {self.tau.shape}"
            )
        self.tau = new_tau.copy()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def converged(self, tol: float = 1e-3, tau: Optional[np.ndarray] = None) -> bool:
        """True iff trust spread is below ``tol`` (scalar std / vector Frobenius)."""
        t = self.tau if tau is None else np.asarray(tau, dtype=np.float64)
        if t.ndim == 1:
            return float(np.std(t)) < tol
        return float(np.linalg.norm(t - t.mean(axis=0), ord="fro") / np.sqrt(t.size)) < tol

    def summary(self, tau: Optional[np.ndarray] = None) -> dict:
        """Return mean/std/min/max for experiment logging."""
        t = self.tau if tau is None else np.asarray(tau, dtype=np.float64)
        return {
            "n": int(self.n_resolvers),
            "mean": float(np.mean(t)),
            "std": float(np.std(t)),
            "min": float(np.min(t)),
            "max": float(np.max(t)),
        }

    # ------------------------------------------------------------------
    def apply_sybil_attack(
        self,
        compromised_indices: np.ndarray | list,
        target_trust: float = 0.95,
    ) -> np.ndarray:
        """Return a copy of ``tau`` with compromised resolvers pinned high.

        Used only by the experiment harness; the runtime path never calls
        this. The result is a *hypothesis* to feed into ``step``; whether
        the attack persists depends on whether the rest of the network
        pulls it back down.
        """
        t = self.tau.copy()
        for idx in compromised_indices:
            if t.ndim == 1:
                t[int(idx)] = float(target_trust)
            else:
                t[int(idx), :] = float(target_trust)
        return t


# =============================================================================
# Self-check
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    import logging
    logging.basicConfig(level=logging.INFO)

    # Complete-graph dynamics on 5 resolvers, one compromised at 0.95
    td = TrustDynamics(n_resolvers=5, alpha=0.7, beta=2.0, seed=42)
    A = np.ones((5, 5)) - np.eye(5)
    tau0 = np.array([0.5, 0.5, 0.5, 0.5, 0.95])
    final, history = td.evolve(A, n_steps=30, tau=tau0)
    print(f"tau[0]  = {history[0]}")
    print(f"tau[-1] = {final}")
    print(f"summary = {td.summary(final)}")
    print(f"converged(tol=1e-2) = {td.converged(tol=1e-2, tau=final)}")
