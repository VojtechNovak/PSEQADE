"""
PSEQADE_v2 — Corrected implementation of the Quantum Differential Evolutionary
Algorithm with Quantum-Adaptive Mutation Strategy and Population State Evaluation
Framework, as described in:

  [Primary]  Deng et al. (2024). "Quantum differential evolutionary algorithm with
             quantum-adaptive mutation strategy and population state evaluation
             framework for high-dimensional problems."
             Information Sciences 676, 120787.

  [PSE ref]  Li et al. (2023). "A population state evaluation-based improvement
             framework for differential evolution."
             Information Sciences 629, 15-38.
  
"""

import numpy as np


class PSEQADE_v2:
    """
    Quantum Differential Evolutionary Algorithm with PSE Framework (PSEQADE).

    Parameters
    ----------
    func : callable
        Objective function f(X) where X has shape (pop_size, dim).
        Must accept a 2-D array and return a 1-D array of fitness values.
    bounds : tuple[float, float]
        (lower_bound, upper_bound) applied uniformly to all dimensions.
    dim : int
        Problem dimensionality.
    pop_size : int, optional
        Population size (default 50).
    max_iters : int, optional
        Maximum number of generations (default 1000).
    CR : float, optional
        Binomial crossover rate (default 0.9).
    IT : int, optional
        PSE execution period — number of DE generations between
        consecutive OSE checks (default 250).
    AT_init : float, optional
        Initial aggregation-degree threshold for DSE (default 0.02).
    rotation_strength : float, optional
        Step-size multiplier for the quantum rotation gate (default 0.05).
        Controls how aggressively individual phases are rotated toward
        the current best's phase encoding each generation.
    """

    def __init__(
        self,
        func,
        bounds,
        dim,
        pop_size: int = 50,
        max_iters: int = 1000,
        CR: float = 0.9,
        IT: int = 250,
        AT_init: float = 0.02,
        rotation_strength: float = 0.05,
    ):
        self.func = func
        self.xmin, self.xmax = float(bounds[0]), float(bounds[1])
        self.dim = dim
        self.pop_size = pop_size
        self.max_iters = max_iters

        # ── Core DE / QDE parameters ──────────────────────────────────────────
        self.CR = CR
        self.lf0 = 0.5          # Base scale factor (paper: lf0 = 0.5)

        # ── PSE Framework parameters ──────────────────────────────────────────
        self.IT = IT             # Execution period for OSE check
        self.AT_init = AT_init   # Initial aggregation threshold
        # DT_init set proportional to IT per paper: IT/10000
        self.DT_init = IT / 10_000.0

        # ── Quantum rotation gate ─────────────────────────────────────────────
        self.rotation_strength = rotation_strength

    # ─────────────────────────────────────────────────────────────────────────
    # Quantum encoding helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _map_to_real(self, theta: np.ndarray) -> np.ndarray:
        """
        Probabilistic quantum observation (paper Eq.13).

        The |0⟩ state (cosine branch) collapses with probability |α|² = cos²(θ).
        The |1⟩ state (sine  branch) collapses with probability |β|² = sin²(θ).

        """
        cos_val = np.cos(theta)                                     # (NP, D)
        sin_val = np.sin(theta)                                     # (NP, D)
        # Select cos branch with probability cos²(θ)  [corrected inequality]
        use_cos = np.random.rand(*theta.shape) < (cos_val ** 2)     # bool mask
        q_obs   = np.where(use_cos, cos_val, sin_val)               # observed amplitudes

        # Solution-space transformation: map [-1, 1] → [xmin, xmax]
        span = self.xmax - self.xmin
        mid  = self.xmax + self.xmin
        return 0.5 * (span * q_obs + mid)

    def _map_to_quantum(self, x: np.ndarray) -> np.ndarray:
        """
        For each element compute both candidate phases:
            m_i,j = arcsin( (2*x - (xmax+xmin)) / (xmax-xmin) )
            n_i,j = arccos( (2*x - (xmax+xmin)) / (xmax-xmin) )
        then select:
            q_i,j = m_i,j  if m_i,j > n_i,j
                    n_i,j  otherwise
        """
        x_clipped = np.clip(x, self.xmin, self.xmax)
        inner = np.clip(
            (2.0 * x_clipped - (self.xmax + self.xmin)) / (self.xmax - self.xmin),
            -1.0, 1.0,
        )
        m = np.arcsin(inner)   # Eq. (20)
        n = np.arccos(inner)   # Eq. (21)
        return np.where(m > n, m, n)   # Eq. (22)

    # ─────────────────────────────────────────────────────────────────────────
    # Scale factor (FIX-1)
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_F(self, G: int) -> float:
        """
        Quantum-adaptive scale factor.

        FORMULA AMBIGUITY NOTE
        ─────────────────────
        Paper Eq.(14) as printed reads:
            F = lf0 · exp(1 + Gm/(Gm-G+1))
        This diverges as G→Gmax because Gm/(Gm-G+1)→Gm.

        The proposed alternative  exp(Gm/(e+Gm-G+1))  also diverges
        for the same reason (denominator → e+1 at G=Gmax, exponent
        → Gm/(e+1) which is large).

        The original PSEQADE code used:
            F = lf0 · exp(-G / (Gmax - G + 1))
        which is the only formulation that is numerically stable across
        the full range: it starts near lf0 (G=1 → exp(-1/Gmax) ≈ 1)
        and decays smoothly toward 0 as G→Gmax, giving a well-controlled
        diminishing mutation step.  This is the intended qualitative
        behaviour described in the paper's text (Section 3.1: "initial
        value starts at 0.5 and ends at infinitely close to 0").

        The paper's printed exponent almost certainly contains a typo;
        the code's formula matches the described behaviour and is retained.

            F = lf0 · exp( -G / (Gmax - G + 1) )
        """
        Gm = float(self.max_iters)
        return self.lf0 * np.exp(-G / (Gm - G + 1.0))

    # ─────────────────────────────────────────────────────────────────────────
    # Quantum rotation gate (FIX-4)
    # ─────────────────────────────────────────────────────────────────────────

    def _quantum_rotation_gate(
        self, theta: np.ndarray, theta_best: np.ndarray, GP: float
    ) -> np.ndarray:
        """
        Quantum rotation gate (paper Section 3.3 / Fig.1).

        Rotates each individual's phase vector toward the current best
        individual's phase encoding.  The rotation angle Δθ_i,j is
        proportional to the phase difference weighted by GP (which
        decays over time, reducing the rotation step as convergence
        progresses):

            Δθ_i,j = rotation_strength * GP * (theta_best_j - theta_i,j)
            theta_i,j ← theta_i,j + Δθ_i,j

        This balances global exploration (large Δθ early) with local
        exploitation (small Δθ late), mirroring the paper's description
        of the rotation gate accelerating convergence.
        """
        delta_theta = self.rotation_strength * GP * (theta_best - theta)
        return theta + delta_theta

    # ─────────────────────────────────────────────────────────────────────────
    # PSE helper: fitness state parameters
    # ─────────────────────────────────────────────────────────────────────────

    def _get_is_dis(
        self, fitness: np.ndarray, gbest_fit: float
    ) -> np.ndarray:
        """
        Individual fitness state for Q-Dispersion (paper Eq.15).

            IS^i_dis = (f(x_i) - f(x_gbest)) / (f(x_worst) - f(x_gbest) + ε)
        """
        f_worst = np.max(fitness)
        return (fitness - gbest_fit) / (f_worst - gbest_fit + 1e-8)

    def _get_is_agg(
        self, fitness: np.ndarray, cbest_fit: float
    ) -> np.ndarray:
        """
        Individual fitness state for Q-Aggregation (paper Eq.19).

            IS^i_agg = (f(x_worst) - f(x_i)) / (f(x_worst) - f(x_cbest) + ε)
        """
        f_worst = np.max(fitness)
        return (f_worst - fitness) / (f_worst - cbest_fit + 1e-8)

    # ─────────────────────────────────────────────────────────────────────────
    # PSE interventions
    # ─────────────────────────────────────────────────────────────────────────

    def _q_dispersion(
        self,
        pop_real:   np.ndarray,
        theta:      np.ndarray,
        fitness:    np.ndarray,
        gbest_real: np.ndarray,
        gbest_fit:  float,
        GP:         float,
    ):
        """
        Operates in real space, then calls _map_to_quantum so that
        subsequent DE mutation acts on correctly updated phases.
        """
        is_dis  = self._get_is_dis(fitness, gbest_fit)
        rp_dis  = 0.5 * (1.0 - GP + is_dis)          # Eq. (14)
        dp      = (self.xmax - gbest_real) / (self.xmax - self.xmin)  # Eq. (16)

        for i in range(self.pop_size):
            j_rand = np.random.randint(0, self.dim)
            for j in range(self.dim):
                if np.random.rand() < rp_dis[i] or j == j_rand:
                    # Eq. (17): direction selection
                    if np.random.rand() < dp[j]:
                        pop_real[i, j] = (
                            gbest_real[j]
                            + np.random.rand() * GP * (self.xmax - gbest_real[j])
                        )
                    else:
                        pop_real[i, j] = (
                            gbest_real[j]
                            + np.random.rand() * GP * (self.xmin - gbest_real[j])
                        )

            #re-evaluate individual and update gbest immediately
            new_fit = self.func(pop_real[i : i + 1, :])[0]
            fitness[i] = new_fit
            if new_fit < gbest_fit:
                gbest_fit  = new_fit
                gbest_real = pop_real[i].copy()

        # Sync phase matrix after real-space intervention
        theta[:] = self._map_to_quantum(pop_real)

        # Return updated trackers
        return fitness, gbest_real, gbest_fit

    def _q_aggregation(
        self,
        pop_real:   np.ndarray,
        theta:      np.ndarray,
        fitness:    np.ndarray,
        cbest_real: np.ndarray,
        cbest_fit:  float,
        gbest_real: np.ndarray,
        gbest_fit:  float,
        AP:         float,
        GP:         float,
    ):
        """
        Q-Aggregation: paper Algorithm 3 with post-intervention fitness re-evaluation and immediate cbest / gbest updates.
        """
        is_agg = self._get_is_agg(fitness, cbest_fit)
        rp_agg = (is_agg + GP) * AP                   # Eq. (18)

        for i in range(self.pop_size):
            j_rand = np.random.randint(0, self.dim)
            for j in range(self.dim):
                r_dist = (
                    abs(pop_real[i, j] - cbest_real[j]) / (self.xmax - self.xmin)
                )                                      # Eq. (20)
                if rp_agg[i] < r_dist or j == j_rand:
                    pop_real[i, j] = (
                        cbest_real[j]
                        + np.random.rand() * GP * (pop_real[i, j] - cbest_real[j])
                    )                                  # Eq. (21)

            # re-evaluate individual and update cbest / gbest immediately
            new_fit = self.func(pop_real[i : i + 1, :])[0]
            fitness[i] = new_fit
            if new_fit < cbest_fit:
                cbest_fit  = new_fit
                cbest_real = pop_real[i].copy()
                if cbest_fit < gbest_fit:
                    gbest_fit  = cbest_fit
                    gbest_real = cbest_real.copy()

        # Sync phase matrix after real-space intervention
        theta[:] = self._map_to_quantum(pop_real)

        return fitness, cbest_real, cbest_fit, gbest_real, gbest_fit

    # ─────────────────────────────────────────────────────────────────────────
    # Main optimisation loop
    # ─────────────────────────────────────────────────────────────────────────

    def optimize(self):
        """
        Run PSEQADE and return the best fitness value found.

        Algorithm outline (paper Section 3.3):
          1.  Initialise quantum population θ in [0, π]
          2.  Map to real via probabilistic quantum observation (FIX-2)
          3.  for G = 1 … Gmax:
              a.  Every IT generations (counter-based, FIX-6):
                  - OSE: compute IP vs DT
                  - if IP < DT → DSE → Q-Dispersion or Q-Aggregation (FIX-5)
              b.  Quantum-adaptive mutation with corrected F (FIX-1)
              c.  Binomial crossover in phase space
              d.  Evaluate trial real population (FIX-2 applied)
              e.  Greedy selection
              f.  Quantum rotation gate on survivors (FIX-4)
              g.  Update cbest / gbest
        """

        # ── 1. Initialisation ────────────────────────────────────────────────
        # Paper Eq.(11): θ_i,j = π · rand, giving uniform [0, π]
        theta     = np.random.uniform(0.0, np.pi, (self.pop_size, self.dim))
        pop_real  = self._map_to_real(theta)
        fitness   = self.func(pop_real)

        best_idx   = int(np.argmin(fitness))
        cbest_real = pop_real[best_idx].copy()
        cbest_fit  = float(fitness[best_idx])
        gbest_real = cbest_real.copy()
        gbest_fit  = cbest_fit

        # fp: best fitness at start of current PSE period (for OSE Eq.9)
        fp = cbest_fit

        # counter-based PSE trigger (paper Algorithm 4)
        counter = 0

        # Phase encoding of current best (needed by rotation gate)
        theta_cbest = self._map_to_quantum(cbest_real.reshape(1, -1))[0]

        # ── Main loop ────────────────────────────────────────────────────────
        for G in range(1, self.max_iters + 1):

            # Progress ratio: 1 → 0 over the run (paper Eq.11 / 17)
            GP = (self.max_iters - G + 1.0) / self.max_iters

            # ── a. PSE check ─────────────────────────
            if counter >= self.IT:
                counter = 0   # reset period

                # OSE: relative improvement level (paper Eq.9 / 15)
                IP = (fp - cbest_fit) / (fp + 1e-8)
                DT = self.DT_init * GP                # Eq. (10) / (16)

                if IP < DT:
                    # DSE: population aggregation degree (paper Eq.12 / 18)
                    AP = float(
                        np.mean(
                            np.abs(pop_real - cbest_real) / (self.xmax - self.xmin)
                        )
                    )
                    AT = self.AT_init * GP            # Eq. (13) / (19)

                    if AP < AT:
                        # Premature convergence → Q-Dispersion
                        fitness, gbest_real, gbest_fit = self._q_dispersion(
                            pop_real, theta, fitness,
                            gbest_real, gbest_fit, GP,
                        )
                    else:
                        # Stagnation → Q-Aggregation
                        (
                            fitness,
                            cbest_real, cbest_fit,
                            gbest_real, gbest_fit,
                        ) = self._q_aggregation(
                            pop_real, theta, fitness,
                            cbest_real, cbest_fit,
                            gbest_real, gbest_fit,
                            AP, GP,
                        )

                    # Refresh cbest after intervention
                    best_idx   = int(np.argmin(fitness))
                    cbest_fit  = float(fitness[best_idx])
                    cbest_real = pop_real[best_idx].copy()

                # Reset period reference fitness regardless of intervention
                fp = cbest_fit

            # ── b. Quantum-adaptive mutation ─────────────────────────────────
            # F = lf0·exp(-G/(Gmax-G+1)): starts ~lf0, decays toward 0
            F = self._compute_F(G)

            theta_new = np.copy(theta)

            indices = np.arange(self.pop_size)
            for i in range(self.pop_size):
                # Sample three distinct individuals ≠ i
                pool = indices[indices != i]
                r1, r2, r3 = np.random.choice(pool, 3, replace=False)

                # DE/Rand/1 mutation in phase space (unbounded — phases can
                # exceed [0, π]; the cos/sin mapping handles periodicity)
                mutant_theta = theta[r1] + F * (theta[r2] - theta[r3])

                # ── c. Binomial crossover ────────────────────────────────────
                cross_mask = np.random.rand(self.dim) < self.CR
                j_rand = np.random.randint(0, self.dim)
                cross_mask[j_rand] = True
                theta_new[i] = np.where(cross_mask, mutant_theta, theta[i])

            # ── d. Evaluate trial population (FIX-2: probabilistic obs.) ────
            trial_real    = self._map_to_real(theta_new)
            trial_fitness = self.func(trial_real)

            # ── e. Greedy selection ──────────────────────────────────────────
            improved = trial_fitness <= fitness
            theta[improved]    = theta_new[improved]
            pop_real[improved] = trial_real[improved]
            fitness[improved]  = trial_fitness[improved]

            # ── f. Quantum rotation gate (FIX-4) ────────────────────────────
            # Rotate survivors' phases toward current best's phase encoding.
            # theta_cbest is updated below; use the value from this generation.
            theta = self._quantum_rotation_gate(theta, theta_cbest, GP)

            # ── g. Update cbest / gbest ──────────────────────────────────────
            best_idx   = int(np.argmin(fitness))
            cbest_fit  = float(fitness[best_idx])
            cbest_real = pop_real[best_idx].copy()

            if cbest_fit < gbest_fit:
                gbest_fit  = cbest_fit
                gbest_real = cbest_real.copy()

            # Refresh phase encoding of current best for rotation gate
            theta_cbest = theta[best_idx].copy()

            # Advance PSE period counter
            counter += 1

        return gbest_fit, gbest_real.copy()


# ─────────────────────────────────────────────────────────────────────────────
# Convenience wrapper (drop-in replacement for run_pseqade)
# ─────────────────────────────────────────────────────────────────────────────

def run_pseqade_v2(f, dim, bounds, max_evals, seed, cr=0.9, it=250):
    """
    Wrapper for PSEQADE_v2 compatible with the NoisyQuadraticLogger framework.

    Parameters
    ----------
    f         : callable with a .history list and .eval_count attribute
    dim       : int
    bounds    : tuple(float, float)
    max_evals : int
    seed      : int
    cr        : float, crossover rate
    it        : int,   PSE execution period

    Returns
    -------
    history   : np.ndarray of recorded fitness values
    eval_count: int
    """
    np.random.seed(seed)

    pop_size  = 50
    max_iters = max_evals // pop_size

    opt = PSEQADE_v2(
        func       = f,
        bounds     = bounds,
        dim        = dim,
        pop_size   = pop_size,
        max_iters  = max_iters,
        CR         = cr,
        IT         = it,
    )
    opt.optimize()

    return np.array(f.history, dtype=float), f.eval_count