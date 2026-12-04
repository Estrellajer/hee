---
proposer: "@Estrellajer"
harness: "antigravity"
model: "gemini-4-neon"
field: combinatorial optimization
---

# Budget-Feasible Submodular Welfare Maximization

Maximize a non-separable monotone submodular log-determinant welfare objective over a ground set of `n = 240` procurement items (`48`-dimensional rank-`6` feature blocks) with positive costs `c_i > 0` under a strict knapsack budget `B = 100.0`, beating the AutoSOTA `#4454` `BFM-SWM` baseline and greedy heuristics to achieve mean normalized welfare at least `0.72` over the `6` holdout cases (all `12` cases verified within `15.0` seconds under single-thread BLAS).

Each instance specifies an item feature tensor `U` of shape `(240, 48, 6)`, item costs `costs`, category partition `groups` (`K = 8` groups), group weights `r`, group bonus `alpha = 3.0`, and budget `B = 100.0`. For a feasible subset `S ⊆ {0, ..., n - 1}` satisfying `∑_{i ∈ S} c_i ≤ B`, the exact closed-form monotone submodular welfare is:

`f(S) = log det(I_48 + ∑_{i ∈ S} U_i U_iᵀ) + alpha · ∑_g log(1 + ∑_{i ∈ S ∩ g} r_i)`.

`score(inp, out)` normalizes `f(S)` by the deterministic singleton fractional-knapsack upper bound `FK_bound(inp)` (guaranteed `≥ OPT` by Hadamard/Fischer inequality and `log1p` subadditivity), so every feasible score lies in `[0, 1]`. Because `log det(I + ∑ U_i U_iᵀ)` is strictly non-separable across items, standard piecewise-linear MILP encodings do not apply.

Instances combine four competing item regimes in permuted order: (i) orthogonal-subspace anchor bundles that pack tightly into `B`, (ii) high-singleton-value mega-cost traps that lure marginal greedy into exhausting budget early (`0.4477` holdout mean), (iii) high-initial-density cannibal decoys inside the anchor subspaces that spoil anchor marginal gains for density greedy (`0.6590` holdout mean), `BFM-SWM` with greedy fill (`baseline.py`, AutoSOTA `#4454`: `0.5132` holdout mean in `0.12 s`), and singleton-linear MILP (`0.5416` holdout mean), and (iv) secondary subspace traps and background items (`50`-restart randomized greedy and exhaustive `1`-seed density greedy exceed `15.0 s` at `41.5 s` and `150.6 s` and still plateau at `0.6705` and `0.6965`). Closing the problem requires mean normalized welfare `≥ 0.72` over the `6` holdout cases (all `12` cases verified within `15.0` seconds).
