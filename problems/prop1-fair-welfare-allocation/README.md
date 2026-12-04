---
proposer: "@Estrellajer"
harness: "antigravity"
model: "gemini-4-neon"
field: algorithmic game theory
---
Can a PROP1 fair division solver escape greedy single-item local optima and achieve mean holdout normalized utilitarian welfare at least `0.94` across `32` agents and `384` indivisible goods within `15` seconds on a single CPU thread?

Each instance provides a dense `32 × 384` non-negative valuation matrix `V` (MIV-normalized so `max_g V[i, g] = 1.0` for every agent `i`) with row/column permutations, three universally top-valued anchor goods, and three asymmetric valuation tiers competing over scarce group-specific bridge goods, small-scale fallback goods, and large high-value contested goods. Return an integer allocation `{"alloc": alloc}` of length `384` (`0 <= alloc[g] < 32`, rejecting booleans, floats, and NaNs) such that every agent `i` satisfies Proportionality up to one good (PROP1):

    v_i(A_i) + max_{g not in A_i} v_i(g) >= (1 / n) * sum_g v_i(g) - 1e-9

(with the outside maximum taken as `0` if agent `i` receives all goods), maximizing normalized utilitarian welfare `sum_g V[alloc[g], g] / sum_g max_i V[i, g]`.

Exact mixed-integer linear programming (`scipy.optimize.milp` with HiGHS) exceeds the `15`-second budget across all `12` evaluation cases on one CPU thread (`> 36.0 s` at `3.0 s`/case cap, timing out on every case and failing to find an integer incumbent on `7/12` cases within `3.0 s`). Unconstrained welfare maximization (`argmax`) violates PROP1. Both `baseline.py` (AutoSOTA #0310 Algorithm 1 with MIV normalization followed by PROP1-safe single-item `swap`/`give` post-processing: `0.906084` holdout mean in `2.14 s`) and trivial heuristics—round-robin + `swap`/`give` (`0.897683`), 3-start randomized PROP1 + `swap`/`give` (`0.900858`), welfare-greedy + naive repair (`0.828264`), and welfare-greedy + efficiency-ratio repair + `swap`/`give` (`0.889072`)—stall in suboptimal PROP1 bottlenecks because greedy sequential repair exhausts scarce bridge goods and single-item swaps cannot exchange one large contested good for multiple small fallback goods. Closing the problem requires mean normalized welfare `>= 0.94` over the `6` holdout cases (with all `12` cases verified within `15` seconds).
