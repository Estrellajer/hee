import numpy as np

FORMALIZER = "@Estrellajer"
HARNESS = "antigravity"
MODEL = "gemini-4-neon"

EPS = 1e-12
MIV_TOL = 1e-10
PROP1_REL_TOL = 1e-12


def normalize_by_miv(val):
    arr = np.asarray(val, dtype=np.float64)
    maxima = arr.max(axis=1)
    out = arr.copy()
    positive = maxima > EPS
    out[positive, :] = out[positive, :] / maxima[positive, None]
    return out


def algorithm1_miv(val):
    """Exact NumPy port of AutoSOTA #0310 Algorithm 1 with MIV normalization."""
    w = normalize_by_miv(val)
    n, m = w.shape
    owner = np.empty(m, dtype=np.int64)
    r = np.full(n, -1, dtype=np.int64)
    totals = np.zeros(n, dtype=np.float64)
    own_vals = np.zeros(n, dtype=np.float64)
    own_without_r = np.zeros(n, dtype=np.float64)
    c1 = float(n * n + n + 1)
    c2 = float(n * n)

    for t in range(m):
        wt = w[:, t]
        new_r = (r < 0) & (wt >= 1.0 - MIV_TOL)
        r[new_r] = t
        total_after = totals + wt
        no_r = r < 0
        x_base = np.where(
            no_r,
            1.0 / (1.0 + total_after),
            np.where(total_after > EPS, 1.0 / total_after, 0.0),
        )
        y_not_i = np.where(
            no_r,
            own_vals / (1.0 + total_after),
            np.where(total_after > EPS, np.where(r == t, own_vals, own_without_r) / total_after, 0.0),
        )
        y_get_i = np.where(
            no_r,
            (own_vals + wt) / (1.0 + total_after),
            np.where(total_after > EPS, np.where(r == t, own_vals, own_without_r + wt) / total_after, 0.0),
        )
        denom_no = c1 * x_base + c2 * y_not_i - 1.0
        p_no = np.where(denom_no > EPS, x_base / np.maximum(denom_no, EPS), np.inf)
        p_no = np.where((~no_r) & (total_after <= EPS), 0.0, p_no)

        denom_yes = c1 * x_base + c2 * y_get_i - 1.0
        p_yes = np.where(denom_yes > EPS, x_base / np.maximum(denom_yes, EPS), np.inf)
        p_yes = np.where((~no_r) & (total_after <= EPS), 0.0, p_yes)

        inf_no = np.isinf(p_no)
        n_inf = int(inf_no.sum())
        if n_inf == 0:
            cand_phi = float(p_no.sum()) - p_no + p_yes
        elif n_inf == 1:
            inf_idx = int(np.argmax(inf_no))
            cand_phi = np.full(n, np.inf, dtype=np.float64)
            cand_phi[inf_idx] = float(p_no[~inf_no].sum()) + p_yes[inf_idx]
        else:
            cand_phi = np.full(n, np.inf, dtype=np.float64)

        k_star = int(np.argmin(cand_phi))
        owner[t] = k_star
        totals += wt
        own_vals[k_star] += wt[k_star]
        if r[k_star] != t:
            own_without_r[k_star] += wt[k_star]
    return owner


def postprocess_welfare(val, owner, max_passes=150):
    """Exact PROP1-safe greedy best-improvement swap and one-way give post-processing."""
    n, m = val.shape
    owner = np.asarray(owner, dtype=np.int64).copy()
    targets = val.sum(axis=1) / float(n)
    own_val = np.bincount(owner, weights=val[owner, np.arange(m)], minlength=n)
    order_desc = np.argsort(-val, axis=1)

    def outside_max_without(i, remove_g=-1, add_g=-1):
        for g in order_desc[i]:
            gi = int(g)
            if gi == add_g:
                continue
            if gi == remove_g or owner[gi] != i:
                return float(val[i, gi])
        return 0.0

    pair_dirty = np.ones((n, n), dtype=bool)
    pair_best_delta = np.zeros((n, n), dtype=np.float64)
    pair_best_swap = [[None] * n for _ in range(n)]

    for _ in range(max_passes):
        best_delta = 0.0
        best_op = None
        agent_goods = [np.where(owner == i)[0] for i in range(n)]

        cur_v = val[owner, np.arange(m)]
        give_deltas = val - cur_v[None, :]
        give_deltas[owner, np.arange(m)] = -np.inf
        gj_idx, gg_idx = np.where(give_deltas > 0.0)
        if len(gg_idx) > 0:
            gd = give_deltas[gj_idx, gg_idx]
            perm = np.argsort(-gd)
            for idx in perm:
                delta = float(gd[idx])
                if delta <= best_delta:
                    break
                g = int(gg_idx[idx])
                j = int(gj_idx[idx])
                i = int(owner[g])
                new_own_i = own_val[i] - val[i, g]
                out_i = outside_max_without(i, remove_g=g)
                if targets[i] <= EPS or new_own_i + out_i >= (1.0 - PROP1_REL_TOL) * targets[i]:
                    best_delta = delta
                    best_op = (0, g, i, j)
                    break

        for i in range(n):
            gi_arr = agent_goods[i]
            if len(gi_arr) == 0:
                continue
            for j in range(i + 1, n):
                gj_arr = agent_goods[j]
                if len(gj_arr) == 0:
                    continue
                if pair_dirty[i, j]:
                    di = val[j, gi_arr] - val[i, gi_arr]
                    dj = val[i, gj_arr] - val[j, gj_arr]
                    dmat = di[:, None] + dj[None, :]
                    p_best = 0.0
                    p_op = None
                    if float(dmat.max()) > 0.0:
                        r_idx, c_idx = np.where(dmat > 0.0)
                        vals = dmat[r_idx, c_idx]
                        perm = np.argsort(-vals)
                        for idx in perm:
                            delta = float(vals[idx])
                            gi = int(gi_arr[r_idx[idx]])
                            gj = int(gj_arr[c_idx[idx]])
                            new_own_i = own_val[i] - val[i, gi] + val[i, gj]
                            if targets[i] > EPS:
                                out_i = outside_max_without(i, remove_g=gi, add_g=gj)
                                if new_own_i + out_i < (1.0 - PROP1_REL_TOL) * targets[i]:
                                    continue
                            new_own_j = own_val[j] - val[j, gj] + val[j, gi]
                            if targets[j] > EPS:
                                out_j = outside_max_without(j, remove_g=gj, add_g=gi)
                                if new_own_j + out_j < (1.0 - PROP1_REL_TOL) * targets[j]:
                                    continue
                            p_best = delta
                            p_op = (1, gi, gj, i, j)
                            break
                    pair_best_delta[i, j] = p_best
                    pair_best_swap[i][j] = p_op
                    pair_dirty[i, j] = False
                if pair_best_delta[i, j] > best_delta:
                    best_delta = pair_best_delta[i, j]
                    best_op = pair_best_swap[i][j]

        if best_op is None:
            break
        if best_op[0] == 0:
            _, g, i, j = best_op
            owner[g] = j
            own_val[i] -= val[i, g]
            own_val[j] += val[j, g]
            pair_dirty[i, :] = True
            pair_dirty[:, i] = True
            pair_dirty[j, :] = True
            pair_dirty[:, j] = True
        else:
            _, gi, gj, i, j = best_op
            owner[gi] = j
            owner[gj] = i
            own_val[i] += val[i, gj] - val[i, gi]
            own_val[j] += val[j, gi] - val[j, gj]
            pair_dirty[i, :] = True
            pair_dirty[:, i] = True
            pair_dirty[j, :] = True
            pair_dirty[:, j] = True

    return owner


def solve(inp):
    val = np.asarray(inp["V"], dtype=np.float64)
    owner = algorithm1_miv(val)
    owner = postprocess_welfare(val, owner, max_passes=150)
    return {"alloc": owner}
