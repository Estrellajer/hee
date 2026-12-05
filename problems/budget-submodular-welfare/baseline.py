import math
import numpy as np

FORMALIZER = "@Estrellajer"
HARNESS = "antigravity"
MODEL = "gemini-4-neon"


def _all_marginal_gains(U, groups, r, alpha_obj, m_inv, grp_sum):
    k_rank = U.shape[2]
    mu = np.einsum("de,nek->ndk", m_inv, U)
    gram = np.eye(k_rank, dtype=np.float64)[None, :, :] + np.einsum("ndk,ndl->nkl", U, mu)
    _, dg = np.linalg.slogdet(gram)
    base_log = np.log1p(grp_sum[groups])
    new_log = np.log1p(grp_sum[groups] + r)
    dg = dg + alpha_obj * (new_log - base_log)
    return dg


def _single_marginal_gain(u_i, m_inv, grp_val, r_i, alpha_obj):
    k_rank = u_i.shape[1]
    gram = np.eye(k_rank, dtype=np.float64) + u_i.T @ (m_inv @ u_i)
    _, ld = np.linalg.slogdet(gram)
    return float(ld) + float(alpha_obj * (math.log1p(grp_val + r_i) - math.log1p(grp_val)))


def _update_inv(m_inv, u_i):
    k_rank = u_i.shape[1]
    v = m_inv @ u_i
    s_mat = np.eye(k_rank, dtype=np.float64) + u_i.T @ v
    return m_inv - v @ np.linalg.solve(s_mat, v.T)


def solve(inp):
    """AutoSOTA #4454 BFM-SWM threshold/price selection + greedy remaining-budget fill."""
    U = np.asarray(inp["U"], dtype=np.float64)
    costs = np.asarray(inp["costs"], dtype=np.float64)
    groups = np.asarray(inp["groups"], dtype=np.int64)
    r = np.asarray(inp["r"], dtype=np.float64)
    budget = float(inp["budget"])
    alpha_obj = float(inp["alpha"])
    n_groups = int(inp["n_groups"])
    n, dim, k_rank = U.shape

    eye_d = np.eye(dim, dtype=np.float64)
    zero_grp = np.zeros(n_groups, dtype=np.float64)
    singletons = _all_marginal_gains(U, groups, r, alpha_obj, eye_d, zero_grp)

    active_mask = costs <= budget + 1e-12
    active = [int(i) for i in np.argsort(-singletons) if active_mask[i]]
    pi = np.full(n, budget, dtype=np.float64)

    alpha = 1.0 + math.sqrt(6.0) / 2.0
    beta = 3.0
    eps = 0.1
    p_t = eps / alpha

    s_prev_sel = []
    s_prev_rev = 0.0
    s_prev_price = 0.0
    a_u_sel = []
    a_u_rev = 0.0
    a_u_price = 0.0
    a_u_cost = 0.0
    candidate_sets = []

    prev_set = set()
    au_set = set()

    while active:
        p_t = alpha * p_t
        curr_sel = []
        curr_m_inv = eye_d.copy()
        curr_grp = np.zeros(n_groups, dtype=np.float64)
        curr_rev = 0.0
        curr_price = 0.0
        curr_cost = 0.0
        curr_set = set()

        next_active = []
        for idx_pos, u in enumerate(active):
            if u in prev_set or u in au_set:
                next_active.append(u)
                continue
            g_u = int(groups[u])
            mg = _single_marginal_gain(U[u], curr_m_inv, float(curr_grp[g_u]), float(r[u]), alpha_obj)
            cand_pi = mg / (beta + p_t / budget)
            if cand_pi < pi[u]:
                pi[u] = cand_pi

            if costs[u] <= pi[u]:
                if (curr_rev + mg) - (curr_price + pi[u]) > p_t:
                    a_u_sel = [u]
                    a_u_rev = float(singletons[u])
                    a_u_price = float(pi[u])
                    a_u_cost = float(costs[u])
                    au_set = {u}
                    next_active.extend(active[idx_pos:])
                    break
                if curr_cost + costs[u] <= budget + 1e-12:
                    curr_sel.append(u)
                    curr_set.add(u)
                    curr_m_inv = _update_inv(curr_m_inv, U[u])
                    curr_grp[g_u] += float(r[u])
                    curr_rev += mg
                    curr_price += float(pi[u])
                    curr_cost += float(costs[u])
                next_active.append(u)
        active = next_active

        candidate_sets.append((list(s_prev_sel), s_prev_rev, s_prev_price))
        candidate_sets.append((list(curr_sel), curr_rev, curr_price))

        if all((u in prev_set or u in curr_set or u in au_set) for u in active):
            break
        s_prev_sel = curr_sel
        s_prev_rev = curr_rev
        s_prev_price = curr_price
        prev_set = curr_set

    best_net = -1e18
    s_star = []
    for s_list, s_rev, s_price in candidate_sets:
        if sum(float(costs[i]) for i in s_list) <= budget + 1e-12 and (s_rev - s_price) > best_net:
            best_net = s_rev - s_price
            s_star = s_list
    if a_u_cost <= budget + 1e-12 and (a_u_rev - a_u_price) > best_net:
        s_star = list(a_u_sel)

    # ALGO-02 post-processing: greedy fill remaining budget by descending marginal_gain / cost.
    star_cost = sum(float(costs[i]) for i in s_star)
    rem = budget - star_cost
    if rem > 1e-12:
        star_set = set(s_star)
        if s_star:
            u_sel = U[s_star]
            m_star = eye_d + np.einsum("ndk,nek->de", u_sel, u_sel)
            m_inv = np.linalg.inv(m_star)
            grp_sum = np.bincount(groups[s_star], weights=r[s_star], minlength=n_groups)
        else:
            m_inv = eye_d.copy()
            grp_sum = zero_grp.copy()
        mgs = _all_marginal_gains(U, groups, r, alpha_obj, m_inv, grp_sum)
        cands = [
            (float(mgs[u] / costs[u]), u)
            for u in range(n)
            if u not in star_set and costs[u] <= rem + 1e-12 and mgs[u] > 0.0
        ]
        cands.sort(reverse=True)
        for _, u in cands:
            if float(costs[u]) <= rem + 1e-12:
                s_star.append(u)
                rem -= float(costs[u])

    return {"selected": s_star}
