import json
import math
import os


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad(xs, med=None):
    if not xs:
        return 0.0
    if med is None:
        med = median(xs)
    return median([abs(x - med) for x in xs])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def wmedian(vals, wts):
    pairs = sorted(zip(vals, wts))
    tot = sum(wts)
    if tot <= 0:
        return median(vals)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= 0.5 * tot:
            return v
    return pairs[-1][0]


def solve_lin(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= d
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def solve3(A, b):
    return solve_lin(A, b)


def classify(t_all, v_all):
    n = len(t_all)
    if n == 0:
        return "insufficient_data", None
    order = sorted(range(n), key=lambda i: t_all[i])
    t = [float(t_all[i]) for i in order]
    y = [math.log(max(float(v_all[i]), 1e-12)) for i in order]

    # ---- inactive floor exclusion -------------------------------------
    ys = sorted(y)
    thr_floor = None
    if n >= 8:
        best_gap = 0.0
        best_i = None
        hi = int(0.8 * n)
        for i in range(1, max(2, hi)):
            g = ys[i] - ys[i - 1]
            if g > best_gap:
                best_gap = g
                best_i = i
        if best_i is not None and best_gap >= 0.9:
            thr_floor = 0.5 * (ys[best_i - 1] + ys[best_i])
    if thr_floor is None:
        act = list(range(n))
    else:
        act = [i for i in range(n) if y[i] > thr_floor]
        if len(act) < 4:
            act = list(range(n))
    ta = [t[i] for i in act]
    ya = [y[i] for i in act]

    # ---- rules A and B -------------------------------------------------
    if len(ta) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- glitch removal (shape only) ----------------------------------
    m = len(ta)
    glitch = [False] * m
    for i in range(m):
        neigh = []
        j = i - 1
        while j >= 0 and ta[i] - ta[j] <= 5.0 and len(neigh) < 14:
            neigh.append(ya[j])
            j -= 1
        j = i + 1
        while j < m and ta[j] - ta[i] <= 5.0 and len(neigh) < 20:
            neigh.append(ya[j])
            j += 1
        if len(neigh) >= 3:
            srt = sorted(neigh)
            nn = len(srt)
            med = srt[nn // 2] if nn % 2 else 0.5 * (srt[nn // 2 - 1] + srt[nn // 2])
            q25 = srt[int(0.25 * (nn - 1))]
            q75 = srt[int(0.75 * (nn - 1))]
            sc = (q75 - q25) / 1.349
            lim = max(0.7, 6.0 * sc + 0.25)
            prev_ok = i == 0 or abs(ya[i - 1] - med) < 0.4
            next_ok = i == m - 1 or abs(ya[i + 1] - med) < 0.4
            if abs(ya[i] - med) > lim and prev_ok and next_ok:
                glitch[i] = True

    # ---- restart transient removal (shape only) -----------------------
    transient = [False] * m
    for i in range(1, m):
        if ta[i] - ta[i - 1] >= 7.0:
            ref_pts = [ya[j] for j in range(i, m) if 2.0 < ta[j] - ta[i] <= 16.0]
            if len(ref_pts) >= 3:
                ref = median(ref_pts)
                cnt = 0
                for j in range(i, m):
                    if ta[j] - ta[i] > 3.0 or cnt >= 3:
                        break
                    if abs(ya[j] - ref) > 0.35:
                        transient[j] = True
                        cnt += 1
                    else:
                        break

    ts = []
    ys2 = []
    for i in range(m):
        if not glitch[i] and not transient[i]:
            ts.append(ta[i])
            ys2.append(ya[i])
    if len(ts) < 10:
        ts, ys2 = ta[:], ya[:]

    # ---- recurring operating-level removal ----------------------------
    ys2, levels_changed = remove_operating_levels(ts, ys2)

    # ---- binning: equal-count bins ------------------------------------
    span = ts[-1] - ts[0]
    n_shape = len(ts)
    B_target = min(40, max(8, n_shape // 4))
    per = max(1, (n_shape + B_target - 1) // B_target)
    bt = []
    by = []
    bw = []
    chunk_t = []
    chunk_y = []
    for idx in range(n_shape):
        if chunk_t and (len(chunk_t) >= per or ts[idx] - ts[idx - 1] > 10.0):
            bt.append(median(chunk_t))
            by.append(quantile(chunk_y, 0.85))
            bw.append(float(len(chunk_t)))
            chunk_t = []
            chunk_y = []
        chunk_t.append(ts[idx])
        chunk_y.append(ys2[idx])
    if chunk_t:
        bt.append(median(chunk_t))
        by.append(quantile(chunk_y, 0.85))
        bw.append(float(len(chunk_t)))
    width = span / max(len(bt), 1)
    B = len(bt)
    if B < 4:
        return "no_change", None

    diffs = []
    for i in range(1, B):
        if bt[i] - bt[i - 1] <= 2.5 * width:
            diffs.append(by[i] - by[i - 1])
    noise = 1.4826 * mad(diffs) / math.sqrt(2.0) if diffs else 0.05
    noise = max(noise, 0.015)
    thr = min(0.5, max(0.13, 2.2 * noise))

    # prefix sums for weighted LS on bins
    pw = [0.0]
    pwy = [0.0]
    pwyy = [0.0]
    for i in range(B):
        pw.append(pw[-1] + bw[i])
        pwy.append(pwy[-1] + bw[i] * by[i])
        pwyy.append(pwyy[-1] + bw[i] * by[i] * by[i])

    def seg_mean(a, b):
        w = pw[b] - pw[a]
        if w <= 0:
            return 0.0
        return (pwy[b] - pwy[a]) / w

    def seg_level(a, b):
        if b <= a:
            return 0.0
        return wmedian(by[a:b], bw[a:b])

    def seg_sse(a, b):
        w = pw[b] - pw[a]
        if w <= 0:
            return 0.0
        mu = seg_mean(a, b)
        return (pwyy[b] - pwyy[a]) - 2.0 * mu * (pwy[b] - pwy[a]) + mu * mu * w

    def readings_before(tau):
        c = 0
        first = None
        last = None
        for tt in ta:
            if tt < tau:
                c += 1
                if first is None:
                    first = tt
                last = tt
        sp = (last - first) if (first is not None and last is not None) else 0.0
        return c, sp

    def readings_from(tau):
        c = 0
        first = None
        last = None
        for tt in ta:
            if tt >= tau:
                c += 1
                if first is None:
                    first = tt
                last = tt
        sp = (last - first) if (first is not None and last is not None) else 0.0
        return c, sp

    def confirmed(tau):
        pc, ps = readings_before(tau)
        qc, qs = readings_from(tau)
        return pc >= 6 and ps >= 10.0 and qc >= 7 and qs >= 14.0

    def seg_scatter(a, b):
        if b - a < 2:
            return noise
        return max(1.4826 * mad(by[a:b]), 0.03)

    def sig_ok(effect, a, b, c, d):
        nb1 = max(b - a, 1)
        nb2 = max(d - c, 1)
        sc1 = seg_scatter(a, b)
        sc2 = seg_scatter(c, d)
        se = math.sqrt((1.25 * sc1) ** 2 / nb1 + (1.25 * sc2) ** 2 / nb2)
        return effect > max(thr, 3.5 * se)

    # ---- step and rise fits: continuous piecewise-linear models --------
    def fit_bins(basis_fn):
        # basis_fn(i) -> tuple of basis values; returns (sse, coef)
        m = len(basis_fn(0))
        A = [[0.0] * m for _ in range(m)]
        bb = [0.0] * m
        for i in range(B):
            basis = basis_fn(i)
            for r in range(m):
                bb[r] += bw[i] * basis[r] * by[i]
                for c in range(m):
                    A[r][c] += bw[i] * basis[r] * basis[c]
        coef = solve_lin(A, bb)
        if coef is None:
            return None
        sse = 0.0
        for i in range(B):
            basis = basis_fn(i)
            pred = sum(coef[r] * basis[r] for r in range(m))
            r = by[i] - pred
            sse += bw[i] * r * r
        return sse, coef

    best_step = None
    best_step_sse = None
    fallback_step = None
    best_rise = None  # (sse, k, post_slope, base)
    for k in range(1, B):
        pre = seg_level(0, k)
        post = seg_level(k, B)
        eff = post - pre
        if eff > 0 and (fallback_step is None or eff > fallback_step[0]):
            fallback_step = (eff, k, pre, post)
        if k < 2 or k > B - 2:
            continue
        if bt[k] - bt[0] < 8.0 or bt[-1] - bt[k] < 10.0:
            continue
        tau_k = bt[k]
        step_fit = fit_bins(lambda i, tau_k=tau_k, k=k: (1.0, min(bt[i], tau_k), 1.0 if i >= k else 0.0))
        if step_fit is not None and eff > 0 and sig_ok(eff, 0, k, k, B):
            sse_s, coef_s = step_fit
            if coef_s[2] > 0 and (best_step_sse is None or sse_s < best_step_sse):
                best_step_sse = sse_s
                best_step = (eff, k, pre, post)
        rise_fit = fit_bins(lambda i, tau_k=tau_k: (1.0, min(bt[i], tau_k), max(0.0, bt[i] - tau_k)))
        if rise_fit is not None:
            sse_r, coef_r = rise_fit
            if coef_r[2] > 0 and coef_r[2] > coef_r[1] + 0.001:
                if best_rise is None or sse_r < best_rise[0]:
                    best_rise = (sse_r, k, coef_r[2], coef_r[0])
    step_ok = best_step is not None
    if best_step is None:
        best_step = fallback_step
    rise_ok = False
    rise_tau = None
    rise_total = 0.0
    if best_rise is not None:
        _, k, slope, base = best_rise
        rise_tau = bt[k]
        rise_total = slope * (bt[-1] - rise_tau)
        post_bins = list(range(k, B))
        if len(post_bins) >= 3:
            t0 = bt[k]
            t1 = bt[-1]
            mid = [by[i] for i in post_bins if t0 + (t1 - t0) / 3.0 <= bt[i] < t0 + 2.0 * (t1 - t0) / 3.0]
            last = [by[i] for i in post_bins if bt[i] >= t0 + 2.0 * (t1 - t0) / 3.0]
            inc = (median(last) - median(mid)) if (mid and last) else 0.0
        else:
            inc = 0.0
        rise_ok = rise_total > thr and inc > max(0.4 * thr, 0.18 * rise_total)

    # ---- spike search ---------------------------------------------------
    spike = None  # (score, i, j, base, elev)
    for i in range(1, B):
        base = seg_level(0, i)
        for j in range(i + 1, B):
            mid = seg_level(i, j)
            elev = mid - base
            if elev <= thr:
                continue
            rec = seg_level(j, B)
            rec_diff = rec - base
            if rec_diff > max(0.8 * thr, 0.5 * elev):
                continue
            if rec_diff < -max(0.8 * thr, 0.5 * elev):
                continue
            # recovery segment must not itself be rising away
            if B - j >= 3 and bt[-1] - bt[j] >= 7.0:
                idx = list(range(j, B))
                sw = sum(bw[q] for q in idx)
                mt = sum(bw[q] * bt[q] for q in idx) / sw
                my = sum(bw[q] * by[q] for q in idx) / sw
                sxx = sum(bw[q] * (bt[q] - mt) ** 2 for q in idx)
                if sxx > 0:
                    sl = sum(bw[q] * (bt[q] - mt) * (by[q] - my) for q in idx) / sxx
                    if sl * (bt[-1] - bt[j]) > 0.5 * elev:
                        continue
            # interval must span at least ~2 days of readings
            if bt[j - 1] - bt[i] < 1.0 and (j - i) < 2:
                continue
            if B - j < 2 or bt[-1] - bt[j] + width < 7.0:
                continue
            score = elev - abs(rec_diff)
            if spike is None or score > spike[0]:
                spike = (score, i, j, base, elev)
    spike_ok = False
    spike_tau = None
    if spike is not None:
        _, i, j, base, elev = spike
        spike_tau = bt[i]
        # readings in elevated interval
        t_start = bt[i]
        t_end = bt[j - 1]
        cnt_elev = sum(1 for tt, vv in zip(ts, ys2) if t_start - width <= tt <= t_end + width and vv > base + 0.5 * elev)
        cnt_rec = sum(1 for tt in ts if tt > t_end + width)
        sc_pre = seg_scatter(0, i)
        se_spike = 1.25 * sc_pre * math.sqrt(1.0 / max(i, 1) + 1.0 / max(j - i, 1))
        spike_ok = cnt_elev >= 3 and cnt_rec >= 3 and elev > max(thr, 3.5 * se_spike)

    # final level vs baseline of step split
    final_level = median(by[max(0, B - max(2, B // 6)):])

    # ---- decide ---------------------------------------------------------
    label = None
    onset = None
    cand_tau = None
    cand_kind = None

    # slope over the last 40% of the span: a genuine rise is still rising
    slope_last_ok = False
    if B >= 4:
        t_anchor = bt[best_step[1]] if step_ok else (rise_tau if rise_tau is not None else bt[0])
        t_cut = t_anchor + 0.25 * (bt[-1] - t_anchor)
        if bt[-1] - t_cut < 10.0:
            t_cut = t_anchor
        idx = [i for i in range(B) if bt[i] >= t_cut]
        if len(idx) >= 3:
            sw = sum(bw[i] for i in idx)
            mt = sum(bw[i] * bt[i] for i in idx) / sw
            my = sum(bw[i] * by[i] for i in idx) / sw
            sxx = sum(bw[i] * (bt[i] - mt) ** 2 for i in idx)
            if sxx > 0:
                sl = sum(bw[i] * (bt[i] - mt) * (by[i] - my) for i in idx) / sxx
                resid = [by[i] - (my + sl * (bt[i] - mt)) for i in idx]
                sc = max(1.4826 * mad(resid), 0.02)
                se_sl = sc / math.sqrt(sxx)
                slope_last_ok = sl > 0 and sl * (bt[-1] - t_cut) > 0.4 * thr and sl > 1.5 * se_sl
    rise_preferred = False
    if rise_ok and best_rise is not None:
        if not step_ok or best_step_sse is None:
            rise_preferred = True
        elif best_rise[0] < 0.7 * best_step_sse:
            rise_preferred = True
        elif slope_last_ok and best_rise[0] < 0.9 * best_step_sse:
            rise_preferred = True
    spike_eligible = spike_ok
    if spike_eligible:
        cand_kind = "spike_recovery"
        cand_tau = spike_tau
    elif step_ok or rise_ok:
        if rise_ok and rise_preferred:
            cand_kind = "sustained_rise"
            cand_tau = rise_tau
        elif step_ok:
            cand_kind = "step_stable"
            cand_tau = bt[best_step[1]]
        else:
            cand_kind = "sustained_rise"
            cand_tau = rise_tau
    elif spike_eligible:
        cand_kind = "spike_recovery"
        cand_tau = spike_tau

    if cand_kind is not None:
        onset = refine_onset(ts, ys2, cand_kind, cand_tau, best_step, spike, noise, thr, bt, by, bw, levels_changed)
        onset = min(max(onset, t[0]), t[-1])
        if confirmed(onset):
            return cand_kind, onset
        if rule_c(ta, ya, ts, ys2, glitch, transient, thr):
            return "insufficient_data", None
        pc, ps = readings_before(onset)
        qc, qs = readings_from(onset)
        if pc >= 6 and ps >= 10.0 and qc >= 7 and qs >= 7.0:
            return cand_kind, onset
        if pc < 6 or ps < 10.0:
            label = "no_change"
        else:
            label = None  # fall through to rule C

    # ---- rule C: clear departure only at the very end ------------------
    if rule_c(ta, ya, ts, ys2, glitch, transient, thr):
        return "insufficient_data", None

    return "no_change", None


def remove_operating_levels(ts, ys):
    n = len(ys)
    if n < 24:
        return ys, False
    # residuals from a rolling upper envelope expose recurring operating levels
    import bisect as _bisect
    roll = []
    window = []
    lo_i = 0
    hi_i = -1
    for i in range(n):
        while hi_i + 1 < n and ts[hi_i + 1] - ts[i] <= 7.0:
            hi_i += 1
            _bisect.insort(window, ys[hi_i])
        while lo_i < i and ts[i] - ts[lo_i] > 7.0:
            pos = _bisect.bisect_left(window, ys[lo_i])
            if pos < len(window) and window[pos] == ys[lo_i]:
                window.pop(pos)
            lo_i += 1
        a = lo_i
        b = hi_i + 1
        # expand to at least 7 readings at the edges
        extra = []
        aa, bb = a, b
        while bb - aa < 7 and (aa > 0 or bb < n):
            if aa > 0:
                aa -= 1
                extra.append(ys[aa])
            if bb - aa < 7 and bb < n:
                extra.append(ys[bb])
                bb += 1
        if extra:
            roll.append(quantile(window + extra, 0.85))
        else:
            m = len(window)
            pos = 0.85 * (m - 1)
            li = int(pos)
            hi2 = min(li + 1, m - 1)
            roll.append(window[li] + (window[hi2] - window[li]) * (pos - li))
    resid = [ys[i] - roll[i] for i in range(n)]
    # deterministic 2-means on residuals
    mu1 = quantile(resid, 0.25)
    mu2 = quantile(resid, 0.75)
    assign_idx = [0] * n
    for _ in range(8):
        c1 = []
        c2 = []
        for i in range(n):
            if abs(resid[i] - mu1) <= abs(resid[i] - mu2):
                assign_idx[i] = 0
                c1.append(i)
            else:
                assign_idx[i] = 1
                c2.append(i)
        if not c1 or not c2:
            return ys, False
        nmu1 = sum(resid[i] for i in c1) / len(c1)
        nmu2 = sum(resid[i] for i in c2) / len(c2)
        if abs(nmu1 - mu1) < 1e-9 and abs(nmu2 - mu2) < 1e-9:
            mu1, mu2 = nmu1, nmu2
            break
        mu1, mu2 = nmu1, nmu2
    big = [c1, c2]
    if min(len(c1), len(c2)) < 0.15 * n:
        return ys, False
    sep = abs(mu2 - mu1)
    if sep < 0.25:
        return ys, False
    sc1 = 1.4826 * mad([resid[i] for i in c1], mu1)
    sc2 = 1.4826 * mad([resid[i] for i in c2], mu2)
    if max(sc1, sc2) > 0.6 * sep:
        return ys, False
    t0, t1 = ts[0], ts[-1]
    span = t1 - t0
    if span <= 0:
        return ys, False
    early_end = t0 + 0.4 * span
    late_start = t0 + 0.6 * span
    meds = []
    for c in big:
        early = [resid[i] for i in c if ts[i] <= early_end]
        late = [resid[i] for i in c if ts[i] >= late_start]
        if len(early) < 3 or len(late) < 3:
            return ys, False
        if abs(median(late) - median(early)) > 0.12:
            return ys, False
        meds.append(median([resid[i] for i in c]))
    if max(meds) - min(meds) < 0.25:
        return ys, False
    ref = median(meds)
    assign = {}
    for c, md in zip(big, meds):
        for i in c:
            assign[i] = md - ref
    return [ys[i] - assign.get(i, 0.0) for i in range(n)], True


def refine_onset(ts, ys, kind, tau, best_step, spike, noise, thr, bt, by, bw, levels_changed=False):
    n = len(ts)
    if kind == "sustained_rise":
        return refine_rise_onset(ts, ys, tau, bt, by, bw, levels_changed)
    pre_pts = [vv for tt, vv in zip(ts, ys) if tt < tau - 4.0]
    if len(pre_pts) < 3:
        pre_pts = ys[: max(3, n // 4)]
    base_r = quantile(pre_pts, 0.75)
    med_pre = median(pre_pts)
    upper = [p for p in pre_pts if p >= med_pre]
    scatter_pre = max(1.4826 * mad(upper, med_pre), 0.02)
    if kind == "spike_recovery":
        post_pts = [vv for tt, vv in zip(ts, ys) if tau - 2.0 <= tt <= tau + 25.0]
    else:
        post_pts = [vv for tt, vv in zip(ts, ys) if tt >= tau + 4.0]
    if len(post_pts) < 3:
        post_pts = ys[-max(3, n // 4):]
    elev_r = median(post_pts) - base_r
    if elev_r <= 0:
        elev_r = thr
    hi = base_r + 0.5 * elev_r
    lo = base_r + min(0.45 * elev_r, max(0.22 * elev_r, 2.0 * scatter_pre))
    r = None
    for i in range(n):
        if ts[i] >= tau - 8.0 and ys[i] > hi:
            nxt = [ys[j] for j in range(i, min(n, i + 5))]
            if sum(1 for v in nxt if v > base_r + 0.35 * elev_r) >= min(2, len(nxt)):
                r = i
                break
    if r is None:
        return tau
    while r > 0 and ys[r - 1] > lo and ts[r] - ts[r - 1] <= 20.0:
        r -= 1
        if ts[r] < tau - 16.0:
            break
    if r == 0:
        return ts[0]
    return 0.5 * (ts[r - 1] + ts[r])


def refine_rise_onset(ts, ys, tau, bt, by, bw, levels_changed=False):
    # piecewise-linear departure models on readings (upper envelope when
    # operating levels were removed): hinge / quadratic / two-hinge
    if levels_changed:
        n0 = len(ts)
        env = []
        for i in range(n0):
            lo = max(0, i - 6)
            hi = min(n0, i + 7)
            env.append(quantile(ys[lo:hi], 0.85))
        ys = env
    n = len(ts)
    B = len(bt)

    def fit_bins(basis_fn):
        m = len(basis_fn(0))
        A = [[0.0] * m for _ in range(m)]
        bb = [0.0] * m
        for i in range(B):
            basis = basis_fn(i)
            for r in range(m):
                bb[r] += bw[i] * basis[r] * by[i]
                for c in range(m):
                    A[r][c] += bw[i] * basis[r] * basis[c]
        coef = solve_lin(A, bb)
        if coef is None:
            return None
        sse = 0.0
        for i in range(B):
            basis = basis_fn(i)
            pred = sum(coef[r] * basis[r] for r in range(m))
            r = by[i] - pred
            sse += bw[i] * r * r
        return sse, coef

    # second-hinge time from a bin-level two-hinge search
    t2 = None
    best2 = None
    for k1 in range(1, B - 2):
        if bt[k1] < tau - 18.0 or bt[k1] > tau + 18.0:
            continue
        for k2 in range(k1 + 2, B):
            fit = fit_bins(lambda i, k1=k1, k2=k2: (1.0, min(bt[i], bt[k1]),
                                                   max(0.0, bt[i] - bt[k1]),
                                                   max(0.0, bt[i] - bt[k2])))
            if fit is None:
                continue
            sse, coef = fit
            if coef[2] <= 0 or coef[2] + coef[3] <= 0:
                continue
            if best2 is None or sse < best2[0]:
                best2 = (sse, bt[k2])
    if best2 is not None:
        t2 = best2[1]

    # prefix sums: 1, t, t^2, t^3, t^4, y, t*y, t^2*y, y^2
    P = [[0.0] * (n + 1) for _ in range(9)]
    for i in range(n):
        tt = ts[i]
        vv = ys[i]
        t2v = tt * tt
        vals = (1.0, tt, t2v, t2v * tt, t2v * t2v, vv, tt * vv, t2v * vv, vv * vv)
        for r in range(9):
            P[r][i + 1] = P[r][i] + vals[r]
    Sy = P[5][n]
    Syy = P[8][n]

    ci2 = n
    if t2 is not None:
        ci2 = 0
        while ci2 < n and ts[ci2] < t2:
            ci2 += 1

    cands = [i for i in range(n) if tau - 18.0 <= ts[i] <= tau + 18.0]
    if not cands:
        return tau
    models = {"hinge": [], "quad": [], "two": []}
    for ci in cands:
        c = ts[ci]
        # pre sums (indices < ci) and post sums (indices >= ci)
        p1, p2, py, pty = P[1][ci], P[2][ci], P[5][ci], P[6][ci]
        m0 = P[0][n] - P[0][ci]
        m1 = P[1][n] - P[1][ci]
        m2 = P[2][n] - P[2][ci]
        m3 = P[3][n] - P[3][ci]
        m4 = P[4][n] - P[4][ci]
        my = P[5][n] - P[5][ci]
        mty = P[6][n] - P[6][ci]
        mt2y = P[7][n] - P[7][ci]
        sx = m1 - c * m0
        sxx = m2 - 2.0 * c * m1 + c * c * m0
        sxxx = m3 - 3.0 * c * m2 + 3.0 * c * c * m1 - c ** 3 * m0
        sxxxx = m4 - 4.0 * c * m3 + 6.0 * c * c * m2 - 4.0 * c ** 3 * m1 + c ** 4 * m0
        sxy = mty - c * my
        sx2y = mt2y - 2.0 * c * mty + c * c * my
        # Gram entries for basis f0=1, f1=min(t,c), f2=hinge, f3=hinge^2
        g01 = p1 + c * m0
        g11 = p2 + c * c * m0
        g02 = sx
        g12 = c * sx
        g22 = sxx
        g03 = sxx
        g13 = c * sxx
        g23 = sxxx
        g33 = sxxxx
        b0 = Sy
        b1 = pty + c * my
        b2 = sxy
        b3 = sx2y
        # hinge: [1, f1, f2]
        coef = solve_lin([[float(n), g01, g02], [g01, g11, g12], [g02, g12, g22]], [b0, b1, b2])
        if coef is not None and coef[2] > 0 and coef[2] > coef[1] + 0.001:
            models["hinge"].append((Syy - (coef[0] * b0 + coef[1] * b1 + coef[2] * b2), c))
        # quadratic: [1, f1, f3]
        coef = solve_lin([[float(n), g01, g03], [g01, g11, g13], [g03, g13, g33]], [b0, b1, b3])
        if coef is not None and coef[2] > 0:
            models["quad"].append((Syy - (coef[0] * b0 + coef[1] * b1 + coef[2] * b3), c))
        # two-hinge: [1, f1, f2, hinge2]
        if t2 is not None and c < t2:
            q0 = P[0][n] - P[0][ci2]
            q1 = P[1][n] - P[1][ci2]
            q2 = P[2][n] - P[2][ci2]
            qy = P[5][n] - P[5][ci2]
            qty = P[6][n] - P[6][ci2]
            sx2 = q1 - t2 * q0
            sx2x2 = q2 - 2.0 * t2 * q1 + t2 * t2 * q0
            sx1x2 = q2 - (c + t2) * q1 + c * t2 * q0
            sx2y2 = qty - t2 * qy
            A = [[float(n), g01, g02, sx2],
                 [g01, g11, g12, c * sx2],
                 [g02, g12, g22, sx1x2],
                 [sx2, c * sx2, sx1x2, sx2x2]]
            b = [b0, b1, b2, sx2y2]
            coef = solve_lin(A, b)
            if coef is not None and coef[2] > 0 and coef[2] + coef[3] > 0:
                models["two"].append((Syy - sum(coef[r] * b[r] for r in range(4)), c))
    best = None
    for name, res in models.items():
        if not res:
            continue
        msse = min(r[0] for r in res)
        pen = msse * (1.05 if name == "two" else 1.0)
        if best is None or pen < best[0]:
            best = (pen, name, msse)
    if best is None:
        return tau
    _, name, msse = best
    res = models[name]
    near = [c for sse, c in res if sse <= msse * 1.01 + 1e-9]
    return median(near)


def rule_c(ta, ya, ts, ys, glitch, transient, thr):
    # baseline from readings well before the end
    n = len(ts)
    if n < 12:
        return False
    thr_elev = max(0.15, thr)
    # try tail starts among the last 8 shape readings
    for s in range(max(6, n - 11), n):
        tail = list(range(s, n))
        if not (2 <= len(tail) <= 10):
            continue
        if ts[tail[-1]] - ts[s] >= 7.0:
            continue
        pre = ys[:s]
        if len(pre) < 10:
            continue
        base = median(pre)
        if not all(ys[i] > base + thr_elev for i in tail):
            continue
        tail_med = median([ys[i] for i in tail])
        # return to an earlier high regime?
        earlier_high = sum(1 for i in range(s) if abs(ys[i] - tail_med) < 0.15)
        if earlier_high >= 3:
            continue
        # restart transient right after a long active gap?
        gap_before = ts[s] - ts[s - 1] if s > 0 else 0.0
        decaying = ys[tail[-1]] < ys[tail[0]] - 0.10
        if gap_before >= 7.0 and (decaying or ts[tail[-1]] - ts[s] <= 4.0):
            continue
        # C span condition on full active timestamps
        last_pre_active = None
        first_tail_active = None
        for tt in ta:
            if tt < ts[s]:
                last_pre_active = tt
            elif first_tail_active is None:
                first_tail_active = tt
        if last_pre_active is None or first_tail_active is None:
            continue
        mid = 0.5 * (last_pre_active + first_tail_active)
        if ta[-1] - mid < 7.0:
            return True
    return False


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read().strip().splitlines()[0])
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
