"""Training-only filtering, median imputation and ANOVA screening."""
import numpy as np


def fit_screen(X_fit, y_fit, P: int, C: int):
    """
    Feature map fitted on the training rows only (batch) or on the first block only (streams):
      1. Drop columns all-NaN or zero-variance on X_fit.
      2. Impute non-finite entries using X_fit column medians (0 if undefined).
      3. If p_valid > 100,000, variance pre-filter to top 2,000 on X_fit ONLY.
      4. Class-ANOVA F-score on X_fit -> top P_eff = min(P, p_valid).
    Uses chunked column processing when p_raw > 50,000 so peak worker RSS stays < 1.5 GiB
    even on p = 485,577 methylation arrays (bit-identical math to full-matrix screening).
    """
    n0, p_raw = X_fit.shape
    if p_raw > 50000:
        chunk_sz = 16384
        valid_parts, med_parts, var_parts = [], [], []
        for c0 in range(0, p_raw, chunk_sz):
            c1 = min(p_raw, c0 + chunk_sz)
            blk = np.asarray(X_fit[:, c0:c1], dtype=np.float64)
            fin = np.isfinite(blk)
            has_fin = fin.any(axis=0)
            if not has_fin.any():
                continue
            loc_idx = np.flatnonzero(has_fin)
            bv = np.where(fin[:, loc_idx], blk[:, loc_idx], np.nan)
            meds_c = np.nanmedian(bv, axis=0)
            meds_c = np.where(np.isfinite(meds_c), meds_c, 0.0)
            nm = np.isnan(bv)
            if nm.any():
                bv = np.where(nm, meds_c[None, :], bv)
            var_c = bv.var(axis=0)
            nz = var_c > 1e-12
            if nz.any():
                valid_parts.append(loc_idx[nz] + c0)
                med_parts.append(meds_c[nz])
                var_parts.append(var_c[nz])
        valid_cols = (
            np.concatenate(valid_parts) if valid_parts else np.array([], dtype=np.int64)
        )
        meds = (
            np.concatenate(med_parts) if med_parts else np.array([], dtype=np.float64)
        )
        var0 = (
            np.concatenate(var_parts) if var_parts else np.array([], dtype=np.float64)
        )
        if len(valid_cols) > 100000:
            top_v = np.argpartition(-var0, 1999)[:2000]
            top_v = top_v[np.argsort(-var0[top_v], kind="stable")]
            valid_cols = valid_cols[top_v]
            meds = meds[top_v]
        # Now materialize only the <= 100k (<= 2,000 for p>100k) surviving columns
        X0_v = np.asarray(X_fit[:, valid_cols], dtype=np.float64)
        bad0 = ~np.isfinite(X0_v)
        if bad0.any():
            X0_v = np.where(bad0, meds[None, :], X0_v)
    else:
        X0 = np.asarray(X_fit, dtype=np.float64)
        fin = np.isfinite(X0)
        has_fin = fin.any(axis=0)
        valid_cols = np.flatnonzero(has_fin)

        X0_v = np.where(np.isfinite(X0[:, valid_cols]), X0[:, valid_cols], np.nan)
        meds = np.nanmedian(X0_v, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)
        nan_m = np.isnan(X0_v)
        if nan_m.any():
            X0_v = np.where(nan_m, meds[None, :], X0_v)

        var0 = X0_v.var(axis=0)
        nz = var0 > 1e-12
        valid_cols = valid_cols[nz]
        meds = meds[nz]
        X0_v = X0_v[:, nz]
        var0 = var0[nz]

    P_eff = min(int(P), len(valid_cols))
    if len(valid_cols) > P_eff:
        grand_mean = X0_v.mean(axis=0)
        ss_between = np.zeros(len(valid_cols), dtype=np.float64)
        ss_within = np.zeros(len(valid_cols), dtype=np.float64)
        n_act = 0
        for c in range(C):
            mc = y_fit == c
            nc = int(mc.sum())
            if nc > 0:
                n_act += 1
                xc = X0_v[mc]
                mu_c = xc.mean(axis=0)
                ss_between += float(nc) * ((mu_c - grand_mean) ** 2)
                ss_within += ((xc - mu_c[None, :]) ** 2).sum(axis=0)
        df_b = max(1, n_act - 1)
        df_w = max(1, n0 - n_act)
        f_stat = (ss_between / float(df_b)) / (ss_within / float(df_w) + 1e-12)
        f_stat = np.where(np.isfinite(f_stat), f_stat, -1.0)
        ix = np.argpartition(-f_stat, P_eff - 1)[:P_eff]
        sel_local = ix[np.argsort(-f_stat[ix], kind="stable")]
    else:
        sel_local = np.arange(len(valid_cols), dtype=np.int64)

    final_cols = valid_cols[sel_local]
    final_meds = meds[sel_local]
    return final_cols, final_meds
