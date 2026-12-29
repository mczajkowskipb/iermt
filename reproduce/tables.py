#!/usr/bin/env python3
"""Recomputes the result tables of the article from the results of the single runs in results/.

    python reproduce/tables.py            # writes results/tables/*.csv (about two minutes)
    python reproduce/tables.py --quick    # fewer random draws, a few seconds

Aggregation on the streams: runs are averaged over seeds and splits, then over the datasets of one study population, the populations of
one domain and finally over the 31 domains. Intervals are 95 % percentile bootstrap intervals over domains. The p-values come from a
two-sided paired permutation (sign-flip) test over domains, corrected by Holm's method. In the cohort scenarios runs are averaged over
orders and seeds, then over the six scenarios. Intervals and p-values depend on random draws and can differ from the article in the last digit.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "results" / "tables"
LEVELS = ["Frozen", "L0", "L1", "L2", "L3", "L4", "Refit"]
EXTERNAL = ["HAT", "HAT_g10", "VFDT", "VFDT_g10", "EFDT", "EFDT_g10", "ARF", "Online", "CARTnewest", "CARTall"]
SCENARIOS = ["Breast ER", "Colorectal T/N", "Liver T/N", "Prostate T/N", "Lung T/N", "Lung AC/SCC"]
DATASETS = pd.read_csv(ROOT / "data" / "datasets.csv").set_index("dataset")[["domain", "population"]]
DRAWS = dict(boot=20000, perm=200000)


def by_domain(runs, value="ba"):
    """runs -> mean per domain (in per cent)."""
    d = runs.groupby("dataset")[value].mean().to_frame().join(DATASETS)
    return 100 * d.groupby(["domain", "population"])[value].mean().groupby(level="domain").mean()


def interval(d, seed=1):
    d = np.asarray(d)
    m = d[np.random.default_rng(seed).integers(0, len(d), (DRAWS["boot"], len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def sign_flip(d, seed=2):
    d = np.asarray(d, float)
    observed = abs(d.mean()) - 1e-12
    if len(d) <= 20:
        signs = np.array(list(itertools.product([1, -1], repeat=len(d))), dtype=np.int8)
        return float((np.abs(signs @ d / len(d)) >= observed).mean())
    rng, hits, left = np.random.default_rng(seed), 0, DRAWS["perm"]
    while left:
        n = min(left, 50000)
        hits += (np.abs(rng.choice([-1.0, 1.0], (n, len(d))) @ d / len(d)) >= observed).sum()
        left -= n
    return float((hits + 1) / (DRAWS["perm"] + 1))


def holm(p):
    p = np.asarray(p)
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def contrasts(runs, pairs, value="ba"):
    """Paired comparison of methods in both orders of arrival; Holm's correction over the whole list."""
    rows = []
    for arrival in ("random", "drift"):
        r = runs[runs.arrival == arrival]
        means = {m: by_domain(r[r.method == m], value) for m in {x for p in pairs for x in p}}
        for a, b in pairs:
            d = (means[a] - means[b]).dropna()
            lo, hi = interval(d)
            rows.append(dict(arrival=arrival, method=a, reference=b, difference=d.mean(), ci_low=lo, ci_high=hi, p=sign_flip(d), domains=len(d), domains_ahead=int((d > 0).sum())))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    return out


def stream_means(runs, methods, values):
    rows = []
    for arrival in ("random", "drift"):
        for m in methods:
            r = runs[(runs.arrival == arrival) & (runs.method == m)]
            rows.append(dict(arrival=arrival, method=m, **{v: by_domain(r, v).mean() for v in values}))
    return pd.DataFrame(rows)


def save(table, name, digits=2):
    OUT.mkdir(parents=True, exist_ok=True)
    num = [c for c in table.columns if table[c].dtype.kind == "f" and c not in ("p", "p_holm")]
    table = table.copy()
    table[num] = table[num].round(digits)
    for c in ("p", "p_holm"):
        if c in table:
            table[c] = table[c].map(lambda v: float(f"{v:.3g}"))
    table.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n== {name}\n{table.to_string(index=False)}")


def main():
    streams = pd.read_csv(RES / "runs_streams.csv.gz")
    study, pilot = streams[streams.stage == "study"], streams[streams.stage == "pilot"]
    levels = [(l, "L0") for l in ("L1", "L2", "L3", "L4")] + [("L4", "Refit"), ("L1", "L2")]

    # memory levels on the streams (Table 3, Supplementary Table S4)
    save(stream_means(study, LEVELS, ["ba", "changed", "harmful", "repaired", "pairs_kept", "root_kept"]), "streams_levels")
    save(contrasts(study, levels), "streams_levels_differences")
    save(contrasts(pilot, levels), "streams_levels_differences_pilot")
    outside = streams[~streams.dataset.isin(pilot.dataset.unique())]
    save(contrasts(outside, levels), "streams_levels_differences_outside_pilot")

    # external methods on the streams (Table 5)
    save(stream_means(study, ["L4"] + EXTERNAL, ["ba", "changed"]), "streams_external")
    save(contrasts(study, [(l, m) for l in ("L4", "L2", "L1") for m in EXTERNAL]), "streams_external_differences")
    cpu = study[study.arrival == "random"]
    save(pd.DataFrame([dict(method=m, cpu_seconds=by_domain(cpu[cpu.method == m], "cpu_seconds").mean() / 100) for m in LEVELS + EXTERNAL]), "streams_time", 1)

    # penalty on changing the received tree (Supplementary Section S4)
    save(contrasts(study, [("L1_penalty", "L1")]), "streams_penalty")

    # ablation on 12 streams (Supplementary Table S5)
    ablation = pd.read_csv(RES / "runs_ablation.csv")
    reference = pilot[pilot.dataset.isin(ablation.dataset.unique()) & (pilot.method == "L4")]
    rows = []
    for arrival in ("random", "drift"):
        ref = reference[reference.arrival == arrival]
        rows.append(dict(arrival=arrival, variant="iERMT (reference)", ba=by_domain(ref).mean(), pairs_kept=by_domain(ref, "pairs_kept").mean()))
        for m in ablation.method.unique():
            r = ablation[(ablation.arrival == arrival) & (ablation.method == m)]
            d = by_domain(r) - by_domain(ref)
            lo, hi = interval(d)
            rows.append(dict(arrival=arrival, variant=m, ba=by_domain(r).mean(), difference=d.mean(), ci_low=lo, ci_high=hi, pairs_kept=by_domain(r, "pairs_kept").mean()))
    save(pd.DataFrame(rows), "ablation")

    # cohort scenarios (Table 4, Supplementary Tables S6, S9, S11, S12)
    cohorts = pd.read_csv(RES / "runs_cohorts.csv", dtype=dict(setting=str))
    measures = ["ba", "ba_newest", "ba_earlier", "ba_unused", "forgetting", "harmful", "repaired", "pairs_kept", "internal_nodes", "features"]

    def scenario_table(setting, value="ba", methods=LEVELS, names=SCENARIOS):
        c = cohorts[cohorts.setting == setting]
        t = 100 * c.groupby(["scenario", "method"])[value].mean().unstack()
        return t.reindex(index=names, columns=methods)

    for setting, name in (("all", "cohorts"), ("50", "cohorts_50_patients"), ("20", "cohorts_20_patients")):
        t = scenario_table(setting, methods=LEVELS[:1] + ["L0_own_panel"] + LEVELS[1:])
        t.loc["Mean"] = t.mean()
        save(t.reset_index(), name)
    m = pd.DataFrame({v: scenario_table("all", v).mean() / (100 if v in ("internal_nodes", "features") else 1) for v in measures}).T
    save(m.rename_axis("measure").reset_index(), "cohorts_measures")
    rows = []
    for setting in ("all", "all, standardised"):
        t, own = scenario_table(setting, methods=EXTERNAL), scenario_table("all")["L4"]
        for e in EXTERNAL:
            rows.append(dict(values="original" if setting == "all" else "standardised", method=e, ba=t[e].mean(), lead=(own - t[e]).mean(), scenarios_ahead=int((own > t[e]).sum())))
    save(pd.DataFrame(rows), "cohorts_external")
    save(scenario_table("first analysis", names=["Prostate T/N", "Kidney T/N"]).reset_index(), "cohorts_first_analysis")

    # k-TSP (Supplementary Section S4)
    names = [f"KTSP_{f}" for f in ("new_cv", "all_cv", "all_k9", "all_k1")]
    two = study[study.dataset.isin(study[study.method == names[0]].dataset.unique())]
    t = stream_means(two, names + ["L4"], ["ba"]).pivot(index="method", columns="arrival", values="ba")
    t["cohorts"] = scenario_table("all", methods=names + ["L4"]).mean()
    save(t.reindex(names + ["L4"])[["random", "drift", "cohorts"]].reset_index(), "ktsp")

    # batch comparison with EMTTree+RX (Supplementary Table S10)
    b = pd.read_csv(RES / "batch_emttree.csv")
    rows = []
    for s, g in b.groupby("setting"):
        dom = lambda v: 100 * g.groupby(["domain", "population"])[v].mean().groupby(level="domain").mean()  # noqa: E731
        d = dom("ba_iermt") - dom("ba_emttree")
        lo, hi = interval(d)
        rows.append(dict(setting=s, ba_emttree=dom("ba_emttree").mean(), ba_iermt=dom("ba_iermt").mean(), difference=d.mean(), ci_low=lo, ci_high=hi, p=sign_flip(d), domains=len(d), domains_ahead=int((d > 0).sum())))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    save(t, "batch_emttree")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--quick", action="store_true")
    if a.parse_args().quick:
        DRAWS.update(boot=2000, perm=20000)
    main()
