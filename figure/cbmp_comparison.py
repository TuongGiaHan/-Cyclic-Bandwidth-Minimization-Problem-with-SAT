"""CBMP experimental comparison and visualization.

Input: combined_results_678.csv (678 rows, 6 methods x 113 instances)
Outputs: comparison tables + figures in outputs/.

Uses cnsplots when installed; falls back to matplotlib so the script remains usable
in a minimal Python environment. Install cnsplots with:
    python -m pip install cnsplots pandas matplotlib numpy
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "combined_results_678.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

METHODS = ["Pairwise Encoding", "Order Encoding", "CPLEX CP", "CPLEX MIP", "Gurobi", "CP-SAT"]
SAT = ["Pairwise Encoding", "Order Encoding"]
SOLVERS = ["CPLEX CP", "CPLEX MIP", "Gurobi", "CP-SAT"]
FAMILIES = ["Path", "Cycle", "2D Mesh", "3D Mesh", "Tree", "Caterpillar", "Hypercube", "Harwell-Boeing"]
STATUSES = ["OPT", "FEAS", "TIMEOUT", "ERROR", "SKIP"]


def read_data():
    df = pd.read_csv(INPUT)
    required = {"instance", "family", "method", "normalized_status", "objective", "runtime_s", "n", "m"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input missing columns: {sorted(missing)}")
    if df.instance.nunique() != 113 or len(df) != 678:
        print(f"WARNING: expected 113 instances/678 rows; found {df.instance.nunique()}/{len(df)}")
    df = df[df.method.isin(METHODS)].copy()
    df["normalized_status"] = df.normalized_status.fillna("UNKNOWN")
    df["objective"] = pd.to_numeric(df.objective, errors="coerce")
    df["runtime_s"] = pd.to_numeric(df.runtime_s, errors="coerce")
    return df


def export_tables(df):
    outcome = df.groupby(["method", "normalized_status"]).size().unstack(fill_value=0)
    outcome = outcome.reindex(index=METHODS, columns=STATUSES, fill_value=0)
    outcome.to_csv(OUT / "outcomes.csv")

    coverage = []
    for method, sub in df.groupby("method"):
        coverage.append({"method": method,
                        "instances": len(sub),
                        "OPT": (sub.normalized_status == "OPT").sum(),
                        "FEAS": (sub.normalized_status == "FEAS").sum(),
                        "has_solution": sub.normalized_status.isin(["OPT", "FEAS"]).sum(),
                        "solution_rate_pct": 100 * sub.normalized_status.isin(["OPT", "FEAS"]).mean(),
                        "OPT_rate_pct": 100 * (sub.normalized_status == "OPT").mean()})
    pd.DataFrame(coverage).set_index("method").reindex(METHODS).to_csv(OUT / "coverage.csv")


    opt = df[(df.normalized_status == "OPT") & (df.runtime_s > 0)]
    runtimes = opt.groupby("method").runtime_s.agg(["count", "median", "mean", "max"]).reindex(METHODS)
    runtimes.to_csv(OUT / "runtime_opt_only.csv")

    fam_rows = []
    for fam in FAMILIES:
        family_sub = df[df.family == fam]
        for method in METHODS:
            s = family_sub[family_sub.method == method]
            fam_rows.append({"family": fam, "method": method, "n_instances": len(s),
                             "OPT": (s.normalized_status == "OPT").sum(),
                             "FEAS": (s.normalized_status == "FEAS").sum(),
                             "has_solution": s.normalized_status.isin(["OPT", "FEAS"]).sum(),
                             "OPT_rate": (s.normalized_status == "OPT").mean() if len(s) else np.nan,
                             "feasible_rate": s.normalized_status.isin(["OPT", "FEAS"]).mean() if len(s) else np.nan})
    fam = pd.DataFrame(fam_rows)
    fam.to_csv(OUT / "family_metrics.csv", index=False)

    # Paired runtime table for SAT encodings, only instances where both prove OPT.
    satopt = df[df.method.isin(SAT) & (df.normalized_status == "OPT")]
    satp = satopt.pivot(index="instance", columns="method", values="runtime_s").dropna()
    satp = satp[(satp["Pairwise Encoding"] > 0) & (satp["Order Encoding"] > 0)]
    satp["Pairwise_over_Order"] = satp["Pairwise Encoding"] / satp["Order Encoding"]
    satp.to_csv(OUT / "sat_paired_runtime.csv")
    satwins = {"paired_instances": len(satp),
               "Order_faster": (satp["Order Encoding"] < satp["Pairwise Encoding"]).sum(),
               "Pairwise_faster": (satp["Pairwise Encoding"] < satp["Order Encoding"]).sum(),
               "ties": (satp["Pairwise Encoding"] == satp["Order Encoding"]).sum(),
               "median_Pairwise_over_Order": satp["Pairwise_over_Order"].median()}
    pd.DataFrame([satwins]).to_csv(OUT / "sat_runtime_pair_summary.csv", index=False)

    # Pairwise solver runtimes on common OPT subsets.
    solver_rows = []
    opt_solver = df[df.method.isin(SOLVERS) & (df.normalized_status == "OPT")]
    for a_idx, a in enumerate(SOLVERS):
        for b in SOLVERS[a_idx + 1:]:
            p = opt_solver[opt_solver.method.isin([a, b])].pivot(index="instance", columns="method", values="runtime_s").dropna()
            p = p[(p[a] > 0) & (p[b] > 0)]
            solver_rows.append({"method_A": a, "method_B": b, "common_OPT": len(p),
                               "A_faster": (p[a] < p[b]).sum(), "B_faster": (p[b] < p[a]).sum(),
                               "ties": (p[a] == p[b]).sum()})
    pd.DataFrame(solver_rows).to_csv(OUT / "solver_paired_runtime.csv", index=False)

    # Per-instance best incumbent among all six; lower objective is better.
    obj = df.pivot(index="instance", columns="method", values="objective").reindex(columns=METHODS)
    best = obj.min(axis=1)
    ties = obj.eq(best, axis=0) & obj.notna()
    unique_winner = ties.sum(axis=1).eq(1)
    unique_counts = ties[unique_winner].sum().rename("unique_best_count")
    tie_participation = ties.sum().rename("instances_at_best_feasible_value_including_ties")
    incumbent_summary = pd.concat([unique_counts, tie_participation], axis=1).reindex(METHODS).fillna(0)
    incumbent_summary.to_csv(OUT / "incumbent_best_counts.csv")
    obj.assign(best_across_methods=best).to_csv(OUT / "incumbent_objectives_by_instance.csv")
    return outcome, runtimes, fam, satp, incumbent_summary


def savefig(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_all(df, use_cns=True):
    try:
        if use_cns:
            import cnsplots as cns
        else:
            cns = None
    except ImportError:
        cns = None
        print("cnsplots not found; using Matplotlib fallback for figure generation.")

    # Fig 1: outcome composition (all 113 rows per method)
    p = df[df.normalized_status.isin(STATUSES)]
    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    if cns:
        cns.stackplot(data=p, x="method", stack="normalized_status", order=METHODS,
                      stack_order=STATUSES, normalize=False, add_count=True, ax=ax)
    else:
        tab = p.groupby(["method", "normalized_status"]).size().unstack(fill_value=0).reindex(index=METHODS, columns=STATUSES, fill_value=0)
        tab.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Outcome counts across 113 benchmark instances")
    ax.set_ylabel("Number of instances")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    savefig(fig, "fig1_outcome_counts")

    # Fig 2: optimality certification rates by family
    f = df.copy()
    f["is_opt"] = (f.normalized_status == "OPT").astype(int)
    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    if cns:
        cns.barplot(data=f, x="family", y="is_opt", hue="method", order=FAMILIES,
                    hue_order=METHODS, errorbar=None, ax=ax)
    else:
        rates = f.groupby(["family", "method"]).is_opt.mean().unstack().reindex(index=FAMILIES, columns=METHODS)
        rates.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Proportion proven optimal")
    ax.set_xlabel("")
    ax.set_title("Optimality rate by graph family")
    ax.tick_params(axis="x", rotation=25)
    savefig(fig, "fig2_family_optimality")

    # Fig 3: runtime boxplot only on each method's OPT instances (not a fair ranking).
    opt = df[(df.normalized_status == "OPT") & (df.runtime_s > 0)]
    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    if cns:
        cns.boxplot(data=opt, x="method", y="runtime_s", order=METHODS, ax=ax)
    else:
        vals = [opt.loc[opt.method == m, "runtime_s"].dropna().values for m in METHODS]
        ax.boxplot(vals, labels=METHODS)
    ax.set_yscale("log")
    ax.set_ylabel("Runtime (seconds, log scale)")
    ax.set_xlabel("")
    ax.set_title("Runtime distribution for OPT instances (per-method subsets)")
    ax.tick_params(axis="x", rotation=20)
    savefig(fig, "fig3_runtime_opt")

    # Fig 4: paired SAT runtime, same instances both methods prove OPT.
    sat = df[df.method.isin(SAT) & (df.normalized_status == "OPT")].pivot(index="instance", columns="method", values="runtime_s").dropna()
    sat = sat[(sat["Order Encoding"] > 0) & (sat["Pairwise Encoding"] > 0)]
    fig, ax = plt.subplots(figsize=(7.3, 7.3))
    if cns:
        cns.scatterplot(data=sat.reset_index(), x="Order Encoding", y="Pairwise Encoding", ax=ax)
    else:
        ax.scatter(sat["Order Encoding"], sat["Pairwise Encoding"])
    ax.set_xscale("log"); ax.set_yscale("log")
    lo = min(sat.min().min(), sat.min().min())
    hi = max(sat.max().max(), sat.max().max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Order Encoding runtime (s)")
    ax.set_ylabel("Pairwise Encoding runtime (s)")
    ax.set_title(f"Paired SAT runtime (both OPT; n={len(sat)})")
    savefig(fig, "fig4_sat_paired_runtime")

    # Fig 5: unique best feasible incumbent counts (all methods, same instances).
    obj = df.pivot(index="instance", columns="method", values="objective").reindex(columns=METHODS)
    best = obj.min(axis=1)
    ties = obj.eq(best, axis=0) & obj.notna()
    unique = ties[ties.sum(axis=1) == 1].sum().reindex(METHODS).fillna(0)
    allbest = ties.sum().reindex(METHODS).fillna(0)
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    xx = np.arange(len(METHODS))
    ax.bar(xx - 0.18, unique.values, width=0.36, label="Unique best incumbent")
    ax.bar(xx + 0.18, allbest.values, width=0.36, label="At best (incl. ties)")
    ax.set_xticks(xx, METHODS, rotation=20, ha="right")
    ax.set_ylabel("Number of instances")
    ax.set_title("Best feasible bandwidth attained across methods")
    ax.legend()
    savefig(fig, "fig5_incumbent_comparison")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matplotlib-only", action="store_true", help="Skip cnsplots and use Matplotlib.")
    args = parser.parse_args()
    df = read_data()
    export_tables(df)
    plot_all(df, use_cns=not args.matplotlib_only)
    print(f"Completed. Results are saved in: {OUT}")

if __name__ == "__main__":
    main()
