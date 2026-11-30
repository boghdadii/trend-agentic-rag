from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def compute_estimators(df: pd.DataFrame, metric: str = "overall", n_boot: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    years = sorted(df["year"].unique())

    # 1. Naive Cross-Sectional Mean
    naive_means = df.groupby("year")[metric].mean()
    naive_cum = naive_means - naive_means.iloc[0]

    # 2. Matched-Cohort / Fixed-Effects & Decomposition
    records = []
    cum_real = 0.0
    for idx, y in enumerate(years):
        if idx == 0:
            records.append({
                "year": y,
                "n_orgs": int((df["year"] == y).sum()),
                "n_matched": int((df["year"] == y).sum()),
                "naive_mean": float(naive_means.loc[y]),
                "naive_delta": 0.0,
                "real_delta": 0.0,
                "composition_effect": 0.0,
                "naive_cum": 0.0,
                "real_cum": 0.0,
                "p_value": 1.0,
            })
            continue

        y_prev = years[idx - 1]
        prev_df = df[df["year"] == y_prev][["org_id", metric]].rename(columns={metric: "prev"})
        curr_df = df[df["year"] == y][["org_id", metric]].rename(columns={metric: "curr"})
        matched = pd.merge(prev_df, curr_df, on="org_id", how="inner")

        diffs = matched["curr"] - matched["prev"]
        real_delta = float(diffs.mean())
        naive_delta = float(naive_means.loc[y] - naive_means.loc[y_prev])
        comp_effect = naive_delta - real_delta
        cum_real += real_delta

        # Paired t-test on matched cohort year-over-year change
        _, p_val = stats.ttest_rel(matched["curr"], matched["prev"])

        records.append({
            "year": y,
            "n_orgs": int(len(curr_df)),
            "n_matched": int(len(matched)),
            "naive_mean": float(naive_means.loc[y]),
            "naive_delta": round(naive_delta, 3),
            "real_delta": round(real_delta, 3),
            "composition_effect": round(comp_effect, 3),
            "naive_cum": round(float(naive_cum.loc[y]), 3),
            "real_cum": round(cum_real, 3),
            "p_value": round(float(p_val), 5),
        })

    res_df = pd.DataFrame(records)

    # 3. Cluster Bootstrap (resample organizations with replacement) for 95% CI
    unique_orgs = df["org_id"].unique()
    boot_cum = np.zeros((n_boot, len(years)))

    org_groups = {o: g for o, g in df.groupby("org_id")}
    for b in range(n_boot):
        sampled_orgs = rng.choice(unique_orgs, size=len(unique_orgs), replace=True)
        # Re-index org_ids so duplicates don't cross-join
        sampled_frames = []
        for idx_o, o in enumerate(sampled_orgs):
            g = org_groups[o][["year", metric]].copy()
            g["boot_id"] = idx_o
            sampled_frames.append(g)
        bdf = pd.concat(sampled_frames, ignore_index=True)

        cum = 0.0
        for idx, y in enumerate(years):
            if idx == 0:
                boot_cum[b, idx] = 0.0
                continue
            y_prev = years[idx - 1]
            p_df = bdf[bdf["year"] == y_prev][["boot_id", metric]].rename(columns={metric: "prev"})
            c_df = bdf[bdf["year"] == y][["boot_id", metric]].rename(columns={metric: "curr"})
            m = pd.merge(p_df, c_df, on="boot_id", how="inner")
            cum += (m["curr"] - m["prev"]).mean() if len(m) > 0 else 0.0
            boot_cum[b, idx] = cum

    res_df["ci_low"] = np.percentile(boot_cum, 2.5, axis=0).round(3)
    res_df["ci_high"] = np.percentile(boot_cum, 97.5, axis=0).round(3)
    return res_df


def detect_anomalies(df: pd.DataFrame, res_df: pd.DataFrame, metric: str = "overall", z_thresh: float = 2.5):
    df_sorted = df.sort_values(["org_id", "year"]).copy()
    df_sorted["yoy_change"] = df_sorted.groupby("org_id")[metric].diff()
    real_delta_map = dict(zip(res_df["year"], res_df["real_delta"]))
    df_sorted["expected_change"] = df_sorted["year"].map(real_delta_map)
    df_sorted["residual"] = df_sorted["yoy_change"] - df_sorted["expected_change"]

    valid = df_sorted.dropna(subset=["residual"]).copy()
    std_res = valid["residual"].std()
    valid["z_score"] = (valid["residual"] / std_res).round(2)
    anomalies = valid[valid["z_score"].abs() >= z_thresh][
        ["org_id", "year", metric, "yoy_change", "residual", "z_score"]
    ].sort_values(["year", "org_id"])
    return anomalies


def plot_results(res_df: pd.DataFrame, gt_df: pd.DataFrame):
    merged = pd.merge(res_df, gt_df, on="year")

    # Plot 1: Naive vs Composition-Adjusted vs True Trend (with 95% CI)
    plt.figure(figsize=(10, 5.5))
    plt.plot(merged["year"], merged["true_cum_trend"], "k--", linewidth=2.2, label="True Underlying Trend (Ground Truth)")
    plt.plot(merged["year"], merged["naive_cum"], "r-o", linewidth=2, label="Naive Cross-Sectional Mean (Biased by Churn)")
    plt.plot(merged["year"], merged["real_cum"], "b-s", linewidth=2.2, label="Matched-Cohort / Fixed-Effects Estimator")
    plt.fill_between(merged["year"], merged["ci_low"], merged["ci_high"], color="blue", alpha=0.15, label="95% Cluster-Bootstrap CI")
    plt.axvspan(2022.5, 2024.5, color="orange", alpha=0.12, label="High-Churn Window (2023–2024)")
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.title("Bowen Craggs-Style Longitudinal Panel: Recovering True Trend Under Org Churn")
    plt.xlabel("Year")
    plt.ylabel("Cumulative Change in Overall Score (280-pt Scale)")
    plt.legend(loc="lower left", fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "trend_recovery_ci.png", dpi=200)
    plt.close()

    # Plot 2: Annual Decomposition (Real Trend vs Composition Effect)
    sub = merged[merged["year"] > 2016]
    x = np.arange(len(sub))
    width = 0.35
    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, sub["real_delta"], width, label="Real Industry Trend (Δ Matched)", color="#2b6cb0")
    plt.bar(x + width / 2, sub["composition_effect"], width, label="Composition Effect (Org Churn)", color="#e53e3e")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xticks(x, sub["year"])
    plt.title("Annual Score Change Decomposition: Real Trend vs. Composition Effect")
    plt.xlabel("Year")
    plt.ylabel("Year-over-Year Score Change")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "composition_decomposition.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    panel_df = pd.read_csv(DATA_DIR / "panel_metrics.csv")
    gt_df = pd.read_csv(DATA_DIR / "ground_truth_trends.csv")

    res_df = compute_estimators(panel_df, metric="overall")
    res_df.to_csv(DATA_DIR / "estimator_results.csv", index=False)

    anomalies = detect_anomalies(panel_df, res_df, metric="overall")
    anomalies.to_csv(DATA_DIR / "detected_anomalies.csv", index=False)

    plot_results(res_df, gt_df)

    print("\n=== ESTIMATOR COMPARISON (OVERALL SCORE) ===")
    print(res_df[["year", "n_orgs", "n_matched", "naive_delta", "real_delta", "composition_effect", "p_value"]].to_string(index=False))
    print(f"\nDetected {len(anomalies)} org-level anomalies (saved to data/detected_anomalies.csv)")
    print("Saved plots -> figures/trend_recovery_ci.png & figures/composition_decomposition.png")