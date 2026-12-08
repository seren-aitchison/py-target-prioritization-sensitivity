from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

n_targets = 150
df = pd.DataFrame({
"target_id": [f"TGT_{i:03d}" for i in range(1, n_targets + 1)],
"genetics_z": np.clip(rng.normal(1.5, 1.1, n_targets), 0, None),
"perturbation_eff": np.clip(rng.normal(1.3, 1.0, n_targets), 0, None),
"tractability": rng.uniform(0.1, 0.99, n_targets),
"safety_risk": rng.uniform(0.05, 0.9, n_targets),
})

for col in ["genetics_z", "perturbation_eff", "tractability"]:
    df[f"{col}_pct"] = pd.Series(df[col]).rank(pct=True)

schemes = {
"Balanced": (0.35, 0.30, 0.25, -0.15),
"Genetics_Priority": (0.50, 0.20, 0.20, -0.15),
"Tractability_Priority": (0.20, 0.25, 0.45, -0.15),
}

base_score = (
0.35 * df["genetics_z_pct"]
+ 0.30 * df["perturbation_eff_pct"]
+ 0.25 * df["tractability_pct"]
- 0.15 * df["safety_risk"]
)
df["priority_score"] = base_score
df = df.sort_values("priority_score", ascending=False).reset_index(drop=True)
top20_base = set(df.head(20)["target_id"])

sens_rows = []
for name, (wg, wp, wt, ws) in schemes.items():
    alt = wg * df["genetics_z_pct"] + wp * df["perturbation_eff_pct"] + wt * df["tractability_pct"] + ws * df["safety_risk"]
    top20_alt = set(df.assign(alt=alt).sort_values("alt", ascending=False).head(20)["target_id"])
    rho = float(pd.Series(df["priority_score"]).corr(pd.Series(alt), method="spearman"))
    sens_rows.append({
        "scheme": name,
        "top20_overlap": len(top20_base & top20_alt),
        "spearman_corr": round(rho, 4),
    })

df[["target_id", "priority_score", "genetics_z", "perturbation_eff", "tractability", "safety_risk"]].to_csv(
results_dir / "target_priority_rankings.csv", index=False
)
pd.DataFrame(sens_rows).to_csv(results_dir / "weight_sensitivity_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
top15 = df.head(15).iloc[::-1]
ax.barh(top15["target_id"], top15["priority_score"], color="#2b5c8f")
ax.set_title("Top 15 Prioritized Targets (Balanced Evidence Score)")
ax.set_xlabel("Composite Priority Score")
fig.tight_layout()
fig.savefig(results_dir / "top15_targets.png")
plt.close(fig)
