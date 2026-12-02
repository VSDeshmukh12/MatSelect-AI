"""Writes VALIDATION_COMPARISON_V2.md from validation_summary.json (no hand-typed numbers)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_v2 as m2
ROOT = m2.ROOT
s = m2.load_summary(); mt = m2.metrics_table(s); ct = m2.conformal_table(s)
L = ["# Validation comparison (v2)", "",
     f"Generated from `outputs/v2_validation/validation_summary.json` (SHA-256 `{m2.summary_sha256()}`), scikit-learn {s['env']['sklearn']}. "
     "Synthetic data; none of this is external or real-world validation. R2 = mean over seeds; brackets = 95% grade-bootstrap CI (first seed).", ""]
for proto in m2.PROTOCOL_ORDER:
    sub = mt[mt.protocol == proto]
    if sub.empty: continue
    L += [f"## {m2.PROTOCOL_SHORT[proto]}", "", "| Model | Seeds | " + " | ".join(m2.TARGET_SHORT[t] for t in m2.TARGETS) + " |", "|---|---|" + "---|" * 5]
    for f in sub.family.unique():
        d = sub[sub.family == f].set_index("target")
        L.append(f"| {f} | {int(d.n_seeds.iloc[0])} | " + " | ".join(f"{d.loc[t,'R2']:.2f} [{d.loc[t,'R2_ci_lo']:.2f}, {d.loc[t,'R2_ci_hi']:.2f}]" for t in m2.TARGETS) + " |")
    L.append("")
hc = m2.headline_comparison(s)
L += ["## Headline: historical vs grade-wise vs tuned", "", "| Property | Historical random-split R2 (best, leaky) | Grade-wise best original | Grade-wise best tuned | Change | Mean baseline |", "|---|---|---|---|---|---|"]
for _, r in hc.iterrows():
    L.append(f"| {r.target} | {r.historical_random_split_R2_best:.3f} | {r.gradewise_R2_best_original_model:.3f} ({r.best_original_model}) | {r.gradewise_R2_best_tuned_model:.3f} ({r.best_tuned_model}) | {r.delta_tuned_minus_original:+.3f} | {r.mean_baseline_R2:.3f} |")
L += ["", "Note: 'best of N' is optimistically biased and the tuned side has more candidates; see the paired win probabilities in the PDF (Section 4).", "",
      "## 90% interval coverage on held-out groups (nominal 0.90)", "", "| Protocol | Model | Interval | " + " | ".join(m2.TARGET_SHORT[t] for t in m2.TARGETS) + " |", "|---|---|---|---|---|---|---|---|"]
for (p, f, i), d in ct[ct.family.isin(m2.SELECTION_FAMILIES + ["RandomForest"])].groupby(["protocol", "family", "interval"], sort=False):
    d = d.set_index("target"); L.append(f"| {p} | {f} | {i.split(' (')[0]} | " + " | ".join(f"{d.loc[t,'coverage']:.2f}" for t in m2.TARGETS) + " |")
(ROOT / "VALIDATION_COMPARISON_V2.md").write_text("\n".join(L) + "\n")
print("wrote VALIDATION_COMPARISON_V2.md")
