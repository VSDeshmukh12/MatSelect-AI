"""Clicks through the dashboard's interactive paths with Streamlit AppTest (no server needed).
Run from project root: python tests/smoke_streamlit_interactions.py
Needs the saved GradientBoosting model to be loadable (scikit-learn 1.8.0) only for the GB-specific path;
other paths run with whatever models load."""
import os, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
assert not at.exception, [e.value for e in at.exception]
def click(label):
    global at
    b = [b for b in at.button if b.label == label]
    assert b, f"button {label!r} not found"
    at = b[0].click().run()
    assert not at.exception, (label, [e.value for e in at.exception])
    print("OK  ", label)
click("Predict Properties")
assert any("NOT validated for unseen materials" in str(w.value) for w in at.warning)
click("Get Recommendations")
click("Run AHP-TOPSIS Ranking")
click("Run Risk-Aware Ranking (advisory)")
click("Run Weight Sensitivity Analysis")
click("Explain Prediction")
caps = " ".join(str(c.value) for c in at.caption)
assert "Uncalibrated" in caps and "no coverage guarantee" in caps, "interval caveat not displayed"
for m in ("R2", "MAE", "RMSE"):
    at.radio(key="perf_metric").set_value(m).run()
    assert not at.exception
print("OK   Model Performance metric toggles; load errors shown:",
      [w.value[:40] for w in at.warning if "could not be loaded" in str(w.value)])
print("ALL INTERACTION SMOKE CHECKS PASSED")
