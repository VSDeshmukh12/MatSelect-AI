"""Supporting evidence: can the 9 input features identify the grade? (random split vs. original test rows)
Run from project root: python src/grade_identifiability.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from preprocess_grouped import load_raw, fit_preprocessor, GROUP_COL

df = load_raw()
tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)  # same split as original
prep = fit_preprocessor(df.iloc[tr])
clf = RandomForestClassifier(n_estimators=200, random_state=0).fit(prep.transform(df.iloc[tr]), df.iloc[tr][GROUP_COL])
acc = float((clf.predict(prep.transform(df.iloc[te])) == df.iloc[te][GROUP_COL]).mean())
res = {"grade_identification_accuracy_from_9_features_on_original_test_rows": round(acc, 4),
       "chance_level": round(1/df[GROUP_COL].nunique(), 4)}
Path("outputs/grouped_validation/grade_identifiability.json").write_text(json.dumps(res, indent=2)); print(res)
