from pipeline import X, test, name, promote, MlflowClient, mlflow
from pathlib import Path
import pandas as pd
import json
from flask import Flask, request, jsonify
from functools import lru_cache
from sklearn import metrics as m
from scipy.stats import ttest_ind, chi2_contingency
import hashlib

app = Flask(__name__)


@lru_cache(maxsize=3)
def load(v):
    return mlflow.sklearn.load_model(f"models:/{name}/{v}")


@app.post("/predict")
def predict():
    body = request.get_json()
    share = float(Path("traffic.txt").read_text())
    assert 0 <= share <= 1
    # Один ID всегда попадает в один и тот же интервал.
    bucket = int(hashlib.sha256(str(body["id"]).encode()).hexdigest(), 16) / 2**256
    c = MlflowClient()
    b = c.get_latest_versions(name, stages=["Staging"]) if bucket < share else []
    v = (b or c.get_latest_versions(name, stages=["Production"]))[0].version
    x = pd.DataFrame([body["x"]], columns=X.columns)
    p = float(load(v).predict_proba(x)[0, 1])
    row = dict(**body, group="B" if b else "A", version=v, score=p, pred=int(p >= 0.5))
    with open("requests.jsonl", "a") as out:
        out.write(json.dumps(row) + "\n")
    return jsonify(row)


def replay(version):
    start = (
        Path("requests.jsonl").stat().st_size if Path("requests.jsonl").exists() else 0
    )
    with app.test_client() as client:
        for i, row in test.iterrows():
            result = client.post(
                "/predict", json={"id": int(i), "x": row[X.columns].tolist()}
            )
            assert result.status_code == 200
    with open("requests.jsonl", "rb") as f:
        f.seek(start)
        logs = pd.DataFrame(json.loads(line) for line in f)
    logs["truth"] = logs.id.map(test.target)
    logs.drop(columns="x").to_csv("test.csv", index=False)
    report = {}
    correct = []
    for arm in "AB":
        g = logs[logs.group == arm]
        y, z = g.truth, g.pred
        correct.append((y == z).astype(int))
        report[arm] = dict(
            n=len(g),
            version=str(g.version.iloc[0]),
            accuracy=m.accuracy_score(y, z),
            precision=m.precision_score(y, z),
            recall=m.recall_score(y, z),
            f1=m.f1_score(y, z),
            auc=m.roc_auc_score(y, g.score),
            matrix=m.confusion_matrix(y, z).tolist(),
        )
    assert report["B"]["version"] == str(version)
    report["p_t"] = ttest_ind(*correct, equal_var=False).pvalue
    report["p_chi"] = chi2_contingency([[x.sum(), len(x) - x.sum()] for x in correct])[
        1
    ]
    win = max(report["p_t"], report["p_chi"]) < 0.05 and all(
        report["B"][k] > report["A"][k] for k in ["accuracy", "recall", "f1"]
    )
    if win:
        promote(version, "Production")
    else:
        promote(version, "Archived")
    report["production"] = "B" if win else "A"
    Path("report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    app.run()
