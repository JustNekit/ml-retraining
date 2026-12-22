import os
from pathlib import Path


from sklearn.datasets import load_digits
from scipy.stats import ks_2samp
import mlflow
from mlflow import MlflowClient

root = Path(__file__).resolve().parent
os.chdir(root)
mlflow.set_tracking_uri("sqlite:///" + (root / "registry.db").as_posix())
name = "Parity"
X, y = load_digits(return_X_y=True, as_frame=True)
data = X.assign(target=y % 2).sample(frac=1, random_state=42)
old = data.nsmallest(450, "pixel_3_4")
rest = data.drop(old.index)
new, test = rest.iloc[:747], rest.iloc[747:]


def production():
    client = MlflowClient()
    if not client.search_registered_models(filter_string="name='Parity'"):
        return []
    return client.get_latest_versions(name, stages=["Production"])


def drift():
    # После смены модели беру эталон из ее обучающей выборки.
    active = production()
    reference = old
    if active:
        run = MlflowClient().get_run(active[0].run_id)
        if run.data.tags.get("mlflow.runName") == "winner":
            reference = new
    k = ks_2samp(reference.pixel_3_4, new.pixel_3_4).statistic
    print("KS", k)
    return bool(k > float(os.getenv("KS_LIMIT", "0.2")))


def train():
    from pycaret.classification import (
        setup,
        compare_models,
        pull,
        save_model,
        finalize_model,
    )

    setup(
        new,
        target="target",
        session_id=42,
        fold=5,
        n_jobs=1,
        verbose=False,
        log_experiment=True,
        experiment_name="digits",
        html=False,
    )
    m = compare_models(
        include=["lr", "rf", "knn", "dt", "nb"],
        sort="F1",
        errors="raise",
        verbose=False,
    )
    table = pull()
    print(table)
    table.to_csv("comparison.csv")
    best = finalize_model(m)
    save_model(best, "best_model")
    while mlflow.active_run():
        mlflow.end_run()
    with mlflow.start_run(run_name="winner") as run:
        mlflow.log_metrics(
            table.rename(columns={"TT (Sec)": "seconds"})
            .iloc[0, 1:]
            .astype(float)
            .to_dict()
        )
        mlflow.log_params(m.get_params())
        mlflow.sklearn.log_model(best, "model")
        return run.info.run_id


if __name__ == "__main__" and drift():
    print(train())


def promote(v, stage):
    MlflowClient().transition_model_version_stage(
        name,
        str(v),
        stage,
        archive_existing_versions=stage in ("Production", "Staging"),
    )


def register(run):
    c = MlflowClient()
    if not production():
        from sklearn.linear_model import LogisticRegression

        a = LogisticRegression(max_iter=2000).fit(old[X.columns], old.target)
        with mlflow.start_run(run_name="baseline") as initial:
            mlflow.sklearn.log_model(a, "model")
            version = mlflow.register_model(f"runs:/{initial.info.run_id}/model", name)
            promote(version.version, "Production")
    if c.get_run(run).data.metrics["F1"] < 0.90:
        raise ValueError("CV F1 < 0.90")
    b = mlflow.register_model(f"runs:/{run}/model", name)
    promote(b.version, "Staging")
    return b.version
