from airflow.decorators import dag, task
from datetime import datetime
import time, json, uuid
from pathlib import Path


def call(action, arg=None):
    key = uuid.uuid4().hex
    folder = Path("/queue")
    temp = folder / (key + ".tmp")
    temp.write_text(json.dumps([action, arg]))
    temp.rename(temp.with_suffix(".job"))
    result = temp.with_suffix(".done")
    for _ in range(600):
        if result.exists():
            ok, value = json.loads(result.read_text())
            if not ok:
                raise RuntimeError(value)
            return value
        time.sleep(1)
    raise TimeoutError(action)


@dag(
    schedule="@daily", start_date=datetime(2024, 1, 1), catchup=False, max_active_runs=1
)
def digits():
    @task.short_circuit()
    def monitor():
        return call("drift")

    @task
    def automl():
        return call("train")

    @task
    def staging(run):
        return call("register", run)

    @task
    def ab(version):
        return call("replay", version)

    run = automl()
    monitor() >> run
    ab(staging(run))


dag = digits()
