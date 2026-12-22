from pipeline import drift, train, register
from app import replay
from pathlib import Path
import json
import time, traceback

queue = Path("queue")
queue.mkdir(exist_ok=True)
while not (queue / "stop").exists():
    for job in queue.glob("*.job"):
        action, arg = json.loads(job.read_text())
        job = job.rename(job.with_suffix(".running"))
        try:
            fn = {
                "drift": drift,
                "train": train,
                "register": register,
                "replay": replay,
            }[action]
            result = [True, fn() if arg is None else fn(arg)]
        except Exception:
            traceback.print_exc()
            result = [False, traceback.format_exc()]
        job.write_text(json.dumps(result))
        job.rename(job.with_suffix(".done"))
    time.sleep(0.5)
