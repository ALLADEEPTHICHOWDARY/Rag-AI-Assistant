
import json
from pathlib import Path
from datetime import datetime, timezone


class MetricsLogger:

    def __init__(self, path="traces/metrics.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    def log(self, data: dict):

        record = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            **data,
        }

        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
