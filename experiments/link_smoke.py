"""No training, network, datasets or accelerator access."""
from pathlib import Path
import json
import os

out = Path(os.environ["WTI_OUTPUT"])
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
(out / "progress.json").write_text(json.dumps({"step": 1}))
(out / "summary.json").write_text(json.dumps({"checks_passed": 1, "training_steps": 0}))
