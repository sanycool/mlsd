import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = handle.name
        handle.write(payload)
    os.replace(temporary, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_version():
    h = hashlib.sha256()
    paths = sorted([*ROOT.glob("src/*.py"), *ROOT.glob("data/*.py"), *ROOT.glob("tests/*.py"),
                    *ROOT.glob("configs/*.json"), ROOT / "requirements.txt", ROOT / "run.py",
                    ROOT / "CONTRACT.md"])
    for path in paths:
        h.update(path.relative_to(ROOT).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()
