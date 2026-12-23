"""Create a portable submission without the virtual environment or caches."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
target = ROOT / "delivery-final.zip"
excluded = {".venv", "__pycache__", ".pytest_cache", ".git"}
with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=6) as archive:
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if path.is_file() and path != target and not excluded.intersection(relative.parts):
            archive.write(path, Path("delivery-final") / relative)
print(f"{target}: {target.stat().st_size / 1024 / 1024:.2f} MiB")
