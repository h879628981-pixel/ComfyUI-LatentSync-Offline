"""Restore only the native libraries for a 0.3.3 source checkout. No network or pip."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
WHEELS = ("opencv-python-headless", "onnxruntime-gpu")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest():
    files = {}
    for line in (ROOT / "tools/native.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if (not name.startswith("_vendor/") or ".." in path.parts or path.resolve() != path
                or ".so" not in path.name or name in files):
            raise ValueError(f"Unsafe or duplicate native destination: {name}")
        files[name] = expected
    if len(files) != 21:
        raise ValueError("Incomplete native manifest for 0.3.3")
    return files


def missing_files(files):
    missing = set()
    for name, expected in files.items():
        path = ROOT / name
        if not path.exists():
            missing.add(name)
        elif not path.is_file() or digest(path) != expected:
            raise ValueError(f"Unexpected file at {name}. Use a clean 0.3.3 checkout.")
    return missing


def restore(wheel_dir, files):
    missing = missing_files(files)
    if not missing:
        return
    sources = json.loads((ROOT / "_vendor/SOURCES.json").read_bytes())
    wheels = []
    for package in WHEELS:
        source, = (item for item in sources if item["name"] == package)
        wheel = wheel_dir / source["file"]
        if digest(wheel) != source["sha256"]:
            raise ValueError(f"Wheel SHA-256 mismatch: {wheel.name}")
        wheels.append(wheel)

    # Stage on the same filesystem. Verify every new library before exposing any.
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".native-") as temp:
        staged = {}
        for wheel in wheels:
            with ZipFile(wheel) as archive:
                for member in archive.infolist():
                    name = "_vendor/" + member.filename
                    if name not in missing:
                        continue
                    path = Path(temp) / str(len(staged))
                    with archive.open(member) as src, path.open("xb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                    if name in staged or digest(path) != files[name]:
                        raise ValueError(f"Invalid library: {name}")
                    staged[name] = path
        if missing != staged.keys():
            raise ValueError(f"Missing wheel members: {sorted(missing - staged.keys())}")
        for name, path in staged.items():
            dest = ROOT / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.resolve() != dest:
                raise ValueError(f"Refusing indirect destination: {name}")
            dest.hardlink_to(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wheel-dir", type=Path, help="Directory containing both pinned wheels")
    mode.add_argument("--check", action="store_true", help="Verify installed libraries without writing")
    args = parser.parse_args()
    try:
        files = manifest()
        if args.wheel_dir is not None:
            restore(args.wheel_dir, files)
        missing = missing_files(files)
        if missing:
            raise ValueError(f"{len(missing)} libraries missing. Run with --wheel-dir first.")
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"Native library check failed: {error}\n")
    print(f"Verified {len(files)} native libraries under _vendor/.")


if __name__ == "__main__":
    main()
