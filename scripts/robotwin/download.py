from __future__ import annotations

_CLI_HELP = 'Download RoboTwin 2.0 from the Hugging Face dataset TianxingChen/RoboTwin2.0.\n\n    python scripts/robotwin/download.py demos <raw dir>   the aloha-agilex demos: per task 50 clean and 500 randomized\n                                                          episodes (only data/, instructions/, scene_info.json, seed.txt)\n    python scripts/robotwin/download.py assets            embodiments, objects and background textures into\n                                                          $ROBOTWIN_ROOT/assets (RoboTwin environment)\n'

from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from huggingface_hub import hf_hub_download

REPO = "TianxingChen/RoboTwin2.0"
KEEP = ("data/", "instructions/", "scene_info.json", "seed.txt")
FILES = Path(__file__).with_name("files.csv")


def log(message: str) -> None:
    print(time.strftime("%m-%d %H:%M:%S"), message, flush=True)


def download(path: str, local_dir: Path) -> Path:
    for attempt in range(1, 121):
        try:
            return Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=local_dir, token=False))
        except Exception as exc:
            log(f"{path}: attempt {attempt} failed ({type(exc).__name__}: {str(exc)[:200]})")
            time.sleep(min(300, 10 * attempt))
    raise RuntimeError(f"{path}: 120 failed download attempts")


def demos(raw: Path) -> None:
    rows = list(csv.DictReader(open(FILES)))
    jobs = [(r["task"], r[f"{s}_zip_path"], int(r[f"{s}_zip_bytes"]), int(r[f"{s}_episodes"])) for s in ("clean", "rand") for r in rows]

    def one(job: tuple[str, str, int, int]) -> None:
        task, path, size, episodes = job
        top = raw / "demos" / task / Path(path).stem
        if len(list((top / "data").glob("episode*.hdf5"))) == episodes:
            return
        archive = download(path, raw / "zips")
        assert archive.stat().st_size == size, f"{path}: {archive.stat().st_size} bytes, the listing says {size}"
        with zipfile.ZipFile(archive) as z:
            z.extractall(raw / "demos" / task, members=[n for n in z.namelist() if n.split("/", 1)[-1].startswith(KEEP)])
        assert len(list((top / "data").glob("episode*.hdf5"))) == episodes, f"{path}: episodes missing after extraction"
        log(f"extracted {path}")

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(one, jobs))


def assets() -> None:
    root = Path(os.environ["ROBOTWIN_ROOT"])
    for name in ("embodiments.zip", "objects.zip", "background_texture.zip"):
        if (root / "assets" / name.removesuffix(".zip")).is_dir():
            continue
        archive = download(name, root / "assets")
        with zipfile.ZipFile(archive) as z:
            z.extractall(root / "assets")
        archive.unlink()
        log(f"unzipped {name}")
    subprocess.run([sys.executable, "script/update_embodiment_config_path.py"], cwd=root, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["demos"]:
        demos(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["assets"]:
        assets()
    else:
        raise SystemExit(_CLI_HELP)
