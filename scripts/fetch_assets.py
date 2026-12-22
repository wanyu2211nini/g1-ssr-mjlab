"""Fetch only the G1 assets used by SSR, pinned to the training revision."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/yhx1203/parkour_mjlab/4d10c8ec70be2825a12a97155cf6670262172fc5/"


def fetch(line):
    digest, name = line.split()
    target = ROOT / name
    if target.exists():
        if sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected local file, refusing to overwrite: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "15",
                        "--max-time", "180", URL + name, "-o", tmp.name], check=True)
        if sha256(tmp.read()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")
        target.hardlink_to(tmp.name)


if __name__ == "__main__":
    assets = Path(__file__).with_name("assets.sha256").read_text().splitlines()
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, assets))
    print(f"Verified {len(assets)} G1 training assets.")
