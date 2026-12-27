"""Verify an offline pip resolution, saved wheel sources and the non-Python assets."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

from fetch_demo import META, MODEL, MONITOR, ROOT, WHEELS, matches


def read(name):
    return json.loads((META / name).read_bytes())


def main():
    report = META / "offline-resolution.json"
    subprocess.run([sys.executable, "-B", "-m", "pip", "--isolated",
                    "--disable-pip-version-check", "install", "--dry-run",
                    "--ignore-installed", "--no-cache-dir", "--no-index",
                    "--find-links", str(WHEELS), "--only-binary=:all:",
                    "--report", str(report), "vllm[bench]==0.11.0", "torch==2.8.0+cu128",
                    "torchvision==0.23.0+cu128", "torchaudio==2.8.0+cu128",
                    "transformers==4.56.2"], check=True)
    sources = {}
    for row in read("torch-family.json") + read("runtime-wheels.json"):
        sources[row["name"]] = row["sha256"]
    for path in (META / "wheel-sources").glob("*.json"):
        row = json.loads(path.read_bytes())
        sources[row["name"]] = row["sha256"]

    checksums = {}
    pins = []
    for item in read("offline-resolution.json")["install"]:
        name = Path(unquote(urlsplit(item["download_info"]["url"]).path)).name
        path = WHEELS / name
        digest = sources[name]
        if not matches(path, digest, None):
            raise ValueError(f"Incorrect wheel: {name}")
        checksums[path] = digest
        package = item["metadata"]
        pins.append(f"{package['name']}=={package['version']} --hash=sha256:{digest}")

    model = read("model-revision.json")
    for item in model["siblings"]:
        if item["rfilename"] == ".gitattributes":
            continue
        path = MODEL / item["rfilename"]
        digest = item.get("lfs", {}).get("sha256") or item["blobId"]
        if not matches(path, digest, item["size"]):
            raise ValueError(f"Incorrect model file: {path.name}")
        with path.open("rb") as stream:
            checksums[path] = hashlib.file_digest(stream, "sha256").hexdigest()

    archives = {
        "grafana_13.2.2_34846740809_linux_amd64.tar.gz": "9662c838a09824fdb072e5f6fbdd45b62cf541b20f3d609ea5011e6e5f544c8f",
        "prometheus-3.13.7.linux-amd64.tar.gz": "69b8fa6c5edd912da5f5ad1d8a89520c325cd859a0838b30bf98621e593dac89",
    }
    for name, digest in archives.items():
        path = MONITOR / name
        if not matches(path, digest, None):
            raise ValueError(f"Incorrect monitoring binary archive: {name}")
        checksums[path] = digest
    for item in read("dashboard-files.json"):
        if item["name"] in {"grafana.json", "prometheus.yaml", "prometheus.yml"}:
            path = MONITOR / "vllm-examples" / item["name"]
            if not matches(path, item["sha"], item["size"]):
                raise ValueError(f"Incorrect monitoring example: {path.name}")
            with path.open("rb") as stream:
                checksums[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    (ROOT / "requirements.lock").write_text("\n".join(sorted(pins, key=str.lower)) + "\n")
    (ROOT / "SHA256SUMS").write_text("".join(
        f"{digest}  {path.relative_to(ROOT)}\n" for path, digest in sorted(checksums.items())))
    print(f"Verified {len(pins)} Python packages and {len(checksums) - len(pins)} other files.")
    print(f"Payload bytes: {sum(path.stat().st_size for path in checksums)}")


if __name__ == "__main__":
    main()
