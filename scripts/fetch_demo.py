"""Download and verify the lab assets. Run each group again to resume it."""
import concurrent.futures
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import unquote, urljoin, urlsplit


ROOT = Path(__file__).resolve().parents[1] / "downloads"
META = ROOT / "metadata"
WHEELS = ROOT / "wheels"
MODEL = ROOT / "model" / "Qwen2.5-0.5B-Instruct"
MONITOR = ROOT / "monitoring"
CURL = ["curl", "--silent", "--show-error", "--fail", "--location",
        "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "18",
        "--speed-limit", "512", "--speed-time", "50"]


def small(url, dest):
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        subprocess.run(CURL + ["--compressed", "--retry", "3", "--max-time", "150",
                               "--output", str(tmp), url], check=True)
        tmp.replace(dest)
    return dest.read_bytes()


def matches(path, digest, size):
    if not path.exists() or (size is not None and path.stat().st_size != size):
        return False
    with path.open("rb") as stream:
        if len(digest) == 40:
            hasher = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        else:
            hasher = hashlib.file_digest(stream, "sha256")
    return hasher.hexdigest() == digest


def fetch(url, dest, digest, size=None):
    if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", digest):
        raise ValueError(f"Missing file fingerprint for {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    locks = META / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / dest.name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if matches(dest, digest, size):
            return dest
        part = dest.with_name(dest.name + ".part")
        if matches(part, digest, size):
            part.replace(dest)
            return dest
        for attempt in range(7):
            print(f"GET {dest.name} from byte {part.stat().st_size if part.exists() else 0}", flush=True)
            result = subprocess.run(CURL + ["--continue-at", "-", "--output", str(part), url])
            if result.returncode == 0:
                if matches(part, digest, size):
                    part.replace(dest)
                    print(f"OK {dest.name} {dest.stat().st_size}", flush=True)
                    return dest
                part.rename(part.with_name(part.name + f".bad-{time.time_ns()}"))
            elif result.returncode == 33 and part.exists():
                # The origin cannot resume this file. Keep the old partial as fallback.
                part.rename(part.with_name(part.name + f".no-range-{time.time_ns()}"))
            time.sleep(min(2 ** attempt, 45))
    raise RuntimeError(f"Transfer incomplete: {dest.name}")


def parallel(jobs, workers=4):
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, *job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def model():
    repo = "Qwen/Qwen2.5-0.5B-Instruct"
    record = json.loads(small(f"https://huggingface.co/api/models/{repo}?blobs=true",
                              META / "model-revision.json"))
    wanted = {"config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
              "tokenizer_config.json", "merges.txt", "vocab.json", "LICENSE", "README.md"}
    jobs = []
    for item in record["siblings"]:
        name = item["rfilename"]
        if name in wanted:
            digest = item.get("lfs", {}).get("sha256") or item["blobId"]
            jobs.append((f"https://huggingface.co/{repo}/resolve/{record['sha']}/{name}",
                         MODEL / name, digest, item["size"]))
    if not {"model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"}.issubset(
            job[1].name for job in jobs):
        raise ValueError("Incomplete model listing")
    parallel(jobs)


def monitoring():
    prom = "prometheus-3.13.7.linux-amd64.tar.gz"
    grafana = "grafana_13.2.2_34846740809_linux_amd64.tar.gz"
    parallel([
        ("https://github.com/prometheus/prometheus/releases/download/v3.13.7/" + prom,
         MONITOR / prom, "69b8fa6c5edd912da5f5ad1d8a89520c325cd859a0838b30bf98621e593dac89"),
        ("https://dl.grafana.com/grafana/release/13.2.2/" + grafana,
         MONITOR / grafana, "9662c838a09824fdb072e5f6fbdd45b62cf541b20f3d609ea5011e6e5f544c8f"),
    ])


def dashboard():
    url = ("https://api.github.com/repos/vllm-project/vllm/contents/"
           "examples/online_serving/prometheus_grafana?ref=v0.11.0")
    listing = json.loads(small(url, META / "dashboard-files.json"))
    examples = [item for item in listing if item["name"] in
                {"grafana.json", "prometheus.yaml", "prometheus.yml"}]
    if not any(item["name"] == "grafana.json" for item in examples):
        raise ValueError("Grafana example was not found in the release")
    parallel([(item["download_url"], MONITOR / "vllm-examples" / item["name"],
               item["sha"], item["size"]) for item in examples])


def torch_family():
    from html.parser import HTMLParser

    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.urls = []

        def handle_starttag(self, tag, attrs):
            if tag == "a" and "href" in dict(attrs):
                self.urls.append(dict(attrs)["href"])

    def job(name, version):
        index = f"https://download.pytorch.org/whl/cu128/{name}/"
        links = Links()
        links.feed(small(index, META / f"{name}-cu128.html").decode())
        filename = f"{name}-{version}+cu128-cp312-cp312-manylinux_2_28_x86_64.whl"
        for href in links.urls:
            url = urlsplit(urljoin(index, href))
            if unquote(url.path.split("/")[-1]) == filename and url.fragment.startswith("sha256="):
                return (url._replace(fragment="").geturl(), WHEELS / filename, url.fragment[7:])
        raise ValueError(f"Missing pinned wheel: {filename}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(job, name, ver) for name, ver in
                 [("torch", "2.8.0"), ("torchvision", "0.23.0"), ("torchaudio", "2.8.0")]]
        jobs = [task.result() for task in tasks]
    (META / "torch-family.json").write_text(json.dumps(
        [{"url": url, "name": path.name, "sha256": digest} for url, path, digest in jobs], indent=2))
    parallel(jobs)


if __name__ == "__main__":
    for folder in (META, WHEELS, MODEL, MONITOR):
        folder.mkdir(parents=True, exist_ok=True)
    actions = {"model": model, "monitoring": monitoring, "torch": torch_family,
               "dashboard": dashboard}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(actions[group]) for group in sys.argv[1:]]
        for future in concurrent.futures.as_completed(futures):
            future.result()
