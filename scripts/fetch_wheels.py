"""Use the host pip 24 resolver with persistent, resumable wheel transfers."""
import concurrent.futures
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

from pip._internal.cli.main import main
from pip._internal.network.download import BatchDownloader, Downloader

from fetch_demo import META, WHEELS, fetch


def wheel(link):
    if link.hash_name != "sha256" or urlsplit(link.url).scheme != "https":
        raise ValueError(f"Expected an HTTPS wheel with an index SHA256: {link.filename}")
    path = WHEELS / Path(link.filename).name
    metadata = META / "wheel-sources"
    metadata.mkdir(exist_ok=True)
    record = {"name": path.name, "sha256": link.hash, "url": link.url_without_fragment}
    (metadata / (path.name + ".json")).write_text(json.dumps(record))
    file = fetch(record["url"], path, record["sha256"])
    return str(file), "application/zip"


original_download = Downloader.__call__


def download_one(self, link, location):
    if link.filename.endswith(".whl"):
        return wheel(link)
    return original_download(self, link, location)


def download_batch(self, links, location):
    prefetched = {row["name"] for filename in ("torch-family.json", "runtime-wheels.json")
                  if (META / filename).exists()
                  for row in json.loads((META / filename).read_bytes())}
    ordered = sorted(links, key=lambda link: link.filename in prefetched)
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        jobs = {pool.submit(wheel, link): link for link in ordered}
        for job in concurrent.futures.as_completed(jobs):
            yield jobs[job], job.result()


if __name__ == "__main__":
    Downloader.__call__ = download_one
    BatchDownloader.__call__ = download_batch
    indices = []
    for package in ("torch", "torchvision", "torchaudio"):
        indices.extend(["--find-links", (META / f"{package}-cu128.html").as_uri()])
    sys.exit(main(["--isolated", "--disable-pip-version-check", "--cache-dir",
                   str(META / "pip-cache"), "download", "--dest", str(WHEELS),
                   "--index-url", "https://pypi.org/simple", "--only-binary=:all:",
                   "--timeout", "60", "--retries", "4", *indices,
                   "torch==2.8.0+cu128", "torchvision==0.23.0+cu128", "torchaudio==2.8.0+cu128",
                   "vllm[bench]==0.11.0", "transformers==4.56.2"]))
