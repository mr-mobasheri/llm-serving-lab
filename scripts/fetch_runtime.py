"""Prefetch the large pinned CUDA wheels while the complete dependency graph resolves."""
import concurrent.futures
import email
import hashlib
import json
import re
from urllib.parse import urlsplit

from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

from fetch_demo import META, WHEELS, fetch, parallel, small


def main():
    torch = next(row for row in json.loads((META / "torch-family.json").read_text())
                 if row["name"].startswith("torch-"))
    html = (META / "torch-cu128.html").read_text()
    line = next(line for line in html.splitlines() if torch["sha256"] in line)
    expected = re.search(r'data-dist-info-metadata="sha256=([a-f0-9]{64})"', line)[1]
    contents = small(torch["url"] + ".metadata", META / "torch.METADATA")
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError("Invalid torch metadata")
    targets = {"vllm": "0.11.0", "xformers": "0.0.32.post1"}
    for spec in email.message_from_bytes(contents).get_all("Requires-Dist", []):
        dep = Requirement(spec)
        if dep.marker and not dep.marker.evaluate():
            continue
        if dep.name.startswith("nvidia-") or dep.name == "triton":
            pins = list(dep.specifier)
            if len(pins) != 1 or pins[0].operator != "==":
                raise ValueError(str(dep))
            targets[dep.name] = pins[0].version
    tag_order = {tag: i for i, tag in enumerate(sys_tags())}

    def select(target):
        name, version = target
        record = json.loads(small(f"https://pypi.org/pypi/{name}/{version}/json",
                                  META / f"{name}-{version}.json"))
        eligible = []
        for item in record["urls"]:
            if item["packagetype"] != "bdist_wheel" or item["yanked"]:
                continue
            tags = parse_wheel_filename(item["filename"])[3]
            ranks = [tag_order[tag] for tag in tags if tag in tag_order]
            if ranks:
                eligible.append((min(ranks), item["filename"], item))
        item = min(eligible)[2]
        if urlsplit(item["url"]).hostname != "files.pythonhosted.org":
            raise ValueError("Unexpected wheel origin")
        return (item["url"], WHEELS / item["filename"], item["digests"]["sha256"], item["size"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        jobs = list(pool.map(select, targets.items()))
    (META / "runtime-wheels.json").write_text(json.dumps(
        [{"url": url, "name": path.name, "sha256": digest, "size": size}
         for url, path, digest, size in jobs], indent=2))
    parallel(sorted(jobs, key=lambda job: -job[3]), workers=4)


if __name__ == "__main__":
    main()
