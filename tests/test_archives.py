"""Offline regression checks for the reference data, links and Grafana snapshots."""
import json
import re
import unittest
from pathlib import Path

from scripts.build_replay import collect

ROOT = Path(__file__).resolve().parents[1]


class ReferenceData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = collect()

    def test_published_replay_matches_measurements(self):
        html = (ROOT / "presentation/replay.html").read_text()
        payload = html.split('<script id="data" type="application/json">')[1].split('</script>')[0]
        self.assertEqual(json.loads(payload), json.loads(json.dumps(self.data)))

    def test_unique_load_levels(self):
        runs = self.data["runs"]
        self.assertEqual(set(runs), {1, 2, 4, 8, 32})
        self.assertEqual(sum(len(run["done"]) for run in runs.values()), 160)
        self.assertEqual(runs[32]["passed"], 4)
        self.assertEqual(max(p[2] for p in runs[32]["queue"]), 28)

    def test_service_boundary(self):
        summary = {k: v["summary"] for k, v in self.data["capacity"].items()}
        self.assertEqual(max(k for k, v in summary.items() if v["pct"] >= 95), 45)
        self.assertEqual(max(summary, key=lambda k: summary[k]["goodput"]), 44)
        self.assertEqual(summary[43]["pct"], 100)
        self.assertAlmostEqual(summary[46]["goodput"], 8.55, places=2)

    def test_snapshots_are_self_contained(self):
        guide = (ROOT / "docs/grafana.md").read_text()
        for i in range(1, 5):
            uid = f"qwen-archive-{i:02}"
            dashboard = json.loads((ROOT / "monitoring/dashboards" / (uid + ".json")).read_text())
            self.assertEqual(dashboard["uid"], uid)
            self.assertIn(f"/d/{uid}/", guide)
            plots = [p for p in dashboard["panels"] if p["type"] == "timeseries"]
            self.assertEqual(len(plots), [22, 22, 23, 4][i-1])
            for plot in plots:
                for query in plot["targets"]:
                    self.assertEqual(query["queryType"], "snapshot")
                    self.assertTrue(query["snapshot"])
                    for frame in query["snapshot"]:
                        timestamps, values = frame["data"]["values"]
                        self.assertEqual(len(timestamps), len(values))
                        self.assertTrue(any(v is not None for v in values))

    def test_relative_links(self):
        files = [ROOT / "README.md"]
        for directory in ("docs", "experiments", "presentation"):
            files.extend((ROOT / directory).rglob("*.md"))
        for path in files:
            for href in re.findall(r'\]\(([^)]+)\)', path.read_text()):
                if not href.startswith(("https://", "http://", "#")):
                    self.assertTrue((path.parent / href.split("#")[0]).exists(), (path, href))
