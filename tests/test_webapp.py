"""End-to-end checks: the demo runs through the real pipeline and the web API serves the results."""
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ["REID_RUNS_DIR"] = str(tmp_path_factory.mktemp("runs"))
    from fastapi.testclient import TestClient
    import importlib
    import webapp.app as webapp
    importlib.reload(webapp)  # pick up REID_RUNS_DIR
    with TestClient(webapp.app) as c:
        yield c


def _wait(client, run_id, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/runs/{run_id}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.5)
    raise TimeoutError(run_id)


def test_index(client):
    r = client.get("/")
    assert r.status_code == 200 and "re-identification" in r.text


def test_demo_relinks_every_fragment(client):
    job = _wait(client, client.post("/api/runs/demo").json()["id"])
    assert job["status"] == "done", job.get("error")
    res = job["result"]
    assert len(res["tracks"]) == 9 and len(res["identities"]) == 6
    assert res["accuracy"]["precision"] == 1.0 and res["accuracy"]["recall"] == 1.0
    assert {tuple(i["tracks"]) for i in res["identities"] if len(i["tracks"]) > 1} == {(1, 11), (3, 13), (5, 15)}
    assert len(res["merges"]) == 3


def test_demo_outputs_are_served(client):
    for which in ("original", "annotated"):
        r = client.get(f"/api/runs/demo/video/{which}")
        assert r.status_code == 200 and r.headers["content-type"] == "video/webm" and len(r.content) > 10_000
    r = client.get("/api/runs/demo/file/annotated_shared_reid_groups.csv")
    assert r.status_code == 200 and r.text.startswith("reid_id")
    assert client.get("/api/runs/demo/file/..%2Fsecret").status_code == 404
    # second call is served from the cache
    assert client.post("/api/runs/demo").json()["status"] == "done"


def test_upload_runs_the_pipeline(client, tmp_path):
    from examples.make_demo import make_demo
    make_demo(tmp_path)
    with (tmp_path / "pitch.mp4").open("rb") as v, (tmp_path / "tracks.jsonl").open("rb") as d:
        r = client.post("/api/runs", files={"video": ("clip.mp4", v, "video/mp4"), "detections": ("t.jsonl", d, "application/json")})
    assert r.status_code == 200, r.text
    job = _wait(client, r.json()["id"])
    assert job["status"] == "done" and len(job["result"]["identities"]) == 6
    assert "accuracy" not in job["result"]  # no ground truth for uploads


def test_upload_rejects_bad_detections(client, tmp_path):
    (tmp_path / "bad.jsonl").write_text('{"frame": 0}\n')
    from examples.make_demo import make_demo
    make_demo(tmp_path)
    with (tmp_path / "pitch.mp4").open("rb") as v, (tmp_path / "bad.jsonl").open("rb") as d:
        r = client.post("/api/runs", files={"video": ("clip.mp4", v), "detections": ("bad.jsonl", d)})
    assert r.status_code == 400 and "missing fields" in r.json()["detail"]


def test_score_counts_pairwise_links():
    from webapp.app import score
    truth = {"a": [1, 2, 3], "b": [4]}
    s = score(truth, [{"tracks": [1, 2]}, {"tracks": [3, 4]}])
    assert s["true_links"] == 3 and s["correct_links"] == 1 and s["precision"] == 0.5
