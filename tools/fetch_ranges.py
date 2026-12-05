"""Fetch only the planned byte ranges of remote safetensors shards into sparse local copies.

The plan (models/halofx-int8/fetch_plan.json, from the planning step) lists per shard the header size and the merged
data ranges of the wanted tensors. Each local file gets the real header and the wanted ranges at their real offsets;
everything else stays a hole, so safe_open can read the wanted tensors as usual.
Ranges are split into 32 MB pieces and fetched by 16 threads; finished pieces are recorded, so a rerun resumes.

usage: python fetch_ranges.py <plan.json> <out dir>
"""

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfFileSystem

PIECE = 32 << 20
plan_doc = json.load(open(sys.argv[1]))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
base, plan = plan_doc["base"], plan_doc["plan"]
fs = HfFileSystem()
done_path = out / "pieces_done.txt"
done = set(done_path.read_text().split()) if done_path.exists() else set()
lock = threading.Lock()

jobs = []
for f, p in plan.items():
    data_start = 8 + p["hdr"]
    jobs.append((f, 0, data_start))  # header
    for a, b in p["ranges"]:
        for s in range(a, b, PIECE):
            jobs.append((f, data_start + s, min(PIECE, b - s)))
size = {f: fs.info(base + f)["size"] for f in plan}
for f in plan:
    path = out / f
    if not path.exists() or path.stat().st_size != size[f]:
        with open(path, "wb") as h:
            h.truncate(size[f])  # sparse file of the real size


def fetch(job):
    f, off, n = job
    key = f"{f}:{off}:{n}"
    if key in done:
        return 0
    for i in range(20):
        try:
            data = fs.read_block(base + f, off, n)
            if len(data) == n:
                break
        except Exception as e:  # noqa: BLE001
            print("retry", key, i, str(e)[:100], flush=True)
        time.sleep(3)
    else:
        raise RuntimeError(key)
    with open(out / f, "r+b") as h:
        h.seek(off)
        h.write(data)
    with lock:
        done.add(key)
        with open(done_path, "a") as h:
            h.write(key + "\n")
    return n


total = sum(n for f, o, n in jobs if f"{f}:{o}:{n}" not in done)
got, t0 = 0, time.time()
with ThreadPoolExecutor(16) as ex:
    for fut in as_completed([ex.submit(fetch, j) for j in jobs]):
        got += fut.result()
        el = time.time() - t0
        print(f"{got / 2**30:.2f}/{total / 2**30:.2f} GiB  {got / max(el, 1e-6) / 1e6:.1f} MB/s", flush=True)
print("ALLDONE")
