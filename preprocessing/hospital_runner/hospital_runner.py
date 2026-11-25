#!/usr/bin/env python3
"""The Beast's pan-carcinoma runner on medomics-juan (WSL), for a share of the slides (2026-11-24, Juan: "run stuff
on both"). pancan_runner.py (preprocessing/beast_runner, the Beast clone's commit c999805) is used unchanged.

The share is the tail of manifest_order.csv (order >= SHARE_FROM in start_hospital.sh); on the Beast those slides
are set to state 'remote', which its runner never claims. Ledger idx = global order, so the two ledgers merge.

Set here, nothing in the pipeline itself (tiling, CONCH + UNI-2, output files are the Beast's):
- ORDER = manifest_order_share.csv, so this ledger holds only the share
- raw slides are deleted once processed (the WSL disk is 1 TB); the pathomic step re-downloads them from GDC
- CAP 300 slides downloaded ahead (GDC gives this network about 0.3 MB/s per stream, 8 MB/s over 24 streams, so
  the downloads run ahead while the GPU waits for the models), 24 streams, 12 tile workers, batch 128
  (31 GB RAM in WSL, 16 GB GPU)
- the status document goes to RUN_STATUS.md here and is never committed

  python -I hospital_runner.py download|process|status|init
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "beast_runner"))  # in the repo
sys.path.insert(0, HERE)  # on medomics-juan, pancan_runner.py sits next to this file
import pancan_runner as pr  # noqa: E402

pr.ORDER = f"{pr.ROOT}/manifest_order_share.csv"
pr.CAP, pr.STREAMS, pr.WORKERS, pr.BATCH = 300, 24, 12, 128
pr.SCRATCH_MIN_FREE, pr.STORAGE_MIN_FREE = 150e9, 150e9
pr.STATUS_DOC = f"{HERE}/RUN_STATUS.md"
_write_status = pr.write_status
pr.write_status = lambda commit=False: _write_status(commit=False)


def delete_raw(r):
    """Replaces the Beast's move to long-term storage: the processed raw slide is deleted."""
    if r["raw_loc"] and os.path.exists(r["raw_loc"]):
        os.remove(r["raw_loc"])
    pr.upd(r["idx"], raw_loc="DELETED")


pr.move_one = delete_raw

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        sys.exit(pr.download_service())
    elif cmd == "process":
        sys.exit(pr.process_service())
    elif cmd == "status":
        pr.init_ledger(); pr.write_status()
    elif cmd == "init":
        pr.init_ledger(); print("ledger ready")
    else:
        sys.exit("usage: hospital_runner.py download|process|status|init")
