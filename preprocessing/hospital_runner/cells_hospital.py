#!/usr/bin/env python3
"""Check E cell tier for medomics-juan's share (2026-12-02, Juan: use its idle GPU). Its 1,499 slides were deleted after
the pre-processing, so they are downloaded again from GDC, counted with HoVer-Net and HistoPLUS by cells_run.py (the
same windows as on the Beast: same tissue labels, coords and seed), and deleted again.

The GDC service is pancan_runner's, unchanged, on a separate ledger (cells_ledger.sqlite) and inbox, so the
pre-processing ledger is never touched. A slide is deleted once both cell tables exist (janitor marks it done; the
download service's mover deletes it), or after 6 hours on disk without them (marked failed_process, then deleted).

  python -I cells_hospital.py download   (env pilot)  GDC service, CAP slides on disk at most
  python -I cells_hospital.py janitor                 one pass: done / failed, as above (a <slide>.failed marker from
                                                      cells_run counts as handled)
  python -I cells_hospital.py requeue                 failed_process slides back to pending
  python -I cells_hospital.py status                  counts per state and cell tables made
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "beast_runner"))  # in the repo
sys.path.insert(0, HERE)  # on medomics-juan, pancan_runner.py sits next to this file
import pancan_runner as pr  # noqa: E402

pr.LEDGER = f"{pr.ROOT}/cells_ledger.sqlite"
pr.ORDER = f"{pr.ROOT}/manifest_order_share.csv"
pr.INBOX = "/data/scratch/juan/cells_inbox"
pr.CAP, pr.STREAMS = 60, 32
pr.SCRATCH_MIN_FREE = 150e9
pr.write_status = lambda commit=False: None  # no status document for this run
MODELS = ("hovernet", "histoplus")
STALE_S = 6 * 3600


def tables(r):
    stem = r["file_name"].rsplit(".", 1)[0]
    return [f"{pr.ROOT}/cells_{m}/{r['type']}/{stem}.npz" for m in MODELS]


def delete_raw(r):
    if r["raw_loc"] and os.path.exists(r["raw_loc"]):
        os.remove(r["raw_loc"])
    pr.upd(r["idx"], raw_loc="DELETED")


pr.move_one = delete_raw


def skip_unlabelled():
    """Slides without tissue labels (failed in the pre-processing) are never downloaded."""
    with pr.txn() as c:
        for r in c.execute("select idx, file_name, type from slides where state='pending'").fetchall():
            stem = r["file_name"].rsplit(".", 1)[0]
            if not os.path.exists(f"{pr.ROOT}/tissue_labels_stroma/{r['type']}/{stem}.pt"):
                c.execute("update slides set state='skipped', error='no tissue labels' where idx=?", (r["idx"],))


def handled(t):
    """A model's table exists, or its failure marker (cells_run writes <slide>.failed with the error)."""
    return os.path.exists(t) or os.path.exists(t[:-4] + ".failed")


def requeue():
    """Slides given up on (failed_process, already deleted) go back to pending, to be downloaded and counted again."""
    with pr.txn() as c:
        n = c.execute("update slides set state='pending', next_try=0, error=null where state='failed_process'").rowcount
    pr.log(f"requeued {n}")


def janitor():
    n_done = n_failed = 0
    for r in pr.db().execute("select * from slides where state='downloaded'").fetchall():
        if all(handled(t) for t in tables(r)):
            pr.upd(r["idx"], state="done", t_done=pr.now()); n_done += 1
        elif r["t_download"] and pr.now() - r["t_download"] > STALE_S:
            pr.upd(r["idx"], state="failed_process", error="cells: no tables after 6 h"); n_failed += 1
    pr.log(f"janitor: {n_done} done, {n_failed} failed")


def status():
    rows = pr.db().execute("select state, count(*) n, sum(size)/1e9 gb from slides group by state").fetchall()
    for r in rows:
        print(f"{r['state']:16s} {r['n']:5d} {r['gb']:8.1f} GB")
    for m in MODELS:
        n = sum(len(fs) for _, _, fs in os.walk(f"{pr.ROOT}/cells_{m}"))
        print(f"cells_{m}: {n} tables")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        pr.init_ledger(); skip_unlabelled()
        sys.exit(pr.download_service())
    elif cmd == "janitor":
        janitor()
    elif cmd == "requeue":
        requeue()
    elif cmd == "status":
        status()
    else:
        sys.exit("usage: cells_hospital.py download|janitor|status")
