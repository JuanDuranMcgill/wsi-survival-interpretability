"""Mark the pending slides from order <from> on as state remote in the Beast ledger: medomics-juan processes them
(hospital_runner.py there). The Beast runner claims only state pending, so it skips them. Prints the counts."""
import sqlite3, sys
s = int(sys.argv[1])
c = sqlite3.connect("/data/processed/juan/pancan/ledger.sqlite", timeout=60, isolation_level=None)
c.execute("pragma busy_timeout=60000")
c.execute("begin immediate")
busy = c.execute("select count(*) from slides where idx>=? and state not in (\x27pending\x27,\x27remote\x27)", (s,)).fetchone()[0]
n = c.execute("update slides set state=\x27remote\x27 where idx>=? and state=\x27pending\x27", (s,)).rowcount
c.execute("commit")
print("marked remote:", n, "| already past pending (stay on the Beast):", busy)
print("states:", c.execute("select state,count(*) from slides group by state").fetchall())
