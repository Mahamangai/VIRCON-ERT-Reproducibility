from pathlib import Path
import hashlib, csv, math
root = Path(__file__).resolve().parents[1] / "results/external_operational_validation"
for line in (root / "SHA256SUMS.txt").read_text().splitlines():
    digest, name = line.split("  ", 1)
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
with (root / "Publication_Tables/Table_1_Operational_Comparison.csv").open() as f:
    rows = {r["policy"]: r for r in csv.DictReader(f)}
r = rows["B3_Frozen_Calibrated"]
assert [int(r[k]) for k in ("actual_requests", "alerts", "true_positive", "false_positive", "false_negative")] == [46,112,6,105,40]
assert math.isclose(float(r["precision"]), 6/111, abs_tol=0.00005)
assert math.isclose(float(r["recall"]), 6/46, abs_tol=0.00005)
print("PASS: aggregate checksums and selected arithmetic; not row-level recomputation or retraining")
