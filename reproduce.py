"""Recompute the paper's table rows from anonymous numeric records, offline."""

import argparse
import csv
from statistics import mean
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
CHECKS = [
    "revision/balance.py test",
    "revision/verify_release.py",
    "paper/build_results.py",
    "revision/report.py",
    "revision/crossed.py report",
    "revision/captions.py report",
    "revision/check_swap.py report",
    "revision/check_swap.py report --low",
    "revision/shift_control.py report",
    "revision/subject_control.py report",
    "revision/dynamics/test_controls.py",
    "revision/dynamics/report.py",
    "revision/dynamics/verify.py",
    "revision/adaptation/test_pilot.py",
    "revision/adaptation/report.py",
    "revision/adaptation/verify.py",
    "revision/coverage/oracle.py report",
    "revision/coverage/held.py report",
    "revision/coverage/tables.py",
    "revision/paired_gain/verify_gate.py",
    "revision/paired_gain/tables.py",
    "revision/paired_gain/benchmark_report.py paper/tables",
    "revision/paired_gain/verify_benchmark.py",
]


def prepare(dest):
    dest.mkdir(parents=True, exist_ok=False)
    for folder in ("paper/tables", "paper/Figures", "revision/results"):
        (dest / folder).mkdir(parents=True)
    archives = records = 0
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(name)
        src = ROOT / path
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        if name.startswith("evidence/"):
            archives += 1
            with ZipFile(src) as z:
                for item in z.infolist():
                    records += 1
                    f = Path(item.filename)
                    if (
                        f.is_absolute()
                        or ".." in f.parts
                        or "\\" in item.filename
                        or f.parts[0] not in ("ace", "revision")
                        or f.suffix not in (".json", ".npz", ".csv")
                    ):
                        raise ValueError(item.filename)
                    target = dest / f
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as out:
                        out.write(z.read(item))
        else:
            (dest / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest / path)
    if archives != 7 or records != 1135:
        raise ValueError("Unexpected evidence inventory")
    print("Verified package hashes and unpacked 1,135 records.", flush=True)


def check_quality(dest):
    # Table 4 uses equal-weight means of per-run adaptation diagnostics, not pooled counts.
    directory = dest / "revision/paired_gain/benchmark"
    with (directory / "quality.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    with (dest / "reference/gate_quality.csv").open(newline="") as handle:
        expected = list(csv.DictReader(handle))
    if len(expected) != 6:
        raise ValueError("Unexpected number of Table 4 rows")
    for row in expected:
        group = [
            r
            for r in records
            if r["protocol"] == "half"
            and r["domain"] == row["domain"]
            and r["arm"] == row["arm"]
        ]
        if len(group) != 12 or len({(r["model"], r["seed"]) for r in group}) != 12:
            raise ValueError("Incomplete Table 4 group")
        for field in ("top1", "retained", "positive_mass"):
            if format(mean(float(r[field]) for r in group), ".2f") != row[field]:
                raise ValueError(
                    f"Table 4 differs: {row['domain']}, {row['arm']}, {field}"
                )


def run(dest):
    prepare(dest)
    for i, check in enumerate(CHECKS, 1):
        script, *args = check.split()
        print(f"[{i}/{len(CHECKS)}] {check}", flush=True)
        subprocess.run(
            [sys.executable, "-I", "-B", str(dest / script), *args],
            cwd=dest,
            check=True,
        )
    generated = dest / "paper/tables"
    refs = sorted((dest / "reference").glob("*.tex"))
    if len(refs) != 38 or len(list(generated.glob("*.tex"))) != len(refs):
        raise RuntimeError("Unexpected number of table files")
    for expected in refs:
        if expected.read_bytes() != (generated / expected.name).read_bytes():
            raise ValueError(f"Table differs: {expected.name}")
    if not (dest / "paper/Figures/confidence.pdf").is_file():
        raise RuntimeError("Confidence plot missing")
    check_quality(dest)
    print(
        f"PASS: {len(CHECKS)} checks, {len(refs)} matching table files, Table 4 verified, confidence plot generated."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Keep Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument(
        "--prepare", type=Path, help="Only verify and unpack to a new directory"
    )
    opts.add_argument("--output", type=Path, help="Keep all outputs in a new directory")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare.resolve())
    elif args.output:
        run(args.output.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="ace-") as tmp:
            run(Path(tmp) / "work")
