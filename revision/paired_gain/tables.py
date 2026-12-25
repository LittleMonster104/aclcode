"""Rebuild the gated validation appendix rows from the checked development records."""

import csv
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / "paper/tables"


def read(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def rows(name, lines):
    (TABLES / (name + ".tex")).write_text(
        "".join(" & ".join(row) + r"\\" + "\n" for row in lines)
    )


def build():
    gate = read("gate/summary")
    mech = read("mechanism/summary")

    def scores(data, arm, domain):
        (v,) = [r for r in data if r["domain"] == domain and r["arm"] == arm]
        return [format(float(v[k]), ".2f") for k in ("i", "t", "mean")]

    for arm in ("no_update", "full", "b10_no_update", "b10_full"):
        for d in ("both", "educational", "coco"):
            assert scores(gate, arm, d) == scores(mech, arm, d)
    domains = []
    for arm, name in [
        ("frozen", "Frozen"),
        ("no_update", "w/o Refinement"),
        ("full", "ACE Full"),
    ]:
        domains.append(
            [name]
            + [val for d in ("coco", "educational") for val in scores(gate, arm, d)]
        )
    rows("gate_domain", domains)
    controls = []
    for k, name in [
        ("frozen", "Frozen"),
        ("no_update", "w/o Refinement"),
        ("previous", "Previous rotation"),
        ("gated_rotation", "Gated rotation"),
        ("no_source", "w/o Source"),
        ("no_center", "w/o Centering"),
        ("equal", "w/o Gating"),
        ("ordinary_targets", "Unmasked targets"),
        ("shuffle", "Shuffled targets"),
        ("independent", "Marginals only"),
        ("trace_matched", "Matched trace"),
        ("full", "ACE Full"),
    ]:
        data = mech if k in ("independent", "trace_matched") else gate
        controls.append(
            [name] + scores(data, k, "both") + scores(data, "b10_" + k, "both")
        )
    rows("gate_controls", controls)
    contrasts = read("gate/paired")
    results = []
    for d, domain in [("coco", "COCO"), ("educational", "Edu")]:
        for m, model in [("clip-vit-b32", "B/32"), ("siglip-base", "Base")]:
            vals = []
            for pre in ("", "b10_"):
                for ref in ("frozen", "no_update"):
                    for dr in ("i", "t"):
                        sub = [
                            r
                            for r in contrasts
                            if (
                                r["domain"],
                                r["model"],
                                r["arm"],
                                r["ref"],
                                r["direction"],
                            )
                            == (d, m, pre + "full", pre + ref, dr)
                        ]
                        assert {r["seed"] for r in sub} == {"42", "43", "44"} and len(
                            sub
                        ) == 3
                        avg = mean(float(r["delta"]) for r in sub)
                        star = (
                            min(float(r["lo"]) for r in sub) > 0
                            or max(float(r["hi"]) for r in sub) < 0
                        )
                        text = f"{avg:+.2f}" if abs(avg) >= 0.005 else "0.00"
                        vals.append("$" + text + (r"^{*}" if star else "") + "$")
            results.append([domain, model] + vals)
    rows("gate_deltas", results)


if __name__ == "__main__":
    build()
