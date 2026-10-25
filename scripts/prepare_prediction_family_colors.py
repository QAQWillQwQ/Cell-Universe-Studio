#!/usr/bin/env python3
"""Make a separate prediction CSV with explicit family display, never GT edits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re


def prepare(source: Path, destination: Path) -> dict:
    source, destination = source.resolve(), destination.resolve()
    report_path = destination.with_suffix(".review.json")
    if destination == source or destination.exists() or report_path.exists():
        raise FileExistsError("Choose a new destination; source and existing results are never overwritten")
    payload = source.read_bytes()
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    fields, rows = list(reader.fieldnames or ()), list(reader)
    if not rows or len(fields) != len(set(fields)):
        raise ValueError("Empty prediction or duplicate columns")
    original = [dict(row) for row in rows]
    for row in rows:
        if (None in row or any(value is None for value in row.values())
                or row.get("autoLineageReviewStatus") != "not_reviewed"
                or row.get("manualLineageLinked") != "0"
                or not row.get("autoLineageSource")):
            raise ValueError("Expected an explicitly unreviewed prediction CSV, not human GT")
        if (not row.get("nodeId") or not row.get("lineageRoot")
                or not re.fullmatch(r"#[0-9a-fA-F]{6}", row.get("lineageColor", ""))):
            raise ValueError("Every prediction needs its recorded node, family and color")
        row["lineageColorMode"] = "family"
    if "lineageColorMode" not in fields:
        fields.append("lineageColorMode")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    result = buffer.getvalue().encode("utf-8-sig")
    assert all(all(row[key] == value for key, value in old.items() if key != "lineageColorMode")
               for old, row in zip(original, rows))
    if source.read_bytes() != payload:
        raise RuntimeError("Source changed during export; retry from its saved version")
    receipt = dict(schema="prediction_family_display_v1", source=str(source), destination=str(destination),
        source_sha256=hashlib.sha256(payload).hexdigest(), csv_sha256=hashlib.sha256(result).hexdigest(),
        rows=len(rows), families=len({row["lineageRoot"] for row in rows}),
        changed_fields=["lineageColorMode"], geometry_and_links_unchanged=True,
        review_status="not_reviewed", manualLineageLinked="0",
        requirement="Studio with prediction family color support; colors do not certify lineage correctness")
    with destination.open("xb") as stream:
        stream.write(result)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.destination), indent=2, ensure_ascii=False))
