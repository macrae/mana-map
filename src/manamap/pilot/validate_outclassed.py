"""`validate-outclassed`: every record is sound and unique, and validated.json is what
the records render (roadmap Epic 5). Absent is absent."""

import json

from manamap.pilot import outclassed
from manamap.pilot.common import report_errors


def validate():
    errors = []
    seen = set()
    recs = outclassed.read_records()
    for i, r in enumerate(recs, 1):
        for p in outclassed.check_record(r):
            errors.append(f"record {i} ({r.get('card')} → {r.get('by')}): {p}")
        if r.get("pair") in seen:
            errors.append(f"record {i}: pair {r.get('pair')} recorded twice")
        seen.add(r.get("pair"))
    if outclassed.VALIDATED.is_file():
        on_disk = json.loads(outclassed.VALIDATED.read_text(encoding="utf-8"))
        if on_disk != json.loads(json.dumps(outclassed.render(recs), sort_keys=True)):
            errors.append("validated.json is not what the records render — "
                          "`manamap pilot outclassed export`")
    elif recs:
        errors.append("records exist and validated.json does not — `manamap pilot outclassed export`")
    return errors, len(recs)


def main(args=None):
    errors, n = validate()
    report_errors("outclassed", errors, ok_line=f"OK   outclassed — {n} record(s)")
