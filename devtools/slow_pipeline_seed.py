"""Make a small starter list from slow graphics builds and a trusted local PPE1 roster.

Use logs and a vk_pipelines.bin from the same game build and renderer layout. The
porter already accepts vk_pipelines.seed.bin in the profile directory. Keep
generated binary records local. A log identifies the shaders but not all
render state, so retain distinct full records sharing the same three stages.

Pass --baseline and --after to include other pipeline states observed along a
route. The primary roster must cover the route. The original starter file is
never overwritten. This selects graphics build descriptions only. No compiled
driver cache is copied.
"""
import argparse
from collections import Counter
from pathlib import Path
import re
import struct

HEADER = struct.Struct("<4sI")
STAGES = struct.Struct("<3Q")
MISS = re.compile(r"pipeline built on the replay thread in (\d+) ms \(shaders "
                  r"([0-9a-fA-F]{16}) ([0-9a-fA-F]{16}) ([0-9a-fA-F]{16}); present \d+\)")


def costs(logs, minimum_ms):
    elapsed = Counter()
    for path in logs:
        with path.open(errors="replace") as stream:
            for line in stream:
                match = MISS.search(line)
                if match and int(match[1]) >= minimum_ms:
                    elapsed[tuple(int(x, 16) for x in match.groups()[1:])] += int(match[1])
    return elapsed


def read_roster(roster):
    with roster.open("rb") as stream:
        header = stream.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError("missing PPE1 header")
        magic, size = HEADER.unpack(header)
        if magic != b"PPE1" or not STAGES.size <= size < 65536:
            raise ValueError("unexpected graphics roster layout")
        records = {}
        while record := stream.read(size):
            if len(record) != size:
                raise ValueError("incomplete final pipeline record")
            records[record] = None
    return header, records


def select(roster, elapsed, limit, *, baseline=None, after=None):
    if limit < 1:
        raise ValueError("limit must be positive")
    if (baseline is None) != (after is None):
        raise ValueError("provide both --baseline and --after")
    header, records = read_roster(roster)
    groups = {}
    for record in records:
        key = STAGES.unpack_from(record)
        if key in elapsed:
            groups.setdefault(key, []).append(record)
    # Keep each family intact. Log timestamps cannot distinguish state variants.
    selected = []
    covered = 0
    for key, _ in elapsed.most_common():
        family = groups.get(key)
        if family and len(selected) + len(family) <= limit:
            selected.extend(family)
            covered += 1
    # The replay log only reports builds taking longer than 50 ms.
    # Include the other states first encountered on the recorded route.
    if baseline is not None:
        h0, seen = read_roster(baseline)
        h1, route = read_roster(after)
        if h0 != header or h1 != header:
            raise ValueError("different pipeline record layouts")
        for record in route:
            if len(selected) >= limit:
                break
            if record in records and record not in seen and STAGES.unpack_from(record) not in groups:
                selected.append(record)
    if not selected:
        raise ValueError("no eligible records fit the record limit")
    return header + b"".join(selected), covered, len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="new local vk_pipelines.seed.bin")
    parser.add_argument("--baseline", type=Path, help="roster before a camera move or route")
    parser.add_argument("--after", type=Path, help="roster after that route, including unlogged state variants")
    parser.add_argument("--min-ms", type=int, default=100)
    parser.add_argument("--limit", type=int, default=64, help="maximum number of full pipeline records")
    args = parser.parse_args()
    if args.min_ms < 1:
        parser.error("--min-ms must be positive")
    try:
        elapsed = costs(args.logs, args.min_ms)
        data, covered, count = select(args.roster, elapsed, args.limit, baseline=args.baseline, after=args.after)
        with args.output.open("xb") as output:
            output.write(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {count} records for {covered} of {len(elapsed)} slow shader combinations")


if __name__ == "__main__":
    main()
