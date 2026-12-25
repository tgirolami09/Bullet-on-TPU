#!/usr/bin/env python3
"""Summarise a serialized tensorflow.profiler.XSpace (as written by BULLET_TPU_PROFILE).

    python3 kaggle/xspace.py PROFILE [--top N] [--plane SUBSTRING]

For each device plane and line, prints the events with the largest total duration, with the
`long_name` (HLO text) of each where the profiler recorded one. Self-contained protobuf decoding
(no tensorflow / xprof needed).
"""

import argparse
import collections
import struct


def fields(buf):
    """Yield (field number, wire type, value) of a protobuf message."""
    i, n = 0, len(buf)
    while i < n:
        key, i = varint(buf, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, i = varint(buf, i)
        elif wt == 1:
            v, i = buf[i:i + 8], i + 8
        elif wt == 2:
            ln, i = varint(buf, i)
            v, i = buf[i:i + ln], i + ln
        elif wt == 5:
            v, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"wire type {wt}")
        yield num, wt, v


def varint(buf, i):
    x = s = 0
    while True:
        b = buf[i]
        i += 1
        x |= (b & 0x7F) << s
        s += 7
        if b < 0x80:
            return x, i


def stat(buf):
    out = {}
    for num, wt, v in fields(buf):
        if num == 1:
            out["id"] = v
        elif num == 2:
            out["value"] = struct.unpack("<d", v)[0]
        elif num in (3, 4, 7):
            out["value"] = v
        elif num in (5, 6):
            out["value"] = bytes(v).decode("utf-8", "replace")
    return out


def plane(buf):
    p = {"name": "", "lines": [], "meta": {}, "stat_meta": {}}
    for num, wt, v in fields(buf):
        if num == 2:
            p["name"] = bytes(v).decode()
        elif num == 3:
            line = {"name": "", "events": []}
            for n2, _, v2 in fields(v):
                if n2 == 2:
                    line["name"] = bytes(v2).decode()
                elif n2 == 11 and not line["name"]:
                    line["name"] = bytes(v2).decode()
                elif n2 == 4:
                    ev = {"meta": 0, "dur": 0, "off": 0}
                    for n3, _, v3 in fields(v2):
                        if n3 == 1:
                            ev["meta"] = v3
                        elif n3 == 3:
                            ev["dur"] = v3
                        elif n3 == 2:
                            ev["off"] = v3
                    line["events"].append(ev)
            p["lines"].append(line)
        elif num in (4, 5):
            key, val = 0, b""
            for n2, _, v2 in fields(v):
                if n2 == 1:
                    key = v2
                elif n2 == 2:
                    val = v2
            if num == 4:
                m = {"name": "", "stats": []}
                for n3, _, v3 in fields(val):
                    if n3 == 2:
                        m["name"] = bytes(v3).decode("utf-8", "replace")
                    elif n3 == 4 and not m["name"]:
                        m["name"] = bytes(v3).decode("utf-8", "replace")
                    elif n3 == 5:
                        m["stats"].append(stat(v3))
                p["meta"][key] = m
            else:
                for n3, _, v3 in fields(val):
                    if n3 == 2:
                        p["stat_meta"][key] = bytes(v3).decode()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--plane", default="TPU:0")
    ap.add_argument("--width", type=int, default=220)
    a = ap.parse_args()

    data = open(a.path, "rb").read()
    planes = [plane(v) for num, _, v in fields(data) if num == 1]
    print("planes:", ", ".join(f"{p['name']} ({sum(len(l['events']) for l in p['lines'])} events)" for p in planes))

    for p in planes:
        if a.plane not in p["name"]:
            continue
        for line in p["lines"]:
            if not line["events"]:
                continue
            total = collections.Counter()
            count = collections.Counter()
            for ev in line["events"]:
                total[ev["meta"]] += ev["dur"]
                count[ev["meta"]] += 1
            start = min(ev["off"] for ev in line["events"])
            end = max(ev["off"] + ev["dur"] for ev in line["events"])
            busy = sum(total.values())
            print(f"\n== {p['name']} / {line['name']}: {len(line['events'])} events, "
                  f"busy {busy / 1e9:.3f} ms of {(end - start) / 1e9:.3f} ms span")
            for mid, dur in total.most_common(a.top):
                m = p["meta"].get(mid, {"name": str(mid), "stats": []})
                print(f"{dur / 1e9:10.3f} ms {count[mid]:5d}x  {m['name']}"[: a.width])
                for s in m["stats"]:
                    name = p["stat_meta"].get(s.get("id"), "")
                    if name in ("long_name", "hlo_category", "tf_op") and isinstance(s.get("value"), str):
                        print(f"{'':20}{name}: {s['value']}"[: a.width])


if __name__ == "__main__":
    main()
