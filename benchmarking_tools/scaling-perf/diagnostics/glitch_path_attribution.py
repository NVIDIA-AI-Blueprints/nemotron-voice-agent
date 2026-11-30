"""Attribute each client-detected underrun to the server send path or to delivery (network/client), by joining client and server chunk times.

Usage: glitch_path_attribution.py <run_dir>   (run_dir holds diag-server/, diag-client/ and results_*/glitch_events.csv)
The client's chunk k is matched to the server's wire send k of the same session (sessions are paired by send/arrival timing).
Event categories: server_send_gap (server sent the chunk later than the previous chunk's audio length),
delivery_delay (server on time; the client received it late: network, TLS, client event loop), other.
"""

import bisect
import collections
import csv
import glob
import json
import statistics
import sys
from pathlib import Path


def load(run):
    srv = collections.defaultdict(list)
    for f in glob.glob(f"{run}/diag-server/events-*.jsonl"):
        for line in open(f):
            if '"wire_send_start"' in line:
                e = json.loads(line)
                srv[e["session"]].append((e["time_ns"], e.get("audio_ms") or 0))
    cli = collections.defaultdict(list)
    for f in glob.glob(f"{run}/diag-client/events-*.jsonl"):
        for line in open(f):
            if '"client_audio"' in line:
                e = json.loads(line)
                cli[e["session"]].append(e["time_ns"])
    for v in list(srv.values()) + list(cli.values()):
        v.sort()
    return srv, cli


def pair(srv, cli):
    """Match each client to the server session whose sends precede its arrivals by a few ms; return (session, offset)."""
    out = {}
    stimes = {s: [t for t, _ in w] for s, w in srv.items()}
    for c, a in cli.items():
        best = None
        for s, w in srv.items():
            times = stimes[s]
            ds = [(t - times[j]) / 1e6 for t in a[:40] if (j := bisect.bisect_right(times, t) - 1) >= 0]
            if len(ds) < 8:
                continue
            score = sum(1 for x in ds if 0 <= x < 30) / len(ds)
            if best is None or score > best[0]:
                best = (score, s)
        if best and best[0] >= 0.6:
            out[c] = best[1]
    return out


def main(run):
    srv, cli = load(run)
    pairs = pair(srv, cli)
    events = list(csv.DictReader(open(glob.glob(f"{run}/results_*/glitch_events.csv")[0])))
    cats = collections.Counter()
    deficits = collections.defaultdict(list)
    for e in events:
        c = e["client"]
        if c not in pairs:
            cats["unmatched"] += 1
            continue
        a, w = cli[c], srv[pairs[c]]
        k = int(e["audio_sequence"])
        i = max((j for j in (k - 1, k) if 1 <= j < len(a)), key=lambda j: a[j] - a[j - 1], default=None)
        if i is None:
            cats["unmatched"] += 1
            continue
        times = [t for t, _ in w]
        j0 = bisect.bisect_right(times, a[i - 1]) - 1  # the send the previous chunk came from (it arrived normally)
        if j0 < 0 or j0 + 1 >= len(w) or (a[i - 1] - w[j0][0]) / 1e6 > 30:
            cats["unmatched"] += 1
            continue
        send_gap = (w[j0 + 1][0] - w[j0][0]) / 1e6 - w[j0][1]
        deliver = (a[i] - w[j0 + 1][0]) / 1e6
        deliver_prev = (a[i - 1] - w[j0][0]) / 1e6
        kind = "server_send_gap" if send_gap > 20 else "delivery_delay" if deliver - deliver_prev > 20 else "other"
        cats[kind] += 1
        deficits[kind].append(float(e["deficit_ms"]))
    delays = []
    for c, sess in pairs.items():
        a, w = cli[c], srv[sess]
        best = None
        for o in range(0, 6):
            n = min(len(a), len(w) - o)
            if n < 8:
                continue
            m = statistics.median(abs((a[i] - w[i + o][0]) / 1e6) for i in range(0, n, max(1, n // 40)))
            if best is None or m < best[0]:
                best = (m, o, n)
        if best and best[0] < 60:
            _, o, n = best
            delays.extend((a[i] - w[i + o][0]) / 1e6 for i in range(n))
    delays.sort()
    q = lambda p: round(delays[min(len(delays) - 1, int(len(delays) * p))], 1) if delays else None
    res0 = {"chunks": len(delays), "delivery_delay_ms": {"p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "p999": q(0.999)},
            "late_over_50ms": sum(1 for x in delays if x > 50), "late_over_200ms": sum(1 for x in delays if x > 200)}
    res = {"events": len(events), "clients_paired": f"{len(pairs)}/{len(cli)}", "categories": dict(cats),
           "median_deficit_ms": {k: round(statistics.median(v)) for k, v in deficits.items()}, **res0}
    print(json.dumps(res))


main(sys.argv[1])
