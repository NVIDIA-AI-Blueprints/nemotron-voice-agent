"""Sample host CPU, Pipecat CPU (all processes of the app venv, including spawned workers) and GPU use every 5 s into a JSONL file."""
import json, os, subprocess, sys, time

out = open(sys.argv[1], "a", buffering=1)
tick = os.sysconf("SC_CLK_TCK")

def pids():
    found = []
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ")
            except OSError:
                continue
            if b"/scaling-a100/venv/bin/python" in cmd and b"benchmark.py" not in cmd and b"sampler.py" not in cmd:
                found.append(int(p))
    return found

def cpu_time(pid):
    try:
        f = open(f"/proc/{pid}/stat").read().rsplit(") ", 1)[1].split()
        return (int(f[11]) + int(f[12])) / tick
    except OSError:
        return None

def host_cpu():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    return sum(v), v[3] + v[4]

prev = {p: cpu_time(p) for p in pids()}
ht, hi = host_cpu()
last = time.time()
while True:
    time.sleep(5)
    now = time.time(); dt = now - last; last = now
    cur = {p: cpu_time(p) for p in pids()}
    per = [(cur[p] - prev[p]) / dt for p in cur if p in prev and cur[p] is not None and prev[p] is not None]
    prev = cur
    t2, i2 = host_cpu()
    busy = 1 - (i2 - hi) / max(t2 - ht, 1); ht, hi = t2, i2
    out.write(json.dumps({"t": now, "host_cpu_busy_pct": round(100 * busy, 1), "pipecat_cores": round(sum(per), 2),
                          "pipecat_max_proc_cores": round(max(per, default=0), 2), "procs": len(cur)}) + "\n")
