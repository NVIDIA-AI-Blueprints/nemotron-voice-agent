"""Server-side glitch and latency summary from NVA_PERF_DIAGNOSTICS events (no client/server session join needed).

Usage: server_side_summary.py <run_dir>   (run_dir holds diag-server/ and diag-client/)
Prints JSON: event-loop lag, TTS PCM supply deficits, PCM->wire queueing delay, send/sleep overshoot and per-request stage latencies.
"""

import bisect
import collections
import json
import statistics
import sys
from pathlib import Path


def audio_ms(e):
    rate, ch = e.get("sample_rate"), e.get("channels") or 1
    return e["nbytes"] * 1000 / (2 * ch * rate) if rate and e.get("nbytes") else None


def dist(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    q = lambda p: xs[min(len(xs) - 1, int(len(xs) * p))]
    return {"n": len(xs), "p50": round(q(0.5), 1), "p90": round(q(0.9), 1), "p99": round(q(0.99), 1), "max": round(xs[-1], 1)}


def available(t, a, when):
    i = bisect.bisect_right(t, when) - 1
    return a[i] if i >= 0 else 0.0


def supply_deficits(chunks):
    """chunks: [(t_ms, dur_ms)] of one response; playback starts at the first chunk. Returns deficits (ms) >20 ms."""
    credit, prev, out = chunks[0][1], chunks[0][0], []
    for t, d in chunks[1:]:
        credit -= t - prev
        if credit < -20:
            out.append(-credit)
        credit = max(0, credit) + d
        prev = t
    return out


def main(run):
    sessions = collections.defaultdict(lambda: collections.defaultdict(list))
    lag, lag_pid_max = [], collections.defaultdict(float)
    for path in sorted((run / "diag-server").glob("events-*.jsonl")):
        for line in path.open():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = e["kind"]
            if k == "event_loop_lag":
                lag.append(e["lag_ms"])
                lag_pid_max[e["pid"]] = max(lag_pid_max[e["pid"]], e["lag_ms"])
            elif k in ("tts_pcm", "wire_send_end", "wire_send_start", "transport_sleep", "audio_socket_send_end",
                       "tts_text_ready", "tts_control", "llm_output", "output_control"):
                sessions[e["session"]][k].append(e)
    r = {"sessions": len(sessions), "event_loop_lag_ms": dist(lag), "event_loop_lag_over_10ms": len(lag),
         "workers_with_lag_over_50ms": sum(1 for v in lag_pid_max.values() if v > 50), "worst_worker_lag_ms": round(max(lag_pid_max.values(), default=0), 1)}
    wire_gap_boundary, wire_gap_other = [], []
    sent_gap, supply, qdelay, over, sendms, first_pcm = [], [], [], [], [], []
    stage = collections.defaultdict(list)
    for s, ev in sessions.items():
        # Per TTS response (context): PCM arrival deficits and text->first PCM latency.
        by_ctx = collections.defaultdict(list)
        for e in ev["tts_pcm"]:
            d = audio_ms(e)
            if d:
                by_ctx[e.get("context")].append((e["time_ns"] / 1e6, d))
        texts = {}
        for e in ev["tts_text_ready"]:
            texts.setdefault(e.get("context"), e["time_ns"] / 1e6)
        for ctx, ch in by_ctx.items():
            ch.sort()
            supply.extend(supply_deficits(ch))
            if ctx in texts:
                first_pcm.append(ch[0][0] - texts[ctx])
        # PCM-> wire delay at equal cumulative audio positions.
        def curve(evs):
            t, a, tot = [], [], 0.0
            for e in sorted(evs, key=lambda x: x["time_ns"]):
                d = audio_ms(e) if "sample_rate" in e else e.get("audio_ms")
                if d:
                    tot += d
                    t.append(e["time_ns"] / 1e6)
                    a.append(tot)
            return t, a
        pt, pa = curve(ev["tts_pcm"])
        wt, wa = curve(ev["wire_send_start"])
        # Playback model across the sentences of one reply: playback starts at the reply's first PCM and the buffer drains in real
        # time. A deficit is a gap with nothing to play. Split it into "next sentence's text not ready yet" (LLM/aggregation)
        # and "text ready but PCM late" (TTS), measured from when the buffer ran empty.
        marks = sorted([(e["time_ns"] / 1e6, "reset") for e in ev["output_control"] if e.get("frame_type") == "InterruptionFrame"] +
                       [(e["time_ns"] / 1e6, "start") for e in ev["llm_output"] if e.get("frame_type") == "LLMFullResponseStartFrame"] +
                       [(e["time_ns"] / 1e6, "pcm", e) for e in ev["tts_pcm"] if audio_ms(e)], key=lambda x: x[0])
        credit, prev, ctx_seen, fresh = 0.0, None, set(), True
        for m in marks:
            if m[1] in ("reset", "start"):
                fresh = True
                continue
            t, e = m[0], m[2]
            d, ctx = audio_ms(e), e.get("context")
            if fresh or prev is None:
                credit, fresh = d, False
            else:
                credit -= t - prev
                if credit < -20:
                    empty = prev + (credit + (t - prev))  # time the buffer ran out
                    text_t = texts.get(ctx) if ctx not in ctx_seen else None
                    llm_part = max(0.0, min(text_t, t) - empty) if text_t else 0.0
                    sent_gap.append((-credit, llm_part, -credit - llm_part, text_t is not None))
                credit = max(0, credit) + d
            ctx_seen.add(ctx)
            prev = t
        # Every gap on the wire (what the client sees as a deficit): wire send later than the previous packet's audio length.
        # "boundary" = a new LLM reply or an interruption happened in between (user turn / tool follow-up, expected silence).
        bounds = [m[0] for m in marks if m[1] in ("reset", "start")]
        wev2 = sorted(ev["wire_send_start"], key=lambda x: x["time_ns"])
        for prev_e, cur_e in zip(wev2, wev2[1:]):
            exp = prev_e.get("audio_ms") or 0
            t0, t1 = prev_e["time_ns"] / 1e6, cur_e["time_ns"] / 1e6
            gap = t1 - t0 - exp
            if exp and gap > 20:
                k = bisect.bisect_right(bounds, t0)
                (wire_gap_boundary if k < len(bounds) and bounds[k] <= t1 else wire_gap_other).append(gap)
        # Late sends: a wire send that came later than the previous packet's audio length although the TTS audio for it
        # had already arrived. That is an output-path stall (event loop, send path), not a lack of TTS audio.
        if pt and wt:
            wev = sorted(ev["wire_send_start"], key=lambda x: x["time_ns"])
            cum = 0.0
            for prev, cur in zip(wev, wev[1:]):
                cum += prev.get("audio_ms") or 0
                expected = prev.get("audio_ms") or 0
                gap = (cur["time_ns"] - prev["time_ns"]) / 1e6
                due = prev["time_ns"] / 1e6 + expected
                if expected and gap > expected + 20 and available(pt, pa, due) >= cum + (cur.get("audio_ms") or 0) - 1:
                    qdelay.append(gap - expected)
        over.extend(e["overshoot_ms"] for e in ev["transport_sleep"])
        sendms.extend(e["elapsed_ms"] for e in ev["audio_socket_send_end"])
    r["tts_pcm_supply_deficits"] = {"count": len(supply), **(dist(supply) or {})}
    r["reply_gaps"] = {"count": len(sent_gap), "total": dist([g[0] for g in sent_gap]), "llm_or_aggregation_part": dist([g[1] for g in sent_gap]),
                       "tts_part": dist([g[2] for g in sent_gap]), "gaps_at_sentence_start": sum(1 for g in sent_gap if g[3]),
                       "gaps_over_20ms_llm_dominant": sum(1 for g in sent_gap if g[1] > g[2])}
    r["wire_gaps_at_reply_boundary"] = {"count": len(wire_gap_boundary), **(dist(wire_gap_boundary) or {})}
    r["wire_gaps_mid_reply"] = {"count": len(wire_gap_other), **(dist(wire_gap_other) or {})}
    r["tts_text_to_first_pcm_ms"] = dist(first_pcm)
    r["late_wire_sends_with_audio_ready_ms"] = {"count": len(qdelay), **(dist(qdelay) or {})}
    r["transport_sleep_overshoot_ms"] = dist(over)
    r["socket_send_ms"] = dist(sendms)
    print(json.dumps(r))


main(Path(sys.argv[1]))
