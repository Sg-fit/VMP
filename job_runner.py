#!/usr/bin/env python3
"""Run web-app analysis jobs in a separate, long-lived worker process.

app.py starts this once (`--serve`) and feeds it job folders. Keeping one warm process means the
one-time start-up cost (loading libraries and compiling librosa's fast code paths, ~15 s) is paid
when the server starts, not on every upload. It still runs outside the web server: a crash, an
out-of-memory kill or a stuck job only fails that one job, and app.py starts a fresh worker.

Usage (normally only called by app.py):
    python job_runner.py --serve       # read job folders from stdin, one per line
    python job_runner.py <job folder>  # run a single job
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

DONE_PREFIX = "@@done "  # protocol line on stdout: "@@done <job folder>"


def status_path(d):
    return Path(d) / "status.json"


def read_status(d):
    for attempt in range(20):  # Windows locks a file while it's being replaced: wait a moment and read again
        try:
            return json.loads(status_path(d).read_text(encoding="utf-8"))
        except PermissionError:
            time.sleep(0.05)
        except (OSError, json.JSONDecodeError):
            break
    return {"state": "unknown", "message": "", "unreadable": True}


def write_status(d, **changes):
    d = Path(d)
    s = read_status(d) if status_path(d).exists() else {}
    s.update(changes, updated=time.time())
    # each writer (the app, the worker, its threads) its own temporary file, then an atomic replace
    tmp = d / f"status.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(json.dumps(s), encoding="utf-8")
    for attempt in range(40):
        try:
            tmp.replace(status_path(d))
            return
        except PermissionError:  # Windows: someone is reading it right now
            time.sleep(0.05)
    tmp.replace(status_path(d))


def run_job(job_dir):
    import musicanalyze as ma

    d = Path(job_dir)
    flag = os.environ.get("MUSIC_SELFTEST_CRASH_ONCE")  # self-test only: crash the worker once, for real
    if flag and not Path(flag).exists():
        Path(flag).write_text("crashed")
        import ctypes
        ctypes.string_at(0)  # invalid memory read -> the same kind of crash as a library segfault
    try:
        files = sorted((d / "input").iterdir()) if (d / "input").is_dir() else []
        cache = os.environ.get("MUSIC_CACHE_DIR") or str(d.parent / "cache")  # shared by all jobs
        st = read_status(d)
        if st.get("mode") == "tags":
            # Finding music: tags only. None of the musician's extras (AI, MIDI, sheet music, ideas).
            import discover
            data, _ = discover.run_tags(files, d / "output", song_text=st.get("songs"), playlist_url=st.get("playlist"),
                                        progress=lambda msg: write_status(d, message=msg), cache_dir=cache,
                                        description=st.get("description"), taste=st.get("taste"))
            write_status(d, state="done", ai_pending=False, message="Done", list_name=data.get("list_name"),
                         songs_count=len(data.get("songs") or []))
            return
        llm = ma.make_llm()[0] if st.get("use_ai") else None

        def analysis_ready(report):  # show the analysis now; the AI section is filled in later
            write_status(d, state="done", ai_pending=True, message="AI ideas on the way…")
        refs = sorted((d / "reference").iterdir()) if (d / "reference").is_dir() else []
        ma.run_analysis(files, d / "output", llm, progress=lambda msg: write_status(d, message=msg),
                        melody_text=read_status(d).get("melody"), context=read_status(d).get("context"),
                        on_analysis_done=analysis_ready if llm else None, cache_dir=cache,
                        reference=refs, memory=st.get("memory"), hear=not st.get("demo"))
        write_status(d, state="done", ai_pending=False, message="Done")
        if not st.get("demo"):
            bump_stats(d.parent, tracks=len(files), jobs=1, multi=int(len(files) > 1 or bool(refs)))
    except Exception as e:
        if read_status(d).get("state") == "done":  # analysis already shown: keep it, just stop waiting for AI
            write_status(d, ai_pending=False, message="We couldn't get the AI ideas this time.")
        else:
            write_status(d, state="error", ai_pending=False,
                         message=f"Something went wrong during the analysis: {str(e)[:300]}")


def bump_stats(data_dir, **add):
    """Site-wide totals for the About page (how many tracks have been analysed, how many jobs, how many read several
    tracks together): numbers only - nothing about who, or what music. One worker runs the jobs, so no locking."""
    import json
    f = Path(data_dir) / "stats.json"
    try:
        stats = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stats = {}
    for k, v in add.items():
        key = {"tracks": "tracks_analysed", "jobs": "analyses", "multi": "multi_track"}.get(k, k)
        stats[key] = stats.get(key, 0) + v
    try:
        f.write_text(json.dumps(stats), encoding="utf-8")
    except OSError:
        pass


def warm_up():
    """Run a tiny synthetic analysis so librosa's compiled code is ready before the first real job."""
    import tempfile

    import numpy as np
    import soundfile as sf

    import musicanalyze as ma
    sr, bpm = ma.SR, 120
    t = np.arange(int(sr * 12)) / sr
    y = sum(0.15 * np.sin(2 * np.pi * f * t) for f in (220, 277.2, 329.6, 110))
    for b in np.arange(0, 12, 60 / bpm):  # a kick on every beat
        i = int(b * sr)
        n = min(len(y) - i, 2000)
        y[i:i + n] += 0.6 * np.sin(2 * np.pi * 60 * t[:n]) * np.exp(-t[:n] * 30)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "warmup.wav"
        sf.write(path, (y / np.abs(y).max() * 0.8).astype(np.float32), sr)
        ma._analyze_audio(path)


def serve():
    import faulthandler
    # If a compiled library crashes the process (segfault), print where every thread was, so the
    # cause shows up in `docker compose logs` instead of only an exit code.
    faulthandler.enable(file=sys.stderr, all_threads=True)
    if hasattr(os, "nice"):
        os.nice(10)  # low priority, so the web server and other sites stay responsive
    print(f"[worker] started (pid {os.getpid()})", file=sys.stderr, flush=True)
    # stdout carries the protocol; send everything else libraries might print to stderr.
    proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    started = time.time()
    try:
        warm_up()
        print(f"[worker] warmed up in {time.time() - started:.1f}s", file=sys.stderr)
    except Exception as e:  # warm-up is only an optimisation
        print(f"[worker] warm-up skipped: {e}", file=sys.stderr)
    proto.write("@@ready\n")
    for line in sys.stdin:
        job = line.strip()
        if job:
            print(f"[worker] starting job {Path(job).name}", file=sys.stderr, flush=True)
            run_job(job)
            proto.write(DONE_PREFIX + job + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--serve"]:
        serve()
    else:
        run_job(sys.argv[1])
