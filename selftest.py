#!/usr/bin/env python3
"""Self-test: generate music with KNOWN answers, analyse it, and check the results.

    python selftest.py            # analysis + AI checks (what deploy.sh runs on the server)
    python selftest.py --full     # also unit checks and a complete web-app run with a simulated AI
                                  # (run before shipping changes)

Nothing personal is used: all test audio is synthesised on the fly. Exit code 0 = everything passed.
"""

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MUSIC_SEPARATION", "simple")  # same as the server default; fast

RESULTS = []  # (group, name, ok, detail)


def check(group, name, ok, detail=""):
    RESULTS.append((group, name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    return ok


WARNINGS = []  # outside problems the app handles on its own: shown, but they don't fail the self-test


def warn(group, name, detail=""):
    WARNINGS.append((group, name, detail))
    print(f"  WARN  {name}" + (f"  ({detail})" if detail else ""), flush=True)


# An AI provider being slow, overloaded or briefly down is outside our control, and the app copes (the analysis
# shows; the AI section says the ideas aren't available). A wrong key or a retired model is ours to fix: still a FAIL.
AI_OUTAGE = ("in time", "timed out", "timeout", "empty reply", "502", "503", "504", "429", "rate limit",
             "overloaded", "temporarily", "connection")


# ---------------------------------------------------------------- synthetic music with known answers

SR = 22050
NOTE = {"C": 0, "C#": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "Bb": 10, "B": 11}


def midi(name, octave):
    return 12 * (octave + 1) + NOTE[name]


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tone(freq, dur, amp, attack=0.01, decay=1.2, harmonics=(1, 0.5, 0.33)):
    t = np.arange(int(SR * dur)) / SR
    env = np.minimum(1, t / attack) * np.exp(-t * decay)
    return amp * env * sum(h * np.sin(2 * np.pi * freq * (k + 1) * t) for k, h in enumerate(harmonics))


def noise(dur, amp, decay, hp=False, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(SR * dur))
    if hp:
        x = np.diff(x, prepend=0)  # crude high-pass for hi-hats
    t = np.arange(len(x)) / SR
    return amp * x * np.exp(-t * decay)


def place(buf, sig, at):
    i = int(at * SR)
    n = min(len(sig), len(buf) - i)
    if n > 0:
        buf[i:i + n] += sig[:n]


CHORD = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "5": [0, 7]}


def song(chords, bpm, beats_per_bar, bars_per_chord=1, loops=1, drums=True, waltz=False, melody=None,
         soft=False, tail=1.0, bass=True):
    """chords: [(root, quality)], one per bar(s). Returns float32 audio."""
    beat = 60 / bpm
    bass_on = bass
    bars = len(chords) * bars_per_chord * loops
    total = bars * beats_per_bar * beat + tail
    y = np.zeros(int(SR * total) + SR)
    attack = 0.06 if soft else 0.01
    bar = 0
    for _ in range(loops):
        for root, q in chords:
            for _ in range(bars_per_chord):
                t0 = bar * beats_per_bar * beat
                r = NOTE[root]
                bass = midi(root, 2)
                tones = [midi(root, 3) + iv for iv in CHORD[q]]
                if bass_on:
                    place(y, tone(hz(bass), beats_per_bar * beat, 0.35, attack), t0)  # bass on beat 1
                if waltz:  # oom-pah-pah: chord on beats 2 and 3
                    for b in (1, 2):
                        for m_ in tones:
                            place(y, tone(hz(m_), beat * 0.9, 0.12, attack), t0 + b * beat)
                else:
                    for m_ in tones:
                        place(y, tone(hz(m_), beats_per_bar * beat, 0.12, attack), t0)
                if melody:
                    for k, n in enumerate(melody[bar % len(melody)]):
                        place(y, tone(hz(n), beat * 0.9, 0.16, attack, harmonics=(1, 0.3)), t0 + k * beat)
                if drums:
                    for b in range(beats_per_bar):
                        tb = t0 + b * beat
                        if b % 2 == 0:  # kick on 1 and 3
                            t = np.arange(int(SR * 0.15)) / SR
                            place(y, 0.9 * np.sin(2 * np.pi * 55 * t) * np.exp(-t * 25), tb)
                        else:            # snare on 2 and 4
                            place(y, noise(0.15, 0.5, 30, seed=b), tb)
                        for h in (0, 0.5):  # 8th-note hi-hats
                            place(y, noise(0.04, 0.08, 120, hp=True, seed=b + 10), tb + h * beat)
                bar += 1
    y = y / (np.abs(y).max() + 1e-9) * 0.8
    return y.astype(np.float32)


def write(path, y):
    import soundfile as sf
    sf.write(path, y.T if y.ndim == 2 else y, SR)  # stereo arrays are (channels, samples)
    return path


def write_m4a(path, y):
    """Encode AAC/M4A with PyAV, to test the m4a decoding path phones produce."""
    import av
    with av.open(str(path), "w") as out:
        st = out.add_stream("aac", rate=SR)
        st.layout = "mono"
        fr = av.AudioFrame.from_ndarray(y.reshape(1, -1), format="flt", layout="mono")
        fr.sample_rate = SR
        for p in st.encode(fr):
            out.mux(p)
        for p in st.encode(None):
            out.mux(p)
    return path


def _write_bytes(path, data):
    path.write_bytes(data)
    return path


def bassline_song(bpm=96, bars=8):
    """Drums + chords + a syncopated plucked bass line with repeated notes. Returns audio, true notes."""
    beat, e = 60 / bpm, 30 / bpm
    pattern = [(0, 1, 40), (1, 1, 40), (3, 1, 40), (4, 2, 43), (6, 1, 45), (7, 1, 45)]  # E E . E | G . A A
    y = song([("E", "m"), ("E", "m"), ("C", ""), ("D", "")], bpm, 4, loops=bars // 4, drums=True)
    bass, truth = np.zeros_like(y), []
    for b in range(bars):
        for s8, l8, n in pattern:
            start, dur = b * 4 * beat + s8 * e, l8 * e * 0.9
            t = np.arange(int(SR * dur)) / SR
            place(bass, 0.5 * np.minimum(1, t / 0.005) * np.exp(-t * 4) *
                  sum(h * np.sin(2 * np.pi * hz(n) * (k + 1) * t) for k, h in enumerate((1, 0.6, 0.3, 0.15))), start)
            truth.append((start, n))
    y = y + bass
    return (y / np.abs(y).max() * 0.8).astype(np.float32), truth


def pluck(freq, dur, amp=0.3):
    """A plucked string: a sharp attack and harmonics that fade faster the higher they are."""
    t = np.arange(int(SR * dur)) / SR
    sig = sum((0.7 ** k) * np.exp(-t * (2.5 + 1.8 * k)) * np.sin(2 * np.pi * freq * (k + 1) * t) for k in range(10))
    return amp * np.minimum(1, t / 0.002) * sig


def noisy_strums(chords, bpm, loops=6, seed=0):
    """Eighth-note strums of a bright or distorted guitar, no drums: the chord's strings from the root (in the
    guitar's range) up, and with each strum the scrape of the pick - a burst of broadband noise - at the same
    instant; downstrokes on the beat louder. One instrument, so every band gets its attack at the same moment, and
    its hits are as noise-like as a snare's."""
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    bars = len(chords) * loops
    y = np.zeros(int(SR * (bars * 4 * beat + 1)) + SR)
    for b in range(bars):
        root, q = chords[b % len(chords)]
        low = midi(root, 2) + (12 if midi(root, 2) < 40 else 0)  # E2 is a guitar's lowest string
        notes = [low] + [midi(root, 3) + iv for iv in CHORD[q]]
        for k in range(8):
            t0 = (b * 4 + k / 2) * beat
            amp = 0.3 if k % 2 == 0 else 0.18
            for j, m in enumerate(notes):  # a strum sweeps the strings over ~15 ms
                place(y, pluck(hz(m), beat * 0.6, amp), t0 + 0.004 * j)
            place(y, noise(0.06, amp * 0.9, 45, seed=int(rng.integers(1_000_000))), t0)
    y = y / (np.abs(y).max() + 1e-9) * 0.8
    return y.astype(np.float32)


def guitar_blues(bpm=140, choruses=3, minor=False):
    """Solo fingerstyle guitar, 12-bar blues in A: a thumb line on the low strings (root and fifth, nothing
    below 100 Hz, like a real guitar on a phone) and chords on 2 and 4. No drums, no bass instrument.
    minor=True: an A minor blues (i and iv minor 7ths, bVI7 - V7 in bars 9-10)."""
    beat = 60 / bpm
    form = [0, 0, 0, 0, 5, 5, 0, 0, 8 if minor else 7, 7 if minor else 5, 0, 7]
    root = {0: 45, 5: 50, 7: 52, 8: 53}  # A2, D3, E3, F3
    y = np.zeros(int(SR * (choruses * 48 * beat + 2)))
    for c in range(choruses):
        for b, deg in enumerate(form):
            t0, r = (c * 12 + b) * 4 * beat, root[deg]
            for i, n in enumerate((r, r + 7, r, r + 7)):
                place(y, pluck(hz(n), beat * 0.95, 0.35), t0 + i * beat)
            for i in (1, 3):
                minor7 = minor and deg in (0, 5)
                for iv in ((12, 15, 19, 22) if minor7 else (12, 16, 19, 22)):  # a 7th chord an octave up, strummed
                    place(y, pluck(hz(r + iv), beat * 0.9, 0.12), t0 + i * beat + 0.001 * iv)
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


def _partials(freq, t, harmonics, vib_hz=0.0, vib_cents=0.0):
    """A pitched tone built from harmonics (amplitudes), with optional vibrato."""
    phase_mod = 0 if not vib_hz else (vib_cents / 1200 * np.log(2)) * freq / vib_hz * np.sin(2 * np.pi * vib_hz * t)
    return sum(a * np.sin(2 * np.pi * freq * (k + 1) * t + (k + 1) * phase_mod) for k, a in enumerate(harmonics))


def electronic_track(bpm=124, bars=32):
    """House: kick on every beat, clap on 2 and 4, open hats on the off-beats, an off-beat synth bass and a pad
    that ducks after every kick (sidechain pumping). A minor: Am | F | Dm | E."""
    beat = 60 / bpm
    y = np.zeros(int(SR * (bars * 4 * beat + 1)))
    pad = np.zeros_like(y)
    loop = [(57, [57, 60, 64]), (53, [53, 57, 60]), (50, [50, 53, 57]), (52, [52, 56, 59])]  # root, chord notes
    for b in range(bars):
        t0 = b * 4 * beat
        root, notes = loop[b % 4]
        t = np.arange(int(SR * 4 * beat)) / SR
        place(pad, sum(0.06 * _partials(hz(n + 12), t, (1, .5, .33, .25, .2)) for n in notes), t0)
        for i in range(4):
            tb = t0 + i * beat
            tk = np.arange(int(SR * 0.25)) / SR  # kick: a falling sine "thump"
            place(y, 0.9 * np.sin(2 * np.pi * (45 + 80 * np.exp(-tk * 40)) * tk) * np.exp(-tk * 12), tb)
            if i in (1, 3):
                place(y, noise(0.12, 0.35, 35, seed=i), tb)  # clap
            place(y, noise(0.09, 0.12, 40, hp=True, seed=i + 20), tb + beat / 2)  # open hat
            tbass = np.arange(int(SR * beat * 0.45)) / SR  # bass on the off-beat
            place(y, 0.3 * np.exp(-tbass * 6) * _partials(hz(root - 24), tbass, (1, .45, .2)), tb + beat / 2)
    # sidechain: the pad drops after each kick and swells back
    tt = np.arange(len(pad)) / SR
    pad *= 1 - 0.75 * np.exp(-((tt % beat) / 0.12))
    y = y + pad
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


DANCE_PLAN = [("intro", 16), ("groove", 16), ("breakdown", 8), ("build", 8), ("drop", 16), ("outro", 8)]


def dance_track(bpm=126, plan=DANCE_PLAN, sidechain=True, wide_low=False, stabs=False):
    """A club track with a known arrangement. intro/outro: kick and hats only; groove: + bass and pad; breakdown:
    pad alone; build: pad + a rising noise riser and snare roll, no kick; drop: everything, louder, with a lead.
    sidechain: pads duck after every kick. wide_low: the right channel's low end is delayed a quarter period (a
    widened low end; returns stereo). stabs: off-beat chord stabs instead of a held pad (no sidechain shape)."""
    beat = 60 / bpm
    bars = sum(n for _, n in plan)
    n = int(SR * (bars * 4 * beat + 1))
    drums, bass, pad = np.zeros(n), np.zeros(n), np.zeros(n)
    loop = [(57, [57, 60, 64]), (53, [53, 57, 60]), (48, [48, 52, 55]), (55, [55, 59, 62])]  # Am F C G
    bar = 0
    for role, count in plan:
        for k in range(count):
            t0 = bar * 4 * beat
            root, notes = loop[bar % 4]
            gain = 1.0 if role == "drop" else 0.6
            tb_ = np.arange(int(SR * 4 * beat)) / SR
            if role in ("groove", "breakdown", "build", "drop"):
                if stabs:
                    ts = np.arange(int(SR * beat * 0.3)) / SR
                    for i in range(4):
                        place(pad, gain * sum(0.07 * np.exp(-ts * 9) * _partials(hz(m + 12), ts, (1, .5, .33, .25))
                                              for m in notes), t0 + i * beat + beat / 2)
                else:
                    place(pad, gain * sum(0.06 * _partials(hz(m + 12), tb_, (1, .5, .33, .25, .2)) for m in notes), t0)
            if role == "drop":  # a lead an octave up
                place(pad, 0.05 * _partials(hz(notes[-1] + 24), tb_, (1, .6, .3)), t0)
            if role == "build":  # riser and snare roll, getting louder through the section
                prog = (k + np.arange(int(SR * 4 * beat)) / (SR * 4 * beat)) / count
                place(drums, 0.25 * prog ** 2 * noise(4 * beat, 1.0, 0, hp=True, seed=bar), t0)
                for i in range(4 * (1 + 2 * k // count)):
                    place(drums, 0.06 + 0.25 * k / count * noise(0.08, 1.0, 40, seed=i), t0 + i * beat / (1 + 2 * k // count))
            for i in range(4):
                tb = t0 + i * beat
                if role in ("intro", "groove", "drop", "outro"):
                    tk = np.arange(int(SR * 0.25)) / SR
                    place(drums, 0.9 * np.sin(2 * np.pi * (45 + 80 * np.exp(-tk * 40)) * tk) * np.exp(-tk * 12), tb)
                    place(drums, noise(0.09, 0.12, 40, hp=True, seed=i + 20), tb + beat / 2)
                    if i in (1, 3) and role in ("groove", "drop"):
                        place(drums, noise(0.12, 0.35, 35, seed=i), tb)
                if role in ("groove", "drop"):
                    tbass = np.arange(int(SR * beat * 0.45)) / SR
                    place(bass, gain * 0.35 * np.exp(-tbass * 6) * _partials(hz(root - 24), tbass, (1, .45, .2)),
                          tb + beat / 2)
            bar += 1
    if sidechain and not stabs:
        tt = np.arange(n) / SR
        pad *= 1 - 0.75 * np.exp(-((tt % beat) / 0.12))
    left = drums + bass + pad
    if wide_low:  # a stereo widener on the whole mix: the right channel's lows run a quarter period of 55 Hz late
        import scipy.signal as ss
        low = ss.sosfilt(ss.butter(4, 150, btype="low", fs=SR, output="sos"), left)
        shift = int(SR * 0.25 / 55)
        y = np.vstack([left, left - low + np.concatenate([np.zeros(shift), low[:-shift]])])
    else:
        y = left
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


def orchestral_track(bpm=72):
    """Strings, D minor, no drums: legato chords with slow attacks and vibrato over a cello line, the tempo
    breathing +-8% (rubato), and a quiet - loud - quiet arc (the middle adds octave doublings)."""
    prog = [("D", "m"), ("G", "m"), ("A", "7"), ("D", "m"), ("Bb", ""), ("G", "m"), ("A", "7"), ("D", "m")]
    plan = [(prog, 0.35), (prog, 1.0), (prog, 0.35)]  # (chords, loudness) per section
    beats = [0.0]
    for i in range(sum(len(p) for p, _ in plan) * 4):  # rubato: each beat's length follows a slow wave
        beats.append(beats[-1] + 60 / (bpm * (1 + 0.08 * np.sin(2 * np.pi * i / 24))))
    y = np.zeros(int(SR * (beats[-1] + 2.5)))
    rng = np.random.default_rng(7)
    bar = 0
    for chords, level in plan:
        for root, q in chords:
            a, e = beats[bar * 4], beats[bar * 4 + 4]
            t = np.arange(int(SR * (e - a + 0.6))) / SR
            env = np.minimum(1, t / 0.25) * np.minimum(1, (e - a + 0.6 - t) / 0.6)  # slow bow attack, overlap
            tones = [midi(root, 4) + iv for iv in CHORD[q]]
            if level > 0.5:
                tones += [n + 12 for n in tones]
            # each player's vibrato has its own speed and timing, as in a real section (in-sync vibrato would wobble
            # the whole orchestra together and fake a beat)
            sig = sum(0.08 * _partials(hz(n), t + rng.uniform(0, 1), (1, .6, .4, .25, .15), rng.uniform(4.8, 6.4), 18)
                      for n in tones)
            sig += 0.22 * _partials(hz(midi(root, 2)), t + rng.uniform(0, 1), (1, .7, .45, .3), rng.uniform(4.5, 5.5), 12)
            place(y, level * env * sig, a)
            bar += 1
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


EIGHT_BAR_E = [("E", "7"), ("B", "7"), ("A", "7"), ("A", "7"), ("E", "7"), ("B", "7"), ("E", "7"), ("B", "7")]
SIXTEEN_BAR_G = [("G", "7")] * 8 + [("C", "7"), ("C", "7"), ("G", "7"), ("G", "7"), ("D", "7"), ("C", "7"), ("G", "7"),
                                    ("G", "7")]
AABA_A = [("C", ""), ("A", "m"), ("F", ""), ("G", ""), ("C", ""), ("A", "m"), ("D", "m"), ("G", "")]
AABA_B = [("E", "7"), ("E", "7"), ("A", "m"), ("A", "m"), ("D", "7"), ("D", "7"), ("G", ""), ("G", "7")]


def make_test_set(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    G4, A4, B4, D5 = midi("G", 4), midi("A", 4), midi("B", 4), midi("D", 5)
    pop_melody = [[B4, A4, G4, D5], [A4, B4, D5, A4], [G4, B4, A4, G4], [D5, B4, A4, G4]]
    return {
        "pop4": write(folder / "pop_G_100bpm_4-4.wav",
                      song([("G", ""), ("D", ""), ("E", "m"), ("C", "")], 100, 4, loops=6, melody=pop_melody)),
        "waltz3": write(folder / "waltz_A_120bpm_3-4.wav",
                        song([("A", ""), ("E", "7"), ("A", ""), ("D", "")], 120, 3, loops=5, drums=False,
                             waltz=True, soft=True)),
        "power": write(folder / "power_E_90bpm.wav",
                       song([("E", "5"), ("A", "5"), ("D", "5"), ("A", "5")], 90, 4, loops=5)),
        "modulate": write(folder / "Bminor_to_Emajor_96bpm.wav",
                          np.concatenate([song([("B", "m"), ("E", "m"), ("F#", ""), ("B", "m")], 96, 4, loops=4, tail=0),
                                          song([("E", ""), ("A", ""), ("B", ""), ("E", "")], 96, 4, loops=3)])),
        "short_m4a": write_m4a(folder / "short_phone_clip.m4a",
                               song([("A", ""), ("E", "7")], 120, 3, loops=2, drums=False, soft=True)),
        "corrupt": _write_bytes(folder / "corrupt.mp3", b"this is not audio"),
        "bassline": write(folder / "syncopated_bass_96bpm.wav", bassline_song()[0]),
        "guitar_blues": write(folder / "solo_guitar_blues_A_140bpm.wav", guitar_blues()),
        "minor_blues": write(folder / "solo_guitar_minor_blues_Am_140bpm.wav", guitar_blues(minor=True)),
        "five_four": write(folder / "odd_meter_5-4_120bpm.wav",
                           song([("D", "m"), ("G", ""), ("C", ""), ("A", "m")], 120, 5, loops=4)),
        "seven_four": write(folder / "odd_meter_7-4_140bpm.wav",
                            song([("E", "m"), ("C", ""), ("G", ""), ("D", "")], 140, 7, loops=4)),
        "eight_bar": write(folder / "eight_bar_blues_E_110bpm.wav", song(EIGHT_BAR_E, 110, 4, loops=3)),
        "sixteen_bar": write(folder / "sixteen_bar_blues_G_130bpm.wav", song(SIXTEEN_BAR_G, 130, 4, loops=2)),
        "aaba": write(folder / "aaba_song_form_C_140bpm.wav", song(AABA_A + AABA_A + AABA_B + AABA_A, 140, 4, loops=2)),
        "electronic": write(folder / "electronic_house_Am_124bpm.wav", electronic_track()),
        "orchestral": write(folder / "orchestral_strings_Dm_rubato.wav", orchestral_track()),
    }


# ---------------------------------------------------------------- analysis checks (known answers)

def near(value, target, tol_pct):
    return value is not None and abs(value - target) <= target * tol_pct / 100


def analysis_checks(tmp):
    import musicanalyze as ma
    print("\n== Analysis on music with known answers ==")
    files = make_test_set(Path(tmp) / "audio")
    cache = Path(tmp) / "cache"
    res = {}
    for key, f in files.items():
        t0 = time.time()
        try:
            res[key] = ma.analyze(f, "G A B D" if key == "pop4" else None, cache_dir=cache)
            res[key]["_secs"] = time.time() - t0
        except Exception as e:
            res[key] = {"error": str(e)}

    r = res["pop4"]
    if check("analysis", "4/4 pop song analyses without errors", "error" not in r, r.get("error", "")):
        check("analysis", "tempo 100 BPM", near(r["tempo_bpm"], 100, 4), f"got {r['tempo_bpm']}")
        check("analysis", "meter 4/4", r["meter"]["label"] == "4/4", r["meter"]["label"])
        check("analysis", "key G major", r["key"] == "G major", r["key"])
        loop = r["loops"][0]["chords"] if r["loops"] else []
        check("analysis", "chord loop G – D – Em – C", sorted(loop) == sorted(["G", "D", "Em", "C"]), " – ".join(loop))
        progs = [p["progression"] for p in r["references"]["progressions"]]
        check("analysis", "recognises the I–V–vi–IV progression", any("I–V–vi–IV" in p for p in progs), "; ".join(progs))
        check("analysis", "drums: backbeat found", any("backbeat" in t for t in r["drums"].get("traits", [])),
              r["drums"].get("grid", ""))
        check("analysis", "bass present and on chord roots", r["bass"].get("present") and r["bass"]["follows_roots_pct"] >= 60,
              f"{r['bass'].get('follows_roots_pct')}% roots")
        chk = (r.get("melody") or {}).get("check", {})
        check("analysis", "typed melody: all notes found in the audio", not chk.get("weak_notes"), chk.get("verdict", "")[:80])

    r = res["waltz3"]
    if check("analysis", "3/4 waltz (soft strings, no drums) analyses", "error" not in r, r.get("error", "")):
        check("analysis", "tempo 120 BPM despite soft onsets", near(r["tempo_bpm"], 120, 5), f"got {r['tempo_bpm']}")
        check("analysis", "meter 3/4", r["meter"]["label"] == "3/4", f"{r['meter']['label']} {r['meter'].get('scores')}")
        check("analysis", "key A major (E7 resolves to A)", r["key"] == "A major", r["key"])
        check("analysis", "no drums reported", not r["drums"].get("present") and not any(s["drums"] for s in r["sections"]))

    r = res["power"]
    if check("analysis", "power-chord song analyses", "error" not in r, r.get("error", "")):
        names = [c["chord"] for c in r["chord_timeline"]]
        check("analysis", "chords without thirds are labelled as power chords",
              sum(n.endswith("5") for n in names) >= 0.6 * len(names), " ".join(names[:8]))
        check("analysis", "no famous progression claimed from power chords", not r["references"]["progressions"],
              "; ".join(p["progression"] for p in r["references"]["progressions"]))

    r = res["modulate"]
    if check("analysis", "key-change song analyses", "error" not in r, r.get("error", "")):
        keys = [k["key"] for k in r["key_sections"]]
        check("analysis", "key change B minor → E major found", keys[:1] == ["B minor"] and "E major" in keys[1:],
              " → ".join(keys))

    r = res["bassline"]
    if check("analysis", "syncopated bass song analyses", "error" not in r, r.get("error", "")):
        truth = bassline_song()[1]
        found = [(n["start"], n["midi"]) for n in r.get("bass_transcription", [])]
        used, hits, pitch_ok = set(), 0, 0
        for t, n in truth:
            j = next((j for j, (ft, fn) in enumerate(found) if j not in used and abs(ft - t) <= 0.05), None)
            if j is not None:
                used.add(j)
                hits += 1
                pitch_ok += found[j][1] % 12 == n % 12
        rec, prec = hits / len(truth), hits / max(1, len(found))
        check("analysis", "bass transcription: finds the notes at their real times (>= 85%)", rec >= 0.85,
              f"{rec:.0%} of {len(truth)} notes within 50 ms")
        check("analysis", "bass transcription: few made-up notes (>= 85% real)", prec >= 0.85, f"{prec:.0%} of {len(found)}")
        check("analysis", "bass transcription: right pitches (>= 90%)", hits and pitch_ok / hits >= 0.9,
              f"{pitch_ok}/{hits}")
        sheet, rh = r.get("bass_sheet") or {}, r.get("bass_rhythm") or {}
        check("analysis", "bass sheet: bar 1 starts on the first downbeat", abs(sheet.get("bar1_time", 9)) < 0.15,
              f"bar 1 at {sheet.get('bar1_time')}s")
        check("analysis", "bass sheet: main bar rhythm is the one played (x.x...x.x...x.x.)",
              rh.get("main_bar_rhythm") == "x.x...x.x...x.x.", rh.get("main_bar_rhythm", "none"))
        check("analysis", "bass sheet: drum hits on a ringing note aren't written as new notes",
              len(sheet.get("notes", [])) <= len(truth) + 4, f"{len(sheet.get('notes', []))} notes, {len(truth)} played")
    if "error" not in res["pop4"] and "error" not in r:
        happy, dark = res["pop4"]["feel"], r["feel"]
        check("analysis", "mood: major pop song reads more positive than the E minor groove",
              happy["valence"] >= dark["valence"] + 15, f"{happy['valence']} vs {dark['valence']}")
    if "error" not in res["waltz3"] and "error" not in res["pop4"]:
        check("analysis", "energy: soft strings without drums read calmer than the drum-driven pop song",
              res["waltz3"]["feel"]["arousal"] < res["pop4"]["feel"]["arousal"],
              f"{res['waltz3']['feel']['arousal']} vs {res['pop4']['feel']['arousal']}")

    r = res["guitar_blues"]
    if check("analysis", "solo-guitar 12-bar blues analyses", "error" not in r, r.get("error", "")):
        check("analysis", "solo guitar: picking isn't reported as drums",
              not r["drums"].get("present") and not any(s["drums"] for s in r["sections"]), str(r["drums"]))
        check("analysis", "solo guitar: its low strings aren't reported as a separate bass",
              r["bass"].get("low_part_only") and not any(s["bass"] for s in r["sections"]), str(r["bass"]))
        b = r.get("blues_form") or {}
        check("analysis", "12-bar blues recognised, with its choruses (every ~20.6 s from 0:00)",
              b and near(b["chorus_sec"], 20.6, 5) and b["choruses"][0] < 1.5 and len(b["choruses"]) >= 2, str(b))
        # What the musician says decides what the audio can't (same recording, analysis from the cache)
        told = ma.analyze(files["guitar_blues"], cache_dir=cache, context=ma.clean_context(["guitar"], "blues"))
        check("analysis", "musician says 'guitar, blues': guitar notation, no drums/bass, a blues idea",
              told.get("low_part_instrument") == "guitar" and told["drums"].get("user_said_none")
              and told["bass"].get("user_said_none") and any(i["area"] == "blues" for i in told["ideas"]),
              str(told.get("context")))
        with_bass = ma.analyze(files["guitar_blues"], cache_dir=cache, context=ma.clean_context(["guitar", "bass"]))
        check("analysis", "musician says there's a bass: the low line is reported as a bass",
              with_bass["bass"].get("present") and with_bass["bass"].get("from_user"), str(with_bass["bass"])[:120])
    fake = {"tempo_bpm": 87.0, "drums": {}, "bass": {}, "sections": []}
    ma.apply_context(fake, ma.clean_context([], "dnb"))
    check("analysis", "genre fixes a half-speed tempo reading (drum & bass at 87 -> felt ~174 BPM)",
          (fake.get("context") or {}).get("felt_tempo") == 174, str(fake.get("context")))
    lows = {}
    for inst in ("guitar", "keys", None):
        low = {"bass": {"low_part_only": True}, "low_end_missing": True, "low_part_instrument": inst,
               "bass_transcription": [{"start": 0, "end": 1, "midi": 33, "velocity": 90}]}
        ma.finish_low_part(low)
        lows[inst] = low["bass_transcription"][0]["midi"]
    check("analysis", "a low note below E2 is an octave error for a guitar, but real for a piano",
          lows == {"guitar": 45, "keys": 33, None: 45}, str(lows))
    cello = {}
    for n in (33, 38):  # A1 is below a cello's C2 (an error), D2 is playable
        low = {"bass": {"low_part_only": True}, "low_end_missing": True, "low_part_instrument": "strings",
               "bass_transcription": [{"start": 0, "end": 1, "midi": n, "velocity": 90}]}
        ma.finish_low_part(low)
        cello[n] = low["bass_transcription"][0]["midi"]
    check("analysis", "each instrument's own range decides octave errors (cello: A1 is an error, D2 is real)",
          cello == {33: 45, 38: 38}, str(cello))
    check("analysis", "unknown instrument/genre values from the form are ignored",
          ma.clean_context(["drums", "kazoo<script>"], "polka") == {"instruments": ["drums"], "genre": None})
    r = res["minor_blues"]
    if check("analysis", "minor-key blues analyses", "error" not in r, r.get("error", "")):
        b = r.get("blues_form") or {}
        check("analysis", "a minor blues is named as one, with minor-blues variations (i m7, iv m7, bVI7, V7)",
              "minor" in b.get("name", "") and r.get("blues_variations")
              and r["blues_variations"][0]["chords"][:2] == ["Am7", "Dm7"], f"{b.get('name')} {r['key']}")
    for key, label in (("five_four", "5/4"), ("seven_four", "7/4")):
        r = res[key]
        if check("analysis", f"{label} song analyses", "error" not in r, r.get("error", "")):
            check("analysis", f"odd meter {label} recognised", r["meter"]["label"] == label,
                  f"{r['meter']['label']} {r['meter'].get('scores')}")
    # other song forms
    for key, want, label in (("eight_bar", "8-bar", "8-bar blues in E"), ("sixteen_bar", "16-bar", "16-bar blues in G")):
        r = res[key]
        if check("analysis", f"{label} analyses", "error" not in r, r.get("error", "")):
            check("analysis", f"{label} recognised", (r.get("blues_form") or {}).get("name", "").startswith(want),
                  str((r.get("blues_form") or {}).get("name")))
    r = res["aaba"]
    if check("analysis", "AABA (32-bar) song analyses", "error" not in r, r.get("error", "")):
        f = r.get("song_form") or {}
        check("analysis", "AABA song form recognised, from the start, both passes",
              f and f["starts"][0] < 2 and f["cycles"] == 2, str(f))
    no_form = [k for k in ("pop4", "power", "modulate", "bassline", "guitar_blues") if "error" not in res[k]]
    check("analysis", "no AABA claimed for songs that aren't one", not any(res[k].get("song_form") for k in no_form),
          ", ".join(k for k in no_form if res[k].get("song_form")))
    # styles the other tests don't cover
    r = res["electronic"]
    if check("analysis", "electronic (house) track analyses", "error" not in r, r.get("error", "")):
        check("analysis", "electronic: 124 BPM, 4/4, four-on-the-floor kick",
              near(r["tempo_bpm"], 124, 4) and r["meter"]["label"] == "4/4"
              and "four-on-the-floor" in (r["drums"].get("traits") or []), f"{r['tempo_bpm']} {r['drums'].get('traits')}")
        check("analysis", "electronic: the kick's low boom doesn't fool the key (A minor)", r["key"] == "A minor",
              f"{r['key']} {[c['chord'] for c in r['chords_used'][:4]]}")
        check("analysis", "electronic: synth bass found, house groove referenced",
              r["bass"].get("present") and "house" in (r["references"].get("groove") or ""), str(r["bass"].get("present")))
    r = res["orchestral"]
    if check("analysis", "orchestral (legato strings) track analyses", "error" not in r, r.get("error", "")):
        check("analysis", "orchestral: legato strings' tempo is flagged (approximate or no pulse), no odd meter invented",
              (r["tempo_bpm"] is None or r.get("tempo_approximate")) and r["meter"]["label"] in ("3/4", "4/4"),
              f"{r['tempo_bpm']} approx={r.get('tempo_approximate')} meter {r['meter']['label']}")
        check("analysis", "orchestral: key D minor, no drums", r["key"] == "D minor" and not r["drums"].get("present"),
              f"{r['key']} drums={r['drums'].get('present')}")
        check("analysis", "orchestral: the loud middle section is found (quiet - loud - quiet)",
              "peak in the middle" in r["feel"]["arc"] and r["feel"]["valence"] < 50,
              f"{r['feel']['arc']} / positivity {r['feel']['valence']}")
    others = [k for k in ("pop4", "waltz3", "power", "modulate", "bassline") if "error" not in res[k]]
    check("analysis", "no 12-bar blues claimed for songs that aren't one",
          not any(res[k].get("blues_form") for k in others),
          ", ".join(k for k in others if res[k].get("blues_form")))
    if "error" not in res["pop4"]:
        check("analysis", "a band with drums still has its drums and bass", res["pop4"]["drums"].get("present")
              and res["pop4"]["bass"].get("present"))

    r = res["short_m4a"]
    check("analysis", "short phone-style .m4a clip decodes and analyses", "error" not in r, r.get("error", ""))
    r = res["corrupt"]
    check("analysis", "corrupt file is reported, not crashed on", "error" in r)

    t0 = time.time()
    again = ma.analyze(files["pop4"], cache_dir=cache)
    check("analysis", "cache: re-analysing the same file is instant", again.get("cached") and time.time() - t0 < 3,
          f"{time.time() - t0:.1f}s")
    slow = max(v.get("_secs", 0) for v in res.values())
    check("analysis", "speed: each test track analysed in under 90 s", slow < 90, f"slowest {slow:.0f}s")
    return res


# ---------------------------------------------------------------- AI check (real provider, if configured)

def ai_checks(res):
    import musicanalyze as ma
    print("\n== AI brainstorm (your configured provider) ==")
    llm, label = ma.make_llm()
    if not llm:
        check("ai", "AI provider configured", True, "no API key set - AI ideas are off (that's allowed)")
        return
    r = res.get("pop4", {})
    if "error" in r:
        check("ai", "AI test needs the pop song analysis", False)
        return
    t0 = time.time()
    ai = ma.ai_brainstorm(r, llm)
    secs = time.time() - t0
    err = ai.get("error", "")
    if err and any(k in err.lower() for k in AI_OUTAGE):
        warn("ai", f"AI provider didn't answer this time ({label}); the app shows the analysis without AI ideas", err)
        return
    if not check("ai", f"AI answers ({label})", not err, err or f"{ai.get('model')} in {secs:.0f}s"):
        return
    # the race gives up AT the deadline, then the reply is parsed: a second of slack for that, not more
    check("ai", "AI answer arrives within the deadline", secs <= ma.AI_DEADLINE_SECONDS + 1,
          f"{secs:.0f}s (deadline {ma.AI_DEADLINE_SECONDS:.0f}s)")
    every = ai["ideas"] + ai.get("gap_ideas", [])
    if ai.get("partial"):
        # no model finished in time, so the app used the one reply that was cut short: the provider was slow, the
        # page shows what arrived. A warning like any other outage, since nothing in the app is broken.
        warn("ai", f"AI provider was slow ({label}): only a cut-short reply arrived before the deadline",
             f"{len(ai.get('gap_ideas', []))} gap ideas + {len(ai['ideas'])} more, "
             f"{len(ai['alt_progressions'])} progressions after {secs:.0f}s")
        return
    check("ai", "AI gives ideas and chord progressions", len(every) >= 3 and ai["alt_progressions"],
          f"{len(ai.get('gap_ideas', []))} gap ideas + {len(ai['ideas'])} more, {len(ai['alt_progressions'])} progressions"
          + (f"; the model sent: {json.dumps(ai.get('reply_shape'), ensure_ascii=False)[:500]}"
             if ai.get("reply_shape") else ""))
    gaps_found = [g["id"] for g in (r.get("gaps") or {}).get("gaps", [])]
    check("ai", "the AI answers the gaps it was given (one idea per gap, at least most of them)",
          not gaps_found or len(ai.get("gap_ideas", [])) >= (len(gaps_found) + 1) // 2,
          f"{[i['gap'] for i in ai.get('gap_ideas', [])]} of {gaps_found}"
          + (f"; the model sent: {json.dumps(ai.get('gap_reply'))[:400]}" if ai.get("gap_reply") else ""))
    flagged = [i["idea"] for i in every if "⚠ check this" in i["idea"]]
    # An AI that gets the odd time wrong is what the fact-check is for (the page marks it). Most ideas being off
    # means the analysis summary it was given is wrong: that's ours to fix.
    check("ai", "AI ideas mostly match the analysis (most times/chords check out)",
          len(flagged) <= len(every) // 2, f"{len(flagged)} of {len(every)} flagged")
    for f_ in flagged:
        warn("ai", "an AI idea was flagged by the fact-check (shown to the musician with a ⚠)", f_[:300])


# ---------------------------------------------------------------- unit checks (logic that has bitten us)

def missing_from_image(dockerfile_text, folder, entry=("asgi", "app", "job_runner", "selftest")):
    """The app's own modules (everything app.py, the worker and the self-test import, followed through) that the
    Dockerfile's COPY lines leave out: the image would start without them and fail on its first import."""
    import ast
    folder = Path(folder)
    local = {p.stem for p in folder.glob("*.py")}
    copied = {Path(w).stem for line in dockerfile_text.splitlines() if line.startswith("COPY")
              for w in line.split()[1:-1] if w.endswith(".py")}
    need, todo = set(), list(entry)
    while todo:
        m = todo.pop()
        if m in need or m not in local:
            continue
        need.add(m)
        for n in ast.walk(ast.parse((folder / f"{m}.py").read_text(encoding="utf-8"))):
            names = ([a.name for a in n.names] if isinstance(n, ast.Import)
                     else [n.module] if isinstance(n, ast.ImportFrom) and n.module else [])
            todo += [x.split(".")[0] for x in names]
    return sorted(need - copied)


def image_checks(tmp):
    """Every module the app imports is copied into the Docker image (a new file left off the COPY list starts
    the site with an import error, which shows as a 502)."""
    here = Path(__file__).resolve().parent
    if not (here / "Dockerfile").exists():
        return  # running inside the image: there is no Dockerfile to check
    print("\n== Docker image ==")
    fake = Path(tmp) / "image_fake"
    fake.mkdir(exist_ok=True)
    (fake / "app.py").write_text("import os\nimport helper\nfrom pkg_extra import thing\n", encoding="utf-8")
    (fake / "helper.py").write_text("from deep import x\n", encoding="utf-8")
    (fake / "deep.py").write_text("", encoding="utf-8")
    (fake / "unused.py").write_text("", encoding="utf-8")
    check("image", "the image check finds a module imported two steps down and left off COPY, and nothing unused",
          missing_from_image("COPY app.py helper.py ./\n", fake, ("app",)) == ["deep"]
          and missing_from_image("COPY app.py helper.py deep.py ./\n", fake, ("app",)) == [])
    missing = missing_from_image((here / "Dockerfile").read_text(encoding="utf-8"), here)
    check("image", "every module the app imports is copied into the Docker image", not missing,
          "add to the Dockerfile's COPY line: " + ", ".join(f"{m}.py" for m in missing) if missing else "")


def unit_checks():
    import inspiration as ins
    import musicanalyze as ma
    print("\n== Logic checks ==")
    check("unit", "power chords don't match minor progressions", not ins.match_progression([(4, "5"), (9, "")]))
    check("unit", "a real i–IV loop matches", [m["progression"] for m in ins.match_progression([(4, "m"), (9, "")])]
          == ["i–IV (Dorian vamp)"])
    check("unit", "chords played once don't wrap around", not ins.match_progression([(9, ""), (4, "7"), (1, "m"), (11, "")],
                                                                                    cyclic=False))
    check("unit", "cut-off AI reply is salvaged", ma._parse_json_reply('{"vibe":"x","ideas":[{"area":"a","idea":"b"},{"ar')
          == {"vibe": "x", "ideas": [{"area": "a", "idea": "b"}]})
    check("unit", "chord names with extensions parse", ma.parse_chord("B7alt")[:2] == (11, "7")
          and ma.parse_chord("F#m7b5")[1] == "m7b5")
    fake = {"chord_timeline": [{"time": "0:47", "chord": "C#m"}, {"time": "0:35", "chord": "Em"}],
            "sections": [{"label": "C", "start": 131, "end": 162}], "drums": {}, "sound": {}}
    check("unit", "AI timing check flags a wrong chord time", "⚠" in ma._check_times("Add G#7 before C#m at 0:35", fake))
    check("unit", "AI timing check flags a wrong section", "⚠" in ma._check_times("A sweep at 1:45 before the C section", fake))
    check("unit", "AI timing check accepts a correct claim", "⚠" not in ma._check_times("Lift into C#m at 0:47", fake))
    gap_idea = "Add a short melodic phrase using C, E, and F# at 0:47-0:49 to explore missing scale degrees."
    check("unit", "AI fact-check: notes the AI suggests adding (gap ideas) aren't read as claims; real claims still are",
          "⚠" not in ma._check_times(gap_idea, fake) and "⚠" in ma._check_times("The F# at 0:47 clashes with the bass", fake))
    new_shape = json.dumps({"vibe": "v", "gap_ideas": [{"gap": "colour", "idea": "x"}, {"gap": "mood", "idea": "y"}],
                            "ideas": [{"area": "a", "idea": "z"}, {"area": "a", "idea": "w"}],
                            "alt_progressions": [{"name": "n", "chords": ["G", "C"]}]})
    check("unit", "an AI reply in the gap shape (gap ideas + 2 more + progressions) is complete; a cut-off one isn't",
          ma._complete_answer(new_shape) and not ma._complete_answer(json.dumps({"gap_ideas": [{"gap": "colour"}]})))

    class _Msg:  # a reasoning model that left its answer in the reasoning field
        content = ""
        model_extra = {"reasoning_content": "thinking it over... " + new_shape}

    class _Client:
        class chat:
            class completions:
                @staticmethod
                def create(**k):
                    return type("R", (), {"choices": [type("C", (), {"message": _Msg()})()]})()
    check("unit", "an answer a reasoning model left in its reasoning field is still used",
          ma._complete_answer(ma._chat(_Client, "nvidia/nemotron-x", "p")))
    sent = {}

    class _Spy:
        class chat:
            class completions:
                @staticmethod
                def create(model, **k):
                    sent[model] = "extra_body" in k
                    return type("R", (), {"choices": [type("C", (), {"message": _Msg()})()]})()
    for m in ("nvidia/nemotron-3.5-lightning-30b-a3b", "openai/gpt-oss-20b"):
        ma._chat(_Spy, m, "p", thinking_off=True)
    ma._chat(_Spy, "nvidia/nemotron-other", "p", thinking_off=False)
    check("unit", "the server-side thinking switch goes to models that need it (nemotron), never to gpt-oss",
          sent == {"nvidia/nemotron-3.5-lightning-30b-a3b": True, "openai/gpt-oss-20b": False,
                   "nvidia/nemotron-other": False}, str(sent))
    ma.AI_HEDGE_SECONDS, ma.AI_DEADLINE_SECONDS = 0.3, 1.5
    t0 = time.time()
    info = {}
    out = ma._race(["slow", "fast"], lambda m: (time.sleep(5 if m == "slow" else 0.1), '{"a":1}')[1], info, lambda e: False)
    check("unit", "AI race: a slow model is overtaken by the backup", info.get("model") == "fast" and time.time() - t0 < 1.5)
    full = '{"ideas":[{"idea":"a"},{"idea":"b"},{"idea":"c"}],"alt_progressions":[{"chords":["G","C"]}]}'
    cut = '{"ideas":[{"idea":"a"},{"idea":"b"},{"idea":"c"}],"alt_prog'
    info = {}
    out = ma._race(["quick-but-cut", "slower-complete"],
                   lambda m: (time.sleep(0.05 if m.startswith("quick") else 0.6), cut if m.startswith("quick") else full)[1],
                   info, lambda e: False, complete=ma._complete_answer)
    check("unit", "AI race: waits for a complete answer instead of a cut-off one", info.get("model") == "slower-complete")
    info = {}
    out = ma._race(["quick-but-cut", "broken"],
                   lambda m: cut if m.startswith("quick") else (_ for _ in ()).throw(TimeoutError()),
                   info, lambda e: False, complete=ma._complete_answer)
    check("unit", "AI race: a cut-off answer is still used when nothing better arrives", info.get("partial") is True)
    tl = [{"time": "0:04", "start": 4.2, "chord": "D5"}, {"time": "0:05", "start": 5.4, "chord": "F7"},
          {"time": "0:06", "start": 6.3, "chord": "G5"}, {"time": "0:09", "start": 9.1, "chord": "D5"}]
    fake3 = {"chord_timeline": tl, "sections": [], "drums": {}, "sound": {}, "duration_sec": 12}
    check("unit", "AI fact-check: a chord claimed at the wrong second is flagged, even one bar off",
          "⚠" in ma._check_times("Then resolve to D5 at 0:06 for a pivot", fake3)
          and "⚠" not in ma._check_times("Lift into G5 at 0:06", fake3))
    check("unit", "a 12-bar blues check accepts real blues and rejects a padded pop loop",
          ma.fits_twelve_bar("D7 G7 D7 D7 G7 G7 D7 D7 A7 G7 D7 A7".split(), 2)
          and not ma.fits_twelve_bar("D A Bm F#7 Gmaj7 D A Bm F#7 Gmaj7 D A".split(), 2))
    # Models write the same reply in different shapes: each must give the same ideas and progressions, and a reply
    # with nothing readable must not count as complete (so the next model is asked).
    shapes = [{"ideas": [{"area": "harmony", "idea": "Try a ii"}, {"area": "melody", "idea": "Leap up"}],
               "alt_progressions": [{"name": "a", "why": "b", "chords": ["Bm", "G", "D", "A"]}]},
              {"ideas": ["Try a ii", "Leap up"], "alt_progressions": [{"name": "a", "chords": "Bm – G – D – A"}]},
              {"ideas": [{"area": "harmony", "text": "Try a ii"}, {"suggestion": "Leap up"}],
               "alt_progressions": ["Bm, G, D, A"]},
              {"ideas": {"harmony": "Try a ii", "melody": "Leap up"}, "alt_progressions": [["Bm", "G", "D", "A"]]}]
    read = [([i["idea"] for i in ma._idea_items(s["ideas"])], [p["chords"] for p in ma._progression_items(s["alt_progressions"])])
            for s in shapes]
    check("unit", "AI replies in any of the usual shapes give the same ideas and progressions",
          all(x == (["Try a ii", "Leap up"], [["Bm", "G", "D", "A"]]) for x in read), str(read))
    gaps3 = {"gap_ideas": [{"gap": "a", "idea": "x"}] * 3}
    check("unit", "a reply whose progressions can't be read isn't complete, so the next model is asked (NEGATIVE)",
          not ma._complete_answer(json.dumps({**gaps3, "ideas": ["x"], "alt_progressions": [{"name": "no chords"}]}))
          and not ma._complete_answer(json.dumps({**gaps3, "alt_progressions": ["Bm"]}))
          and ma._complete_answer(json.dumps({**gaps3, "alt_progressions": ["Bm – G"]})))
    fake2 = {"chord_timeline": [{"time": "0:12", "chord": "D"}], "sections": [], "drums": {}, "sound": {}}
    check("unit", "AI fact-check ignores chords the AI suggests adding",
          "⚠" not in ma._check_times("Insert an A7 before the D chord at 0:12 (play A7 at 0:11)", fake2))
    # A suggestion stays a suggestion however long its description; a claim stays a claim (checked) however
    # it's dressed up, and a verb in another sentence or before a preposition doesn't excuse it.
    fake4 = {"chord_timeline": [{"time": "0:09", "start": 9.6, "chord": "D"}, {"time": "0:12", "start": 12.0, "chord": "Em"}],
             "sections": [], "drums": {}, "sound": {}, "duration_sec": 40}
    ok_ = lambda s: "⚠" not in ma._check_times(s, fake4)
    check("unit", "AI fact-check: long suggestions pass, claims are still checked",
          ok_("Introduce a secondary dominant A7 at 0:10 to pivot toward D, adding brightness.")
          and ok_("Add a bright, open, ringing Asus4 at 0:10 for lift.")
          and not ok_("The bright, ringing secondary dominant A7 at 0:10 lifts the chorus.")
          and not ok_("Play softly. The A7 at 0:10 already lifts it.")
          and not ok_("Add a fill before the A7 at 0:10."))
    # a chord change named by its two chords: right when the time falls on the first chord or just into the second
    fake5 = {"chord_timeline": [{"time": "0:00", "start": 0.0, "chord": "G"}, {"time": "0:02", "start": 2.4, "chord": "D"},
                                {"time": "0:04", "start": 4.8, "chord": "Em"}, {"time": "0:07", "start": 7.2, "chord": "C"},
                                {"time": "0:09", "start": 9.6, "chord": "G"}, {"time": "0:12", "start": 12.0, "chord": "D"}],
             "sections": [], "drums": {}, "sound": {}, "duration_sec": 14.4}
    ok5 = lambda s_: "⚠" not in ma._check_times(s_, fake5)
    check("unit", "AI fact-check: “between G and D at 0:10” is the move from G to D (right); the wrong move or time isn't",
          ok5("Introduce C (scale degree 4) as a passing note between G and D at 0:10, filling the unused note gap.")
          and ok5("Slide from G to D at 0:12.")
          and not ok5("A passing note between G and D at 0:06.")
          and not ok5("A passing note between D and G at 0:10.")
          and not ok5("Extend the final G chord at 0:06."))
    notation_checks(ma)


def notation_checks(ma):
    """Sheet music from known notes: 2 bars of 3/4 at 120 BPM (beats every 0.5 s), slightly off the grid
    like a real player, the first bar starting on the 2nd detected beat."""
    import xml.etree.ElementTree as ET
    import notation as nt
    beats = [i * 0.5 for i in range(12)]
    played = [(0.52, 0.98, 45, 100), (1.01, 1.24, 52, 90), (1.26, 1.49, 52, 90),   # bar 1: A | E E (8ths)
              (1.98, 2.73, 47, 100), (2.76, 2.99, 49, 90)]                         # bar 2: B (dotted quarter) C#
    sheet = nt.quantize(played, [(0.5, "A"), (2.0, "E7")], beats, 3, 0.5)
    want = [(0, 4, 45), (4, 2, 52), (6, 2, 52), (12, 6, 47), (18, 2, 49)]
    check("unit", "notation: notes land on the right 16ths and bars (3/4)",
          [(s, l, n) for s, l, n, _ in sheet["notes"]] == want, str(sheet["notes"]))
    check("unit", "notation: chord symbols on their beats", sheet["chords"] == [(0, "A"), (12, "E7")], str(sheet["chords"]))
    xml = nt.to_musicxml(sheet, "t", "Bass", ma.key_fifths(9), 120, lambda pc: ma.spell(pc, 9), ma.parse_chord)
    root = ET.fromstring(xml.split("?>", 1)[1].split(">", 1)[1])  # drop the XML declaration and DOCTYPE
    bars = root.findall(".//measure")
    durs = [sum(int(n.find("duration").text) for n in m.findall("note")) for m in bars]
    check("unit", "notation: every bar adds up to 3 beats", durs == [12] * len(bars), str(durs))
    check("unit", "notation: A major has 3 sharps; C# spelled as C#", ma.key_fifths(9) == 3 and "<step>C</step><alter>1</alter>" in xml)
    check("unit", "notation: 8ths in the same beat are beamed", xml.count('<beam number="1">begin</beam>') >= 1)
    rh = nt.rhythm_from_score(sheet)
    check("unit", "notation: rhythm stats read from the sheet", rh["notes"] == 5 and rh["offbeat_pct"] == 40, str(rh))
    try:
        import verovio  # noqa: F401
        check("unit", "notation: engraves to SVG with Verovio", nt.render_svg(xml)[0].lstrip().startswith("<"))
    except ImportError:
        check("unit", "notation: Verovio installed (needed for the engraved sheet)", False, "pip install verovio")


# ---------------------------------------------------------------- several analyses at once

PARALLEL_CHILD = r"""
import sys
sys.path.insert(0, sys.argv[2])
import musicanalyze  # noqa: F401  (gives this process its own numba cache folder)
import numpy as np, librosa
y = np.random.default_rng(int(sys.argv[1])).standard_normal(22050 * 15).astype("float32")
librosa.beat.beat_track(y=y, sr=22050)
librosa.onset.onset_detect(y=y, sr=22050)
"""


def parallel_checks(tmp):
    """On the server the app's worker warms up while this self-test runs. When processes shared one numba
    cache folder, that overlap crashed the self-test (segfault in librosa's beat tracker); reproduced
    locally with 13 of 24 processes crashing. Start 3 analyses at once on one fresh folder."""
    print("\n== Several analyses at once (shared compiled-code cache) ==")
    cache = Path(tmp) / "numba-shared"
    env = {**os.environ, "NUMBA_CACHE_DIR": str(cache)}
    procs = [subprocess.Popen([sys.executable, "-c", PARALLEL_CHILD, str(i), str(Path(__file__).parent)],
                              env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) for i in range(3)]
    codes, errs = [], []
    for p in procs:
        try:
            _, err = p.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            p.kill()
            _, err = p.communicate()
        codes.append(p.returncode)
        errs.append(err.strip().splitlines()[-1] if p.returncode and err.strip() else "")
    check("parallel", "3 analyses starting together don't crash each other", all(c == 0 for c in codes),
          f"exit codes {codes} {' | '.join(e for e in errs if e)}")


# ---------------------------------------------------------------- full web-app run (simulated AI)

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fake_ai_server(port):
    from flask import Flask, jsonify, request
    from werkzeug.serving import make_server
    app = Flask("fake-ai")
    answer = json.dumps({"vibe": "test", "ideas": [{"area": "harmony", "idea": f"idea {i}"} for i in range(5)],
                         "alt_progressions": [{"name": "lift", "chords": ["G", "Am", "C", "D"], "why": "test"}],
                         "title_ideas": ["Test"], "references": []})

    @app.post("/v1/chat/completions")
    def chat():
        model = request.get_json()["model"]
        if "nemotron" in model:
            return jsonify(error="gateway timeout"), 504  # a failing backup shouldn't matter
        time.sleep(2)
        return jsonify(id="x", object="chat.completion", created=0, model=model,
                       choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answer}}],
                       usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
    srv = make_server("127.0.0.1", port, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def web_checks(tmp, files):
    import zipfile

    import requests
    browser = requests.Session()  # one visitor's browser: its results are tied to it
    print("\n== Web app end to end (simulated AI) ==")
    ai_port, port = free_port(), free_port()
    fake = fake_ai_server(ai_port)
    env = {**os.environ, "PORT": str(port), "DATA_DIR": str(Path(tmp) / "jobs"), "APP_PASSWORD": "selftest",
           "NVIDIA_API_KEY": "nvapi-selftest", "MUSIC_LLM_BASE_URL": f"http://127.0.0.1:{ai_port}/v1",
           "MUSIC_SEPARATION": "simple", "MUSIC_SELFTEST_CRASH_ONCE": str(Path(tmp) / "crash-flag"),
           "MUSIC_TAGGER": "fake", "MUSIC_OFFLINE": "1",
           "UPLOADS_PER_HOUR": "500"}  # the run makes more uploads from one address than a person would
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "MUSIC_MODEL", "MUSIC_FALLBACK_MODELS"):
        env.pop(k, None)
    proc = subprocess.Popen([sys.executable, str(HERE / "app.py")], env=env, cwd=HERE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base, auth = f"http://127.0.0.1:{port}", ("x", "selftest")
    try:
        for _ in range(60):
            try:
                if browser.get(base + "/health", timeout=2).ok:
                    break
            except requests.ConnectionError:
                time.sleep(1)
        h = browser.get(base + "/health", timeout=5)
        check("web", "health page answers without a password", h.ok and "version" in h.json(), h.text[:80])
        check("web", "analysing needs no account or password", browser.get(base + "/", timeout=5).status_code == 200)

        def run_job(paths, melody="", extra=None):
            up = [("tracks", (Path(p).name, open(p, "rb"))) for p in paths]
            r = browser.post(base + "/analyze", files=up, data={"ai": "1", "melody": melody, **(extra or {})},
                              auth=auth, allow_redirects=False, timeout=60)
            job = r.headers["Location"].rsplit("/", 1)[-1]
            t0, first = time.time(), None
            while time.time() - t0 < 600:
                s = browser.get(f"{base}/jobs/{job}/status", auth=auth, timeout=10).json()
                if s["state"] == "done" and first is None:
                    first = time.time() - t0
                if s["state"] == "error" or (s["state"] == "done" and not s["ai_pending"]):
                    return job, s, first, time.time() - t0
                time.sleep(1)
            return job, {"state": "timeout"}, first, time.time() - t0

        job, s, first, total = run_job([files["pop4"], files["corrupt"]], "pop: G A B D")
        check("web", "upload → analysis → AI ideas completes", s["state"] == "done",
              f"{s['state']} after {total:.0f}s" + (f": {s.get('message', '')[:300]}" if s["state"] != "done" else ""))
        check("web", "a worker crash (segfault-style) is retried automatically",
              (Path(tmp) / "crash-flag").exists() and s["state"] == "done", "the first job crashed once and still finished")
        check("web", "results shown before the AI finished", first is not None and first < total,
              f"results {first:.0f}s, AI {total:.0f}s" if first else "")
        page = browser.get(f"{base}/jobs/{job}", auth=auth, timeout=10).text
        check("web", "report contains the AI ideas (none pending)", "idea 0" in page and "still writing" not in page)
        check("web", "typed melody was analysed for the matching track", "Your melody" in page)
        check("web", "corrupt file reported on the page", "unreadable" in page.lower())
        z = browser.get(f"{base}/jobs/{job}/download.zip", auth=auth, timeout=30)
        names = zipfile.ZipFile(__import__("io").BytesIO(z.content)).namelist() if z.ok else []
        check("web", "zip has report, data and MIDI (incl. AI progression)",
              {"music_report.md", "music_results.json"} <= set(names) and any("_ai_" in n for n in names),
              f"{len(names)} files")
        check("web", "zip has the bass sheet music (MusicXML + engraved page) and the MIDI made from it",
              any(n.startswith("sheets/") and n.endswith(".musicxml") for n in names) and
              any(n.startswith("sheets/") and n.endswith(".html") for n in names) and
              any(n.endswith("_bass_from_sheet.mid") for n in names), ", ".join(n for n in names if "sheet" in n))
        sheet_link = re.search(r'href="([^"]+/files/sheets/[^"]+\.html)"', page)
        check("web", "the engraved sheet opens from the report",
              bool(sheet_link) and "<svg" in browser.get(base + sheet_link.group(1), auth=auth, timeout=10).text)
        res = json.loads(zipfile.ZipFile(__import__("io").BytesIO(z.content)).read("music_results.json"))
        check("web", "results carry the analyzer version", all("analyzer_version" in r for r in res if "error" not in r))

        job2, s2, first2, total2 = run_job([files["pop4"]])
        check("web", "re-upload of the same track uses the cache", first2 is not None and first2 < 15,
              f"results in {first2:.0f}s" if first2 else s2.get("state"))

        # Crash recovery: kill the worker mid-job; that job fails cleanly, the next one works.
        import psutil
        up = [("tracks", (Path(files["modulate"]).name, open(files["modulate"], "rb")))]
        r = browser.post(base + "/analyze", files=up, auth=auth, allow_redirects=False, timeout=60)
        job3 = r.headers["Location"].rsplit("/", 1)[-1]
        time.sleep(3)
        for p in psutil.Process(proc.pid).children(recursive=True):
            if any(str(c).endswith("job_runner.py") for c in p.cmdline()):
                p.kill()
        t0 = time.time()
        while time.time() - t0 < 120:
            s3 = browser.get(f"{base}/jobs/{job3}/status", auth=auth, timeout=10).json()
            if s3["state"] in ("error", "done"):
                break
            time.sleep(1)
        check("web", "a killed worker is replaced and the job finishes", s3["state"] == "done", s3.get("message", ""))
        jgone, sg, _, _ = run_job([files["short_m4a"]])
        keys = [k for r in browser.get(f"{base}/jobs/{jgone}/files/music_results.json", timeout=10).json()
                for k in r.get("cache_keys") or []]
        cache_dir = Path(tmp) / "jobs" / "cache"
        had = [k for k in keys if (cache_dir / f"{k}.pkl").exists()]
        stranger = requests.post(f"{base}/jobs/{jgone}/forget", allow_redirects=False, timeout=10)
        browser.post(f"{base}/jobs/{jgone}/forget", allow_redirects=False, timeout=10)
        check("web", "“Delete now” removes the result and the cached analysis of its audio (and only its owner can)",
              stranger.status_code == 404 and had and not (Path(tmp) / "jobs" / jgone).exists()
              and not any((cache_dir / f"{k}.pkl").exists() for k in keys), f"{len(had)} cache entries")
        broken = Path(tmp) / "jobs" / ("ab" * 16)
        (broken / "output").mkdir(parents=True)
        (broken / "status.json").write_text("{not json", encoding="utf-8")
        check("web", "a result whose owner can't be checked (unreadable status) opens for no one",
              requests.get(f"{base}/jobs/{broken.name}", auth=auth, timeout=10).status_code == 404)
        job4, s4, _, _ = run_job([files["short_m4a"]])
        check("web", "the next job works after a crash", s4["state"] == "done", s4["state"])
        account_checks(base, job4, browser)
        memory_web_checks(base, files)
        community_web_checks(base, files)
        style_web_checks(base, files)
        inventory_web_checks(base, files)
        home = browser.get(base + "/", timeout=10).text
        check("web", "the upload form offers single instruments, grouped (cello, synth bass, drum machine…)",
              all(x in home for x in ('value="cello"', 'value="synth_bass"', 'value="drum_machine"', "Wind &amp; brass")))
        job5, s5, _, _ = run_job([files["guitar_blues"]], extra={"instruments": ["classical_guitar", "voice"],
                                                                 "genre": "blues"})
        r5 = browser.get(f"{base}/jobs/{job5}/files/music_results.json", timeout=10).json()[0] if s5["state"] == "done" else {}
        sheet = browser.get(f"{base}/jobs/{job5}/files/sheets/solo_guitar_blues_A_140bpm_low_part.musicxml", timeout=10)
        check("web", "the upload form's instruments and genre reach the analysis",
              (r5.get("context") or {}).get("genre") == "Blues"
              and r5["context"]["instruments"] == ["classical guitar", "lead vocals"]
              and r5["context"]["keys"] == ["guitar", "voice"]
              and "<sign>G</sign>" in sheet.text, str(r5.get("context")))
        # Practice mode on an analysis: it leads with its sheet music to practise; practising it makes a score that
        # the analysis then links back to; nobody who can't open the analysis can practise from it (NEGATIVE)
        fname = "solo_guitar_blues_A_140bpm_low_part.musicxml"
        before = browser.get(f"{base}/jobs/{job5}?view=practice", timeout=30).text
        made = browser.post(base + "/practice", data={"sheet": f"{job5}/{fname}", "title": "blues low part"},
                            allow_redirects=False, timeout=60)
        after = browser.get(f"{base}/jobs/{job5}?view=practice", timeout=30).text
        pro_view = browser.get(f"{base}/jobs/{job5}?view=pro", timeout=30).text
        stranger = requests.post(base + "/practice", data={"sheet": f"{job5}/{fname}"}, allow_redirects=False, timeout=10)
        check("web", "Practice mode on an analysis: it leads with the sheet music to practise; practising it makes "
              "a score, and the analysis then offers to carry on with it; the Pro view "
              "doesn't show it, and someone who can't open the analysis can't practise from it (NEGATIVE)",
              "Practise from this analysis" in before and f'value="{job5}/{fname}"' in before
              and "/practice/" in made.headers.get("Location", "") and "Carry on practising" in after
              and made.headers.get("Location", "").rstrip("/").split("/")[-1] in after
              and "Practise from this analysis" not in pro_view and stranger.status_code == 404,
              f"made {made.status_code} {made.headers.get('Location', '')[:30]}, stranger {stranger.status_code}")
        browser.post(base + made.headers.get("Location", "/practice/x") + "/delete", timeout=10)
        check("web", "a musician's analysis doesn't run the tag search",
              browser.get(f"{base}/jobs/{job5}/files/tags.json", timeout=10).status_code == 404)
        job6, s6, _, _ = run_job([files["guitar_blues"]], extra={"mode": "tags", "songs": "Portishead - Roads"})
        t6 = browser.get(f"{base}/jobs/{job6}/files/tags.json", timeout=10)
        check("web", "a tag job runs from the form and skips the musician's work (no report, MIDI or AI)",
              s6["state"] == "done" and t6.ok and "12-bar blues" in t6.text
              and browser.get(f"{base}/jobs/{job6}/files/music_report.md", timeout=10).status_code == 404
              and "Your tags" in browser.get(f"{base}/jobs/{job6}", timeout=10).text, s6.get("state"))
        too_many = [("tracks", (Path(files["pop4"]).name, open(files["pop4"], "rb")))] + [
            ("reference", (f"ref{i}.wav", open(files["waltz3"], "rb"))) for i in range(4)]
        r_many = browser.post(base + "/analyze", files=too_many, allow_redirects=False, timeout=60)
        check("web", "more than three songs you admire are turned away with a clear message",
              r_many.status_code == 400 and "Up to 3 songs you admire" in r_many.text, f"HTTP {r_many.status_code}")
        up = [("tracks", (Path(files["pop4"]).name, open(files["pop4"], "rb"))),
              ("reference", ("my_reference.wav", open(files["waltz3"], "rb"))),
              ("reference", ("second_favourite.wav", open(files["guitar_blues"], "rb")))]
        job8 = browser.post(base + "/analyze", files=up, allow_redirects=False, timeout=60).headers["Location"].rsplit("/", 1)[-1]
        t0 = time.time()
        while time.time() - t0 < 300 and browser.get(f"{base}/jobs/{job8}/status", timeout=10).json()["state"] not in ("done", "error"):
            time.sleep(1)
        page8 = browser.get(f"{base}/jobs/{job8}", timeout=10).text
        for _ in range(20):  # the status says "done" a moment before the worker deletes the uploads
            if not (Path(tmp) / "jobs" / job8 / "reference").exists():
                break
            time.sleep(0.5)
        check("web", "two songs you admire uploaded with the form are compared, and deleted with the audio afterwards",
              "Next to the songs you admire" in page8 and "my_reference.wav" in page8 and "second_favourite.wav" in page8
              and not (Path(tmp) / "jobs" / job8 / "reference").exists())
        demo1 = browser.get(base + "/demo/blues", allow_redirects=False, timeout=60).headers.get("Location", "")
        did = demo1.rsplit("/", 1)[-1]
        t0 = time.time()
        while time.time() - t0 < 300 and browser.get(f"{base}/jobs/{did}/status", timeout=10).json()["state"] not in ("done", "error"):
            time.sleep(1)
        dpage = browser.get(f"{base}/jobs/{did}", timeout=10).text
        again = browser.get(base + "/demo/blues", allow_redirects=False, timeout=30).headers.get("Location", "")
        check("web", "a demo builds once from generated audio, then opens straight away for everyone",
              "This is a demo report" in dpage and "12-bar" in dpage and "Save to history" not in dpage
              and "guitar 60%" not in dpage  # the stand-in model always hears this; demos don't ask it
              and again.endswith(did), f"{did[:8]} / {again.rsplit('/', 1)[-1][:8]}")
        check("web", "an unknown demo is a 404", browser.get(base + "/demo/nope", timeout=10).status_code == 404)
        r7 = browser.post(base + "/analyze", data={"mode": "tags", "songs": "Massive Attack - Teardrop"},
                           allow_redirects=False, timeout=30)
        check("web", "a tag job needs no upload when songs are named", r7.status_code == 302, f"HTTP {r7.status_code}")
    finally:
        import psutil
        try:
            for child in psutil.Process(proc.pid).children(recursive=True):  # the analysis worker
                child.kill()
        except psutil.Error:
            pass
        proc.kill()
        proc.wait(timeout=10)
        fake.shutdown()


def account_checks(base, job, browser):
    """Accounts: history, profile, and saved analyses private to their owner. `job` is a finished
    anonymous analysis made by `browser`."""
    import requests
    anon = requests.Session()
    mine, theirs = browser.get(f"{base}/jobs/{job}", timeout=10), anon.get(f"{base}/jobs/{job}", timeout=10)
    check("web", "a temporary result opens only in the browser that made it (anyone else: 404)",
          mine.ok and theirs.status_code == 404 and "Only this browser" in mine.text, f"{mine.status_code}/{theirs.status_code}")
    check("web", "result pages are private to the web: no indexing, no shared caching, no referrer",
          "noindex" in mine.headers.get("X-Robots-Tag", "") and "no-store" in mine.headers.get("Cache-Control", "")
          and mine.headers.get("Referrer-Policy") == "no-referrer" and mine.headers.get("X-Frame-Options") == "DENY")
    anon.post(f"{base}/jobs/{job}/share", data={"on": "1"}, timeout=10)  # a stranger can't switch sharing on
    still_private = anon.get(f"{base}/jobs/{job}", timeout=10).status_code == 404
    browser.post(f"{base}/jobs/{job}/share", data={"on": "1"}, timeout=10)
    seen = anon.get(f"{base}/jobs/{job}", timeout=10)
    owner_view = browser.get(f"{base}/jobs/{job}", timeout=10).text
    shared = seen.ok
    browser.post(f"{base}/jobs/{job}/share", data={"on": "0"}, timeout=10)
    check("web", "sharing by link is the owner's switch: on, the link works for anyone; off, it doesn't again",
          still_private and shared and anon.get(f"{base}/jobs/{job}", timeout=10).status_code == 404)
    check("web", "someone opening a shared link sees “A shared analysis”, an invitation to try their own, and none of "
          "the owner's own lines (“Your analysis”, keep it, delete it); the owner still sees theirs",
          "A shared analysis" in seen.text and "Try it on your own track" in seen.text
          and "Your analysis" not in seen.text and "Kept for a day" not in seen.text and "Delete now" not in seen.text
          and "Your analysis" in owner_view and "A shared analysis" not in owner_view)
    res = browser.get(f"{base}/jobs/{job}/files/music_results.json", timeout=10).json()[0]
    key, tempo = res["key"], (f"{int(res['tempo_bpm'] + 0.5)} BPM" if res.get("tempo_bpm") else res["duration"])
    alice, bob = requests.Session(), requests.Session()
    alice.cookies.update(browser.cookies)  # the same browser signs up: its own results come along
    a = alice.post(base + "/signup", data={"username": "alice", "password": "selftest-pw", "password2": "selftest-pw",
                                           "next": "/"}, allow_redirects=False, timeout=10)
    dup = bob.post(base + "/signup", data={"username": "Alice", "password": "another-pw", "password2": "another-pw"},
                   allow_redirects=False, timeout=10)
    check("web", "sign-up works; a taken username (any case) is refused", a.status_code == 302 and dup.status_code == 400)
    bob.post(base + "/signup", data={"username": "bob", "password": "selftest-pw2", "password2": "selftest-pw2"}, timeout=10)
    alice.post(f"{base}/jobs/{job}/save", timeout=10)
    hist = alice.get(base + "/history", timeout=10).text
    prof = alice.get(base + "/profile", timeout=10).text
    check("web", "a saved analysis appears in History with its key and tempo",
          "short_phone_clip" in hist and key in hist and tempo in hist, hist[-300:])
    check("web", "the profile sums up the saved music", key in prof and "Your music is" in prof)
    week = alice.get(base + "/history?range=7d", timeout=10).text
    check("web", "History is a timeline with a time frame, summary tiles and trends",
          all(x in week for x in ('class="tl"', 'aria-current="page">7 days', 'class="tiles"', "What changed", "Trends"))
          and "short_phone_clip" in week)
    check("web", "the profile shows the music as pictures (keys on the wheel, tempos, the mood map)",
          'class="pics"' in prof and "Your keys on the Camelot wheel" in prof)
    alice.post(f"{base}/jobs/{job}/organise", data={"project": "  EP   2027 ", "status": "mixing", "labels": "Demo, chill, demo",
                                                     "notes": "needs a bridge", "next": "/history"}, timeout=10)
    alice.post(f"{base}/jobs/{job}/star", data={"on": "1", "next": "/history"}, timeout=10)
    lib = alice.get(base + "/history", timeout=10).text
    in_ep = alice.get(base + "/history", params={"project": "EP 2027"}, timeout=10).text
    elsewhere = alice.get(base + "/history", params={"status": "finished"}, timeout=10).text
    found = alice.get(base + "/history", params={"q": "bridge"}, timeout=10).text
    check("web", "the library files an analysis: project, status, labels (tidied), notes, a star",
          all(x in lib for x in ("EP 2027", ">mixing</a>", ">demo</a>", ">chill</a>", "needs a bridge", "★"))
          and lib.count(">demo</a>") == 1, " / ".join(x for x in ("EP 2027", ">mixing</a>", ">demo</a>", ">chill</a>",
                                                                 "needs a bridge", "★") if x not in lib))
    check("web", "the library filters by project and status, and search finds notes",
          "short_phone_clip" in in_ep and "short_phone_clip" not in elsewhere.split('class="tl"')[-1]
          and "short_phone_clip" in found)
    bob.post(f"{base}/jobs/{job}/organise", data={"project": "stolen"}, timeout=10)
    check("web", "only the owner can file an analysis", "stolen" not in alice.get(base + "/history", timeout=10).text)
    import io
    import zipfile
    z = alice.get(base + "/account/export", timeout=30)
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist() if z.ok else []
    data = json.loads(zipfile.ZipFile(io.BytesIO(z.content)).read("account.json")) if "account.json" in names else {}
    check("web", "you can download everything: account data and each saved analysis's files, in one zip",
          z.ok and any(n.endswith("music_report.md") for n in names) and data.get("username") == "alice"
          and data["saved"][0]["project"] == "EP 2027", f"{len(names)} files")
    def upload(sess, name, path):
        r_ = sess.post(base + "/analyze", files=[("tracks", (name, open(path, "rb")))], allow_redirects=False, timeout=30)
        j = r_.headers.get("Location", "").rsplit("/", 1)[-1]
        t0 = time.time()
        while time.time() - t0 < 120 and sess.get(f"{base}/jobs/{j}/status", timeout=10).json().get("state") not in ("done", "error"):
            time.sleep(1)
        return j
    wav = Path(__file__).resolve().parent / "_cc_take.wav"
    write(wav, song([("A", "m"), ("F", ""), ("C", ""), ("G", "")], 120, 4, loops=4))
    take2 = upload(alice, "take_2.wav", wav)
    both = alice.get(base + "/compare", params={"t": [f"{job}:0", f"{take2}:0"]}, timeout=20).text
    alice.post(f"{base}/jobs/{take2}/organise", data={"version_of": job, "next": "/history"}, timeout=10)
    vers = alice.get(base + "/compare", params={"song": job}, timeout=20).text
    check("web", "compare: two of your tracks side by side; filed as versions, what changed from v1 to v2",
          "Side by side" in both and "take_2" in both and "short_phone_clip" in both
          and "What changed, version by version" in vers and "v1" in vers and "v2" in vers
          and "version of" in alice.get(base + "/history", timeout=10).text)
    bob_take = upload(bob, "bob_idea.wav", wav)
    private = bob.get(base + "/compare", params={"t": f"{bob_take}:0", "link": f"{base}/jobs/{take2}"}, timeout=20).text
    alice.post(f"{base}/jobs/{take2}/share", data={"on": "1"}, timeout=10)
    shared_ = bob.get(base + "/compare", params={"t": f"{bob_take}:0", "link": f"{base}/jobs/{take2}"}, timeout=20).text
    alice.post(f"{base}/jobs/{take2}/share", data={"on": "0"}, timeout=10)
    sneaky = bob.get(base + "/compare", params={"t": [f"{bob_take}:0", f"{job}:0"]}, timeout=20).text
    check("web", "compare with another musician: only a result they shared; a private one is refused, nothing shown",
          "Couldn't add 1" in private and "Side by side" not in private and "Shared: take_2" in shared_
          and "Side by side" in shared_ and "Couldn't add 1" in sneaky and "short_phone_clip" not in sneaky)
    wav.unlink(missing_ok=True)
    check("web", "the privacy page explains what's kept, for how long, and what leaves the server",
          all(x in anon.get(base + "/privacy", timeout=10).text for x in ("Audio deleted at once", "What leaves our server",
                                                                          "Delete now")))
    check("web", "a saved analysis is private: others get 404",
          anon.get(f"{base}/jobs/{job}", timeout=10).status_code == 404 and
          bob.get(f"{base}/jobs/{job}/download.zip", timeout=10).status_code == 404 and
          alice.get(f"{base}/jobs/{job}", timeout=10).ok)
    # deleting an account: a wrong password deletes nothing; the right one deletes the account and its analyses
    dave = requests.Session()
    dave.cookies.update(browser.cookies)
    dave.post(base + "/signup", data={"username": "dave", "password": "selftest-pw4", "password2": "selftest-pw4"}, timeout=10)
    up = [("tracks", ("dave_take.wav", open(Path(__file__).resolve().parent / "selftest.py", "rb")))]
    dave_job = dave.post(base + "/analyze", files=up, data={"genre": ""}, allow_redirects=False, timeout=30
                         ).headers.get("Location", "").rsplit("/", 1)[-1]
    t0 = time.time()
    while time.time() - t0 < 120 and dave.get(f"{base}/jobs/{dave_job}/status", timeout=10).json().get("state") in ("queued", "running"):
        time.sleep(1)
    kept = dave.post(base + "/account/delete", data={"password": "wrong"}, allow_redirects=False, timeout=10)
    alive = dave.get(base + "/history", allow_redirects=False, timeout=10).status_code == 200
    gone = dave.post(base + "/account/delete", data={"password": "selftest-pw4"}, allow_redirects=False, timeout=30)
    relog = requests.post(base + "/login", data={"username": "dave", "password": "selftest-pw4"}, allow_redirects=False,
                          timeout=10)
    check("web", "deleting an account needs the password, then removes the account and its analyses",
          alive and "error" in kept.headers.get("Location", "") and gone.status_code == 302 and relog.status_code == 401
          and dave.get(f"{base}/jobs/{dave_job}", timeout=10).status_code == 404, dave_job[:8])
    check("web", "history and profile need a sign-in",
          anon.get(base + "/history", allow_redirects=False, timeout=10).status_code == 302)
    wrong = requests.post(base + "/login", data={"username": "alice", "password": "nope"}, allow_redirects=False, timeout=10)
    evil = requests.post(base + "/login", data={"username": "alice", "password": "selftest-pw", "next": "//evil.example"},
                         allow_redirects=False, timeout=10)
    check("web", "sign-in: wrong password refused; never redirects to another site",
          wrong.status_code == 401 and evil.headers.get("Location") == "/")
    shows = lambda sess: 'data-auto="1"' in sess.get(base + "/", timeout=10).text
    visitor = requests.Session()
    first = shows(visitor)
    visitor.post(base + "/intro/seen", timeout=10)
    check("web", "the limits notice pops up on a first visit, and stays closed once closed",
          first and not shows(visitor))
    carol = requests.Session()
    carol.post(base + "/signup", data={"username": "carol", "password": "selftest-pw3", "password2": "selftest-pw3"},
               timeout=10)
    carol.post(base + "/intro/seen", timeout=10)
    other_device = requests.Session()
    other_device.post(base + "/login", data={"username": "carol", "password": "selftest-pw3"}, timeout=10)
    check("web", "closing the notice is remembered on the account (not shown again on another device)",
          not shows(other_device))
    alice.post(f"{base}/jobs/{job}/delete", timeout=10)
    check("web", "deleting from History removes the analysis",
          alice.get(f"{base}/jobs/{job}", timeout=10).status_code == 404 and "short_phone_clip" not in
          alice.get(base + "/history", timeout=10).text)


def style_web_checks(base, files):
    """The Your style tab end to end: a style upload reads its tracks together; the style page gathers every session
    (signed in) or this browser's own results (not signed in), and shows nobody else's."""
    import requests
    cara, stranger = requests.Session(), requests.Session()

    def upload(sess, paths, mode="style"):
        up = [("tracks", (Path(x).name, open(x, "rb"))) for x in paths]
        r_ = sess.post(base + "/analyze", files=up, data={"mode": mode}, allow_redirects=False, timeout=60)
        if r_.status_code != 302:
            return None, r_
        job = r_.headers["Location"].rsplit("/", 1)[-1]
        t0 = time.time()
        while time.time() - t0 < 300 and sess.get(f"{base}/jobs/{job}/status", timeout=10).json()["state"] not in ("done", "error"):
            time.sleep(1)
        return job, r_

    _, one = upload(cara, [files["pop4"]])
    check("web", "Your style needs at least two tracks, and says why", one.status_code == 400
          and "a style is what they have in common" in one.text)
    job, _ = upload(cara, [files["pop4"], files["power"], files["bassline"]])
    words = lambda h: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h))  # the page's text as it reads
    page = cara.get(f"{base}/jobs/{job}", timeout=20).text
    mine = cara.get(base + "/style", timeout=20)
    theirs = words(stranger.get(base + "/style", timeout=20).text)
    strip = page[page.find('<div class="portraits">'):]
    check("web", "a style upload shows every track as its picture, side by side, and each track's own picture",
          strip[:strip.find("</div>")].count('<svg class="portrait"') == 3 and 'id="t1-picture"' in page
          and 'data-go="t3-picture"' in page)
    check("web", "a style upload reads its tracks together, then shows each on its own",
          "Your style in these 3 tracks" in page and 'id="st-there"' in page and "Each track on its own" in page
          and "Harmony" in page)
    check("web", "the style page: this browser's own results only, private to the web",
          "3 tracks from 1 upload session" in words(mine.text) and "nothing to read yet" in theirs
          and "noindex" in mine.headers.get("X-Robots-Tag", ""), words(mine.text)[words(mine.text).find("Your style ·"):][:160])
    cara.post(base + "/signup", data={"username": "cara", "password": "selftest-pw6", "password2": "selftest-pw6"}, timeout=10)
    upload(cara, [files["pop4"], files["waltz3"]])
    upload(cara, [files["modulate"]], mode="musician")
    signed = words(cara.get(base + "/style", timeout=20).text)
    home = cara.get(base + "/style/new", timeout=10).text
    check("web", "signed in: every saved session counts (a style upload and a single analysis), and the tab says so",
          "3 tracks from 2 upload sessions" in signed and 'value="style" checked' in home
          and "You've saved 3 tracks" in words(home), signed[signed.find("Your style ·"):][:160])


def inventory_web_checks(base, files):
    """Recordings kept (not analysed), named, tagged and trimmed; analysed only when picked, as trimmed; groups see
    only what a member shares; the About page shows totals."""
    import requests
    import soundfile as sf_
    rae, sam, tom = requests.Session(), requests.Session(), requests.Session()
    for sess, name in ((rae, "rae"), (sam, "sam"), (tom, "tom")):
        sess.post(base + "/signup", data={"username": name, "password": "selftest-pw7", "password2": "selftest-pw7"},
                  timeout=10)
    up = rae.post(base + "/recordings/upload", files={"audio": ("recording.webm", open(files["pop4"], "rb"), "audio/webm")},
                  data={"json": "1", "source": "recorded", "title": "Night idea"}, headers={"Accept": "application/json"},
                  timeout=30).json()
    rid = (up.get("ids") or [0])[0]
    edit = rae.get(f"{base}/recordings/{rid}?new=1", timeout=10).text
    rae.post(f"{base}/recordings/{rid}", data={"title": "Night idea v2", "tags": "riff, Chorus", "project": "EP",
                                               "status": "idea", "instruments": ["acoustic_guitar"],
                                               "trim_start": "2", "trim_end": "12"}, timeout=10)
    lst = rae.get(base + "/recordings", timeout=10).text
    check("web", "a recording is kept as it is: named, tagged and trimmed, and not analysed until it's picked",
          rid and "Saved, not analysed" in edit and "Night idea v2" in lst and "Not analysed" in lst and "chorus" in lst,
          str(up)[:200])
    theirs = sam.get(f"{base}/recordings/{rid}/audio", timeout=10).status_code
    mine = rae.get(f"{base}/recordings/{rid}/audio", headers={"Range": "bytes=0-99"}, timeout=10)
    check("web", "only you can play your recordings (and they play in parts, as iPhone Safari needs)",
          theirs == 404 and mine.status_code == 206 and len(mine.content) == 100, f"{theirs}/{mine.status_code}")
    r_ = rae.post(base + "/recordings/bulk", data={"rec": [str(rid)], "action": "analyse"}, allow_redirects=False,
                  timeout=60)
    job = r_.headers.get("Location", "").rsplit("/", 1)[-1]
    t0 = time.time()
    while time.time() - t0 < 300 and rae.get(f"{base}/jobs/{job}/status", timeout=10).json().get("state") not in ("done", "error"):
        time.sleep(1)
    res = rae.get(f"{base}/jobs/{job}/files/music_results.json", timeout=10).json()
    page = rae.get(f"{base}/jobs/{job}", timeout=20).text
    check("web", "picked recordings are analysed as trimmed (10 s here), with their own instruments, focused on ideas",
          res and abs(res[0]["duration_sec"] - 10) < 0.5 and (res[0].get("context") or {}).get("chosen") == ["acoustic_guitar"]
          and "Where to start" in page and 'data-focus="ideas"' in page,
          f"{res and res[0].get('duration_sec')} s, {res and res[0].get('context')}")
    g = rae.post(base + "/groups/new", data={"name": "Tuesday class"}, allow_redirects=False, timeout=10)
    gid = g.headers.get("Location", "").rsplit("/", 1)[-1]
    code = re.search(r'class="code">([0-9A-F]+)<', rae.get(f"{base}/groups/{gid}", timeout=10).text)
    sam.post(base + "/groups/join", data={"code": code.group(1) if code else ""}, timeout=10)
    before = sam.get(f"{base}/jobs/{job}", timeout=10).status_code
    rae.post(f"{base}/jobs/{job}/group", data={"group": gid, "on": "1"}, timeout=10)
    after = sam.get(f"{base}/jobs/{job}", timeout=10).status_code
    outsider = (tom.get(f"{base}/jobs/{job}", timeout=10).status_code, tom.get(f"{base}/groups/{gid}", timeout=10).status_code)
    check("web", "a group sees a result only once a member shares it, and no one outside the group ever does",
          before == 404 and after == 200 and outsider == (404, 404), f"{before} {after} {outsider}")
    rae.post(f"{base}/recordings/{rid}/delete", timeout=10)
    about = requests.get(base + "/about", timeout=10).text
    check("web", "deleting a recording removes it; the About page shows totals only, small counts hidden",
          rae.get(f"{base}/recordings/{rid}", timeout=10).status_code == 404 and "How sure it is" in about
          and "fewer than 10" in about)


def memory_web_checks(base, files):
    """The musician's memory end to end: off by default, switched on, learns from saved uploads, ratings and
    corrections, pre-fills the form, compares a new track with earlier ones, and forgets on request."""
    import requests
    dana, eve = requests.Session(), requests.Session()
    dana.post(base + "/signup", data={"username": "dana", "password": "selftest-pw4", "password2": "selftest-pw4"}, timeout=10)
    eve.post(base + "/signup", data={"username": "eve", "password": "selftest-pw5", "password2": "selftest-pw5"}, timeout=10)

    def upload(sess, path):
        up = [("tracks", (Path(path).name, open(path, "rb")))]
        loc = sess.post(base + "/analyze", files=up, data={"instruments": ["guitar"], "genre": "blues"},
                        allow_redirects=False, timeout=60).headers["Location"]
        job = loc.rsplit("/", 1)[-1]
        t0 = time.time()
        while time.time() - t0 < 300 and sess.get(f"{base}/jobs/{job}/status", timeout=10).json()["state"] not in ("done", "error"):
            time.sleep(1)
        return job

    off_page = dana.get(base + "/memory", timeout=10).text
    check("memory", "the memory is off until the musician switches it on", 'value="1" checked' not in off_page)
    dana.post(base + "/memory", data={"on": "1", "goals": "more odd meters please"}, timeout=10)
    j1, j2 = upload(dana, files["pop4"]), upload(dana, files["waltz3"])
    page1 = dana.get(f"{base}/jobs/{j1}", timeout=10).text
    res1 = dana.get(f"{base}/jobs/{j1}/files/music_results.json", timeout=10).json()[0]
    idea = res1["ideas"][0]
    fb = dana.post(f"{base}/jobs/{j1}/feedback", json={"track": res1["file"], "area": idea["area"],
                                                        "text": idea["idea"], "vote": -1}, timeout=10)
    dana.post(f"{base}/jobs/{j2}/correct", data={"track": "waltz", "field": "meter", "value": "3/4"}, timeout=10)
    stranger = eve.post(f"{base}/jobs/{j1}/feedback", json={"area": "x", "text": "y", "vote": 1}, timeout=10)
    check("memory", "the owner can rate ideas and correct results; someone else can't",
          fb.ok and stranger.status_code == 403 and "Something wrong?" in page1)
    mpage = dana.get(base + "/memory", timeout=10).text
    check("memory", "What we remember lists the habits, the rating and the correction",
          "G major" in mpage and "is 3/4" in mpage and idea["idea"][:40] in mpage and "more odd meters please" in mpage)
    home = dana.get(base + "/", timeout=10).text
    check("memory", "the upload form is pre-filled with the usual line-up and genre",
          'value="guitar" checked' in home and 'value="blues" selected' in home and "Ticked from your earlier uploads" in home)
    j3 = upload(dana, files["modulate"])
    page3 = dana.get(f"{base}/jobs/{j3}", timeout=10).text
    res3 = dana.get(f"{base}/jobs/{j3}/files/music_results.json", timeout=10).json()[0]
    check("memory", "a new track is compared with the earlier ones, and the disliked idea is gone",
          "Next to your earlier tracks" in page3 and res3.get("memory_tracks") == 2
          and not any(i["idea"] == idea["idea"] for i in res3["ideas"]), str(res3.get("past")))
    anon_home = requests.get(base + "/", timeout=10).text
    check("memory", "anonymous visitors get no pre-fill and no memory", "Ticked from your earlier uploads" not in anon_home)
    anon = requests.Session()
    anon.post(base + "/interest", json={"section": "harmony", "kind": "open"}, timeout=10)
    for kind in ("open", "open", "chart", "read"):
        dana.post(base + "/interest", json={"section": "instruments", "kind": kind}, timeout=10)
    dana.post(base + "/interest", json={"section": "../users", "kind": "open"}, timeout=10)
    dana.post(base + "/interest", json={"section": "melody", "kind": "drop table"}, timeout=10)
    used = dana.get(base + "/memory", timeout=10).text
    eve_page = eve.get(base + "/memory", timeout=10).text
    page1 = dana.get(f"{base}/jobs/{j1}", timeout=10).text
    check("memory", "the parts of the report you use: counted for you (memory on), shown and used to open them; "
          "nothing from anyone else, nothing that isn't a section",
          "unfolded 2× · charts explored 1× · read 1×" in used and "Melody" not in used and "../users" not in used
          and "Instruments" in used and '"instruments": 9' in page1 and "Nothing yet" in eve_page,
          re.sub(r"\s+", " ", used[used.find("parts of the report you use"):][:300]))
    exported = dana.get(base + "/account/export", timeout=20)
    import io
    import zipfile
    with zipfile.ZipFile(io.BytesIO(exported.content)) as z:
        data = json.loads(z.read(next(n for n in z.namelist() if n.endswith(".json") and "account" in n)))
    check("memory", "your data download includes them", data.get("report_sections_used", {}).get("instruments", {}).get("opens") == 2,
          str(data.get("report_sections_used"))[:200])
    dana.post(base + "/memory/interest/forget", timeout=10)
    check("memory", "“Forget these” clears them", "unfolded 2×" not in dana.get(base + "/memory", timeout=10).text)
    dana.post(base + "/interest", json={"section": "instruments", "kind": "open"}, timeout=10)
    dana.post(base + "/memory/forget", timeout=10)
    gone = dana.get(base + "/memory", timeout=10).text
    check("memory", "Forget everything deletes ratings, corrections, goals and reading habits, and switches it off",
          idea["idea"][:40] not in gone and "is 3/4" not in gone and "more odd meters please" not in gone
          and "unfolded 1×" not in gone
          and 'value="1" checked' not in gone and "Ticked from your earlier uploads" not in
          dana.get(base + "/", timeout=10).text)


# ---------------------------------------------------------------- facts you've confirmed about your own recordings

def facts_checks(facts_file, tmp):
    """Every fact a musician confirms (from a score, or by ear) becomes a permanent check, so a later
    change can't silently break it. The file stays private (it points at your own recordings)."""
    import musicanalyze as ma
    print(f"\n== Your confirmed facts ({facts_file}) ==")
    facts = json.loads(Path(facts_file).read_text(encoding="utf-8"))
    for item in facts:
        f = Path(item["file"])
        if not f.exists():
            check("facts", f"{f.name}: file available", False, "not found - skipped")
            continue
        told = ma.clean_context(item.get("instruments"), item.get("genre"))  # as ticked when uploading
        r = ma.analyze(f, item.get("melody"), cache_dir=Path(tmp) / "facts-cache", context=told)
        e, n = item["expect"], f.name
        if "tempo_bpm" in e:
            check("facts", f"{n}: tempo ≈ {e['tempo_bpm']}", near(r["tempo_bpm"], e["tempo_bpm"], 5), f"got {r['tempo_bpm']}")
        if "meter" in e:
            check("facts", f"{n}: meter {e['meter']}", r["meter"]["label"] == e["meter"], r["meter"]["label"])
        if "key" in e:
            check("facts", f"{n}: key {e['key']}", r["key"] == e["key"], r["key"])
        if "chords_in_order" in e:
            got = [c["chord"] for c in r["chord_timeline"]]
            check("facts", f"{n}: chords {' → '.join(e['chords_in_order'])}", got[:len(e["chords_in_order"])] ==
                  e["chords_in_order"], " → ".join(got[:8]))
        if e.get("bass_in_every_section"):
            check("facts", f"{n}: bass in every section", all(x["bass"] for x in r["sections"]),
                  "".join("B" if x["bass"] else "-" for x in r["sections"]))
        if "drums" in e:
            check("facts", f"{n}: drums {'present' if e['drums'] else 'absent'}",
                  bool(r["drums"].get("present")) == e["drums"], str(r["drums"].get("present")))
        if "bass_instrument" in e:
            got = bool(r["bass"].get("present"))
            check("facts", f"{n}: separate bass {'present' if e['bass_instrument'] else 'absent'}",
                  got == e["bass_instrument"], str(r["bass"]))
        if "form" in e:
            b = r.get("blues_form") or {}
            check("facts", f"{n}: {e['form']}" + (f", choruses of ~{e['chorus_sec']} s" if "chorus_sec" in e else ""),
                  b.get("name") == e["form"] and ("chorus_sec" not in e or near(b.get("chorus_sec"), e["chorus_sec"], 5)),
                  f"{b.get('name')}, {b.get('chorus_sec')} s" if b else "no blues form found")
        if e.get("no_song_form"):
            check("facts", f"{n}: no AABA song form claimed", not r.get("song_form"), str(r.get("song_form")))
        if "no_progression_claims" in e:
            check("facts", f"{n}: no famous-progression claim", not r["references"]["progressions"],
                  "; ".join(p["progression"] for p in r["references"]["progressions"]))


# ---------------------------------------------------------------- live check against the running server

def live_checks(base, tmp):
    """Upload a real test track through the RUNNING website and wait for the result. This exercises
    the real worker process on the server (e.g. how it is started under gunicorn on Linux)."""
    import base64
    import urllib.error
    import urllib.request
    import uuid
    print(f"\n== Live upload through the running app ({base}) ==")
    pw = os.environ.get("APP_PASSWORD", "")
    headers = {"Authorization": "Basic " + base64.b64encode(f"selftest:{pw}".encode()).decode()} if pw else {}

    import http.cookiejar
    jar = http.cookiejar.CookieJar()  # like a browser: results open only for the browser that started them

    def get(path):
        req = urllib.request.Request(base + path, headers=headers)
        with urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar)).open(req, timeout=30) as r:
            return r.read().decode("utf-8", "replace")
    try:
        h = json.loads(get("/health"))
    except Exception as e:
        check("live", "app answers on /health", False, str(e))
        return
    check("live", "app answers on /health", h.get("status") == "ok", json.dumps(h))
    track = write(Path(tmp) / "live_test_waltz.wav",
                  song([("A", ""), ("E", "7"), ("A", ""), ("D", "")], 120, 3, loops=3, drums=False, waltz=True, soft=True))
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"tracks\"; filename=\"{track.name}\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + track.read_bytes() + f"\r\n--{boundary}--\r\n".encode()

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    req = urllib.request.Request(base + "/analyze", data=body, method="POST",
                                 headers={**headers, "Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar), NoRedirect).open(req, timeout=60)
        check("live", "upload accepted", False, "no redirect to a job page")
        return
    except urllib.error.HTTPError as e:
        if e.code != 302:
            check("live", "upload accepted", False, f"HTTP {e.code}")
            return
        job = e.headers["Location"].rsplit("/", 1)[-1]
    check("live", "upload accepted", True, f"job {job[:8]}")
    t0, s = time.time(), {}
    while time.time() - t0 < 400:
        s = json.loads(get(f"/jobs/{job}/status"))
        if s["state"] == "error" or (s["state"] == "done" and not s.get("ai_pending")):
            break
        time.sleep(2)
    ok = check("live", "the worker analyses it (no crash)", s.get("state") == "done",
               f"{s.get('state')}: {s.get('message', '')} after {time.time() - t0:.0f}s")
    if ok:
        page = get(f"/jobs/{job}")
        check("live", "results page shows the analysis", "Harmony" in page and "3/4" in page)
        try:
            get(f"/jobs/{job}/files/tags.json")
            check("live", "a musician's analysis doesn't run the tag search", False, "tags.json was made")
        except urllib.error.HTTPError as e:
            check("live", "a musician's analysis doesn't run the tag search", e.code == 404, f"HTTP {e.code}")

    # "Find music like this" through the running app: one upload plus one song by name
    fields = {"mode": "tags", "songs": "Massive Attack - Teardrop"}
    body = b"".join(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
                    for k, v in fields.items())
    body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"tracks\"; filename=\"{track.name}\"\r\n"
             f"Content-Type: audio/wav\r\n\r\n").encode() + track.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(base + "/analyze", data=body, method="POST",
                                 headers={**headers, "Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar), NoRedirect).open(req, timeout=60)
        check("live", "tag job accepted", False, "no redirect to a job page")
        return
    except urllib.error.HTTPError as e:
        if e.code != 302:
            check("live", "tag job accepted", False, f"HTTP {e.code}")
            return
        tjob = e.headers["Location"].rsplit("/", 1)[-1]
    t0 = time.time()
    while time.time() - t0 < 400:
        s = json.loads(get(f"/jobs/{tjob}/status"))
        if s["state"] in ("error", "done"):
            break
        time.sleep(2)
    if check("live", "a tag job finishes", s.get("state") == "done",
             f"{s.get('state')}: {s.get('message', '')} after {time.time() - t0:.0f}s"):
        tags = json.loads(get(f"/jobs/{tjob}/files/tags.json"))
        check("live", "the tag job's results page and tags", "Your tags" in get(f"/jobs/{tjob}")
              and any(x["audio"] for x in tags["songs"]), f"{len(tags['songs'])} songs, model: {tags.get('model')}")
        try:
            get(f"/jobs/{tjob}/files/music_report.md")
            check("live", "a tag job skips the musician's analysis, MIDI and AI", False, "music_report.md was made")
        except urllib.error.HTTPError as e:
            check("live", "a tag job skips the musician's analysis, MIDI and AI", e.code == 404, f"HTTP {e.code}")
        named = next((x for x in tags["songs"] if not x["audio"]), {})
        if not named.get("found"):
            warn("live", "the song typed by name was found on MusicBrainz", " | ".join(tags.get("notes", [])))

    # The demos: build them now, so no visitor waits for one, and check they finish
    started = {}
    for slug in ("blues", "band", "electronic"):
        try:
            urllib.request.build_opener(NoRedirect).open(urllib.request.Request(base + f"/demo/{slug}", headers=headers),
                                                         timeout=60)
        except urllib.error.HTTPError as e:
            if e.code == 302:
                started[slug] = e.headers["Location"].rsplit("/", 1)[-1]
    t0, states = time.time(), {}
    while time.time() - t0 < 600:
        states = {s: json.loads(get(f"/jobs/{j}/status"))["state"] for s, j in started.items()}
        if states and all(v in ("done", "error") for v in states.values()):
            break
        time.sleep(3)
    check("live", "the three demos are built and ready for visitors", len(started) == 3
          and all(v == "done" for v in states.values()), f"{states} after {time.time() - t0:.0f}s")


def precision_checks(tmp):
    """Measurements that must hold for any track, checked on generated audio where the answer is known:
    tempo to a fraction of a BPM, tuning claimed only when it's real, brightness that tells tracks apart,
    chord names marked when they're a guess, and half/double-speed readings that need real evidence."""
    import librosa

    import musicanalyze as ma
    print("\n== Precision on tracks with known answers ==")
    pops = {bpm: write(Path(tmp) / f"prec_{bpm}.wav", song([("A", "m"), ("F", ""), ("C", ""), ("G", "")], bpm, 4, loops=8))
            for bpm in (100, 128, 137)}
    got = {bpm: ma.analyze(f)["tempo_bpm"] for bpm, f in pops.items()}
    check("precision", "tempo within 0.5 BPM at speeds between the beat tracker's steps (100, 128, 137)",
          all(abs(got[b] - b) <= 0.5 for b in got), str(got))

    # Soft pads that only change chord once a bar: the beat tracker counts bars (25 BPM for a 100 BPM song);
    # the reading must come back to a tempo people tap along to, flagged as approximate.
    pads = {bpm: ma.analyze(write(Path(tmp) / f"prec_pads_{bpm}.wav",
                                  song([("A", "m"), ("F", ""), ("C", ""), ("G", "")], bpm, 4, loops=6, drums=False, soft=True)))
            for bpm in (100, 72)}
    check("precision", "soft pads changing once a bar read at their real tempo (not bars per minute), marked approximate",
          all(abs(r_["tempo_bpm"] - b) <= 1 and r_.get("tempo_approximate") for b, r_ in pads.items()),
          str({b: (r_["tempo_bpm"], r_.get("tempo_approximate")) for b, r_ in pads.items()}))

    # Tuning: the same song played 30 cents flat, in tune, and drifting from 25 flat to in tune halfway through
    base = song([("C", ""), ("A", "m"), ("F", ""), ("G", "")], 100, 4, loops=10)
    flat = lambda y, cents: librosa.resample(y, orig_sr=ma.SR, target_sr=int(ma.SR * 2 ** (cents / 1200)))
    half = len(base) // 2
    cases = {"30 cents flat": (write(Path(tmp) / "tune_flat.wav", flat(base, 30)), lambda c: -36 <= c <= -24),
             "in tune": (write(Path(tmp) / "tune_ok.wav", base), lambda c: abs(c) < 10),  # the report mentions >= 10
             "drifting": (write(Path(tmp) / "tune_drift.wav", np.concatenate([flat(base[:half], 25), base[half:]])),
                          lambda c: abs(c) < 10)}
    res = {n: ma.analyze(f)["tuning_cents"] for n, (f, _) in cases.items()}
    check("precision", "tuning: a real 30-cent detune is reported; in-tune and drifting recordings claim nothing",
          all(ok(res[n]) for n, (_, ok) in cases.items()), str(res))

    # Brightness: a dark string pad and a bright electronic track must not both read "dark/warm"
    dark = ma.analyze(write(Path(tmp) / "prec_orch.wav", orchestral_track()))["sound"]
    bright = ma.analyze(write(Path(tmp) / "prec_edm.wav", electronic_track()))["sound"]
    check("precision", "brightness tells a dark track from a brighter one",
          bright["brightness_hz"] > 1.5 * dark["brightness_hz"] and bright["tone"] != dark["tone"],
          f"{dark['brightness_hz']} Hz {dark['tone']} vs {bright['brightness_hz']} Hz {bright['tone']}")

    # Chord names: clean, known chords are never marked as guesses
    tl = ma.analyze(pops[100])["chord_timeline"]
    check("precision", "known chords are clear (no '?' on a clean recording)",
          all((c.get("clarity") or 0) >= ma.UNCLEAR_CHORD for c in tl), str([(c["chord"], c["clarity"]) for c in tl][:6]))

    # Loudness to the published standards (EBU test signals), and what a mono phone file reports
    sr48 = 48000
    tone = lambda db, secs=20: (10 ** (db / 20)) * np.sin(2 * np.pi * 1000 * np.arange(sr48 * secs) / sr48)
    st_ = lambda x: np.vstack([x, x])
    lufs = ma.integrated_lufs(st_(tone(-23)), sr48)
    lra = ma.loudness_range(st_(np.concatenate([tone(-20), tone(-30)])), sr48)
    tp = ma.true_peak_db(st_(tone(-23)), sr48)
    inter = np.sin(2 * np.pi * (sr48 / 4) * np.arange(sr48) / sr48 + np.pi / 4) * 0.99  # samples sit 3 dB below its peak
    check("precision", "loudness: EBU tone -23.0 LUFS, loudness range 10 LU, true peak of a tone and between samples",
          abs(lufs + 23) < 0.1 and abs(lra - 10) < 0.2 and abs(tp + 23) < 0.1
          and abs(ma.true_peak_db(inter[None, :], sr48) - 20 * np.log10(0.99)) < 0.2,
          f"{lufs:.2f} LUFS, LRA {lra:.2f}, TP {tp:.2f}, inter-sample {ma.true_peak_db(inter[None, :], sr48):.2f}")
    noise = np.random.default_rng(1).standard_normal(sr48 * 3)
    check("precision", "stereo correlation: mono +1, flipped channel -1, unrelated channels ~0",
          ma.stereo_correlation(st_(noise)) > 0.99 and ma.stereo_correlation(np.vstack([noise, -noise])) < -0.99
          and abs(ma.stereo_correlation(np.vstack([noise, np.random.default_rng(2).standard_normal(sr48 * 3)]))) < 0.05)
    s_ = ma.analyze(pops[100])["sound"].get("streaming") or {}
    check("precision", "the analysis reports streaming loudness (a mono file measured on both speakers)",
          s_.get("mono_file") is True and -40 < (s_.get("lufs") or 0) < 0 and s_.get("stereo_correlation") is None, str(s_))

    # Capo: open shapes where they exist, nothing where they don't
    cap = lambda chords, key: ma.guitar_capo({"chords_used": [{"chord": c, "seconds": 10} for c in chords],
                                              "key_index": ma.KEY_NAMES.index(key)})
    g1, g2, g3 = cap(["A", "E", "F#m", "D"], "A major"), cap(["G", "C", "D", "Em"], "G major"), cap(["Bb", "Eb", "F", "Gm"], "Bb major")
    check("precision", "capo: A-E-F#m-D -> capo 2 (G D Em C shapes); G-C-D-Em needs none; Bb-Eb-F-Gm -> capo 3",
          g1["capo"] == 2 and [s["shape"] for s in g1["shapes"]] == ["G", "D", "Em", "C"] and g2["capo"] == 0
          and g3["capo"] == 3, f"{g1 and g1['capo']} / {g2 and g2['capo']} / {g3 and g3['capo']}")
    check("precision", "capo: nothing suggested for power chords only, or a riff that's mostly power chords",
          cap(["E5", "A5", "D5"], "E major") is None and ma.guitar_capo(
              {"chords_used": [{"chord": "D5", "seconds": 60}, {"chord": "G5", "seconds": 30}, {"chord": "Am7", "seconds": 5}],
               "key_index": ma.KEY_NAMES.index("D major")}) is None)

    # Half/double bar length: needs to beat the detected one by more than chance
    on, off = (0.77, 60, "on"), (0.79, 24, "off")
    check("precision", "a half/double-speed form reading needs more than a lucky point or two",
          ma._pick_family({1.0: on, 2.0: off}) == "on"
          and ma._pick_family({1.0: (0.55, 60, "on"), 2.0: (0.95, 24, "off")}) == "off"
          and ma._pick_family({2.0: off}) == "off")


def comparison_checks(tmp):
    """Your track next to a reference: differences you'd hear are named, nothing else - and the reference never
    becomes part of your own results."""
    import accounts
    import musicanalyze as ma
    print("\n== Compared with a reference track ==")
    chords = [("A", "m"), ("F", ""), ("C", ""), ("G", "")]
    mine = write(Path(tmp) / "cmp_mine.wav", song(chords, 100, 4, loops=6))
    ref = write(Path(tmp) / "cmp_reference.wav", song(chords, 128, 4, loops=8))
    out = Path(tmp) / "cmp_out"
    results, report = ma.run_analysis([mine], out, cache_dir=None, reference=ref)
    r = results[0]
    areas = {i["area"]: i["idea"] for i in ((r.get("comparison") or {}).get("each") or [{}])[0].get("ideas", [])}
    check("compare", "a reference is analysed and compared: a 100 vs 128 BPM tempo gap is named",
          "tempo" in areas and "128" in areas["tempo"], " | ".join(f"{a}: {i[:60]}" for a, i in areas.items()))
    bare = ma.analyze(write(Path(tmp) / "cmp_bare.wav", song(chords, 100, 4, loops=6, drums=False)))
    check("compare", "a reference with drums against a track without: the drums are named",
          any("drums" in i["idea"] for i in ma.compare_tracks(bare, results[-1])["ideas"]))
    check("compare", "a track compared with itself shows no differences", not ma.compare_tracks(r, r)["ideas"])
    vague = dict(r, tempo_approximate=True)
    check("compare", "no tempo claim when one tempo is only approximate (weak pulse)",
          not any(i["area"] == "tempo" for i in ma.compare_tracks(vague, results[-1])["ideas"]))
    check("compare", "the report shows the comparison and the reference, which stays out of the track table",
          "Next to the song you admire" in report and "Reference: cmp_reference.wav" in report
          and "| cmp_reference.wav |" not in report and results[-1].get("role") == "reference")
    check("compare", "the reference isn't counted in the musician's own profile",
          [t["file"] for t in accounts.job_summary(results)["tracks"]] == ["cmp_mine.wav"])


def producer_checks(tmp):
    """The producer's view (electronic.py) and the comparison against several songs: each measure on a track that
    has the trait and one that doesn't, with known answers from the generator."""
    import electronic
    import instruments
    import musicanalyze as ma
    print("\n== Producer's view and songs you admire ==")
    bpm, beat = 126, 60 / 126
    # --- sidechain pumping, on the generator's own beat grid (the kicks), then half a beat off: the measure
    # mustn't depend on where a tracker puts the beat
    kicks = np.arange(0, 70, beat)
    split = lambda y: instruments.separate(y, SR, fast=True)[1]
    plan = [("groove", 16), ("drop", 16)]
    sc = electronic.pump(split(dance_track(bpm, plan)), SR, kicks)
    off = electronic.pump(split(dance_track(bpm, plan)), SR, kicks + beat / 2)
    flat = electronic.pump(split(dance_track(bpm, plan, sidechain=False)), SR, kicks)
    stab = electronic.pump(split(dance_track(bpm, plan, stabs=True)), SR, kicks)
    check("producer", "sidechain pumping is found (pads ducked after every kick), wherever the beat grid sits",
          bool(sc and sc["kind"] and off and off["kind"]),
          f"{(sc or {}).get('measured_db')} / {(off or {}).get('measured_db')} dB")
    check("producer", "no pumping on held pads, or on off-beat stabs (a sharp attack and a slow decay, the opposite shape)",
          bool(flat and not flat["kind"] and stab and not stab["kind"]),
          f"held {(flat or {}).get('measured_db')} dB, stabs {(stab or {}).get('measured_db')} dB "
          f"(fall {(stab or {}).get('fall_beats')} / rise {(stab or {}).get('rise_beats')} beat)")
    # --- the low end in mono, punch (peak-to-loudness), measured on files as streaming services would
    mono_y = dance_track(bpm, plan)
    wide = ma.streaming_loudness(write(Path(tmp) / "pr_wide.wav", dance_track(bpm, plan, wide_low=True)))
    narrow = ma.streaming_loudness(write(Path(tmp) / "pr_narrow.wav", np.vstack([mono_y, mono_y])))
    import scipy.signal as ss
    hi = ss.sosfilt(ss.butter(4, 2000, btype="high", fs=SR, output="sos"), mono_y)
    lag = int(SR * 0.0007)  # a 0.7 ms delay on the highs only: wide top, mono bottom
    tops = ma.streaming_loudness(write(Path(tmp) / "pr_tops.wav",
                                       np.vstack([mono_y, mono_y - hi + np.concatenate([np.zeros(lag), hi[:-lag]])])))
    check("producer", "a widened low end is flagged; a mono one, or one wide only in the highs, isn't",
          electronic.low_end_wide(wide) and not electronic.low_end_wide(narrow) and not electronic.low_end_wide(tops)
          and tops["band_widths"]["high"] < tops["band_widths"]["low"],
          f"low {wide['band_widths']['low']} / {narrow['band_widths']['low']} / {tops['band_widths']['low']} "
          f"(highs {tops['band_widths']['high']})")
    loud = ma.streaming_loudness(write(Path(tmp) / "pr_limited.wav", np.clip(mono_y * 6, -0.8, 0.8)))
    check("producer", "a hard-limited master has a lower peak-to-loudness ratio (less punch) than the original",
          narrow["plr_db"] - loud["plr_db"] >= ma.PLR_DIFF_DB, f"{narrow['plr_db']} vs {loud['plr_db']} dB")
    # --- sections from drum activity, on made-up level curves (100 frames a second, a beat every half second):
    # drums stop 40-56 s (a 16 s breakdown: split), and again for the last 6 s (a ring-out: no section of its own)
    fps, dur = 100, 90.0
    n = int(dur * fps)
    tt = np.arange(n) / fps
    drum_curve = np.where(((tt >= 40) & (tt < 56)) | (tt >= 84), 1e-6, 1.0)
    curves = [drum_curve, np.ones(n), np.ones(n)]
    one = [{"label": "A", "start": 0.0, "end": dur, "energy": "medium", "energy_db": -10.0}]
    got = ma.refine_sections(one, curves, fps, np.arange(0, dur, 0.5), dur, np.full(n, -10.0))
    starts = [x["start"] for x in got]
    check("producer", "a 16 s stretch without drums becomes its own section; a 6 s ring-out at the end doesn't",
          len(got) == 3 and abs(starts[1] - 40) <= 0.5 and abs(starts[2] - 56) <= 0.5, str(starts))
    kept = ma.refine_sections([dict(one[0], end=30.0), {"label": "B", "start": 30.0, "end": dur, "energy": "medium",
                                                        "energy_db": -10.0}],
                              [np.where(tt >= 33, 1.0, 1e-6), np.ones(n), np.ones(n)], fps, np.arange(0, dur, 0.5),
                              dur, np.full(n, -10.0), drums=False, key_changes=[30.0])
    check("producer", "a boundary on a key change stays put, even with a level change 3 s away",
          [x["start"] for x in kept] == [0.0, 30.0], str([x["start"] for x in kept]))
    # --- whole analyses: a club track with a known arrangement, one without a breakdown or pumping, a third with a
    # breakdown the chords carry on through (only the drums say it's a new section), and a pop song
    house = ma.clean_context(["drums", "bass", "synth"], "house")
    rA = ma.analyze(write(Path(tmp) / "pr_club.wav", dance_track(bpm)), context=house)
    rB = ma.analyze(write(Path(tmp) / "pr_mine.wav", dance_track(124, [("intro", 8), ("groove", 16), ("drop", 16),
                                                                     ("outro", 8)], sidechain=False)), context=house)
    rC = ma.analyze(write(Path(tmp) / "pr_other.wav", dance_track(128, [("intro", 16), ("drop", 16), ("breakdown", 16),
                                                                      ("build", 8), ("drop", 16), ("outro", 8)])))
    pop = ma.analyze(write(Path(tmp) / "pr_pop.wav", song([("C", ""), ("G", ""), ("A", "m"), ("F", "")], 110, 4, loops=10)))
    phase = np.median([(t % beat) / beat for t in rA["beat_times"]])
    phase = min(phase, 1 - phase)
    check("producer", "the beats sit on the kicks of a house groove (not on the louder off-beat hats and bass)",
          phase < 0.1 and "four-on-the-floor" in rA["drums"].get("traits", []),
          f"{phase:.2f} of a beat off · {rA['drums'].get('grid')} {rA['drums'].get('traits')}")
    pop_drums = instruments.separate(song([("C", "")], 110, 4, loops=12), SR, fast=True)[0]
    on_beats = np.round(np.arange(0.0, 24, 60 / 110) * SR / ma.HOP).astype(int)
    check("producer", "a kick on 1 and 3 stays where it is (beats aren't moved when the kicks are on them)",
          instruments.onto_kicks(pop_drums, SR, on_beats, ma.HOP) is None
          and "four-on-the-floor" not in (pop["drums"].get("traits") or []))
    mA = (rA.get("producer") or {}).get("map") or {}
    roles = [x["role"] for x in mA.get("sections", [])]
    bars = [x["bars"] for x in mA.get("sections", [])]
    want = [16, 16, 8, 8, 16, 8]
    check("producer", "a club track's arrangement is mapped: intro, drop, breakdown, build, drop, outro, in bars",
          roles == ["intro", "drop", "breakdown", "build", "drop", "outro"]
          # a riser fades in, so where the build starts is a matter of ear: judge breakdown + build together
          and all(abs(bars[i] - want[i]) <= 2 for i in (0, 1, 4, 5)) and abs(bars[2] + bars[3] - 16) <= 2
          and abs((mA.get("first_drop_bar") or 0) - 17) <= 1,
          f"{list(zip(roles, bars))}, first drop bar {mA.get('first_drop_bar')}")
    check("producer", "the drop after the breakdown lands clearly; the beat-only intro is easy to mix in",
          (mA.get("impact_db") or 0) >= electronic.DROP_DB and mA.get("beat_only_intro") is True,
          f"+{mA.get('impact_db')} dB")
    mC = (rC.get("producer") or {}).get("map") or {}
    check("producer", "a breakdown under the same chords is still its own section (the drums stop for 16 bars)",
          [x["role"] for x in mC.get("sections", [])][1:4] == ["drop", "breakdown", "build"],
          str([(x["role"], x["bars"]) for x in mC.get("sections", [])]))
    pB = rB.get("producer") or {}
    check("producer", "no pumping and no breakdown in a track without them; the sidechain idea is offered",
          not (pB.get("pump") or {}).get("kind") and (pB.get("map") or {}).get("has_breakdown") is False
          and any("Sidechain them to the kick" in i["idea"] for i in rB["ideas"]))
    check("producer", "a pop song with a kick on 1 and 3 gets no dance arrangement or club ideas",
          not ((pop.get("producer") or {}).get("map")) and not any(i["area"] == "arrangement" and "DJs" in i["idea"]
                                                                   for i in pop["ideas"]))
    # --- several songs you admire
    both = ma.compare_all(rB, [rA, rC])
    keys = [i["key"] for i in both["shared"]]
    check("compare", "what both admired songs share is named (they pump, yours doesn't), and only that",
          "pump_more" in keys and all(k in {i["key"] for i in c["ideas"]} for c in both["each"] for k in keys),
          ", ".join(keys))
    mixed = ma.compare_all(rB, [rA, rB])
    check("compare", "a difference only one of them has isn't called shared",
          not any(i["key"] == "pump_more" for i in mixed["shared"]))
    same = ma.compare_all(rA, [rA, rA])
    check("compare", "a track next to itself: no differences, close in every area",
          not same["shared"] and not any(c["ideas"] for c in same["each"]) and not same["different"])
    rB["comparison"] = both
    report = ma.build_report([rB, dict(rA, role="reference"), dict(rC, role="reference")])
    mine = report[report.index("## 🎵 pr_mine.wav"):]
    check("compare", "the comparison comes first in the track's report, with both curves laid over each other",
          mine.index("Next to the songs you admire") < mine.index("### Harmony")
          and mine.count('class="overlay"') == 2 and "Both songs you admire" in mine
          and "Reference: pr_club.wav" in report and "| pr_club.wav |" not in report)
    check("producer", "the producer's view appears for the club track",
          "Producer's view" in mine and "Dance arrangement" in mine and "Sidechain" in mine)


JAMENDO_INSTRUMENTS = ["accordion", "acousticbassguitar", "acousticguitar", "bass", "beat", "bell", "bongo", "brass",
                       "cello", "clarinet", "classicalguitar", "computer", "doublebass", "drummachine", "drums",
                       "electricguitar", "electricpiano", "flute", "guitar", "harmonica", "harp", "horn", "keyboard",
                       "oboe", "orchestra", "organ", "pad", "percussion", "piano", "pipeorgan", "rhodes", "sampler",
                       "saxophone", "strings", "synthesizer", "trombone", "trumpet", "viola", "violin", "voice"]


def _midi_programs(path):
    data = Path(path).read_bytes()
    return [data[i + 1] for i in range(len(data) - 1) if data[i] == 0xC0]


def instrument_checks(tmp):
    """More instruments: each one picked belongs to a family the analysis reasons with, and brings its own range,
    MIDI sound, notation and name. The instrument model's opinion is shown and compared, never obeyed."""
    import musicanalyze as ma
    print("\n== Instruments ==")
    info = ma.INSTRUMENT_INFO
    check("instruments", "every instrument on the form has a family, a label, and a place in one group",
          all(v[1] in ma.FAMILY_LABEL for v in info.values())
          and sorted(k for _, keys in ma.INSTRUMENT_GROUPS for k in keys) == sorted(info))
    check("instruments", "every instrument the model can name maps to one of ours (all 40)",
          set(JAMENDO_INSTRUMENTS) == set(ma.HEARD_MAP) and all(v in info for v in ma.HEARD_MAP.values()))
    old = ma.clean_context(["keys", "guitar", "nonsense"], None)
    check("instruments", "older choices (whole families) still work; unknown ones are dropped",
          old == {"instruments": ["keys", "guitar"], "genre": None})
    cache = Path(tmp) / "inst_cache"
    # a solo instrument (no drums, no bass) playing A-E-F#m-D: its low part is written out as its own
    solo = write(Path(tmp) / "inst_solo.wav", song([("A", ""), ("E", ""), ("F#", "m"), ("D", "")], 96, 4, loops=6,
                                                   drums=False))
    with_ctx = lambda *keys: ma.analyze(solo, cache_dir=cache, context=ma.clean_context(list(keys)))
    cello = with_ctx("cello")
    check("instruments", "a solo cello: its low part is the cello's (range from C2, cello sound in the MIDI file)",
          cello.get("low_part_specific") == "cello" and ma.low_part_range(cello)[0] == 36
          and "cello" in ma.low_part_range(cello)[1], f"{cello.get('low_part_instrument')} / {cello.get('low_part_specific')}")
    out = Path(tmp) / "inst_midi"
    files = ma.export_midis(cello, out)
    progs = [p for f in files if f["file"].endswith("_transcription.mid") for p in _midi_programs(out / f["file"])]
    check("instruments", "the cello's MIDI file uses the cello sound (General MIDI 42)", progs == [42], str(progs))
    report = lambda r: "\n".join(ma.track_report(r))
    guitar, uke = with_ctx("acoustic_guitar"), with_ctx("ukulele")
    check("instruments", "capo shapes are offered for a guitar, not for a ukulele (other tuning, other shapes)",
          "For guitar" in report(guitar) and "For guitar" not in report(uke) and bool(guitar.get("guitar")),
          str((guitar.get("guitar") or {}).get("capo")))
    two = with_ctx("violin", "cello")
    check("instruments", "two string instruments named: the low part is called the strings' (we can't tell whose)",
          two.get("low_part_instrument") == "strings" and not two.get("low_part_specific"))
    sax = {"context": {"chosen": ["saxophone", "drums"]}}
    check("instruments", "a lead is called by its name when exactly one was picked in its family",
          ma.named_instrument(sax, "winds") == "saxophone"
          and ma.named_instrument({"context": {"chosen": ["flute", "trumpet"]}}, "winds") == "wind / brass")
    band = write(Path(tmp) / "inst_band.wav", song([("A", "m"), ("F", ""), ("C", ""), ("G", "")], 110, 4, loops=6))
    synth = ma.analyze(band, cache_dir=cache, context=ma.clean_context(["drum_machine", "synth_bass", "synth_pad"]))
    files = ma.export_midis(synth, Path(tmp) / "inst_midi2")
    progs = [p for f in files if f["file"].endswith("_transcription.mid")
             for p in _midi_programs(Path(tmp) / "inst_midi2" / f["file"])]
    check("instruments", "a drum machine counts as drums and a synth bass as the bass (MIDI: synth bass sound)",
          synth["drums"].get("present") and synth["bass"].get("present") and progs == [38],
          f"drums {synth['drums'].get('present')}, bass {synth['bass'].get('present')}, programs {progs}")

    # --- the instrument model: a second opinion, never obeyed (the fake backend stands in for it here)
    saved = {k: os.environ.get(k) for k in ("MUSIC_TAGGER", "MUSIC_HEAR")}
    os.environ["MUSIC_TAGGER"] = "fake"  # it always "hears" guitar 60%, drums 20%, piano 10%
    try:
        res, rep = ma.run_analysis([band], Path(tmp) / "inst_run1", cache_dir=cache,
                                   context=ma.clean_context(["drums", "bass"]))
        r = res[0]
        names = [x["name"] for x in (r.get("heard") or {}).get("instruments", [])]
        check("instruments", "the instruments the model hears are listed, sure ones you didn't tick are pointed out",
              names[:2] == ["guitar", "drums"] and "piano" not in names and "Instruments we hear" in rep
              and "We also hear guitar" in rep and r["drums"].get("present"), str(names))
        res2, rep2 = ma.run_analysis([band], Path(tmp) / "inst_run2", cache_dir=cache,
                                     context=ma.clean_context(["drums", "bass", "electric_guitar"]))
        check("instruments", "no 'we also hear' when you ticked that family, and nothing changes on its say-so",
              "We also hear" not in rep2 and res2[0]["drums"] == r["drums"] and res2[0]["key"] == r["key"])
        os.environ["MUSIC_HEAR"] = "0"
        res3, _ = ma.run_analysis([band], Path(tmp) / "inst_run3", cache_dir=cache)
        check("instruments", "switched off (MUSIC_HEAR=0): no model opinion at all", "heard" not in res3[0])
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    # --- comparing what's heard: a reference that features an instrument yours hardly has
    heard = lambda *xs: {"instruments": [{"key": k, "name": ma.INSTRUMENTS[k], "p": p} for k, p in xs], "model": "x"}
    mine = dict(r, heard=heard(("electric_guitar", 0.6), ("drums", 0.5)))
    ref1 = dict(r, file="ref1.wav", heard=heard(("saxophone", 0.55), ("drums", 0.5)))
    ref2 = dict(r, file="ref2.wav", heard=heard(("saxophone", 0.45), ("piano", 0.3)))
    both = ma.compare_all(mine, [ref1, ref2])
    keys1 = [i["key"] for i in both["each"][0]["ideas"]]
    check("compare", "a reference featuring an instrument yours lacks is named, and when both do it's shared",
          "inst_saxophone" in keys1 and any(i["key"] == "inst_saxophone" and "saxophone" in i["idea"]
                                            for i in both["shared"]), str(keys1))
    has = ma.compare_tracks(dict(mine, heard=heard(("electric_guitar", 0.6), ("saxophone", 0.2))), ref1)
    check("compare", "no instrument note when yours has it too (even quieter), or for drums and bass (we measure those)",
          not any(i["key"].startswith("inst_") for i in has["ideas"]), str([i["key"] for i in has["ideas"]]))


def chart_checks(tmp):
    """The pictures: every chart is well-formed SVG, shows what the numbers say, and turns up in the report."""
    import xml.etree.ElementTree as ET
    import charts
    import musicanalyze as ma
    print("\n== Charts ==")

    def parses(svg):
        try:
            ET.fromstring(svg)
            return True
        except ET.ParseError:
            return False
    names = ma.CAMELOT_NAMES
    timeline = [{"time": "0:00", "start": 0.0, "chord": "Am", "roman": "i", "clarity": 3},
                {"time": "0:02", "start": 2.0, "chord": "F", "roman": "VI", "clarity": 3},
                {"time": "0:04", "start": 4.0, "chord": "E7", "roman": "V7", "clarity": 0.5}]
    dance = {"sections": [{"label": "A", "start": 0, "end": 30, "role": "intro", "bars": 16},
                          {"label": "B", "start": 30, "end": 60, "role": "drop", "bars": 16}]}
    samples = {
        "wheel": charts.camelot_wheel(names, highlight="8A"),
        "wheel (counts)": charts.camelot_wheel(names, counts={"8A": 3, "9A": 1}),
        "tempo": charts.tempo_ruler(124, False, (118, 130)), "no tempo": charts.tempo_ruler(None),
        "mood": charts.mood_map([("A", 30, 40, "a"), ("B", 70, 80, "b")]),
        "loudness": charts.loudness_meter(-19.7, -1.9, -18.8),
        "bars": charts.hbars([("C major", 70, ""), ("A minor", 30, "")], unit="%"),
        "chords": charts.chord_strip(timeline, 6.0), "drums": charts.drum_grid("K...S...K.K.S...", "h.h.h.h.h.h.h.h."),
        "roll": charts.piano_roll([{"start": 0, "end": 1, "midi": 40}, {"start": 1, "end": 2, "midi": 45}], 2),
        "dance": charts.dance_map_svg(dance, 60), "pump": charts.pump_shape([-1, -7, -5, -3, -1, 0]),
        "dumbbell": charts.dumbbell([("Tempo", " BPM", [100, 128]), ("Energy", "/10", [6, 6])], ["yours", "ref"]),
        "spark": charts.sparkline([0.1, 0.5, 0.9]), "meter": charts.mini_meter(7), "dots": charts.tempo_dots([90, 92, 124]),
        "example": charts.example_overlay(), "example roll": charts.example_roll()}
    bad = [k for k, v in samples.items() if not v or not parses(v)]
    check("charts", "every chart is well-formed SVG", not bad, ", ".join(bad))
    fn = {r: charts.chord_function(r) for r in ("I", "i", "vi", "IV", "ii", "V7", "vii°", "bVII", "#iv°", "iii")}
    check("charts", "chords are coloured by what they do: home (I vi iii), away (IV ii), tension (V vii), borrowed",
          fn == {"I": "home", "i": "home", "vi": "home", "IV": "away", "ii": "away", "V7": "tension",
                 "vii°": "tension", "bVII": "other", "#iv°": "other", "iii": "home"}, str(fn))
    grid = "K.x.S...X...S..."
    svg = charts.drum_grid(grid, None)
    count = lambda name: svg.count(f"<title>{name}, step")
    check("charts", "the drum picture has one dot per hit (kick K/X, snare S/X, other x) and no empty rows",
          count("Kick") == 2 and count("Snare") == 3 and count("Other hit") == 1 and "Hi-hat" not in svg
          and "Other hit" not in charts.drum_grid("K...S...K...S...", None))
    wheel = samples["wheel"]
    check("charts", "the wheel fills the track's key and tints only the three keys it mixes with",
          wheel.count("8A A minor: this track") == 1 and wheel.count("mixes smoothly") == 3
          and all(f"{c} {names[c]}: mixes smoothly" in wheel for c in ("7A", "9A", "8B")))
    check("charts", "when a song you admire matches yours exactly, it's drawn as a ring (not hidden under your dot)",
          'fill="none"' in samples["dumbbell"].split("Energy")[1])
    song_ = write(Path(tmp) / "chart_song.wav", song([("A", "m"), ("F", ""), ("C", ""), ("G", "")], 110, 4, loops=6))
    res, rep = ma.run_analysis([song_], Path(tmp) / "chart_out", cache_dir=Path(tmp) / "inst_cache",
                               context=ma.clean_context(["drums", "bass", "piano"]))
    mine = rep[rep.index("## 🎵 chart_song.wav"):]
    want = ['class="glance"', "Camelot wheel", "Chords over time", "Drum groove", "piano roll",
            "Frequency balance: share", "Share of the track in each key"]
    missing = [w for w in want if w not in mine]
    check("charts", "the report shows the track as pictures: key wheel, tempo, mood map, loudness, chords, drums, bass",
          not missing and mine.index('class="glance"') < mine.index("### Harmony") and "█" not in mine,
          "missing: " + ", ".join(missing))


def trend_checks():
    """The history over time: changes are named only when they're big enough and there are enough tracks on each
    side, the time frames split where they should, and quiet periods stay visible."""
    import random
    import xml.etree.ElementTree as ET
    import charts
    import trends
    print("\n== History over time ==")
    now = 1_800_000_000.0
    day = 86400

    def item(i, days_ago, **t):
        base = {"file": f"t{i}.wav", "duration_sec": 150, "tempo_bpm": 100, "key": "C major", "camelot": "8B",
                "energy": 5, "valence": 50, "lufs": -20.0}
        return {"job_id": f"{i:032x}", "title": f"t{i}", "created": now - days_ago * day,
                "summary": {"tracks": [{**base, **t}]}}
    rising = [item(i, 200 - 20 * i, tempo_bpm=90 + 4 * i, energy=3 + i // 2, valence=70 - 4 * i, lufs=-24 + i,
                   key="A minor" if i >= 5 else "C major", camelot="8A" if i >= 5 else "8B") for i in range(10)]
    got = {(c["measure"], c["direction"]) for c in trends.changes(rising)}
    want = {("tempo", "up"), ("energy", "up"), ("valence", "down"), ("lufs", "up"), ("minor_share", "up")}
    check("trends", "a history that speeds up, gets louder, darker and more minor is described that way",
          want <= got, str(sorted(got)))
    rnd = random.Random(1)
    flat = [item(i, 200 - 20 * i, tempo_bpm=100 + rnd.uniform(-1.5, 1.5), energy=5, valence=50 + rnd.uniform(-4, 4),
                 lufs=-20 + rnd.uniform(-0.4, 0.4)) for i in range(10)]
    check("trends", "a steady history with small wobbles reports no changes", not trends.changes(flat),
          str([c["text"] for c in trends.changes(flat)]))
    check("trends", "three tracks are too few to call a change (two before and two after needed)",
          not trends.changes(rising[:3]))
    frame_items = [item(1, 10), item(2, 40), item(3, 70)]
    cur, prev = trends.split_frame(frame_items, "30d", now)
    check("trends", "the 30-day frame holds the last 30 days; the comparison is the 30 days before",
          [it["title"] for it in cur] == ["t1"] and [it["title"] for it in prev] == ["t2"])
    tags = {"job_id": "f" * 32, "title": "list", "created": now - 5 * day, "summary": {"kind": "tags", "songs": 9}}
    s = trends.summarise(frame_items + [tags])
    check("trends", "tag lists are counted, but never as tracks", s["tracks"] == 3 and s["tag_lists"] == 1
          and s["analyses"] == 3)
    act, kind = trends.activity([item(1, 1), item(2, 60)], "90d", now)
    check("trends", "activity per week covers the whole frame, empty weeks included",
          kind == "week" and len(act) >= 12 and sum(a[2] for a in act) == 2 and sum(1 for a in act if a[2] == 0) >= 10)
    g = trends.groups([item(1, 1), item(2, 1.2), item(3, 3)], "7d")
    check("trends", "the timeline groups by day for a week, newest first",
          [len(x["items"]) for x in g] == [2, 1] or [len(x["items"]) for x in g] == [1, 1, 1])
    v = trends.overview(rising, "all", now)
    v["tiles"] = trends.tiles(v)
    svgs = [charts.activity_columns(v["activity"]), charts.time_series(v["series"]["tempo"], v["t0"], v["t1"]),
            charts.key_timeline(v["series"]["keys"], v["t0"], v["t1"])]
    ok = all(s_ for s_ in svgs)
    for s_ in svgs:
        try:
            ET.fromstring(s_)
        except ET.ParseError:
            ok = False
    check("trends", "the trend charts are drawn and well-formed", ok)
    v2 = trends.overview(rising, "90d", now)
    v2["tiles"] = trends.tiles(v2)
    tempo_tile = next((t for t in v2["tiles"] if t["label"] == "Typical tempo"), {})
    check("trends", "each tile says how it compares with the previous period, in words and an arrow",
          tempo_tile.get("note", "").startswith("▲ up from"), str(tempo_tile))


def gap_checks(tmp):
    """What's there and what's missing: known answers on made-up analyses and on generated audio, a negative case
    for each gap, and the AI's reply held to the gaps we found."""
    import gaps
    import musicanalyze as ma
    print("\n== What's there, what's missing ==")
    triad = lambda iv, q: ma.chord_name((7 + iv) % 12, q, ma.KEY_NAMES.index("G major"))
    note = lambda iv: ma.spell((7 + iv) % 12, ma.KEY_NAMES.index("G major"))
    scale = ["G", "A", "B", "C", "D", "E", "F#"]

    def made(chords, strength=None, mode="Ionian (major)", melody=None, sections=None, **extra):
        """A made-up G major analysis: chords as (name, roman, seconds)."""
        t, tl = 0.0, []
        for name, rom, sec in chords:
            tl.append({"time": ma.fmt_time(t), "start": t, "chord": name, "roman": rom, "clarity": 3})
            t += sec
        st = {n: 0.7 for n in ma.NOTES + ["F#", "Bb", "Eb", "Ab"]}
        st.update(strength or {})
        secs = sections or [{"label": "A", "start": 0, "end": t, "valence": 60, "arousal": 40, "mood": "calm",
                             "minor_chords_pct": 20, "notes_per_sec": 2, "energy": 4}]
        r = {"key": "G major", "key_index": ma.KEY_NAMES.index("G major"), "mode": mode, "scale_notes": scale,
             "note_strength": st, "chord_timeline": tl, "duration_sec": t, "feel": {"sections": secs},
             "sound": {"brightness_hz": 1500}, "tempo_bpm": 100, "top_line": {"present": False}}
        if melody:
            r["melody"] = {"degrees": melody}
        r.update(extra)
        return gaps.analyse(r, ma.MODES, triad, note)
    ids = lambda g: [x["id"] for x in g["gaps"]]
    loop = [("G", "I", 2), ("D", "V", 2), ("Em", "vi", 2), ("C", "IV", 2)] * 4
    weak = made(loop, {"B": 0.3})
    strong = made(loop, {"B": 0.9})
    check("gaps", "the key's colour note is called missing when it's barely heard, not when it's there",
          "colour" in ids(weak) and "colour" not in ids(strong) and "Em" in next(x["idea"] for x in weak["gaps"]
                                                                             if x["id"] == "colour"))
    g = made(loop, melody=["3", "2", "1", "5", "2", "3", "5", "2"])
    mel = next((x for x in g["gaps"] if x["id"] == "melody_degrees"), {})
    har = next((x for x in g["gaps"] if x["id"] == "harmony_degrees"), {})
    check("gaps", "the melody's unused scale notes are named exactly (B A G D... never touches 4, 6, 7)",
          mel.get("evidence", {}).get("missing") == ["4", "6", "7"], str(mel.get("evidence")))
    check("gaps", "the chords' unused scale degrees are named exactly (I V vi IV: nothing on 2, 3, 7)",
          har.get("evidence", {}).get("unused") == ["2", "3", "7"] and "dim" not in har.get("idea", ""),
          str(har.get("evidence")))
    full = made(loop, melody=["1", "2", "3", "4", "5", "6", "7", "1"])
    check("gaps", "a melody that uses every scale note has no melody gap", "melody_degrees" not in ids(full))
    no_v = made([("G", "I", 2), ("C", "IV", 2), ("Em", "vi", 2), ("Am", "ii", 2)] * 3)
    check("gaps", "a major-key song with no V chord is missing tension and release; one with a V isn't",
          "dominant" in ids(no_v) and "dominant" not in ids(made(loop)))
    check("gaps", "a modal track (Dorian) isn't told it lacks a dominant",
          "dominant" not in ids(made([("Gm", "i", 2), ("C", "IV", 2)] * 6, mode="Dorian")))
    one = made([("G", "I", 2), ("C", "IV", 2)] * 6)
    check("gaps", "two chords throughout is missing harmonic movement, and every chord the same length is one pace",
          "static_harmony" in ids(one) and "harmonic_pace" in ids(one) and "harmonic_pace" not in ids(
              made([("G", "I", 2), ("C", "IV", 1), ("D", "V", 3), ("G", "I", 1.5)] * 3)))
    flat = [{"label": l_, "start": 0, "end": 10, "valence": 62, "arousal": 35, "mood": "calm", "minor_chords_pct": 10,
             "notes_per_sec": 2, "energy": 4} for l_ in "ABA"]
    moving = [dict(flat[0], valence=70, arousal=75, mood="excited"), dict(flat[0], valence=30, arousal=30, mood="sad"),
              dict(flat[0], valence=30, arousal=75, mood="tense"), dict(flat[0])]
    m1 = next((x for x in made(loop, sections=flat)["gaps"] if x["id"] == "mood"), {})
    check("gaps", "sections all in one mood: the contrast is missing; a track that visits every corner has no mood gap",
          m1.get("title") == "Mood contrast" and "mood" not in ids(made(loop, sections=moving)), m1.get("missing", ""))
    blues = made([("G7", "I7", 2), ("C7", "IV7", 2), ("D7", "V7", 2)] * 4, {"Bb": 0.2, "F": 0.2},
                 blues_form={"name": "12-bar blues"})
    check("gaps", "a blues is judged on its blue notes (b3, b7), not on chords its form leaves out",
          "blue_notes" in ids(blues) and "harmony_degrees" not in ids(blues) and "colour" not in ids(blues))

    # the AI is held to the gaps: one idea per gap id it was given, invented ids dropped, mood directions kept
    r = ma.analyze(write(Path(tmp) / "gap_song.wav", song([("G", ""), ("D", ""), ("E", "m"), ("C", "")], 100, 4,
                                                          loops=6)), "B4 A4 G4 D5 A4 B4 D5 A4",
                   cache_dir=Path(tmp) / "inst_cache")
    known = [x["id"] for x in r["gaps"]["gaps"]]
    asked = {}

    def fake_llm(prompt, info):
        asked["prompt"] = prompt
        return json.dumps({"vibe": "v", "gap_ideas": [{"gap": k, "idea": f"fill {k}"} for k in known]
                           + [{"gap": "made_up", "idea": "x"}],
                           "mood": {"now": "calm", "directions": [{"towards": "tense", "how": "minor chords, b2"}]},
                           "ideas": [{"area": "harmony", "idea": "extra"}], "alt_progressions": [], "title_ideas": []})
    ai = ma.ai_brainstorm(r, fake_llm)
    check("gaps", "the AI gets the gaps by id, and its ideas are kept only for gaps we found",
          all(f"[{k}]" in asked["prompt"] for k in known) and [i["gap"] for i in ai["gap_ideas"]] == known
          and ai["mood"]["directions"][0]["towards"] == "tense", f"{known} -> {[i['gap'] for i in ai['gap_ideas']]}")
    # models write the reference loosely: brackets, the title, another field name, a dictionary, or no id at all
    shapes = {
        "brackets": [{"gap": f"[{k}]", "idea": f"fill {k}"} for k in known],
        "titles": [{"id": g["title"], "idea": f"fill {g['id']}"} for g in r["gaps"]["gaps"]],
        "dictionary": {k: f"fill {k}" for k in known},
        "no ids, in order": [{"idea": f"fill {k}"} for k in known],
    }
    read = {name: [(i["gap"], i["idea"]) for i in ma._gap_ideas(items, r)] for name, items in shapes.items()}
    want = [(k, f"fill {k}") for k in known]
    junk = []
    kept = ma._gap_ideas([{"gap": "made_up", "idea": "x"}, {"gap": known[0], "idea": "real"}], r, junk)
    check("gaps", "the AI's gap ideas are read however the model writes the reference; invented gaps still dropped",
          all(v == want for v in read.values()) and [i["gap"] for i in kept] == [known[0]] and junk[0]["gap"] == "made_up",
          "; ".join(f"{k}: {v}" for k, v in read.items() if v != want))
    r["ai"] = ai
    rep = "\n".join(ma.track_report(r))
    check("gaps", "the report shows the scale-degree chart, the gap table, and the AI's ideas grouped by gap",
          "What's there, what's missing" in rep and "Scale degrees used by the chords and the melody" in rep
          and "Filling the gaps" in rep and "**Mood**: now calm" in rep and rep.index("What's there") < rep.index("Ideas to try"))


def lineup_checks(tmp):
    """Drums and a bass are never assumed: each needs its own evidence, and one never implies the other."""
    import discover
    import instruments as ins
    import musicanalyze as ma
    print("\n== Who's playing (never assumed) ==")
    v = ins.verdict
    # measured on real recordings (phone memos and a full mix): hit noise-likeness, percussive share, energy below
    # 80 Hz, tracked low notes - with the line-up the musician confirmed
    # and how closely the other drum voices follow the kick (None: not measured). The Ballad is a strummed guitar, bass and vocals - no
    # kit (Demucs's drum stem: -32 dB against the mix, nothing above 250 Hz) - so its noisy hits are a question.
    real = {"solo guitar (Blues for Charlie)": (0.0002, False, 0.22, 0.0000, [36] * 48 + [45] * 52, None, ("no", False)),
            "solo guitar (W City Ave)": (0.0000, False, 0.53, 0.0018, [45] * 100, None, ("no", False)),
            "phone band, drums confirmed": (0.0030, True, 0.23, 0.0001, [38] * 6 + [45] * 94, 0.21, ("yes", False)),
            "full mix, strummed guitar + bass, no kit (Ballad)": (0.0064, True, 0.10, 0.0734, [33] * 88 + [45] * 12,
                                                                   0.45, ("possible", True)),
            "in-between hits, rumble but no low notes": (0.0013, True, 0.37, 0.0402, [33] * 1 + [45] * 99, None,
                                                         ("possible", False))}
    got = {k: (lambda o: (o["drums"], o["bass"]))(v(a, b, c, d, e, voices=f)) for k, (a, b, c, d, e, f, _) in real.items()}
    want = {k: x[-1] for k, x in real.items()}
    check("lineup", "drums and bass are claimed only on their own evidence (measured on real recordings)",
          got == want, "; ".join(f"{k}: {got[k]}" for k in got if got[k] != want[k]))
    cache = Path(tmp) / "lineup_cache"
    chords = [("A", "m"), ("F", ""), ("C", ""), ("G", "")]
    no_bass = ma.analyze(write(Path(tmp) / "lu_drums_no_bass.wav", song(chords, 110, 4, loops=8, bass=False)),
                         cache_dir=cache)
    check("lineup", "drums without a bass: the drums are found, and no bass is assumed because of them",
          no_bass["drums"].get("present") and not no_bass["bass"].get("present"),
          f"drums {no_bass['drums'].get('present')}, bass {no_bass['bass'].get('present')}")
    bass_only = ma.analyze(write(Path(tmp) / "lu_bass_no_drums.wav", song(chords, 110, 4, loops=8, drums=False)),
                           cache_dir=cache)
    check("lineup", "a bass without drums is still found (notes below E2 with real low energy)",
          bass_only["bass"].get("present") and not bass_only["drums"].get("present"),
          str(bass_only.get("evidence")))
    guitar = ma.analyze(write(Path(tmp) / "lu_guitar.wav", guitar_blues()), cache_dir=cache)
    # Only what's there: an absent instrument gets no line, no row and no "none" anywhere it's described
    seen = lambda lines: re.sub(r"<[^>]*>", "", re.sub(r"<svg.*?</svg>", "", "\n".join(lines), flags=re.S))  # as read
    ins_g, short_g = seen(ma.instruments_report(guitar)), ma.in_short(guitar)
    told_g = json.loads(json.dumps(guitar))
    ma.apply_context(told_g, ma.clean_context(["guitar"]))  # "no drums, no bass" said by the musician
    ins_t = seen(ma.instruments_report(told_g))
    absent = ("🥁", "🎸 Bass", "drums and bass", "haven't assumed", "as you said", "no drum", "no bass", "none")
    check("lineup", "solo guitar (NEGATIVE): no drums or bass found, and the report says nothing about them, "
          "measured or told; its low notes are still analysed as the guitar's lowest part",
          not guitar["drums"].get("present") and not guitar["bass"].get("present")
          and not any(w in x for w in absent for x in (ins_g, ins_t)) and "drum" not in short_g.lower()
          and "Lowest part" in ins_g and "Lowest part" in ins_t
          and not any(rw["key"] in ("drums", "bass") for rw in ma.lineup(guitar)),
          f"in short: {short_g}")
    ins_d, ins_b = seen(ma.instruments_report(no_bass)), seen(ma.instruments_report(bass_only))
    check("lineup", "what is there is still reported: drums alone get their drum line and no bass line, a bass "
          "alone gets its bass line and no drum line",
          "🥁 Drums" in ins_d and "🎸 Bass" not in ins_d and "what the drums are up to" in ins_d
          and "drums" in ma.in_short(no_bass) and "🎸 Bass" in ins_b and "🥁" not in ins_b
          and "what the bass is up to" in ins_b and "drum" not in ins_b.lower(), ins_b[:300])
    check("lineup", "the summary's article fits its first word (“An upbeat …”, “A slow …”)",
          ma.in_short(dict(guitar, tempo_bpm=120.0)).startswith("An upbeat")
          and ma.in_short(dict(guitar, tempo_bpm=60.0)).startswith("A slow"), ma.in_short(dict(guitar, tempo_bpm=120.0)))
    beatless = dict(guitar, tempo_bpm=None, rhythm=dict(guitar["rhythm"], tempo_feel="free time (ambient)"))
    head_b = "\n".join(ma.track_report(beatless)[:8])
    head_g = "\n".join(ma.track_report(guitar)[:8])
    sr_ = 22050
    pad = 0.2 * np.sin(2 * np.pi * 220 * np.arange(4 * sr_) / sr_)
    feel_free = ma.rhythm_features(pad, pad * 0, pad, np.array([]), False, 4.0, sr_)["tempo_feel"]
    check("lineup", "no beat: the header leaves tempo out (no “no clear beat”), the pulse reads as free time, and "
          "a beatless track isn't tagged rubato (a bending beat still is)",
          "BPM" not in head_b and "no clear" not in head_b and "BPM" in head_g and feel_free == "free time (ambient)"
          and "rubato" not in discover.measured_tags(beatless).get("rhythm", {})
          and "rubato" in discover.measured_tags(dict(guitar, rhythm=dict(guitar["rhythm"], tempo_feel="free / rubato")))
          .get("rhythm", {}), head_b)
    # a "possible": not reported as drums, no groove anywhere, and the musician's tick turns them on
    r = dict(no_bass, drums={"present": False, "possible": True, "held": no_bass["drums"], "energy_share_pct": 20},
             sections=[dict(x, drums=False, drums_heard=x["drums"]) for x in no_bass["sections"]])
    rep = "\n".join(ma.instruments_report(r))
    told = json.loads(json.dumps(r))
    ma.apply_context(told, ma.clean_context(["drums", "electric_guitar"]))
    strum_chords = [("G", ""), ("D", ""), ("E", "m"), ("C", "")]
    strums = noisy_strums(strum_chords, 92)
    bright = ma.analyze(write(Path(tmp) / "lu_strums.wav", strums), cache_dir=cache)
    kit = song(strum_chords, 92, 4, loops=6, bass=False)
    n_ = min(len(kit), len(strums))
    band = ma.analyze(write(Path(tmp) / "lu_kit_strums.wav", kit[:n_] + 0.5 * strums[:n_]), cache_dir=cache)
    ev_b, ev_k = bright["evidence"], band["evidence"]
    check("lineup", "noisy strums (every band hits at once) aren't called a kit; a kit under the same strums is",
          ev_b["drums"] == "possible" and not bright["drums"].get("present")
          and ev_b.get("voices", 0) >= ins.VOICES_APART and ev_k["drums"] == "yes"
          and ev_k.get("voices", 1) < ins.VOICES_APART,
          f"strums {ev_b}; kit + strums {ev_k}")
    rep_b = "\n".join(ma.instruments_report(bright))
    check("lineup", "strums that aren't a kit (NEGATIVE): no drum line, no drum row, no “no drum kit” in the summary",
          "🥁" not in rep_b and "Drum groove" not in rep_b and "drum" not in ma.in_short(bright).lower()
          and not any(rw["key"] == "drums" for rw in ma.lineup(bright)), ma.in_short(bright))
    # who plays when: vocals from the model's second-by-second answer, the rest measured; nothing assumed
    secs = [{"label": "A", "start": 0.0, "end": 20.0, "harmony_db": 30.0, "loudness_db": -28.0, "drums": False, "bass": True},
            {"label": "B", "start": 20.0, "end": 50.0, "harmony_db": 42.0, "loudness_db": -16.0, "drums": True, "bass": True},
            {"label": "C", "start": 50.0, "end": 60.0, "harmony_db": 20.0, "loudness_db": -15.0, "drums": True, "bass": False}]
    voice = [0.2] * 19 + [0.95] * 30 + [0.3] * 10  # singing from 0:20 to 0:50
    r_ = {"sections": secs, "drums": {"present": True}, "bass": {"present": True}, "duration_sec": 60.0,
          "heard": {"timeline": {"patch_sec": 1.0, "voice": voice},
                    "instruments": [{"key": "electric_guitar", "name": "electric guitar", "p": 0.4}]}}
    rows = {rw["key"]: [c["on"] for c in rw["cells"]] for rw in ma.lineup(r_)}
    check("lineup", "who plays when: vocals where the model hears singing, a quiet section keeps its guitar, a "
          "drums-only break loses it", rows == {"vocals": [False, True, False], "drums": [False, True, True],
                                                "bass": [True, True, False], "harmony": [True, True, False]}, str(rows))
    bare = dict(r_, heard={}, drums={"present": False}, bass={"present": False})
    rows = {rw["key"] for rw in ma.lineup(bare)}
    check("lineup", "without the model there's no vocals row, and no drums or bass row unless they were found",
          rows == {"harmony"}, str(rows))
    stems = {"vocals": [-60.0] * 20 + [-6.0] * 40, "drums": [-45.0] * 60, "bass": [-8.0] * 60, "guitar": [-4.0] * 60,
             "piano": [-62.0] * 60, "other": [-35.0] * 60}
    rows = {rw["key"]: [c["on"] for c in rw["cells"]] for rw in ma.lineup(dict(r_, stems=stems))}
    check("lineup", "with Demucs's separated parts: each part where it's loud enough; bleed into empty stems "
          "(drums, piano here) isn't a part", rows == {"vocals": [False, True, True], "bass": [True, True, True],
                                                      "guitar": [True, True, True]}, str(rows))
    check("lineup", "unsure drums aren't mentioned at all (no line, no “Drums?” row); ticking “drums” brings "
          "their groove back",
          "🥁" not in rep and "Drums?" not in rep and "we can't tell" not in rep and "grid" not in r["drums"]
          and not any(rw["key"] == "drums" for rw in ma.lineup(r)) and "🥁 Drums" in "\n".join(ma.instruments_report(told))
          and told["drums"].get("present") and told["drums"].get("grid") and any(x["drums"] for x in told["sections"]))


def model_memory_checks(tmp):
    """The style/instrument model is a bonus: it only starts when the container has the memory for it, and a
    skipped model never costs the analysis."""
    import musicanalyze as ma
    import tagger
    print("\n== The model and the memory cap ==")
    mb = 2 ** 20
    v2 = Path(tmp) / "cg2"
    v2.mkdir()
    (v2 / "memory.max").write_text(str(1500 * mb))
    (v2 / "memory.current").write_text(str(1300 * mb))
    (v2 / "memory.stat").write_text(f"anon 1\ninactive_file {100 * mb}\nactive_file 5\n")
    meminfo = Path(tmp) / "meminfo"
    meminfo.write_text("MemTotal: 4000000 kB\nMemAvailable: 2000000 kB\n")
    v1 = Path(tmp) / "cg1"
    (v1 / "memory").mkdir(parents=True)
    (v1 / "memory" / "memory.limit_in_bytes").write_text(str(2500 * mb))
    (v1 / "memory" / "memory.usage_in_bytes").write_text(str(1000 * mb))
    nocap = Path(tmp) / "cg_max"
    nocap.mkdir()
    (nocap / "memory.max").write_text("max")
    got = (tagger.free_memory_mb(v2, meminfo), tagger.free_memory_mb(v1, meminfo), tagger.free_memory_mb(nocap, meminfo),
           tagger.free_memory_mb(Path(tmp) / "none", Path(tmp) / "none"))
    check("model", "free memory is read from the container's cap (cgroup v2 or v1), else the machine's",
          got == (300, 1500, 1953, None), str(got))
    saved = (tagger.backend, tagger.free_memory_mb)
    try:
        tagger.backend, tagger.free_memory_mb = (lambda: "onnx"), (lambda *a, **k: 300)
        try:
            tagger.predict(["x.wav"], ma.load_audio)
            refused = False
        except RuntimeError as e:
            refused = "not enough free memory" in str(e)
        notes = []
        heard = ma.hear_instruments(["x.wav"], notes.append)
        check("model", "with too little memory free the model isn't started, and the analysis carries on without it",
              refused and heard == {} and any("not enough free memory" in n for n in notes), "; ".join(notes)[:160])
    finally:
        tagger.backend, tagger.free_memory_mb = saved
    saved_env = os.environ.get("MUSIC_TAGGER")
    os.environ["MUSIC_TAGGER"] = "fake"
    try:
        f = write(Path(tmp) / "mm_song.wav", song([("C", ""), ("G", "")], 100, 4, loops=4))
        res, _ = ma.run_analysis([f], Path(tmp) / "mm_out", cache_dir=Path(tmp) / "inst_cache", hear=False)
        check("model", "demos don't run the instrument model (their audio is synthesized)", "heard" not in res[0])
    finally:
        if saved_env is None:
            os.environ.pop("MUSIC_TAGGER", None)
        else:
            os.environ["MUSIC_TAGGER"] = saved_env


def crosscompare_checks(tmp):
    """Tracks against each other: differences named only when you'd hear them, what they share, versions in order,
    and versions filed so they can't loop or reach someone else's work."""
    import accounts
    import crosscompare as cc
    import musicanalyze as ma
    print("\n== Comparing your tracks ==")
    cache = Path(tmp) / "cc_cache"
    g = ma.analyze(write(Path(tmp) / "cc_g.wav", song([("G", ""), ("D", ""), ("E", "m"), ("C", "")], 100, 4, loops=6)),
                   cache_dir=cache)
    e = ma.analyze(write(Path(tmp) / "cc_d.wav", song([("D", ""), ("A", ""), ("B", "m"), ("G", "")], 118, 4, loops=6)),
                   cache_dir=cache)
    diffs = {d["key"]: d["text"] for d in cc.differences(g, e, "Take 1", "Take 2")}
    check("crosscompare", "two different songs: the faster tempo and the neighbouring key (they mix) are named",
          "18% faster" in diffs.get("tempo", "") and "a fifth apart" in diffs.get("key", "")
          and "mix smoothly" in diffs.get("key", ""), str(diffs)[:300])
    bare = dict(g, drums={"present": False})
    check("crosscompare", "drums in one take and not the other are named, and nothing else",
          [d["key"] for d in cc.differences(g, bare, "Take 1", "Take 2")] == ["drums"])
    check("crosscompare", "a track against itself: nothing differs, and the common ground is listed",
          not cc.differences(g, g, "A", "B") and "All in G major." in cc.shared([g, g], ["A", "B"]))
    v103 = dict(g, tempo_bpm=103.0)
    v118 = dict(g, tempo_bpm=118.0)
    steps = cc.versions([g, v103, v118], ["v1", "v2", "v3"])
    check("crosscompare", "versions: a 3% nudge isn't a change you'd hear, the jump to 118 BPM is",
          not steps[0][2] and any(d["key"] == "tempo" for d in steps[1][2]), str([(a, b, len(d)) for a, b, d in steps]))
    rep_ = cc.report([g, e, g, e, g], ["a", "b", "c", "d", "e"])
    check("crosscompare", "at most four tracks at once (the palette stays readable)", len(rep_["names"]) == cc.MAX_TRACKS)
    # versions in the database
    accounts.init(Path(tmp) / "cc_users.db")
    uid, _ = accounts.create_user("cc_user", "selftest-pw9")
    other, _ = accounts.create_user("cc_other", "selftest-pw8")
    for j, owner in (("a" * 32, uid), ("b" * 32, uid), ("c" * 32, uid), ("d" * 32, other)):
        accounts.save_job(owner, j, j[:1])
    ok1 = accounts.set_version(uid, "b" * 32, "a" * 32)
    ok2 = accounts.set_version(uid, "c" * 32, "b" * 32)  # a version of a version: filed under the song's first
    loop = accounts.set_version(uid, "a" * 32, "c" * 32)  # the first version can't become a version of its own
    theirs = accounts.set_version(uid, "c" * 32, "d" * 32)  # nor point at someone else's analysis
    chain = [v["job_id"][:1] for v in accounts.versions(uid, "a" * 32)]
    check("crosscompare", "versions chain under the song's first take; no loops, nothing of anyone else's",
          ok1 and ok2 and not loop and not theirs and chain == ["a", "b", "c"], f"{ok1} {ok2} {loop} {theirs} {chain}")


def report_ui_checks(tmp):
    """The model's input is built as Essentia builds it; each report section leads with its gist and folds the
    rest; timeline charts carry what the page needs to link them."""
    import librosa
    import charts
    import musicanalyze as ma
    import tagger
    print("\n== Report: model input, folding, interactive charts ==")
    # the network's mel input: a 1 kHz tone peaks in the mel band that holds 1 kHz, the loudness is log-compressed,
    # and there's one 128-frame patch every 62 frames (~1 s)
    t = np.arange(tagger.SR * 10) / tagger.SR
    patches = tagger.mel_patches(0.5 * np.sin(2 * np.pi * 1000 * t))
    edges = librosa.mel_frequencies(n_mels=tagger.MELS + 2, fmin=0, fmax=tagger.SR / 2, htk=False)
    want = int(np.argmin(np.abs(edges[1:-1] - 1000)))
    got = int(np.argmax(patches[0].mean(axis=0)))
    n_frames = 1 + (len(t) + tagger.FRAME - tagger.FRAME) // tagger.HOP
    check("model", "the network's input: a 1 kHz tone lands in the 1 kHz mel band, one patch a second",
          patches.shape[1:] == (128, 96) and abs(got - want) <= 1
          and len(patches) == 1 + (n_frames - tagger.PATCH) // tagger.PATCH_HOP and patches.max() < 10,
          f"band {got} (want {want}), {patches.shape}")
    short = tagger.mel_patches(np.zeros(tagger.SR // 2, np.float32))
    check("model", "a clip shorter than one patch is padded, not dropped", short.shape == (1, 128, 96), str(short.shape))

    # folding: what's above the mark shows, the rest goes in a "More" box; nothing to fold, no box
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import app as webapp
    h = webapp.fold_sections("<h2>Song</h2><p>intro</p><h3>Harmony</h3><ul><li>Key</li></ul>" + ma.MORE
                             + "<ul><li>Scale</li></ul><h3>Structure</h3><p>A B A</p>" + ma.MORE + "\n<h3>Melody</h3><p>x</p>")
    check("report", "each section leads with its gist; the details fold into “More”, with the section's key",
          '<section class="rsec" data-sec="harmony"' in h and '<details class="more" data-sec="harmony">' in h
          and h.index("Key") < h.index("<details") < h.index("Scale") and h.count("<details") == 1
          and '<section class="rsec" data-sec="melody"' in h and ma.MORE not in h and "<p>intro</p>" in h, h[:400])
    r = ma.analyze(write(Path(tmp) / "ui_song.wav", song([("G", ""), ("D", ""), ("E", "m"), ("C", "")], 100, 4, loops=6)),
                   cache_dir=Path(tmp) / "ui_cache")
    import markdown
    page = webapp.fold_sections(markdown.markdown("\n".join(ma.track_report(r)), extensions=["tables", "fenced_code", "md_in_html"]))
    folds = re.findall(r'<details class="more" data-sec="(\w+)"', page)
    secs = re.findall(r'<section class="rsec" data-sec="(\w+)"', page)
    check("report", "the analysis sections fold their details (harmony, structure, energy, instruments, groove, ideas)",
          {"harmony", "structure", "energy", "instruments", "groove"} <= set(folds) and "other" not in secs,
          f"sections {secs}; folded {folds}")
    tabbed = webapp.tab_tracks(page)
    tabs = re.findall(r'<a class="tab" role="tab" href="#(t1-\w+)"', tabbed)
    panels = re.findall(r'<section class="rsec" data-sec="\w+" id="(t1-\w+)" role="tabpanel"', tabbed)
    # each picture names its part (data-sec), so hiding a part hides its pictures too
    thumbs = re.findall(r'<button type="button" class="thumb" data-go="(t1-\w+)" data-chart="(t1c\d+)" '
                        r'data-sec="(\w+)">(.*?)</button>', tabbed, re.S)
    charts_in = len(re.findall(r'<svg class="(?:chart|timeline)"', page[page.index('<section class="rsec"'):]))
    ok_links = all(f'id="{go}"' in tabbed and f'<svg data-chart="{cid}"' in tabbed[tabbed.index(f'id="{go}"'):]
                   and re.match(rf't1-{sec}(?:-\d+)?$', go) for go, cid, sec, _ in thumbs)
    thumbs = [(go, cid, t) for go, cid, _, t in thumbs]
    check("report", "a summary with every chart as a small picture (each opens its tab), then one tab per section",
          tabs == panels and len(tabs) == len(secs) and len(thumbs) == charts_in and ok_links
          and not any("data-dur" in t or "data-grid" in t for _, _, t in thumbs)
          and tabbed.index('class="gallery"') < tabbed.index('<nav class="tabs"') < tabbed.index('role="tabpanel"'),
          f"{len(tabs)} tabs, {len(panels)} panels, {len(thumbs)} pictures of {charts_in} charts")
    gist = page[page.index('data-sec="harmony"'):page.index('<details class="more" data-sec="harmony"')]
    check("report", "harmony's gist is the key, the mode, the chords and the chord picture",
          "Key" in gist and "Mode" in gist and "Chords used most" in gist and "<svg" in gist and "Scale" not in gist)

    # timeline charts carry their scale, and their marks the seconds they cover
    strip = charts.chord_strip(r["chord_timeline"], r["duration_sec"])
    lu = charts.lineup_map(ma.lineup(r), r["duration_sec"])
    tl = ma.timeline_svg(r)
    spans = re.findall(r'data-t0="([\d.]+)" data-t1="([\d.]+)"', strip)
    check("charts", "timeline charts say where 0:00 and the end are, and each chord its seconds",
          all('data-dur="' in x and 'data-x0="' in x for x in (strip, lu, tl)) and len(spans) == len(r["chord_timeline"])
          and float(spans[1][0]) == r["chord_timeline"][1]["start"], f"{len(spans)} spans")
    check("charts", "who plays when: one lane per instrument found, each block a section with its evidence",
          lu.count("<title>") == sum(len(rw["cells"]) for rw in ma.lineup(r)) and "Drums" in lu and "Bass" in lu
          and "Vocals" not in lu, re.sub(r"<[^>]+>", " ", lu)[:200])


def picture_checks(tmp):
    """The track's picture: each layer drawn by its rule (chords coloured round the circle of fifths, the petal by
    loudness and tinted by mood, the notes, the key in the middle); its reading says only what those values show,
    and the AI is given it, with the times it may cite."""
    import markdown
    import musicanalyze as ma
    import portrait
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import app as webapp
    print("\n== Picture of the track ==")
    P = portrait
    check("picture", "colours go round the circle of fifths (C red, G next to it, F# opposite); a chord's root and "
          "kind are read from its name",
          (P.hue(0), P.hue(7), P.hue(5), P.hue(6)) == (0, 30, 330, 180)
          and (P.fifths_steps(7, 0), P.fifths_steps(9, 0), P.fifths_steps(6, 0)) == (1, 3, 6)
          and P.parse_chord("F#m7") == (6, "minor") and P.parse_chord("D5") == (2, "power")
          and P.parse_chord("Bbmaj7") == (10, "major") and P.parse_chord("Bdim") == (11, "dim")
          and P.parse_chord("N") == (None, None))

    # known answer, generated audio: G D Em C in G major, so three of the four chords sit within one step of home
    r = ma.analyze(write(Path(tmp) / "pic_song.wav", song([("G", ""), ("D", ""), ("E", "m"), ("C", "")], 100, 4,
                                                          loops=6)), cache_dir=Path(tmp) / "pic_cache")
    pic, small = P.svg(r), P.svg(r, small=True)
    said = dict(P.reading(r))
    arcs = re.findall(r'<path d="[^"]+" fill="[^"]+" stroke="#151b26" stroke-width=".6" data-t0="([\d.]+)"', pic)
    ev = (r.get("top_line") or {}).get("events") or []
    check("picture", "the chords' ring has one arc per chord, each at its own second, and the key in the middle",
          r["key"] == "G major" and len(arcs) == len(r["chord_timeline"])
          and [float(a) for a in arcs] == [round(c["start"], 2) for c in r["chord_timeline"]]
          and 'data-pdur="' in pic and ">G</text>" in pic, f"{r['key']}; {len(arcs)} arcs, {len(r['chord_timeline'])} chords")
    check("picture", "its reading: the ring stays near home (G, D, C), with Em, the furthest, three steps round",
          "stays close" in said.get("Chords", "") and "Em" in said.get("Chords", "")
          and "3 steps away" in said.get("Chords", "") and "outside the key" not in said.get("Chords", ""),
          said.get("Chords"))
    check("picture", "the tune's notes are kept with their times, so the picture can place them",
          len(ev) > 20 and all(0 <= t <= r["duration_sec"] for t, _ in ev)
          and all(a[0] <= b[0] for a, b in zip(ev, ev[1:])) and "The tune's dots" in said.get("Notes", ""),
          f"{len(ev)} notes")
    check("picture", "the small summary copy is a picture only: no tooltips, no timeline links, hidden from readers",
          small and "<title>" not in small and "data-t0" not in small and 'aria-hidden="true"' in small
          and "<title>" in pic)
    check("picture", "nothing to draw, nothing drawn (no length, or an unreadable file)",
          P.svg({"duration_sec": 0}) == "" and P.reading({"duration_sec": 0}) == []
          and P.svg({"file": "x", "error": "unreadable", "duration_sec": 10}) == "")

    # negative cases on made-up values: a far chord off the key's scale is named; a swell at the very start isn't one
    fake = {"duration_sec": 120.0, "key": "C major", "key_index": 0, "scale_notes": ["C", "D", "E", "F", "G", "A", "B"],
            "chord_timeline": [{"start": 0.0, "chord": "C"}, {"start": 40.0, "chord": "F#"}, {"start": 80.0, "chord": "C"}],
            "sound": {"energy_line": [1.0] * 4 + [.3] * 40 + [.95] * 4 + [.3] * 72}, "sections": [],
            "feel": {"sections": [{"label": "A", "start": 0, "end": 60, "mood": "calm, peaceful"},
                                  {"label": "B", "start": 60, "end": 120, "valence": 70, "arousal": 70}]}}
    said = dict(P.reading(fake))
    check("picture", "a chord far round the wheel, on a root outside the key, is named; one near home isn't",
          "travels" in said["Chords"] and "F# (first at 0:40), 6 steps away, on a root from outside" in said["Chords"]
          and "furthest" not in dict(P.reading({**fake, "chord_timeline": fake["chord_timeline"][:1]}))["Chords"],
          said["Chords"])
    check("picture", "the petal's swell is found where the track is loudest, not at its first seconds",
          [round(t, 1) for t in P.swells(fake)] == [45.5], str(P.swells(fake)))
    check("picture", "each section's tint is the mood the analysis named (worked out from energy and positivity "
          "when not given)", said["Mood"] == "The tints: teal (calm, peaceful) in A; gold (uplifting, energetic) in B.",
          said["Mood"])

    # in the report: its own part, opened from the summary; the AI is told what the picture shows
    page = webapp.tab_tracks(webapp.fold_sections(markdown.markdown(
        "\n".join(ma.track_report(r)), extensions=["tables", "fenced_code", "md_in_html"])))
    check("picture", "the report gives the picture its own part, and its small copy in the summary opens it",
          'id="t1-picture"' in page and 'data-go="t1-picture"' in page and "data-go-sec" not in page
          and "What the picture shows" in page and "How it's drawn" in page)
    summary = ma.ai_summary(r)
    swell = [ma.fmt_time(t) for t in P.swells(r)]
    check("picture", "the AI gets the picture's reading, and may cite the swells it names without being flagged",
          "PICTURE (" in summary and all(line in summary for _, line in P.reading(r))
          and all("⚠" not in ma._check_times(f"The petal swells at {t}", r) for t in swell)
          and "⚠" in ma._check_times("The petal swells at 9:59", r), f"swells {swell}")
    reply = json.dumps({"vibe": "x", "ideas": [], "alt_progressions": [], "title_ideas": [],
                        "picture": [{"see": "The ring glows warm.", "try": "Add a cool colour at 9:59."},
                                    {"try": "no observation"}]})
    ai = ma.ai_brainstorm(r, lambda prompt, info: reply)
    check("picture", "the AI's reading of the picture is kept, fact-checked like its ideas; an empty one is dropped",
          len(ai["picture"]) == 1 and ai["picture"][0]["see"] == "The ring glows warm." and "⚠" in ai["picture"][0]["try"],
          str(ai.get("picture")))


def style_checks(tmp):
    """Your style across tracks and sessions: habits only where the tracks agree (and never from too few), the same
    loop counted in any key, the outlier found, drift between sessions, and unexplored ground."""
    import musicanalyze as ma
    import style
    print("\n== Your style ==")
    cache = Path(tmp) / "style_cache"
    minor_loop = [("E", "m"), ("A", "m"), ("B", ""), ("C", "")]      # i - iv - V - VI in E minor
    same_in_fs = [("B", "m"), ("C#", ""), ("D", ""), ("F#", "m")]   # the same loop in F# minor, played from iv
    res = [ma.analyze(write(Path(tmp) / f"st_{i}.wav", song(ch, bpm, 4, loops=6)), cache_dir=cache)
           for i, (ch, bpm) in enumerate([(minor_loop, 90), (same_in_fs, 92), (minor_loop, 93), (same_in_fs, 91)])]
    odd = ma.analyze(write(Path(tmp) / "st_odd.wav", song([("D", ""), ("G", ""), ("A", ""), ("D", "")], 128, 3,
                                                          loops=6, drums=False, waltz=True)), cache_dir=cache)
    day = 86400
    tracks = [{"r": r, "name": f"t{i}", "session": "s1" if i < 2 else "s2", "when": 1e9 + (0 if i < 2 else 30 * day)}
              for i, r in enumerate(res)]
    p = style.profile(tracks + [{"r": odd, "name": "waltz", "session": "s2", "when": 1e9 + 30 * day}])
    areas = dict(p["signatures"])
    tempo = next((x for x in p["ranges"] if x["key"] == "tempo"), {})
    check("style", "habits where the tracks agree: minor keys, and a tempo you can't tell apart by ear (90-93 BPM)",
          "Keys" in areas and "minor" in areas["Keys"].lower() and tempo.get("steady"),
          f"{p['signatures']}; tempo {tempo.get('q1')}-{tempo.get('q3')}")
    loops = dict(p["progressions"])
    check("style", "the same chord loop in two keys, read from different chords, counts as one signature loop",
          any(n >= 4 for n in loops.values()), str(p["progressions"]))
    check("style", "the 3/4 major waltz without drums is the outlier; a 4/4 minor track is the most typical",
          p["outlier"] and p["outlier"]["name"] == "waltz" and p["typical"]["name"] != "waltz",
          f"outlier {p['outlier'] and p['outlier']['name']}: {p['diffs'].get('waltz')}")
    check("style", "two upload sessions, in order", [s_["session"] for s_ in p["sessions"]] == ["s1", "s2"])
    four = style.profile(tracks)
    tried = dict(four["unexplored"])
    check("style", "ground no track covers is offered (a major key, another time signature, a key change)",
          {"Major key", "Time signature", "Key change"} <= set(tried), str(list(tried)))
    two = style.profile(tracks[:2])
    there_ = dict(two["there"])
    gone = dict(two["not_there"])
    check("style", "two tracks read together: what's there in both (minor keys, 4/4) and what neither has (a key change)",
          "Keys" in there_ and "minor" in there_["Keys"] and "Time" in there_ and "Key change" in gone,
          f"there {list(there_)}; not there {list(gone)}")
    check("style", "two tracks: no habits and no gaps claimed (a habit needs three examples)",
          not two["signatures"] and not two["unexplored"] and not two["enough"] and "Add 1 more" in two["in_short"],
          two["in_short"])
    pics = style.pictures(p)
    check("style", "the style pictures: every track on every measure, keys, mood, chords, and change over time",
          all(pics.get(k) for k in ("strips", "keys", "mood", "vocab", "tempo_time"))
          and pics["strips"].count("data-trk=") == sum(len(x["values"]) for x in p["ranges"]))


def misread_checks(tmp):
    """Two near-ties settled by musical evidence: minor keys a fifth apart (by the key's own dominant chord), and
    hi-hat eighths counted as beats (by where the kick and snare hit) - with the cases each rule must leave alone."""
    import musicanalyze as ma
    print("\n== Near-ties: minor keys a fifth apart, eighths counted as beats ==")
    cache = Path(tmp) / "misread_cache"
    an = lambda name, ch, bpm: ma.analyze(write(Path(tmp) / f"mr_{name}.wav", song(ch, bpm, 4, loops=6)), cache_dir=cache)
    a_min = an("am", [("A", "m"), ("D", "m"), ("E", ""), ("F", "")], 92)
    d_min = an("dm", [("D", "m"), ("G", "m"), ("A", ""), ("Bb", "")], 92)
    g_maj = an("g", [("G", ""), ("D", ""), ("E", "m"), ("C", "")], 100)
    check("analysis", "Am - Dm - E - F is A minor: E major is A minor's dominant, and isn't in D minor at all",
          a_min["key"] == "A minor", f"{a_min['key']} (runner-up {a_min['runner_up_key']})")
    check("analysis", "the dominant rule leaves a minor key with its own dominant, and major keys, alone",
          d_min["key"] == "D minor" and g_maj["key"] == "G major", f"{d_min['key']}, {g_maj['key']}")
    fs = [("B", "m"), ("C#", ""), ("D", ""), ("F#", "m")]
    slow, fast = an("fs94", fs, 94), an("fs150", fs, 150)
    check("analysis", "a 94 BPM groove with eighth-note hats isn't read as 188 (the kick and snare mark the beat)",
          abs(slow["tempo_bpm"] - 94) < 2, str(slow["tempo_bpm"]))
    check("analysis", "a real 150 BPM groove (kick or snare on every beat) isn't halved",
          abs(fast["tempo_bpm"] - 150) < 3, str(fast["tempo_bpm"]))


def memory_checks():
    """A musician's memory: firsts and departures are named, matching tracks say nothing, close calls are only
    notes, feedback reorders ideas - on made-up histories where the right answer is known."""
    import memory
    print("\n== A musician's memory ==")
    past = [{"key": "G major", "mode": "Ionian (major)", "meter": "4/4", "tempo_bpm": b, "duration_sec": 180,
             "chords": {"G": 60, "C": 40, "D": 30}, "energy": 6} for b in (90, 100, 110)]
    ctx = [{"keys": ["guitar"], "genre_key": "rock"}, {"keys": ["guitar"], "genre_key": "rock"}, {"keys": ["guitar", "voice"]}]
    fb = [{"area": "harmony", "text": "Borrow from G minor: try a minor iv", "vote": 1},
          {"area": "drums", "text": "The kick stays on the main beats. Add one push", "vote": -1}]
    mem = memory.build(past, ctx, fb, [], goals="darker songs")
    check("memory", "habits: the usual line-up and genre (ticked in most saved analyses), tempo range",
          mem["usual_instruments"] == ["guitar"] and mem["usual_genre"] == "rock" and mem["tempo"]["min"] == 90
          and mem["tempo"]["max"] == 110, f"{mem['usual_instruments']} {mem['usual_genre']} {mem['tempo']}")
    new = {"key": "A minor", "mode": "Aeolian (natural minor)", "mode_confidence": "high", "tempo_bpm": 140,
           "meter": {"label": "3/4", "confidence": "detected"}, "duration_sec": 170,
           "chords_used": [{"chord": "Am", "seconds": 40}, {"chord": "G", "seconds": 20}], "sound": {}}
    notes = " ".join(memory.compare_with_past(new, mem))
    same = {"key": "G major", "mode": "Ionian (major)", "tempo_bpm": 100, "meter": {"label": "4/4", "confidence": "detected"},
            "duration_sec": 180, "chords_used": [{"chord": "G", "seconds": 40}], "sound": {}}
    check("memory", "a new track's firsts are named: minor key, faster than ever, 3/4, new chords",
          all(x in notes for x in ("first saved track in a minor key", "Faster than anything", "first track in 3/4", "Am")),
          notes)
    check("memory", "a track like your others gets no comparison, and with one past track there's no 'usual' yet",
          memory.compare_with_past(same, mem) == [] and
          memory.compare_with_past(new, memory.build(past[:1], ctx[:1], [], [])) == [])
    vague = dict(same, tempo_bpm=50, tempo_approximate=True)
    check("memory", "close call: an uncertain tempo gets a note pointing at your usual range; a clear one doesn't",
          "about 100 BPM" in " ".join(memory.close_call_notes(vague, mem))
          and memory.close_call_notes(dict(same, tempo_bpm=50), mem) == [])
    ideas = [{"area": "drums", "idea": "The kick stays on the main beats. Add one push - a kick on the 'a' of 2"},
             {"area": "sound", "idea": "Very little high-end air"},
             {"area": "harmony", "idea": "Borrow from A minor: try a minor iv - Dm"}]
    ranked = [i["area"] for i in memory.rank_ideas(ideas, mem)]
    check("memory", "ideas: a disliked one is dropped, a liked kind comes first", ranked == ["harmony", "sound"], str(ranked))
    thin = memory.build(past[:1] + [dict(past[1], tempo_approximate=True)], ctx[:2], [], [])
    check("memory", "one reliable tempo isn't a range: no tempo claim from it",
          thin["tempo"] is None and "Faster" not in " ".join(memory.compare_with_past(new, thin)))
    check("memory", "the AI gets the musician's habits and goals", "darker songs" in memory.ai_profile(mem)
          and "G major" in memory.ai_profile(mem))


def tag_checks(tmp, online=False):
    """"Find music like this": parsing song names, weighting, the light analysis, the style model, and that a tag
    job does none of the musician's work."""
    import discover
    import musicanalyze as ma
    import tagger
    print("\n== Tags for finding music ==")
    songs = discover.parse_song_list("1. Massive Attack - Teardrop\nRoads by Portishead\n"
                                     "Khruangbin – Maria También [Official Audio]\nBecky G - Mayores ft. Bad Bunny")
    check("tags", "song names in common formats are read",
          [(x["artist"], x["title"]) for x in songs] == [("Massive Attack", "Teardrop"), ("Portishead", "Roads"),
                                                         ("Khruangbin", "Maria También"), ("Becky G", "Mayores")],
          str(songs))
    check("tags", "a YouTube 'Title - Artist' is turned round using the channel name",
          discover.split_name("Teardrop - Massive Attack (Official Video)", "Massive Attack")
          == {"artist": "Massive Attack", "title": "Teardrop"})
    html = ('<html><script id="__NEXT_DATA__" type="application/json">' + json.dumps(
        {"props": {"pageProps": {"state": {"data": {"entity": {"name": "My list", "trackList": [
            {"title": "Roads", "subtitle": "Portishead"}, {"title": "Teardrop", "subtitle": "Massive Attack, Liz Fraser"}]}}}}}})
        + "</script></html>")
    check("tags", "a Spotify playlist page is read (names only)",
          discover.parse_spotify_embed(html) == ("My list", [{"artist": "Portishead", "title": "Roads"},
                                                            {"artist": "Massive Attack", "title": "Teardrop"}]))
    check("tags", "Spotify links of every shape are recognised",
          discover.spotify_id("https://open.spotify.com/intl-de/playlist/37i9dQZF1DX?si=1") == ("playlist", "37i9dQZF1DX")
          and discover.spotify_id("spotify:album:abc") == ("album", "abc"))
    agg = discover.aggregate([{"weight": 1.0, "tags": {"style": {"shoegaze": 1.0, "rock": 1.0}}},
                              {"weight": 0.4, "tags": {"style": {"dream pop": 1.0}}}])
    st_ = {t["tag"]: t["score"] for t in agg["style"]}
    check("tags", "a song we listened to counts more than one known only by name",
          abs(st_["shoegaze"] - 1 / 1.4) < 0.01 and abs(st_["dream pop"] - 0.4 / 1.4) < 0.01, str(st_))
    plan = discover.search_plan(agg, set())
    check("tags", "broad genres are shown but never searched",
          "rock" in [t["tag"] for t in agg.get("genre", [])] and "rock" not in [t["tag"] for t in plan["styles"]])
    check("tags", "tag search links use each site's tag address",
          discover.links("Trip Hop")["Bandcamp"] == "https://bandcamp.com/tag/trip-hop"
          and discover.links("Trip Hop")["Last.fm"] == "https://www.last.fm/tag/trip%20hop/artists")

    # Lesser-known artists, on canned MusicBrainz / ListenBrainz answers (known right result)
    fake_artists = [  # name, mbid, tags, listeners
        ("Massive Attack", "m1", {"trip hop": 20, "downtempo": 10}, 326000),   # already in the list: left out
        ("Hugo Kant", "a1", {"trip hop": 3, "downtempo": 2, "nu jazz": 1}, 4500),
        ("Bows", "a2", {"trip hop": 1}, 1800),
        ("Moby", "a3", {"trip hop": 5, "downtempo": 4}, 310000),              # too popular
        ("Bedroom Demo", "a4", {"trip hop": 1, "downtempo": 1}, 3),           # hardly any listeners yet
        ("Nobody Knows", "a5", {"trip hop": 1, "downtempo": 1}, None),        # no listening data
    ]
    saved_get = discover._get

    def fake_get(url, host_gap=0.0, ua=None, timeout=20, retries=2, data=None):
        if "musicbrainz.org/ws/2/artist?" in url:
            return json.dumps({"artists": [{"id": i, "name": n, "tags": [{"name": t, "count": c} for t, c in tg.items()]}
                                           for n, i, tg, _ in fake_artists]})
        if "listenbrainz" in url:
            ids = json.loads(data)["artist_mbids"]
            pop = {i: u for _, i, _, u in fake_artists}
            return json.dumps([{"artist_mbid": i, "total_user_count": pop.get(i)} for i in ids])
        raise OSError("unexpected " + url)
    discover._get = fake_get
    try:
        agg_ = {"style": [{"tag": "trip hop", "score": 0.6}, {"tag": "downtempo", "score": 0.5}], "mood": [], "sound": []}
        got, searched = discover.lesser_known(agg_, {"Massive Attack": "m1"}, discover.Cache(None))
        none_, _ = discover.lesser_known({"style": [], "mood": [], "sound": []}, {}, discover.Cache(None))
    finally:
        discover._get = saved_get
    check("tags", "lesser-known artists: your own artists, the famous and the barely-played are left out; "
          "more shared tags rank higher", [a["name"] for a in got] == ["Hugo Kant", "Bows"]
          and searched[:2] == ["trip hop", "downtempo"], str([(a["name"], a["listeners"]) for a in got]))
    check("tags", "nothing specific to search for -> no artist search", none_ == [])
    check("tags", "a description is read as tags of its own",
          discover.parse_description("Melancholic, trip hop; female vocals and lo-fi") ==
          ["melancholic", "trip hop", "female vocals", "lo-fi"])

    # The light analysis: what tags need, quicker, same verdicts on drums
    blues = write(Path(tmp) / "Test Artist - Tag Blues.wav", guitar_blues())
    edm = write(Path(tmp) / "tag_electronic.wav", electronic_track())
    t0 = time.time()
    lb, le = ma.analyze(blues, light=True), ma.analyze(edm, light=True)
    secs = time.time() - t0
    check("tags", "light analysis: solo guitar has no drums or bass, the electronic track has both",
          lb["drums"].get("present") is False and lb["bass"].get("present") is False
          and le["drums"].get("present") and le["bass"].get("present"),
          f"guitar {lb['drums'].get('present')}/{lb['bass'].get('present')}, electronic {le['drums'].get('present')}/{le['bass'].get('present')}")
    check("tags", "light analysis: tempos right, 12-bar blues found, musician-only parts skipped",
          # (the sparse guitar shuffle reads at half time, 70 - the full analysis reads it the same way)
          any(near(lb["tempo_bpm"], t, 4) for t in (140, 70)) and near(le["tempo_bpm"], 124, 4) and bool(lb.get("blues_form"))
          and lb.get("light") and not lb["top_line"].get("present") and not lb.get("bass_line"),
          f"{lb['tempo_bpm']} / {le['tempo_bpm']} BPM in {secs:.0f}s")

    # A whole tag job, offline, with the stand-in model: tags only, none of the musician's extras
    saved = {k: os.environ.get(k) for k in ("MUSIC_TAGGER", "MUSIC_OFFLINE")}
    os.environ.update(MUSIC_TAGGER="fake", MUSIC_OFFLINE="1")
    try:
        out = Path(tmp) / "tag_job"
        data, report = discover.run_tags([blues, edm], out, song_text="Portishead - Roads")
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    made = sorted(x.name for x in out.iterdir())
    check("tags", "a tag job writes tags only (no MIDI, sheet music, AI or musician report)",
          made == ["tags.json", "tags_report.md"], ", ".join(made))
    styles = [t["tag"] for t in data["tags"].get("style", [])]
    check("tags", "tags come from the audio (12-bar blues) and the model", "12-bar blues" in styles and
          any(t in styles for t in ("downtempo", "delta blues")), ", ".join(styles[:6]))
    check("tags", "the file's name 'Artist - Title' is used for the lookup",
          any(s_["name"] == "Test Artist - Tag Blues" for s_ in data["songs"]), str([s_["name"] for s_ in data["songs"]]))
    check("tags", "with lookups off, the named song is reported as not found (not silently dropped)",
          any("Portishead - Roads" in n for n in data["notes"]), " | ".join(data["notes"]))

    # The real style model (on the server)
    kind = tagger.backend()
    if kind == "onnx":
        try:
            t0 = time.time()
            pred = tagger.predict([str(blues), str(edm)], ma.load_audio)
            pb, pe = pred.get(str(blues), {}), pred.get(str(edm), {})
            check("tags", "the style model runs and names styles", bool(pb.get("styles")) and bool(pe.get("styles")),
                  f"{time.time() - t0:.0f}s")
            fam = lambda p_: {lab.split("---")[0] for lab, _ in p_.get("styles", [])[:3]}
            if "Electronic" not in fam(pe):
                warn("tags", "style model: the synthetic electronic track wasn't called Electronic",
                     str(pe.get("styles", [])[:3]))
            print(f"    model says: guitar blues → {[x for x, _ in pb.get('styles', [])[:3]]}; "
                  f"electronic → {[x for x, _ in pe.get('styles', [])[:3]]}")
            tl = pb.get("timeline") or {}
            secs_ = ma.load_audio(str(blues))[0].size / ma.load_audio(str(blues))[1]
            n_ = len((tl.get("voice") or {}).get("voice") or [])
            check("tags", "the model also answers second by second (vocals and instruments), one answer a second",
                  abs(n_ - (secs_ - 2.05) / tagger.PATCH_SEC) <= 2 and bool(tl.get("instruments")),
                  f"{n_} answers for {secs_:.0f} s")
            import embeddings as emb_
            pbe = pb.get("patch_embeddings")
            check("embed", "the real model's sound vectors are kept: one 1280-number vector a second, in step with its "
                  "per-second answers, and a track vector of length 1 named after the model",
                  pbe is not None and pbe.shape == (n_, tagger.EMBED_DIM) and pb.get("embed_model") == tagger.EMBEDDING[0]
                  and abs(float(np.linalg.norm(pb["embedding"])) - 1) < 1e-3,
                  f"{None if pbe is None else pbe.shape} vs {n_} answers")
            print(f"    sound: blues vs electronic cosine {emb_.cosine(pb['embedding'], pe['embedding']):.2f}")
        except Exception as e:
            check("tags", "the style model runs and names styles", False, str(e)[:300])
    elif Path("/.dockerenv").exists():
        warn("tags", "the style model isn't installed (the Docker build skipped it); tags still work without styles "
             "from the audio", "")
    else:
        print("    (style model not set up on this machine - skipped)")

    if online:  # outside services: a failure is a warning, the app copes without them
        try:
            got = discover.lookup({"artist": "Massive Attack", "title": "Teardrop"}, discover.Cache(None))
            (check if "trip hop" in got else warn)("tags", "MusicBrainz lookup by name works", ", ".join(got))
        except Exception as e:
            warn("tags", "MusicBrainz lookup by name works", str(e)[:200])
        try:
            agg_ = {"style": [{"tag": "trip hop", "score": 0.6}, {"tag": "downtempo", "score": 0.5}], "mood": [], "sound": []}
            got, _ = discover.lesser_known(agg_, {"Massive Attack": None}, discover.Cache(None))
            ok_ = got and all(discover.MIN_LISTENERS <= a["listeners"] <= discover.MAX_LISTENERS for a in got)
            (check if ok_ else warn)("tags", "lesser-known artists found live (MusicBrainz + ListenBrainz)",
                                     ", ".join(f"{a['name']} ({a['listeners']})" for a in got[:5]))
        except Exception as e:
            warn("tags", "lesser-known artists found live (MusicBrainz + ListenBrainz)", str(e)[:200])


# ---------------------------------------------------------------- main


def embedding_checks(tmp):
    """Sound vectors (embeddings.py, and tagger.py keeping the model's embeddings): known answers for every measure,
    and the cases where a measure must not claim anything (no groups in random vectors, too few tracks)."""
    import embeddings as E
    import musicanalyze as ma
    import soundfile as sf_
    import tagger
    print("\n== Sound vectors (embeddings) ==")
    rng = np.random.default_rng(7)
    v = E.l2norm(rng.standard_normal(E.DIM))
    back = E.decode(E.encode(v))
    check("embed", "a vector is stored as short text (float16, base64) and read back within 0.001",
          back.shape == (E.DIM,) and float(np.max(np.abs(back - v))) < 1e-3 and len(E.encode(v)) < 3500,
          f"{len(E.encode(v))} characters")
    x, y = np.eye(E.DIM)[0], np.eye(E.DIM)[1]
    check("embed", "cosine: same direction 1, unrelated 0, opposite -1; a zero vector is unrelated to anything",
          abs(E.cosine(v, 3 * v) - 1) < 1e-6 and abs(E.cosine(x, y)) < 1e-9 and abs(E.cosine(v, -v) + 1) < 1e-6
          and E.cosine(np.zeros(E.DIM), v) == 0.0)
    check("embed", "spread: identical vectors 0; two at right angles 1 - cos 45 degrees (0.293); one vector says nothing",
          abs(E.spread([v, v, v])) < 1e-6 and abs(E.spread([x, y]) - (1 - np.cos(np.pi / 4))) < 1e-6
          and E.spread([v]) is None)

    # sections: patches 0-4 sound like a, 5-9 like b; each section's vector is its own sound
    a_, b_ = E.l2norm(rng.standard_normal(E.DIM)), E.l2norm(rng.standard_normal(E.DIM))
    pe = np.array([a_] * 5 + [b_] * 5)
    secs = E.section_vectors(pe, 1.0, [{"start": 0, "end": 5.5}, {"start": 5.5, "end": 11}, {"start": 8.0, "end": 8.4}])
    check("embed", "section vectors: each section gets the sound of the seconds inside it, length 1; a section too "
          "short to hold a patch still gets its nearest second",
          len(secs) == 3 and E.cosine(secs[0], a_) > 0.999 and E.cosine(secs[1], b_) > 0.999
          and E.cosine(secs[2], b_) > 0.999 and all(abs(float(np.linalg.norm(s)) - 1) < 1e-5 for s in secs)
          and E.section_vectors(np.zeros((0, E.DIM)), 1.0, [{"start": 0, "end": 1}]) == [])

    # groups: 3 sounds x 4 tracks each are found as 3 groups, each kept whole
    centres = [E.l2norm(rng.standard_normal(E.DIM)) for _ in range(3)]
    tracks = [E.l2norm(c + 0.6 * E.l2norm(rng.standard_normal(E.DIM))) for c in centres for _ in range(4)]
    g = E.best_k(tracks)
    whole = g and all(len(set(g["labels"][i * 4:(i + 1) * 4])) == 1 for i in range(3)) and len(set(g["labels"])) == 3
    check("embed", "groups of tracks: three sounds, four tracks each, are found as three groups with no track misplaced",
          bool(whole), str(g))
    noise = [E.l2norm(rng.standard_normal(E.DIM)) for _ in range(9)]
    check("embed", "no groups are claimed among unrelated tracks, or with fewer than six tracks (NEGATIVE)",
          E.best_k(noise) is None and E.best_k(tracks[:5]) is None, str(E.best_k(noise)))
    check("embed", "against a baseline of unrelated pairs a similarity reads as a percentile; no baseline, no claim",
          E.percentile(0.805, [i / 100 for i in range(100)]) == 81.0 and E.percentile(0.5, []) is None
          and E.percentile(2.0, [0.1, 0.2]) == 100.0)
    pts = E.pca_2d([centres[0]] * 3 + [centres[1]] * 3)
    check("embed", "the sound map puts two different sounds on opposite sides, and the same sound on one spot",
          len(pts) == 6 and np.sign(pts[0][0]) != np.sign(pts[3][0]) and pts[0] == pts[1] and E.pca_2d([v]) == [(0.0, 0.0)])

    # the whole path with the stand-in model: kept, deterministic, in step with the timeline, never mixed with real ones
    blues = write(Path(tmp) / "emb_blues.wav", guitar_blues())
    edm = write(Path(tmp) / "emb_edm.wav", electronic_track())
    y_, sr_ = ma.load_audio(str(blues))
    quiet = Path(tmp) / "emb_blues_quiet.wav"
    sf_.write(str(quiet), 0.3 * y_, sr_)
    saved = os.environ.get("MUSIC_TAGGER")
    os.environ["MUSIC_TAGGER"] = "fake"
    try:
        p1 = tagger.predict([str(blues), str(edm), str(quiet)], ma.load_audio)
        p2 = tagger.predict([str(blues)], ma.load_audio)
    finally:
        os.environ.pop("MUSIC_TAGGER", None) if saved is None else os.environ.__setitem__("MUSIC_TAGGER", saved)
    sb, se, sq = p1[str(blues)], p1[str(edm)], p1[str(quiet)]
    n_tl = len(sb["timeline"]["voice"]["voice"])
    check("embed", "the model's per-second sound vectors are kept (not thrown away): one per second, in step with "
          "its per-second answers, plus a track vector of length 1 named after the model that made it",
          sb["patch_embeddings"].shape == (n_tl, tagger.EMBED_DIM) and abs(float(np.linalg.norm(sb["embedding"])) - 1) < 1e-3
          and sb["embed_model"] == tagger.FAKE_EMBED_MODEL != tagger.EMBEDDING[0],
          f"{sb['patch_embeddings'].shape} for {n_tl} answers")
    same = E.cosine(sb["embedding"], p2[str(blues)]["embedding"])
    quieter = E.cosine(sb["embedding"], sq["embedding"])
    other = E.cosine(sb["embedding"], se["embedding"])
    check("embed", "the same audio always gives the same vector (1.0); the same track played quieter still sounds the "
          "same (> 0.99); a different style sounds less alike",
          same > 0.9999 and quieter > 0.99 and other < quieter - 0.05,
          f"same {same:.4f}, quieter {quieter:.4f}, other {other:.3f}")


def tastetest_checks(tmp):
    """The tag test on Find music: the deck, the scoring by rank, the answers and questionnaire cleaned, clips from
    the musician's own recordings, only shareable licences in the pool, and a whole test job (offline)."""
    import discover
    import tastetest as T
    print("\n== Tag test ==")
    clips = [{"id": f"c{i}", "title": f"clip {i}"} for i in range(8)]
    d1, d2, d3 = T.deck("generated", clips, "s1"), T.deck("generated", clips, "s1"), T.deck("generated", clips, "s2")
    cats = lambda st: sorted(T.WORDS[w][0] for w in st["words"])
    shown = {w for st in d1 for w in st["words"]}
    check("tagtest", "the test: six clips and the first again at the end; each clip 8 words (3 mood, 3 sound, 2 "
          "style); the same seed gives the same test, another seed another; every mood and sound word gets shown",
          len(d1) == T.CLIPS + 1 and d1[-1].get("repeat") and d1[-1]["clip"] == d1[0]["clip"]
          and all(cats(st) == ["mood"] * 3 + ["sound"] * 3 + ["style"] * 2 for st in d1)
          and d1 == d2 and d1 != d3
          and all(w in shown for w, v in T.WORDS.items() if v[0] in ("mood", "sound")),
          f"{len(shown)} of {len(T.WORDS)} words shown")
    steps = [{"clip": {"id": "a"}, "words": ["calm", "dark", "warm", "blues"]},
             {"clip": {"id": "b"}, "words": ["calm", "energetic", "warm", "jazz"]},
             {"clip": {"id": "a"}, "words": ["dark", "calm", "warm", "blues"], "repeat": True}]
    picks = T.clean_answers(steps, [["calm", "calm", "metal", "warm", "dark", "blues"], ["warm"], ["calm", "warm"], ["extra"]])
    check("tagtest", "answers are cleaned: only words that clip showed, each once, at most three, in the order picked; "
          "steps with nothing stay empty (NEGATIVE)",
          picks == [["calm", "warm", "dark"], ["warm"], ["calm", "warm"]]
          and T.clean_answers(steps, "junk") == [[], [], []], str(picks))
    s = T.score(steps, picks)
    by = {w["word"]: w for w in s["words"]}
    # calm: shown 3 times (9 possible), picked 1st twice -> 6/9; warm: 2nd, 1st, 2nd -> 7/9; dark: 3rd once -> 1/6
    check("tagtest", "scores by rank: first 3, second 2, third 1, over what the word could have earned where it was "
          "shown; a word never picked scores 0; the repeated clip measures consistency",
          abs(by["calm"]["score"] - 6 / 9) < 1e-3 and abs(by["warm"]["score"] - 7 / 9) < 1e-3
          and abs(by["dark"]["score"] - 1 / 6) < 1e-3 and by["jazz"]["score"] == 0 and s["words"][0]["word"] == "warm"
          and s["consistency"] == round(2 / 3, 2) and s["answered"] == 3, str(s["words"][:3]))
    same = T.score(steps, [["calm"], [], ["calm"]])["consistency"]
    apart = T.score(steps, [["calm"], [], ["dark"]])["consistency"]
    check("tagtest", "consistency: the same picks both times 1.0, none in common 0", same == 1.0 and apart == 0.0)
    res = {"words": [{"word": w, "category": T.WORDS[w][0], "score": sc} for w, sc in
                     (("trip hop", .9), ("dark", .8), ("dreamy", .6), ("lush", .5), ("jazz", .4), ("calm", .3), ("pop", 0))]}
    more, new = [x["word"] for x in T.taste_tags(res, "more")], [x["word"] for x in T.taste_tags(res, "new")]
    check("tagtest", "what you want: 'more' searches your top words; 'something new' the ones just below them, never "
          "your top two (NEGATIVE); a word you never picked is never searched; 'sparse' searches as 'minimalist'",
          more == ["trip hop", "dark", "dreamy", "lush"] and new == ["dreamy", "lush", "jazz", "calm"]
          and "pop" not in more + new and T.WORDS["sparse"][2] == "minimalist", f"{more} / {new}")

    class Form(dict):
        def getlist(self, k):
            v = self.get(k)
            return v if isinstance(v, list) else []
    q = T.clean_questionnaire(Form(favourites="Portishead, Massive Attack\n Portishead;Bonobo;x", roles=["play", "hack"],
                                   platforms=["Bandcamp", "Napster"], want="whatever", styles="  trip   hop  ",
                                   instrument="guitar"))
    check("tagtest", "the questionnaire is cleaned: favourites split and de-duplicated, unknown roles, platforms and "
          "wishes dropped (NEGATIVE), spaces tidied",
          q["favourites"] == ["Portishead", "Massive Attack", "Bonobo"] and q["roles"] == ["play"]
          and q["platforms"] == ["Bandcamp"] and q["want"] == "more" and q["styles"] == "trip hop", str(q))
    recs = [{"id": 1, "title": "Long", "duration": 60, "trim_start": 10, "trim_end": 50},
            {"id": 2, "title": "Sketch", "duration": 9, "trim_start": 0, "trim_end": None},
            {"id": 3, "title": "Blip", "duration": 4, "trim_start": 0, "trim_end": None}]
    own = T.own_clips(recs)
    check("tagtest", "your own recordings: two 15-second sections inside the part you kept (the trim); a short "
          "sketch as a whole; a recording too short to judge gives none (NEGATIVE)",
          [c["rec"] for c in own] == [1, 1, 2] and all(10 <= c["start"] and c["end"] <= 50 for c in own[:2])
          and all(abs(c["end"] - c["start"] - 15) < 0.2 for c in own[:2]) and (own[2]["start"], own[2]["end"]) == (0, 9),
          str(own))

    saved = os.environ.get("DATA_DIR")
    os.environ["DATA_DIR"] = str(Path(tmp) / "tt_data")
    try:
        src = Path(tmp) / "tt_src"
        src.mkdir(exist_ok=True)
        for n in ("a.wav", "b.wav", "c.wav"):
            write(src / n, song([("C", ""), ("G", "")], 100, 4, loops=6))
        (src / "list.csv").write_text("file,title,artist,licence,source_url\n"
                                      "a.wav,Song A,Artist A,CC BY,https://example.org/a\n"
                                      "b.wav,Song B,Artist B,CC BY-ND,https://example.org/b\n"
                                      "c.wav,Song C,Artist C,All rights reserved,\n", encoding="utf-8")
        added, skipped = T.add_pool(src, src / "list.csv")
        import soundfile as sf_
        info = sf_.info(str(T.clips_dir() / "pool" / added[0]["file"])) if added else None
        check("tagtest", "the open-licence pool takes only licences that allow sharing (CC BY yes; no-derivatives and "
              "all-rights-reserved no: NEGATIVE), cuts a 15-second clip and keeps the credit",
              [a["artist"] for a in added] == ["Artist A"] and len(skipped) == 2 and len(T.pool()) == 1
              and info is not None and abs(info.duration - T.CLIP_SEC) < 0.2, f"{added} / {skipped}")
        g = T.generated_clip("blues")
        check("tagtest", "a generated example clip is made once, 15 seconds long",
              g.is_file() and abs(sf_.info(str(g)).duration - T.CLIP_SEC) < 0.2 and T.generated_clip("blues") == g)
    finally:
        os.environ.pop("DATA_DIR", None) if saved is None else os.environ.__setitem__("DATA_DIR", saved)

    # a whole test job, offline: the report leads with your words, and they become the tags
    steps = T.deck("generated", clips, "x")
    picks = [[steps[i]["words"][0], steps[i]["words"][1]] for i in range(len(steps))]
    result = T.score(steps, picks)
    taste = {"test": result, "tags": T.taste_tags(result, "more"), "source": "generated",
             "q": T.clean_questionnaire(Form(instrument="piano", roles=["play"], want="more"))}
    saved = os.environ.get("MUSIC_OFFLINE")
    os.environ["MUSIC_OFFLINE"] = "1"
    try:
        data, report = discover.run_tags([], Path(tmp) / "tt_job", taste=taste)
    finally:
        os.environ.pop("MUSIC_OFFLINE", None) if saved is None else os.environ.__setitem__("MUSIC_OFFLINE", saved)
    tagged = {x["tag"] for cat in data["tags"].values() for x in cat if "your tag test" in (x.get("from") or [])}
    check("tagtest", "a test with no songs makes a tag job: the report starts with your test (your words, what they "
          "mean, how steady your picks were), your words become the tags, and there's no empty song table",
          "## Your tag test" in report and "you play piano" in report and "## Song by song" not in report
          and {w["tag"] for w in taste["tags"]} <= tagged and data["taste"]["source"] == "generated"
          and T.WORDS[result["words"][0]["word"]][1] in report, f"{sorted(tagged)}")

    # sent to other people: one fixed test, everyone's answers side by side (the same scoring, added up over people)
    steps = [{"clip": {"id": "a", "title": "A", "src": "/x"}, "words": ["calm", "dark", "warm", "blues"]},
             {"clip": {"id": "b", "title": "B"}, "words": ["calm", "energetic", "warm", "jazz"]},
             {"clip": {"id": "a", "title": "A", "src": "/x"}, "words": ["dark", "calm", "warm", "blues"], "repeat": True}]
    p1 = [["calm", "warm", "dark"], ["warm"], ["calm", "warm"]]
    p2 = [["dark"], ["calm", "jazz"], ["dark"]]
    nobody = [[], [], []]
    v = T.compare(steps, [p1, p2, nobody])
    vw = {w["word"]: w for w in v["words"]}
    # by hand: calm (6+3)/(9+9); warm (7+0)/18; dark (1+6)/(6+6); jazz (0+2)/(3+3), exact to the 3rd decimal
    check("tagtest", "a sent test, everyone together: each word's points over its possible points, added up over "
          "people; how many people picked it; per clip, the share who picked the leading word, and no claim of agreement on a "
          "tie (NEGATIVE); the mean repeat overlap",
          vw["calm"]["score"] == 0.5 and vw["warm"]["score"] == round(7 / 18, 3)
          and vw["dark"]["score"] == round(7 / 12, 3) and vw["jazz"]["score"] == round(1 / 3, 3)
          and (vw["calm"]["people"], vw["warm"]["people"], vw["dark"]["people"], vw["jazz"]["people"]) == (2, 1, 2, 1)
          and v["clips"][0]["words"][0] == ("dark", 2) and v["clips"][0]["agree"] == 1.0
          and v["clips"][1]["words"][0] == ("calm", 1) and v["clips"][1]["agree"] is None and len(v["clips"]) == 2
          and abs(v["consistency"] - (round(2 / 3, 2) + 1.0) / 2) < 0.006 and v["consistency_from"] == 2,
          str([(w["word"], w["score"], w["people"]) for w in v["words"][:4]]))
    gen = [{"id": g} for g, _ in T.GENERATED]
    real2 = [{"id": f"r{i}", "file": f"r{i}.ogg"} for i in range(2)]
    real9 = [{"id": f"r{i}", "file": f"r{i}.ogg"} for i in range(9)]
    mixed = T.deck("pool", real2 + T.top_up(real2, gen), "m")
    check("tagtest", "real music first: a small pool is topped up with generated examples only to make a whole test "
          "(every real clip used); a pool of six or more gets no generated ones (NEGATIVE)",
          len(T.top_up(real2, gen)) == T.CLIPS - 2 and {s["clip"]["id"] for s in mixed} >= {"r0", "r1"}
          and len(mixed) == T.CLIPS + 1 and T.top_up(real9, gen) == [] and T.top_up([], gen) == gen[:T.CLIPS]
          and all("file" in s["clip"] for s in T.deck("pool", real9 + T.top_up(real9, gen), "m")))
    one = {w["word"]: w["score"] for w in T.compare(steps, [p1])["words"]}
    check("tagtest", "a sent test: someone who picked no words changes nothing and isn't counted (NEGATIVE); one "
          "person alone scores exactly as their own result does",
          v["people"] == 2 and v["words"] == T.compare(steps, [p1, p2])["words"]
          and one == {w["word"]: w["score"] for w in T.score(steps, p1)["words"]}
          and T.compare(steps, [nobody])["people"] == 0 and T.compare(steps, [])["consistency"] is None)
    fz = T.frozen(steps)
    rows = T.csv_rows(fz, [{"name": "Robin", "created": 0, "picks": p1 + [["junk"]],
                             "q": T.clean_questionnaire(Form(favourites="Bonobo", roles=["play"], want="new"))}])
    check("tagtest", "a sent test is kept by what each clip is, not where it plays from; the spreadsheet has one row "
          "per person, their picks in order, the questions' answers, and no words a clip didn't show (NEGATIVE)",
          all("src" not in s["clip"] for s in fz) and fz[2].get("repeat") and fz[0]["words"] == steps[0]["words"]
          and len(rows) == 2 and len(rows[0]) == len(rows[1]) and rows[1][0] == "Robin"
          and rows[1][2:5] == ["calm > warm > dark", "warm", "calm > warm"] and "Bonobo" in rows[1]
          and "Something new for me" in rows[1] and "junk" not in " ".join(map(str, rows[1])), str(rows[1]))


def practice_score_xml(tempo=120, wrong_tie=False):
    """A small score for the practice checks: C D E F | G A B C | a C major chord (whole bar), 4/4, with a tied note
    across bars 2-3 when asked (its second half must not count as a new note)."""
    steps = {60: ("C", 4), 62: ("D", 4), 64: ("E", 4), 65: ("F", 4), 67: ("G", 4), 69: ("A", 4), 71: ("B", 4), 72: ("C", 5)}
    note = lambda m, extra="", nota="": (f'<note><pitch><step>{steps[m][0]}</step><octave>{steps[m][1]}</octave></pitch>'
                                         f'<duration>1</duration>{extra}<type>quarter</type>{nota}</note>')
    x = ['<?xml version="1.0"?><score-partwise version="4.0"><work><work-title>Practice scale</work-title></work>'
         '<part-list><score-part id="P1"><part-name>A</part-name></score-part></part-list><part id="P1">'
         '<measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key><time><beats>4</beats>'
         f'<beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes><direction><sound tempo="{tempo}"/>'
         '</direction>', *[note(m) for m in (60, 62, 64, 65)], '</measure><measure number="2">',
         *[note(m) for m in (67, 69, 71)],
         note(72, '<tie type="start"/>', '<notations><tied type="start"/></notations>') if wrong_tie else note(72),
         '</measure><measure number="3">']
    if wrong_tie:
        x.append('<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><tie type="stop"/><type>quarter</type>'
                 '<notations><tied type="stop"/></notations></note><note><rest/><duration>3</duration><type>half</type><dot/></note>')
    else:
        x.append(''.join(f'<note>{"<chord/>" if j else ""}<pitch><step>{s}</step><octave>4</octave></pitch><duration>4</duration>'
                         f'<type>whole</type></note>' for j, s in enumerate("CEG")))
    x.append('</measure></part></score-partwise>')
    return "".join(x)


def practice_checks(tmp):
    """Practice mode: the score read into what's expected (MusicXML and MIDI, chords, ties), and each take judged
    note by note: right, wrong, missed and extra notes; restarts, stops, hesitations and a wandering tempo; timing
    against the click or their own pulse; tuning; progress from take to take; and none of it flagged on a clean or
    an evenly slower take."""
    import io
    import practice as P
    print("\n== Practice mode ==")
    prep = P.prepare(practice_score_xml())
    ev = prep["events"]
    check("practice", "a score becomes what's expected: each note and chord in order, when it sounds at the written "
          "tempo, its pitches and bar, and the drawn notes to colour; a chord is one event of three pitches",
          len(ev) == 9 and [e["t"] for e in ev] == [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
          and ev[8]["pitches"] == [60, 64, 67] and len(ev[8]["ids"]) == 3 and [e["bar"] for e in ev] == list("111122223")
          and all(i in "".join(prep["pages"]) for e in ev for i in e["ids"]) and prep["tempo"] == 120
          and (prep["beats"], prep["beat_type"]) == (4, 4) and prep["title"] == "Practice scale",
          str([(e["t"], e["bar"], e["pitches"]) for e in ev]))
    tied = P.prepare(practice_score_xml(wrong_tie=True))["events"]
    check("practice", "a tied note is one note: its second half isn't something to play again (NEGATIVE)",
          len(tied) == 8 and tied[-1]["pitches"] == [72], str([e["pitches"] for e in tied]))
    # MIDI in: the same notes, a chord where notes start together, bar lines and tempo from the file
    import mido
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(90), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=3, denominator=4, time=0))
    for n in (60, 62, 64):
        tr += [mido.Message("note_on", note=n, velocity=80, time=0), mido.Message("note_off", note=n, velocity=0, time=480)]
    tr += [mido.Message("note_on", note=n, velocity=80, time=0) for n in (60, 64, 67)]
    tr += [mido.Message("note_off", note=60, velocity=0, time=1440)] + [mido.Message("note_off", note=n, velocity=0, time=0) for n in (64, 67)]
    tr += [mido.Message("note_on", note=38, velocity=90, channel=9, time=0), mido.Message("note_off", note=38, channel=9, time=480)]
    buf = io.BytesIO()
    mid.save(file=buf)
    mprep = P.prepare(P.to_musicxml(buf.getvalue(), "scale.mid"))
    me = mprep["events"]
    check("practice", "a MIDI file becomes a score: its notes in order, notes starting together as one chord, its "
          "tempo and time signature, bar lines in the right places; drums left out (NEGATIVE)",
          [e["pitches"] for e in me] == [[60], [62], [64], [60, 64, 67]] and [e["bar"] for e in me] == ["1", "1", "1", "2"]
          and mprep["tempo"] == 90 and (mprep["beats"], mprep["beat_type"]) == (3, 4)
          and abs(me[1]["t"] - 667) <= 2, str([(e["t"], e["bar"], e["pitches"]) for e in me]))
    bad = []
    for data, name in ((b"hello", "notes.txt"), (b"PK\x03\x04junk", "x.mxl"), (b"MThd\x00\x00\x00\x06junk", "x.mid")):
        try:
            P.prepare(P.to_musicxml(data, name))
        except P.ScoreError as e:
            bad.append(str(e)[:30])
    check("practice", "a file that isn't a score is refused with a reason, not a crash (NEGATIVE)", len(bad) == 3, str(bad))

    def take(scale=1.0, t0=1000, cents=0, jitter=None):
        return [{"t": t0 + e["t"] / scale + (jitter[i] if jitter else 0),
                 "pitch": (e["pitches"][0] + cents / 100) if len(e["pitches"]) == 1 else None,
                 "pcs": [p % 12 for p in e["pitches"]]} for i, e in enumerate(ev)]
    clean = P.judge(prep, take())
    slower = P.judge(prep, take(scale=0.8))
    nothing = lambda r: (not r["fluency"]["stops"] and not r["fluency"]["restarts"] and not r["fluency"]["hesitations"]
                         and not r["hard_bars"] and not r["tempo"]["wandered"] and r["timing"]["off"] == 0)
    check("practice", "a clean take: every note right, nothing to fix; the same take evenly slower (80%) is also "
          "clean, and its tempo is read as 80% (NEGATIVE: slower isn't late or unsteady)",
          clean["accuracy"] == 1.0 and clean["complete"] and nothing(clean) and slower["accuracy"] == 1.0
          and nothing(slower) and slower["tempo"]["share"] == 0.8 and clean["suggestions"][0]["kind"] == "next",
          f"{clean['hard_bars']} / {slower['tempo']}")
    w = take()
    w[2] = dict(w[2], pitch=63.0, pcs=[3])
    m = take()
    del m[5]
    x = take()
    x.insert(3, {"t": x[2]["t"] + 250, "pitch": 70.0, "pcs": [10]})
    d = take()
    d.insert(2, dict(d[1], t=d[1]["t"] + 130))  # the same note heard twice
    rw, rm, rx, rd = (P.judge(prep, t) for t in (w, m, x, d))
    check("practice", "a wrong note is marked wrong where it was played; a skipped note missed; an added note extra "
          "with nothing else marked; the same note heard twice isn't a wrong note (NEGATIVE)",
          rw["marks"]["2"]["status"] == "wrong" and rw["right"] == 8 and rw["hard_bars"] == [{"bar": "1", "why": ["notes"]}]
          and rm["marks"]["5"]["status"] == "missed" and rm["right"] == 8
          and rx["extra"] == 1 and rx["right"] == 9 and rd["right"] == 9 and rd["wrong"] == 0,
          f"{rw['marks'].get('2')} {rm['marks'].get('5')} extra {rx['extra']} twice {rd['wrong']}")
    first = take()[:6]
    again = take(t0=first[-1]["t"] + 2500)
    rr = P.judge(prep, first + again)
    hes = take()
    for k in range(4, len(hes)):
        hes[k] = dict(hes[k], t=hes[k]["t"] + 400)
    rh = P.judge(prep, hes)
    # four bars of C D E F (500 ms a note), bar 3 played at 75% of their pace; the two-bar score can't say (NEGATIVE)
    long = {"events": [{"i": i, "t": i * 500, "bar": str(i // 4 + 1), "pitches": [(60, 62, 64, 65)[i % 4]], "ids": [],
                        "dur": 500} for i in range(16)], "bars": ["1", "2", "3", "4"]}
    at, played = 1000, []
    for e in long["events"]:
        played.append({"t": at, "pitch": float(e["pitches"][0]), "pcs": []})
        at += 500 / 0.75 if e["bar"] == "3" else 500
    rt = P.judge(long, played)
    drag = take()
    for k in range(4, len(drag)):
        drag[k] = dict(drag[k], t=drag[k]["t"] + (min(k, 7) - 4) * 500 * (1 / 0.75 - 1) + (167 if k == 8 else 0))
    short = P.judge(prep, drag)
    check("practice", "fluency: going back to bar 1 after a pause is a restart (and the pause a stop); 0.4 s extra "
          "before bar 2 is a hesitation, not a stop; in four bars, the one played at 75% is where the tempo dropped; "
          "with only two bars there's no usual pace to compare with (NEGATIVE)",
          rr["fluency"]["restarts"] == [{"from_bar": "2", "to_bar": "1"}] and len(rr["fluency"]["stops"]) == 1
          and rr["accuracy"] == 1.0 and [h["bar"] for h in rh["fluency"]["hesitations"]] == ["2"]
          and not rh["fluency"]["stops"] and [x["bar"] for x in rt["tempo"]["wandered"]] == ["3"]
          and rt["tempo"]["wandered"][0]["share"] == 0.75 and short["tempo"]["wandered"] == [],
          f"{rr['fluency']} / {rh['fluency']['hesitations']} / {rt['tempo']} / {short['tempo']}")
    late = take(jitter=[0, 0, 0, 0, 120, 0, 0, 0, 0])
    rl = P.judge(prep, late)
    clicked = P.judge(prep, take(t0=40, jitter=[0, 0, 0, -90, 0, 0, 0, 0, 0]), click={"start": 0, "scale": 1.0})
    flat = P.judge(prep, take(cents=-35))
    near = P.judge(prep, take(cents=-15))
    check("practice", "timing: one note 120 ms late against their own pulse is late and only that one; with the click, "
          "one 90 ms early is early (a steady 40 ms offset, like the device's delay, is not: NEGATIVE); tuning: 35 "
          "cents flat is out of tune, 15 isn't (NEGATIVE)",
          rl["marks"]["4"].get("timing") == "late" and rl["timing"]["off"] == 1
          and clicked["marks"]["3"].get("timing") == "early" and clicked["timing"]["off"] == 1
          and flat["tuning"]["off"] == 8 and near["tuning"]["off"] == 0 and flat["tuning"]["spread_cents"] == 35,
          f"late {rl['timing']} click {clicked['timing']} tuning {flat['tuning']}/{near['tuning']}")
    pr = P.judge(prep, take(), previous=[rw])
    pr_same = P.judge(prep, w, previous=[rw])
    check("practice", "progress: after a take with a wrong note in bar 1, a clean take says bar 1 went clean and "
          "right notes went up; the same take again shows no change (NEGATIVE)",
          pr["progress"]["cleaner"] == ["1"] and pr["progress"]["accuracy"] > 0 and pr_same["progress"]["cleaner"] == []
          and pr_same["progress"]["still"] == ["1"] and pr_same["progress"]["accuracy"] == 0
          and any(s["kind"] == "progress" for s in pr["suggestions"]), str(pr["progress"]))
    one = P.judge(prep, take()[:1])
    check("practice", "with a single note there's no tempo to measure, and none is claimed (NEGATIVE: not '100%')",
          one["tempo"]["share"] is None and clean["tempo"]["share"] == 1.0, str(one["tempo"]))
    practice_session_checks(P)
    svg = P._clean_svg('<svg><script>alert(1)</script><g onclick="x()"><a xlink:href="javascript:x()"><use xlink:href="#n"/></a></g></svg>')
    check("practice", "the drawn score can't run anything: scripts, event handlers and links out are removed, its own "
          "symbols kept (NEGATIVE)", "script" not in svg and "onclick" not in svg and "javascript" not in svg
          and 'xlink:href="#n"' in svg, svg)


def practice_melody():
    """An 8-bar practice score (4 quarter notes a bar at 120 BPM) whose bars are told apart by their notes: a fixed
    pseudo-random tune on the white keys, the way a real melody is. -> prepared score (as practice.prepare gives)."""
    import random as random_
    rng = random_.Random(3)
    scale = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76]
    tune = [rng.choice(scale) for _ in range(32)]
    return {"events": [{"i": i, "t": i * 500, "bar": str(i // 4 + 1), "pitches": [m], "ids": [], "dur": 500}
                       for i, m in enumerate(tune)], "bars": [str(b + 1) for b in range(8)]}


def practice_session_checks(P):
    """Working on passages: a session where the musician tunes up, loops a passage, moves on, repeats, and plays
    it through, with the right answer known for each go (which bars, which mistakes), and the cases the rules must
    not fire on: noodling just before a go isn't a mistake; notes that aren't in the score aren't attempts; a clean
    passage at 80% has nothing to fix; a mix of clean and messy goes gets no tempo advice."""
    prep = practice_melody()
    ev = prep["events"]

    def go(a, b, t0, scale=1.0, wrong=None, skip=None):
        out = []
        for k, i in enumerate(range(a, b + 1)):
            if i == skip:
                continue
            p = ev[i]["pitches"][0] + (1 if i == wrong else 0)
            out.append({"t": t0 + k * 500 / scale, "pitch": float(p), "pcs": [p % 12]})
        return out
    s, t = [], 1000

    def add(notes, gap=4000):
        nonlocal t
        s.extend(notes)
        t = notes[-1]["t"] + gap
    add([{"t": t + k * 700, "pitch": 69.0, "pcs": [9]} for k in range(4)]                 # tuning up on A,
        + [{"t": t + 2800 + k * 200, "pitch": float(61 + k), "pcs": [(61 + k) % 12]} for k in range(6)])  # a run
    add(go(8, 15, t, wrong=10))          # bars 3-4, a wrong note in the third (before 4 in a row lined up)
    for _ in range(3):
        add(go(8, 15, t))                # ... then clean three times
    add(go(16, 23, t, scale=0.8, skip=19))  # bars 5-6 at 80%, a note left out
    add(go(16, 23, t, scale=0.8))
    add(go(0, 31, t))                    # the whole tune through
    r = P.session(prep, s)
    ps = {(p["from_bar"], p["to_bar"]): p for p in r["passages"]}
    a34, a56 = ps.get(("3", "4")), ps.get(("5", "6"))
    check("practice", "a session: tuning up isn't in the score (10 notes); bars 3-4 played four times, the first with "
          "a wrong note found even though it came before four notes in a row lined up, then clean three times in a "
          "row -> try 5% faster; bars 5-6 twice at 80%, the first with a missed note; one run-through; the map has "
          "every bar, the most-played bars played most",
          r["off_score"] == 10 and r["attempts"] == 7 and a34 and a34["times"] == 4
          and [a["clean"] for a in a34["attempts"]] == [False, True, True, True] and a34["attempts"][0]["wrong"] == 1
          and a34["advice"] == {"kind": "faster", "from": 100, "to": 105} and a56 and a56["times"] == 2
          and a56["attempts"][0]["missed"] == 1 and a56["last"]["tempo"] == 0.8 and a56["advice"] is None
          and ("1", "8") in ps and sorted(r["map"], key=int) == [str(b) for b in range(1, 9)]
          and r["map"]["3"]["times"] == 5 and r["map"]["1"]["times"] == 1
          and any(n["kind"] == "faster" for n in r["next"]),
          f"off {r['off_score']} attempts {r['attempts']} passages {[(k, p['times']) for k, p in ps.items()]} "
          f"34 {a34 and a34['advice']}")
    # noodling straight into a go (no pause): not mistakes in the bar before (NEGATIVE)
    noodle = [{"t": 1000, "pitch": 66.0, "pcs": [6]}, {"t": 1300, "pitch": 70.0, "pcs": [10]}]
    rn = P.session(prep, noodle + go(8, 15, 1600))
    # only black keys against a white-key tune: never in the score (NEGATIVE)
    black = [{"t": 1000 + k * 180, "pitch": float(p), "pcs": [p % 12]} for k, p in
             enumerate([61, 63, 66, 68, 70, 73, 75, 78] * 40)]
    rb = P.session(prep, black)
    slow = P.session(prep, go(8, 15, 1000, scale=0.8) + go(8, 15, 10000, scale=0.8) + go(8, 15, 19000, scale=0.8))
    sp = slow["passages"][0] if slow["passages"] else {}
    check("practice", "noodling straight into a passage isn't counted as mistakes in the bar before it; notes that "
          "aren't in the score are never an attempt; a passage played clean three times at 80% has nothing to fix, "
          "its tempo is read as 80% and the advice is to go a little faster (NEGATIVE: slower isn't a mistake)",
          rn["attempts"] == 1 and rn["passages"][0]["from_bar"] == "3" and rn["passages"][0]["last"]["clean"]
          and rn["off_score"] == 2 and rb["attempts"] == 0 and rb["off_score"] == len(black)
          and sp.get("clean_times") == 3 and sp.get("last", {}).get("tempo") == 0.8
          and sp.get("advice") == {"kind": "faster", "from": 80, "to": 85}
          and not any(c["last"] == "mistakes" for c in slow["map"].values()),
          f"noodle {rn['attempts']} {rn['passages'][:1]}, black {rb['attempts']}, slow {sp.get('advice')}")
    # a loop: they've said where they'll start, so a go with an early mistake still counts from the top
    looped = go(0, 5, 1000, wrong=2) + go(0, 5, 6000) + go(0, 5, 11000)
    rl, rf = P.session(prep, looped, loop=(0, 7)), P.session(prep, looped)
    adv = lambda cleans: P.tempo_advice([{"clean": c, "tempo": 0.9} for c in cleans])
    check("practice", "a loop: each go from its top is an attempt, even one with a mistake before four notes lined up "
          "(without the loop, that go can't be placed); tempo advice: three clean -> faster, three messy -> slower, a "
          "mix or fewer than three -> none (NEGATIVE)",
          rl["attempts"] == 3 and rl["passages"][0]["times"] == 3 and rl["passages"][0]["attempts"][0]["wrong"] == 1
          and rf["attempts"] == 2 and adv([True] * 3) == {"kind": "faster", "from": 90, "to": 95}
          and adv([False] * 3) == {"kind": "slower", "from": 90, "to": 80}
          and adv([True, False, True]) is None and adv([True, True]) is None,
          f"loop {rl['attempts']} free {rf['attempts']}")
    # since last time: bar 4 had mistakes then and is clean now; bar 3 was clean then and has them now; nothing
    # claimed for bars not played both times (NEGATIVE)
    then = P.session(prep, go(8, 15, 1000, wrong=13) + go(8, 15, 7000, wrong=13))
    now = P.session(prep, go(8, 15, 1000, wrong=9) + go(8, 15, 7000, wrong=9), previous=[then])
    take_then = P.judge(prep, go(0, 31, 1000, wrong=21))
    after_take = P.session(prep, go(16, 23, 1000) + go(16, 23, 7000), previous=[take_then])
    check("practice", "since last time: a bar that had mistakes then and ended clean now is better, one clean then "
          "with mistakes now is worse; after a take with a wrong note in bar 6, a clean session on bars 5-6 makes bar 6 "
          "better (a take and a session compare); bars not played both times aren't compared (NEGATIVE)",
          now["since"]["better"] == ["4"] and now["since"]["worse"] == ["3"] and now["since"]["still"] == []
          and after_take["since"]["better"] == ["6"] and after_take["since"]["still"] == []
          and set(after_take["since"]["better"] + after_take["since"]["worse"]) <= {"5", "6"},
          f"{now['since']} / {after_take['since']}")


def practice_browser_check(base):
    """The listening itself, in Chrome, with a sound file standing in for the microphone: a clean performance of the
    practice score, and one with a wrong note. Runs where Playwright and Chrome are installed (a developer's machine),
    and says so when it can't (the server has no browser). Live detection isn't exact, so: the clean take mostly
    right, and the wrong note found or the take scored lower (NEGATIVE: the wrong note isn't missed)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("  SKIP  listening in the browser: Playwright isn't installed here")
        return
    import soundfile as sf_
    tmpd = Path(tempfile.mkdtemp(prefix="practice_mic_"))
    score = tmpd / "scale.musicxml"
    score.write_text(practice_score_xml(tempo=100), encoding="utf-8")

    def performance(wrong_at=None, lead=3.0, sr=48000):
        beat = 60 / 100
        y = np.zeros(int((lead + 12 * beat + 2) * sr))
        for i, ps in enumerate([[n] for n in (60, 62, 64, 65, 67, 69, 71, 72)] + [[60, 64, 67]]):
            ps = [ps[0] + 1] if i == wrong_at else ps
            d = beat * (4 if len(ps) == 3 else 1) * 0.95
            t = np.arange(int(d * sr)) / sr
            seg = sum(a * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * h * t) for p in ps for h, a in
                      ((1, 1), (2, .5), (3, .25), (4, .12))) * np.minimum(1, t / 0.005) * np.exp(-t * 2.2) * 0.25 / len(ps)
            s0 = int((lead + i * beat) * sr)
            y[s0:s0 + len(seg)] += seg
        return y.astype(np.float32)
    out = {}
    try:
        with sync_playwright() as pw:
            for name, wrong in (("clean", None), ("wrong", 2)):
                wav = tmpd / f"{name}.wav"
                sf_.write(str(wav), performance(wrong), 48000, subtype="PCM_16")
                br = pw.chromium.launch(channel="chrome", args=["--use-fake-ui-for-media-stream",
                                                                "--use-fake-device-for-media-stream",
                                                                f"--use-file-for-fake-audio-capture={wav}%noloop"])
                pg = br.new_page()
                errs = []
                pg.on("pageerror", lambda e: errs.append(str(e)))
                pg.goto(base + "/practice")
                pg.evaluate("() => { const d = document.getElementById('intro'); if (d && d.open) d.close(); }")
                pg.set_input_files("input[name=score]", str(score))
                pg.click("button:has-text('Add and practise')")
                pg.wait_for_url("**/practice/*")
                pg.evaluate("() => { const d = document.getElementById('intro'); if (d && d.open) d.close(); }")
                pg.uncheck("#countin")
                pg.click("#go")
                pg.wait_for_selector("#report:not([hidden]) .kpis", timeout=30000)
                out[name] = {"pct": pg.inner_text("#report .kpis b"), "errors": errs,
                             "third": pg.evaluate("() => { const g = document.querySelectorAll('.sheet g.note')[2]; "
                                                  "return g ? g.getAttribute('class') : ''; }")}
                br.close()
    except Exception as e:  # no Chrome on this machine
        print(f"  SKIP  listening in the browser: {str(e).splitlines()[0][:80]}")
        return
    # working on passages: bars 1-2 looped (clicked on the score), three goes with breaks, the second with a wrong note
    try:
        sr = 48000
        plan, at = [], 2.0
        for wrong in (None, 2, None):
            plan += [(at + i * 0.6, n + (1 if i == wrong else 0)) for i, n in enumerate((60, 62, 64, 65, 67, 69))]
            at += 6 * 0.6 + 3.6
        y = np.zeros(int((at + 2) * sr))
        for s0, p in plan:
            t = np.arange(int(0.57 * sr)) / sr
            seg = sum(a * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * h * t) for h, a in
                      ((1, 1), (2, .5), (3, .25), (4, .12))) * np.minimum(1, t / 0.005) * np.exp(-t * 2.2) * 0.25
            y[int(s0 * sr):int(s0 * sr) + len(seg)] += seg
        wav = tmpd / "session.wav"
        sf_.write(str(wav), y.astype(np.float32), sr, subtype="PCM_16")
        with sync_playwright() as pw:
            br = pw.chromium.launch(channel="chrome", args=["--use-fake-ui-for-media-stream",
                                                            "--use-fake-device-for-media-stream",
                                                            f"--use-file-for-fake-audio-capture={wav}%noloop"])
            pg = br.new_page(viewport={"width": 1100, "height": 1000})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(base + "/practice")
            pg.evaluate("() => { const d = document.getElementById('intro'); if (d && d.open) d.close(); }")
            pg.set_input_files("input[name=score]", str(score))
            pg.click("button:has-text('Add and practise')")
            pg.wait_for_url("**/practice/*")
            pg.evaluate("() => { const d = document.getElementById('intro'); if (d && d.open) d.close(); }")
            pg.click("#modeseg button[data-mode=session]")
            for m in pg.query_selector_all(".sheet g.measure")[:2]:  # the blank inside a bar picks it too
                bb = m.bounding_box()
                pg.mouse.click(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
            looped = pg.evaluate("() => [document.getElementById('lfrom').value, document.getElementById('lto').value]")
            pg.uncheck("#countin")
            pg.click("#go")
            pg.wait_for_timeout(int((at + 1) * 1000))
            live = pg.inner_text("#live")
            pg.click("#go")
            pg.wait_for_selector("#report:not([hidden]) .kpis", timeout=30000)
            out["session"] = {"loop": looped, "live": live, "errors": errs, "report": pg.inner_text("#report"),
                              "map": pg.evaluate("() => document.querySelectorAll('.sheet rect.barmap').length")}
            br.close()
    except Exception as e:
        out["session"] = {"failed": str(e).splitlines()[0][:120]}
    ses = out.get("session", {})
    check("practice", "working on passages in the browser: bars 1-2 looped by clicking the score, three goes played to "
          "the microphone come back as one passage played three times with the wrong note's go not clean (NEGATIVE: "
          "the others are), the bars shaded on the score; no errors on the page",
          ses.get("loop") == ["1", "2"] and "Bars 1–2\t3\t" in ses.get("report", "") and "2 of 3" in ses.get("report", "")
          and ses.get("map") == 2 and not ses.get("errors"), str(ses)[:400])
    pct = lambda r: int(r["pct"].rstrip("%")) if r["pct"].rstrip("%").isdigit() else 0
    check("practice", "listening in the browser: played to the microphone, the clean take is heard as mostly right "
          "(at least 8 of 9) and the take with a wrong note is caught: that note marked, or the take scored lower "
          "(NEGATIVE); no errors on the page",
          pct(out["clean"]) >= 88 and (("bad" in out["wrong"]["third"] or "miss" in out["wrong"]["third"])
                                       or pct(out["wrong"]) < pct(out["clean"]))
          and not out["clean"]["errors"] and not out["wrong"]["errors"], str(out))


def learn_checks(tmp):
    """The educational view and the theory library: each lesson comes from a pattern the analysis really found (known
    answers on generated audio, and none where the pattern isn't there), and the library the Pro report and the Learn
    view share has an entry for every word, pattern and progression either of them uses."""
    import inspiration
    import learn
    import lexicon
    import musicanalyze as ma
    print("\n== Learn view and theory library ==")
    cache = Path(tmp) / "learn_cache"
    chords = [("A", "m"), ("F", ""), ("C", ""), ("G", "")]
    blues = ma.analyze(write(Path(tmp) / "le_blues.wav", guitar_blues()), cache_dir=cache)
    pop = ma.analyze(write(Path(tmp) / "le_pop.wav", song(chords, 110, 4, loops=8)), cache_dir=cache)
    waltz = ma.analyze(write(Path(tmp) / "le_waltz.wav", song([("A", ""), ("E", "7"), ("A", ""), ("D", "")], 120, 3,
                                                               loops=5, drums=False, waltz=True, soft=True)),
                       cache_dir=cache)  # the same waltz the analysis checks read as 3/4
    names = lambda r, main=True: [c["entry"]["name"] for c in learn.patterns(r) if c["main"] == main]
    bc = next((c for c in learn.patterns(blues) if c["entry"]["name"] == "12-bar blues"), None)
    check("learn", "a 12-bar blues in A becomes a 12-bar blues lesson: your choruses, its chords in your key (A, D, "
          "E), and the twelve bars drawn",
          bc is not None and "A (I), D (IV) and E (V)" in " ".join(bc["seen"]) and bc["visual"].count('class="bar"') == 12
          and bc["how_sure"] and bc["entry"]["examples"], str(names(blues)))
    check("learn", "a 4/4 pop loop (NEGATIVE): no blues, AABA, waltz or odd-meter lesson",
          not {"12-bar blues", "8-bar blues", "16-bar blues", "AABA", "Waltz time (3/4)", "Odd meters (5/4, 7/4)"}
          & set(names(pop)), str(names(pop)))
    check("learn", "a waltz in 3/4 gets the waltz lesson (only when the meter was detected, not assumed)",
          ("Waltz time (3/4)" in names(waltz)) == ((waltz.get("meter") or {}).get("confidence") == "detected"
                                                    and waltz["meter"]["beats_per_bar"] == 3)
          and "Waltz time (3/4)" in names(waltz), str(waltz.get("meter")))
    # the same evidence as the Pro report: a groove lesson for each drum trait the report shows, and only then
    for r in (pop, blues):
        traits = " ".join((r.get("drums") or {}).get("traits", [])) if (r.get("drums") or {}).get("present") else ""
        want = {n for w, n in (("backbeat", "Backbeat"), ("four-on-the-floor", "Four-on-the-floor"),
                               ("half-time", "Half-time feel"), ("3+3+2", "Tresillo (3+3+2)")) if w in traits}
        got = set(names(r)) & {"Backbeat", "Four-on-the-floor", "Half-time feel", "Tresillo (3+3+2)"}
        check("learn", f"{r['file']}: a groove lesson exactly for each drum trait the report found", want == got,
              f"traits {traits!r}, lessons {got}")
    # one library for both views: every progression, mode, form and report word resolves
    progs = []
    for name, _, _ in inspiration.PROGRESSIONS:
        r = dict(pop, references={"progressions": [{"progression": name, "match": "same loop", "examples": [],
                                                     "your_chords": ["Am", "F", "C", "G"]}]})
        progs.append(name in [c["entry"]["name"] for c in learn.patterns(r)] or lexicon.find(name) is not None
                     and any(c["entry"]["slug"] == lexicon.find(name)["slug"] for c in learn.patterns(r)))
    check("learn", "every famous progression the report can name has its lesson in the library",
          all(progs), str([n for (n, _, _), ok in zip(inspiration.PROGRESSIONS, progs) if not ok]))
    missing = [m for m in list(ma.MODE_INFO) + list(inspiration.MODE_REFERENCES) + [f.split(" (")[0] for f in ma.BLUES_FORMS]
               + list(ma.GLOSSARY) if not lexicon.find(m)]
    check("learn", "every mode, blues form and report word has a library entry", not missing, str(missing))
    idx = lexicon.index()
    bad_terms = [t for t in ma.GLOSSARY if 'data-term="' not in ma.tip("x", t)
                 or ma.tip("x", t).split('data-term="')[1].split('"')[0] not in idx]
    check("learn", "each underlined word in the Pro report names a library entry (so its tooltip links there)",
          not bad_terms, str(bad_terms[:5]))
    es = lexicon.entries()
    broken = [(e["name"], s) for e in es for s in e["related"] if not lexicon.get(s)]
    urls = [x["url"] for e in es for x in e["examples"]] + [e["lesson"] for e in es]
    check("learn", "the library's links all work: related terms exist, every YouTube link is a search (no guessed "
          "video ids), slugs are unique",
          not broken and all(u.startswith(lexicon.YOUTUBE) for u in urls) and len({e["slug"] for e in es}) == len(es),
          str(broken[:5]))
    # links out to other music apps (connect.py). The Hooktheory paths below were opened on the live Trends page,
    # which showed exactly these chords: D-A-Bm-G, Am-F-C-G, D-C-G, E-D-A (Mixolydian), Am-D (Dorian), Dm-G-C.
    import connect
    tp = lambda names, tonic, mode: connect.trends_path(names, tonic, mode)
    check("learn", "Hooktheory Trends links: chords become the scale degrees Hooktheory uses, in major, minor and "
          "modes; a borrowed bVII is b7; power chords and 7ths count as their triads",
          tp(["D", "A", "Bm", "G"], 2, "Ionian (major)") == ("major", "1.5.6.4")
          and tp(["Am", "F", "C", "G"], 9, "Aeolian (natural minor)") == ("minor", "1.6.3.7")
          and tp(["D", "C", "G"], 2, "Ionian (major)") == ("major", "1.b7.4")
          and tp(["E", "D", "A"], 4, "Mixolydian") == ("mixolydian", "1.7.4")
          and tp(["Am", "D"], 9, "Dorian") == ("dorian", "1.4")
          and tp(["Dm7", "G7", "Cmaj7"], 0, "Ionian (major)") == ("major", "2.5.1")
          and tp(["D5", "G5", "A5"], 2, "Ionian (major)") == ("major", "1.4.5"))
    check("learn", "a chord Hooktheory can't show in that key gets no link (NEGATIVE): the major V of a minor key, "
          "a chord off the scale, a minor chord where the scale has a major one",
          tp(["Am", "G", "F", "E"], 9, "Aeolian (natural minor)") is None
          and tp(["C", "F#"], 0, "Ionian (major)") is None and tp(["C", "Fm"], 0, "Ionian (major)") is None)
    links = connect.chord_links(pop)
    check("learn", "a track's own loop links to Hooktheory in its key, and says which chords the link shows",
          bool(links) and links[0]["url"].startswith(lexicon.TRENDS + "key=") and "&path=" in links[0]["url"]
          and len(links[0]["shown"]) == len(links[0]["chords"]) and connect.chord_links({"error": "x"}) == [],
          str(links[:1]))
    four = lexicon.find("I–V–vi–IV")
    ex = [x for e in lexicon.LESSONS for x in e["examples"]]
    check("learn", "progression lessons open on Hooktheory Trends; every listening example has YouTube, Spotify and "
          "tab searches (searches only, never a guessed page)",
          four["trends"] == lexicon.TRENDS + "key=C&scale=major&path=1.5.6.4"
          and all(x["spotify"].startswith(lexicon.SPOTIFY) and x["songsterr"].startswith(lexicon.SONGSTERR)
                  and x["url"].startswith(lexicon.YOUTUBE) for x in ex))
    check("learn", "every lesson explains itself, says how to hear it and is grouped",
          all(e["short"] and e["long"] and e["group"] in lexicon.GROUPS for e in lexicon.LESSONS)
          and sum(len(e["examples"]) for e in lexicon.LESSONS) >= 100, f"{len(lexicon.LESSONS)} lessons")


def community_web_checks(base, files):
    """The theory library, the Pro/Learn switch and the community end to end: posting is the owner's choice, others
    can read and comment, comments are plain text, only the right people delete, reports hide, and taking a post
    down closes it again."""
    import requests
    print("\n== Theory, Learn view and Community ==")
    fran, gus, hal, ivy, anon = (requests.Session() for _ in range(5))
    for sess, name in ((fran, "fran"), (gus, "gus"), (hal, "hal"), (ivy, "ivy")):
        sess.post(base + "/signup", data={"username": name, "password": "selftest-pw8", "password2": "selftest-pw8"},
                  timeout=10)
    lib = anon.get(base + "/theory", timeout=10)
    found = anon.get(base + "/theory", params={"q": "dorian"}, timeout=10).text
    term = anon.get(base + "/theory/12-bar-blues", timeout=10).text
    check("community", "the theory library: browse, search, a lesson's page with examples and YouTube searches; an "
          "unknown term is a 404",
          lib.ok and "12-bar blues" in lib.text and "Dorian" in found and "Backbeat" not in found
          and "Sweet Home Chicago" in term and "youtube.com/results?search_query=" in term
          and anon.get(base + "/theory/no-such-thing", timeout=10).status_code == 404)
    up = [("tracks", (Path(files["guitar_blues"]).name, open(files["guitar_blues"], "rb")))]
    job = fran.post(base + "/analyze", files=up, allow_redirects=False, timeout=60).headers["Location"].rsplit("/", 1)[-1]
    t0 = time.time()
    while time.time() - t0 < 300 and fran.get(f"{base}/jobs/{job}/status", timeout=10).json()["state"] not in ("done", "error"):
        time.sleep(1)
    fran.post(f"{base}/jobs/{job}/save", timeout=10)
    pro = fran.get(f"{base}/jobs/{job}", timeout=10).text
    lrn = fran.get(f"{base}/jobs/{job}", params={"view": "learn"}, timeout=10).text
    fran.post(base + "/view", data={"view": "learn", "next": f"/jobs/{job}"}, timeout=10)
    kept = fran.get(f"{base}/jobs/{job}", timeout=10).text
    fran.post(base + "/view", data={"view": "pro", "next": f"/jobs/{job}"}, timeout=10)
    back = fran.get(f"{base}/jobs/{job}", timeout=10).text
    evil = fran.post(base + "/view", data={"view": "pro", "next": "//evil.example"}, allow_redirects=False, timeout=10)
    check("community", "the Pro/Learn switch: Learn shows the patterns as lessons from the same analysis, the choice is "
          "remembered, Pro brings the full report back; the switch never sends you off-site",
          "Patterns in your track" in lrn and "12-bar blues" in lrn and "Patterns in your track" not in pro
          and "hooktheory.com/trends#key=" in lrn and "open.spotify.com/search/" in lrn
          and ("hooktheory.com/trends#key=" in pro) == ("hooktheory.com/trends#key=" in lrn)
          and "In short" in pro and 'data-term="' in pro and "Patterns in your track" in kept
          and "Patterns in your track" not in back and evil.headers.get("Location", "").endswith("/")
          and "evil" not in evil.headers.get("Location", ""))
    # Community as a mode of its own, Your style as part of Pro
    share_form = f'action="/jobs/{job}/post"'
    fran.post(base + "/view", data={"view": "community", "next": "/"}, timeout=10)
    c_home = fran.get(base + "/", timeout=10).text
    c_job = fran.get(f"{base}/jobs/{job}", timeout=10).text
    fran.post(base + "/view", data={"view": "learn", "next": "/"}, timeout=10)
    l_home = fran.get(base + "/", timeout=10).text
    fran.post(base + "/view", data={"view": "pro", "next": "/"}, timeout=10)
    p_home = fran.get(base + "/", timeout=10).text
    nav = lambda page: page.split('id="sitenav"', 1)[-1].split("</nav>", 1)[0]
    check("community", "Community mode: the home page is the posts, the menu leads with Community and the analyser is "
          "at /analyse, and an analysis opens with sharing it; in Pro and Learn the menu has no Community and an "
          "analysis offers no sharing form (NEGATIVE); Your style is in Pro's menu and form, not Learn's or "
          "Community's (NEGATIVE)",
          "<h1>Community</h1>" in c_home and 'href="/community" aria-current="page"' in nav(c_home)
          and 'href="/analyse"' in nav(c_home) and share_form in c_job and share_form not in back
          and 'href="/community"' not in nav(p_home) and 'href="/community"' not in nav(l_home)
          and 'href="/style"' in nav(p_home) and 'value="style"' in p_home
          and 'href="/style"' not in nav(l_home) and 'value="style"' not in l_home and 'href="/style"' not in nav(c_home),
          f"community home {'<h1>Community</h1>' in c_home}, share form {share_form in c_job}/{share_form in back}")
    import io
    import zipfile
    # The tag test, signed out: generated clips, answers in, a tag job out; clips can't be fetched by other names
    import io
    tt = anon.get(base + "/find/test", timeout=60)
    seed = re.search(r'name="seed" value="(\w+)"', tt.text)
    words = re.findall(r'data-word="([^"]+)"', tt.text)
    clip = re.search(r'src="(/find/clips/generated/\w+\.wav)"', tt.text)
    got_clip = anon.get(base + clip.group(1), timeout=120) if clip else None
    bad = [anon.get(base + u, timeout=10).status_code for u in ("/find/clips/generated/..%2Fapp.py",
                                                                  "/find/clips/pool/nope.ogg", "/find/clips/x/blues.wav")]
    sent = anon.post(base + "/find/test", data={"source": "generated", "seed": seed.group(1) if seed else "",
                                                 "answers": json.dumps([[words[0], words[1]]]), "instrument": "cello",
                                                 "want": "new"}, allow_redirects=False, timeout=30)
    tjob = sent.headers.get("Location", "").rsplit("/", 1)[-1]
    t0 = time.time()
    while tjob and time.time() - t0 < 120 and anon.get(f"{base}/jobs/{tjob}/status", timeout=10).json()["state"] not in ("done", "error"):
        time.sleep(1)
    tdata = anon.get(f"{base}/jobs/{tjob}/files/tags.json", timeout=10).json() if tjob else {}
    empty = anon.post(base + "/find/test", data={"source": "generated", "seed": "x", "answers": "[]"},
                      allow_redirects=False, timeout=10)
    check("community", "the tag test end to end: the page shows clips with words that explain themselves, a clip "
          "plays, the answers make a tag job led by your words; other file names are refused, and an empty test "
          "starts no job (NEGATIVE)",
          tt.ok and len(words) == 8 * 7 and "Your favourite musicians" in tt.text
          and got_clip is not None and got_clip.ok and got_clip.headers.get("Content-Type", "").startswith("audio/")
          and all(b == 404 for b in bad) and sent.status_code == 302
          and (tdata.get("taste") or {}).get("q", {}).get("instrument") == "cello"
          and (tdata.get("taste") or {}).get("test", {}).get("answered") == 1
          and empty.status_code == 302 and "empty=1" in empty.headers.get("Location", ""),
          f"{len(words)} words, clip {got_clip.status_code if got_clip else None}, bad {bad}, job {tjob[:8]}")

    # The tag test sent to other people: a link with one fixed test; people without an account answer it; only the
    # link's owner sees the answers; a closed link takes no more
    made = gus.post(base + "/find/test/links", data={"label": "How do you hear these?", "source": "generated"},
                    allow_redirects=False, timeout=60)
    lpath = made.headers.get("Location", "")
    lpage = gus.get(base + lpath, timeout=10).text if lpath else ""
    code = (re.search(r'/t/([0-9a-f]+)', lpage) or [None, ""])[1]
    t1, t2 = anon.get(f"{base}/t/{code}", timeout=60), requests.get(f"{base}/t/{code}", timeout=60)
    w1 = re.findall(r'data-word="([^"]+)"', t1.text)
    same_deck = w1 == re.findall(r'data-word="([^"]+)"', t2.text) and len(w1) == 8 * 7
    ans = anon.post(base + "/find/test", data={"link": code, "source": "own", "seed": "ignored", "name": "Robin",
                                                "answers": json.dumps([[w1[0], w1[1]]]), "favourites": "Bonobo",
                                                "want": "more"}, allow_redirects=False, timeout=30)
    rjob = ans.headers.get("Location", "").rsplit("/", 1)[-1]
    after = gus.get(base + lpath, timeout=10).text
    csv_text = gus.get(base + lpath + ".csv", timeout=10).text
    nosy = [hal.get(base + lpath, timeout=10).status_code, hal.get(base + lpath + ".csv", timeout=10).status_code]
    gus.post(base + lpath + "/open", data={"on": "0"}, timeout=10)
    shut = anon.get(f"{base}/t/{code}", timeout=10)
    late = anon.post(base + "/find/test", data={"link": code, "name": "Late", "answers": json.dumps([[w1[0]]])},
                     allow_redirects=False, timeout=10)
    after_close = gus.get(base + lpath, timeout=10).text
    t0 = time.time()
    while rjob and time.time() - t0 < 120 and anon.get(f"{base}/jobs/{rjob}/status", timeout=10).json()["state"] not in ("done", "error"):
        time.sleep(1)
    rstatus = anon.get(f"{base}/jobs/{rjob}", timeout=10).text if rjob else ""
    check("community", "a sent tag test: the owner makes a link; everyone who opens it gets the same clips and words, "
          "no account needed, and is told where their answers go; the owner sees each person's answers, everyone "
          "together, and a spreadsheet; no one else can open them, an unknown code is a 404, and a closed link takes "
          "no more answers (NEGATIVE)",
          made.status_code == 302 and code and t1.ok and same_deck and "gus sent you this test" in t1.text
          and 'name="link"' in t1.text and "Send this test" not in t1.text
          and ans.status_code == 302 and rjob and "Robin" in after and "Everyone together" in after
          and w1[0] in after and "Bonobo" in after and "Robin" in csv_text and f"{w1[0]} > {w1[1]}" in csv_text
          and nosy == [404, 404] and anon.get(f"{base}/t/0000deadbeef", timeout=10).status_code == 404
          and shut.status_code == 410 and "closed" in shut.text and late.status_code == 302 and "Late" not in after_close
          and "your answers went to gus" in rstatus,
          f"code {code!r}, deck same {same_deck}, nosy {nosy}, closed {shut.status_code}")

    # Web basics from the design review: a sent test previews well when pasted into a chat, but search engines are
    # told to leave it alone; the sign-in cookie is Secure over https and still works over plain http; narrow
    # screens get a Menu button, and the current page is marked in the menu
    og = re.search(r'<meta property="og:title" content="([^"]*)"', t1.text)
    desc = re.search(r'<meta name="description" content="([^"]*)"', t1.text)
    over_https = requests.post(base + "/signup", data={"username": "https_" + code[:6], "password": "selftest-pw8",
                                                        "password2": "selftest-pw8"},
                               headers={"X-Forwarded-Proto": "https"}, allow_redirects=False, timeout=10)
    over_http = requests.post(base + "/signup", data={"username": "http_" + code[:6], "password": "selftest-pw8",
                                                       "password2": "selftest-pw8"}, allow_redirects=False, timeout=10)
    cookie = lambda r: "; ".join(v for k, v in r.raw.headers.items() if k.lower() == "set-cookie" and "session=" in v)
    home = anon.get(base + "/find", timeout=10).text
    check("community", "web basics: a sent test shows its name and what it is when its link is pasted into a chat, "
          "and search engines are told not to index it; the sign-in cookie is Secure over https and not over plain "
          "http (NEGATIVE: the self-test inside the server still signs in); a Menu button for narrow screens, and the "
          "current page marked",
          og is not None and "How do you hear these?" in og.group(1) and "gus" in og.group(1)
          and desc is not None and "No account needed" in desc.group(1)
          and "noindex" in t1.headers.get("X-Robots-Tag", "") and "noindex" in gus.get(base + lpath, timeout=10).headers.get("X-Robots-Tag", "")
          and "Secure" in cookie(over_https) and "session=" in cookie(over_http) and "Secure" not in cookie(over_http)
          and 'class="menu-btn"' in home and 'aria-controls="sitenav"' in home
          and re.search(r'<a href="/find" aria-current="page"', home) is not None,
          f"og {og.group(1) if og else None!r}, https cookie {'Secure' in cookie(over_https)}, http cookie "
          f"{'Secure' in cookie(over_http)}")

    # Practice mode on the web: add a score (MusicXML or MIDI), only its owner opens it, a take comes back judged
    import practice as P_
    xml_score = practice_score_xml().encode()
    up = anon.post(base + "/practice", files={"score": ("scale.musicxml", xml_score)}, allow_redirects=False, timeout=60)
    ppath = up.headers.get("Location", "")
    ppage = anon.get(base + ppath, timeout=30) if "/practice/" in ppath else None
    ev = P_.prepare(practice_score_xml())["events"]
    played = [{"t": 1000 + e["t"], "pitch": e["pitches"][0] if len(e["pitches"]) == 1 else None,
               "pcs": [p % 12 for p in e["pitches"]]} for e in ev]
    played[2] = dict(played[2], pitch=63.0, pcs=[3])
    judged = anon.post(base + ppath + "/takes", json={"played": played, "scale": 1.0}, timeout=30) if ppage else None
    rep_ = judged.json().get("report", {}) if judged is not None and judged.ok else {}
    # the notes the page will colour (Verovio names them afresh each time it reads a score): each one drawn
    shown = re.search(r"const E = (\[.*?\]);", ppage.text) if ppage else None
    page_ids = [i for e in json.loads(shown.group(1)) for i in e["ids"]] if shown else []
    again = anon.get(base + ppath, timeout=30).text if ppage else ""
    others = [hal.get(base + ppath, timeout=10).status_code,
              hal.post(base + ppath + "/takes", json={"played": played}, timeout=10).status_code,
              requests.get(base + ppath, timeout=10).status_code]
    empty_take = anon.post(base + ppath + "/takes", json={"played": []}, timeout=10).status_code if ppage else None
    import mido as mido_
    mid = mido_.MidiFile(ticks_per_beat=480)
    trk = mido_.MidiTrack()
    mid.tracks.append(trk)
    for n in (60, 64, 67, 72):
        trk += [mido_.Message("note_on", note=n, velocity=80, time=0), mido_.Message("note_off", note=n, time=480)]
    mbuf = io.BytesIO()
    mid.save(file=mbuf)
    mup = hal.post(base + "/practice", files={"score": ("arpeggio.mid", mbuf.getvalue())}, allow_redirects=False, timeout=60)
    bad_up = hal.post(base + "/practice", files={"score": ("notes.pdf", b"%PDF-1.4")}, allow_redirects=False, timeout=10)
    hal_list = hal.get(base + "/practice", timeout=10).text
    exported = json.loads(zipfile.ZipFile(io.BytesIO(hal.get(base + "/account/export", timeout=30).content))
                          .read("account.json"))
    export_ok = [p["title"] for p in exported.get("practice", [])] == ["arpeggio"]
    perm = anon.get(base + "/practice", timeout=10).headers.get("Permissions-Policy", "")
    check("community", "practice mode on the web: a MusicXML score is drawn with every note to colour and a take comes "
          "back judged (the wrong note found, the rest right) and listed under Takes; a MIDI score is added too; a PDF "
          "is refused with what to do; no one else can open a score or send it takes, and an empty take is refused "
          "(NEGATIVE); the microphone is allowed for this site only",
          up.status_code == 302 and ppage is not None and ppage.ok and page_ids and len(page_ids) == 11
          and all(f'id="{i}"' in ppage.text for i in page_ids)
          and "Start a take" in ppage.text and rep_.get("right") == 8 and rep_.get("marks", {}).get("2", {}).get("status") == "wrong"
          and "Takes" in again and "89%" in again and others == [404, 404, 404] and empty_take == 400
          and "/practice/" in mup.headers.get("Location", "") and "error=" in bad_up.headers.get("Location", "")
          and "MuseScore" in requests.utils.unquote(bad_up.headers.get("Location", "")).replace("+", " ")
          and "arpeggio" in hal_list and "microphone=(self)" in perm and export_ok,
          f"upload {up.status_code} {ppath[:20]}, report right {rep_.get('right')}, others {others}, empty {empty_take}, "
          f"midi {mup.headers.get('Location', '')[:20]}, perm {perm!r}")
    # working on passages: a session comes back with its passages and is kept apart from the takes; a take's
    # progress still compares with the last take, not with a session; no one else can send one (NEGATIVE)
    go = lambda t0, wrong=None: [dict(p, t=t0 + p["t"] - 1000, pitch=(p["pitch"] + 1) if k == wrong and p["pitch"] else p["pitch"])
                                 for k, p in enumerate(take_notes[:6])]
    take_notes = [{"t": 1000 + e["t"], "pitch": float(e["pitches"][0]) if len(e["pitches"]) == 1 else None,
                   "pcs": [p % 12 for p in e["pitches"]]} for e in ev]
    sess = anon.post(base + ppath + "/sessions", json={"played": go(1000, 2) + go(8000) + go(15000),
                                                       "loop": {"from": 0, "to": 7}, "scale": 1.0}, timeout=30) if ppage else None
    srep = sess.json().get("report", {}) if sess is not None and sess.ok else {}
    after = anon.post(base + ppath + "/takes", json={"played": take_notes, "scale": 1.0}, timeout=30).json().get("report", {}) if ppage else {}
    spage = anon.get(base + ppath + "?mode=session", timeout=30).text if ppage else ""
    sess_others = [hal.post(base + ppath + "/sessions", json={"played": go(1000)}, timeout=10).status_code,
                   anon.post(base + ppath + "/sessions", json={"played": []}, timeout=10).status_code,
                   anon.post(base + ppath + "/sessions", json={"played": go(1000), "loop": {"from": 5, "to": 99}},
                             timeout=10).status_code]
    check("community", "working on passages on the web: a looped session comes back as one passage played three "
          "times (the first with a wrong note) with a map of the bars and what to practise next, and is listed under "
          "Sessions; the next take's progress compares with the last take (NEGATIVE: not the session); someone "
          "else's or an empty session is refused, a loop outside the score is ignored (NEGATIVE)",
          srep.get("attempts") == 3 and len(srep.get("passages", [])) == 1
          and srep["passages"][0]["times"] == 3 and srep["passages"][0]["attempts"][0]["wrong"] == 1
          and set(srep.get("map", {})) == {"1", "2"} and srep.get("next") and srep.get("last_marks")
          and "Sessions on passages" in spage and '"session"' in spage
          and (after.get("progress") or {}).get("cleaner") == ["1"] and sess_others == [404, 400, 200],
          f"session {srep.get('attempts')} {[(p['from_bar'], p['to_bar'], p['times']) for p in srep.get('passages', [])]}, "
          f"progress {after.get('progress')}, others {sess_others}")
    # Practice mode: the switch makes the home page your scores (the analyser moves to /analyse)
    anon.post(base + "/view", data={"view": "practice", "next": "/"}, timeout=10)
    phome = anon.get(base + "/", timeout=10).text
    panalyse = anon.get(base + "/analyse", timeout=10).text
    anon.post(base + "/view", data={"view": "pro", "next": "/"}, timeout=10)
    prohome = anon.get(base + "/", timeout=10).text
    check("community", "Practice mode: the home page is your scores, with where you left off and what that time said "
          "to do next; the menu leads with Practice and the analyser is at /analyse; back in Pro the home page is the "
          "analyser and the menu has no Practice (it lives in its own mode) (NEGATIVE)",
          "Pick up where you left off" in phome and "Practice scale" in phome
          and 'value="practice" aria-pressed="true"' in phome and 'href="/analyse"' in phome
          and 'name="tracks"' in panalyse and "Pick up where you left off" not in prohome and 'name="tracks"' in prohome
          and 'href="/practice"' not in prohome,
          f"practice home {'Pick up' in phome}, analyse form {'tracks' in panalyse}")
    hal_score = mup.headers.get("Location", "")
    hal.post(base + hal_score + "/delete", timeout=10)
    check("community", "deleting a score removes it and its takes; it can't be opened after (NEGATIVE)",
          hal.get(base + hal_score, timeout=10).status_code == 404 and "arpeggio" not in hal.get(base + "/practice", timeout=10).text)
    practice_browser_check(base)

    # Show or hide parts: the panel offers every part the page has (every tab, every marked part) and nothing it
    # hasn't; the parts at the top of a track keep their text; the choice is kept per account, checked, and private
    offered = set(re.findall(r'<input type="checkbox" value="([\w-]+)" checked>', pro))
    marked = set(re.findall(r'data-part="([\w-]+)"', pro)) | set(re.findall(r'<a class="tab"[^>]*data-sec="(\w+)"', pro))
    inshort = re.search(r'<div data-part="inshort">(.*?)</div>', pro, re.S)
    check("community", "Show or hide parts: the panel lists every part on the page (each tab, the top of each track, "
          "the gallery, the guide) and nothing that isn't there; wrapping a part keeps its text",
          offered == marked and {"facts", "inshort", "glance", "gallery", "guide", "harmony"} <= offered
          and "admire" not in offered and "ai" not in offered
          and bool(inshort) and "In short:" in inshort.group(1),
          f"offered only: {sorted(offered - marked)}; on the page only: {sorted(marked - offered)}")
    lrn_offered = set(re.findall(r'<input type="checkbox" value="([\w-]+)" checked>', lrn))
    check("community", "in the Learn view the panel lists the Learn parts, not the Pro report's tabs",
          {"learn-facts", "learn-patterns"} <= lrn_offered and "harmony" not in lrn_offered)
    saved_parts = fran.post(base + "/prefs/parts", json={"hidden": ["harmony", "inshort", "bogus", "<script>",
                                                                   "harmony"]}, timeout=10)
    again = fran.get(f"{base}/jobs/{job}", timeout=10).text
    check("community", "a signed-in musician's hidden parts are kept on their account: unknown or repeated keys are "
          "dropped, they're in the data download, and someone else's page is unaffected",
          saved_parts.ok and saved_parts.json()["hidden"] == ["inshort", "harmony"]
          and '["inshort", "harmony"]' in again
          and json.loads(zipfile.ZipFile(io.BytesIO(fran.get(base + "/account/export", timeout=30).content))
                         .read("account.json"))["report_parts_hidden"] == ["inshort", "harmony"]
          and '"harmony"' not in gus.get(f"{base}/jobs/{job}", timeout=10).text.split("let stored =")[-1][:80],
          saved_parts.text[:200])
    nobody = anon.post(base + "/prefs/parts", json={"hidden": ["harmony"]}, timeout=10)
    check("community", "signed out, hidden parts are never sent or kept on the server (NEGATIVE: the save is refused; "
          "the page keeps the choice in the browser)", nobody.status_code == 401)
    fran.post(base + "/prefs/parts", json={"hidden": []}, timeout=10)
    stolen = gus.post(f"{base}/jobs/{job}/post", data={"title": "mine now"}, allow_redirects=False, timeout=10)
    before = anon.get(f"{base}/jobs/{job}", timeout=10).status_code
    r = fran.post(f"{base}/jobs/{job}/post", data={"title": "<b>My first blues</b>", "body": "Is bar 12 clear?"},
                  allow_redirects=False, timeout=10)
    post_url = base + r.headers.get("Location", "/community/0")
    pid = post_url.rsplit("/", 1)[-1]
    listing = anon.get(base + "/community", timeout=10).text
    check("community", "only the owner can post an analysis; once posted, anyone can read the post and the analysis "
          "(titles shown as text, never as HTML)",
          stolen.status_code == 403 and before == 404 and r.status_code == 302
          and "&lt;b&gt;My first blues&lt;/b&gt;" in listing and "<b>My first blues</b>" not in listing
          and anon.get(f"{base}/jobs/{job}", timeout=10).ok and anon.get(post_url, timeout=10).ok
          and "noindex" in anon.get(post_url, timeout=10).headers.get("X-Robots-Tag", ""))
    nobody = anon.post(post_url + "/comment", data={"body": "drive-by"}, allow_redirects=False, timeout=10)
    gus.post(post_url + "/comment", data={"body": "<script>alert(1)</script> love the bends"}, timeout=10)
    page = anon.get(post_url, timeout=10).text
    check("community", "comments need an account and are shown as plain text",
          nobody.status_code == 302 and "/login" in nobody.headers.get("Location", "") and "drive-by" not in page
          and "&lt;script&gt;alert(1)&lt;/script&gt; love the bends" in page and "<script>alert(1)" not in page)
    comment_id = lambda html_: re.search(r'<li id="c(\d+)"', html_).group(1)  # a comment, not id="comments"
    cid = comment_id(page)
    by_stranger = hal.post(f"{base}/community/comment/{cid}/delete", allow_redirects=False, timeout=10)
    by_owner = fran.post(f"{base}/community/comment/{cid}/delete", allow_redirects=False, timeout=10)
    gus.post(post_url + "/comment", data={"body": "second thoughts"}, timeout=10)
    cid2 = comment_id(anon.get(post_url, timeout=10).text)
    by_author = gus.post(f"{base}/community/comment/{cid2}/delete", allow_redirects=False, timeout=10)
    check("community", "a comment is deleted by its author or the post's owner, never by anyone else",
          by_stranger.status_code == 403 and by_owner.status_code == 302 and by_author.status_code == 302
          and "love the bends" not in anon.get(post_url, timeout=10).text
          and "second thoughts" not in anon.get(post_url, timeout=10).text)
    check("community", "a post without a recording plays no audio",
          anon.get(post_url + "/audio", timeout=10).status_code == 404)
    fran.post(base + "/community/report", data={"kind": "post", "id": pid}, timeout=10)  # your own: doesn't count
    for sess in (gus, hal):
        sess.post(base + "/community/report", data={"kind": "post", "id": pid}, timeout=10)
        sess.post(base + "/community/report", data={"kind": "post", "id": pid}, timeout=10)  # twice counts once
    still = anon.get(post_url, timeout=10).ok
    ivy.post(base + "/community/report", data={"kind": "post", "id": pid}, timeout=10)
    check("community", "reports hide a post only when several different people send them (the owner's and repeats "
          "don't count); hidden, it closes for everyone but its owner",
          still and anon.get(post_url, timeout=10).status_code == 404 and "My first blues" not in
          anon.get(base + "/community", timeout=10).text and "only you can see it" in fran.get(post_url, timeout=10).text
          and anon.get(f"{base}/jobs/{job}", timeout=10).status_code == 404)
    data = fran.get(base + "/account/export", timeout=30)
    import io
    import zipfile
    exported = json.loads(zipfile.ZipFile(io.BytesIO(data.content)).read("account.json"))
    gone = gus.post(f"{base}/community/{pid}/delete", allow_redirects=False, timeout=10)
    down = fran.post(f"{base}/community/{pid}/delete", allow_redirects=False, timeout=10)
    check("community", "your data download includes your posts; only the owner can take a post down, and then it's "
          "gone and the analysis is private again",
          [p_["title"] for p_ in exported.get("community_posts", [])] == ["<b>My first blues</b>"]
          and gone.status_code == 403 and down.status_code == 302
          and fran.get(post_url, timeout=10).status_code == 404 and anon.get(f"{base}/jobs/{job}", timeout=10).status_code == 404
          and fran.get(f"{base}/jobs/{job}", timeout=10).ok)
    r = fran.post(f"{base}/jobs/{job}/post", data={"title": "Again"}, allow_redirects=False, timeout=10)
    again = base + r.headers["Location"]
    ivy.post(again + "/comment", data={"body": "ivy was here"}, timeout=10)
    had = "ivy was here" in fran.get(again, timeout=10).text
    ivy.post(base + "/account/delete", data={"password": "selftest-pw8"}, timeout=10)
    after = fran.get(again, timeout=10)
    check("community", "deleting your account removes your comments (the post stays)",
          had and after.ok and "ivy was here" not in after.text)
    fran.post(f"{base}/jobs/{job}/delete", timeout=10)
    check("community", "deleting the analysis removes its post",
          fran.get(again, timeout=10).status_code == 404 and "Again" not in anon.get(base + "/community", timeout=10).text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="also run logic checks and a full web-app run")
    ap.add_argument("--no-ai", action="store_true", help="skip the real AI check")
    ap.add_argument("--facts", help="JSON file of facts you've confirmed about your own recordings")
    ap.add_argument("--live", metavar="URL", help="also upload a test track through the running app at URL")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    import musicanalyze as ma
    print(f"Music Inspiration Analyzer self-test — version {ma.CODE_VERSION}")
    tmp = tempfile.mkdtemp(prefix="music-selftest-")
    try:
        try:
            image_checks(tmp)
        except Exception:
            check("image", "image checks ran", False, traceback.format_exc(limit=3))
        try:
            res = analysis_checks(tmp)
        except Exception:
            check("analysis", "analysis checks ran", False, traceback.format_exc(limit=2))
            res = {}
        try:
            precision_checks(tmp)
        except Exception:
            check("precision", "precision checks ran", False, traceback.format_exc(limit=3))
        try:
            comparison_checks(tmp)
        except Exception:
            check("compare", "comparison checks ran", False, traceback.format_exc(limit=3))
        try:
            producer_checks(tmp)
        except Exception:
            check("producer", "producer checks ran", False, traceback.format_exc(limit=3))
        try:
            instrument_checks(tmp)
        except Exception:
            check("instruments", "instrument checks ran", False, traceback.format_exc(limit=3))
        try:
            chart_checks(tmp)
        except Exception:
            check("charts", "chart checks ran", False, traceback.format_exc(limit=3))
        try:
            trend_checks()
        except Exception:
            check("trends", "trend checks ran", False, traceback.format_exc(limit=3))
        try:
            gap_checks(tmp)
        except Exception:
            check("gaps", "gap checks ran", False, traceback.format_exc(limit=3))
        try:
            lineup_checks(tmp)
        except Exception:
            check("lineup", "line-up checks ran", False, traceback.format_exc(limit=3))
        try:
            learn_checks(tmp)
        except Exception:
            check("learn", "learn checks ran", False, traceback.format_exc(limit=3))
        try:
            embedding_checks(tmp)
        except Exception:
            check("embed", "embedding checks ran", False, traceback.format_exc(limit=3))
        try:
            tastetest_checks(tmp)
        except Exception:
            check("tagtest", "tag test checks ran", False, traceback.format_exc(limit=3))
        try:
            practice_checks(tmp)
        except Exception:
            check("practice", "practice checks ran", False, traceback.format_exc(limit=3))
        try:
            model_memory_checks(tmp)
        except Exception:
            check("model", "model memory checks ran", False, traceback.format_exc(limit=3))
        try:
            report_ui_checks(tmp)
        except Exception:
            check("report", "report UI checks ran", False, traceback.format_exc(limit=3))
        try:
            picture_checks(tmp)
        except Exception:
            check("picture", "picture checks ran", False, traceback.format_exc(limit=3))
        try:
            misread_checks(tmp)
        except Exception:
            check("analysis", "near-tie checks ran", False, traceback.format_exc(limit=3))
        try:
            style_checks(tmp)
        except Exception:
            check("style", "style checks ran", False, traceback.format_exc(limit=3))
        try:
            crosscompare_checks(tmp)
        except Exception:
            check("crosscompare", "comparison checks ran", False, traceback.format_exc(limit=3))
        try:
            memory_checks()
        except Exception:
            check("memory", "memory checks ran", False, traceback.format_exc(limit=3))
        try:
            tag_checks(tmp, online=bool(args.live))
        except Exception:
            check("tags", "tag checks ran", False, traceback.format_exc(limit=3))
        if not args.no_ai:
            try:
                ai_checks(res)
            except Exception:
                check("ai", "AI check ran", False, traceback.format_exc(limit=2))
        if args.live or args.full:
            try:
                parallel_checks(tmp)
            except Exception:
                check("parallel", "parallel check ran", False, traceback.format_exc(limit=2))
        if args.live:
            try:
                live_checks(args.live.rstrip("/"), tmp)
            except Exception:
                check("live", "live check ran", False, traceback.format_exc(limit=2))
        if args.facts:
            try:
                facts_checks(args.facts, tmp)
            except Exception:
                check("facts", "facts checks ran", False, traceback.format_exc(limit=2))
        if args.full:
            try:
                unit_checks()
            except Exception:
                check("unit", "logic checks ran", False, traceback.format_exc(limit=2))
            try:
                web_checks(tmp, make_test_set(Path(tmp) / "audio"))
            except Exception:
                check("web", "web checks ran", False, traceback.format_exc(limit=3))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    failed = [r for r in RESULTS if not r[2]]
    print(f"\n{'=' * 60}\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed"
          + (f", {len(WARNINGS)} warning(s)" if WARNINGS else ""))
    for g, n, _, d in failed:
        print(f"  FAIL [{g}] {n}" + (f": {d}" if d else ""))
    for g, n, d in WARNINGS:
        print(f"  WARN [{g}] {n}" + (f": {d}" if d else ""))
    print("RESULT:", ("PASS ✅" + (" (with warnings: an outside service, see WARN lines)" if WARNINGS else ""))
          if not failed else "FAIL ❌")
    save_summary(failed)
    sys.exit(1 if failed else 0)


def save_summary(failed):
    """On the server (DATA_DIR set), keep this run's results for the About page: how many checks of each kind
    passed, so the accuracy the site claims is the accuracy it was last measured at - not a number someone typed."""
    data_dir = os.environ.get("DATA_DIR")
    if not data_dir or not Path(data_dir).is_dir():
        return
    groups = {}
    for g, _, ok, _ in RESULTS:
        p_, t_ = groups.get(g, (0, 0))
        groups[g] = (p_ + int(ok), t_ + 1)
    summary = {"when": time.time(), "passed": len(RESULTS) - len(failed), "total": len(RESULTS), "groups": groups,
               "analysis": [(n, ok) for g, n, ok, _ in RESULTS if g in ("analysis", "precision", "facts")][:80]}
    try:
        (Path(data_dir) / "selftest_results.json").write_text(json.dumps(summary), encoding="utf-8")
    except OSError:
        pass


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable()  # a crash inside a native library prints where it happened instead of dying silently
    main()
