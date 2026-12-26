"""Turn a MIDI file into audio the analyzer can read.

The composer (compose/, the LMM model) writes MIDI; the analyzer (musicanalyze.py) listens to audio. This module
is the bridge between them: a small additive synthesizer, no SoundFont and no extra install (numpy and mido are
already requirements). It is not meant to sound like a real piano. It is meant to keep what the analysis measures
honest: the right pitches at the right times, a bass that sits low, and drums that sound like drums (noise-like
snare and hats that move apart from the kick, which is what instruments.verdict looks for).

    wav_bytes, info = render(open("song.mid", "rb").read())
    info == {"seconds": 31.5, "notes": 212, "instruments": ["piano", "bass", "drums"]}

`info["instruments"]` uses the analyzer's own instrument ids (musicanalyze.INSTRUMENT_INFO), so the web page can
pass them to /analyze as the musician's line-up.
"""

from __future__ import annotations

import io
import wave

import mido
import numpy as np

SR = 22050
MAX_SECONDS = 600          # longer pieces are cut, so one request can't fill memory
TAIL = 1.5                 # seconds of release after the last note
DRUM_CHANNEL = 9           # General MIDI channel 10


def gm_instrument(program: int) -> str:
    """The analyzer's instrument id for a General MIDI program number (0-127)."""
    p = int(program) % 128
    exact = {24: "classical_guitar", 25: "acoustic_guitar", 32: "upright_bass", 38: "synth_bass", 39: "synth_bass",
             40: "violin", 41: "viola", 42: "cello", 43: "upright_bass", 46: "harp", 56: "trumpet", 57: "trombone",
             71: "clarinet", 73: "flute", 105: "banjo", 22: "harmonica", 21: "accordion", 4: "electric_piano",
             5: "electric_piano", 52: "backing_vocals", 53: "backing_vocals", 54: "backing_vocals"}
    if p in exact:
        return exact[p]
    block = ["piano", "mallets", "organ", "electric_guitar", "bass", "strings", "strings", "winds",
             "saxophone", "flute", "synth_lead", "synth_pad", "synth", "guitar", "percussion", "synth"][p // 8]
    if block == "saxophone" and p >= 68:
        return "winds"
    return block


# How each family sounds: (harmonic amplitudes, attack s, decay time-constant s or None to sustain)
_VOICES = {
    "keys":    ((1.0, 0.5, 0.25, 0.12, 0.06), 0.005, 1.1),
    "guitar":  ((1.0, 0.6, 0.35, 0.2, 0.1), 0.003, 0.8),
    "bass":    ((1.0, 0.45, 0.15), 0.01, 0.9),
    "strings": ((1.0, 0.55, 0.4, 0.3, 0.2, 0.12), 0.08, None),
    "winds":   ((1.0, 0.7, 0.45, 0.25, 0.12), 0.05, None),
    "synth":   ((1.0, 0.5, 0.33, 0.25, 0.2, 0.17, 0.14, 0.12), 0.01, None),   # saw-like
    "voice":   ((1.0, 0.4, 0.2), 0.06, None),
}


def _family(inst: str) -> str:
    if inst in ("bass", "upright_bass", "synth_bass"):
        return "bass"
    if inst == "harp":
        return "guitar"      # plucked
    if inst in ("violin", "viola", "cello", "strings"):
        return "strings"
    if inst in ("trumpet", "trombone", "saxophone", "clarinet", "flute", "winds", "harmonica", "accordion"):
        return "winds"
    if inst.startswith("synth") or inst == "sampler":
        return "synth"
    if inst in ("backing_vocals", "voice"):
        return "voice"
    if "guitar" in inst or inst in ("banjo", "mandolin", "ukulele", "guitar"):
        return "guitar"
    return "keys"


def read_notes(data: bytes):
    """Notes as (start s, end s, pitch, velocity 0-1, channel, program), with tempo changes applied."""
    mid = mido.MidiFile(file=io.BytesIO(data))
    t, programs, held, notes = 0.0, {}, {}, []
    for msg in mid:                      # iterating a MidiFile yields messages with .time in seconds
        t += msg.time
        if t > MAX_SECONDS:
            break
        if msg.type == "program_change":
            programs[msg.channel] = msg.program
        elif msg.type == "note_on" and msg.velocity > 0:
            held.setdefault((msg.channel, msg.note), []).append((t, msg.velocity))
        elif msg.type in ("note_off", "note_on"):
            starts = held.get((msg.channel, msg.note))
            if starts:
                s, v = starts.pop(0)
                notes.append((s, max(t, s + 0.03), msg.note, v / 127, msg.channel, programs.get(msg.channel, 0)))
    for (ch, pitch), starts in held.items():   # notes never switched off end where the music ends
        for s, v in starts:
            notes.append((s, min(t, MAX_SECONDS), pitch, v / 127, ch, programs.get(ch, 0)))
    notes = [n for n in notes if n[1] > n[0]]
    notes.sort()
    return notes


def _tone(freq, dur, amp, voice):
    harmonics, attack, decay = voice
    n = max(1, int((dur + (0.25 if decay is None else 0.6)) * SR))
    t = np.arange(n) / SR
    y = np.zeros(n)
    for k, a in enumerate(harmonics, start=1):
        if freq * k < SR / 2:
            y += a * np.sin(2 * np.pi * freq * k * t)
    env = np.minimum(1.0, t / attack) if attack > 0 else np.ones(n)
    if decay is not None:
        env *= np.exp(-t / decay)
    release = t > dur
    env[release] *= np.exp(-(t[release] - dur) / 0.08)
    return amp * y * env / sum(harmonics)


def _drum(pitch, amp, rng):
    if pitch in (35, 36):                                   # kick: a falling sine
        n = int(0.35 * SR)
        t = np.arange(n) / SR
        f = 50 + 90 * np.exp(-t / 0.03)
        return amp * 1.2 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.12)
    if pitch in (42, 44, 46, 51, 53, 59):                   # hats and rides: bright, short noise
        n = int((0.35 if pitch == 46 else 0.08) * SR)
        t = np.arange(n) / SR
        noise = np.diff(rng.standard_normal(n + 1))         # differencing tilts it bright
        return amp * 0.35 * noise * np.exp(-t / (0.12 if pitch == 46 else 0.025))
    n = int(0.25 * SR)                                      # snare, claps, toms, crashes: noise plus body
    t = np.arange(n) / SR
    body = 0.5 * np.sin(2 * np.pi * 190 * t) if pitch in (37, 38, 39, 40) else 0.6 * np.sin(2 * np.pi * (80 + 4 * (pitch - 41)) * t)
    return amp * 0.8 * (body + 0.7 * rng.standard_normal(n)) * np.exp(-t / 0.07)


def render(data: bytes):
    """MIDI bytes -> (16-bit mono WAV bytes, info). Raises ValueError when the file has no notes."""
    try:
        notes = read_notes(data)
    except Exception as e:  # mido raises several kinds for a damaged file
        raise ValueError(f"not a readable MIDI file ({e.__class__.__name__})") from None
    if not notes:
        raise ValueError("the MIDI file has no notes")
    end = min(MAX_SECONDS, max(n[1] for n in notes)) + TAIL
    out = np.zeros(int(end * SR) + SR)
    rng = np.random.default_rng(0)
    used = []
    for s, e, pitch, vel, ch, prog in notes:
        if ch == DRUM_CHANNEL:
            sig, inst = _drum(pitch, vel, rng), "drums"
        else:
            inst = gm_instrument(prog)
            sig = _tone(440.0 * 2 ** ((pitch - 69) / 12), e - s, vel * 0.6, _VOICES[_family(inst)])
        i = int(s * SR)
        sig = sig[: len(out) - i]
        out[i:i + len(sig)] += sig
        if inst not in used:
            used.append(inst)
    out = out[: int(end * SR)]
    peak = float(np.max(np.abs(out))) or 1.0
    pcm = (out / peak * 0.89 * 32767).astype("<i2")          # about -1 dBFS
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return buf.getvalue(), {"seconds": round(end, 2), "notes": len(notes), "instruments": used}


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        sys.exit("usage: python midi_render.py in.mid out.wav")
    wav, info = render(open(sys.argv[1], "rb").read())
    open(sys.argv[2], "wb").write(wav)
    print(info)
