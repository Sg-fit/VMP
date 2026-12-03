#!/usr/bin/env python3
"""Practice mode: the musician practises a written song; the app follows the score while they play and reports on
accuracy (the right notes, in time, in tune) and fluency (stops, restarts, hesitations, a steady tempo), take after
take.

The score comes in as MusicXML (from MuseScore, Sibelius, Finale, Dorico, Noteflight), a MIDI file, or the sheet
music the app made from one of the musician's analyses. Everything becomes MusicXML, and Verovio (already used for
the bass sheet) engraves it and says when each note sounds and at what pitch: one source for what's drawn and what's
expected, so the note the page colours is the note that was judged.

Listening happens in the browser (nothing is uploaded while playing): it sends back, for each note it heard, when
it started, its pitch (single notes) and the pitch classes sounding (chords). align() then decides, note by note,
what was played against what was written. The rules, all in one place:

- A heard note matches a written one when its pitch class is the written one (octaves are forgiven: pitch trackers
  often jump an octave), or, for a chord, when it covers at least CHORD_MATCH of the chord's pitch classes.
- Following: the next written note is expected. A heard note that matches it is right. One that doesn't, followed by
  one that does, was an extra note. A heard note that matches one or two notes further on, and the heard notes
  after it carry on from there, means the notes in between were missed. A heard note that matches an EARLIER place
  and the next LOOK_RESTART heard notes carry on from there is a restart. Anything else is a wrong note in place
  of the written one.
- Timing is judged against the musician's own pulse: with the click, against the click (less their own average
  offset, which also holds the device's audio delay); without it, against a line through the right notes either
  side (the note itself left out). Off by more than TIMING_MS is early or late.
- Tuning (single notes): cents from the written pitch, octaves folded; more than TUNING_CENTS is out of tune.
- Fluency, from the gaps between notes against what the score asks at their own tempo: STOP_SEC extra is a stop;
  extra of at least HESITATION_SEC and HESITATION_SHARE of the written gap is a hesitation. A bar played more than
  TEMPO_SHARE slower or faster than their median is where the tempo wandered.
- Hard spots are bars with wrong or missed notes, stops, hesitations or a wandering tempo; across takes, the same
  bar getting cleaner is progress.
"""

import io
import re
import zipfile
from pathlib import Path

CHORD_MATCH = 2 / 3      # a chord counts as played with 2 of its 3 notes (one may be lost in the mix, or left out)
LOOK = 2                 # heard notes that must carry on before a skip ahead is believed
LOOK_RESTART = 3         # ... and before a jump back (a restart) is believed: repeated figures make it easy to fool
PULSE_NEIGHBOURS = 4     # right notes each side that make "their own pulse" when there's no click
TIMING_MS = 60           # about a 32nd note at 120 BPM; below the jitter of live detection it would just be noise
TUNING_CENTS = 25        # a sustained note this far off is heard as out of tune by most listeners
STOP_SEC = 1.0           # extra silence that reads as stopping, not phrasing
HESITATION_SEC = 0.25    # extra time before a note that's heard as a hesitation...
HESITATION_SHARE = 0.5   # ... and at least half again the gap the score asks for
TEMPO_SHARE = 0.15       # a bar this much slower/faster than their own median tempo; well above measuring noise
TEMPO_MIN_BARS = 3       # bars measured before "your usual pace" means anything (with two, the median is the mean)
MAX_SCORE_BYTES = 3_000_000
MAX_EVENTS = 4000        # written notes/chords in one score
MAX_PLAYED = 6000        # heard notes in one take

SHARP = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
SHARP_ALTER = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
FLAT = ["C", "D", "D", "E", "E", "F", "G", "G", "A", "A", "B", "B"]
FLAT_ALTER = [0, -1, 0, -1, 0, 0, -1, 0, -1, 0, -1, 0]
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def note_name(midi):
    return f"{NAMES[int(midi) % 12]}{int(midi) // 12 - 1}"


# ---------------------------------------------------------------- reading a score
class ScoreError(ValueError):
    """A score file that can't be used, with a message for the musician."""


def to_musicxml(data, filename):
    """The uploaded file as MusicXML text: .musicxml/.xml as it is, .mxl unzipped, .mid/.midi converted."""
    name = (filename or "").lower()
    if len(data) > MAX_SCORE_BYTES:
        raise ScoreError("That file is too big for a score (over 3 MB).")
    if name.endswith(".mxl") or data[:2] == b"PK":
        try:
            z = zipfile.ZipFile(io.BytesIO(data))
            container = z.read("META-INF/container.xml").decode("utf-8", "replace")
            root = re.search(r'full-path="([^"]+)"', container)
            return z.read(root.group(1) if root else next(n for n in z.namelist() if n.endswith(".xml")
                                                           and not n.startswith("META-INF"))).decode("utf-8", "replace")
        except (zipfile.BadZipFile, KeyError, StopIteration, AttributeError):
            raise ScoreError("That .mxl file couldn't be opened. Export it again as MusicXML.")
    if name.endswith((".mid", ".midi")) or data[:4] == b"MThd":
        return midi_to_musicxml(data, Path(filename or "Score").stem)
    text = data.decode("utf-8", "replace")
    if "<score-partwise" not in text and "<score-timewise" not in text:
        raise ScoreError("That doesn't look like MusicXML or MIDI. In MuseScore, Sibelius, Finale or Dorico, use "
                         "Export → MusicXML.")
    return text


MAJOR_FIFTHS = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7, "F": -1, "Bb": -2, "Eb": -3,
                "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7}
MINOR_FIFTHS = {"A": 0, "E": 1, "B": 2, "F#": 3, "C#": 4, "G#": 5, "D#": 6, "A#": 7, "D": -1, "G": -2, "C": -3,
                "F": -4, "Bb": -5, "Eb": -6, "Ab": -7}
NOTE_SIXTEENTHS = [(16, "whole", 0), (12, "half", 1), (8, "half", 0), (6, "quarter", 1), (4, "quarter", 0),
                   (3, "eighth", 1), (2, "eighth", 0), (1, "16th", 0)]


def midi_to_musicxml(data, title="Score"):
    """A MIDI file as one part of MusicXML: notes on a 16th-note grid; notes starting together become a chord, each
    lasting until the next starts (a practice score needs the order of notes, not independent voices); rests in the
    gaps; notes across a bar line tied. Tempo, time and key signatures from the file when it has them. Drums
    (channel 10) are left out."""
    import mido
    try:
        mid = mido.MidiFile(file=io.BytesIO(data))
    except Exception:
        raise ScoreError("That MIDI file couldn't be read.")
    tpb = mid.ticks_per_beat or 480
    tempo, beats, beat_type, fifths = 500000, 4, 4, None
    notes, held = [], {}
    for track in mid.tracks:
        t = 0
        for msg in track:
            t += msg.time
            if msg.type == "set_tempo" and tempo == 500000:
                tempo = msg.tempo
            elif msg.type == "time_signature" and (beats, beat_type) == (4, 4):
                beats, beat_type = msg.numerator, msg.denominator
            elif msg.type == "key_signature" and fifths is None:
                k = msg.key
                fifths = MINOR_FIFTHS.get(k[:-1]) if k.endswith("m") else MAJOR_FIFTHS.get(k)
            elif msg.type in ("note_on", "note_off") and getattr(msg, "channel", 0) != 9:
                key = (msg.channel, msg.note)
                if msg.type == "note_on" and msg.velocity > 0:
                    held.setdefault(key, []).append(t)
                elif held.get(key):
                    notes.append((held[key].pop(0), t, msg.note))
    if not notes:
        raise ScoreError("That MIDI file has no notes (drums are left out).")
    grid = tpb / 4
    q = lambda ticks: int(round(ticks / grid))
    starts = {}
    for on, off, pitch in notes:
        s = q(on)
        starts.setdefault(s, {"pitches": set(), "end": s + 1})
        starts[s]["pitches"].add(pitch)
        starts[s]["end"] = max(starts[s]["end"], q(off))
    onsets = sorted(starts)
    fifths = fifths or 0
    bar = int(beats * 16 / beat_type)
    timeline = []  # (start, length, pitches or None for a rest)
    pos = 0
    for i, s in enumerate(onsets):
        if s > pos:
            timeline.append((pos, s - pos, None))
        nxt = onsets[i + 1] if i + 1 < len(onsets) else None
        end = min(starts[s]["end"], nxt) if nxt is not None else starts[s]["end"]
        timeline.append((s, max(1, end - s), sorted(starts[s]["pitches"])[-8:]))
        pos = s + max(1, end - s)
        if nxt is not None and end < nxt:
            timeline.append((end, nxt - end, None))
            pos = nxt
    end_all = -(-pos // bar) * bar
    if pos < end_all:
        timeline.append((pos, end_all - pos, None))
    clef = ("G", 2) if sorted(p for _, _, p in notes)[len(notes) // 2] >= 57 else ("F", 4)
    measures = [[] for _ in range(end_all // bar)]
    for start, length, pitches in timeline:  # split at bar lines, then into written note values
        at, left = start, length
        while left > 0:
            m = at // bar
            take = min(left, (m + 1) * bar - at)
            parts = []
            rest_of = take
            for size, typ, dot in NOTE_SIXTEENTHS:
                while rest_of >= size:
                    parts.append((size, typ, dot))
                    rest_of -= size
            for k, part in enumerate(parts):
                first = at == start and k == 0
                last = left - take == 0 and k == len(parts) - 1
                measures[m].append((part, pitches, not first, not last))
            at += take
            left -= take
    spell = (FLAT, FLAT_ALTER) if fifths < 0 else (SHARP, SHARP_ALTER)
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<score-partwise version="4.0">',
           f'<work><work-title>{_esc(title)}</work-title></work>',
           '<part-list><score-part id="P1"><part-name>Score</part-name></score-part></part-list><part id="P1">']
    for mi, items in enumerate(measures):
        out.append(f'<measure number="{mi + 1}">')
        if mi == 0:
            out.append(f'<attributes><divisions>4</divisions><key><fifths>{fifths}</fifths></key><time><beats>{beats}'
                       f'</beats><beat-type>{beat_type}</beat-type></time><clef><sign>{clef[0]}</sign><line>{clef[1]}'
                       f'</line></clef></attributes>')
            out.append(f'<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit>'
                       f'<per-minute>{round(60_000_000 / tempo)}</per-minute></metronome></direction-type>'
                       f'<sound tempo="{round(60_000_000 / tempo)}"/></direction>')
        for (size, typ, dot), pitches, tie_in, tie_out in items:
            dots = "<dot/>" * dot
            if pitches is None:
                out.append(f'<note><rest/><duration>{size}</duration><type>{typ}</type>{dots}</note>')
                continue
            for j, p in enumerate(pitches):
                step, alter = spell[0][p % 12], spell[1][p % 12]
                ties = (('<tie type="stop"/>' if tie_in else '') + ('<tie type="start"/>' if tie_out else ''))
                tied = (('<tied type="stop"/>' if tie_in else '') + ('<tied type="start"/>' if tie_out else ''))
                out.append(f'<note>{"<chord/>" if j else ""}<pitch><step>{step}</step>'
                           f'{f"<alter>{alter}</alter>" if alter else ""}<octave>{p // 12 - 1}</octave></pitch>'
                           f'<duration>{size}</duration>{ties}<type>{typ}</type>{dots}'
                           f'{f"<notations>{tied}</notations>" if tied else ""}</note>')
        out.append('</measure>')
    out.append('</part></score-partwise>')
    return "\n".join(out)


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _fonts(tk, verovio):
    """Point Verovio at its fonts. It finds them by itself only on the thread that imported it; a web server answers
    each request on its own thread, where loading a score would otherwise fail."""
    import os
    data = os.path.join(os.path.dirname(verovio.__file__), "data")
    if os.path.isdir(data):
        tk.setResourcePath(data)


def prepare(musicxml, width=1500):
    """Engrave the score and list what it asks for. -> {"pages": [svg], "events": [{i, t (ms at the written
    tempo), q (quarter notes from the start), bar (as numbered in the score), ids (the drawn notes), pitches (MIDI),
    dur (ms)}], "tempo", "title", "bars"}. Repeats are played out in order (each time through is its own events,
    pointing at the same drawn notes); the second half of a tied note isn't a new note."""
    import verovio
    tk = verovio.toolkit()
    _fonts(tk, verovio)
    tk.setOptions({"svgViewBox": True, "adjustPageHeight": True, "breaks": "auto", "pageWidth": width,
                   "scale": 50, "header": "none", "footer": "none", "pageMarginTop": 40, "pageMarginBottom": 40})
    if not tk.loadData(musicxml):
        raise ScoreError("That score couldn't be read. Try exporting it again as MusicXML.")
    mei = tk.getMEI()
    tied_on = set(re.findall(r'<tie [^>]*endid="#([^"]+)"', mei))  # the second half of a tie isn't a new note
    for tag in re.findall(r"<note\b[^>]*>", mei):
        nid = re.search(r'xml:id="([^"]+)"', tag)
        if nid and re.search(r'\btie="[mt]"', tag):
            tied_on.add(nid.group(1))
    numbers = dict(re.findall(r'<measure [^>]*?xml:id="([^"]+)"[^>]*?\bn="([^"]+)"', mei))
    numbers.update({k: v for v, k in re.findall(r'<measure [^>]*?\bn="([^"]+)"[^>]*?xml:id="([^"]+)"', mei)})
    base = lambda i: re.sub(r"-rend\d+$", "", i)
    events, bar, tempo = [], "1", None
    for e in tk.renderToTimemap({"includeMeasures": True, "includeRests": False}):
        if e.get("measureOn"):
            bar = numbers.get(base(e["measureOn"]), bar)
        tempo = tempo or e.get("tempo")
        ids = [i for i in e.get("on", []) if base(i) not in tied_on]
        notes = []
        for i in ids:
            v = tk.getMIDIValuesForElement(i) if base(i) == i else tk.getMIDIValuesForElement(base(i))
            if v and v.get("pitch"):
                notes.append((base(i), int(v["pitch"]), int(v.get("duration") or 0)))
        if not notes:
            continue
        events.append({"i": len(events), "t": int(e["tstamp"]), "q": round(float(e["qstamp"]), 4), "bar": str(bar),
                       "ids": [n[0] for n in notes], "pitches": sorted({n[1] for n in notes}),
                       "dur": max(n[2] for n in notes)})
        if len(events) >= MAX_EVENTS:
            break
    if not events:
        raise ScoreError("That score has no notes to play.")
    title = re.search(r"<work-title>([^<]+)</work-title>|<movement-title>([^<]+)</movement-title>", musicxml)
    pages = [_clean_svg(tk.renderToSVG(p)) for p in range(1, tk.getPageCount() + 1)]
    beats = re.search(r"<beats>(\d+)</beats>\s*<beat-type>(\d+)</beat-type>", musicxml)
    return {"pages": pages, "events": events, "tempo": tempo or 120,
            "beats": int(beats.group(1)) if beats else 4, "beat_type": int(beats.group(2)) if beats else 4,
            "title": (title.group(1) or title.group(2)).strip() if title else "",
            "bars": list(dict.fromkeys(e["bar"] for e in events))}


def _clean_svg(svg):
    """Verovio's SVG with anything that could run removed (the score came from someone's file): scripts, event
    handlers, links out. It's drawn into the page as it is."""
    svg = re.sub(r"<script\b.*?</script>", "", svg, flags=re.S | re.I)
    svg = re.sub(r"\son\w+\s*=\s*(\"[^\"]*\"|'[^']*')", "", svg, flags=re.I)
    svg = re.sub(r"(?:xlink:)?href\s*=\s*\"(?!#)[^\"]*\"", "", svg, flags=re.I)
    return re.sub(r"<foreignObject\b.*?</foreignObject>", "", svg, flags=re.S | re.I)


# ---------------------------------------------------------------- following a take
def matches(event, heard):
    """Does a heard note fit a written note or chord? Pitch classes, so an octave slip still counts."""
    want = {p % 12 for p in event["pitches"]}
    pitch = heard.get("pitch")
    got = set(heard.get("pcs") or [])
    if pitch is not None:
        got.add(int(round(pitch)) % 12)
    if len(want) == 1:
        if pitch is not None:
            return int(round(pitch)) % 12 in want
        return bool(heard.get("pcs")) and heard["pcs"][0] % 12 in want  # the strongest class
    return len(want & got) / len(want) >= CHORD_MATCH


def _carries_on(events, played, k, at, n=LOOK_RESTART):
    """How many of the heard notes from `at` match the written notes from `k`, one after another (up to n). A heard
    note that repeats the written note this run just matched is stepped over: the same note heard twice. (Not the
    note before the run: that could be the very note a reading claims was played instead.)"""
    c, j = 0, at
    while c < n and j < len(played) and k + c < len(events):
        if matches(events[k + c], played[j]):
            c += 1
        elif not (c > 0 and matches(events[k + c - 1], played[j])):
            break
        j += 1
    return c


BACK_WINDOW = 200  # a restart goes back somewhere recent, not anywhere in a long score


def align(events, played):
    """Each heard note against the score, in order. -> {"heard": [{kind: right|wrong|extra|missed, event (index)
    or None, restart (bool)}], "restarts": [{at (heard index), from_bar, to_bar, from_event, to_event}]}.

    A heard note that fits the next written note is right. Otherwise each reading is scored by how much of what
    follows it explains (the heard notes after it that carry on, one by one, from where it leaves us):
      wrong:   played instead of the written note: carry on from the next written note;
      extra:   an added note: carry on from the same written note;
      missed:  it's the note one or two further on (1 for itself, plus what carries on), believed when LOOK line up;
      restart: it's a note further back (1 for itself, plus what carries on), believed when LOOK_RESTART line up.
    The reading that explains most wins; on a tie the simpler one: wrong, then extra, then missed, then restart,
    except that the note just played, heard again, is an extra (the same note sounding twice), not a wrong one."""
    played = played[:MAX_PLAYED]
    heard, restarts = [], []
    pos, n = 0, len(events)
    for i, p in enumerate(played):
        if pos < n and matches(events[pos], p):
            heard.append({"kind": "right", "event": pos})
            pos += 1
            continue
        if pos >= n:
            heard.append({"kind": "extra", "event": None})
            continue
        left = len(played) - i
        # the note just played, heard again (a held note re-sounding, or picked up twice): extra, not wrong
        again = pos > 0 and matches(events[pos - 1], p) and heard and heard[-1]["kind"] == "right"             and heard[-1]["event"] == pos - 1
        options = [(_carries_on(events, played, pos + 1, i + 1), 3, 0, "wrong", pos),
                   (_carries_on(events, played, pos, i + 1), 4 if again else 2, 0, "extra", pos)]
        for k in (pos + 1, pos + 2):
            if k < n and matches(events[k], p):
                got = 1 + _carries_on(events, played, k + 1, i + 1)
                if got >= min(LOOK, left):
                    options.append((got, 1, -k, "missed", k))
        for k in range(pos - 1, max(-1, pos - 1 - BACK_WINDOW), -1):
            if matches(events[k], p):
                got = 1 + _carries_on(events, played, k + 1, i + 1)
                if got >= min(LOOK_RESTART, left) and left >= 2:
                    options.append((got, 0, k, "restart", k))  # nearer restarts first on a tie
        _, _, _, kind, k = max(options)
        if kind == "wrong":
            heard.append({"kind": "wrong", "event": pos})
            pos += 1
        elif kind == "extra":
            heard.append({"kind": "extra", "event": None})
        elif kind == "missed":
            heard += [{"kind": "missed", "event": j} for j in range(pos, k)]
            heard.append({"kind": "right", "event": k})
            pos = k + 1
        else:
            restarts.append({"at": i, "from_bar": events[pos]["bar"], "to_bar": events[k]["bar"],
                             "from_event": pos, "to_event": k})
            heard.append({"kind": "right", "event": k, "restart": True})
            pos = k + 1
    return {"heard": heard, "restarts": restarts}


def _fit(points):
    """Least-squares line through (score ms, heard ms) points -> (slope, intercept), or None."""
    if len(points) < 2:
        return None
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in points) / sxx
    return b, my - b * mx


def _median(xs):
    xs = sorted(xs)
    return (xs[len(xs) // 2] + xs[(len(xs) - 1) // 2]) / 2 if xs else None


def judge(prepared, played, click=None, previous=None):
    """The report on one take. prepared: from prepare() (events). played: [{t (ms from the take's start), pitch
    (MIDI, fractional; single notes) or None, pcs (pitch classes sounding, strongest first)}]. click: None, or
    {"start": ms when beat 1 sounded, "scale": tempo as a share of the written one}. previous: earlier reports on
    the same score, newest first. -> marks per written note, totals, fluency, hard spots, progress, suggestions."""
    events = prepared["events"]
    played = sorted((p for p in played if isinstance(p, dict) and isinstance(p.get("t"), (int, float))),
                    key=lambda p: p["t"])[:MAX_PLAYED]
    al = align(events, played)
    marks = {}   # event index -> {"status", "dev", "cents", "heard"}
    # walk the heard list back onto the played list (missed entries don't consume a heard note); placed: the heard
    # notes that landed on the score (right or wrong), in order, with their written note and whether they restarted
    pi = 0
    placed = []
    for h in al["heard"]:
        if h["kind"] == "missed":
            marks[h["event"]] = {"status": "missed"}
            continue
        p = played[pi]
        pi += 1
        if h["kind"] in ("right", "wrong"):
            if h.get("restart"):
                for k in [k for k in marks if k >= h["event"]]:
                    marks.pop(k)  # a fresh attempt from here: the new playing is what counts
            marks[h["event"]] = {"status": h["kind"], "heard": p}
            placed.append((p, h["event"], bool(h.get("restart"))))
    # timing: against the click, or against the line through the last few right notes
    devs = {}
    if click and click.get("scale"):
        raw = {e: p["t"] - (click["start"] + events[e]["t"] / click["scale"]) for p, e, _ in placed
               if marks.get(e, {}).get("status") == "right"}
        offset = _median(list(raw.values())) or 0  # their own steady offset, and the device's audio delay
        devs = {e: d - offset for e, d in raw.items()}
    else:
        # their own pulse: a line through the right notes either side of each one (up to PULSE_NEIGHBOURS each way,
        # never across a restart), the note itself left out so it can't pull the line towards itself
        runs, run = [], []
        for p, e, restart in placed:
            if restart and run:
                runs.append(run)
                run = []
            if marks.get(e, {}).get("status") == "right":
                run.append((events[e]["t"], p["t"], e))
        runs.append(run)
        for run in runs:
            for j, (x, y, e) in enumerate(run):
                near = run[max(0, j - PULSE_NEIGHBOURS):j] + run[j + 1:j + 1 + PULSE_NEIGHBOURS]
                line = _fit([(a, b) for a, b, _ in near]) if len(near) >= 3 else None
                if line:
                    devs[e] = y - (line[0] * x + line[1])
    for e, d in devs.items():
        marks[e]["dev"] = round(d)
        if abs(d) > TIMING_MS:
            marks[e]["timing"] = "early" if d < 0 else "late"
    # tuning (single written notes heard with a pitch)
    for e, m in marks.items():
        p = m.get("heard")
        if m["status"] == "right" and p and p.get("pitch") is not None and len(events[e]["pitches"]) == 1:
            off = (p["pitch"] - events[e]["pitches"][0] + 6) % 12 - 6
            m["cents"] = round(off * 100)
    # their tempo: per bar, how long the right notes took against what's written
    by_bar = {}
    for p, e, _ in placed:
        if marks.get(e, {}).get("status") == "right":
            by_bar.setdefault(events[e]["bar"], []).append((events[e]["t"], p["t"]))
    bar_ratio = {}
    for b, pts in by_bar.items():
        line = _fit(pts)
        if line and pts[-1][0] - pts[0][0] >= 400:  # at least a beat or so of written time to measure over
            bar_ratio[b] = line[0]
    whole = _fit([(events[e]["t"], p["t"]) for p, e, _ in placed if marks.get(e, {}).get("status") == "right"])
    median_ratio = _median(list(bar_ratio.values())) or (whole[0] if whole else 1.0) or 1.0
    # a bar's pace against their usual one: the median bar, which takes at least TEMPO_MIN_BARS to mean anything
    wandered = {b: r / median_ratio for b, r in bar_ratio.items() if abs(r / median_ratio - 1) > TEMPO_SHARE}         if len(bar_ratio) >= TEMPO_MIN_BARS else {}
    # stops and hesitations: the gap before each heard note on the score, against the written gap at their tempo
    stops, hesitations = [], []
    for (p0, e0, _), (p1, e1, restart) in zip(placed, placed[1:]):
        gap = p1["t"] - p0["t"]
        written = (events[e1]["t"] - events[e0]["t"]) * median_ratio if e1 == e0 + 1 and not restart else 0
        extra = (gap - written) / 1000
        if restart or e1 != e0 + 1:
            if gap / 1000 >= STOP_SEC:
                stops.append({"bar": events[e1]["bar"], "event": e1, "sec": round(gap / 1000, 1)})
            continue
        if extra >= STOP_SEC:
            stops.append({"bar": events[e1]["bar"], "event": e1, "sec": round(extra, 1)})
        elif extra >= HESITATION_SEC and extra * 1000 >= HESITATION_SHARE * written:
            hesitations.append({"bar": events[e1]["bar"], "event": e1, "sec": round(extra, 2)})
    # totals over the part they played
    reached = [e for e in marks]
    counted = [e for e in range(0, (max(reached) + 1) if reached else 0)]
    status = lambda e: marks.get(e, {}).get("status", "missed")
    right = sum(1 for e in counted if status(e) == "right")
    timed = [m["dev"] for m in marks.values() if "dev" in m]
    cents = [m["cents"] for m in marks.values() if "cents" in m]
    # hard spots: bars with something to fix
    spots = {}
    for e in counted:
        if status(e) in ("wrong", "missed"):
            spots.setdefault(events[e]["bar"], set()).add("notes")
        if marks.get(e, {}).get("timing"):
            spots.setdefault(events[e]["bar"], set()).add("timing")
    for s in stops:
        spots.setdefault(s["bar"], set()).add("stop")
    for h in hesitations:
        spots.setdefault(h["bar"], set()).add("hesitation")
    for b in wandered:
        spots.setdefault(b, set()).add("tempo")
    for r in al["restarts"]:
        spots.setdefault(r["from_bar"], set()).add("restart")
    order = {b: i for i, b in enumerate(prepared.get("bars") or list(dict.fromkeys(e["bar"] for e in events)))}
    hard = sorted(spots, key=lambda b: order.get(b, 0))
    report = {
        "notes": len(counted), "right": right, "accuracy": round(right / len(counted), 3) if counted else None,
        "wrong": sum(1 for e in counted if status(e) == "wrong"), "missed": sum(1 for e in counted if status(e) == "missed"),
        "extra": sum(1 for h in al["heard"] if h["kind"] == "extra"),
        "reached_bar": events[max(reached)]["bar"] if reached else None, "of_bars": len(order),
        "complete": bool(reached) and max(reached) == len(events) - 1,
        "timing": {"spread_ms": round(_median([abs(d) for d in timed])) if timed else None,
                   "off": sum(1 for m in marks.values() if m.get("timing")), "measured": len(timed),
                   "click": bool(click)},
        "tempo": {"share": round(1 / median_ratio, 3) if median_ratio else None,
                  "wandered": [{"bar": b, "share": round(1 / r, 2)} for b, r in sorted(wandered.items(), key=lambda x: order.get(x[0], 0))]},
        "tuning": {"spread_cents": round(_median([abs(c) for c in cents])) if cents else None,
                   "off": sum(1 for c in cents if abs(c) > TUNING_CENTS), "measured": len(cents)},
        "fluency": {"stops": stops, "restarts": [{k: r[k] for k in ("from_bar", "to_bar")} for r in al["restarts"]],
                    "hesitations": hesitations},
        "hard_bars": [{"bar": b, "why": sorted(spots[b])} for b in hard],
        "marks": {str(e): {k: v for k, v in m.items() if k != "heard"} for e, m in marks.items()},
    }
    report["progress"] = progress(report, previous or [])
    report["suggestions"] = suggestions(report, events)
    return report


def progress(report, previous):
    """This take against the last one on the same score: accuracy and fluency up or down, and which hard bars got
    clean, which are still hard, which are new."""
    if not previous:
        return None
    last = previous[0]
    now_hard = {h["bar"] for h in report["hard_bars"]}
    was_hard = {h["bar"] for h in last.get("hard_bars", [])}
    flu = lambda r: len(r["fluency"]["stops"]) + len(r["fluency"]["restarts"]) + len(r["fluency"]["hesitations"])
    return {"accuracy": round((report["accuracy"] or 0) - (last.get("accuracy") or 0), 3),
            "fluency": flu(last) - flu(report),  # fewer stops, restarts and hesitations: positive
            "cleaner": sorted(was_hard - now_hard, key=_bar_key), "still": sorted(was_hard & now_hard, key=_bar_key),
            "new": sorted(now_hard - was_hard, key=_bar_key), "takes": len(previous) + 1}


def _bar_key(b):
    m = re.match(r"\d+", str(b))
    return (int(m.group()) if m else 0, str(b))


def _bars(bars):
    """Bar labels as short runs: 3, 4, 5, 9 -> 'bars 3-5 and 9'."""
    nums = sorted({int(b) for b in bars if str(b).isdigit()})
    runs, out = [], []
    for n in nums:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    out = [f"{a}" if a == b else f"{a}–{b}" for a, b in runs]
    word = "bar" if len(nums) == 1 else "bars"
    return f"{word} " + (", ".join(out[:-1]) + " and " + out[-1] if len(out) > 1 else out[0]) if out else ""


def suggestions(report, events):
    """Two or three things to try next, most useful first, from what this take showed."""
    out = []
    note_bars = [h["bar"] for h in report["hard_bars"] if "notes" in h["why"]]
    if note_bars:
        out.append({"kind": "notes", "bars": note_bars[:4],
                    "text": f"Wrong or missed notes in {_bars(note_bars[:4])}. Loop that passage slowly (about "
                            f"70% speed) until it's clean three times in a row, then bring the speed up."})
    stop_bars = list(dict.fromkeys([s["bar"] for s in report["fluency"]["stops"]]
                                   + [r["from_bar"] for r in report["fluency"]["restarts"]]))
    if stop_bars:
        out.append({"kind": "stops", "bars": stop_bars[:3],
                    "text": f"You stopped or went back at {_bars(stop_bars[:3])}. Practise the join: start a bar "
                            f"before and play through it, so the hard spot isn't where you start."})
    slow = [w for w in report["tempo"]["wandered"] if w["share"] < 1]
    if slow:
        b = [w["bar"] for w in slow[:3]]
        out.append({"kind": "tempo", "bars": b,
                    "text": f"The tempo dropped in {_bars(b)} (to about {round(100 * min(w['share'] for w in slow))}% "
                            f"of your pace). Set the click to that speed and play the whole piece there, then "
                            f"speed up a little each time."})
    hes = [h["bar"] for h in report["fluency"]["hesitations"]]
    if hes and not stop_bars:
        out.append({"kind": "hesitation", "bars": hes[:3],
                    "text": f"Small hesitations in {_bars(hes[:3])}: look one note ahead there, and play it with "
                            f"the click so the next note comes on time."})
    if report["timing"]["spread_ms"] and report["timing"]["spread_ms"] > TIMING_MS and report["timing"]["measured"] >= 4:
        out.append({"kind": "timing",
                    "text": f"Notes land about {report['timing']['spread_ms']} ms either side of the beat. Practise with "
                            f"the click{'' if report['timing']['click'] else ' on'}, counting out loud through rests."})
    if report["tuning"]["off"] and report["tuning"]["measured"] >= 3:
        out.append({"kind": "tuning",
                    "text": f"{report['tuning']['off']} note{'s' if report['tuning']['off'] != 1 else ''} were more "
                            f"than {TUNING_CENTS} cents out of tune. Check your tuning, then hold those notes against a "
                            f"drone or the tuner."})
    pr = report.get("progress")
    if pr and pr["cleaner"]:
        out.append({"kind": "progress", "bars": pr["cleaner"][:4],
                    "text": f"{_bars(pr['cleaner'][:4]).capitalize()} went clean since your last take."})
    if not out:
        out.append({"kind": "next", "text": "A clean take. Try it a little faster, or from memory."})
    return out[:4]


def summary(report):
    """What a list of takes shows for one take."""
    return {k: report.get(k) for k in ("accuracy", "notes", "right", "reached_bar", "of_bars", "complete")} | {
        "stops": len(report["fluency"]["stops"]), "restarts": len(report["fluency"]["restarts"]),
        "hesitations": len(report["fluency"]["hesitations"]), "hard_bars": report["hard_bars"],
        "timing": report["timing"], "tuning": report["tuning"], "tempo": report["tempo"],
        "fluency": {"stops": report["fluency"]["stops"], "restarts": report["fluency"]["restarts"],
                    "hesitations": report["fluency"]["hesitations"]}}
