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
# Working on passages (session): the musician plays a stretch, goes back, repeats, moves on, starts anywhere.
LOOK_JUMP = 4            # heard notes that must line up, one after another, before "you're now at bar N" is believed
                         # anywhere in the score: one more than a restart needs, as the whole score is searched, not
                         # just the stretch behind; four notes in a row rarely line up by chance outside a repeat
BREAK_SEC = 3.0          # silence that ends an attempt even when the playing carries on afterwards: three times a
                         # stop, long enough to be putting the instrument down or thinking, not a stumble
SAME_PASSAGE = 0.5       # two attempts are at the same passage when they share at least half of what either covers
MIN_ATTEMPT = LOOK_JUMP  # fewer notes than it takes to find your place isn't an attempt at a passage
CLEAN_STREAK = 3         # the usual teacher's rule: clean three times in a row before going faster...
SPEED_UP = 0.05          # ... by a small step (a few BPM, the usual metronome ladder)
SLOW_DOWN = 0.10         # three in a row with mistakes: a bigger step down, to a speed where it can be clean
MAX_SESSION_PLAYED = 12000  # heard notes in one session (about 20 minutes of steady playing)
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
    played = _clean_played(played, MAX_PLAYED)
    al = align(events, played)
    marks, placed = _place(al["heard"], played)
    reached = [e for e in marks]
    counted = list(range(0, (max(reached) + 1) if reached else 0))
    report = _measure(prepared, marks, placed, counted, al["restarts"],
                      sum(1 for h in al["heard"] if h["kind"] == "extra"), click)
    report["reached_bar"] = events[max(reached)]["bar"] if reached else None
    report["complete"] = bool(reached) and max(reached) == len(events) - 1
    report["progress"] = progress(report, previous or [])
    report["suggestions"] = suggestions(report, events)
    return report


def _clean_played(played, limit):
    return sorted((p for p in played if isinstance(p, dict) and isinstance(p.get("t"), (int, float))),
                  key=lambda p: p["t"])[:limit]


def _place(heard, played):
    """Walk an alignment back onto the heard notes (missed entries don't use one up). -> marks {event index:
    {"status", "heard"}}, placed: the heard notes that landed on the score (right or wrong), in order, as (heard
    note, written note, whether it restarted)."""
    marks, placed, pi = {}, [], 0
    for h in heard:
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
    return marks, placed


def _measure(prepared, marks, placed, counted, restarts, extra_notes, click=None):
    """Everything a stretch of playing shows, by the rules at the top: right notes, timing, tuning, tempo, stops and
    hesitations, hard bars, and the marks for each written note. counted: the written notes it's judged on (the
    whole stretch it covered, so a note skipped counts as missed). The same for a take and for each attempt in a
    session, so the two always agree."""
    events = prepared["events"]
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
    measured_ratio = _median(list(bar_ratio.values())) or (whole[0] if whole and whole[0] > 0 else None)
    median_ratio = measured_ratio or 1.0  # gaps are judged at the written tempo when theirs can't be measured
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
    for r in restarts:
        spots.setdefault(r["from_bar"], set()).add("restart")
    order = {b: i for i, b in enumerate(prepared.get("bars") or list(dict.fromkeys(e["bar"] for e in events)))}
    hard = sorted(spots, key=lambda b: order.get(b, 0))
    return {
        "notes": len(counted), "right": right, "accuracy": round(right / len(counted), 3) if counted else None,
        "wrong": sum(1 for e in counted if status(e) == "wrong"), "missed": sum(1 for e in counted if status(e) == "missed"),
        "extra": extra_notes, "of_bars": len(order),
        "timing": {"spread_ms": round(_median([abs(d) for d in timed])) if timed else None,
                   "off": sum(1 for m in marks.values() if m.get("timing")), "measured": len(timed),
                   "click": bool(click)},
        "tempo": {"share": round(1 / measured_ratio, 3) if measured_ratio else None,
                  "wandered": [{"bar": b, "share": round(1 / r, 2)} for b, r in sorted(wandered.items(), key=lambda x: order.get(x[0], 0))]},
        "tuning": {"spread_cents": round(_median([abs(c) for c in cents])) if cents else None,
                   "off": sum(1 for c in cents if abs(c) > TUNING_CENTS), "measured": len(cents)},
        "fluency": {"stops": stops, "restarts": [{k: r[k] for k in ("from_bar", "to_bar")} for r in restarts],
                    "hesitations": hesitations},
        "hard_bars": [{"bar": b, "why": sorted(spots[b])} for b in hard],
        "marks": {str(e): {k: v for k, v in m.items() if k != "heard"} for e, m in marks.items()},
    }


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


# ---------------------------------------------------------------- working on passages (a session)
def _index(events):
    """Pitch class -> the written notes that have it: where a heard note could be, without trying every note."""
    by_pc = {}
    for k, e in enumerate(events):
        for pc in {p % 12 for p in e["pitches"]}:
            by_pc.setdefault(pc, []).append(k)
    return by_pc


def _candidates(events, by_pc, p):
    pcs = set(p.get("pcs") or [])
    if p.get("pitch") is not None:
        pcs.add(int(round(p["pitch"])) % 12)
    return sorted(k for k in {k for pc in pcs for k in by_pc.get(pc, [])} if matches(events[k], p))


def follow(events, played, loop=None):
    """A session's heard notes against the score, when the musician starts anywhere, goes back, skips ahead,
    repeats a passage, stops for a while, or plays things that aren't in the score (tuning up, warming up).
    -> [{"first", "last" (heard indexes, last exclusive), "heard": align()-style entries for played[first:last]}],
    one per run: an unbroken stretch of following the score. Heard notes in no run were off the score.
    loop: (first, last) written note of a passage being looped. On an equally good fit a place inside it wins; a
    run that starts in it ends at its last note (each time round is an attempt); and when not following, a note
    that fits its first note starts a run there: they said that's where they'd start.

    align()'s rules, plus:
    - finding your place: a heard note is where you are when the heard notes after it carry on from there, LOOK_JUMP
      in all; of several such places, the one inside the loop, then the one nearest where you last were, wins.
      The run is then followed backwards too, by the same rules, so an attempt that began with a mistake (before
      four notes in a row lined up) still starts where it began;
    - a jump: a heard note that doesn't fit the next written note may be a jump anywhere (believed by the same rule);
      it competes with align()'s readings (wrong, extra, missed) on how much it explains, and starts a new run;
    - a break: BREAK_SEC of silence ends a run, even when the playing then carries on from the same place;
    - leaving the score: LOOK_JUMP heard notes in a row that no reading carries on from end the run before them;
      they were off the score, not wrong;
    - a run is bounded by notes that fit: it begins at its first and ends at its last. A note at either edge that
      nothing carries on from (a note tried before starting, one played after finishing) can't be told from a
      mistake, so it isn't counted as one: a run's mistakes are the ones with playing that fits on both sides."""
    by_pc = _index(events)
    inside = (lambda k: loop[0] <= k <= loop[1]) if loop else (lambda k: False)
    runs, i, floor, near, target = [], 0, 0, (loop[0] if loop else 0), None
    while i < len(played):
        if target is not None:
            k, target = target, None
        elif loop and matches(events[loop[0]], played[i]):
            k = loop[0]  # with a loop set, they've said where they'll start: no need to prove it
        else:
            found = _find(events, by_pc, played, i, near, inside)
            if found is None:
                i += 1
                continue
            k = found[1]
        heard = [{"kind": "right", "event": k}]
        end, nxt, pos, target = _track(events, by_pc, played, i + 1, k + 1, heard, near, inside, jumps=True,
                                       stop_after=loop[1] if loop and inside(k) else None)
        first = i
        if i > floor and k > 0 and played[i]["t"] - played[i - 1]["t"] < BREAK_SEC * 1000:
            # backwards from where you were found: written notes k-1, k-2, ... against the heard notes before
            back_events = events[k - 1::-1]
            back_played = [dict(p, t=-p["t"]) for p in reversed(played[floor:i])]
            back = []
            used, _, _, _ = _track(back_events, _index(back_events), back_played, 0, 0, back, 0, lambda j: False,
                                   jumps=False)
            while back and back[-1]["kind"] == "extra":  # notes before the first that fits: not part of it
                back.pop()
                used -= 1
            heard = [dict(h, event=None if h["event"] is None else k - 1 - h["event"]) for h in reversed(back)] + heard
            first = i - used
        runs.append({"first": first, "last": end, "heard": heard})
        floor, i, near = end, nxt, max(0, pos - 1)
    for r in runs:  # a run that ends on notes nothing followed: those were off the score too
        while r["heard"] and r["heard"][-1]["kind"] == "extra":
            r["heard"].pop()
            r["last"] -= 1
    return runs


def _find(events, by_pc, played, i, near, inside):
    """Where heard note i is in the score, if the notes after it say so: ((carried, in loop, -distance), written
    note) or None."""
    left = len(played) - i
    best = None
    for k in _candidates(events, by_pc, played[i]):
        got = 1 + _carries_on(events, played, k + 1, i + 1, LOOK_JUMP - 1)
        if got >= min(LOOK_JUMP, left) and left >= 2:
            key = (got, inside(k), -abs(k - near))
            if best is None or key > best[0]:
                best = (key, k)
    return best


def _track(events, by_pc, played, i, pos, heard, near, inside, jumps, stop_after=None):
    """Follow on from heard note i, expecting written note pos, adding to heard, until the run ends: a break, the
    end of the score (or of the loop it started in: stop_after), leaving the score, or (when jumps) a jump.
    -> (where the run ended (heard note, exclusive), the heard note to go on from, the next written note, the
    written note jumped to or None). The two differ when notes before a jump fitted nothing: in neither run."""
    n, unsure = len(events), []
    while i < len(played):
        p = played[i]
        if i > 0 and p["t"] - played[i - 1]["t"] >= BREAK_SEC * 1000:
            break
        if pos >= n or (stop_after is not None and pos > stop_after):
            break
        if matches(events[pos], p):
            heard.append({"kind": "right", "event": pos})
            pos, unsure, i = pos + 1, [], i + 1
            continue
        left = len(played) - i
        again = pos > 0 and matches(events[pos - 1], p) and heard and heard[-1]["kind"] == "right"             and heard[-1]["event"] == pos - 1
        options = [(_carries_on(events, played, pos + 1, i + 1, LOOK_JUMP), 3, 0, "wrong", pos),
                   (_carries_on(events, played, pos, i + 1, LOOK_JUMP), 4 if again else 2, 0, "extra", pos)]
        for k in (pos + 1, pos + 2):
            if k < n and matches(events[k], p):
                got = 1 + _carries_on(events, played, k + 1, i + 1, LOOK_JUMP)
                if got >= min(LOOK, left):
                    options.append((got, 1, -k, "missed", k))
        if jumps:
            jump = _find(events, by_pc, played, i, pos - 1, inside)
            if jump and jump[1] not in (pos, pos + 1, pos + 2):
                options.append((jump[0][0], 0, 0, "jump", jump[1]))
        got, _, _, kind, k = max(options)
        if kind == "jump":
            if unsure:  # notes before the jump that nothing fitted: not part of either run
                at, keep, back = unsure[0]
                del heard[keep:]
                return at, i, back, k
            return i, i, pos, k
        if got == 0 and kind in ("wrong", "extra"):  # nothing after it fits from here: maybe off the score
            unsure.append((i, len(heard), pos))
            if len(unsure) >= LOOK_JUMP:
                at, keep, back = unsure[0]
                del heard[keep:]
                return at, at, back, None
        else:
            unsure = []
        if kind == "wrong":
            heard.append({"kind": "wrong", "event": pos})
            pos += 1
        elif kind == "extra":
            heard.append({"kind": "extra", "event": None})
        else:  # missed
            heard += [{"kind": "missed", "event": j} for j in range(pos, k)]
            heard.append({"kind": "right", "event": k})
            pos = k + 1
        i += 1
    if unsure:  # the run ends with notes nothing after them fits: it ended at the last note that did
        at, keep, back = unsure[0]
        del heard[keep:]
        return at, at, back, None
    return i, i, pos, None


def _bar_state(why):
    """A bar's state from what an attempt showed there: mistakes (wrong or missed notes, a stop, a restart), shaky
    (right notes, but a hesitation, off the beat, or the tempo wandered), else clean."""
    if why & {"notes", "stop", "restart"}:
        return "mistakes"
    return "shaky" if why else "clean"


def _jaccard(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    inter = max(0, hi - lo + 1)
    return inter / ((a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter)


def _round5(pct):
    return int(5 * round(pct / 5))


def tempo_advice(attempts, scale=1.0):
    """After CLEAN_STREAK attempts at a passage: all clean -> a little faster (SPEED_UP); none clean -> slower
    (SLOW_DOWN); a mix -> stay. From the tempo they actually played the last one at (the set speed if it couldn't
    be measured). -> {"kind": "faster"|"slower", "from", "to" (% of the written tempo)} or None. A suggestion only:
    the speed is theirs to set."""
    last = attempts[-CLEAN_STREAK:]
    if len(last) < CLEAN_STREAK:
        return None
    now = round(100 * (last[-1].get("tempo") or scale))
    if all(a["clean"] for a in last):
        return {"kind": "faster", "from": now, "to": max(_round5(now * (1 + SPEED_UP)), _round5(now) + 5)}
    if not any(a["clean"] for a in last):
        return {"kind": "slower", "from": now, "to": max(20, min(_round5(now * (1 - SLOW_DOWN)), _round5(now) - 5))}
    return None


def session(prepared, played, loop=None, scale=1.0, previous=None):
    """The report on a session of working on passages. played: as for judge(), the whole session. loop: (first,
    last) written note of a passage they looped, or None. previous: earlier reports on this score (takes and
    sessions), newest first. -> attempts grouped into passages (each attempt measured exactly as a take is), a map
    of the bars (how often played, how they ended up), what to practise next, and what changed since last time."""
    events = prepared["events"]
    played = _clean_played(played, MAX_SESSION_PLAYED)
    order = {b: i for i, b in enumerate(prepared.get("bars") or list(dict.fromkeys(e["bar"] for e in events)))}
    runs = follow(events, played, loop)
    attempts, on_score = [], 0
    for r in runs:
        notes = played[r["first"]:r["last"]]
        marks, placed = _place(r["heard"], notes)
        on_score += len(notes)
        if len(placed) < MIN_ATTEMPT:
            continue
        lo, hi = min(marks), max(marks)
        m = _measure(prepared, marks, placed, list(range(lo, hi + 1)), [],
                     sum(1 for h in r["heard"] if h["kind"] == "extra"))
        why = {h["bar"]: set(h["why"]) for h in m["hard_bars"]}
        bars = {}
        for e in range(lo, hi + 1):
            bars.setdefault(events[e]["bar"], 0)
            bars[events[e]["bar"]] += 1
        attempts.append({
            "from_event": lo, "to_event": hi, "from_bar": events[lo]["bar"], "to_bar": events[hi]["bar"],
            "t0": notes[0]["t"], "t1": notes[-1]["t"], "notes": m["notes"], "right": m["right"],
            "accuracy": m["accuracy"], "wrong": m["wrong"], "missed": m["missed"],
            "stops": len(m["fluency"]["stops"]), "hesitations": len(m["fluency"]["hesitations"]),
            "tempo": m["tempo"]["share"], "clean": not (m["wrong"] or m["missed"] or m["fluency"]["stops"]),
            "bars": {b: _bar_state(why.get(b, set())) for b in bars}, "weight": bars,
            "marks": m["marks"]})
    # passages: attempts at mostly the same stretch, in the order first played
    passages = []
    for a in attempts:
        span = (a["from_event"], a["to_event"])
        best = max(passages, key=lambda ps: _jaccard(span, ps["core"]), default=None)
        if best is None or _jaccard(span, best["core"]) < SAME_PASSAGE:
            best = {"attempts": []}
            passages.append(best)
        best["attempts"].append(a)
        best["core"] = (int(_median([x["from_event"] for x in best["attempts"]])),
                        int(_median([x["to_event"] for x in best["attempts"]])))
    out_passages = []
    for ps in passages:
        at = ps["attempts"]
        lo, hi = ps["core"]
        streak = 0
        for a in reversed(at):
            if not a["clean"]:
                break
            streak += 1
        clean_tempos = [a["tempo"] for a in at if a["clean"] and a["tempo"]]
        out_passages.append({
            "from_bar": events[lo]["bar"], "to_bar": events[hi]["bar"], "from_event": lo, "to_event": hi,
            "times": len(at), "sec": round(sum(a["t1"] - a["t0"] for a in at) / 1000, 1),
            "first": {k: at[0][k] for k in ("accuracy", "tempo", "clean", "stops", "hesitations")},
            "last": {k: at[-1][k] for k in ("accuracy", "tempo", "clean", "stops", "hesitations")},
            "clean_streak": streak, "clean_times": sum(1 for a in at if a["clean"]),
            "best_clean_tempo": max(clean_tempos) if clean_tempos else None,
            "attempts": [{k: a[k] for k in ("from_bar", "to_bar", "accuracy", "tempo", "clean", "stops",
                                            "hesitations", "wrong", "missed")} for a in at],
            "advice": tempo_advice(at, scale)})
    # the map: every bar played, how often, how long, and how it was the last time
    bar_map = {}
    for a in attempts:
        dur = (a["t1"] - a["t0"]) / 1000
        total = sum(a["weight"].values()) or 1
        for b, state in a["bars"].items():
            cell = bar_map.setdefault(b, {"times": 0, "sec": 0.0, "first": state, "last": state, "mistakes": 0})
            cell["times"] += 1
            cell["sec"] += dur * a["weight"][b] / total
            cell["last"] = state
            cell["mistakes"] += state == "mistakes"
    for cell in bar_map.values():
        cell["sec"] = round(cell["sec"], 1)
    report = {
        "kind": "session", "minutes": round((played[-1]["t"] - played[0]["t"]) / 60000, 1) if played else 0,
        "seconds": round((played[-1]["t"] - played[0]["t"]) / 1000) if played else 0,
        "heard": len(played), "off_score": len(played) - on_score, "attempts": len(attempts),
        "passages": out_passages, "map": bar_map, "of_bars": len(order),
        "played_bars": sorted(bar_map, key=lambda b: order.get(b, 0)),
        "loop": {"from_bar": events[loop[0]]["bar"], "to_bar": events[loop[1]]["bar"]} if loop else None,
        "marks": attempts[-1]["marks"] if attempts else {},
        "last_marks": _last_marks(attempts)}
    report["since"] = since(report, prepared, previous or [])
    report["next"] = next_steps(report, prepared)
    return report


def _last_marks(attempts):
    """Each written note as it was the last time it was played in the session."""
    out = {}
    for a in attempts:
        out.update(a["marks"])
    return out


def bar_states(report, prepared):
    """{bar: "clean"|"shaky"|"mistakes"} for the bars a report covered: how each ended a session, or how each went
    in a take (the bars up to where it reached)."""
    if report.get("kind") == "session":
        return {b: c["last"] for b, c in (report.get("map") or {}).items()}
    bars = prepared.get("bars") or []
    reached = report.get("reached_bar")
    if reached not in bars:
        return {}
    why = {h["bar"]: set(h["why"]) for h in report.get("hard_bars") or []}
    return {b: _bar_state(why.get(b, set())) for b in bars[:bars.index(reached) + 1]}


def since(report, prepared, previous):
    """Against the last time this score was practised (a session or a take): bars that ended clean today but
    didn't then, bars still with mistakes, bars that got worse; and for each passage worked on both times, the
    fastest clean attempt then and now."""
    if not previous:
        return None
    last = previous[0]
    then, now = bar_states(last, prepared), bar_states(report, prepared)
    rank = {"clean": 0, "shaky": 1, "mistakes": 2}
    order = {b: i for i, b in enumerate(prepared.get("bars") or [])}
    key = lambda b: order.get(b, 0)
    both = [b for b in now if b in then]
    out = {"when": last.get("created"), "kind": last.get("kind") or "take",
           "better": sorted([b for b in both if rank[now[b]] < rank[then[b]]], key=key),
           "still": sorted([b for b in both if now[b] == "mistakes" and then[b] == "mistakes"], key=key),
           "worse": sorted([b for b in both if rank[now[b]] > rank[then[b]]], key=key), "passages": []}
    for old in [r for r in previous if r.get("kind") == "session"][:1]:
        for ps in report["passages"]:
            match = max(old.get("passages") or [], default=None,
                        key=lambda o: _jaccard((ps["from_event"], ps["to_event"]), (o["from_event"], o["to_event"])))
            if match and _jaccard((ps["from_event"], ps["to_event"]), (match["from_event"], match["to_event"])) >= SAME_PASSAGE:
                out["passages"].append({"from_bar": ps["from_bar"], "to_bar": ps["to_bar"],
                                        "then": match.get("best_clean_tempo"), "now": ps["best_clean_tempo"],
                                        "then_clean": match.get("clean_times", 0), "now_clean": ps["clean_times"]})
    return out


def _runs_of(bars, order):
    """Bar labels in score order, grouped into runs of neighbours: [["5", "6"], ["9"]]."""
    out = []
    for b in sorted(bars, key=lambda b: order.get(b, 0)):
        if out and order.get(b, -9) == order.get(out[-1][-1], -9) + 1:
            out[-1].append(b)
        else:
            out.append([b])
    return out


def _span(run):
    return f"bar {run[0]}" if len(run) == 1 else f"bars {run[0]}–{run[-1]}"


def next_steps(report, prepared):
    """What to practise next, most useful first: bars that still had mistakes the last time they were played (the
    ones that had them most often first), with the passage's tempo advice; bars still shaky; bars not played at all
    today; and when everything played ended clean, a run-through."""
    order = {b: i for i, b in enumerate(prepared.get("bars") or [])}
    m = report["map"]
    out = []
    bad = [b for b, c in m.items() if c["last"] == "mistakes"]
    for run in sorted(_runs_of(bad, order), key=lambda r: -max(m[b]["mistakes"] for b in r))[:3]:
        ps = next((p for p in report["passages"] if any(order.get(p["from_bar"], 0) <= order.get(b, 0) <= order.get(p["to_bar"], 0) for b in run)), None)
        adv = ps and ps["advice"]
        tip = (f" Try it at {adv['to']}% of the written tempo." if adv and adv["kind"] == "slower" else
               " Slow it down until it's clean three times in a row.")
        out.append({"kind": "mistakes", "bars": run,
                    "text": f"{_span(run).capitalize()} still had mistakes the last time you played {'it' if len(run) == 1 else 'them'}.{tip}"})
    for ps in report["passages"]:
        adv = ps["advice"]
        if adv and adv["kind"] == "faster":
            out.append({"kind": "faster", "bars": [ps["from_bar"], ps["to_bar"]],
                        "text": f"Bars {ps['from_bar']}–{ps['to_bar']} were clean {CLEAN_STREAK} times in a row at "
                                f"{adv['from']}%. Next time, try {adv['to']}%."})
    shaky = [b for b, c in m.items() if c["last"] == "shaky"]
    for run in _runs_of(shaky, order)[:2]:
        out.append({"kind": "shaky", "bars": run,
                    "text": f"{_span(run).capitalize()}: the right notes, but not quite smooth yet (a hesitation or "
                            f"off the beat). Play them with the click, starting a bar before."})
    skipped = [b for b in prepared.get("bars") or [] if b not in m]
    if m and skipped:
        runs = _runs_of(skipped, order)
        out.append({"kind": "skipped", "bars": skipped,
                    "text": "Not played today: " + ", ".join(_span(r) for r in runs[:4])
                            + (" and more" if len(runs) > 4 else "") + "."})
    if m and not bad and not shaky:
        out.append({"kind": "runthrough",
                    "text": "Everything you played ended clean. Put it together: play it through as a run-through."})
    if not m:
        out.append({"kind": "none", "text": "We couldn't follow you in the score this time. Check the microphone "
                                            "level moves when you play, and that this is the score you're playing."})
    return out[:5]
