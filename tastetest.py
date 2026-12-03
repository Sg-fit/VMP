#!/usr/bin/env python3
"""The tag test on "Find music": the musician listens to short clips and picks the words that fit each one best,
in order. Their picks become their own tags, in their own ranking, and those tags (with a short questionnaire)
find music for them.

Why a test, rather than asking for genres: people describe music they hear far more reliably than they name
genres they like. Picking the best 3 of 8 words for a clip is quick, and the order carries how strongly each fits.
Words are always shown with what they mean, so nobody has to know the jargon.

Clips come from one of three places, by who is taking the test:
- "own": sections of the musician's own saved recordings (signed in, with recordings). Nothing new is stored: the
  page plays the musician's own file from a start to an end time.
- "pool": open-licence clips in DATA_DIR/clips/pool, listed in its manifest.json with each clip's licence, artist,
  title and source. Only Creative Commons licences that allow sharing are accepted (add_pool checks). Credited on
  the page.
- "generated": computer-generated examples made by the self-test's synthesizers (no rights issues), so the test
  works before any pool is set up. The page says they're generated.

Scoring: a word picked first scores 3, second 2, third 1; its score is what it earned over the most it could have
earned in the clips it was shown with (0-1). The last clip repeats the first, which measures how consistent the
picks are (shared words in the two picks, over the words picked).

Sending the test to other people: a link (accounts.create_test_link) freezes one deck, so everyone hears the same
clips with the same words. compare() lays their answers side by side with the same scoring, added up over people;
csv_rows() gives one row per person for a spreadsheet.

Usage
    python tastetest.py --add-pool <folder of audio> <manifest.csv>
      manifest.csv columns: file, title, artist, licence, source_url (one row per track). A 15-second clip is cut
      from the middle of each track whose licence is allowed; the rest are skipped and listed.
"""

import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

# The words. Each: category, a plain definition, and the tag it searches (MusicBrainz/Last.fm/Bandcamp spelling).
# Moods and sound words describe any music; styles name families of it. 8 words a clip: 3 mood, 3 sound, 2 style.
WORDS = {
    # mood: how it feels
    "calm": ("mood", "Still and unhurried; nothing pushes you along.", "calm"),
    "melancholic": ("mood", "Sad in a reflective, bittersweet way, rather than in despair.", "melancholic"),
    "uplifting": ("mood", "Lifts you up: hopeful, rising, warm.", "uplifting"),
    "dark": ("mood", "Shadowy and tense: low, minor, ominous colours.", "dark"),
    "dreamy": ("mood", "Soft-edged and floating, like a half-remembered scene.", "dreamy"),
    "energetic": ("mood", "Full of drive and movement; hard to sit still to.", "energetic"),
    "playful": ("mood", "Light, bouncy and a bit cheeky.", "playful"),
    "romantic": ("mood", "Tender and intimate, about closeness.", "romantic"),
    "nostalgic": ("mood", "Makes you think of the past; a little wistful.", "nostalgic"),
    "aggressive": ("mood", "Forceful and confrontational: hard hits, harsh sounds.", "aggressive"),
    "epic": ("mood", "Big and dramatic, building to grand moments.", "epic"),
    "groovy": ("mood", "The rhythm makes you want to move: a locked-in feel.", "groovy"),
    # sound: what it's made of and how it's recorded
    "acoustic": ("sound", "Real instruments played in a room, little electronic sound.", "acoustic"),
    "electronic": ("sound", "Built from synthesizers, drum machines and samples.", "electronic"),
    "warm": ("sound", "Full in the low-mids, soft highs; nothing sharp.", "warm"),
    "bright": ("sound", "Lots of high frequencies: crisp, sparkling, clear.", "bright"),
    "lo-fi": ("sound", "Deliberately rough recording: hiss, wobble, muffled edges.", "lo-fi"),
    "lush": ("sound", "Many layers blended into a rich, full wash of sound.", "lush"),
    "sparse": ("sound", "Few parts with space around each one.", "minimalist"),
    "heavy": ("sound", "Thick, loud and weighty, with distorted guitars or deep bass.", "heavy"),
    "atmospheric": ("sound", "More about texture and space than tune or beat.", "atmospheric"),
    "instrumental": ("sound", "No singing.", "instrumental"),
    "raw": ("sound", "Unpolished and direct, as if played live.", "raw"),
    "orchestral": ("sound", "Strings, brass and woodwind, as in an orchestra or a film score.", "orchestral"),
    # style: families of music
    "blues": ("style", "Built on the blues form and its bent, 'blue' notes; guitar-led.", "blues"),
    "jazz": ("style", "Swing, rich chords and improvisation.", "jazz"),
    "folk": ("style", "Song-led, often acoustic, rooted in tradition.", "folk"),
    "indie rock": ("style", "Guitar band music outside the mainstream sound.", "indie rock"),
    "pop": ("style", "Catchy, tightly made songs built around a chorus.", "pop"),
    "soul": ("style", "Expressive singing over warm, gospel-rooted grooves.", "soul"),
    "hip hop": ("style", "Rhythm and rapping over beats built from samples or drum machines.", "hip hop"),
    "house": ("style", "Four-on-the-floor dance music, around 120-128 BPM.", "house"),
    "ambient": ("style", "Slow, beatless soundscapes to sit inside rather than follow.", "ambient"),
    "trip hop": ("style", "Slow, moody beats with dark samples and atmosphere.", "trip hop"),
    "classical": ("style", "Written art music for orchestra, choir or solo instruments.", "classical"),
    "metal": ("style", "Loud, fast, heavily distorted guitars and powerful drums.", "metal"),
    "shoegaze": ("style", "Walls of blurred, effect-soaked guitars with buried vocals.", "shoegaze"),
    "funk": ("style", "Tight, syncopated grooves led by bass and rhythm guitar.", "funk"),
    "country": ("style", "Story songs with twang: steel guitar, fiddle, acoustic guitar.", "country"),
    "lo-fi hip hop": ("style", "Relaxed, dusty beats with jazzy chords, made to study or relax to.", "lo-fi hip hop"),
}
PER_CLIP = {"mood": 3, "sound": 3, "style": 2}
PICKS = 3                          # the best words a clip can get, in order
RANK_POINTS = (3, 2, 1)            # first, second, third
CLIP_SEC = 15
CLIPS = 6                          # clips per test (plus the repeat of the first, for consistency)
ALLOWED_LICENCES = {"CC0", "CC-BY", "CC-BY-SA", "CC-BY-NC", "CC-BY-NC-SA"}  # sharing allowed; ND/all-rights: no
GENERATED_VERSION = 1


def clips_dir():
    return Path(os.environ.get("DATA_DIR", Path(__file__).with_name("jobs"))) / "clips"


# ---------------------------------------------------------------- clip sources
GENERATED = [  # (id, what it is) - made once by generated_clip()
    ("blues", "solo guitar blues"), ("pop", "a pop band"), ("house", "a house track"),
    ("orchestral", "slow strings"), ("waltz", "a soft waltz"), ("dance", "an energetic dance track"),
    ("ballad", "a quiet minor ballad"), ("funk", "a bass-led groove"),
]


def generated_clip(cid):
    """Path to a generated example clip (made on first use, from the self-test's synthesizers)."""
    import numpy as np
    import selftest as st
    d = clips_dir() / f"generated-{GENERATED_VERSION}"
    path = d / f"{cid}.wav"
    if path.exists():
        return path
    make = {"blues": lambda: st.guitar_blues(),
            "pop": lambda: st.song([("G", ""), ("D", ""), ("E", "m"), ("C", "")], 100, 4, loops=4),
            "house": lambda: st.electronic_track(),
            "orchestral": lambda: st.orchestral_track(),
            "waltz": lambda: st.song([("A", ""), ("E", "7"), ("A", ""), ("D", "")], 120, 3, loops=3, drums=False,
                                     waltz=True, soft=True),
            "dance": lambda: st.dance_track(),
            "ballad": lambda: st.song([("A", "m"), ("F", ""), ("C", ""), ("G", "")], 70, 4, loops=3, drums=False,
                                      soft=True),
            "funk": lambda: st.bassline_song()}
    if cid not in make:
        raise KeyError(cid)
    y = np.asarray(make[cid](), dtype=np.float32)
    y = y.mean(axis=0) if y.ndim == 2 else y  # stereo (channels, samples) -> mono
    start = min(len(y) // 4, max(0, len(y) - CLIP_SEC * st.SR))
    d.mkdir(parents=True, exist_ok=True)
    st.write(path, y[start:start + CLIP_SEC * st.SR])
    return path


def pool():
    """The open-licence clips: [{id, file, title, artist, licence, source_url}] (only allowed licences)."""
    try:
        rows = json.loads((clips_dir() / "pool" / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [r for r in rows if r.get("licence") in ALLOWED_LICENCES and (clips_dir() / "pool" / r["file"]).is_file()]


def own_clips(recs, per_rec=2):
    """Sections of the musician's own recordings: two 15-second stretches of each (at a quarter and two thirds of
    the part that counts), newest recordings first. recs: accounts.recordings() rows."""
    out = []
    for r in recs:
        start0 = float(r.get("trim_start") or 0)
        end0 = float(r.get("trim_end") or r.get("duration") or 0)
        length = end0 - start0
        if length < CLIP_SEC:
            if length >= 6:  # a short sketch: the whole of it
                out.append({"id": f"rec{r['id']}@{start0:.1f}", "rec": r["id"], "start": round(start0, 1),
                            "end": round(end0, 1), "title": r.get("title") or "Your recording"})
            continue
        for at in (0.25, 0.66)[:per_rec]:
            s = start0 + at * (length - CLIP_SEC)
            out.append({"id": f"rec{r['id']}@{s:.1f}", "rec": r["id"], "start": round(s, 1), "end": round(s + CLIP_SEC, 1),
                        "title": r.get("title") or "Your recording"})
    return out


def top_up(real, generated):
    """Generated examples to add to real clips, only as many as a whole test still needs (none once the pool has
    CLIPS clips or more): real music first, always."""
    return list(generated)[:max(0, CLIPS - len(real))]


# ---------------------------------------------------------------- the deck
def deck(source, clips, seed):
    """The test: up to CLIPS clips, each with 8 words (3 mood, 3 sound, 2 style), then the first clip again.
    Words rotate so as many as possible get shown, and each clip's words are shuffled. The same source, clips and
    seed always give the same deck, so the server can check the answers it gets back."""
    rng = random.Random(f"{source}|{seed}")
    clips = list(clips)
    rng.shuffle(clips)
    clips = clips[:CLIPS]
    by_cat = {c: [w for w, v in WORDS.items() if v[0] == c] for c in PER_CLIP}
    for ws in by_cat.values():
        rng.shuffle(ws)
    shown = {w: 0 for w in WORDS}
    steps = []
    for clip in clips:
        words = []
        for cat, n in PER_CLIP.items():
            words += sorted(by_cat[cat], key=lambda w: (shown[w], by_cat[cat].index(w)))[:n]
        for w in words:
            shown[w] += 1
        rng.shuffle(words)
        steps.append({"clip": clip, "words": words})
    if steps:  # the repeat, words in a new order: how consistent are the picks?
        again = list(steps[0]["words"])
        rng.shuffle(again)
        steps.append({"clip": steps[0]["clip"], "words": again, "repeat": True})
    return steps


def clean_answers(steps, answers):
    """The answers as sent by the page -> [[word, ...], ...] per step, keeping only words that step showed, at most
    PICKS, each once, in the order picked. Anything else is ignored."""
    out = []
    for i, step in enumerate(steps):
        got = answers[i] if isinstance(answers, list) and i < len(answers) and isinstance(answers[i], list) else []
        picks = []
        for w in got:
            if isinstance(w, str) and w in step["words"] and w not in picks:
                picks.append(w)
        out.append(picks[:PICKS])
    return out


def _points(steps, picks):
    """Points each word earned (3/2/1 by rank), the most it could have earned (3 for each clip that showed it), and
    how many clips it was picked for. score() and compare() both count from here, so one person scores the same
    alone as in a group."""
    earned, possible, picked = {}, {}, {}
    for step, got in zip(steps, picks):
        for w in step["words"]:
            possible[w] = possible.get(w, 0) + RANK_POINTS[0]
        for rank, w in enumerate(got):
            earned[w] = earned.get(w, 0) + RANK_POINTS[rank]
            picked[w] = picked.get(w, 0) + 1
    return earned, possible, picked


def score(steps, picks):
    """Word scores from the picks: points earned over the most the word could have earned in the clips that showed
    it (0-1), the repeat included. -> {"words": [{word, category, score, shown, picked}], "consistency": 0-1 or
    None, "answered": clips with at least one pick}."""
    earned, possible, picked = _points(steps, picks)
    words = [{"word": w, "category": WORDS[w][0], "score": round(earned.get(w, 0) / possible[w], 3),
              "shown": possible[w] // RANK_POINTS[0], "picked": picked.get(w, 0)} for w in possible]
    words.sort(key=lambda x: (-x["score"], -x["picked"], x["word"]))
    consistency = None
    if len(steps) > 1 and steps[-1].get("repeat") and picks[0] and picks[-1]:
        a, b = set(picks[0]), set(picks[-1])
        consistency = round(len(a & b) / len(a | b), 2)
    return {"words": words, "consistency": consistency, "answered": sum(1 for p in picks if p)}


CLIP_KEYS = ("id", "title", "file", "artist", "licence", "source_url")


def frozen(steps):
    """A deck as a link keeps it: each clip by what it is (not where it plays from), its words, and the repeat flag.
    A sent test must not change when the pool does, or people's answers couldn't be laid side by side."""
    return [{"clip": {k: s["clip"][k] for k in CLIP_KEYS if s["clip"].get(k) is not None}, "words": list(s["words"]),
             **({"repeat": True} if s.get("repeat") else {})} for s in steps]


def compare(steps, all_picks):
    """Everyone's answers to one fixed test, side by side. all_picks: one clean_answers() list per person.
    -> {"people": who answered at least one clip, "words": pooled scores (the same rule as score(): points
    earned over points possible, added up over those people) with how many people picked each word at least once,
    "clips": per clip (not the repeat), each picked word with how many people picked it and, when one word leads,
    the share of people who picked it (None on a tie at the top), "consistency": the mean of everyone's repeat-clip overlap, with how many it's from}."""
    answered = [p for p in all_picks if any(p)]  # nothing picked: nothing to say about the words
    earned, possible, people = {}, {}, {}
    cons = []
    for picks in answered:
        e, p, k = _points(steps, picks)
        for w in p:
            possible[w] = possible.get(w, 0) + p[w]
            earned[w] = earned.get(w, 0) + e.get(w, 0)
            if k.get(w):
                people[w] = people.get(w, 0) + 1
        c = score(steps, picks)["consistency"]
        if c is not None:
            cons.append(c)
    words = [{"word": w, "category": WORDS[w][0], "score": round(earned[w] / possible[w], 3),
              "people": people.get(w, 0)} for w in possible]
    words.sort(key=lambda x: (-x["score"], -x["people"], x["word"]))
    clips = []
    for i, step in enumerate(steps):
        if step.get("repeat"):
            continue
        took = [p[i] for p in answered if i < len(p) and p[i]]
        counts = {}
        for got in took:
            for w in got:
                counts[w] = counts.get(w, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], step["words"].index(kv[0])))
        # agreement only when one word leads: with a tie at the top, no word stands for the clip
        leads = bool(ranked) and (len(ranked) == 1 or ranked[0][1] > ranked[1][1])
        clips.append({"clip": step["clip"], "answered": len(took), "words": ranked,
                      "agree": round(ranked[0][1] / len(took), 2) if took and leads else None})
    return {"people": len(answered), "words": words, "clips": clips,
            "consistency": round(sum(cons) / len(cons), 2) if cons else None, "consistency_from": len(cons)}


def csv_rows(steps, responses):
    """One row per person: who and when, their picks for each clip in order (best first), how steady they were on
    the repeat, and their answers to the questions. responses: [{"name", "created", "picks", "q"}]."""
    head = ["name", "when (UTC)"]
    head += [f"clip {i + 1}{' (repeat)' if s.get('repeat') else ''}: {s['clip'].get('title', '')}"
             for i, s in enumerate(steps)]
    head += ["consistency", "styles", "playlist", "favourite musicians", "instrument", "roles", "where they find music",
             "want"]
    rows = [head]
    for r in responses:
        picks, q = clean_answers(steps, r["picks"]), r["q"]
        res = score(steps, picks)
        rows.append([r.get("name") or "", time.strftime("%Y-%m-%d %H:%M", time.gmtime(r["created"]))]
                    + [" > ".join(p) for p in picks]
                    + ["" if res["consistency"] is None else res["consistency"], q.get("styles", ""),
                       q.get("playlist", ""), "; ".join(q.get("favourites", [])), q.get("instrument", ""),
                       "; ".join(ROLES.get(x, x) for x in q.get("roles", [])),
                       "; ".join(q.get("platforms", [])), WANTS.get(q.get("want"), "")])
    return rows


def taste_tags(result, want="more"):
    """The test's words -> the tags to search, by what the musician wants right now:
    "more": their top words; "new": the words they liked but didn't put first (near their taste, not on it);
    "both": the top word and the next ones. Only words with a score above zero; the search spelling (WORDS)."""
    liked = [w for w in result["words"] if w["score"] > 0]
    if want == "new":
        chosen = liked[2:6] or liked[:4]
    elif want == "both":
        chosen = liked[:1] + liked[2:5]
    else:
        chosen = liked[:4]
    return [{"tag": WORDS[w["word"]][2], "word": w["word"], "category": w["category"], "score": w["score"]}
            for w in chosen]


# ---------------------------------------------------------------- the questionnaire
ROLES = {"listen": "Mostly listen", "play": "Play an instrument", "sing": "Sing", "produce": "Produce or make beats",
         "write": "Write songs"}
PLATFORMS = {"Spotify": "Spotify", "YouTube": "YouTube", "Bandcamp": "Bandcamp", "SoundCloud": "SoundCloud",
             "Apple Music": "Apple Music", "radio": "Radio", "friends": "Friends"}
WANTS = {"more": "More of what I love", "new": "Something new for me", "both": "A bit of both"}


def clean_questionnaire(form):
    """The questionnaire's answers, checked and trimmed. form: a dict-like with .get / .getlist."""
    def text(k, n):
        return " ".join(str(form.get(k) or "").split())[:n]
    favs = [f.strip() for f in str(form.get("favourites") or "").replace(";", "\n").replace(",", "\n").splitlines()]
    getlist = getattr(form, "getlist", lambda k: form.get(k) or [])
    return {"styles": text("styles", 300), "playlist": text("playlist", 500),
            "favourites": list(dict.fromkeys(f for f in favs if 1 < len(f) <= 80))[:8],
            "instrument": text("instrument", 60),
            "roles": [r for r in getlist("roles") if r in ROLES],
            "platforms": [p for p in getlist("platforms") if p in PLATFORMS],
            "want": form.get("want") if form.get("want") in WANTS else "more"}


# ---------------------------------------------------------------- building the pool (server, once)
def add_pool(folder, manifest_csv):
    """Cut a 15-second clip from the middle of each listed track whose licence allows sharing; write
    clips/pool/manifest.json. Returns (added, skipped with reasons)."""
    import librosa
    import soundfile as sf
    out = clips_dir() / "pool"
    out.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    with open(manifest_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lic = (r.get("licence") or "").strip().upper().replace(" ", "-")
            src = Path(folder) / (r.get("file") or "")
            if lic not in ALLOWED_LICENCES:
                skipped.append((r.get("file"), f"licence {lic or 'missing'} doesn't allow sharing"))
                continue
            if not src.is_file() or not r.get("artist") or not r.get("title"):
                skipped.append((r.get("file"), "file, artist or title missing"))
                continue
            y, sr = librosa.load(str(src), sr=22050, mono=True)
            mid = max(0, len(y) // 2 - CLIP_SEC * sr // 2)
            name = hashlib.sha1(src.name.encode()).hexdigest()[:12] + ".ogg"
            sf.write(str(out / name), y[mid:mid + CLIP_SEC * sr], sr, format="OGG", subtype="VORBIS")
            rows.append({"id": name[:12], "file": name, "title": r["title"][:120], "artist": r["artist"][:120],
                         "licence": lic, "source_url": (r.get("source_url") or "")[:300]})
    (out / "manifest.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows, skipped


if __name__ == "__main__":
    if sys.argv[1:2] == ["--add-pool"] and len(sys.argv) == 4:
        added, skipped = add_pool(sys.argv[2], sys.argv[3])
        print(f"{len(added)} clips added to {clips_dir() / 'pool'}")
        for f, why in skipped:
            print(f"  skipped {f}: {why}")
    else:
        print(__doc__)
