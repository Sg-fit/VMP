"""Tests for the combined app: the MIDI -> audio bridge and the one server that hosts both halves.

    pip install -r requirements.txt pytest
    pytest tests/

The analyzer's own, much larger check is still `python selftest.py`.
"""

import io
import json
import os
import sys
import tempfile
import wave
from pathlib import Path

import mido
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="vmp-test-"))

import midi_render  # noqa: E402

BPM = 100
LOOP = [("Am", 57, (0, 3, 7)), ("F", 53, (0, 4, 7)), ("C", 48, (0, 4, 7)), ("G", 55, (0, 4, 7))]


def song_midi(loops=2, drums=True) -> bytes:
    """Piano chords Am-F-C-G, a bass on each beat and a kick/snare/hat groove, at 100 BPM."""
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM)))
    tr.append(mido.Message("program_change", program=0, channel=0))
    tr.append(mido.Message("program_change", program=33, channel=1))
    ev = []
    for bar, (_, root, shape) in enumerate(LOOP * loops):
        b = bar * 4 * 480
        for iv in shape:
            ev += [(b, 1, 0, root + 12 + iv), (b + 4 * 480 - 10, 0, 0, root + 12 + iv)]
        for beat in range(4):
            t = b + beat * 480
            ev += [(t, 1, 1, root - 12), (t + 400, 0, 1, root - 12)]
            if drums:
                d = 36 if beat % 2 == 0 else 38
                ev += [(t, 1, 9, d), (t + 100, 0, 9, d), (t + 240, 1, 9, 42), (t + 300, 0, 9, 42)]
    ev.sort()
    last = 0
    for t, on, ch, p in ev:
        tr.append(mido.Message("note_on" if on else "note_off", note=p, velocity=90 if on else 0, channel=ch,
                               time=t - last))
        last = t
    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()


# ---------------------------------------------------------------- the renderer

def test_render_makes_a_wav_of_the_right_length():
    wav, info = midi_render.render(song_midi())
    with wave.open(io.BytesIO(wav)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, midi_render.SR)
        seconds = w.getnframes() / w.getframerate()
    music = 8 * 4 * 60 / BPM                       # 8 bars of 4/4
    assert music < seconds <= music + midi_render.TAIL + 0.1
    assert info["notes"] == 8 * 3 + 8 * 4 + 8 * 4 * 2
    assert set(info["instruments"]) == {"piano", "bass", "drums"}


def test_render_rejects_files_without_notes():
    with pytest.raises(ValueError):
        midi_render.render(b"not a midi file")
    empty = io.BytesIO()
    m = mido.MidiFile()
    m.tracks.append(mido.MidiTrack())
    m.save(file=empty)
    with pytest.raises(ValueError):
        midi_render.render(empty.getvalue())


def test_every_program_maps_to_an_analyzer_instrument():
    import musicanalyze as ma
    for program in range(128):
        assert midi_render.gm_instrument(program) in ma.INSTRUMENT_INFO, program
    assert "drums" in ma.INSTRUMENT_INFO


def test_analyzer_hears_the_rendered_music(tmp_path):
    """The point of the bridge: the analysis of the audio matches what the MIDI says."""
    import musicanalyze as ma
    wav, _ = midi_render.render(song_midi(loops=3))
    path = tmp_path / "song.wav"
    path.write_bytes(wav)
    r = ma.analyze(str(path))
    assert {"Am", "F", "C", "G"} <= {c["chord"] for c in r["chords_used"]}
    assert r["key"] in ("C major", "A minor")
    assert abs(float(r["tempo_bpm"]) - BPM) / BPM < 0.05
    assert r["drums"]["present"]


# ---------------------------------------------------------------- the combined server

@pytest.fixture(scope="module")
def client():
    from starlette.testclient import TestClient
    import asgi
    if asgi.composer is None:
        pytest.skip(f"composer not importable here: {asgi.composer_error}")
    with TestClient(asgi.app) as c:           # `with` runs startup, so the composer's own startup runs too
        yield c


def test_both_halves_answer(client):
    assert client.get("/health").status_code == 200                       # analyzer (Flask)
    h = client.get("/compose/health")                                    # composer (FastAPI)
    assert h.status_code == 200 and "ok" in h.json()
    assert client.get("/compose", follow_redirects=False).headers["location"] == "/compose/"
    page = client.get("/compose/")
    assert page.status_code == 200 and 'src="js/app.js"' in page.text
    js = client.get("/compose/js/app.js")
    assert js.status_code == 200 and "analyzeMidi" in js.text
    assert client.get("/").status_code == 200


def test_cookies_dont_clash(client):
    client.get("/compose/history")
    assert "lmm_session" in client.cookies          # the composer's own cookie
    client.get("/")                                 # the analyzer sets "session"; the composer's must survive it
    assert "lmm_session" in client.cookies


def test_bridge_render_endpoint(client):
    r = client.post("/bridge/render", files={"midi": ("song.mid", song_midi(), "audio/midi")})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    info = json.loads(r.headers["x-render-info"])
    assert set(info["instruments"]) == {"piano", "bass", "drums"}
    bad = client.post("/bridge/render", files={"midi": ("x.mid", b"nope", "audio/midi")})
    assert bad.status_code == 400 and "error" in bad.json()
    assert client.post("/bridge/render", data={}).status_code == 400


def test_generated_piece_goes_through_the_analyzer_form(client):
    """What the "Analyze this" button does: render, then post to /analyze, which redirects to the job page."""
    r = client.post("/bridge/render", files={"midi": ("song.mid", song_midi(), "audio/midi")})
    info = json.loads(r.headers["x-render-info"])
    a = client.post("/analyze", files={"tracks": ("song.wav", r.content, "audio/wav")},
                    data={"instruments": info["instruments"]}, follow_redirects=False)
    assert a.status_code in (302, 303) and "/jobs/" in a.headers["location"]


def test_model_output_reaches_the_analyzer(client):
    """With a model loaded (python compose/scripts/run_demo.py makes a tiny one): generate -> render -> analyze."""
    if not client.get("/compose/health").json().get("ok"):
        pytest.skip("no composer model on this machine; run compose/scripts/run_demo.py to make one")
    g = client.post("/compose/generate", json={"tags": {}, "max_new_tokens": 200})
    assert g.status_code == 200, g.text[:300]
    r = client.post("/bridge/render", files={"midi": ("new.mid", g.content, "audio/midi")})
    assert r.status_code == 200, r.text[:300]
    a = client.post("/analyze", files={"tracks": ("new.wav", r.content, "audio/wav")}, follow_redirects=False)
    assert a.status_code in (302, 303)
