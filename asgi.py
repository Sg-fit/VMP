"""One server for both halves of the app.

    /            the analyzer (Flask, app.py): upload a track, get the report
    /compose/    the composer (FastAPI, compose/api/main.py): LMM writes, continues and arranges MIDI
    /bridge/render   POST a MIDI file, get back a WAV (midi_render.py) and the instruments it used

The composer's "Analyze this" button renders its MIDI through /bridge/render and posts the WAV to the analyzer's
own /analyze form, so a generated piece gets exactly the same report as an uploaded recording.

Run:
    uvicorn asgi:app --port 8000          (one worker: the analyzer keeps its job queue in this process)
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

from a2wsgi import WSGIMiddleware
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.routing import Mount, Route

HERE = Path(__file__).resolve().parent
COMPOSE = HERE / "compose"
# The composer imports its own packages (api, lmm, data, eval) from its folder. Appended, not prepended, so the
# analyzer's flat modules (style.py, ...) always win a name clash.
if str(COMPOSE) not in sys.path:
    sys.path.append(str(COMPOSE))

# The composer keeps its history and style uploads beside the analyzer's data unless told otherwise.
_data = Path(os.environ.get("DATA_DIR", "jobs"))   # the analyzer's own default
os.environ.setdefault("LMM_DB", str(_data / "lmm" / "history.db"))
os.environ.setdefault("LMM_STYLE_WORKDIR", str(_data / "lmm" / "style_uploads"))
# Both apps sign a cookie named "session" by default; give the composer its own so neither logs the other out.
os.environ.setdefault("LMM_SESSION_COOKIE", "lmm_session")
# The composer looks for its checkpoint relative to its own folder (compose/out/...).

import midi_render  # noqa: E402
from app import app as analyzer  # noqa: E402

MAX_MIDI_BYTES = 2 * 1024 * 1024


def _load_composer():
    """The composer needs torch. Without it the analyzer still runs and /compose/ says why."""
    try:
        from api.main import app as composer
        return composer, None
    except ImportError as e:
        return None, str(e)


composer, composer_error = _load_composer()


async def render_midi(request: Request):
    form = await request.form()
    up = form.get("midi")
    if up is None or not hasattr(up, "read"):
        return JSONResponse({"error": "send the MIDI file as the form field 'midi'"}, status_code=400)
    data = await up.read(MAX_MIDI_BYTES + 1)
    if len(data) > MAX_MIDI_BYTES:
        return JSONResponse({"error": "that MIDI file is over 2 MB"}, status_code=413)
    try:
        wav, info = midi_render.render(data)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return Response(wav, media_type="audio/wav", headers={"X-Render-Info": json.dumps(info),
                                                          "Cache-Control": "no-store"})


async def composer_missing(request: Request):
    return JSONResponse({"error": "the composer isn't available on this server", "detail": composer_error},
                        status_code=503)


routes = [
    Route("/bridge/render", render_midi, methods=["POST"]),
    Route("/compose", lambda request: RedirectResponse("/compose/", status_code=308)),
    Mount("/compose", app=composer) if composer is not None else Route("/compose/{rest:path}", composer_missing),
    Mount("/", app=WSGIMiddleware(analyzer)),
]



@contextlib.asynccontextmanager
async def lifespan(_app):
    """A mounted app's own startup doesn't run by itself; the composer's loads the model and its history db."""
    if composer is None:
        yield
        return
    async with composer.router.lifespan_context(composer):
        yield


app = Starlette(routes=routes, lifespan=lifespan)
