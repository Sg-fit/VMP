#!/usr/bin/env python3
"""Web front-end for the Music Inspiration Analyzer.

Upload tracks in the browser, watch progress, read the report, download MIDI sketches.

Run locally:  python app.py                      -> http://localhost:8000
Production:   gunicorn -w 1 --threads 4 -b 0.0.0.0:8000 --timeout 120 app:app

Use ONE gunicorn worker: analysis jobs run in a background thread inside the process.

Environment variables (all optional):
  NVIDIA_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY   enable the AI brainstorm
  SECRET_KEY       signs the sign-in cookie (default: a random key kept in DATA_DIR/.secret_key)
  UPLOADS_PER_HOUR max uploads per visitor per hour (default 30)
  DATA_DIR         where jobs are stored (default ./jobs)
  MAX_UPLOAD_MB    max total upload size per request (default 95; Cloudflare free plan caps at 100)
  MAX_FILES        max tracks per job (default 10)
  JOB_TTL_HOURS    delete finished jobs after this long (default 24)
  JOB_TIMEOUT_MIN  stop a job that runs longer than this (default 30)
"""

import html
import io
import hashlib
import json
import os
import secrets
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import markdown
from flask.sessions import SecureCookieSessionInterface
from flask import (Flask, Response, abort, jsonify, redirect, render_template, request, send_file,
                   send_file, send_from_directory, session, url_for)
from werkzeug.utils import secure_filename

import accounts
import charts
import crosscompare
import demos
import connect
import icons
import learn
import lexicon
import trends
import memory
import musicanalyze as ma
import style
from job_runner import read_status, write_status

DATA_DIR = Path(os.environ.get("DATA_DIR", "jobs"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", 95))
MAX_FILES = int(os.environ.get("MAX_FILES", 10))
JOB_TTL_HOURS = float(os.environ.get("JOB_TTL_HOURS", 24))
JOB_TIMEOUT_MIN = float(os.environ.get("JOB_TIMEOUT_MIN", 30))
UPLOADS_PER_HOUR = int(os.environ.get("UPLOADS_PER_HOUR", 30))
JOB_ID = re.compile(r"^[0-9a-f]{32}$")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _secret_key():
    """The key that signs the sign-in cookie. Kept in the data volume, so people stay signed in across
    restarts and redeploys."""
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    f = DATA_DIR / ".secret_key"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text().strip()


app.secret_key = _secret_key()
app.config.update(SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_HTTPONLY=True,
                  PERMANENT_SESSION_LIFETIME=30 * 24 * 3600)


def _https():
    """Did this visit come over https? Directly, or through the proxy in front (Cloudflare and nginx say so in
    X-Forwarded-Proto). Inside the server, the deploy's self-test talks plain http to the app."""
    return request.is_secure or request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip() == "https"


class _SessionCookies(SecureCookieSessionInterface):
    """The sign-in cookie is marked Secure whenever the visit is over https, so a browser never sends it over plain
    http; on plain http (the self-test inside the server, a local run) it still works."""
    def get_cookie_secure(self, app):
        return _https()


app.session_interface = _SessionCookies()
accounts.init(DATA_DIR / "users.db")

LLM, LLM_LABEL = ma.make_llm()
job_queue = queue.Queue()


# ---------------------------------------------------------------- job storage (one folder per job)

def _browser_id(create=False):
    """This browser's private id (a random value in the signed session cookie), hashed: it's what a temporary result
    is tied to, so only the browser that made it can open it. None until this browser has started an analysis."""
    v = session.get("visitor")
    if not v and create:
        v = session["visitor"] = secrets.token_hex(16)
        session.permanent = True
    return hashlib.sha256(v.encode()).hexdigest()[:32] if v else None


def is_creator(job_id, st=None):
    """The person this result belongs to: the signed-in owner of a saved analysis, or the browser that started a
    temporary one."""
    owner = accounts.owner_of(job_id)
    if owner is not None:
        return owner == session.get("uid")
    st = st if st is not None else read_status(DATA_DIR / job_id)
    return bool(st.get("visitor")) and st["visitor"] == _browser_id()


def get_job_dir(job_id):
    """The job's folder, for the person it belongs to (404 for everyone else, so its existence isn't revealed):
    a saved analysis opens for its owner, a temporary one for the browser that started it. A demo, or a result its
    owner chose to share by link, opens for anyone with the link."""
    if not can_open(job_id):
        abort(404)
    return DATA_DIR / job_id


def can_open(job_id):
    """May this visitor open this result? Its owner (saved) or the browser that made it (temporary), or anyone when
    it's a demo or its owner shared it by link."""
    if not JOB_ID.match(job_id or ""):
        return False
    d = DATA_DIR / job_id
    if not d.is_dir():
        return False
    st = read_status(d)
    if st.get("unreadable"):
        return False  # never open a result whose owner we can't check
    if st.get("demo") or st.get("shared"):
        return True
    owner = accounts.owner_of(job_id)
    if owner is not None:
        # its owner, someone in a group its owner shared it with, or anyone when it's posted in the community
        return (owner == session.get("uid") or accounts.in_group_with_share(session.get("uid"), job_id)
                or accounts.in_community(job_id))
    # results from before the browser rule have no visitor and keep working by link until they expire
    return not st.get("visitor") or st["visitor"] == _browser_id()


def tracks_of(job_id):
    """[(index, result)] of a result's own tracks (songs it was compared with and failed files left out)."""
    try:
        results = json.loads((DATA_DIR / job_id / "output" / "music_results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [(i, r) for i, r in enumerate(results) if r.get("role") != "reference" and "error" not in r]


def purge_job(d):
    """Delete a result's folder and the cached analyses made from its audio (derived data: keys, chords, ...)."""
    cache = Path(os.environ.get("MUSIC_CACHE_DIR") or DATA_DIR / "cache")
    for f in (d / "output").glob("*.json") if (d / "output").is_dir() else []:  # musician and tag results alike
        try:
            for keys in re.findall(r'"cache_keys":\s*\[([^\]]*)\]', f.read_text(encoding="utf-8")):
                for key in re.findall(r'"([\w\-]+)"', keys):
                    (cache / f"{key}.pkl").unlink(missing_ok=True)
        except OSError:
            pass
    shutil.rmtree(d, ignore_errors=True)


def cleanup_old_jobs():
    """Delete temporary results after JOB_TTL_HOURS. Analyses saved to someone's history are kept."""
    cutoff = time.time() - JOB_TTL_HOURS * 3600
    keep = accounts.saved_job_ids() | {demos.job_id(s, ma.CODE_VERSION) for s in demos.DEMOS}  # current demos stay
    for d in DATA_DIR.iterdir():
        if d.is_dir() and JOB_ID.match(d.name) and d.name not in keep:
            s = read_status(d)
            # counted from when it was made: sharing or other later changes don't extend a result's life
            if s.get("state") not in ("queued", "running") and (s.get("created") or s.get("updated", 0)) < cutoff:
                purge_job(d)


def fail_interrupted_jobs():
    """Jobs left queued/running by a previous process will never finish — mark them failed."""
    for d in DATA_DIR.iterdir():
        if d.is_dir() and JOB_ID.match(d.name) and read_status(d).get("state") in ("queued", "running"):
            write_status(d, state="error", message="The server restarted before we could finish. Sorry about that. Please upload it again.")
            for sub in ("input", "reference"):
                shutil.rmtree(d / sub, ignore_errors=True)


class Runner:
    """One long-lived analysis worker process (job_runner.py --serve).

    It warms up once at start-up, then runs jobs one after another, so uploads don't pay the
    ~15 s start-up cost each time. If it crashes, runs out of memory or a job takes too long,
    it is killed and replaced; only that job fails."""

    def __init__(self):
        self.proc, self.lines, self.last_exit = None, queue.Queue(), None

    def ensure_started(self):
        if self.proc and self.proc.poll() is None:
            return
        runner = Path(__file__).with_name("job_runner.py")
        # Low priority and single-threaded maths libraries keep the site (and anything else on the
        # server) responsive while a job runs.
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "NUMBA_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
        # No preexec_fn: running Python code between fork and exec is unsafe in a multi-threaded server
        # (gunicorn threads) and crashed the worker with SIGSEGV. The worker lowers its own priority.
        self.proc = subprocess.Popen([sys.executable, str(runner), "--serve"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, env=env)
        self.lines = queue.Queue()
        proc, lines = self.proc, self.lines
        threading.Thread(target=lambda: [lines.put(l.strip()) for l in proc.stdout] + [lines.put(None)],
                         daemon=True).start()

    def run(self, job_dir, timeout):
        """Send a job and wait for it. Returns None on success, or an error message."""
        self.ensure_started()
        try:
            self.proc.stdin.write(str(job_dir) + "\n")
            self.proc.stdin.flush()
        except OSError:
            self.proc.kill()
            return "Something stopped the analysis partway through. Please try again."
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                self.proc.kill()  # stuck: replace the worker, fail only this job
                return (f"The analysis took longer than {JOB_TIMEOUT_MIN:.0f} minutes and was stopped. "
                        "Try fewer or shorter tracks.")
            if line is None:  # the worker died mid-job
                code = self.proc.wait()
                self.last_exit = code
                if code in (-9, 137):
                    return ("The server ran out of memory partway through. Try fewer tracks at once, or "
                            "shorter ones.")
                if code in (-11, 139):
                    return ("One of the audio libraries we use crashed (a segmentation fault). Please try again. "
                            "If it keeps happening with this file, try exporting it as mp3 or wav.")
                return f"The analysis process stopped unexpectedly (exit code {code})."
            if line == f"@@done {job_dir}":
                return None


runner = Runner()


def worker():
    try:
        runner.ensure_started()  # warm up now, before the first upload arrives
    except Exception:
        app.logger.exception("could not start the analysis worker")
    while True:
        job_id = job_queue.get()
        d = DATA_DIR / job_id
        try:
            write_status(d, state="running", message="Starting…")
            problem = runner.run(d, JOB_TIMEOUT_MIN * 60)
            crashed = problem and runner.last_exit not in (None, -9, 137) and "longer than" not in problem
            if crashed and read_status(d).get("state") != "done":
                # A native crash can be a one-off: retry once in a fresh worker before giving up.
                where = read_status(d).get("message", "")
                app.logger.error("job %s crashed (%s) while: %s - retrying once", job_id, runner.last_exit, where)
                write_status(d, state="running", message="That didn't work the first time, so we're trying again…")
                runner.last_exit = None
                problem2 = runner.run(d, JOB_TIMEOUT_MIN * 60)
                if problem2:
                    problem = (f"{problem2} It happened twice, while: {where}. "
                               "Please send the server log (docker compose logs --tail 150) so it can be fixed.")
                else:
                    problem = None
            if problem:
                app.logger.error("job %s failed: %s", job_id, problem)
                if read_status(d).get("state") == "done":  # analysis already shown; only the AI part was lost
                    write_status(d, ai_pending=False, message="We couldn't get the AI ideas this time.")
                else:
                    write_status(d, state="error", message=problem)
        except Exception as e:  # never let one bad job kill the worker thread
            app.logger.exception("job %s failed", job_id)
            write_status(d, state="error", message=f"Something went wrong during the analysis: {str(e)[:300]}")
        finally:
            for sub in ("input", "reference"):  # don't keep uploaded audio
                shutil.rmtree(d / sub, ignore_errors=True)
            job_queue.task_done()


fail_interrupted_jobs()
threading.Thread(target=worker, daemon=True).start()


# ---------------------------------------------------------------- accounts

@app.get("/health")
def health():
    """For deploy checks and monitoring: reveals nothing private."""
    alive = bool(runner.proc and runner.proc.poll() is None)
    return jsonify(status="ok", version=ma.CODE_VERSION, worker_running=alive, ai_configured=bool(LLM),
                   jobs_waiting=job_queue.qsize())


def current_user():
    uid = session.get("uid")
    return accounts.get_user(uid) if uid else None


INTRO_COOKIE = "intro_seen"


def _intro_seen(user):
    """Has this visitor closed the "what the app can't do" notice? Remembered per account (any device) when
    signed in, otherwise by a cookie on this browser. Closing it before signing in carries over to the account."""
    cookie = request.cookies.get(INTRO_COOKIE) == "1"
    if user and cookie and not user.get("seen_intro"):
        accounts.mark_intro_seen(user["id"])
    return cookie or bool(user and user.get("seen_intro"))


@app.context_processor
def inject_user():
    user = current_user()
    rest = [(k, v) for k, v in request.args.items(multi=True) if k != "view"]
    here = request.path + ("?" + urlencode(rest) if rest else "")  # where the switch brings you back to
    return {"user": user, "glossary": ma.GLOSSARY, "show_intro": not _intro_seen(user), "view": _view(),
            "here_without_view": here, "theory_index": lexicon.index()}


VIEWS = ("pro", "learn", "practice", "community")


def _view():
    """Professional analysis (with Your style), the educational view, practice first (the home page is your scores,
    an analysis leads with what to practise from it), or the community first (the home page is the posts, an
    analysis leads with sharing it): ?view= on a link wins (so a teacher can send a Learn link), else this
    browser's choice from the switch at the top, else Pro."""
    v = request.args.get("view")
    return v if v in VIEWS else session.get("view") if session.get("view") in VIEWS else "pro"


@app.post("/view")
def set_view():
    """The Pro / Learn / Practice / Community switch at the top of every page."""
    v = request.form.get("view")
    if v in VIEWS:
        session["view"] = v
        session.permanent = True
    return redirect(_safe_next())


@app.post("/intro/seen")
def intro_seen():
    user = current_user()
    if user:
        accounts.mark_intro_seen(user["id"])
    resp = Response(status=204)
    resp.set_cookie(INTRO_COOKIE, "1", max_age=365 * 24 * 3600, samesite="Lax", httponly=True, secure=_https())
    return resp


app.jinja_env.globals.update(charts=charts, camelot_names=ma.CAMELOT_NAMES, icon=icons.icon, term=lexicon.find)


# unreleased music: community posts are for the site's members to read, not for search engines
PRIVATE_PATHS = ("/jobs/", "/history", "/profile", "/memory", "/account", "/style", "/recordings", "/groups",
                 "/community", "/t/", "/find/test/links", "/practice")  # /t/: a sent test is for the people it was sent to


@app.after_request
def privacy_headers(resp):
    """Unreleased music stays private: results and personal pages are never indexed or kept in shared caches, no
    page can be framed by another site, and a result's address never leaks to a site it links to."""
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    # the microphone for this site only (recording, practice); never for anything it embeds
    resp.headers.setdefault("Permissions-Policy", "camera=(), microphone=(self), geolocation=(), interest-cohort=()")
    if request.path.startswith(PRIVATE_PATHS):
        resp.headers["Cache-Control"] = "private, no-store"
        resp.headers["X-Robots-Tag"] = "noindex, nofollow, noarchive"
    return resp


def demo_pictures():
    """A thumbnail for each demo that has been built: its main track's timeline (sections over loudness)."""
    out = {}
    for slug in demos.DEMOS:
        f = DATA_DIR / demos.job_id(slug, ma.CODE_VERSION) / "output" / "music_results.json"
        try:
            r = next(x for x in json.loads(f.read_text(encoding="utf-8")) if x.get("role") != "reference"
                     and "error" not in x)
            out[slug] = ma.timeline_svg(r)
        except (OSError, ValueError, StopIteration):
            pass
    return out


@app.template_filter("datetime")
def _datetime(ts, date_only=False):
    return time.strftime("%d %b %Y" if date_only else "%d %b %Y, %H:%M", time.localtime(ts or 0))


def _safe_next(default="/"):
    nxt = request.values.get("next") or default
    return nxt if nxt.startswith("/") and not nxt.startswith("//") else default  # only ever back into this site


def _sign_in(user_id):
    visitor = session.get("visitor")  # this browser's own temporary results stay its own
    session.clear()  # a fresh session on sign-in
    if visitor:
        session["visitor"] = visitor
    session["uid"] = user_id
    session.permanent = True  # remembered for 30 days on this device


@app.route("/signup", methods=["GET", "POST"])
def signup():
    nxt, error = _safe_next(), None
    if request.method == "POST":
        if request.form.get("password") != request.form.get("password2"):
            error = "Those two passwords don't match. Have another go."
        else:
            uid, error = accounts.create_user(request.form.get("username"), request.form.get("password"))
            if uid:
                _sign_in(uid)
                return redirect(nxt)
    return render_template("account.html", mode="signup", error=error, next=nxt,
                           username=request.form.get("username", "")), (400 if error else 200)


@app.route("/login", methods=["GET", "POST"])
def login():
    nxt, error = _safe_next(), None
    if request.method == "POST":
        uid = accounts.check_login(request.form.get("username"), request.form.get("password"))
        if uid:
            _sign_in(uid)
            return redirect(nxt)
        time.sleep(1)  # slow down password guessing
        error = "That username and password don't match. Check for a typo and try again."
    return render_template("account.html", mode="login", error=error, next=nxt,
                           username=request.form.get("username", "")), (401 if error else 200)


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


def _job_title(d):
    st = read_status(d)
    files = st.get("files") or []
    title = ", ".join(Path(f).stem for f in files[:3]) + (f" +{len(files) - 3} more" if len(files) > 3 else "")
    if st.get("mode") == "tags":
        names = [ln.strip() for ln in (st.get("songs") or "").splitlines() if ln.strip()]
        what = title or ", ".join(names[:2]) + (f" +{len(names) - 2} more" if len(names) > 2 else "")
        if st.get("taste") and not what:
            return "Tag test"
        return "Tags: " + (what or ("playlist" if st.get("playlist") else "songs"))
    return ("Style: " + title if st.get("mode") == "style" and title else title) or "Analysis"


def _summaries(items):
    """Fill in the summary of saved analyses that finished since they were saved."""
    for it in items:
        if it["summary"] is None and read_status(DATA_DIR / it["job_id"]).get("state") == "done":
            out = DATA_DIR / it["job_id"] / "output"
            if (out / "music_results.json").exists():
                it["summary"] = accounts.job_summary(json.loads((out / "music_results.json").read_text(encoding="utf-8")))
            elif (out / "tags.json").exists():
                it["summary"] = accounts.tags_summary(json.loads((out / "tags.json").read_text(encoding="utf-8")))
            if it["summary"] is not None:
                accounts.store_summary(it["job_id"], it["summary"])
    return items


def _require_user():
    u = current_user()
    if not u:
        abort(redirect(url_for("login", next=request.path)))
    return u


@app.get("/history")
def history():
    u = _require_user()
    items = _summaries(accounts.history(u["id"]))
    for it in items:
        it["state"] = read_status(DATA_DIR / it["job_id"]).get("state", "missing")
    a = request.args
    f = {"q": a.get("q", "").strip(), "project": a.get("project", ""), "status": a.get("status", ""),
         "label": a.get("label", ""), "starred": a.get("starred") == "1"}

    def match(it):
        """Search and filters: the title, track names, project, labels, notes and key all count for search."""
        if f["project"] and it.get("project") != f["project"]:
            return False
        if f["status"] and it.get("status") != f["status"]:
            return False
        if f["label"] and f["label"] not in it.get("labels", []):
            return False
        if f["starred"] and not it.get("starred"):
            return False
        if f["q"]:
            tracks = (it.get("summary") or {}).get("tracks") or []
            hay = " ".join([it.get("title", ""), it.get("project", ""), it.get("notes", ""), " ".join(it.get("labels", []))]
                           + [f"{t.get('file', '')} {t.get('key', '')}" for t in tracks]).lower()
            return all(w in hay for w in f["q"].lower().split())
        return True
    shown = [it for it in items if match(it)]
    view = trends.overview(shown, request.args.get("range", trends.DEFAULT_FRAME))
    view["tiles"] = trends.tiles(view)
    def hurl(**changes):
        """This page's address with some filters changed (None or '' removes one)."""
        args = {**request.args.to_dict(), **changes}
        return url_for("history", **{k: v for k, v in args.items() if v})
    return render_template("history.html", items=items, v=view, version=ma.CODE_VERSION, f=f, hurl=hurl,
                           filtered=any(f.values()), projects=accounts.projects(u["id"]),
                           titles={it["job_id"]: it["title"] for it in items},
                           version_counts=Counter(it.get("version_of") for it in items if it.get("version_of")),
                           labels=accounts.all_labels(u["id"]), statuses=accounts.STATUSES)


MEMORY_SCAN = 15  # most recent saved analyses whose ideas count as "already shown"


def user_memory(u):
    """The signed-in musician's memory (memory.py), or None when not signed in or switched off."""
    if not u or not u.get("memory_on"):
        return None
    tracks, contexts, refs, seen = [], [], [], []
    for n, it in enumerate(_summaries(accounts.history(u["id"]))):
        sm = it.get("summary") or {}
        if sm.get("kind") == "tags":
            continue
        tracks += sm.get("tracks") or []
        st = read_status(DATA_DIR / it["job_id"])
        c = st.get("context")
        contexts.append({"keys": c.get("instruments") or [], "genre_key": c.get("genre")} if c else None)
        refs += st.get("references") or ([st["reference"]] if st.get("reference") else [])
        res = DATA_DIR / it["job_id"] / "output" / "music_results.json"
        if n < MEMORY_SCAN and res.exists():
            try:
                for r in json.loads(res.read_text(encoding="utf-8")):
                    seen += [memory.idea_key(i.get("area"), i.get("idea")) for i in r.get("ideas") or []]
            except (OSError, ValueError):
                pass
    return memory.build(tracks, contexts, accounts.list_feedback(u["id"]), accounts.list_corrections(u["id"]),
                        u.get("goals") or "", refs, seen)


@app.get("/memory")
def memory_page():
    u = _require_user()
    mem = memory.build([], [], [], [], u.get("goals") or "")
    if u.get("memory_on"):
        mem = user_memory(u)
    return render_template("memory.html", mem=mem, feedback=accounts.list_feedback(u["id"]),
                           interest=accounts.interest(u["id"]), section_names=SECTION_NAMES,
                           corrections=accounts.list_corrections(u["id"]), fields=accounts.CORRECTABLE,
                           genres={k: v[0] for k, v in ma.GENRES.items()}, instruments=ma.INSTRUMENTS,
                           version=ma.CODE_VERSION)


@app.post("/memory")
def memory_update():
    u = _require_user()
    accounts.set_memory(u["id"], request.form.get("on") == "1", request.form.get("goals"))
    return redirect(url_for("memory_page"))


@app.post("/memory/forget")
def memory_forget():
    u = _require_user()
    accounts.forget_everything(u["id"])
    return redirect(url_for("memory_page"))


@app.post("/memory/<table>/<int:item_id>/delete")
def memory_delete(table, item_id):
    u = _require_user()
    accounts.delete_memory_item(u["id"], table, item_id)
    return redirect(url_for("memory_page"))


@app.post("/interest")
def record_interest():
    """Which part of a report someone used: {section, kind}. Kept only for a signed-in musician with the memory
    on (section name and counts, nothing about the track); everyone else's stays in their own browser."""
    u = current_user()
    data = request.get_json(silent=True) or {}
    if u and u.get("memory_on"):
        accounts.add_interest(u["id"], str(data.get("section", ""))[:20], str(data.get("kind", ""))[:10])
    return "", 204


@app.post("/memory/interest/forget")
def interest_forget():
    u = _require_user()
    accounts.forget_interest(u["id"])
    return redirect(url_for("memory_page"))


def _teachable(job_id):
    """Feedback and corrections come only from the signed-in owner of a saved analysis, with the memory on."""
    u = current_user()
    if not u or not u.get("memory_on") or accounts.owner_of(job_id) != u["id"]:
        abort(403)
    return u


@app.post("/jobs/<job_id>/feedback")
def job_feedback(job_id):
    u = _teachable(job_id)
    data = request.get_json(silent=True) or {}
    accounts.add_feedback(u["id"], job_id, str(data.get("track", ""))[:200], str(data.get("area", ""))[:60],
                          str(data.get("text", ""))[:600], int(data.get("vote", 0) or 0))
    return jsonify(ok=True)


@app.post("/jobs/<job_id>/correct")
def job_correct(job_id):
    u = _teachable(job_id)
    problem = accounts.add_correction(u["id"], job_id, request.form.get("track", ""), request.form.get("field", ""),
                                      request.form.get("value", ""))
    return redirect(url_for("job", job_id=job_id, corrected="0" if problem else "1"))


@app.get("/profile")
def profile():
    u = _require_user()
    items = _summaries(accounts.history(u["id"]))
    return render_template("profile.html", p=accounts.profile_summary(items), recent=items[:5], version=ma.CODE_VERSION)


@app.post("/jobs/<job_id>/save")
def job_save(job_id):
    u = _require_user()
    d = get_job_dir(job_id)
    if read_status(d).get("demo"):  # shared with every visitor: saving would make it one person's private page
        abort(403, "Demos can't be saved to a history - upload your own track to keep one.")
    problem = accounts.save_job(u["id"], job_id, _job_title(d))
    if problem:
        abort(403, problem)
    return redirect(url_for("job", job_id=job_id))


@app.post("/jobs/<job_id>/rename")
def job_rename(job_id):
    u = _require_user()
    accounts.rename_job(u["id"], job_id, request.form.get("title") or "Analysis")
    return redirect(url_for("history"))


@app.post("/jobs/<job_id>/delete")
def job_delete(job_id):
    """Remove an analysis from your history and delete its files."""
    u = _require_user()
    if accounts.forget_job(u["id"], job_id) and read_status(DATA_DIR / job_id).get("state") not in ("queued", "running"):
        purge_job(DATA_DIR / job_id)
    return redirect(url_for("history"))


@app.post("/jobs/<job_id>/forget")
def job_forget(job_id):
    """Delete a result now, saved or not, instead of waiting for it to expire. Only the person it belongs to."""
    if not JOB_ID.match(job_id) or not (DATA_DIR / job_id).is_dir() or not is_creator(job_id):
        abort(404)
    if read_status(DATA_DIR / job_id).get("state") in ("queued", "running"):
        abort(409, "It's still being analysed. Delete it once it's done.")
    u = current_user()
    if u:
        accounts.forget_job(u["id"], job_id)
    purge_job(DATA_DIR / job_id)
    return redirect(url_for("history") + "?deleted=1" if u else url_for("index", deleted=1))


@app.post("/jobs/<job_id>/share")
def job_share(job_id):
    """Share by link, or stop sharing. Only the person the result belongs to."""
    if not JOB_ID.match(job_id) or not (DATA_DIR / job_id).is_dir() or not is_creator(job_id):
        abort(404)
    write_status(DATA_DIR / job_id, shared=request.form.get("on") == "1")
    return redirect(url_for("job", job_id=job_id))


@app.post("/jobs/<job_id>/organise")
def job_organise(job_id):
    """Project, status, labels, notes and the star of a saved analysis."""
    u = _require_user()
    f = request.form
    accounts.organise(u["id"], job_id, project=f.get("project"), status=f.get("status"), labels=f.get("labels"),
                      notes=f.get("notes"), starred=f.get("starred") == "1" if "starred_present" in f else None)
    if "version_of" in f:
        accounts.set_version(u["id"], job_id, f.get("version_of") or "")
    return redirect(_safe_next(url_for("job", job_id=job_id)))


@app.post("/jobs/<job_id>/star")
def job_star(job_id):
    u = _require_user()
    accounts.organise(u["id"], job_id, starred=request.form.get("on") == "1")
    return redirect(_safe_next(url_for("history")))


@app.post("/projects/rename")
def project_rename():
    u = _require_user()
    accounts.rename_project(u["id"], request.form.get("old", ""), request.form.get("new", ""))
    return redirect(url_for("history", project=request.form.get("new", "") or None))


@app.get("/compare")
def compare_page():
    """Your tracks side by side - any of your own (?t=job:index), a song's versions (?song=first job), and results
    other musicians shared with you (?link=their result's address). Nothing private of anyone else's can be added:
    an address you can't open is named as unavailable, and nothing about it is shown."""
    u = _require_user()
    picked, names, skipped, are_versions = [], [], [], False
    song = request.args.get("song", "")
    if song:
        chain = accounts.versions(u["id"], song)
        for k, v in enumerate(chain, 1):
            tr = tracks_of(v["job_id"]) if can_open(v["job_id"]) else []
            if tr:
                picked.append(tr[0][1])
                names.append(f"v{k} · {time.strftime('%d %b', time.localtime(v['created']))}")
        are_versions = len(picked) > 1
    for t in request.args.getlist("t"):
        job_id, _, idx = t.partition(":")
        tr = dict(tracks_of(job_id)) if can_open(job_id) else {}
        r = tr.get(int(idx) if idx.isdigit() else 0)
        if r is None:
            skipped.append(t)
            continue
        picked.append(r)
        names.append(Path(r["file"]).stem)
    for link in request.args.getlist("link"):
        m = re.search(r"/jobs/([0-9a-f]{32})", link or "")
        if not link.strip():
            continue
        if not m or not can_open(m.group(1)):
            skipped.append(link.strip()[:80])
            continue
        for _, r in tracks_of(m.group(1))[:1]:
            picked.append(r)
            names.append("Shared: " + Path(r["file"]).stem)
    names = [n[:40] for n in names]
    for i, n in enumerate(names):  # two tracks with one name stay apart
        if names.count(n) > 1:
            names[i] = f"{n} ({i + 1})"
    view = crosscompare.report(picked, names, are_versions) if len(picked) >= 2 else None
    pics = {}
    if view:
        tracks = picked[:crosscompare.MAX_TRACKS]
        others = [dict(r, file=n) for r, n in zip(tracks[1:], view["names"][1:])]
        rows = [(m, unit, [ma._measures(r)[m][0] for r in tracks]) for m, (_, unit) in ma._measures(tracks[0]).items()]
        pics = {"measures": charts.dumbbell(rows, view["names"]),
                "energy": ma.energy_overlay_svg(tracks[0], others, mine_label=view["names"][0]),
                "tonal": ma.tonal_overlay_svg(tracks[0], others, mine_label=view["names"][0]),
                "mood": charts.mood_map([("ABCD"[i], (r.get("feel") or {}).get("valence"), (r.get("feel") or {}).get("arousal"),
                                          f"{n}: {(r.get('feel') or {}).get('mood', '')}")
                                         for i, (r, n) in enumerate(zip(tracks, view["names"]))],
                                        size=220, path=are_versions, tags=True, label="Each track on the energy/mood map")}
    library = [{"job_id": it["job_id"], "title": it["title"], "created": it["created"],
                "tracks": [(i, Path(r["file"]).stem) for i, r in tracks_of(it["job_id"])]}
               for it in accounts.history(u["id"])[:200] if not ((it.get("summary") or {}).get("kind") == "tags")]
    return render_template("compare.html", view=view, pics=pics, skipped=skipped, library=library,
                           chosen=set(request.args.getlist("t")), song=song, max_tracks=crosscompare.MAX_TRACKS,
                           too_many=len(picked) > crosscompare.MAX_TRACKS, version=ma.CODE_VERSION)


# ---------------------------------------------------------------- your recordings: kept, analysed only when picked
REC_DIR = DATA_DIR / "recordings"
# what a browser recording is, when it arrives with a type but no usable name
REC_TYPES = {"audio/webm": ".webm", "audio/mp4": ".mp4", "audio/x-m4a": ".m4a", "audio/aac": ".aac",
             "audio/ogg": ".ogg", "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/mpeg": ".mp3"}
REC_MIME = {".mp4": "audio/mp4", ".m4a": "audio/mp4", ".webm": "audio/webm", ".ogg": "audio/ogg", ".opus": "audio/ogg",
            ".wav": "audio/wav", ".mp3": "audio/mpeg", ".aac": "audio/aac", ".flac": "audio/flac", ".caf": "audio/x-caf",
            ".aif": "audio/aiff", ".aiff": "audio/aiff", ".mov": "video/quicktime", ".qta": "audio/mp4", ".3gp": "audio/3gpp"}


def _audio_duration(path):
    """Length in seconds from the file's header (cheap), or None when it doesn't say (some browser recordings)."""
    try:
        import av
        with av.open(str(path)) as c:
            if c.duration:
                return round(c.duration / 1e6, 2)
            st = c.streams.audio[0]
            if st.duration and st.time_base:
                return round(float(st.duration * st.time_base), 2)
    except Exception:
        pass
    return None


def _store_audio(user_id, f):
    """Save an uploaded or recorded file into the user's recordings folder: (stored name, size, seconds) or an error."""
    name = secure_filename(f.filename or "") or "recording"
    ext = Path(name).suffix.lower()
    if ext not in ma.AUDIO_EXTS:
        ext = REC_TYPES.get((f.mimetype or "").split(";")[0].strip().lower())
        if not ext:
            return None, "We can't read that kind of file. Try mp3, wav, m4a, flac, ogg or aac."
    folder = REC_DIR / str(user_id)
    folder.mkdir(parents=True, exist_ok=True)
    stored = uuid.uuid4().hex + ext
    f.save(folder / stored)
    size = (folder / stored).stat().st_size
    if size < 1000:
        (folder / stored).unlink(missing_ok=True)
        return None, "That recording is empty. Check that the browser may use your microphone, then try again."
    try:
        hint = float(request.form.get("duration") or 0) or None  # the recorder's own clock, for files without one
    except ValueError:
        hint = None
    return (stored, size, _audio_duration(folder / stored) or hint), None


def _remove(path):
    """Delete a file; a file that's busy right now (being played) is left for the next cleanup, never an error."""
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


def _rec_title(f):
    stem = Path(secure_filename(f.filename or "") or "").stem
    return stem if stem and stem.lower() not in ("recording", "blob", "audio") else \
        "Recording " + time.strftime("%d %b %H:%M", time.localtime())


@app.get("/recordings")
def recordings_page():
    """Your recordings: kept as they are, with your own names, projects, stages and tags - analysed only when you
    pick them."""
    u = _require_user()
    recs = accounts.recordings(u["id"])
    q, project, tag, stage = (request.args.get(k, "").strip() for k in ("q", "project", "tag", "stage"))
    shown = [r for r in recs if (not project or r["project"] == project) and (not tag or tag in r["tags"])
             and (not stage or r["status"] == stage)
             and (not q or q.lower() in " ".join([r["title"], r["project"], r["notes"], *r["tags"]]).lower())]
    for r in shown:
        r["result"] = r["last_job"] if r["last_job"] and can_open(r["last_job"]) else ""
        r["length"] = ((r["trim_end"] or r["duration"] or 0) - r["trim_start"]) if r["duration"] else None
    return render_template("recordings.html", recs=shown, total=len(recs), tags=accounts.recording_tags(u["id"]),
                           projects=sorted({r["project"] for r in recs if r["project"]}), statuses=accounts.STATUSES,
                           f={"q": q, "project": project, "tag": tag, "stage": stage}, ai_label=LLM_LABEL,
                           max_refs=ma.MAX_REFERENCES, exts=" ".join(sorted(ma.AUDIO_EXTS)),
                           used_mb=round(sum(r["size"] for r in recs) / 2 ** 20, 1),
                           error=request.args.get("error"), version=ma.CODE_VERSION)


@app.get("/recordings/new")
def recorder():
    """Record in the browser. Anyone can record and analyse straight away; keeping recordings needs an account."""
    u = current_user()
    replace = accounts.recording(u["id"], int(request.args["replace"])) if u and request.args.get("replace", "").isdigit() else None
    return render_template("recorder.html", replace=replace, version=ma.CODE_VERSION)


@app.post("/recordings/upload")
def recordings_upload():
    """Keep recordings (recorded here or uploaded) without analysing them."""
    u = _require_user()
    files = [f for f in request.files.getlist("audio") if f and (f.filename or f.mimetype)]
    wants_json = request.accept_mimetypes.best == "application/json" or request.form.get("json") == "1"
    ids, problem = [], None
    for f in files[:MAX_FILES * 2]:
        saved, problem = _store_audio(u["id"], f)
        if not saved:
            continue
        stored, size, seconds = saved
        title = (request.form.get("title") or "").strip() if len(files) == 1 else ""
        rid = accounts.add_recording(u["id"], stored, title or _rec_title(f), size, seconds,
                                     source="recorded" if request.form.get("source") == "recorded" else "uploaded")
        if rid is None:
            _remove(REC_DIR / str(u["id"]) / stored)
            problem = f"You've kept {accounts.MAX_RECORDINGS} recordings, which is the limit. Delete a few first."
            break
        ids.append(rid)
    if wants_json:
        if not ids:
            return jsonify({"error": problem or "Nothing was saved."}), 400
        return jsonify({"ids": ids, "url": url_for("recording_page", rec_id=ids[0], new=1)})
    if len(ids) == 1:
        return redirect(url_for("recording_page", rec_id=ids[0], new=1))
    return redirect(url_for("recordings_page", error=problem) if problem and not ids else url_for("recordings_page"))


@app.route("/recordings/<int:rec_id>", methods=["GET", "POST"])
def recording_page(rec_id):
    """Name it, file it, tag it, trim it. Nothing here is analysed until you ask."""
    u = _require_user()
    rec = accounts.recording(u["id"], rec_id)
    if not rec:
        abort(404)
    if request.method == "POST":
        f = request.form
        accounts.update_recording(u["id"], rec_id, title=f.get("title") or rec["title"], project=f.get("project", ""),
                                  status=f.get("status", ""), tags=f.get("tags", ""),
                                  instruments=[i for i in f.getlist("instruments") if i in ma.INSTRUMENTS],
                                  genre=f.get("genre") if f.get("genre") in ma.GENRES else "", notes=f.get("notes", ""),
                                  trim_start=f.get("trim_start") or 0, trim_end=f.get("trim_end") or None)
        if f.get("then") == "analyse":
            return _analyse_recordings(u, [rec_id])
        return redirect(url_for("recording_page", rec_id=rec_id, saved=1))
    projects = sorted({r["project"] for r in accounts.recordings(u["id"]) if r["project"]}
                      | {p for p, _, _ in accounts.projects(u["id"])})
    rec["result"] = rec["last_job"] if rec["last_job"] and can_open(rec["last_job"]) else ""
    return render_template("recording_edit.html", rec=rec, projects=projects, tags=accounts.recording_tags(u["id"]),
                           statuses=accounts.STATUSES, instruments=ma.INSTRUMENTS, instrument_groups=ma.INSTRUMENT_GROUPS,
                           genres={k: v[0] for k, v in ma.GENRES.items()}, new=request.args.get("new"),
                           saved=request.args.get("saved"), ai_label=LLM_LABEL, version=ma.CODE_VERSION)


@app.get("/recordings/<int:rec_id>/audio")
def recording_audio(rec_id):
    """Play your own recording (with byte ranges: iPhone Safari won't play audio without them)."""
    u = _require_user()
    rec = accounts.recording(u["id"], rec_id)
    path = REC_DIR / str(u["id"]) / rec["file"] if rec else None
    if not path or not path.is_file():
        abort(404)
    return send_file(path, mimetype=REC_MIME.get(path.suffix.lower(), "application/octet-stream"), conditional=True,
                     max_age=0)


@app.post("/recordings/<int:rec_id>/replace")
def recording_replace(rec_id):
    """A new take for a recording: its name, tags and notes stay."""
    u = _require_user()
    rec = accounts.recording(u["id"], rec_id)
    f = request.files.get("audio")
    if not rec or not f:
        abort(404)
    saved, problem = _store_audio(u["id"], f)
    if not saved:
        return (jsonify({"error": problem}), 400) if request.form.get("json") == "1" else abort(400, problem)
    stored, size, seconds = saved
    accounts.replace_recording_audio(u["id"], rec_id, stored, size, seconds)
    _remove(REC_DIR / str(u["id"]) / rec["file"])
    url = url_for("recording_page", rec_id=rec_id, saved=1)
    return jsonify({"url": url}) if request.form.get("json") == "1" else redirect(url)


@app.post("/recordings/<int:rec_id>/delete")
def recording_delete(rec_id):
    u = _require_user()
    stored = accounts.delete_recording(u["id"], rec_id)
    if stored:
        _remove(REC_DIR / str(u["id"]) / stored)
    return redirect(url_for("recordings_page"))


@app.post("/recordings/bulk")
def recordings_bulk():
    """What to do with the recordings you ticked: analyse them, file them in a project, tag them, or delete them."""
    u = _require_user()
    ids = [int(x) for x in request.form.getlist("rec") if x.isdigit()]
    mine = [r for r in (accounts.recording(u["id"], i) for i in ids) if r]
    action = request.form.get("action")
    if not mine:
        return redirect(url_for("recordings_page", error="Tick at least one recording first."))
    if action == "analyse":
        return _analyse_recordings(u, [r["id"] for r in mine])
    for r in mine:
        if action == "project":
            accounts.update_recording(u["id"], r["id"], project=request.form.get("project", ""))
        elif action == "tag" and request.form.get("tag"):
            accounts.update_recording(u["id"], r["id"], tags=r["tags"] + accounts.clean_labels(request.form["tag"]))
        elif action == "delete":
            stored = accounts.delete_recording(u["id"], r["id"])
            if stored:
                _remove(REC_DIR / str(u["id"]) / stored)
    return redirect(url_for("recordings_page"))


def _analyse_recordings(u, rec_ids):
    """Analyse the picked recordings now: each as you trimmed it, with its own instruments and genre, plus any songs
    you admire uploaded with the request. One recording gets the full analysis and ideas; two or more (or a song you
    admire) are read side by side for what's there in all of them and what isn't."""
    if _too_many_uploads():
        return redirect(url_for("recordings_page", error=f"You've started {UPLOADS_PER_HOUR} analyses in the last "
                                                         "hour, which is our limit. Give it a little while."))
    if len(rec_ids) > MAX_FILES:
        return redirect(url_for("recordings_page", error=f"Pick up to {MAX_FILES} recordings at a time."))
    import soundfile as sf
    cleanup_old_jobs()
    job_id = uuid.uuid4().hex
    d = DATA_DIR / job_id
    (d / "input").mkdir(parents=True)
    names, per_file = [], {}
    for rid in rec_ids:
        rec = accounts.recording(u["id"], rid)
        src = REC_DIR / str(u["id"]) / rec["file"] if rec else None
        if not src or not src.is_file():
            continue
        # the recording's own name, as the report shows it (only characters a file name can't hold are dropped)
        stem = re.sub(r"[^\w\- ]+", "", rec["title"]).strip()[:60] or f"recording {rid}"
        trimmed = rec["trim_start"] > 0 or rec["trim_end"] is not None
        name, n = stem + (".wav" if trimmed else src.suffix), 2
        while (d / "input" / name).exists():
            name, n = f"{stem}_{n}{'.wav' if trimmed else src.suffix}", n + 1
        if trimmed:  # only the part you kept counts
            y, sr = ma.load_audio_channels(src)
            a = int(rec["trim_start"] * sr)
            b = int(rec["trim_end"] * sr) if rec["trim_end"] is not None else y.shape[1]
            sf.write(d / "input" / name, y[:, a:max(b, a + sr)].T, sr)
        else:
            shutil.copy(src, d / "input" / name)
        names.append(name)
        per_file[name] = ma.clean_context(rec["instruments"], rec["genre"] or None)
    if not names:
        shutil.rmtree(d, ignore_errors=True)
        return redirect(url_for("recordings_page", error="Those recordings are gone."))
    references = []
    for ref in [f for f in request.files.getlist("reference") if f and f.filename][:ma.MAX_REFERENCES]:
        rname = secure_filename(ref.filename) or "reference"
        if Path(rname).suffix.lower() in ma.AUDIO_EXTS:
            (d / "reference").mkdir(exist_ok=True)
            ref.save(d / "reference" / rname)
            references.append(rname)
    ahead = job_queue.qsize()
    write_status(d, state="queued", mode="musician", files=names, references=references,
                 visitor=_browser_id(create=True), memory=user_memory(u),
                 use_ai=bool(LLM and request.form.get("ai")), melody="",
                 context={"per_file": per_file}, from_recordings=rec_ids, created=time.time(),
                 message=f"You're in line, with {ahead} ahead of you…" if ahead else "Starting…")
    titles = [Path(x).stem for x in names]
    accounts.save_job(u["id"], job_id, ", ".join(titles[:3]) + (f" +{len(titles) - 3} more" if len(titles) > 3 else ""))
    accounts.mark_analysed(u["id"], rec_ids, job_id)
    job_queue.put(job_id)
    return redirect(url_for("job", job_id=job_id))


# ---------------------------------------------------------------- groups: a teacher, a class, a community programme
@app.get("/groups")
def groups_page():
    u = _require_user()
    return render_template("groups.html", groups=accounts.my_groups(u["id"]), error=request.args.get("error"),
                           version=ma.CODE_VERSION)


@app.post("/groups/new")
def group_new():
    u = _require_user()
    gid = accounts.create_group(u["id"], request.form.get("name"))
    if not gid:
        return redirect(url_for("groups_page", error=f"You're in {accounts.MAX_GROUPS} groups, which is the limit."))
    return redirect(url_for("group_page", group_id=gid))


@app.post("/groups/join")
def group_join():
    u = _require_user()
    gid = accounts.join_group(u["id"], request.form.get("code"))
    if not gid:
        return redirect(url_for("groups_page", error="No group has that code. Check it with whoever gave it to you."))
    return redirect(url_for("group_page", group_id=gid))


@app.get("/groups/<int:group_id>")
def group_page(group_id):
    """The results the members chose to share, and what's there and not there across them."""
    u = _require_user()
    g = accounts.group(u["id"], group_id)
    if not g:
        abort(404)
    tracks = []
    for sh in g["shares"]:
        for _, r in tracks_of(sh["job_id"]):
            tracks.append({"r": r, "name": f"{sh['username']}: {Path(r['file']).stem[:40]}", "session": sh["job_id"],
                           "when": sh["shared"], "title": sh["title"]})
    view = style.profile(tracks) if len(tracks) >= 2 else None
    return render_template("group.html", g=g, me=u["id"], view=view, pics=style.pictures(view),
                           min_tracks=style.MIN_TRACKS, hurl=lambda job_id: url_for("job", job_id=job_id),
                           version=ma.CODE_VERSION)


@app.post("/groups/<int:group_id>/leave")
def group_leave(group_id):
    u = _require_user()
    accounts.leave_group(u["id"], group_id)
    return redirect(url_for("groups_page"))


@app.post("/groups/<int:group_id>/remove/<int:member_id>")
def group_remove(group_id, member_id):
    u = _require_user()
    accounts.remove_member(u["id"], group_id, member_id)
    return redirect(url_for("group_page", group_id=group_id))


@app.post("/jobs/<job_id>/group")
def job_group_share(job_id):
    """Share this result with one of your groups, or stop sharing it."""
    u = _require_user()
    gid = request.form.get("group", "")
    if not gid.isdigit() or not accounts.share_with_group(u["id"], int(gid), job_id, request.form.get("on") == "1"):
        abort(403)
    return redirect(url_for("job", job_id=job_id))


# ---------------------------------------------------------------- about: what this is for, how sure it is, who uses it
def _selftest_summary():
    """The self-test's last run on this server (deploy.sh runs it after every update), if there is one."""
    try:
        return json.loads((DATA_DIR / "selftest_results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@app.get("/about")
def about():
    counts = accounts.impact()
    shown = {k: (v if v >= accounts.SMALL else None) for k, v in counts.items()}
    votes = counts["helpful"] + counts["unhelpful"]
    return render_template("about.html", counts=shown, small=accounts.SMALL, tests=_selftest_summary(),
                           helpful_pct=round(100 * counts["helpful"] / votes) if votes >= accounts.SMALL else None,
                           analyses=_stats().get("tracks_analysed"), version=ma.CODE_VERSION)


def _stats():
    try:
        return json.loads((DATA_DIR / "stats.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@app.get("/account")
def account_page():
    u = _require_user()
    return render_template("settings.html", saved=len(accounts.history(u["id"])), version=ma.CODE_VERSION,
                           error=request.args.get("error"))


@app.get("/account/export")
def account_export():
    """Everything we hold about you, in one zip: your account data, and each saved analysis's report, data,
    MIDI and sheet music."""
    u = _require_user()
    data = accounts.export(u["id"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("account.json", json.dumps(data, indent=2, ensure_ascii=False))
        for it in data["saved"]:
            out = DATA_DIR / it["job_id"] / "output"
            folder = re.sub(r"[^\w\-. ]+", "_", it["title"])[:60] + f" ({it['job_id'][:8]})"
            for f in out.rglob("*") if out.is_dir() else []:
                if f.is_file():
                    z.write(f, f"analyses/{folder}/{f.relative_to(out).as_posix()}")
        for r in data["recordings"]:  # your own recordings, as you made them
            src = REC_DIR / str(u["id"]) / r["file"]
            if src.is_file():
                safe = re.sub(r"[^\w\-. ]+", "_", r["title"])[:60]
                z.write(src, f"recordings/{safe} ({r['id']}){src.suffix}")
    return Response(buf.getvalue(), mimetype="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{u["username"]}-music-analyzer-data.zip"'})


@app.post("/account/delete")
def account_delete():
    """Delete the account and everything in it, after the password is typed again."""
    u = _require_user()
    if not accounts.check_login(u["username"], request.form.get("password")):
        time.sleep(1)
        return redirect(url_for("account_page", error="That password isn't right, so nothing was deleted."))
    for job_id in accounts.delete_account(u["id"]):
        if JOB_ID.match(job_id):
            purge_job(DATA_DIR / job_id)
        elif job_id.startswith("practice/") and PRACTICE_ID.match(job_id[9:]):  # a practice score's files
            shutil.rmtree(PRACTICE_DIR / job_id[9:], ignore_errors=True)
    shutil.rmtree(REC_DIR / str(u["id"]), ignore_errors=True)  # your kept recordings go with the account
    session.clear()
    return redirect(url_for("index", deleted="account"))


@app.get("/privacy")
def privacy():
    return render_template("privacy.html", ttl=JOB_TTL_HOURS, cache_hours=ma.CACHE_HOURS, version=ma.CODE_VERSION,
                           ai_on=bool(LLM))


_recent_uploads = {}


def _visitor():
    return (request.headers.get("CF-Connecting-IP") or request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            or request.remote_addr or "?")


def _too_many_uploads():
    """Analysis is open to everyone, so cap how often one visitor can start it."""
    now, who = time.time(), _visitor()
    recent = [t for t in _recent_uploads.get(who, []) if t > now - 3600]
    if len(recent) >= UPLOADS_PER_HOUR:
        _recent_uploads[who] = recent
        return True
    _recent_uploads[who] = recent + [now]
    return False


# ---------------------------------------------------------------- pages

def form_page(error=None, code=200):
    return render_template("index.html", error=error, ai_label=LLM_LABEL, max_files=MAX_FILES, version=ma.CODE_VERSION,
                           max_refs=ma.MAX_REFERENCES,
                           instruments=ma.INSTRUMENTS, instrument_groups=ma.INSTRUMENT_GROUPS,
                           genres={k: v[0] for k, v in ma.GENRES.items()},
                           max_mb=MAX_UPLOAD_MB, exts=" ".join(sorted(ma.AUDIO_EXTS)), ttl=JOB_TTL_HOURS,
                           mode=request.form.get("mode") if request.form.get("mode") in ("tags", "style") else
                           "tags" if request.path == "/find" else "style" if request.path == "/style/new" else "musician",
                           library_tracks=len(style_tracks()) if current_user() else 0,
                           form=request.form, demos=demos.DEMOS, demo_pictures=demo_pictures(),
                           prefill=memory.prefill(user_memory(current_user()))), code


@app.get("/")
def index():
    """The analyser; in Practice mode your scores, in Community mode the posts (the analyser is then at /analyse,
    in the menu)."""
    return {"practice": practice_page, "community": community}.get(_view(), form_page)()


@app.get("/analyse")
def analyse():
    """The analyser, whatever the mode."""
    return form_page()


@app.get("/find")
def find():
    """The same form, opened on "Find music like this"."""
    return form_page()


@app.get("/style/new")
def style_new():
    """The same form, opened on "Your style"."""
    return form_page()


def style_tracks(job_ids=None):
    """[{r, name, session, when, title, project}] for the style page: every track of yours across all your upload
    sessions - your saved analyses when you're signed in, else this browser's own results (kept a day). Songs you
    compared with and tag lists are left out: they aren't your music."""
    u, out = current_user(), []
    if u:
        items = [(it["job_id"], it["created"], it["title"], it.get("project") or "")
                 for it in accounts.history(u["id"]) if (it.get("summary") or {}).get("kind") != "tags"]
    else:
        me, items = _browser_id(), []
        if me and DATA_DIR.is_dir():
            for d in DATA_DIR.iterdir():
                if not JOB_ID.match(d.name):
                    continue
                st = read_status(d)
                if st.get("visitor") == me and st.get("state") == "done" and st.get("mode") in ("musician", "style") \
                        and not st.get("demo") and accounts.owner_of(d.name) is None:
                    items.append((d.name, st.get("created") or 0, _job_title(d), ""))
    for job_id, when, title, project in items:
        if job_ids is not None and job_id not in job_ids:
            continue
        for _, r in tracks_of(job_id):
            out.append({"r": r, "name": Path(r["file"]).stem[:60], "session": job_id, "when": when, "title": title,
                        "project": project})
    return out


@app.get("/style")
def style_page():
    """Your style across every track and upload session, or within one project or time span."""
    u = current_user()
    tracks = style_tracks()
    project, frame = request.args.get("project", ""), request.args.get("frame", "all")
    projects = sorted({t["project"] for t in tracks if t["project"]})
    if project:
        tracks = [t for t in tracks if t["project"] == project]
    if frame in trends.FRAMES and trends.FRAMES[frame][1]:
        since = time.time() - trends.FRAMES[frame][1] * 86400
        tracks = [t for t in tracks if t["when"] >= since]
    view = style.profile(tracks)
    return render_template("style.html", view=view, pics=style.pictures(view), projects=projects, project=project,
                           frame=frame, frames=trends.FRAMES, signed_in=bool(u), min_tracks=style.MIN_TRACKS,
                           hurl=lambda job_id: url_for("job", job_id=job_id), version=ma.CODE_VERSION)


_demo_lock = threading.Lock()


@app.get("/demo/<slug>")
def demo(slug):
    """A finished example report, made from generated audio the first time anyone opens it, then shared."""
    if slug not in demos.DEMOS:
        abort(404)
    job_id = demos.job_id(slug, ma.CODE_VERSION)
    d = DATA_DIR / job_id
    with _demo_lock:  # two first visitors at once must not both build it
        if read_status(d).get("state") not in ("queued", "running", "done"):
            shutil.rmtree(d, ignore_errors=True)
            fields = demos.prepare(slug, d)
            ahead = job_queue.qsize()
            write_status(d, state="queued", created=time.time(), **fields,
                         message=f"Making the demo: you're in line, with {ahead} ahead of you…" if ahead
                         else "Making the demo (only the first visitor waits)…")
            job_queue.put(job_id)
    return redirect(url_for("job", job_id=job_id))


# ---------------------------------------------------------------- the tag test (tastetest.py)
def _test_clips(source, u):
    """The clips a test can use from this source, with the address the page plays each from; [] if none."""
    import tastetest
    if source == "own":
        if not u:
            return []
        recs = [r for r in accounts.recordings(u["id"]) if (REC_DIR / str(u["id"]) / r["file"]).is_file()]
        return [{**c, "src": url_for("recording_audio", rec_id=c["rec"]) + f"#t={c['start']},{c['end']}", "own": True}
                for c in tastetest.own_clips(recs[:6])]
    generated = [{"id": cid, "title": what, "src": url_for("test_clip", kind="generated", name=cid + ".wav")}
                 for cid, what in tastetest.GENERATED]
    if source == "pool":  # real music first; generated examples only make up a pool too small for a whole test
        real = [{**c, "src": url_for("test_clip", kind="pool", name=c["file"])} for c in tastetest.pool()]
        return real + tastetest.top_up(real, generated) if real else []
    return generated


def _sent_steps(link):
    """A sent test's frozen deck, with where each clip plays from (only shared clips: never anyone's recordings)."""
    def src(clip):
        if clip.get("file"):  # from the pool (a generated example has no file of its own)
            return url_for("test_clip", kind="pool", name=clip["file"])
        return url_for("test_clip", kind="generated", name=clip["id"] + ".wav")
    return [{**s, "clip": {**s["clip"], "src": src(s["clip"])}} for s in link["steps"]]


@app.get("/find/test")
def find_test():
    """The tag test: pick the words that fit each clip best, in order, then a few questions. Clips: your own
    recordings when you have some, else open-licence clips when the server has them, else generated examples."""
    import tastetest
    u = current_user()
    available = {s: bool(_test_clips(s, u)) for s in ("own", "pool", "generated")}
    source = request.args.get("source")
    if source not in available or not available[source]:
        source = next(s for s in ("own", "pool", "generated") if available[s])
    seed = request.args.get("seed") or uuid.uuid4().hex[:12]
    steps = tastetest.deck(source, _test_clips(source, u), seed)
    words = {w: {"category": v[0], "meaning": v[1]} for w, v in tastetest.WORDS.items()}
    return render_template("find_test.html", steps=steps, source=source, seed=seed, available=available,
                           words=words, picks=tastetest.PICKS, roles=tastetest.ROLES, platforms=tastetest.PLATFORMS,
                           wants=tastetest.WANTS)


@app.get("/find/clips/<kind>/<name>")
def test_clip(kind, name):
    """A clip for the tag test: a generated example (made on first use) or an open-licence clip from the pool."""
    import tastetest
    if kind == "generated" and name.endswith(".wav") and name[:-4] in dict(tastetest.GENERATED):
        path = tastetest.generated_clip(name[:-4])
        mime = "audio/wav"
    elif kind == "pool" and any(c["file"] == name for c in tastetest.pool()):
        path = tastetest.clips_dir() / "pool" / name
        mime = "audio/ogg"
    else:
        abort(404)
    return send_file(path, mimetype=mime, conditional=True, max_age=86400)


def _test_words():
    import tastetest
    return {w: {"category": v[0], "meaning": v[1]} for w, v in tastetest.WORDS.items()}


@app.get("/t/<code>")
def sent_test(code):
    """A tag test someone sent you: the same clips for everyone they sent it to. No account needed."""
    import tastetest
    link = accounts.test_link_by_code(code)
    if not link:
        abort(404)
    if not link["open"]:
        return render_template("find_test.html", closed=True, link=link, steps=[], available={}, words={},
                               picks=tastetest.PICKS, roles={}, platforms={}, wants={}), 410
    return render_template("find_test.html", steps=_sent_steps(link), source=link["source"], seed="", link=link,
                           available={}, words=_test_words(), picks=tastetest.PICKS, roles=tastetest.ROLES,
                           platforms=tastetest.PLATFORMS, wants=tastetest.WANTS)


@app.post("/find/test")
def find_test_done():
    """The test's answers and the questionnaire -> a Find music job, searched with your own words. From a sent
    test (a link's code in the form), the answers are also kept for the person who sent it."""
    import tastetest
    u = current_user()
    link = None
    if request.form.get("link"):
        link = accounts.test_link_by_code(request.form["link"])
        if not link:
            abort(404)
        if not link["open"]:
            return redirect(url_for("sent_test", code=link["code"]))
        source, steps = link["source"], link["steps"]
    else:
        source = request.form.get("source")
        if source not in ("own", "pool", "generated"):
            abort(400)
        steps = tastetest.deck(source, _test_clips(source, u), (request.form.get("seed") or "")[:40])
    try:
        answers = json.loads(request.form.get("answers") or "[]")
    except ValueError:
        answers = []
    picks = tastetest.clean_answers(steps, answers)
    q = tastetest.clean_questionnaire(request.form)
    if q["playlist"] and not re.match(r"^(https?://|spotify:)", q["playlist"]):
        q["playlist"] = ""
    result = tastetest.score(steps, picks)
    if not result["answered"] and not (q["favourites"] or q["styles"] or q["playlist"]):
        if link:
            return redirect(url_for("sent_test", code=link["code"], empty=1))
        return redirect(url_for("find_test", source=source, empty=1))
    if link:
        sent = accounts.add_test_response(link["id"], request.form.get("name"), picks, q)
        if not sent:  # closed or full while they were taking it
            return redirect(url_for("sent_test", code=link["code"]))
        if _too_many_uploads():  # their answers are in; only the music search has to wait
            return render_template("find_test.html", thanks=True, link=link, steps=[], available={}, words={},
                                   picks=tastetest.PICKS, roles={}, platforms={}, wants={})
    if _too_many_uploads():
        return form_page(f"You've started {UPLOADS_PER_HOUR} analyses in the last hour, which is our limit. "
                         "Give it a little while and try again.", 429)
    cleanup_old_jobs()
    job_id = uuid.uuid4().hex
    d = DATA_DIR / job_id
    (d / "input").mkdir(parents=True)
    # what each clip was, so a later look at your own words knows which section of which recording you described
    result["answers"] = [{"clip": {k: s["clip"].get(k) for k in ("id", "rec", "start", "end", "title")},
                          "shown": s["words"], "picked": pk, "repeat": bool(s.get("repeat"))} for s, pk in zip(steps, picks)]
    taste = {"test": result, "tags": tastetest.taste_tags(result, q["want"]), "q": q, "source": source}
    ahead = job_queue.qsize()
    write_status(d, state="queued", mode="tags", files=[], visitor=_browser_id(create=True), playlist=q["playlist"],
                 songs="", description="", taste=taste, created=time.time(), sent_to=link["owner"] if link else "",
                 message=f"You're in line, with {ahead} ahead of you…" if ahead else "Starting…")
    if u:
        accounts.save_job(u["id"], job_id, _job_title(d))
    job_queue.put(job_id)
    return redirect(url_for("job", job_id=job_id))


# ---------------------------------------------------------------- the tag test, sent to other people
@app.get("/find/test/links")
def test_links_page():
    """Your sent tests: make a link anyone can take, and read what came back."""
    u = _require_user()
    available = {s: bool(_test_clips(s, None)) for s in ("pool", "generated")}
    return render_template("test_links.html", links=accounts.test_links(u["id"]), available=available,
                           error=request.args.get("error"), max_links=accounts.MAX_TEST_LINKS)


@app.post("/find/test/links")
def test_link_new():
    import tastetest
    u = _require_user()
    source = request.form.get("source")
    clips = _test_clips(source, None) if source in ("pool", "generated") else []
    if not clips:
        return redirect(url_for("test_links_page", error="Those clips aren't available on this server."))
    steps = tastetest.frozen(tastetest.deck(source, clips, uuid.uuid4().hex[:12]))
    lid = accounts.create_test_link(u["id"], request.form.get("label"), source, steps)
    if not lid:
        return redirect(url_for("test_links_page", error=f"You have {accounts.MAX_TEST_LINKS} links, which is the "
                                "limit. Delete one you've finished with."))
    return redirect(url_for("test_link_page", link_id=lid))


def _my_link(link_id):
    u = _require_user()
    link = accounts.test_link(u["id"], link_id)
    if not link:
        abort(404)
    return u, link


@app.get("/find/test/links/<int:link_id>")
def test_link_page(link_id):
    """One sent test: its link, everyone's answers side by side, and each person's own."""
    import tastetest
    u, link = _my_link(link_id)
    responses = accounts.test_responses(u["id"], link_id)
    for r in responses:
        r["picks"] = tastetest.clean_answers(link["steps"], r["picks"])
        r["result"] = tastetest.score(link["steps"], r["picks"])
    view = tastetest.compare(link["steps"], [r["picks"] for r in responses])
    return render_template("test_link.html", link=link, responses=responses, view=view, words=_test_words(),
                           roles=tastetest.ROLES, wants=tastetest.WANTS, max_responses=accounts.MAX_RESPONSES)


@app.get("/find/test/links/<int:link_id>.csv")
def test_link_csv(link_id):
    import csv
    import tastetest
    u, link = _my_link(link_id)
    buf = io.StringIO()
    csv.writer(buf).writerows(tastetest.csv_rows(link["steps"], accounts.test_responses(u["id"], link_id)))
    name = re.sub(r"[^\w\-]+", "_", link["label"])[:40] or "tag-test"
    return Response("﻿" + buf.getvalue(), mimetype="text/csv",  # the mark makes Excel read it as UTF-8
                    headers={"Content-Disposition": f'attachment; filename="{name}-answers.csv"'})


@app.post("/find/test/links/<int:link_id>/open")
def test_link_open(link_id):
    u, link = _my_link(link_id)
    accounts.set_test_link_open(u["id"], link_id, request.form.get("on") == "1")
    return redirect(url_for("test_link_page", link_id=link_id))


@app.post("/find/test/links/<int:link_id>/delete")
def test_link_delete(link_id):
    u, link = _my_link(link_id)
    accounts.delete_test_link(u["id"], link_id)
    return redirect(url_for("test_links_page"))


@app.post("/find/test/links/<int:link_id>/responses/<int:response_id>/delete")
def test_response_delete(link_id, response_id):
    u, link = _my_link(link_id)
    accounts.delete_test_response(u["id"], link_id, response_id)
    return redirect(url_for("test_link_page", link_id=link_id))


# ---------------------------------------------------------------- practice mode (practice.py)
PRACTICE_DIR = DATA_DIR / "practice"
PRACTICE_ID = re.compile(r"^[0-9a-f]{32}$")
SCORE_EXTS = (".musicxml", ".xml", ".mxl", ".mid", ".midi")


def _practice_owner(create=False):
    """Whose scores: the account, or this browser (no account needed; a browser's scores are kept a week)."""
    u = current_user()
    if u:
        return f"u{u['id']}"
    b = _browser_id(create=create)
    return f"b{b}" if b else None


def _my_score(sid):
    import practice
    owner = _practice_owner()
    sc = accounts.practice_score(owner, sid) if owner and PRACTICE_ID.match(sid) else None
    if not sc:
        abort(404)
    try:
        prepared = json.loads((PRACTICE_DIR / sid / "prepared.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        abort(404)
    return owner, sc, prepared, practice


def _clear_old_practice():
    for owner, sid in accounts.old_browser_scores():
        if accounts.delete_practice_score(owner, sid):
            shutil.rmtree(PRACTICE_DIR / sid, ignore_errors=True)


def _analysis_sheets(u):
    """Sheet music the app made from your saved analyses (MusicXML), to practise from."""
    out = []
    for it in accounts.history(u["id"])[:100] if u else []:
        for f in sorted((DATA_DIR / it["job_id"] / "output" / "sheets").glob("*.musicxml")):
            out.append({"job": it["job_id"], "file": f.name, "label": f"{it['title']}: {f.stem.replace('_', ' ')}"})
    return out[:60]


@app.get("/practice")
def practice_page():
    """Practice a written song: your scores, where you left off, and adding one."""
    owner = _practice_owner()
    scores = accounts.practice_scores(owner) if owner else []
    recent = []  # the scores practised most recently, with what that time said to do next
    for sc in [s for s in scores if s["last_take"]][:3]:
        last = accounts.takes(sc["id"], limit=1)
        if last:
            r = last[0]["report"]
            todo = r.get("next") if r.get("kind") == "session" else r.get("suggestions")
            recent.append({"score": sc, "when": last[0]["created"], "kind": r.get("kind") or "take",
                           "todo": [t["text"] for t in (todo or [])[:2]]})
    return render_template("practice_list.html", scores=scores, recent=recent,
                           sheets=_analysis_sheets(current_user()), error=request.args.get("error"),
                           max_scores=accounts.MAX_PRACTICE_SCORES, keep_days=accounts.BROWSER_SCORE_DAYS)


def _job_sheets(job_id):
    """The sheet music an analysis made (MusicXML), by track: [{file, track}]."""
    d = DATA_DIR / job_id / "output" / "sheets"
    stems = {re.sub(r"[^\w.\-]+", "_", Path(r["file"]).stem): Path(r["file"]).stem for _, r in tracks_of(job_id)}
    out = []
    for f in sorted(d.glob("*.musicxml")) if d.is_dir() else []:
        low = f.stem.endswith("_low_part")  # musicanalyze.export_sheets names them <track>_bass / <track>_low_part
        stem = f.stem[:-len("_low_part")] if low else f.stem.removesuffix("_bass")
        out.append({"file": f.name, "track": stems.get(stem, stem.replace("_", " ")),
                    "part": "lowest part" if low else "bass"})
    return out


def _practice_panel(job_id):
    """Practice mode on an analysis: its sheet music to practise (and the score you already practise from it, with
    what to work on next), and each track's key, tempo, meter and chord loops to play over."""
    owner = _practice_owner()
    sheets = _job_sheets(job_id)
    mine = accounts.practice_from(owner, [f"{job_id}/{sh['file']}" for sh in sheets])
    for sh in sheets:
        sc = mine.get(f"{job_id}/{sh['file']}")
        sh["score"] = sc
        if sc:
            last = accounts.takes(sc["id"], limit=1)
            r = last[0]["report"] if last else {}
            todo = r.get("next") if r.get("kind") == "session" else r.get("suggestions")
            sh["todo"] = [t["text"] for t in (todo or [])[:2]]
    tracks = []
    for _, r in tracks_of(job_id):
        loops = [{"chords": l["chords"], "key": l.get("key") or r.get("key")} for l in r.get("loops") or []
                 if len(l.get("chords") or []) >= 2][:4]
        tracks.append({"name": Path(r["file"]).stem, "key": r.get("key"), "tempo": r.get("tempo_bpm"),
                       "meter": (r.get("meter") or {}).get("label"), "loops": loops})
    return {"sheets": sheets, "tracks": tracks}


@app.post("/practice")
def practice_add():
    import practice
    u = current_user()
    owner = _practice_owner(create=True)
    if accounts.practice_count(owner) >= accounts.MAX_PRACTICE_SCORES:
        return redirect(url_for("practice_page", error=f"You have {accounts.MAX_PRACTICE_SCORES} scores, which is "
                                "the limit. Delete one you've finished with."))
    _clear_old_practice()
    f = request.files.get("score")
    try:
        if f and f.filename:
            if not f.filename.lower().endswith(SCORE_EXTS):
                raise practice.ScoreError("Choose a MusicXML (.musicxml, .xml, .mxl) or MIDI (.mid) file. For a PDF or a "
                                          "photo of sheet music, open it in MuseScore first and export MusicXML.")
            data, name, source = f.read(practice.MAX_SCORE_BYTES + 1), f.filename, "midi" if f.filename.lower().endswith((".mid", ".midi")) else "musicxml"
            origin = ""
        elif request.form.get("sheet"):
            # an analysis's sheet music: anyone who can open the analysis (its owner, the browser that ran it, or
            # anyone with the link to a demo or a shared one) can practise from it
            job, _, fname = request.form["sheet"].partition("/")
            if not (JOB_ID.match(job) and re.match(r"^[\w\-. ]+\.musicxml$", fname)):
                abort(404)
            path = get_job_dir(job) / "output" / "sheets" / fname
            if not path.is_file():
                abort(404)
            data, name, source, origin = path.read_bytes(), fname, "analysis", f"{job}/{fname}"
        else:
            raise practice.ScoreError("Choose a score file first.")
        xml = practice.to_musicxml(data, name)
        prepared = practice.prepare(xml)
    except practice.ScoreError as e:
        return redirect(url_for("practice_page", error=str(e)))
    sid = uuid.uuid4().hex
    d = PRACTICE_DIR / sid
    d.mkdir(parents=True)
    (d / "score.musicxml").write_text(xml, encoding="utf-8")
    (d / "prepared.json").write_text(json.dumps(prepared), encoding="utf-8")
    title = (request.form.get("title") or "").strip() or prepared["title"] or Path(name).stem.replace("_", " ")
    accounts.add_practice_score(owner, sid, title, source, origin)
    return redirect(url_for("practice_score_page", sid=sid))


@app.get("/practice/<sid>")
def practice_score_page(sid):
    """Practise one score: the music on screen, the microphone listening in this browser, a report after each take."""
    owner, sc, prepared, practice = _my_score(sid)
    history = accounts.takes(sid, limit=40)
    takes = [t for t in history if t["report"].get("kind") != "session"][:20]
    sessions = [t for t in history if t["report"].get("kind") == "session"][:20]
    mode = request.args.get("mode") if request.args.get("mode") in ("take", "session") else \
        ("session" if history and history[0]["report"].get("kind") == "session" else "take")
    return render_template("practice.html", sc=sc, prepared=prepared,
                           events=[{k: e[k] for k in ("t", "bar", "ids", "pitches", "dur")} for e in prepared["events"]],
                           takes=takes, sessions=sessions, mode=mode,
                           last=history[0]["report"] if history else None,
                           rules={"chord": practice.CHORD_MATCH, "timing": practice.TIMING_MS,
                                  "tuning": practice.TUNING_CENTS, "look": practice.LOOK_JUMP,
                                  "break": practice.BREAK_SEC, "stop": practice.STOP_SEC,
                                  "same": practice.SAME_PASSAGE, "streak": practice.CLEAN_STREAK,
                                  "up": practice.SPEED_UP, "down": practice.SLOW_DOWN})


@app.post("/practice/<sid>/takes")
def practice_take(sid):
    """One take, as heard in the browser -> the report (and it's kept with the score's takes)."""
    owner, sc, prepared, practice = _my_score(sid)
    body = request.get_json(silent=True) or {}
    clean = _heard(body.get("played"), practice.MAX_PLAYED)
    if not clean:
        return jsonify({"error": "We didn't hear any notes. Check the microphone level, then try again."}), 400
    click = body.get("click") if isinstance(body.get("click"), dict) else None
    if click and not (isinstance(click.get("start"), (int, float)) and isinstance(click.get("scale"), (int, float))
                      and 0.2 <= click["scale"] <= 2):
        click = None
    scale = body.get("scale") if isinstance(body.get("scale"), (int, float)) and 0.2 <= body["scale"] <= 2 else 1.0
    previous = [t["report"] for t in accounts.takes(sid, limit=40) if t["report"].get("kind") != "session"][:5]
    report = practice.judge(prepared, clean, click=click, previous=previous)
    settings = {"click": bool(click), "scale": round(scale, 2), "notes_heard": len(clean)}
    keep = {k: v for k, v in report.items() if k != "marks"}
    tid = accounts.add_take(sid, settings, keep)
    return jsonify({"take": tid, "report": report})


def _heard(played, limit):
    """What the browser says it heard, checked: [{t, pitch or None, pcs}]."""
    clean = []
    for p in played[:limit] if isinstance(played, list) else []:
        if not isinstance(p, dict) or not isinstance(p.get("t"), (int, float)):
            continue
        pitch = p.get("pitch") if isinstance(p.get("pitch"), (int, float)) and 20 <= p["pitch"] <= 120 else None
        pcs = [int(x) % 12 for x in (p.get("pcs") or [])[:12] if isinstance(x, (int, float))]
        clean.append({"t": float(p["t"]), "pitch": pitch, "pcs": pcs})
    return clean


@app.post("/practice/<sid>/sessions")
def practice_session(sid):
    """A session of working on passages, as heard in the browser -> the report (kept with the score's history).
    Also what the browser sends when the page is closed mid-session, so the practice isn't lost."""
    owner, sc, prepared, practice = _my_score(sid)
    body = request.get_json(silent=True) or {}
    played = _heard(body.get("played"), practice.MAX_SESSION_PLAYED)
    if not played:
        return jsonify({"error": "We didn't hear any notes. Check the microphone level, then try again."}), 400
    n = len(prepared["events"])
    loop = body.get("loop") if isinstance(body.get("loop"), dict) else None
    loop = (loop["from"], loop["to"]) if loop and all(isinstance(loop.get(k), int) for k in ("from", "to")) \
        and 0 <= loop["from"] <= loop["to"] < n else None
    scale = body.get("scale") if isinstance(body.get("scale"), (int, float)) and 0.2 <= body["scale"] <= 2 else 1.0
    previous = [dict(t["report"], created=t["created"]) for t in accounts.takes(sid, limit=10)]
    report = practice.session(prepared, played, loop=loop, scale=scale, previous=previous)
    keep = {k: v for k, v in report.items() if k not in ("marks", "last_marks")}
    tid = accounts.add_take(sid, {"kind": "session", "scale": round(scale, 2), "loop": list(loop) if loop else None,
                                  "notes_heard": len(played)}, keep)
    return jsonify({"take": tid, "report": report})


@app.post("/practice/<sid>/delete")
def practice_delete(sid):
    owner = _practice_owner()
    if owner and PRACTICE_ID.match(sid) and accounts.delete_practice_score(owner, sid):
        shutil.rmtree(PRACTICE_DIR / sid, ignore_errors=True)
    return redirect(url_for("practice_page"))


@app.post("/analyze")
def analyze():
    uploads = [f for f in request.files.getlist("tracks") if f and f.filename]
    tags_mode = request.form.get("mode") == "tags"
    style_mode = request.form.get("mode") == "style"
    playlist = (request.form.get("playlist") or "").strip()[:500]
    songs = (request.form.get("songs") or "")[:8000]
    description = (request.form.get("description") or "").strip()[:300]
    if tags_mode and playlist and not re.match(r"^(https?://|spotify:)", playlist):
        return form_page("That playlist link doesn't look right. It should start with https://, like a link "
                         "copied from Spotify or YouTube.", 400)
    if not uploads and not (tags_mode and (playlist or songs.strip() or description)):
        return form_page("Choose at least one audio file to get started." if not tags_mode else
                         "Add a few songs first (upload them, paste a playlist link or type their names), or "
                         "describe what you're after.", 400)
    if style_mode and len(uploads) < 2:
        return form_page("Add at least two tracks: a style is what they have in common."
                         + (" Or open Your style to read it from the tracks you've saved." if current_user() else ""),
                         400)
    if len(uploads) > MAX_FILES:
        return form_page(f"That's more than {MAX_FILES} files. Upload up to {MAX_FILES} at a time.", 400)

    if _too_many_uploads():
        return form_page(f"You've started {UPLOADS_PER_HOUR} analyses in the last hour, which is our limit. "
                         "Give it a little while and try again.", 429)
    cleanup_old_jobs()
    job_id = uuid.uuid4().hex
    d = DATA_DIR / job_id
    (d / "input").mkdir(parents=True)
    saved = []
    for f in uploads:
        name = secure_filename(f.filename) or "track"
        if Path(name).suffix.lower() not in ma.AUDIO_EXTS:
            continue
        stem, ext, n = Path(name).stem, Path(name).suffix, 2
        while (d / "input" / name).exists():  # keep duplicate names distinct
            name, n = f"{stem}_{n}{ext}", n + 1
        f.save(d / "input" / name)
        saved.append(name)
    if not saved and uploads and not (tags_mode and (playlist or songs.strip() or description)):
        shutil.rmtree(d, ignore_errors=True)
        return form_page("We can't read any of those files. Try mp3, wav, m4a, flac, ogg or aac.", 400)
    references = []  # songs the musician admires, to measure their tracks against (up to ma.MAX_REFERENCES)
    ref_uploads = [f for f in request.files.getlist("reference") if f and f.filename] if not (tags_mode or style_mode) else []
    if len(ref_uploads) > ma.MAX_REFERENCES:
        shutil.rmtree(d, ignore_errors=True)
        return form_page(f"Up to {ma.MAX_REFERENCES} songs you admire at a time, please.", 400)
    for ref_upload in ref_uploads:
        name = secure_filename(ref_upload.filename) or "reference"
        if Path(name).suffix.lower() not in ma.AUDIO_EXTS:
            shutil.rmtree(d, ignore_errors=True)
            return form_page(f"We can't read {name}. Try mp3, wav, m4a, flac, ogg or aac.", 400)
        (d / "reference").mkdir(exist_ok=True)
        stem, ext, n = Path(name).stem, Path(name).suffix, 2
        while (d / "reference" / name).exists():
            name, n = f"{stem}_{n}{ext}", n + 1
        ref_upload.save(d / "reference" / name)
        references.append(name)

    ahead = job_queue.qsize()
    if tags_mode:  # finding music: none of the musician's options apply
        write_status(d, state="queued", mode="tags", files=saved, visitor=_browser_id(create=True), playlist=playlist, songs=songs,
                     description=description, created=time.time(),
                     message=f"You're in line, with {ahead} ahead of you…" if ahead else "Starting…")
    else:
        # "style": the same analysis of every track, read together on the result page (no AI: it's per track)
        write_status(d, state="queued", mode="style" if style_mode else "musician", files=saved, references=references,
                     visitor=_browser_id(create=True),
                     memory=user_memory(current_user()),  # None unless signed in with the memory switched on
                     use_ai=bool(LLM and request.form.get("ai")) and not style_mode,
                     melody=(request.form.get("melody") or "")[:2000],
                     context=ma.clean_context(request.form.getlist("instruments"), request.form.get("genre")),
                     created=time.time(),
                     message=f"You're in line, with {ahead} ahead of you…" if ahead else "Starting…")
    u = current_user()
    if u:  # signed in: goes straight into their history
        accounts.save_job(u["id"], job_id, _job_title(d))
    job_queue.put(job_id)
    return redirect(url_for("job", job_id=job_id))


# Each report section's key (for folding and for remembering which parts a musician uses), by a word of its title
SECTION_WORDS = [("admire", "you admire"), ("picture", "Picture of the track"), ("harmony", "Harmony"), ("structure", "Structure"),
                 ("energy", "Energy"), ("instruments", "Instruments"), ("melody", "Melody"), ("dna", "Shared DNA"),
                 ("groove", "Groove"), ("producer", "Producer"), ("past", "earlier tracks"),
                 ("gaps", "what's missing"), ("ideas", "Ideas to try"), ("ai", "AI brainstorm"),
                 ("sheet", "Sheet music"), ("midi", "MIDI")]
assert {k for k, _ in SECTION_WORDS} == set(accounts.INTEREST_SECTIONS)
SECTION_NAMES = {"admire": "Songs you admire", "picture": "Picture", "harmony": "Harmony", "structure": "Structure", "energy": "Energy & mood",
                 "instruments": "Instruments", "melody": "Melody", "dna": "Shared DNA", "groove": "Groove & sound",
                 "producer": "Producer's view", "past": "Earlier tracks", "gaps": "What's missing", "ideas": "Ideas",
                 "ai": "AI ideas", "sheet": "Sheet music", "midi": "MIDI"}


# Everything on a result page a musician can choose to show or hide (the "Show or hide parts" panel): the report's
# own sections (SECTION_NAMES) and the other parts of the page, each marked data-part="<key>" where it's drawn.
# Shown here in this order, by group; the panel lists only the ones a page actually has.
PAGE_PARTS = [
    ("overview", "All your tracks side by side", "Whole report"),
    ("guide", "How to read this report", "Whole report"),
    ("style", "Across these tracks (what they share)", "Whole report"),
    ("blend", "Tracks that blend well", "Whole report"),
    ("explore", "Your chords on Hooktheory and other apps", "Whole report"),
    ("facts", "Length, tempo, key and mode line", "Top of each track"),
    ("inshort", "In short", "Top of each track"),
    ("start", "Where to start", "Top of each track"),
    ("glance", "At-a-glance pictures", "Top of each track"),
    ("gallery", "All the pictures", "Top of each track"),
    ("learn-facts", "The track's facts", "Learn view"),
    ("learn-patterns", "Patterns in your track", "Learn view"),
    ("learn-basics", "The building blocks it uses", "Learn view"),
]
ALL_PARTS = [k for k, _, _ in PAGE_PARTS] + list(SECTION_NAMES)
assert len(set(ALL_PARTS)) == len(ALL_PARTS)


def part_choices(page_html):
    """[(group, [(key, label)])] for the parts this page has (a part is there if something is marked with it)."""
    has = set(re.findall(r'data-(?:part|sec)="([\w-]+)"', page_html))
    groups = {}
    for k, label, group in PAGE_PARTS[:10]:
        if k in has:
            groups.setdefault(group, []).append((k, label))
    secs = [(k, n) for k, n in SECTION_NAMES.items() if k in has]
    if secs:
        groups["Parts of each track"] = secs
    for k, label, group in PAGE_PARTS[10:]:
        if k in has:
            groups.setdefault(group, []).append((k, label))
    return list(groups.items())


def clean_parts(keys):
    """Only keys we know, each once, in our order (whatever a browser sends)."""
    keys = set(keys) if isinstance(keys, list) else set()
    return [k for k in ALL_PARTS if k in keys]


def section_key(title):
    t = title.lower().replace("’", "'")
    return next((k for k, w in SECTION_WORDS if w.lower() in t), None)


def fold_sections(report_html):
    """Each report section (an <h3> and what follows it, up to the next heading) becomes a <section> with its key.
    Where the report marked the gist (<!--more-->, musicanalyze.MORE), what follows the mark goes into a folded
    "More" box, so each section shows its most important part first."""
    out = []
    for part in re.split(r"(?=<h[23][ >])", report_html):
        m = re.match(r"<h3[^>]*>(.*?)</h3>", part, re.S)
        if not m:
            out.append(part.replace(ma.MORE, ""))
            continue
        title = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
        key = section_key(title) or "other"
        body = part[m.end():]
        if ma.MORE in body:
            gist, rest = body.split(ma.MORE, 1)
            rest = rest.replace(ma.MORE, "")
            if re.sub(r"<[^>]+>|\s", "", rest) or re.search(r"<(svg|table)", rest):
                body = (f'{gist}<details class="more" data-sec="{key}"><summary>More: '
                        f'{html.escape(title)}</summary><div class="more-body">{rest}</div></details>')
            else:
                body = gist + rest
        out.append(f'<section class="rsec" data-sec="{key}" id="sec-{key}">{m.group(0)}{body}</section>')
    return "".join(out)


CHART_SVG = re.compile(r'<svg class="(?:chart|timeline)"[^>]*>.*?</svg>', re.S)


def _chart_name(svg):
    """A short name for a chart, from the start of its accessible label ("Chords over time, coloured by..." ->
    "Chords over time")."""
    m = re.search(r'aria-label="([^"]*)"', svg)
    label = html.unescape(m.group(1)) if m else ""
    label = re.split(r"[.:,(]| with | — ", label, maxsplit=1)[0].strip()
    return label[:42] or "Chart"


# What each track's tabs open on, and in what order, by what the musician gave us: one track on its own is about
# what to try next (ideas and what's missing first); next to a song they admire it's about the comparison.
FOCUS_ORDER = {"ideas": ["ideas", "gaps", "ai"], "admire": ["admire"]}


def _wrap(html_text, pattern, key):
    """Wrap the first match of pattern in a <div data-part="key">, so the musician can hide it."""
    return re.sub(pattern, lambda m: f'<div data-part="{key}">{m.group(0)}</div>', html_text, count=1, flags=re.S)


def mark_intro(intro):
    """The parts at the top of a track (musicanalyze.track_report): the facts line (length, tempo, key, mode), "In
    short", "Where to start" with what's missing most, and the at-a-glance pictures. "You told us" stays: it's what
    the musician typed."""
    intro = _wrap(intro, r'<p><strong><abbr[^>]*data-term="length".*?</p>', "facts")
    intro = _wrap(intro, r"<blockquote>\s*<p><strong>In short:.*?</blockquote>", "inshort")
    intro = _wrap(intro, r"<p><strong>Where to start</strong></p>\s*<ul>.*?</ul>"
                         r"(?:\s*<p><em>What's missing most:.*?</p>)?", "start")
    intro = _wrap(intro, r'<div class="glance">.*?</figure></div>', "glance")
    return intro


def tab_tracks(report_html, focus=None):
    """Each track's report as a summary and tabs: its header, the few plain sentences and the at-a-glance pictures,
    then every other chart of the report as a small picture (a click opens its part), then one tab per section
    (fold_sections' <section>s), each with its own charts. The page script shows one tab at a time; without
    scripts, the tabs are links to the sections, which all stay on the page."""
    out, n = [], 0
    for i, part in enumerate(re.split(r"(?=<h2[ >])", report_html)):
        if not part.startswith("<h2") or '<section class="rsec"' not in part:
            if i == 0:  # above the first track: the tracks side by side (two or more), and the guide to the words
                part = _wrap(part, r"<table>.*?</table>", "overview")
                part = _wrap(part, r"<details><summary>[^<]*How to read this report</summary>.*?</details>", "guide")
            elif part.startswith("<h2") and "blend well" in part[:part.find("</h2>")]:
                part = f'<div data-part="blend">{part}</div>'
            out.append(part)
            continue
        n += 1
        h2_end, first = part.index("</h2>") + 5, part.index('<section class="rsec"')
        head, intro, body = part[:h2_end], part[h2_end:first], part[first:]
        tabs, thumbs, panels, used = [], [], [], set()
        charts_seen = 0
        for sec in re.split(r'(?=<section class="rsec")', body):
            m = re.match(r'<section class="rsec" data-sec="(\w+)" id="sec-\w+">(<h3[^>]*>(.*?)</h3>)', sec, re.S)
            if not m:
                panels.append(sec)
                continue
            key = m.group(1)
            title = html.unescape(re.sub(r"<[^>]+>", "", m.group(3))).strip()
            name = SECTION_NAMES.get(key) or title
            pid = f"t{n}-{key}" + (f"-{len(panels)}" if key in used else "")
            used.add(key)

            def mark(svg_m):
                nonlocal charts_seen
                charts_seen += 1
                cid = f"t{n}c{charts_seen}"
                svg = svg_m.group(0)
                # the summary's copy is a picture only: no timeline links, no playback, nothing to tab to
                thumb = re.sub(r' data-(?:dur|x0|x1|t0|t1|grid|hats|bpm|beats)="[^"]*"', "", svg)
                thumbs.append(f'<button type="button" class="thumb" data-go="{pid}" data-chart="{cid}" data-sec="{key}">'
                              f'<span class="tl"><b>{html.escape(_chart_name(svg))}</b> · {html.escape(name)}</span>'
                              f'{thumb}</button>')
                return svg.replace("<svg ", f'<svg data-chart="{cid}" ', 1)
            sec = CHART_SVG.sub(mark, sec)
            sec = sec.replace(m.group(0)[:m.group(0).index(">") + 1],
                              f'<section class="rsec" data-sec="{key}" id="{pid}" role="tabpanel" '
                              f'aria-label="{html.escape(name)}">', 1)
            tabs.append(f'<a class="tab" role="tab" href="#{pid}" data-go="{pid}" data-sec="{key}">{html.escape(name)}</a>')
            panels.append(sec)
        gallery = (f'<div class="gallery" data-part="gallery" aria-label="Every picture in this report"><p class="eyebrow">All the '
                   f'pictures · click one to open its part</p><div class="thumbs">{"".join(thumbs)}</div></div>'
                   if thumbs else "")
        # a summary picture that opens its own part (musicanalyze.glance marks it with the section's key)
        intro = re.sub(r'data-go-sec="(\w+)"', lambda m: f'data-go="t{n}-{m.group(1)}"', intro)
        intro = mark_intro(intro)
        first = FOCUS_ORDER.get(focus, [])
        pairs = sorted(zip(tabs, panels[-len(tabs):] if tabs else []),
                       key=lambda tp: first.index(tp[0].split('data-sec="')[1].split('"')[0])
                       if tp[0].split('data-sec="')[1].split('"')[0] in first else len(first))
        if tabs:
            tabs, panels = [t for t, _ in pairs], panels[:len(panels) - len(tabs)] + [p for _, p in pairs]
        out.append(f'<article class="track" data-track="{n}" data-focus="{focus or ""}">{head}<div class="tsum">{intro}{gallery}</div>'
                   f'<nav class="tabs" role="tablist" aria-label="Parts of the report">{"".join(tabs)}</nav>'
                   f'{"".join(panels)}</article>')
    return "".join(out)


@app.get("/jobs/<job_id>")
def job(job_id):
    d = get_job_dir(job_id)
    s = read_status(d)
    report_html, midi_files, lessons, explore, practise = None, [], None, [], None
    if s.get("state") == "done" and s.get("mode") == "tags":
        report_md = (d / "output" / "tags_report.md").read_text(encoding="utf-8")
        report_html = markdown.markdown(report_md, extensions=["tables", "fenced_code", "md_in_html"])
        # search links open in a new tab, so the tags stay open while browsing
        report_html = report_html.replace('<a href="http', '<a target="_blank" rel="noopener" href="http')
    elif s.get("state") == "done":
        report_md = (d / "output" / "music_report.md").read_text(encoding="utf-8")
        report_html = markdown.markdown(report_md, extensions=["tables", "fenced_code", "md_in_html"])
        report_html = re.sub(  # turn `midi/x.mid` and `sheets/x.html` mentions into links
            r"<code>((?:midi|sheets)/[\w.\-]+\.(?:mid|musicxml|html))</code>",
            lambda m: f'<a class="midi" href="{url_for("job_file", job_id=job_id, name=m.group(1))}"'
                      + (' target="_blank">' if m.group(1).endswith(".html") else '>')
                      + m.group(1).split("/", 1)[1]
                      + (" ↗" if m.group(1).endswith(".html") else " ↓") + "</a>", report_html)
        # The page's typography carries the headings (docs/STYLE.md); drop the emoji the .md report uses.
        report_html = re.sub("(<(?:h[23]|summary|strong)>)\\s*[\U0001F300-\U0001FAFF☀-➿⬀-⯿️]+\\s*",
                             r"\1", report_html)
        own = [r for _, r in tracks_of(job_id)]
        has_refs = bool(s.get("references"))
        focus = "admire" if has_refs else "ideas" if len(own) == 1 else None
        report_html = tab_tracks(fold_sections(report_html), focus)
        explore = [(r["file"], links) for _, r in tracks_of(job_id) if (links := connect.chord_links(r))]
        if _view() == "learn":  # the educational view, built from the same results (nothing is re-analysed)
            lessons = learn.lesson([r for _, r in tracks_of(job_id)])
            report_html = ""
        elif _view() == "practice":  # practice first: what to practise from it, then the report as usual
            practise = _practice_panel(job_id)
        midi_dir = d / "output" / "midi"
        midi_files = sorted(p.name for p in midi_dir.glob("*.mid")) if midi_dir.is_dir() else []
    u, owner = current_user(), accounts.owner_of(job_id)
    # parts marked outside the report (the template's own): each has its key, so the panel can list it
    extra = " ".join(f'data-part="{k}"' for k, on in (
        ("style", s.get("state") == "done" and s.get("mode") != "tags" and len(tracks_of(job_id)) >= 2
         and (_view() == "pro" or s.get("mode") == "style")),
        ("explore", bool(explore)),
        ("learn-facts", lessons is not None), ("learn-patterns", lessons is not None),
        ("learn-basics", lessons is not None)) if on)
    parts = part_choices((report_html or "") + extra) if s.get("state") == "done" and s.get("mode") != "tags" else []
    teach = bool(u and u.get("memory_on") and owner == u["id"] and s.get("mode") != "tags" and not s.get("demo"))
    meta = next((it for it in accounts.history(u["id"]) if it["job_id"] == job_id), None) \
        if u and owner == u["id"] else None
    used = accounts.interest(u["id"]) if u and u.get("memory_on") else {}
    style_view = None
    # two or more of your own tracks: read together first (what's there in all of them, what none has), then each.
    # Your style belongs to the Pro view (an upload made to read your style shows it in any view: it's what it's for)
    if s.get("state") == "done" and s.get("mode") != "tags" and len(tracks_of(job_id)) >= 2             and (_view() == "pro" or s.get("mode") == "style"):
        style_view = style.profile([{"r": r, "name": Path(r["file"]).stem[:60], "session": job_id,
                                     "when": s.get("created") or 0, "title": ""} for _, r in tracks_of(job_id)])
    return render_template("job.html", job_id=job_id, s=s, report_html=report_html, midi_files=midi_files,
                           interest={k: v["score"] for k, v in used.items()}, remember=bool(u and u.get("memory_on")),
                           section_names=SECTION_NAMES, style_view=style_view, style_pics=style.pictures(style_view),
                           min_tracks=style.MIN_TRACKS,
                           version=ma.CODE_VERSION, saved=owner is not None, demos=demos.DEMOS, teach=teach,
                           creator=is_creator(job_id, s), meta=meta, statuses=accounts.STATUSES,
                           groups=accounts.my_groups(u["id"]) if meta else [],
                           shared_groups=accounts.shared_groups(job_id) if meta else set(),
                           projects=accounts.projects(u["id"]) if meta else [],
                           expires=(s.get("created") or s.get("updated") or time.time()) + JOB_TTL_HOURS * 3600,
                           fields=accounts.CORRECTABLE, corrected=request.args.get("corrected"), lessons=lessons,
                           practise=practise,
                           explore=explore, parts=parts, hidden=accounts.hidden_parts(u["id"]) if u else None,
                           post=accounts.post_for_job(job_id),
                           my_recordings=accounts.recordings(u["id"]) if meta else [])


@app.post("/prefs/parts")
def save_parts():
    """The report parts a signed-in musician hides, kept on their account so every device shows the same. (Signed
    out, the page keeps the choice in the browser instead and never sends it.)"""
    u = current_user()
    if not u:
        return jsonify({"ok": False, "error": "sign in to keep this on your account"}), 401
    keys = clean_parts((request.get_json(silent=True) or {}).get("hidden"))
    accounts.set_hidden_parts(u["id"], keys)
    return jsonify({"ok": True, "hidden": keys})


@app.get("/jobs/<job_id>/status")
def job_status(job_id):
    s = read_status(get_job_dir(job_id))
    return jsonify(state=s.get("state"), message=s.get("message"), ai_pending=bool(s.get("ai_pending")))


@app.get("/jobs/<job_id>/files/<path:name>")
def job_file(job_id, name):
    return send_from_directory(get_job_dir(job_id) / "output", name,
                               as_attachment=name.endswith((".mid", ".musicxml")))


@app.get("/jobs/<job_id>/download.zip")
def job_zip(job_id):
    out = get_job_dir(job_id) / "output"
    if not out.is_dir():
        abort(404)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(out))
    buf.seek(0)
    return send_file(buf, mimetype="application/zip", as_attachment=True, download_name="music-analysis.zip")


# ---------------------------------------------------------------- the theory library (shared by Pro and Learn)

@app.get("/theory")
def theory():
    q = request.args.get("q", "")[:60]
    groups = lexicon.grouped(q)
    return render_template("theory.html", groups=groups, q=q, total=sum(len(v) for v in groups.values()))


@app.get("/theory/<slug>")
def theory_term(slug):
    e = lexicon.get(slug)
    if not e:
        abort(404)
    related = [x for x in (lexicon.get(s) for s in e["related"]) if x]
    return render_template("term.html", e=e, related=related)


# ---------------------------------------------------------------- the community: share a track, talk about it

def _post_card(p):
    """What a post shows of its analysis: the first track's headline numbers, its timeline, the patterns found."""
    tracks = tracks_of(p["job_id"])
    r = tracks[0][1] if tracks else None
    if not r:
        return {**p, "track": None}
    cards = learn.patterns(r)
    return {**p, "track": {"file": r["file"], "key": r.get("key"), "duration": r.get("duration"),
                           "tempo": f"{r['tempo_bpm']:.0f} BPM" if r.get("tempo_bpm") else None,
                           "meter": (r.get("meter") or {}).get("label"), "timeline": ma.timeline_svg(r),
                           "patterns": [c["entry"] for c in cards if c["main"]][:4], "more": len(tracks) - 1}}


@app.get("/community")
def community():
    q = request.args.get("q", "")[:60]
    return render_template("community.html", posts=[_post_card(p) for p in accounts.posts(q=q)], q=q)


@app.post("/jobs/<job_id>/post")
def job_post(job_id):
    """Share one of your saved analyses in the community."""
    u = _require_user()
    rec = request.form.get("recording")
    pid, error = accounts.create_post(u["id"], job_id, request.form.get("title", ""), request.form.get("body", ""),
                                      int(rec) if rec and rec.isdigit() else None)
    if error:
        abort(403 if "own" in error else 400, error)
    return redirect(url_for("community_post", post_id=pid))


def _visible_post(post_id):
    p = accounts.post(post_id)
    u = current_user()
    if not p or (p["hidden"] and not (u and u["id"] == p["user_id"])):
        abort(404)
    return p


@app.get("/community/<int:post_id>")
def community_post(post_id):
    p = _post_card(_visible_post(post_id))
    return render_template("post.html", p=p, comments=accounts.comments(post_id), error=request.args.get("error"),
                           max_comment=accounts.COMMENT_LEN)


@app.get("/community/<int:post_id>/audio")
def community_audio(post_id):
    """The recording the musician chose to share with their post (only that one, only while it's posted)."""
    p = _visible_post(post_id)
    rec = accounts.recording(p["user_id"], p["recording_id"]) if p.get("recording_id") else None
    path = REC_DIR / str(p["user_id"]) / rec["file"] if rec else None
    if not path or not path.is_file():
        abort(404)
    return send_file(path, mimetype=REC_MIME.get(path.suffix.lower(), "application/octet-stream"), conditional=True,
                     max_age=0)


@app.post("/community/<int:post_id>/comment")
def community_comment(post_id):
    u = _require_user()
    _visible_post(post_id)
    _, error = accounts.add_comment(u["id"], post_id, request.form.get("body", ""))
    return redirect(url_for("community_post", post_id=post_id, error=error) + ("" if error else "#comments"))


@app.post("/community/comment/<int:comment_id>/delete")
def community_comment_delete(comment_id):
    u = _require_user()
    pid = accounts.delete_comment(u["id"], comment_id)
    if pid is None:
        abort(403)
    return redirect(url_for("community_post", post_id=pid) + "#comments")


@app.post("/community/<int:post_id>/delete")
def community_post_delete(post_id):
    u = _require_user()
    if not accounts.delete_post(u["id"], post_id):
        abort(403)
    return redirect(url_for("community"))


@app.post("/community/report")
def community_report():
    """Report a post or a comment: after a few different people do, it's hidden."""
    u = _require_user()
    kind, item = request.form.get("kind"), request.form.get("id", "")
    accounts.flag(u["id"], kind, int(item) if item.isdigit() else -1)
    nxt = _safe_next(url_for("community")).split("#")[0]
    return redirect(nxt + ("&" if "?" in nxt else "?") + "reported=1")


@app.errorhandler(413)
def too_large(_e):
    return form_page(f"That upload is too big. Keep it under {MAX_UPLOAD_MB} MB in total.", 413)


if __name__ == "__main__":
    # Development server only — use gunicorn (see top of file / README) on a real server.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), threaded=True)
