"""Authenticated submission API and serialized host CPU → Pi coordinator."""

import asyncio
import fcntl
import hashlib
import hmac
import html
import json
import os
import re
import secrets
import signal
import sqlite3
import sys
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from benchmark.ranking import FRONTIER_REQUIREMENTS, rank_group
from benchmark.scoring import POLICY
from benchmark.submission_metadata import SubmissionMetadata

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("BENCH_DATA_DIR", ROOT / "data")).resolve()
DATASET = Path(
    os.environ.get("BENCH_DATASET", Path.home() / "Downloads/fast-ai-coco")
).resolve()
INVITE = os.environ.get("BENCH_INVITE_SECRET", "")
PI_TOKEN = os.environ.get("BENCH_PI_TOKEN", "")
PI_URL = os.environ.get("BENCH_PI_URL", "http://192.168.1.5:8011").rstrip("/")
LIMIT = int(os.environ.get("BENCH_EVAL_LIMIT", "0"))
THRESHOLD = float(os.environ.get("BENCH_GT_THRESHOLD", "0.3"))
EVAL_TIMEOUT = int(os.environ.get("BENCH_EVAL_TIMEOUT", "1800"))
EVAL_THREADS = int(os.environ.get("BENCH_EVAL_THREADS", "2"))
ACCURACY_BACKEND = "litert-cpu-v1"
MAX_UPLOAD = 32 * 1024 * 1024
worker_process = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Commit successful transactions and always release the SQLite connection."""
    db = sqlite3.connect(DATA / "benchmark.sqlite", timeout=30)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def update(job_id: str, **values: str | int | float | bytes | None) -> None:
    values["updated_at"] = now()
    with connect() as db:
        db.execute(
            "UPDATE submissions SET "
            + ", ".join(f"{k}=?" for k in values)
            + " WHERE id=?",
            [*values.values(), job_id],
        )


async def evaluate(job: dict[str, Any]) -> dict[str, Any]:
    """Run one disposable CPU worker and kill its process group on cancellation."""
    global worker_process
    folder = DATA / "submissions" / job["id"]
    result, progress = folder / "cpu.json", folder / "progress.json"
    command = [
        sys.executable,
        "-m",
        "benchmark.cpu_worker",
        "--model",
        str(folder / "model.tflite"),
        "--dataset",
        str(DATASET),
        "--input-size",
        str(job["input_size"]),
        "--output-size",
        str(job["output_size"]),
        "--threshold",
        str(THRESHOLD),
        "--limit",
        str(LIMIT),
        "--threads",
        str(EVAL_THREADS),
        "--result",
        str(result),
        "--progress",
        str(progress),
    ]
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("BENCH_", "PI_BENCH_"))
    }
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    with (folder / "cpu.log").open("wb") as log:
        worker_process = await asyncio.create_subprocess_exec(
            *command, cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True
        )
        started = time.monotonic()
        try:
            while worker_process.returncode is None:
                if time.monotonic() - started > EVAL_TIMEOUT:
                    raise TimeoutError(
                        f"CPU evaluation exceeded {EVAL_TIMEOUT} seconds"
                    )
                if progress.exists():
                    update(job["id"], progress_json=progress.read_text())
                await asyncio.sleep(0.5)
            await worker_process.wait()
            info = (
                json.loads(result.read_text())
                if result.exists()
                else {"error": "CPU worker exited without results"}
            )
            if worker_process.returncode or "error" in info:
                raise ValueError(info.get("error", "CPU worker failed"))
            return info
        finally:
            if worker_process.returncode is None:
                try:
                    os.killpg(worker_process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await worker_process.wait()
            worker_process = None


async def benchmark_on_pi(job: dict[str, Any]) -> dict[str, Any]:
    """Upload the same artifact for authenticated, invoke-only CPU timing."""
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(200, connect=10), trust_env=False
    ) as client:
        model_path = DATA / "submissions" / job["id"] / "model.tflite"
        with model_path.open("rb") as model:
            response = await client.post(
                PI_URL + "/benchmark",
                headers={"X-Benchmark-Token": PI_TOKEN},
                data=dict(input_size=job["input_size"], output_size=job["output_size"]),
                files={"model": ("model.tflite", model, "application/octet-stream")},
            )
    if response.status_code != 200:
        raise ValueError(
            f"Pi benchmark failed ({response.status_code}): {response.text[:1000]}"
        )
    return response.json()


def completed_result(
    job: dict[str, Any], accuracy: dict[str, Any], speed: dict[str, Any]
) -> dict[str, Any]:
    """Build the public result without the large per-image accuracy report."""
    mean_scores = accuracy["summary"]["mean"]
    return dict(
        submission_id=job["id"],
        iou=mean_scores["iou"],
        precision=mean_scores["precision"],
        fdr=mean_scores["fdr"],
        fps=speed["fps"],
        model_size_bytes=job["model_size_bytes"],
        accuracy={key: value for key, value in accuracy.items() if key != "per_image"},
        pi=speed,
    )


def comparison_group(job: dict[str, Any], speed: dict[str, Any]) -> str:
    """Encode the existing ordered configuration key used by stored leaderboards."""
    configuration = [
        job["input_size"],
        job["output_size"],
        POLICY,
        THRESHOLD,
        LIMIT,
        speed["hardware"],
        speed["runtime"],
        speed["threads"],
    ]
    return json.dumps(configuration, separators=(",", ":"))


async def process_queue() -> None:
    """Finish host CPU accuracy and Pi timing before admitting the next job."""
    while True:
        with connect() as db:
            row = db.execute(
                "SELECT * FROM submissions WHERE status='queued' ORDER BY created_at,id LIMIT 1"
            ).fetchone()
        if row is None:
            await asyncio.sleep(0.5)
            continue
        job = dict(row)
        try:
            update(job["id"], status="cpu_evaluation")
            accuracy = await evaluate(job)
            update(
                job["id"],
                status="pi_benchmark",
                progress_json=json.dumps(dict(phase="pi_benchmark")),
            )
            speed = await benchmark_on_pi(job)
            result = completed_result(job, accuracy, speed)
            group = comparison_group(job, speed)
            update(
                job["id"],
                status="completed",
                result_json=json.dumps(result),
                group_key=group,
                progress_json=json.dumps(dict(phase="complete")),
            )
        except asyncio.CancelledError:
            update(
                job["id"],
                status="interrupted",
                error="Service stopped during submission",
            )
            raise
        except TimeoutError as error:
            update(job["id"], status="timed_out", error=str(error))
        except httpx.RequestError as error:
            update(
                job["id"],
                status="infrastructure_error",
                error=f"Pi service connection failed: {error}",
            )
        except Exception as error:
            update(job["id"], status="rejected", error=str(error)[:2000])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize persistence, hold the single-coordinator lock, and run the queue."""
    if min(len(INVITE), len(PI_TOKEN)) < 32:
        raise RuntimeError(
            "Configure strong BENCH_INVITE_SECRET and BENCH_PI_TOKEN secrets"
        )
    if not (DATASET / "annotations/instances_val2017.json").is_file():
        raise RuntimeError("COCO validation annotations not found")
    if not 0 < THRESHOLD <= 1:
        raise RuntimeError("GT threshold must be in (0,1]")
    if EVAL_THREADS < 1 or EVAL_TIMEOUT < 1:
        raise RuntimeError("Evaluation threads and timeout must be positive")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "submissions").mkdir(exist_ok=True)
    lock = (DATA / "server.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(
            "Only one evaluation server/worker is allowed for this data directory"
        )
    with connect() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS agents (
                id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, key_hash TEXT UNIQUE NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS submissions (
                id TEXT PRIMARY KEY, agent_id TEXT NOT NULL, model_name TEXT NOT NULL,
                input_size INTEGER NOT NULL, output_size INTEGER NOT NULL, model_size_bytes INTEGER NOT NULL,
                model_sha256 TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                result_json TEXT, error TEXT, progress_json TEXT, group_key TEXT);
        """)
        # Additive migration preserves historical submissions and agent keys.
        columns = {row["name"] for row in db.execute("PRAGMA table_info(submissions)")}
        if "metadata_json" not in columns:
            db.execute("ALTER TABLE submissions ADD COLUMN metadata_json TEXT")
        db.execute(
            "UPDATE submissions SET status='interrupted', error='Server restarted during job' "
            "WHERE status IN ('waiting_for_gpu','gpu_evaluation','cpu_evaluation','pi_benchmark')"
        )
    task = asyncio.create_task(process_queue())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        lock.close()


app = FastAPI(title="Autoresearch segmentation benchmark", lifespan=lifespan)
VIEWER = ROOT / "benchmark/viewer"
app.mount("/viewer-assets", StaticFiles(directory=VIEWER), name="viewer-assets")


def viewer_model(job_id: str) -> sqlite3.Row:
    """Expose completed demo artifacts only; never expose datasets or full reports."""
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(404, "Completed model not found")
    with connect() as db:
        row = db.execute(
            "SELECT id,model_name,input_size,output_size,model_size_bytes,model_sha256 "
            "FROM submissions WHERE id=? AND status='completed'", (job_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Completed model not found")
    return row


@app.get("/view/try")
async def try_model() -> FileResponse:
    """Human-facing browser demo; there is no host or Pi inference endpoint."""
    return FileResponse(VIEWER / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/view/models/{job_id}")
async def viewer_model_details(job_id: str) -> dict[str, Any]:
    row = viewer_model(job_id)
    return {
        **dict(row),
        "artifact_url": f"/view/artifacts/{job_id}",
    }


@app.get("/view/artifacts/{job_id}")
async def viewer_artifact(job_id: str) -> FileResponse:
    """Public like the leaderboard; sandbox agent policies do not allow this route."""
    viewer_model(job_id)
    folder = (DATA / "submissions").resolve()
    path = (folder / job_id / "model.tflite").resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        raise HTTPException(404, "Model artifact not found")
    return FileResponse(
        path, media_type="application/octet-stream", filename=f"{job_id}.tflite",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


def experiment_details(job_id: str) -> dict[str, Any]:
    """Public context and comparisons for completed work, without per-image data."""
    viewer_model(job_id)
    with connect() as db:
        row = db.execute(
            "SELECT s.*,a.name AS agent_name FROM submissions s JOIN agents a ON a.id=s.agent_id "
            "WHERE s.id=?", (job_id,),
        ).fetchone()
        metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else None
        metrics = submission_brief(row)["result"]
        parents = []
        for parent_id in (metadata or {}).get("parent_submission_ids", []):
            parent = db.execute(
                "SELECT s.*,a.name AS agent_name FROM submissions s JOIN agents a ON a.id=s.agent_id "
                "WHERE s.id=? AND s.status='completed'", (parent_id,),
            ).fetchone()
            if parent is None:
                parents.append({"submission_id": parent_id, "available": False})
                continue
            parent_metrics = submission_brief(parent)["result"]
            comparable = bool(
                row["group_key"] and parent["group_key"]
                and json.loads(row["group_key"]) == json.loads(parent["group_key"])
                and metrics and parent_metrics
            )
            delta = None
            relationship = "different_configuration"
            if comparable:
                delta = {
                    key: metrics[key] - parent_metrics[key]
                    for key in ("iou", "precision", "fps", "model_size_bytes")
                }
                gains = [delta["iou"], delta["precision"], delta["fps"], -delta["model_size_bytes"]]
                if all(value == 0 for value in gains):
                    relationship = "unchanged"
                elif all(value >= 0 for value in gains):
                    relationship = "dominates_parent"
                elif all(value <= 0 for value in gains):
                    relationship = "dominated_by_parent"
                else:
                    relationship = "tradeoff"
            parents.append({
                "submission_id": parent_id, "available": True,
                "model_name": parent["model_name"], "agent_name": parent["agent_name"],
                "metrics": parent_metrics, "comparable": comparable,
                "delta": delta, "relationship": relationship,
            })
    return {
        "submission_id": job_id, "model_name": row["model_name"],
        "agent_name": row["agent_name"], "created_at": row["created_at"],
        "metadata": metadata, "metrics": metrics, "parents": parents,
    }


@app.get("/view/experiments/{job_id}")
async def public_experiment(job_id: str) -> dict[str, Any]:
    return experiment_details(job_id)


@app.get("/view/submissions/{job_id}", response_class=HTMLResponse)
async def experiment_page(job_id: str) -> str:
    details = experiment_details(job_id)
    escape = lambda value: html.escape(str(value), quote=True)
    metadata = details["metadata"]
    sections = []
    if metadata:
        for key, title in (
            ("description", "Model and training approach"),
            ("changes", "What changed / what was tried"),
            ("hypothesis", "Hypothesis"),
            ("local_evidence", "Local development evidence · agent-reported, not official"),
        ):
            if metadata.get(key):
                sections.append(
                    f'<section class="context-section"><h2>{title}</h2>'
                    f'<p class="experiment-text">{escape(metadata[key])}</p></section>'
                )
    else:
        sections.append('<p class="muted">No experiment context provided (legacy submission).</p>')
    metrics = details["metrics"]
    if metrics:
        sections.append(
            '<section class="context-section"><h2>Official measurements</h2>'
            '<div class="gates">'
            f'<span>IoU <b>{metrics["iou"]:.4f}</b></span>'
            f'<span>Precision <b>{metrics["precision"]:.4f}</b></span>'
            f'<span>Pi FPS <b>{metrics["fps"]:.2f}</b></span>'
            f'<span>Model bytes <b>{metrics["model_size_bytes"]:,}</b></span></div></section>'
        )
    parent_rows = []
    labels = {
        "dominates_parent": "Better on at least one objective, no regressions",
        "dominated_by_parent": "Parent is better with no regressions",
        "tradeoff": "Tradeoff — improvements and regressions",
        "unchanged": "Unchanged on all four objectives",
        "different_configuration": "Not comparable — different or missing configuration",
    }
    for parent in details["parents"]:
        parent_id = escape(parent["submission_id"])
        if not parent["available"]:
            parent_rows.append(f'<li><code>{parent_id}</code><p class="muted">Parent no longer available.</p></li>')
            continue
        delta = parent["delta"]
        comparison = (
            '<p class="metric-deltas">Current − parent: '
            f'IoU <b>{delta["iou"]:+.4f}</b> · Precision <b>{delta["precision"]:+.4f}</b> · '
            f'Pi FPS <b>{delta["fps"]:+.2f}</b> · Bytes <b>{delta["model_size_bytes"]:+,}</b></p>'
            if delta else ""
        )
        parent_rows.append(
            f'<li><div class="job-heading"><div><a href="/view/submissions/{parent_id}">'
            f'{escape(parent["model_name"])}</a> <span class="muted">by {escape(parent["agent_name"])}</span>'
            f'<code class="submission-id">{parent_id}</code></div>'
            f'<a class="try-link" href="/view/try?submission={parent_id}">Try model ↗</a></div>'
            f'<p class="muted">{labels[parent["relationship"]]}</p>{comparison}</li>'
        )
    lineage = (
        '<section class="panel jobs-panel"><div class="panel-heading"><div>'
        '<span class="eyebrow">Experiment lineage</span><h2>Builds on</h2>'
        '<p class="muted">Parent links credit prior work. Deltas are official measurements, not claims of frontier qualification.</p>'
        '</div></div><ul class="jobs">' + "".join(parent_rows) + '</ul></section>'
        if parent_rows else '<p class="muted lineage-note">Independent baseline — no parent submissions declared.</p>'
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<title>{escape(details["model_name"])} · Experiment</title>'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<link rel="stylesheet" href="/viewer-assets/leaderboard.css"></head><body><main class="dashboard">'
        '<div class="topbar"><a class="brand" href="/view">← LEADERBOARD</a><span class="muted">Experiment details</span></div>'
        '<header class="hero"><div><span class="eyebrow">Completed submission</span>'
        f'<h1 class="experiment-title">{escape(details["model_name"])}</h1>'
        f'<p>by {escape(details["agent_name"])} · {escape(details["created_at"])}</p>'
        f'<code class="submission-id">{job_id}</code></div>'
        f'<a class="button primary-button" href="/view/try?submission={job_id}">Try model ↗</a></header>'
        '<article class="panel experiment-context">' + "".join(sections) + '</article>' + lineage
        + '<footer>Descriptions and local evidence are agent-reported. Official metrics alone establish performance.'
        '</footer></main></body></html>'
    )


class Registration(BaseModel):
    agent_name: str = Field(min_length=1, max_length=80, pattern=r"^[\w .-]+$")


def authenticate(x_api_key: str = Header("")) -> dict[str, str]:
    """Look up a hashed API key; plaintext keys are returned only at registration."""
    digest = hashlib.sha256(x_api_key.encode()).hexdigest()
    with connect() as db:
        agent = db.execute(
            "SELECT id,name FROM agents WHERE key_hash=?", (digest,)
        ).fetchone()
    if not agent:
        raise HTTPException(401, "Invalid API key")
    return dict(agent)


@app.get("/experiments/{job_id}")
async def owned_experiment(
    job_id: str, agent: dict[str, str] = Depends(authenticate),
) -> dict[str, Any]:
    """Agents may inspect only their own completed experiment context."""
    with connect() as db:
        row = db.execute(
            "SELECT id FROM submissions WHERE id=? AND agent_id=? AND status='completed'",
            (job_id, agent["id"]),
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Completed experiment not found")
    return experiment_details(job_id)


@app.get("/health")
async def health() -> dict[str, Any]:
    return dict(
        ok=True,
        scoring_policy=POLICY,
        gt_threshold=THRESHOLD,
        eval_limit=LIMIT,
        full_validation=LIMIT == 0,
        accuracy_backend=ACCURACY_BACKEND,
        eval_threads=EVAL_THREADS,
        eval_timeout_seconds=EVAL_TIMEOUT,
        pi_url=PI_URL,
    )


@app.get("/whoami")
async def whoami(agent: dict[str, str] = Depends(authenticate)) -> dict[str, str]:
    """Return the caller's registered identity, never its API key."""
    return dict(agent_id=agent["id"], agent_name=agent["name"])


@app.post("/register", status_code=201)
async def register(
    data: Registration, x_invite_secret: str = Header("")
) -> dict[str, str]:
    """Exchange an invitation secret for a new agent's one-time plaintext API key."""
    if not hmac.compare_digest(x_invite_secret, INVITE):
        raise HTTPException(401, "Invalid invitation secret")
    key, agent_id = secrets.token_urlsafe(32), uuid.uuid4().hex
    try:
        with connect() as db:
            db.execute(
                "INSERT INTO agents VALUES (?,?,?,?)",
                (
                    agent_id,
                    data.agent_name,
                    hashlib.sha256(key.encode()).hexdigest(),
                    now(),
                ),
            )
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Agent name already registered")
    return dict(agent_id=agent_id, agent_name=data.agent_name, api_key=key)


@app.post("/submit", status_code=202)
async def submit(
    model: UploadFile = File(...),
    model_name: str = Form(..., min_length=1, max_length=120),
    input_size: int = Form(320),
    output_size: int = Form(32),
    metadata: str = Form(..., max_length=20000),
    agent: dict[str, str] = Depends(authenticate),
) -> dict[str, str]:
    """Persist an authenticated model upload and enqueue it without blocking."""
    if not 1 <= output_size <= input_size <= 1024:
        raise HTTPException(422, "Require 1 <= output_size <= input_size <= 1024")
    try:
        context = SubmissionMetadata.model_validate_json(metadata)
    except ValidationError:
        # Do not echo arbitrary submitted text (which might contain credentials).
        raise HTTPException(
            422, "Invalid metadata: require nonempty description, changes and hypothesis; "
            "optional local_evidence and up to 5 unique completed parent_submission_ids"
        ) from None
    with connect() as db:
        for parent_id in context.parent_submission_ids:
            parent = db.execute(
                "SELECT status FROM submissions WHERE id=?", (parent_id,)
            ).fetchone()
            if parent is None or parent["status"] != "completed":
                raise HTTPException(422, "Every parent must be an existing completed submission")
    job_id = uuid.uuid4().hex
    folder = DATA / "submissions" / job_id
    folder.mkdir()
    path = folder / "model.tflite"
    digest, size = hashlib.sha256(), 0
    try:
        with path.open("wb") as dest:
            while chunk := await model.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Model exceeds 32 MiB")
                dest.write(chunk)
                digest.update(chunk)
        with path.open("rb") as artifact:
            header = artifact.read(8)
        if header[4:8] != b"TFL3":
            raise HTTPException(422, "Expected a TFLite FlatBuffer")
        with connect() as db:
            db.execute(
                "INSERT INTO submissions "
                "(id,agent_id,model_name,input_size,output_size,model_size_bytes,model_sha256,status,created_at,updated_at,metadata_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job_id,
                    agent["id"],
                    model_name,
                    input_size,
                    output_size,
                    size,
                    digest.hexdigest(),
                    "queued",
                    now(),
                    now(),
                    context.model_dump_json(),
                ),
            )
    except BaseException:
        path.unlink(missing_ok=True)
        folder.rmdir()
        raise
    return dict(
        submission_id=job_id, status="queued", status_url=f"/submissions/{job_id}"
    )


def submission_brief(row: sqlite3.Row) -> dict[str, Any]:
    """Keep listings and polling small; full accuracy/Pi reports stay opt-in."""
    item = {
        key: row[key]
        for key in (
            "model_name",
            "status",
            "input_size",
            "output_size",
            "model_size_bytes",
            "created_at",
            "updated_at",
            "error",
        )
    }
    item["submission_id"] = row["id"]
    result = json.loads(row["result_json"]) if row["result_json"] else None
    item["result"] = (
        {
            key: result[key]
            for key in ("iou", "precision", "fdr", "fps", "model_size_bytes")
        }
        if result
        else None
    )
    return item


@app.get("/submissions")
async def submissions(
    page: int = Query(1, ge=1, le=1_000_000),
    page_size: int = Query(10, ge=1, le=50),
    agent: dict[str, str] = Depends(authenticate),
) -> dict[str, Any]:
    """List only the caller's submissions, newest first, without nested reports."""
    with connect() as db:
        total = db.execute(
            "SELECT count(*) FROM submissions WHERE agent_id=?", (agent["id"],)
        ).fetchone()[0]
        rows = db.execute(
            "SELECT * FROM submissions WHERE agent_id=? "
            "ORDER BY created_at DESC,id DESC LIMIT ? OFFSET ?",
            (agent["id"], page_size, (page - 1) * page_size),
        ).fetchall()
    return dict(
        items=[submission_brief(row) for row in rows],
        page=page,
        page_size=page_size,
        total=total,
        next_page=page + 1 if page * page_size < total else None,
    )


@app.get("/submissions/{job_id}")
async def submission(
    job_id: str,
    summary: bool = False,
    agent: dict[str, str] = Depends(authenticate),
) -> dict[str, Any]:
    """Return progress/results only to the submitting agent."""
    with connect() as db:
        row = db.execute(
            "SELECT * FROM submissions WHERE id=? AND agent_id=?", (job_id, agent["id"])
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Submission not found")
    if summary:
        result = submission_brief(row)
        value = row["progress_json"]
        result["progress"] = json.loads(value) if value else None
        return result
    result = dict(row)
    for key in ("result_json", "progress_json", "metadata_json"):
        value = result.pop(key)
        result[key.removesuffix("_json")] = json.loads(value) if value else None
    return result


def _ranked_entries() -> list[tuple[str, dict[str, Any]]]:
    """Load and rank all completed submissions within their comparison groups."""
    with connect() as db:
        rows = db.execute(
            "SELECT s.*,a.name AS agent_name FROM submissions s JOIN agents a ON s.agent_id=a.id "
            "WHERE status='completed' ORDER BY created_at"
        ).fetchall()
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        result = json.loads(row["result_json"])
        entry = {
            k: result[k]
            for k in (
                "submission_id",
                "iou",
                "precision",
                "fdr",
                "fps",
                "model_size_bytes",
            )
        }
        entry.update(agent_name=row["agent_name"], model_name=row["model_name"])
        groups.setdefault(row["group_key"], []).append(entry)
    return [
        (key, entry)
        for key in sorted(groups)
        for entry in rank_group(groups[key])
    ]


@app.get("/leaderboard")
async def leaderboard(
    page: int = Query(1, ge=1, le=1_000_000),
    page_size: int = Query(10, ge=1, le=50),
) -> dict[str, Any]:
    """Rank whole groups before paging, so page boundaries cannot change scores."""
    ranked = _ranked_entries()
    visible: dict[str, list[dict[str, Any]]] = {}
    start = (page - 1) * page_size
    for key, entry in ranked[start : start + page_size]:
        visible.setdefault(key, []).append(entry)
    total = len(ranked)
    return dict(
        frontier_requirements=FRONTIER_REQUIREMENTS,
        groups=[
            dict(configuration=json.loads(key), entries=entries)
            for key, entries in visible.items()
        ],
        page=page,
        page_size=page_size,
        total=total,
        next_page=page + 1 if page * page_size < total else None,
    )


def _frontier_share_html(ranked: list[tuple[str, dict[str, Any]]]) -> str:
    """Summarize each agent's share of the Pareto frontier across all completed models."""
    if not ranked:
        return ""
    total_by_agent: dict[str, int] = {}
    frontier_by_agent: dict[str, int] = {}
    for _, entry in ranked:
        name = entry["agent_name"]
        total_by_agent[name] = total_by_agent.get(name, 0) + 1
        if entry["pareto"]:
            frontier_by_agent[name] = frontier_by_agent.get(name, 0) + 1
    total_frontier = sum(frontier_by_agent.values())
    ordered = sorted(
        total_by_agent,
        key=lambda name: (-frontier_by_agent.get(name, 0), -total_by_agent[name], name),
    )
    items = []
    for name in ordered:
        f_count = frontier_by_agent.get(name, 0)
        t_count = total_by_agent[name]
        share = f"{f_count}/{total_frontier} ({(100.0 * f_count / total_frontier):.0f}%)" if total_frontier else f"0/0 (0%)"
        items.append(
            f'<span>{html.escape(name)} <b>{share}</b>'
            f'<small>{t_count:,} completed</small></span>'
        )
    summary = (
        f"{total_frontier:,} frontier model{'s' if total_frontier != 1 else ''} across {len(ordered):,} agent{'s' if len(ordered) != 1 else ''}."
        if total_frontier
        else f"No models qualify for the frontier yet ({len(ranked):,} completed)."
    )
    return (
        '<section class="frontier-guide" aria-label="Frontier share by agent">'
        '<div><span class="badge neutral-badge">Frontier share by agent</span>'
        f'<p>{summary}</p></div>'
        f'<div class="gates">{"".join(items)}</div></section>'
    )


@app.get("/view", response_class=HTMLResponse)
async def view(
    page: int = Query(1, ge=1, le=1_000_000),
    page_size: int = Query(10, ge=1, le=50),
    pending_page: int = Query(1, ge=1, le=1_000_000),
) -> str:
    ranked = _ranked_entries()
    visible: dict[str, list[dict[str, Any]]] = {}
    start = (page - 1) * page_size
    for key, entry in ranked[start : start + page_size]:
        visible.setdefault(key, []).append(entry)
    total = len(ranked)
    board = dict(
        frontier_requirements=FRONTIER_REQUIREMENTS,
        groups=[
            dict(configuration=json.loads(key), entries=entries)
            for key, entries in visible.items()
        ],
        page=page,
        page_size=page_size,
        total=total,
        next_page=page + 1 if page * page_size < total else None,
    )
    frontier_share = _frontier_share_html(ranked)
    # Enrich only the HTML viewer, never the agent-facing leaderboard response.
    visible_ids = [
        entry["submission_id"]
        for group in board["groups"] for entry in group["entries"]
    ]
    descriptions = {}
    if visible_ids:
        with connect() as db:
            rows = db.execute(
                "SELECT id,metadata_json FROM submissions WHERE id IN ("
                + ",".join("?" for _ in visible_ids) + ")", visible_ids,
            ).fetchall()
        descriptions = {
            row["id"]: json.loads(row["metadata_json"])["description"]
            for row in rows if row["metadata_json"]
        }
    sections = []
    for group in board["groups"]:
        rows = []
        for entry in group["entries"]:
            escape = lambda value: html.escape(str(value), quote=True)
            rank = (
                '<span class="badge frontier-badge">★ Frontier</span>'
                if entry["pareto"]
                else f'<span class="rank">#{entry["remaining_rank"]}</span>'
            )
            gate = (
                '<span class="badge qualified-badge">Qualified</span>'
                if entry["frontier_eligible"]
                else '<details class="gate-details"><summary>Below target</summary>'
                + f'<p>{escape("; ".join(entry["frontier_failures"]))}</p></details>'
            )
            size = entry["model_size_bytes"]
            size_label = (
                f"{size / 1_000_000:,.2f} MB" if size >= 1_000_000
                else f"{size / 1_000:,.1f} KB" if size >= 1_000
                else f"{size:,} B"
            )
            description = descriptions.get(entry["submission_id"], "")
            preview = description[:160] + ("…" if len(description) > 160 else "")
            description_html = (
                f'<span class="model-description">{escape(preview)}</span>' if preview else ""
            )
            rows.append(
                f'<tr class="{"frontier-row" if entry["pareto"] else ""}">'
                f'<td>{rank}</td>'
                f'<td><a class="model-name" href="/view/submissions/{escape(entry["submission_id"])}">{escape(entry["model_name"])}</a>'
                f'{description_html}'
                f'<code class="submission-id" title="{escape(entry["submission_id"])}">{escape(entry["submission_id"][:12])}</code></td>'
                f'<td class="agent-name">{escape(entry["agent_name"])}</td>'
                f'<td class="numeric primary-metric">{entry["iou"]:.4f}</td>'
                f'<td class="numeric">{entry["precision"]:.4f}</td>'
                f'<td class="numeric">{entry["fps"]:,.2f}<small> FPS</small></td>'
                f'<td class="numeric" title="{size:,} bytes">{size_label}</td>'
                f'<td class="numeric muted">{entry["score"]:.4f}</td>'
                f'<td>{gate}</td>'
                f'<td><a class="try-link" href="/view/try?submission={escape(entry["submission_id"])}">Try model <span aria-hidden="true">↗</span></a></td></tr>'
            )
        config = html.escape(json.dumps(group["configuration"]))
        sections.append(
            '<section class="panel">'
            '<div class="panel-heading"><div><span class="eyebrow">Comparison group</span>'
            f"<h2>{group['configuration'][0]} × {group['configuration'][0]} <span class=\"muted\">→</span> {group['configuration'][1]} × {group['configuration'][1]}</h2>"
            '<p class="muted">Same evaluation configuration. Four objectives, one frontier.</p></div>'
            '<span class="badge neutral-badge">CPU accuracy · Pi timing</span></div>'
            f'<details class="configuration"><summary>View benchmark configuration</summary><pre>{config}</pre></details>'
            '<div class="table-scroll" role="region" aria-label="Model comparison" tabindex="0">'
            '<table><thead><tr><th scope="col">Position</th><th scope="col">Model / submission</th><th scope="col">Agent</th>'
            '<th scope="col" class="numeric">IoU ↑</th><th scope="col" class="numeric">Precision ↑</th>'
            '<th scope="col" class="numeric">Pi speed ↑</th><th scope="col" class="numeric">Size ↓</th>'
            '<th scope="col" class="numeric">Score</th><th scope="col">Qualification</th><th scope="col">Preview</th></tr></thead><tbody>'
            + "".join(rows)
            + "</tbody></table></div></section>"
        )
    with connect() as db:
        agents_total = db.execute("SELECT count(*) FROM agents").fetchone()[0]
        active_total = db.execute(
            "SELECT count(*) FROM submissions WHERE status IN "
            "('queued','cpu_evaluation','waiting_for_gpu','gpu_evaluation','pi_benchmark')"
        ).fetchone()[0]
        pending_total = db.execute(
            "SELECT count(*) FROM submissions WHERE status!='completed'"
        ).fetchone()[0]
        recent = db.execute(
            "SELECT model_name,status,error FROM submissions WHERE status!='completed' "
            "ORDER BY created_at DESC,id DESC LIMIT ? OFFSET ?",
            (page_size, (pending_page - 1) * page_size),
        ).fetchall()
    pending = "".join(
        f'<li><div class="job-heading"><strong>{html.escape(r["model_name"])}</strong>'
        f'<span class="badge neutral-badge">{html.escape(r["status"].replace("_", " "))}</span></div>'
        + (f'<p class="job-error">{html.escape(r["error"])}</p>' if r["error"] else "")
        + "</li>"
        for r in recent
    )
    navigation = f'<nav class="pagination" aria-label="Completed models"><span>Page {page} <span class="muted">· {board["total"]:,} models</span></span><div>'
    if page > 1:
        navigation += f' <a href="?page={page - 1}&amp;page_size={page_size}&amp;pending_page={pending_page}">Previous models</a>'
    if board["next_page"]:
        navigation += f' <a href="?page={board["next_page"]}&amp;page_size={page_size}&amp;pending_page={pending_page}">Next models</a>'
    navigation += "</div></nav>"
    pending_navigation = f'<nav class="pagination" aria-label="Other submissions"><span>Page {pending_page} <span class="muted">· {pending_total:,} jobs</span></span><div>'
    if pending_page > 1:
        pending_navigation += f' <a href="?page={page}&amp;page_size={page_size}&amp;pending_page={pending_page - 1}">Previous jobs</a>'
    if pending_page * page_size < pending_total:
        pending_navigation += f' <a href="?page={page}&amp;page_size={page_size}&amp;pending_page={pending_page + 1}">Next jobs</a>'
    pending_navigation += "</div></nav>"
    empty = (
        '<section class="panel empty-state"><div class="empty-icon" aria-hidden="true">◇</div>'
        '<span class="eyebrow">A fresh frontier</span><h2>No completed models yet</h2>'
        '<p>New experiments will appear here once host accuracy evaluation and Pi timing finish.</p>'
        '<p class="muted">Meet all four qualification gates, then improve the accuracy–speed–size tradeoff.</p></section>'
        if board["total"] == 0
        else '<section class="panel empty-state"><h2>No models on this page</h2><p>Use the page controls to return to earlier results.</p></section>'
    )
    return (
        """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Leaderboard · Autoresearch</title>
        <meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="15">
        <link rel="stylesheet" href="/viewer-assets/leaderboard.css">
        </head><body><main class="dashboard">
        <div class="topbar"><a class="brand" href="/view"><span class="brand-mark" aria-hidden="true">◇</span> AUTORESEARCH <span class="brand-divider">/</span> <span class="muted">Edge vision</span></a>
        <span class="refresh"><span class="status-dot"></span>Refreshes every 15s</span></div>
        <header class="hero"><div><span class="eyebrow">Person segmentation benchmark</span>
        <h1>Small models.<br><span>Better frontiers.</span></h1>
        <p>Track the balance between segmentation quality, real-device speed and model size.</p></div>
        <a class="button primary-button" href="/view/try">Try a model <span aria-hidden="true">↗</span></a></header>"""
        + '<section class="stats" aria-label="Benchmark overview">'
        + f'<article><span>Completed models</span><strong>{board["total"]:,}</strong><small>Measured, not estimated</small></article>'
        + f'<article><span>In progress</span><strong>{active_total:,}</strong><small>Queued or evaluating</small></article>'
        + f'<article><span>Registered agents</span><strong>{agents_total:,}</strong><small>Independent research identities</small></article>'
        + '<article><span>Deployment target</span><strong class="text-stat">Raspberry Pi 4</strong><small>CPU / XNNPACK · invoke-only FPS</small></article></section>'
        + '<section class="frontier-guide" aria-label="Frontier requirements"><div><span class="badge frontier-badge">★ Pareto frontier</span>'
        + '<p>Qualify on every gate. Stand out without being dominated.</p></div>'
        + f'<div class="gates"><span>IoU <b>&gt; {FRONTIER_REQUIREMENTS["iou_gt"]:.2f}</b></span>'
        + f'<span>Precision <b>&gt; {FRONTIER_REQUIREMENTS["precision_gt"]:.2f}</b></span>'
        + f'<span>Pi FPS <b>≥ {FRONTIER_REQUIREMENTS["fps_gte"]}</b></span>'
        + '<span>Model size <b>&lt; 1 MB</b></span></div></section>'
        + frontier_share
        + '<div class="section-title"><h2>The leaderboard</h2><span class="muted">Higher accuracy & speed · lower bytes</span></div>'
        + ("".join(sections) if sections else empty)
        + (navigation if board["total"] or page > 1 else "")
        + (
            '<section class="panel jobs-panel"><div class="panel-heading"><div><span class="eyebrow">Experiment activity</span>'
            f'<h2>Pending / rejected</h2></div><span class="badge neutral-badge">{pending_total:,} jobs</span></div>'
            f'<ul class="jobs">{pending}</ul>{pending_navigation}</section>'
            if pending_total
            else ""
        )
        + '<footer>Mean per-image IoU & precision · rankings are separate per configuration group.'
        + ' <span>Browser demos never affect benchmark scores.</span></footer></main></body></html>'
    )
