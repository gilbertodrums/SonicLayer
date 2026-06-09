import os
import sys
import re
import json
import shutil
import subprocess
import uuid
import asyncio
import threading
import logging
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.responses import StreamingResponse
from pathlib import Path
from audio_enhancer import enhance_all_stems

logger = logging.getLogger("SonicLayers")

app = FastAPI(title="SonicLayers — HTDemucs 6s SOTA Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = Path("./temp")
OUT_DIR = Path("./separated")

TEMP_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

# In-memory job tracking
jobs = {}  # job_id -> { "status": "uploading"|"processing"|"done"|"error", "progress": 0, "eta": "", "error": "" }


@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    """Upload audio file and start processing in background. Returns job_id immediately."""
    job_id = str(uuid.uuid4())
    ext = Path(file.filename).suffix if file.filename else ".wav"
    upload_path = TEMP_DIR / f"{job_id}{ext}"

    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    jobs[job_id] = {
        "status": "processing",
        "progress": 0,
        "step": "Initializing HTDemucs Fine-Tuned model...",
        "eta": "",
        "error": "",
        "upload_path": str(upload_path),
    }

    # Start Demucs in a background thread
    thread = threading.Thread(target=run_demucs, args=(job_id, upload_path), daemon=True)
    thread.start()

    return {"job_id": job_id}


def parse_tqdm_line(line: str):
    """Parse tqdm output to extract percentage and ETA."""
    # Match patterns like: " 45%|####5 | 123.4/274.95 [01:02<00:55, 2.10seconds/s]"
    match = re.search(r'(\d+)%\|.*?\|\s*([\d.]+)/([\d.]+)\s*\[([^\]]*)\]', line)
    if match:
        pct = int(match.group(1))
        elapsed_eta = match.group(4)  # e.g. "01:02<00:55, 2.10seconds/s"
        eta_match = re.search(r'<([^,]+)', elapsed_eta)
        eta = eta_match.group(1) if eta_match else ""
        return pct, eta
    return None, None


def run_demucs(job_id: str, upload_path: Path):
    """Run Demucs subprocess and stream progress updates to the job dict."""
    cmd = [
        sys.executable, "-m", "demucs.separate",
        "--out", str(OUT_DIR),
        "-n", "htdemucs_6s",
        "--shifts", "2",
        "--float32",
        "--clip-mode", "rescale",
        str(upload_path)
    ]

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        # tqdm writes to stderr, read it character by character to catch \r updates
        buffer = ""
        while True:
            char = process.stderr.read(1)
            if not char:
                break
            if char in ('\r', '\n'):
                if buffer.strip():
                    pct, eta = parse_tqdm_line(buffer)
                    if pct is not None:
                        jobs[job_id]["progress"] = pct
                        jobs[job_id]["eta"] = eta
                        jobs[job_id]["step"] = f"Separating stems... {pct}%"
                    elif "Separating track" in buffer:
                        jobs[job_id]["step"] = "Running neural network..."
                    elif "Selected model" in buffer:
                        jobs[job_id]["step"] = "Loading HTDemucs Fine-Tuned model..."
                    elif "Separated tracks" in buffer:
                        jobs[job_id]["step"] = "Saving separated stems..."
                        jobs[job_id]["progress"] = 95
                buffer = ""
            else:
                buffer += char

        process.wait()

        if process.returncode != 0:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = buffer.strip() or "Demucs exited with an error"
            return

        # Move output to job_id folder
        track_name = upload_path.stem
        model_out_dir = OUT_DIR / "htdemucs_6s" / track_name

        target_dir = OUT_DIR / job_id
        if model_out_dir.exists():
            # ── Audio Enhancement Pipeline ──────────────────────
            # Phase 1: Spectral Gate (noisereduce) — remove noise & bleed
            # Phase 2: Channel Strip (pedalboard) — EQ, compression, limiting
            jobs[job_id]["step"] = "Enhancing audio quality..."
            jobs[job_id]["progress"] = 96
            logger.info(f"Starting audio enhancement for job {job_id}")

            def _enhancement_progress(stem_name, index, total):
                pct = 96 + int((index / total) * 3)  # 96% -> 99%
                jobs[job_id]["progress"] = pct
                jobs[job_id]["step"] = f"Enhancing {stem_name}... ({index+1}/{total})"

            try:
                enhance_all_stems(model_out_dir, progress_callback=_enhancement_progress)
                logger.info(f"Audio enhancement complete for job {job_id}")
            except Exception as e:
                logger.error(f"Enhancement error (non-fatal): {e}")
                # Non-fatal: serve unenhanced stems if enhancement fails
            # ────────────────────────────────────────────────────

            shutil.move(str(model_out_dir), str(target_dir))
            jobs[job_id]["status"] = "done"
            jobs[job_id]["progress"] = 100
            jobs[job_id]["step"] = "Complete!"
        else:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = "Output directory not found"

    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)

    finally:
        if upload_path.exists():
            os.remove(upload_path)


@app.get("/progress/{job_id}")
async def progress_stream(job_id: str):
    """Server-Sent Events endpoint for real-time progress updates."""
    if job_id not in jobs:
        return JSONResponse(status_code=404, content={"error": "Job not found"})

    async def event_generator():
        last_progress = -1
        last_step = ""
        while True:
            job = jobs.get(job_id)
            if not job:
                yield f"data: {json.dumps({'error': 'Job disappeared'})}\n\n"
                break

            # Only send updates when something changed
            if job["progress"] != last_progress or job["step"] != last_step:
                last_progress = job["progress"]
                last_step = job["step"]
                payload = json.dumps({
                    "status": job["status"],
                    "progress": job["progress"],
                    "step": job["step"],
                    "eta": job["eta"],
                })
                yield f"data: {payload}\n\n"

            if job["status"] == "done":
                # Send final done event
                payload = json.dumps({
                    "status": "done",
                    "progress": 100,
                    "step": "Stems separated successfully!",
                    "stems": {
                        "vocals": f"/download/{job_id}/vocals.wav",
                        "drums": f"/download/{job_id}/drums.wav",
                        "bass": f"/download/{job_id}/bass.wav",
                        "guitar": f"/download/{job_id}/guitar.wav",
                        "piano": f"/download/{job_id}/piano.wav",
                        "other": f"/download/{job_id}/other.wav",
                    }
                })
                yield f"data: {payload}\n\n"
                break

            if job["status"] == "error":
                payload = json.dumps({
                    "status": "error",
                    "error": job["error"],
                })
                yield f"data: {payload}\n\n"
                break

            await asyncio.sleep(0.3)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.get("/download/{job_id}/{stem_name}")
async def download_stem(job_id: str, stem_name: str):
    stem_path = OUT_DIR / job_id / stem_name
    if stem_path.exists():
        return FileResponse(stem_path)
    return JSONResponse(status_code=404, content={"error": "Stem not found"})


# Serve frontend
STATIC_DIR = Path(__file__).parent

@app.get("/")
async def serve_index():
    return FileResponse(STATIC_DIR / "index.html")

# Mount static files (JS, CSS, etc.) — must be AFTER all API routes
app.mount("/", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
