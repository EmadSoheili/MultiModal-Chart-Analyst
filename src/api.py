import json
import os
import secrets
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel

load_dotenv()

from src.graph import graph
from src.vision import preprocess_image

app = FastAPI(
    title="Multimodal Chart & Screenshot Analyst API",
    version="0.1.0",
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def verify_passkey(x_passkey: Optional[str] = Header(default=None, alias="X-Passkey")) -> None:
    expected = os.getenv("DEMO_PASSKEY", "").strip()
    if not expected:
        raise HTTPException(
            status_code=500,
            detail="Server passkey (DEMO_PASSKEY) is not configured.",
        )
    if not x_passkey or not secrets.compare_digest(x_passkey.strip(), expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing demo passkey.",
        )


class ResumeRequest(BaseModel):
    thread_id: str
    decision: str = "approve"
    feedback: Optional[str] = None


@app.get("/")
def root() -> Any:
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {
        "service": "Multimodal Chart & Screenshot Analyst API",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _sse_event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


def _serialize_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    return value


@app.post("/analyze/stream", dependencies=[Depends(verify_passkey)])
async def analyze_stream(
    user_question: str = Form(...),
    files: list[UploadFile] = File(...),
    thread_id: Optional[str] = Form(default=None),
) -> StreamingResponse:
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")

    active_thread_id = thread_id or str(uuid.uuid4())
    processed_images: list[dict[str, Any]] = []

    for idx, uploaded in enumerate(files):
        raw_bytes = await uploaded.read()
        if not raw_bytes:
            continue
        try:
            b64_url = preprocess_image(raw_bytes)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image '{uploaded.filename or idx}': {exc}",
            ) from exc

        processed_images.append(
            {
                "index": idx,
                "filename": uploaded.filename or f"chart_{idx + 1}.png",
                "content_type": uploaded.content_type or "image/png",
                "size_bytes": len(raw_bytes),
                "b64_url": b64_url,
            }
        )

    if not processed_images:
        raise HTTPException(status_code=400, detail="Uploaded files were empty.")

    async def event_generator() -> AsyncIterator[str]:
        yield _sse_event(
            {
                "type": "status",
                "thread_id": active_thread_id,
                "message": f"Preprocessed {len(processed_images)} image(s). Running vision and analyst graph...",
            }
        )

        if graph is None:
            yield _sse_event(
                {
                    "type": "error",
                    "thread_id": active_thread_id,
                    "message": "LangGraph workflow failed to initialize.",
                }
            )
            return

        config = {"configurable": {"thread_id": active_thread_id}}
        initial_state = {
            "user_question": user_question,
            "images": processed_images,
        }

        try:
            async for chunk in graph.astream(initial_state, config=config, stream_mode="updates"):
                if "__interrupt__" in chunk:
                    raw_interrupts = chunk["__interrupt__"]
                    interrupt_payload = (
                        raw_interrupts[0].value
                        if isinstance(raw_interrupts, (list, tuple)) and raw_interrupts and hasattr(raw_interrupts[0], "value")
                        else _serialize_value(raw_interrupts)
                    )
                    yield _sse_event(
                        {
                            "type": "interrupt",
                            "thread_id": active_thread_id,
                            "requires_human_input": True,
                            "interrupt": _serialize_value(interrupt_payload),
                        }
                    )
                    return

                clean_chunk = _serialize_value(chunk)
                yield _sse_event(
                    {
                        "type": "update",
                        "thread_id": active_thread_id,
                        "data": clean_chunk,
                    }
                )

            yield _sse_event(
                {
                    "type": "done",
                    "thread_id": active_thread_id,
                    "requires_human_input": False,
                }
            )
        except Exception as exc:
            yield _sse_event(
                {
                    "type": "error",
                    "thread_id": active_thread_id,
                    "message": str(exc),
                }
            )

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/analyze/resume", dependencies=[Depends(verify_passkey)])
async def analyze_resume(req: ResumeRequest) -> dict[str, Any]:
    if graph is None:
        raise HTTPException(status_code=500, detail="LangGraph workflow is not initialized.")

    config = {"configurable": {"thread_id": req.thread_id}}
    resume_payload = {
        "decision": req.decision,
        "feedback": req.feedback or "",
    }

    try:
        final_state = await graph.ainvoke(Command(resume=resume_payload), config=config)
        return {
            "thread_id": req.thread_id,
            "status": "completed",
            "result": _serialize_value(final_state),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc