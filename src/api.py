import asyncio
import json
import uuid
from typing import Any, Dict, List
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel
from src.graph import graph
from src.vision import preprocess_image

app = FastAPI(title="Multimodal Chart & Screenshot Analyst API")

THREADS: Dict[str, Dict[str, Any]] = {}


class ResumeRequest(BaseModel):
    thread_id: str
    human_review_notes: str


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _snapshot(thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    snap = graph.get_state(config)
    values = snap.values or {}
    interrupts = [
        intr.value
        for task in snap.tasks
        for intr in getattr(task, "interrupts", ())
    ]
    return {
        "thread_id": thread_id,
        "next": list(snap.next),
        "interrupted": len(interrupts) > 0,
        "interrupts": interrupts,
        "extractions_count": len(values.get("extractions") or []),
        "analyst_output": (
            values["analyst_output"].model_dump()
            if values.get("analyst_output")
            else None
        ),
        "executive_summary": (
            values["executive_summary"].model_dump()
            if values.get("executive_summary")
            else None
        ),
    }


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/analyze/stream")
async def analyze_stream(
    user_question: str = Form(...),
    files: List[UploadFile] = File(...),
) -> StreamingResponse:
    if not files or len(files) > 5:
        raise HTTPException(status_code=400, detail="Upload between 1 and 5 images.")

    image_payloads: List[dict] = []
    for idx, file in enumerate(files):
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail=f"Empty file: {file.filename}")
        image_payloads.append(
            {
                "index": idx,
                "filename": file.filename or f"image_{idx}.png",
                "b64_url": preprocess_image(raw_bytes),
            }
        )

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "user_question": user_question,
        "images": image_payloads,
        "extractions": [],
        "analyst_output": None,
        "human_review_notes": None,
        "executive_summary": None,
    }
    THREADS[thread_id] = {"status": "running"}

    async def event_generator():
        try:
            yield _sse_event("started", {"thread_id": thread_id, "image_count": len(image_payloads)})

            async for chunk in graph.astream(initial_state, config=config, stream_mode="updates"):
                for node_name, node_output in chunk.items():
                    if node_name == "__interrupt__":
                        THREADS[thread_id]["status"] = "interrupted"
                        yield _sse_event("interrupt", {"thread_id": thread_id, "interrupt": node_output})
                    else:
                        payload: Dict[str, Any] = {"thread_id": thread_id, "node": node_name}
                        if isinstance(node_output, dict):
                            if "extractions" in node_output:
                                payload["extractions_added"] = len(node_output["extractions"])
                            if node_output.get("analyst_output") is not None:
                                payload["analyst_output"] = node_output["analyst_output"].model_dump()
                            if node_output.get("executive_summary") is not None:
                                payload["executive_summary"] = node_output["executive_summary"].model_dump()
                        yield _sse_event("node_update", payload)
                await asyncio.sleep(0)

            snap_data = _snapshot(thread_id)
            THREADS[thread_id]["status"] = "interrupted" if snap_data["interrupted"] else "completed"
            yield _sse_event("done", snap_data)

        except Exception as exc:
            THREADS[thread_id]["status"] = "error"
            yield _sse_event("error", {"thread_id": thread_id, "detail": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/analyze/resume")
async def analyze_resume(req: ResumeRequest) -> StreamingResponse:
    if req.thread_id not in THREADS:
        raise HTTPException(status_code=404, detail="Unknown thread_id.")

    config = {"configurable": {"thread_id": req.thread_id}}
    THREADS[req.thread_id]["status"] = "resuming"

    async def resume_generator():
        try:
            yield _sse_event("resumed", {"thread_id": req.thread_id})

            async for chunk in graph.astream(
                Command(resume=req.human_review_notes),
                config=config,
                stream_mode="updates",
            ):
                for node_name, node_output in chunk.items():
                    payload: Dict[str, Any] = {"thread_id": req.thread_id, "node": node_name}
                    if isinstance(node_output, dict) and node_output.get("executive_summary") is not None:
                        payload["executive_summary"] = node_output["executive_summary"].model_dump()
                    yield _sse_event("node_update", payload)
                await asyncio.sleep(0)

            snap_data = _snapshot(req.thread_id)
            THREADS[req.thread_id]["status"] = "completed"
            yield _sse_event("done", snap_data)

        except Exception as exc:
            THREADS[req.thread_id]["status"] = "error"
            yield _sse_event("error", {"thread_id": req.thread_id, "detail": str(exc)})

    return StreamingResponse(resume_generator(), media_type="text/event-stream")