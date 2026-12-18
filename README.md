# Multimodal Chart & Screenshot Analyst

A multi-agent LangGraph application with FastAPI SSE streaming, Human-in-the-Loop (HITL) interrupt checkpointing, vision-language extraction, structured executive reporting, and shared passkey authentication deployed on Google Cloud Run.

## Demo & Screenshots

### 30-Second Walkthrough Video
- **30s Demo Video:** [Add 30-second demo video link here]

### Screenshots
- **Ready State & Passkey Bar:** ![Ready State](Readme%20SC/SC1.png)
- **Human-in-the-Loop Review:** ![Human-in-the-Loop Review](Readme%20SC/SC2.png)
- **Completed 3-Paragraph Report:** ![Completed Report](Readme%20SC/SC3.png)

## Key Features
* Multi-image upload and parallel extraction via `src/vision.py` and `src/graph.py`
* HITL interrupt checkpointing (`interrupt(...)` and `Command(resume=...)`) over SSE
* Top status badge (`Ready` / `Done` in green, `Working...` in yellow, `Waiting for Human Review` / `Error` in red)
* 3-paragraph executive report renderer in `static/app.js`
* Shared `DEMO_PASSKEY` authentication via `X-Passkey` header and Google Secret Manager
* Direct GitHub repository link in the header (`https://github.com/EmadSoheili/MultiModal-Chart-Analyst`)

## Project Structure
* `src/api.py`: FastAPI endpoints (`/analyze/stream`, `/analyze/resume`), passkey auth, and static hosting
* `src/graph.py`: LangGraph workflow, fan-out extraction, analysis, HITL pause, and synthesis
* `src/schemas.py`: Pydantic schemas for structured outputs
* `src/vision.py`: Image preprocessing and base64 encoding
* `static/index.html` & `static/app.js`: Frontend UI, `sessionStorage` passkey bar, status badge, and HITL panel
* `Dockerfile`: Container entrypoint running `uv run uvicorn src.api:app --host 0.0.0.0 --port 8080`
* `Readme SC/`: Demo screenshots (`SC1.png`, `SC2.png`, `SC3.jpg`)

## Local Setup
~~~bash
uv sync
uv run uvicorn src.api:app --host 0.0.0.0 --port 8080 --reload
~~~

Add these variables to `.env`:
~~~env
HUGGINGFACEHUB_API_TOKEN=your_hf_token
GOOGLE_API_KEY=your_google_api_key

LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=your_langsmith_project
LANGSMITH_ENDPOINT=https://api.smith.langchain.com

DEMO_PASSKEY=your_demo_passkey
~~~

Open `http://127.0.0.1:8080` in Safari.

## Cloud Run Deployment
1. Store `DEMO_PASSKEY`, `GOOGLE_API_KEY`, and `HUGGINGFACEHUB_API_TOKEN` in Google Secret Manager.
2. Deploy the service on port `8080` and map `DEMO_PASSKEY:latest` to the `DEMO_PASSKEY` environment variable.
3. Rotate `DEMO_PASSKEY` in Secret Manager to update passkey access from one place.
[cite: 7, 8, 9]
