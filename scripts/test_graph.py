import asyncio
import base64
import uuid
from pathlib import Path
from dotenv import load_dotenv
from langgraph.types import Command
from src.graph import graph

load_dotenv()


def load_image_payload(file_path: str, index: int) -> dict:
    """Read a local image file and encode it into a base64 image payload."""
    path = Path(file_path)
    mime_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    b64_data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return {
        "index": index,
        "filename": path.name,
        "mime_type": mime_type,
        "data": b64_data,
        "b64_url": f"data:{mime_type};base64,{b64_data}",
    }


async def main() -> None:
    image_files = [
        "sample_chart_1.png",
        "sample_chart_2.png",
    ]
    images = [load_image_payload(p, idx) for idx, p in enumerate(image_files)]

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "user_question": "Compare the revenue trends across these charts and highlight any anomalies.",
        "images": images,
        "extractions": [],
    }

    print("Running graph...")
    result = await graph.ainvoke(initial_state, config=config)

    snapshot = await graph.aget_state(config)
    if snapshot.next:
        print("\nGraph paused for human review!")
        print("Interrupt details:", snapshot.tasks[0].interrupts[0].value)

        print("\nResuming with human notes...")
        result = await graph.ainvoke(
            Command(resume="Confirmed: Q3 numbers are in USD thousands; proceed."),
            config=config,
        )

    print("\n--- Final Executive Summary ---")
    print(result["executive_summary"].model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())