# Here I have defined a LangGraph graph to process multiple images asynchronously, extract structured metrics and trends using a VLM from Hugging Face, compare the results across images, and synthesize an executive summary with optional human review.


import asyncio          # To limit concurrent vision calls and avoid rate-limit bursts
import operator         # To perform functional programming operations
import os               # To read environment variables
from typing import Annotated, List, Optional, TypedDict                 # To define structured data types
from langchain_core.messages import HumanMessage, SystemMessage         # To define structured message types
from langchain_google_genai import ChatGoogleGenerativeAI               # To interact with Google Generative AI
from langgraph.checkpoint.memory import InMemorySaver                   # To save and load memory checkpoints
from langgraph.graph import END, START, StateGraph                      # To define a StateGraph
from langgraph.types import Send, interrupt                    # To define LangGraph routing, parallel fan-out, and human-in-the-loop primitives
from src.schemas import AnalystOutput, ExecutiveSummary, ImageExtraction            # To use the defined schemas for structured outputs
from src.vision import extract_single_image             # To extract structured metrics and trends from images using a VLM from Hugging Face


# Define LLM instance for Google Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.1,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    max_retries=4,
    timeout=60,
)

# Limit concurrent Hugging Face vision extractions to avoid upstream 429 bursts
vision_semaphore = asyncio.Semaphore(1)


# Define a class to represent the state of the graph
class GraphState(TypedDict):
    user_question: str
    images: List[dict]
    extractions: Annotated[List[ImageExtraction], operator.add]         # To accumulate the extraction results from all images
    analyst_output: Optional[AnalystOutput]
    human_review_notes: Optional[str]
    executive_summary: Optional[ExecutiveSummary]


# Define the Map-Reduce graph for the image extraction and analysis workflow
# Define the Map step to fan out the images to parallel extraction workers
def fan_out_images(state: GraphState) -> List[Send]:
    """Dispatch each uploaded image to a parallel extraction worker."""
    user_question = state["user_question"]
    return [
        Send("extract_image", 
             {"image_payload": img, "user_question": user_question})
        for img in state.get("images", [])]


# Define the worker node that extracts structured data from a single image
async def extract_image_fn(state: dict) -> dict:
    """Worker node that extracts structured data from one image."""
    async with vision_semaphore:
        extraction = await extract_single_image(
            image_payload=state["image_payload"],
            user_question=state["user_question"],
        )
    return {"extractions": [extraction]}


# Define an analyst node to compare extracted metrics across images and trigger human review if flagged
async def analyze_extractions_fn(state: GraphState) -> dict:
    """Compare extracted metrics across images and trigger HITL review if flagged."""
    
    # Define a structured output for the LLM to produce
    structured_llm = llm.with_structured_output(AnalystOutput)

    # Prepare the input for the LLM by converting the extracted data to string of JSONs
    extractions_json = "\n\n".join(
        item.model_dump_json(indent=2) for item in state.get("extractions", [])
    )

    # Define the prompt for the LLM to compare the extracted metrics, trends, and ambiguities across all images
    prompt = [
        SystemMessage(
            content=(
                "You are a precise quantitative analyst. Compare extracted metrics, "
                "trends, and ambiguities across all provided images to answer the "
                "user's question. Set requires_human_review=True if there are "
                "conflicting numbers, low confidence, or ambiguities worth human check."
            )
        ),
        HumanMessage(
            content=(
                f"User Question:\n{state['user_question']}\n\n"
                f"Extracted Image Data:\n{extractions_json}"
            )
        ),
    ]

    # Call the LLM to generate the analyst output based on the prompt
    analyst_result: AnalystOutput = await structured_llm.ainvoke(prompt)

    # Update the state with the analyst output and check if human review is required
    updates: dict = {"analyst_output": analyst_result}

    # Define a mechanism to handle human review if the analyst output indicates it is necessary
    if analyst_result.requires_human_review:
        review_response = interrupt({
            "reason": analyst_result.review_reasons or "Human verification requested.",
            "analyst_output": analyst_result.model_dump(),
        })

        if review_response is not None:
            updates["human_review_notes"] = str(review_response)

    return updates


# Define a synthesis node to create an executive summary from the analyst output and any human review notes
async def synthesize_summary_fn(state: GraphState) -> dict:
    """Create the final executive summary from analyst findings and human review notes."""

    # Define a structured output for the LLM to produce
    structured_llm = llm.with_structured_output(ExecutiveSummary)

    # Prepare the input for the LLM by converting the analyst output to string of JSON
    analyst_json = (
        state["analyst_output"].model_dump_json(indent=2)
        if state.get("analyst_output")
        else "{}"
    )

    # Get any human review notes from the state, defaulting to "None" if not present
    review_notes = state.get("human_review_notes") or "None"

    # Define the prompt for the LLM to synthesize an executive summary based on the analyst output and any human review notes
    prompt = [
        SystemMessage(
            content=(
                "You are an executive reporting assistant. Synthesize a clear, "
                "concise, and actionable ExecutiveSummary answering the user's question, "
                "incorporating any human review notes."
            )
        ),
        HumanMessage(
            content=(
                f"User Question:\n{state['user_question']}\n\n"
                f"Quantitative Analyst Output:\n{analyst_json}\n\n"
                f"Human Review Notes:\n{review_notes}"
            )
        ),
    ]

    # Call the LLM to generate the executive summary based on the prompt
    summary: ExecutiveSummary = await structured_llm.ainvoke(prompt)

    # Update the state with the synthesized executive summary
    return {"executive_summary": summary}


# Define a function to build and compile the multimodal analysis LangGraph workflow
def build_graph():
    """Build and compile the multimodal analysis LangGraph workflow."""
    
    # Initialize the state graph with the defined GraphState structure
    builder = StateGraph(GraphState)

    # Add nodes for each step in the workflow: extract image data, analyze extractions, and synthesize summary
    builder.add_node("extract_image", extract_image_fn)
    builder.add_node("analyze_extractions", analyze_extractions_fn)
    builder.add_node("synthesize_summary", synthesize_summary_fn)

    # Add edges to define the flow of data between the nodes, starting from the initial state to the final summary
    builder.add_conditional_edges(START, fan_out_images, ["extract_image"])
    builder.add_edge("extract_image", "analyze_extractions")
    builder.add_edge("analyze_extractions", "synthesize_summary")
    builder.add_edge("synthesize_summary", END)

    # Compile the graph with a checkpointer to save the state in memory while interrupting and resuming the workflow
    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)

# Build the graph
graph = build_graph()