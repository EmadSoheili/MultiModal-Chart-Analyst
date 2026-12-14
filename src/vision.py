# Here I have defined functions to preprocess images and extract structured metrics and trends using a VLM from Hugging Face.


import asyncio          # To pause between retries when rate limited
import base64           # To encode the image to base64
import io               # To handle image data in memory
import json             # To handle JSON data
import os               # To handle file paths
from PIL import Image   # To handle image processing
from huggingface_hub import AsyncInferenceClient        # To interact with Hugging Face Inference API
from src.schemas import ImageExtraction                 # To use the defined schema for image extraction results


MAX_DIMENSION = 1536                                    # Maximum dimension for the image to be sent to the model
VLM_MODEL = 'Qwen/Qwen3.5-9B'                           # An Image-Text-to-Text model for visual language understanding from Hugging Face
MAX_RETRIES = 3                                         # Number of retry attempts for rate limits
BACKOFF_SECONDS = [2.0, 4.0, 8.0]                       # Wait times before each retry attempt


# Define a function to preprocess the image before sending it to the model
def preprocess_image(image_bytes: bytes) -> str:
    """Resize oversized images and encode as a base64 JPEG data URL."""
    img = Image.open(io.BytesIO(image_bytes))          # Open the image from bytes
    
    # Convert the image to RGB mode if it's not already in that mode
    if img.mode != 'RGB':
        img = img.convert('RGB')                       # Convert to RGB if not already

    # Resize the image if it exceeds the maximum dimension
    width, height = img.size
    if max(width, height) > MAX_DIMENSION:
        scale = MAX_DIMENSION / float(max(width, height))           # Calculate the scaling factor
        new_size = (int(width * scale), int(height * scale))        # Calculate the new size
        img = img.resize(new_size, Image.Resampling.LANCZOS)        # Resize the image using LANCZOS filter

    # Encode the image to base64
    buffer = io.BytesIO()                                           # Create a bytes buffer to hold the image data
    img.save(buffer, format='JPEG', quality=85)                     # Save the image to the buffer in JPEG
    encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')   # Encode the buffer to base64
    return f"data:image/jpeg;base64,{encoded}"                      # Return the base64 data URL


# Define a function to strip JSON code fences from the raw text
# The problem is Qwen usually wrap JSON output in Markdown blocks and I am handling it here.
    # Example of the wrong output:
    #   ```json
    #   {
    #     "image_index": 0,
    #     "filename": "chart.png"
    #   }
    #   ```


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()          # Remove leading and trailing whitespace, and empty lines
    
    # Remove JSON code start fences if present
    if cleaned.startswith("```json"):
        cleaned  = cleaned[7:]          # Remove the starting fence
    elif cleaned.startswith("```"):
        cleaned  = cleaned[3:]          # Remove the starting fence

    # Remove JSON code end fences if present
    if cleaned.endswith("```"):
        cleaned  = cleaned[:-3]         # Remove the ending fence

    return cleaned.strip()              # Return the cleaned text without leading/trailing whitespace


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True when an exception indicates an upstream 429 or rate limit."""
    message = str(exc).lower()
    return "429" in message or "too many requests" in message or "rate limit" in message


# Define an asynchronous function to extract structured metrics and trends from a single image using Qwen's visual language model
async def extract_single_image(
        image_payload: dict,
        user_question: str
) -> ImageExtraction:
    """Extract structured metrics and trends from one image using Qwen's visual language model (Qwen3.5-9B)."""
    b64_url = image_payload["b64_url"]          # Get the base64 URL of the image from the payload
    filename = image_payload["filename"]        # Get the filename of the image from the payload
    index = image_payload["index"]              # Get the index of the image from the payload


    # Initialize the Hugging Face Inference client with the API token from environment variables.
    token = os.environ.get("HUGGINGFACEHUB_API_TOKEN") or os.environ.get("HF_TOKEN")
    hf_client = AsyncInferenceClient(token=token)


    # Define the system prompt for the model, instructing it to return only valid JSON matching the specified schema
    system_prompt = (
        "You are a precise visual data extractor. Inspect the image and return ONLY valid JSON "
        "matching this exact schema:\n"
        "{\n"
        '  "image_index": int,\n'
        '  "filename": str,\n'
        '  "image_title": str,\n'
        '  "image_type": str,\n'
        '  "metrics": [{"label": str, "value": str, "numeric_value": float|null, "unit": str|null}],\n'
        '  "observed_trends": [str],\n'
        '  "extraction_confidence": float,\n'
        '  "ambiguities": [str]\n'
        "}\n"
        "Do not wrap the response in markdown code blocks or add extra text."
    )


    # Prepare the messages to be sent to the model, including the system prompt and the user question along with the image data
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": b64_url}},
                {
                    "type": "text",
                    "text": f"User question: {user_question}\nExtract all visible metrics, trends, and ambiguities.",
                },
            ],
        },
    ]


    # Call the Hugging Face Inference API with retry backoff on rate limits, parse JSON, and return ImageExtraction.
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = await hf_client.chat_completion(
                model=VLM_MODEL,
                messages=messages,
                max_tokens=1500,
                temperature=0.1,        # Set temperature to 0.1 for almost deterministic output. It is not 0 to avoid the some VLM models rejecting the request. This is a safe compromise for VLM models.
            )

            parsed = json.loads(_strip_json_fences(response.choices[0].message.content))        # Parse the JSON response after stripping any code fences
            parsed["image_index"] = index           # Add/overwrite the image index to the parsed result
            parsed["filename"] = filename           # Add/overwrite the filename to the parsed result
            return ImageExtraction(**parsed)        # Return the parsed result as an ImageExtraction object

        # Retry on rate limit errors up to MAX_RETRIES, otherwise return a structured error object.
        except Exception as exc:
            if _is_rate_limit_error(exc) and attempt < MAX_RETRIES:
                wait_seconds = BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]
                await asyncio.sleep(wait_seconds)
                continue

            return ImageExtraction(
                image_index=index,
                filename=filename,
                image_title="Extraction Error",
                image_type="Unknown",
                metrics=[],
                observed_trends=[],
                extraction_confidence=0.0,
                ambiguities=[f"Failed to parse image: {exc}"],
            )