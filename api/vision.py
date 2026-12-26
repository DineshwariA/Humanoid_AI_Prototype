import os
import base64
import requests

from dotenv import load_dotenv
from fastapi import APIRouter, UploadFile, File, HTTPException, Form


load_dotenv()

router = APIRouter(
    prefix="/vision",
    tags=["Vision Recognition"]
)

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

MODEL_ID = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"


@router.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    question: str = Form(
        default="Describe this image and identify all visible objects."
    )
):

    if not NVIDIA_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="NVIDIA API key is not configured."
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    try:

        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        image_base64 = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        image_url = (
            f"data:{file.content_type};base64,{image_base64}"
        )

        prompt = f"""
Examine the uploaded image carefully.

User question: {question}

Identify the visible objects, including small objects,
icons, symbols, illustrations and everyday items.

Explain:
1. What the image contains.
2. The individual objects you can recognize.
3. Their approximate positions.
4. Relevant visual details.

Avoid repeating objects.
Do not invent objects.
If something is unclear, state that you are uncertain.

Give a clear and organized answer.
"""

        payload = {
            "model": MODEL_ID,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_url
                            }
                        }
                    ]
                }
            ],
            "max_tokens": 1024,
            "temperature": 0.2,
            "stream": False,
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }

        headers = {
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }

        response = requests.post(
            NVIDIA_API_URL,
            headers=headers,
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        answer = result["choices"][0]["message"]["content"]

        if not answer:
            raise HTTPException(
                status_code=502,
                detail="Vision model returned an empty response."
            )

        return {
            "status": "success",
            "model": MODEL_ID,
            "device": "NVIDIA Cloud API",
            "filename": file.filename,
            "question": question,
            "analysis": answer
        }

    except HTTPException:
        raise

    except requests.exceptions.RequestException as error:

        raise HTTPException(
            status_code=502,
            detail=f"NVIDIA API request failed: {str(error)}"
        )

    except Exception as error:

        print("Vision API Error:", str(error))

        raise HTTPException(
            status_code=500,
            detail=f"Image analysis failed: {str(error)}"
        )