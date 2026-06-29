import base64
import json
import mimetypes
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from fusion.prompts import VISION_RISK_PROMPT


DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"

RISK_LEVELS = {"low", "medium", "high"}
RISK_TYPES = {
    "normal",
    "environmental_hazard",
    "posture_risk",
    "possible_fall_posture",
    "uncertain",
}
IMAGE_FALL_EVIDENCE = {"none", "uncertain", "likely"}


class DoubaoVisionError(RuntimeError):
    pass


def validate_vision_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize the JSON contract used by fusion experiments."""
    if not isinstance(result, dict):
        raise DoubaoVisionError("The vision result must be a JSON object.")

    required = {
        "risk_score",
        "risk_level",
        "risk_type",
        "posture",
        "hazards",
        "image_fall_evidence",
        "confidence",
        "explanation",
        "recommended_action",
    }
    missing = sorted(required.difference(result))

    if missing:
        raise DoubaoVisionError(
            f"The vision result is missing required fields: {', '.join(missing)}."
        )

    try:
        risk_score = float(result["risk_score"])
        confidence = float(result["confidence"])
    except (TypeError, ValueError) as exc:
        raise DoubaoVisionError(
            "risk_score and confidence must be numeric values."
        ) from exc

    if not 0.0 <= risk_score <= 1.0:
        raise DoubaoVisionError("risk_score must be between 0 and 1.")

    if not 0.0 <= confidence <= 1.0:
        raise DoubaoVisionError("confidence must be between 0 and 1.")

    risk_level = str(result["risk_level"]).lower()
    risk_type = str(result["risk_type"]).lower()
    image_fall_evidence = str(result["image_fall_evidence"]).lower()

    if risk_level not in RISK_LEVELS:
        raise DoubaoVisionError(
            f"risk_level must be one of {sorted(RISK_LEVELS)}."
        )

    if risk_type not in RISK_TYPES:
        raise DoubaoVisionError(
            f"risk_type must be one of {sorted(RISK_TYPES)}."
        )

    if image_fall_evidence not in IMAGE_FALL_EVIDENCE:
        raise DoubaoVisionError(
            "image_fall_evidence must be one of "
            f"{sorted(IMAGE_FALL_EVIDENCE)}."
        )

    hazards = result["hazards"]

    if isinstance(hazards, str):
        hazards = [hazards] if hazards.strip() else []
    elif isinstance(hazards, list):
        hazards = [str(item) for item in hazards if str(item).strip()]
    else:
        raise DoubaoVisionError("hazards must be a JSON array or string.")

    normalized = dict(result)
    normalized.update(
        {
            "risk_score": risk_score,
            "risk_level": risk_level,
            "risk_type": risk_type,
            "posture": str(result["posture"]),
            "hazards": hazards,
            "image_fall_evidence": image_fall_evidence,
            "confidence": confidence,
            "explanation": str(result["explanation"]),
            "recommended_action": str(result["recommended_action"]),
        }
    )

    return normalized


def image_to_data_url(image_path: str) -> str:
    path = Path(image_path)

    if not path.is_file():
        raise DoubaoVisionError(f"Image file not found: {path}.")

    mime_type = mimetypes.guess_type(
        path.name
    )[0] or "image/jpeg"

    encoded = base64.b64encode(
        path.read_bytes()
    ).decode("ascii")

    return f"data:{mime_type};base64,{encoded}"


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()

    if text.startswith("{"):
        return json.loads(text)

    match = re.search(
        r"\{.*\}",
        text,
        flags=re.DOTALL
    )

    if not match:
        raise DoubaoVisionError(
            "The vision model did not return a JSON object."
        )

    return json.loads(
        match.group(0)
    )


def call_doubao_vision(
        image_path: str,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 60
) -> Dict[str, Any]:

    api_key = api_key or os.getenv("ARK_API_KEY")
    model = model or os.getenv("DOUBAO_VISION_MODEL")
    base_url = (
        base_url
        or os.getenv("ARK_BASE_URL")
        or DEFAULT_BASE_URL
    )

    if not api_key:
        raise DoubaoVisionError(
            "Missing ARK_API_KEY environment variable."
        )

    if not model:
        raise DoubaoVisionError(
            "Missing DOUBAO_VISION_MODEL environment variable."
        )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": VISION_RISK_PROMPT
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_to_data_url(image_path)
                        }
                    }
                ]
            }
        ],
        "temperature": 0.0,
        "max_tokens": 1024,
        "response_format": {
            "type": "json_object"
        }
    }

    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(
            payload
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(
                request,
                timeout=timeout
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as exc:
        body = exc.read().decode(
            "utf-8",
            errors="replace"
        )

        raise DoubaoVisionError(
            f"Vision API HTTP {exc.code}: {body}"
        ) from exc

    except urllib.error.URLError as exc:
        raise DoubaoVisionError(
            f"Vision API request failed: {exc}"
        ) from exc

    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise DoubaoVisionError(
            "The vision API returned an unexpected response structure: "
            f"{json.dumps(result, ensure_ascii=False)[:1000]}"
        ) from exc

    if isinstance(content, list):
        content = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
        )

    return validate_vision_result(
        extract_json_object(
            str(content)
        )
    )
