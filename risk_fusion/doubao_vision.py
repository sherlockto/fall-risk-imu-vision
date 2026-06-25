import base64
import json
import mimetypes
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from risk_fusion.prompts import VISION_RISK_PROMPT


DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"


class DoubaoVisionError(RuntimeError):
    pass


def image_to_data_url(image_path: str) -> str:
    path = Path(image_path)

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
        "temperature": 0.0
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

    content = result["choices"][0]["message"]["content"]

    if isinstance(content, list):
        content = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
        )

    return extract_json_object(
        str(content)
    )
