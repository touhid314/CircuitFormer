"""
Detect whether an image is a circuit schematic using Ollama + Gemma3 4B.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.request


OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma3:4b"
DEFAULT_INPUT_PATH = (
    "temp/Design of Analog CMOS (2nd Ed), Razavi/img2fig"
)


def _encode_image_b64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def classify_circuit_image(
    image_path: str,
    model: str = DEFAULT_MODEL,
    host: str = OLLAMA_HOST,
) -> dict:
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    prompt = (
        """Is this image a circuit schematic diagram? 
        Answer strictly in JSON format with key: "is_circuit" (either "yes" or "no").
        example: {"is_circuit": "yes"}
        example: {"is_circuit": "no"}
        """
    )

    chat_payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [_encode_image_b64(image_path)],
            }
        ],
    }

    generate_payload = {
        "model": model,
        "stream": False,
        "prompt": prompt,
        "images": [_encode_image_b64(image_path)],
    }

    def _post_json(url: str, payload: dict) -> str:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read().decode("utf-8")

    try:
        raw = _post_json(f"{host}/api/chat", chat_payload)
        response = json.loads(raw)
        content = response.get("message", {}).get("content", "").strip()
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise RuntimeError(
                "Failed to call Ollama. Ensure Ollama is running and the model is available. "
                f"Original error: {e}"
            ) from e
        try:
            raw = _post_json(f"{host}/api/generate", generate_payload)
            response = json.loads(raw)
            content = response.get("response", "").strip()
        except Exception as gen_e:
            raise RuntimeError(
                "Failed to call Ollama. Ensure Ollama is running and the model is available. "
                f"Original error: {gen_e}"
            ) from gen_e
    except Exception as e:
        raise RuntimeError(
            "Failed to call Ollama. Ensure Ollama is running and the model is available. "
            f"Original error: {e}"
        ) from e

    cleaned = content.strip()
    if cleaned.startswith("```"):
        lines = [line.strip() for line in cleaned.splitlines()]
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "is_circuit" in parsed:
            return {"is_circuit": str(parsed["is_circuit"]).strip().lower()}
    except json.JSONDecodeError:
        pass
    return {"is_circuit": "unknown", "raw": content}


def main() -> int:
    input_path = DEFAULT_INPUT_PATH

    if os.path.isdir(input_path):
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
        all_images = [
            os.path.join(input_path, name)
            for name in sorted(os.listdir(input_path))
            if name.lower().endswith(exts)
        ]
        if not all_images:
            print(f"[INFO] No images found in: {input_path}")
            return 0

        print(f"[INFO] Scanning {len(all_images)} images in: {input_path}")
        kept = 0
        removed = 0
        for idx, image_path in enumerate(all_images, start=1):
            print(f"[INFO] ({idx}/{len(all_images)}) Checking: {image_path}")
            result = classify_circuit_image(
                image_path, model=DEFAULT_MODEL, host=OLLAMA_HOST
            )
            is_circuit = result.get("is_circuit", "unknown")
            if is_circuit == "yes":
                kept += 1
                print(f"[KEEP] {image_path}")
            elif is_circuit == "no":
                try:
                    os.remove(image_path)
                    removed += 1
                    print(f"[DEL] {image_path}")
                except OSError as e:
                    print(f"[WARN] Failed to delete {image_path}: {e}")
            else:
                print(f"[WARN] Unknown result for {image_path}: {result}")

        print(f"[DONE] Kept: {kept}, Deleted: {removed}")
        return 0

    if os.path.isfile(input_path):
        result = classify_circuit_image(
            input_path, model=DEFAULT_MODEL, host=OLLAMA_HOST
        )
        print(json.dumps(result, indent=2))
        return 0

    print(f"[ERROR] Path does not exist: {input_path}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
