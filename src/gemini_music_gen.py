import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request


def generate_music(prompt: str, out_path: str, model: str = "lyria-4") -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "responseModalities": ["AUDIO", "TEXT"],
        },
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    print(f"[Gemini Music] Requesting {model} -> {out_path} ...")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_text = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from Gemini API: {err_text}") from e

    candidates = body.get("candidates", [])
    if not candidates:
        raise RuntimeError(f"No candidates returned: {json.dumps(body)[:500]}")

    parts = candidates[0].get("content", {}).get("parts", [])
    saved = False
    for part in parts:
        if "inlineData" in part and "audio" in part["inlineData"].get("mimeType", ""):
            mime = part["inlineData"]["mimeType"]
            audio_bytes = base64.b64decode(part["inlineData"]["data"])
            # Adjust extension if needed or write directly
            with open(out_path, "wb") as f:
                f.write(audio_bytes)
            print(f"[Gemini Music] Saved {len(audio_bytes)} bytes ({mime}) -> {out_path}")
            saved = True
        elif "text" in part:
            print(f"[Gemini Music] Notes: {part['text'][:300]}")

    if not saved:
        raise RuntimeError(f"No audio inlineData found in response: {json.dumps(body)[:500]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate background music using Gemini Lyria API")
    parser.add_argument("--prompt", required=True, help="Music generation prompt")
    parser.add_argument("--out", required=True, help="Output audio file path")
    parser.add_argument("--model", default="lyria-4", help="Lyria model name (e.g., lyria-4, lyria-3-pro-preview)")
    args = parser.parse_args()
    generate_music(args.prompt, args.out, args.model)
