import os
import io
import base64
import json
import logging
import urllib.request
import urllib.error
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger("pipeline.providers.openrouter")

class OpenRouterClient:
    def __init__(self):
        # Read API key and model from env
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        self.model_name = os.environ.get("OPENROUTER_MODEL", "google/gemma-4-31b-it")

    def _encode_image(self, image: Image.Image) -> str:
        """Converts PIL Image to base64 JPEG string."""
        buffered = io.BytesIO()
        if image.mode in ("RGBA", "P"):
            image = image.convert("RGB")
        image.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    def generate_content(self, prompt: str, images: list = None) -> str:
        """
        Calls OpenRouter chat completions with Gemma model.
        """
        url = "https://openrouter.ai/api/v1/chat/completions"
        
        # Prepare messages
        if images:
            content = [{"type": "text", "text": prompt}]
            for img in images:
                b64_img = self._encode_image(img)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64_img}"
                    }
                })
            messages = [
                {
                    "role": "user",
                    "content": content
                }
            ]
        else:
            messages = [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
            
        data = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.0
        }
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://github.com/hackerrank/orchestrate",
            "X-Title": "HackerRank Orchestrate Evidence Review"
        }
        
        req_data = json.dumps(data).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=req_data,
            headers=headers
        )
        
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                if "choices" in res_data and len(res_data["choices"]) > 0:
                    return res_data["choices"][0]["message"]["content"]
                elif "error" in res_data:
                    err_msg = res_data["error"].get("message", str(res_data["error"]))
                    raise RuntimeError(f"OpenRouter API Error: {err_msg}")
                else:
                    raise RuntimeError(f"Unexpected response format: {res_data}")
        except urllib.error.HTTPError as he:
            try:
                err_body = he.read().decode("utf-8")
                logger.error(f"OpenRouter HTTP Error ({he.code}): {err_body}")
                err_json = json.loads(err_body)
                if "error" in err_json:
                    raise RuntimeError(f"OpenRouter API Error: {err_json['error'].get('message', err_json['error'])}")
            except Exception:
                pass
            logger.error(f"OpenRouter HTTP Error ({he.code}) occurred")
            raise he
        except Exception as e:
            logger.error(f"Error during OpenRouter generation: {e}")
            raise e
