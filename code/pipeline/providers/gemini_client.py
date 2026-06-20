import os
import logging
from google import genai
from google.genai import types
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger("pipeline.providers.gemini")

class GeminiClient:
    def __init__(self):
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable is not set")
        # Initialize client with the key
        self.client = genai.Client(api_key=api_key)
        self.model_name = "gemini-2.5-flash"

    @retry(
        stop=stop_after_attempt(8),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        reraise=True
    )
    def generate_content(self, prompt: str, images: list = None) -> str:
        """
        Calls Gemini 2.5 Flash VLM.
        prompt: system instructions + query text
        images: list of PIL.Image.Image objects
        """
        contents = []
        if images:
            contents.extend(images)
        contents.append(prompt)

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
            )
            return response.text
        except Exception as e:
            logger.error(f"Error during Gemini generation: {e}")
            raise e
