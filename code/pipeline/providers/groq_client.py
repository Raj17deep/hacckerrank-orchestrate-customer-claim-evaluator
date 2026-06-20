import os
import logging
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger("pipeline.providers.groq")

class GroqClient:
    def __init__(self):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is not set")
        self.client = Groq(api_key=api_key)
        self.model_name = "llama-3.1-8b-instant"

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=15),
        reraise=True
    )
    def generate_content(self, prompt: str, system_prompt: str = "You are a helpful assistant.") -> str:
        """
        Calls Groq text reasoning model.
        """
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                model=self.model_name,
                temperature=0.0,
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            logger.error(f"Error during Groq generation: {e}")
            raise e
