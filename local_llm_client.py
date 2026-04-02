import requests
import json
from typing import Dict, Any, List
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LocalLLMClient:
    def __init__(self, base_url: str = "http://127.0.0.1:1234", model: str = "openai/gpt-oss-20b"):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.timeout = 120
    
    def generate_response(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.1) -> str:
        """Generate response using local LLM"""
        try:
            # Try OpenAI-compatible endpoint first
            url = f"{self.base_url}/v1/chat/completions"
            
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "You are a helpful TNEA counseling assistant."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": 0.9,
                "stream": False
            }
            
            logger.info(f"🤖 Calling local LLM at {url}...")
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            
            data = response.json()
            content = data['choices'][0]['message']['content']
            
            logger.info("✅ LLM response received")
            return content.strip()
            
        except requests.exceptions.ConnectionError:
            logger.error(f"❌ Cannot connect to local LLM at {self.base_url}")
            return self._get_fallback_response()
        except Exception as e:
            logger.error(f"❌ LLM API error: {e}")
            return self._get_fallback_response()
    
    def _get_fallback_response(self) -> str:
        """Fallback response when LLM is unavailable"""
        return "I apologize, but I'm currently unable to access the AI service. Please check if your local LLM server is running."

    def is_available(self) -> bool:
        """Check if local LLM is available"""
        try:
            response = requests.get(f"{self.base_url}/v1/models", timeout=5)
            return response.status_code == 200
        except:
            return False