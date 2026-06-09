"""
Gemini-Pro-1.5 Baseline Model
For comparison against HERALD ensemble.
"""

import os
from typing import Dict, Any
import google.generativeai as genai


class GeminiProBaseline:
    """
    Gemini-Pro-1.5 baseline model for mathematical problem-solving.
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize Gemini Pro baseline.

        Args:
            config: Model configuration
        """
        self.config = config or {}

        # Initialize Gemini
        api_key = os.getenv('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError("Google API key not found in environment")

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-pro')

    def predict(self, problem: str, **kwargs) -> Dict[str, Any]:
        """
        Generate prediction using Gemini-Pro.

        Args:
            problem: Mathematical problem text
            **kwargs: Additional parameters

        Returns:
            Prediction dictionary
        """
        prompt = f"""Solve this mathematical problem step-by-step.
Show your work clearly and provide the final answer in \\boxed{{}} format.

Problem: {problem}

Solution:"""

        try:
            response = self.model.generate_content(prompt)
            reasoning = response.text
            answer = self._extract_answer(reasoning)

            return {
                'answer': answer,
                'confidence': 0.87,  # Default confidence for Gemini
                'reasoning': reasoning,
                'tool_used': False
            }

        except Exception as e:
            print(f"Error calling Gemini API: {str(e)}")
            return {
                'answer': 'Error',
                'confidence': 0.0,
                'reasoning': f"API Error: {str(e)}",
                'tool_used': False
            }

    def _extract_answer(self, text: str) -> str:
        """Extract answer from response text."""
        import re

        pattern = r'\\boxed\{([^}]+)\}'
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()

        patterns = [
            r'[Ff]inal answer[:\s]+([^\n\.]+)',
            r'[Aa]nswer[:\s]+([^\n\.]+)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()

        return "Unable to extract answer"
