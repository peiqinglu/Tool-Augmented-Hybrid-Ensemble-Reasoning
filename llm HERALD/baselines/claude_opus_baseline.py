"""
Claude-3-Opus Baseline Model
For comparison against HERALD ensemble.
"""

import os
from typing import Dict, Any
from anthropic import Anthropic


class ClaudeOpusBaseline:
    """
    Claude-3-Opus baseline model for mathematical problem-solving.
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize Claude Opus baseline.

        Args:
            config: Model configuration
        """
        self.config = config or {}

        # Initialize Anthropic client
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("Anthropic API key not found in environment")

        self.client = Anthropic(api_key=api_key)
        self.model_name = "claude-3-opus-20240229"
        self.max_tokens = self.config.get('max_tokens', 2048)

    def predict(self, problem: str, **kwargs) -> Dict[str, Any]:
        """
        Generate prediction using Claude-3-Opus.

        Args:
            problem: Mathematical problem text
            **kwargs: Additional parameters

        Returns:
            Prediction dictionary
        """
        # Create prompt
        prompt = f"""Solve the following mathematical problem step-by-step.
Provide clear reasoning and calculations.
Give your final answer in \\boxed{{}} format.

Problem: {problem}

Solution:"""

        try:
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            reasoning = response.content[0].text
            answer = self._extract_answer(reasoning)

            return {
                'answer': answer,
                'confidence': 0.91,  # Default confidence for Claude Opus
                'reasoning': reasoning,
                'tool_used': False
            }

        except Exception as e:
            print(f"Error calling Claude API: {str(e)}")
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
