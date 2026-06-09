"""
GPT-4o model wrapper for HERALD ensemble.
Specialized for problems requiring nuanced understanding and complex reasoning.
"""

import os
from typing import Dict, Any
from openai import OpenAI

from models.base_model import BaseModel


class GPT4Model(BaseModel):
    """
    GPT-4o model wrapper for complex reasoning tasks.
    Handles ~15% of problems requiring sophisticated understanding.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize GPT-4o model.

        Args:
            config: Model configuration
        """
        super().__init__(config)

        # Initialize OpenAI client
        api_key = os.getenv(config.get('api_key_env', 'OPENAI_API_KEY'))
        if not api_key:
            raise ValueError("OpenAI API key not found in environment variables")

        self.client = OpenAI(api_key=api_key)
        self.model_name = config.get('name', 'gpt-4o')
        self.temperature = config.get('temperature', 0.7)
        self.max_tokens = config.get('max_tokens', 2048)

    def predict(self, problem: str, **kwargs) -> Dict[str, Any]:
        """
        Generate prediction using GPT-4o.

        Args:
            problem: Mathematical problem text
            **kwargs: Additional parameters

        Returns:
            Prediction dictionary
        """
        # Enhanced prompting strategy
        prompt = self._create_enhanced_prompt(problem)

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert mathematics problem solver. "
                                   "Solve problems step-by-step with clear reasoning. "
                                   "Always provide your final answer in \\boxed{} format."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                logprobs=True,
                top_logprobs=5
            )

            # Extract response
            reasoning = response.choices[0].message.content
            answer = self._extract_answer(reasoning)

            # Calculate confidence from logprobs
            confidence = self._calculate_confidence(response)

            return {
                'answer': answer,
                'confidence': confidence,
                'reasoning': reasoning,
                'tool_used': False
            }

        except Exception as e:
            print(f"Error calling GPT-4o API: {str(e)}")
            return {
                'answer': "Error",
                'confidence': 0.0,
                'reasoning': f"API Error: {str(e)}",
                'tool_used': False
            }

    def _create_enhanced_prompt(self, problem: str) -> str:
        """
        Create enhanced prompt with explicit reasoning instructions.

        Args:
            problem: Original problem text

        Returns:
            Enhanced prompt
        """
        # p_enhanced(x) = p_base(x) ⊕ "Reason step-by-step" ⊕ "\\boxed{}"
        enhanced_prompt = f"""Problem: {problem}

Instructions:
1. Read the problem carefully and identify what is being asked
2. Break down the problem into manageable steps
3. Reason through each step systematically
4. Show all calculations and logical deductions
5. Verify your answer makes sense in context
6. Provide your final answer in \\boxed{{answer}} format

Please solve this problem step-by-step:"""

        return enhanced_prompt

    def _extract_answer(self, text: str) -> str:
        """
        Extract final answer from response text.

        Args:
            text: Generated response text

        Returns:
            Extracted answer
        """
        import re

        # Look for \boxed{answer} format
        pattern = r'\\boxed\{([^}]+)\}'
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()

        # Alternative patterns
        patterns = [
            r'[Ff]inal answer[:\s]+([^\n\.]+)',
            r'[Aa]nswer[:\s]+([^\n\.]+)',
            r'[Tt]herefore[,\s]+(?:the answer is[:\s]+)?([^\n\.]+)',
            r'[Ss]olution[:\s]+([^\n\.]+)'
        ]

        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()

        return "Unable to extract answer"

    def _calculate_confidence(self, response) -> float:
        """
        Calculate confidence from API response logprobs.

        Args:
            response: OpenAI API response

        Returns:
            Confidence score [0, 1]
        """
        try:
            if not hasattr(response.choices[0], 'logprobs') or not response.choices[0].logprobs:
                return 0.8  # Default confidence for GPT-4o

            # Extract logprobs from response
            logprobs = response.choices[0].logprobs.content

            if not logprobs:
                return 0.8

            # Calculate average probability
            import math
            probs = [math.exp(token.logprob) for token in logprobs if token.logprob is not None]

            if not probs:
                return 0.8

            avg_prob = sum(probs) / len(probs)
            return min(avg_prob, 0.99)

        except Exception as e:
            print(f"Warning: Could not calculate confidence: {str(e)}")
            return 0.8

    def get_confidence(self, problem: str, answer: str) -> float:
        """
        Calculate confidence for a specific problem-answer pair.

        Args:
            problem: Problem text
            answer: Proposed answer

        Returns:
            Confidence score
        """
        # Create verification prompt
        verification_prompt = f"""Problem: {problem}

Proposed Answer: {answer}

Is this answer correct? Rate your confidence from 0 to 1.
Respond with just a number between 0 and 1."""

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a mathematics answer verifier."},
                    {"role": "user", "content": verification_prompt}
                ],
                temperature=0.3,
                max_tokens=10
            )

            confidence_text = response.choices[0].message.content.strip()

            # Extract numeric confidence
            import re
            match = re.search(r'(\d+\.?\d*)', confidence_text)
            if match:
                return float(match.group(1))

            return 0.7

        except Exception as e:
            print(f"Error in confidence calculation: {str(e)}")
            return 0.7

    def batch_predict(self, problems: list, **kwargs) -> list:
        """
        Batch prediction for multiple problems.

        Args:
            problems: List of problem texts
            **kwargs: Additional parameters

        Returns:
            List of prediction dictionaries
        """
        results = []
        for problem in problems:
            result = self.predict(problem, **kwargs)
            results.append(result)

        return results
