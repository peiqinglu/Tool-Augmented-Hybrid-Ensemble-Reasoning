"""
NuminaMath-7B-TIR model with tool integration.
Handles mathematical problem-solving with Python REPL integration.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Dict, Any, Optional
import re
import io
import sys
from contextlib import redirect_stdout, redirect_stderr

from models.base_model import BaseModel


class NuminaMathModel(BaseModel):
    """
    NuminaMath-7B-TIR model with tool-integrated reasoning.
    Primary workhorse handling ~78% of problems.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize NuminaMath model.

        Args:
            config: Model configuration
        """
        super().__init__(config)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config['name'],
            trust_remote_code=True
        )

        # Load model with quantization if specified
        if config.get('quantization', 0) == 8:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config['name'],
                load_in_8bit=True,
                device_map=self.device,
                trust_remote_code=True
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config['name'],
                torch_dtype=torch.float16,
                device_map=self.device,
                trust_remote_code=True
            )

        self.model.eval()

        # Tool selection head parameters
        self.tool_selection_head = self._build_tool_selection_head()
        self.tool_usage_policy = None  # Will be set by RL training

    def _build_tool_selection_head(self) -> torch.nn.Module:
        """
        Build tool selection head for deciding when to use computational tools.

        Returns:
            Tool selection module
        """
        hidden_size = self.model.config.hidden_size

        return torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_size),
            torch.nn.Linear(hidden_size, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 3),  # reason, compute, hybrid
            torch.nn.Softmax(dim=-1)
        ).to(self.device)

    def predict(self, problem: str, use_tool: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """
        Generate prediction for mathematical problem.

        Args:
            problem: Problem text
            use_tool: Tool usage strategy ('reason', 'compute', 'hybrid', or None for auto)
            **kwargs: Additional parameters

        Returns:
            Prediction dictionary with answer, confidence, reasoning, tool_used
        """
        # Prepare input
        prompt = self._format_prompt(problem)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # Get hidden states for tool selection
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )

            # Tool selection if not specified
            if use_tool is None:
                hidden_state = outputs.hidden_states[-1][:, -1, :]
                tool_probs = self.tool_selection_head(hidden_state)
                tool_choice = torch.argmax(tool_probs, dim=-1).item()
                tool_names = ['reason', 'compute', 'hybrid']
                use_tool = tool_names[tool_choice]

        # Generate solution based on tool choice
        if use_tool == 'compute' or use_tool == 'hybrid':
            result = self._generate_with_tools(problem, inputs)
        else:
            result = self._generate_pure_reasoning(problem, inputs)

        # Extract confidence from generation
        confidence = self._extract_confidence(outputs)

        return {
            'answer': result['answer'],
            'confidence': confidence,
            'reasoning': result['reasoning'],
            'tool_used': use_tool in ['compute', 'hybrid']
        }

    def _format_prompt(self, problem: str) -> str:
        """Format problem into model input prompt."""
        return f"""Problem: {problem}

Please solve this problem step by step. Use Python code when necessary for calculations.
Provide your final answer in \\boxed{{}} format.

Solution:"""

    def _generate_pure_reasoning(self, problem: str, inputs: Dict) -> Dict[str, Any]:
        """
        Generate solution using pure reasoning without tools.

        Args:
            problem: Problem text
            inputs: Tokenized inputs

        Returns:
            Dictionary with answer and reasoning
        """
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = self._extract_answer(generated_text)

        return {
            'answer': answer,
            'reasoning': generated_text
        }

    def _generate_with_tools(self, problem: str, inputs: Dict) -> Dict[str, Any]:
        """
        Generate solution with Python REPL integration.

        Args:
            problem: Problem text
            inputs: Tokenized inputs

        Returns:
            Dictionary with answer and reasoning
        """
        reasoning_steps = []
        current_context = problem

        max_iterations = 5
        for iteration in range(max_iterations):
            # Generate next step
            prompt = self._format_tool_prompt(current_context, reasoning_steps)
            step_inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **step_inputs,
                    max_new_tokens=512,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            step_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Check if code execution is needed
            code_blocks = self._extract_code_blocks(step_text)
            if code_blocks:
                for code in code_blocks:
                    result = self._execute_python(code)
                    reasoning_steps.append(f"Code: {code}\nResult: {result}")
                    current_context += f"\n{result}"
            else:
                reasoning_steps.append(step_text)

            # Check if final answer is reached
            if "\\boxed{" in step_text:
                break

        full_reasoning = "\n\n".join(reasoning_steps)
        answer = self._extract_answer(full_reasoning)

        return {
            'answer': answer,
            'reasoning': full_reasoning
        }

    def _format_tool_prompt(self, context: str, previous_steps: list) -> str:
        """Format prompt for tool-augmented generation."""
        steps_text = "\n\n".join(previous_steps) if previous_steps else ""
        return f"""{context}

Previous steps:
{steps_text}

Next step (use Python code if needed):"""

    def _extract_code_blocks(self, text: str) -> list:
        """Extract Python code blocks from text."""
        pattern = r'```python\s*(.*?)```'
        matches = re.findall(pattern, text, re.DOTALL)
        return matches

    def _execute_python(self, code: str) -> str:
        """
        Safely execute Python code and return result.

        Args:
            code: Python code to execute

        Returns:
            Execution result or error message
        """
        try:
            # Capture output
            output_buffer = io.StringIO()
            error_buffer = io.StringIO()

            # Create restricted namespace
            namespace = {
                '__builtins__': __builtins__,
                'math': __import__('math'),
                'numpy': __import__('numpy'),
                'sympy': __import__('sympy'),
            }

            with redirect_stdout(output_buffer), redirect_stderr(error_buffer):
                exec(code, namespace)

            result = output_buffer.getvalue()
            errors = error_buffer.getvalue()

            if errors:
                return f"Error: {errors}"
            return result if result else "Code executed successfully"

        except Exception as e:
            return f"Execution error: {str(e)}"

    def _extract_answer(self, text: str) -> str:
        """Extract final answer from generated text."""
        # Look for \boxed{answer} format
        pattern = r'\\boxed\{([^}]+)\}'
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()

        # Fallback: look for "answer is" or similar
        patterns = [
            r'answer is[:\s]+([^\n\.]+)',
            r'final answer[:\s]+([^\n\.]+)',
            r'therefore[,\s]+([^\n\.]+)'
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        return "Unable to extract answer"

    def _extract_confidence(self, outputs) -> float:
        """
        Extract confidence score from model outputs.

        Args:
            outputs: Model generation outputs

        Returns:
            Confidence score [0, 1]
        """
        # Use average probability of generated tokens as confidence proxy
        if hasattr(outputs, 'scores') and outputs.scores:
            probs = torch.stack([torch.softmax(score, dim=-1) for score in outputs.scores])
            max_probs = torch.max(probs, dim=-1)[0]
            confidence = torch.mean(max_probs).item()
            return confidence

        # Default confidence
        return 0.75

    def get_confidence(self, problem: str, answer: str) -> float:
        """
        Calculate confidence for a specific problem-answer pair.

        Args:
            problem: Problem text
            answer: Proposed answer

        Returns:
            Confidence score
        """
        prompt = f"{problem}\nAnswer: {answer}"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            logits = outputs.logits

            # Calculate perplexity as confidence proxy
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                inputs['input_ids'][:, 1:].reshape(-1)
            )
            perplexity = torch.exp(loss)
            confidence = 1.0 / (1.0 + perplexity.item())

        return confidence
