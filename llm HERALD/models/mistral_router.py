"""
Mistral-7B router model trained via knowledge distillation.
Serves as lightweight router and fallback solver.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Dict, Any, Optional
import re

from models.base_model import BaseModel


class MistralRouter(BaseModel):
    """
    Mistral-7B model serving dual purposes:
    1. Lightweight router for problem type classification
    2. Fallback solver for low-confidence problems
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Mistral router model.

        Args:
            config: Model configuration
        """
        super().__init__(config)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config['name'],
            trust_remote_code=True
        )

        # Load with quantization if specified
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

        # Router head for model selection
        self.router_head = self._build_router_head()

    def _build_router_head(self) -> torch.nn.Module:
        """
        Build router head for selecting which model should handle a problem.

        Returns:
            Router classification head
        """
        hidden_size = self.model.config.hidden_size

        return torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_size),
            torch.nn.Linear(hidden_size, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 3),  # NuminaMath, GPT-4, Mistral
            torch.nn.Softmax(dim=-1)
        ).to(self.device)

    def route_problem(self, problem: str) -> Dict[str, Any]:
        """
        Determine which model should handle the problem.

        Args:
            problem: Problem text

        Returns:
            Dictionary with routing decision and confidence
        """
        # Encode problem
        inputs = self.tokenizer(problem, return_tensors="pt", truncation=True, max_length=512).to(self.device)

        with torch.no_grad():
            # Get hidden representation
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )

            # Use last hidden state
            hidden_state = outputs.hidden_states[-1][:, -1, :]

            # Route through router head
            routing_probs = self.router_head(hidden_state)

        model_names = ['numina_math', 'gpt4', 'mistral']
        selected_idx = torch.argmax(routing_probs, dim=-1).item()
        selected_model = model_names[selected_idx]
        confidence = routing_probs[0, selected_idx].item()

        return {
            'selected_model': selected_model,
            'confidence': confidence,
            'all_probs': {
                name: routing_probs[0, i].item()
                for i, name in enumerate(model_names)
            }
        }

    def predict(self, problem: str, **kwargs) -> Dict[str, Any]:
        """
        Generate prediction as fallback solver.

        Args:
            problem: Problem text
            **kwargs: Additional parameters

        Returns:
            Prediction dictionary
        """
        prompt = self._format_prompt(problem)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                num_return_sequences=1,
                pad_token_id=self.tokenizer.eos_token_id,
                output_scores=True,
                return_dict_in_generate=True
            )

        generated_text = self.tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
        answer = self._extract_answer(generated_text)
        confidence = self._compute_generation_confidence(outputs)

        return {
            'answer': answer,
            'confidence': confidence,
            'reasoning': generated_text,
            'tool_used': False
        }

    def _format_prompt(self, problem: str) -> str:
        """Format problem for Mistral model."""
        return f"""[INST] You are a mathematics expert. Solve the following problem step by step.
Provide your final answer in \\boxed{{}} format.

Problem: {problem}
[/INST]

Solution:"""

    def _extract_answer(self, text: str) -> str:
        """Extract answer from generated text."""
        # Look for \boxed{answer}
        pattern = r'\\boxed\{([^}]+)\}'
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()

        # Fallback patterns
        patterns = [
            r'final answer[:\s]+([^\n\.]+)',
            r'answer[:\s]+([^\n\.]+)',
            r'therefore[,\s]+([^\n\.]+)'
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        return "Unable to extract answer"

    def _compute_generation_confidence(self, outputs) -> float:
        """
        Compute confidence from generation scores.

        Args:
            outputs: Generation outputs with scores

        Returns:
            Confidence value
        """
        if hasattr(outputs, 'scores') and outputs.scores:
            # Calculate average max probability across generated tokens
            probs = []
            for score in outputs.scores:
                prob = torch.softmax(score, dim=-1)
                max_prob = torch.max(prob).item()
                probs.append(max_prob)

            return sum(probs) / len(probs) if probs else 0.5

        return 0.5

    def get_confidence(self, problem: str, answer: str) -> float:
        """
        Calculate confidence for problem-answer pair.

        Args:
            problem: Problem text
            answer: Proposed answer

        Returns:
            Confidence score
        """
        prompt = f"{problem}\n\nAnswer: {answer}"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits

            # Calculate perplexity-based confidence
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = inputs['input_ids'][..., 1:].contiguous()

            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

            perplexity = torch.exp(loss)
            confidence = 1.0 / (1.0 + perplexity.item() * 0.1)

        return confidence

    def train_from_distillation(
        self,
        teacher_predictions: list,
        problems: list,
        true_answers: list,
        config: Dict[str, Any]
    ):
        """
        Train router via knowledge distillation from ensemble.

        Args:
            teacher_predictions: Predictions from ensemble
            problems: Training problems
            true_answers: Ground truth answers
            config: Training configuration
        """
        self.model.train()

        # Knowledge distillation parameters
        temperature = config.get('temperature', 4.0)
        alpha = config.get('alpha', 0.3)
        learning_rate = config.get('learning_rate', 2e-5)
        num_steps = config.get('training_steps', 3000)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)

        for step in range(num_steps):
            # Sample batch
            batch_idx = torch.randint(0, len(problems), (config.get('batch_size', 4),))

            batch_loss = 0.0
            for idx in batch_idx:
                problem = problems[idx]
                true_answer = true_answers[idx]
                teacher_pred = teacher_predictions[idx]

                # Compute losses
                hard_loss = self._compute_hard_loss(problem, true_answer)
                soft_loss = self._compute_soft_loss(problem, teacher_pred, temperature)

                # Combined loss: L_KD = α * L_hard + (1-α) * L_soft
                loss = alpha * hard_loss + (1 - alpha) * soft_loss
                batch_loss += loss

            # Optimize
            batch_loss = batch_loss / len(batch_idx)
            batch_loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            if step % 100 == 0:
                print(f"Distillation step {step}/{num_steps}, Loss: {batch_loss.item():.4f}")

        self.model.eval()

    def _compute_hard_loss(self, problem: str, true_answer: str) -> torch.Tensor:
        """Compute loss against ground truth."""
        prompt = f"{problem}\nAnswer: {true_answer}"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        outputs = self.model(**inputs, labels=inputs['input_ids'])
        return outputs.loss

    def _compute_soft_loss(self, problem: str, teacher_pred: Dict, temperature: float) -> torch.Tensor:
        """
        Compute KL divergence loss with teacher predictions.

        L_soft = τ² * KL(σ(z_s/τ) || σ(z_t/τ))
        """
        inputs = self.tokenizer(problem, return_tensors="pt").to(self.device)

        outputs = self.model(**inputs)
        student_logits = outputs.logits

        # Temperature scaling
        student_probs = torch.softmax(student_logits / temperature, dim=-1)

        # Mock teacher probabilities (in practice, would use actual teacher logits)
        teacher_probs = student_probs.detach()  # Placeholder

        kl_loss = torch.nn.functional.kl_div(
            torch.log(student_probs + 1e-10),
            teacher_probs,
            reduction='batchmean'
        )

        return temperature ** 2 * kl_loss
