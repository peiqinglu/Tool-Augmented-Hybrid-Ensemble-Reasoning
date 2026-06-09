"""
Base model interface for HERALD ensemble system.
Defines the abstract interface that all models must implement.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import torch


class BaseModel(ABC):
    """
    Abstract base class for all models in the HERALD ensemble.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize base model with configuration.

        Args:
            config: Model configuration dictionary
        """
        self.config = config
        self.model_name = config.get('name', 'unknown')
        self.device = config.get('device', 'cpu')

    @abstractmethod
    def predict(self, problem: str, **kwargs) -> Dict[str, Any]:
        """
        Generate prediction for a given problem.

        Args:
            problem: Mathematical problem text
            **kwargs: Additional parameters

        Returns:
            Dictionary containing:
                - answer: Predicted answer
                - confidence: Confidence score [0, 1]
                - reasoning: Step-by-step reasoning
                - tool_used: Whether computational tools were used
        """
        pass

    @abstractmethod
    def get_confidence(self, problem: str, answer: str) -> float:
        """
        Calculate confidence score for a given problem-answer pair.

        Args:
            problem: Mathematical problem text
            answer: Proposed answer

        Returns:
            Confidence score in [0, 1]
        """
        pass

    def calibrate_temperature(self, validation_data: List[Dict]) -> float:
        """
        Optimize temperature parameter for confidence calibration.

        Args:
            validation_data: List of validation examples

        Returns:
            Optimal temperature value
        """
        temperatures = torch.linspace(0.5, 5.0, 20)
        best_temp = 1.0
        best_ece = float('inf')

        for temp in temperatures:
            ece = self._compute_ece(validation_data, temp.item())
            if ece < best_ece:
                best_ece = ece
                best_temp = temp.item()

        return best_temp

    def _compute_ece(self, data: List[Dict], temperature: float, num_bins: int = 15) -> float:
        """
        Compute Expected Calibration Error.

        Args:
            data: Validation data
            temperature: Temperature for scaling
            num_bins: Number of bins for calibration

        Returns:
            ECE value
        """
        confidences = []
        accuracies = []

        for example in data:
            prob = example['problem']
            true_answer = example['answer']
            pred = self.predict(prob)

            confidence = self._apply_temperature(pred['confidence'], temperature)
            correct = self._check_equivalence(pred['answer'], true_answer)

            confidences.append(confidence)
            accuracies.append(1.0 if correct else 0.0)

        return self._calculate_ece(confidences, accuracies, num_bins)

    def _apply_temperature(self, confidence: float, temperature: float) -> float:
        """Apply temperature scaling to confidence score."""
        logit = torch.log(torch.tensor(confidence) / (1 - torch.tensor(confidence) + 1e-10))
        scaled = torch.sigmoid(logit / temperature)
        return scaled.item()

    def _calculate_ece(self, confidences: List[float], accuracies: List[float], num_bins: int) -> float:
        """Calculate ECE from confidence and accuracy lists."""
        bin_boundaries = torch.linspace(0, 1, num_bins + 1)
        ece = 0.0
        n = len(confidences)

        for i in range(num_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]

            in_bin = [(c >= bin_lower and c < bin_upper) for c in confidences]
            bin_size = sum(in_bin)

            if bin_size > 0:
                avg_confidence = sum([c for c, in_b in zip(confidences, in_bin) if in_b]) / bin_size
                avg_accuracy = sum([a for a, in_b in zip(accuracies, in_bin) if in_b]) / bin_size
                ece += (bin_size / n) * abs(avg_accuracy - avg_confidence)

        return ece

    def _check_equivalence(self, answer1: str, answer2: str, epsilon: float = 1e-6) -> bool:
        """
        Check if two answers are mathematically equivalent.

        Args:
            answer1: First answer
            answer2: Second answer
            epsilon: Tolerance for numerical comparison

        Returns:
            True if answers are equivalent
        """
        from sympy import sympify, simplify
        from sympy.parsing.sympy_parser import parse_expr

        try:
            # Try symbolic comparison
            expr1 = sympify(answer1)
            expr2 = sympify(answer2)
            diff = simplify(expr1 - expr2)
            return abs(float(diff)) < epsilon
        except:
            # Fallback to string comparison
            return str(answer1).strip() == str(answer2).strip()
