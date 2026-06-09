"""
Evaluation Metrics for HERALD System
Implements Accuracy, PCS, Consistency, Efficiency, and TUE metrics.
"""

import numpy as np
from typing import Dict, Any, List
from sympy import sympify, simplify
import math


class MetricsCalculator:
    """
    Comprehensive metrics calculator for mathematical problem-solving evaluation.
    """

    def __init__(self):
        """Initialize metrics calculator."""
        pass

    def compute_all_metrics(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict],
        num_runs: int = 10
    ) -> Dict[str, float]:
        """
        Compute all evaluation metrics.

        Args:
            predictions: List of predictions with answers, reasoning, etc.
            ground_truth: List of ground truth examples
            num_runs: Number of runs for consistency metric

        Returns:
            Dictionary of metric values
        """
        metrics = {}

        # Accuracy
        metrics['accuracy'] = self.compute_accuracy(predictions, ground_truth)

        # Partial Credit Score
        metrics['pcs'] = self.compute_pcs(predictions, ground_truth)

        # Consistency (requires multiple runs)
        metrics['consistency'] = self.compute_consistency(predictions, num_runs)

        # Efficiency
        metrics['efficiency'] = self.compute_efficiency(
            predictions,
            ground_truth
        )

        # Tool Utilization Effectiveness
        metrics['tue'] = self.compute_tue(predictions, ground_truth)

        return metrics

    def compute_accuracy(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> float:
        """
        Compute exact match accuracy.

        Accuracy = (1/N) Σ I[Normalize(ŷ_i) = Normalize(y_i)]

        Args:
            predictions: Model predictions
            ground_truth: Ground truth answers

        Returns:
            Accuracy score [0, 1]
        """
        if len(predictions) != len(ground_truth):
            raise ValueError("Predictions and ground truth must have same length")

        n = len(predictions)
        correct = 0

        for pred, gt in zip(predictions, ground_truth):
            pred_answer = self._normalize_answer(pred.get('answer', ''))
            true_answer = self._normalize_answer(gt.get('answer', ''))

            if self._check_equivalence(pred_answer, true_answer):
                correct += 1

        return correct / n if n > 0 else 0.0

    def compute_pcs(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> float:
        """
        Compute Partial Credit Score based on step correctness.

        PCS = (1/N) Σ Σ (w_j * I[correct_ij]) / Σ w_k

        Args:
            predictions: Model predictions with reasoning steps
            ground_truth: Ground truth with solution steps

        Returns:
            Partial credit score [0, 1]
        """
        n = len(predictions)
        total_pcs = 0.0

        for pred, gt in zip(predictions, ground_truth):
            # Extract reasoning steps
            pred_steps = self._extract_steps(pred.get('reasoning', ''))
            true_steps = gt.get('solution_steps', [])

            if not true_steps:
                # If no step-level ground truth, use binary scoring
                if self._check_equivalence(
                    pred.get('answer', ''),
                    gt.get('answer', '')
                ):
                    total_pcs += 1.0
                continue

            # Compute step-level correctness
            step_score = self._score_steps(pred_steps, true_steps)
            total_pcs += step_score

        return total_pcs / n if n > 0 else 0.0

    def compute_consistency(
        self,
        predictions_multiple_runs: List[List[Dict]],
        num_runs: int = 10
    ) -> float:
        """
        Compute consistency across multiple runs.

        Consistency = (1/N) Σ (max_y |{r: ŷ_i^(r) = y}|) / R

        Args:
            predictions_multiple_runs: List of prediction lists from multiple runs
            num_runs: Number of runs

        Returns:
            Consistency score [0, 1]
        """
        if not predictions_multiple_runs or len(predictions_multiple_runs) == 0:
            return 0.0

        n_problems = len(predictions_multiple_runs[0])
        total_consistency = 0.0

        for problem_idx in range(n_problems):
            # Collect answers from all runs for this problem
            answers = []
            for run_predictions in predictions_multiple_runs:
                if problem_idx < len(run_predictions):
                    answer = self._normalize_answer(
                        run_predictions[problem_idx].get('answer', '')
                    )
                    answers.append(answer)

            # Find most common answer
            if answers:
                from collections import Counter
                answer_counts = Counter(answers)
                most_common_count = answer_counts.most_common(1)[0][1]
                consistency = most_common_count / len(answers)
                total_consistency += consistency

        return total_consistency / n_problems if n_problems > 0 else 0.0

    def compute_efficiency(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> float:
        """
        Compute efficiency metric (accuracy/resource trade-off).

        Efficiency = Accuracy / (log(1 + Time) * log(1 + Memory))

        Args:
            predictions: Predictions with timing/memory info
            ground_truth: Ground truth

        Returns:
            Efficiency score
        """
        # Compute accuracy
        accuracy = self.compute_accuracy(predictions, ground_truth)

        # Compute average time and memory
        avg_time = np.mean([
            pred.get('time', 1.0) for pred in predictions
        ])

        avg_memory = np.mean([
            pred.get('memory', 1.0) for pred in predictions
        ])

        # Compute efficiency
        efficiency = accuracy / (
            math.log(1 + avg_time) * math.log(1 + avg_memory)
        )

        return efficiency

    def compute_tue(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> float:
        """
        Compute Tool Utilization Effectiveness.

        TUE = Σ I[tool_used_i] * I[correct_i] / Σ I[tool_used_i]

        Args:
            predictions: Predictions with tool usage info
            ground_truth: Ground truth

        Returns:
            TUE score [0, 1]
        """
        tool_used_correct = 0
        tool_used_total = 0

        for pred, gt in zip(predictions, ground_truth):
            if pred.get('tool_used', False):
                tool_used_total += 1

                pred_answer = self._normalize_answer(pred.get('answer', ''))
                true_answer = self._normalize_answer(gt.get('answer', ''))

                if self._check_equivalence(pred_answer, true_answer):
                    tool_used_correct += 1

        return tool_used_correct / tool_used_total if tool_used_total > 0 else 0.0

    def _normalize_answer(self, answer: str) -> str:
        """
        Normalize answer to canonical form.

        Args:
            answer: Raw answer

        Returns:
            Normalized answer
        """
        try:
            # Try symbolic normalization
            expr = sympify(answer)
            simplified = simplify(expr)
            return str(simplified)
        except:
            pass

        # Fallback to string normalization
        normalized = str(answer).strip().lower()
        normalized = normalized.replace(' ', '')

        return normalized

    def _check_equivalence(
        self,
        answer1: str,
        answer2: str,
        epsilon: float = 1e-6
    ) -> bool:
        """
        Check if two answers are mathematically equivalent.

        Args:
            answer1: First answer
            answer2: Second answer
            epsilon: Tolerance for numerical comparison

        Returns:
            True if equivalent
        """
        # Try exact string match first
        if answer1 == answer2:
            return True

        # Try symbolic equivalence
        try:
            expr1 = sympify(answer1)
            expr2 = sympify(answer2)
            diff = simplify(expr1 - expr2)

            # Check if difference is zero
            if diff == 0:
                return True

            # Try numerical evaluation
            diff_val = abs(float(diff))
            return diff_val < epsilon
        except:
            pass

        # Try numerical comparison with relative tolerance
        try:
            val1 = float(answer1)
            val2 = float(answer2)

            # Relative equivalence check
            max_val = max(abs(val1), abs(val2), 1.0)
            relative_diff = abs(val1 - val2) / max_val

            return relative_diff < epsilon
        except:
            pass

        return False

    def _extract_steps(self, reasoning: str) -> List[str]:
        """
        Extract reasoning steps from solution text.

        Args:
            reasoning: Solution reasoning text

        Returns:
            List of reasoning steps
        """
        # Split by common step indicators
        steps = []

        # Try numbered steps
        lines = reasoning.split('\n')
        current_step = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check if new step
            if (line[0].isdigit() and '.' in line[:3]) or \
               line.startswith('Step ') or \
               line.startswith('Therefore'):
                if current_step:
                    steps.append(' '.join(current_step))
                current_step = [line]
            else:
                current_step.append(line)

        if current_step:
            steps.append(' '.join(current_step))

        return steps if steps else [reasoning]

    def _score_steps(self, pred_steps: List[str], true_steps: List[str]) -> float:
        """
        Score correctness of reasoning steps.

        Args:
            pred_steps: Predicted steps
            true_steps: True solution steps

        Returns:
            Step score [0, 1]
        """
        if not true_steps:
            return 0.0

        # Simplified scoring: check for keyword overlap
        total_score = 0.0
        weights = [1.0] * len(true_steps)  # Equal weights
        total_weight = sum(weights)

        for i, true_step in enumerate(true_steps):
            # Check if this step is covered in predictions
            true_keywords = set(true_step.lower().split())

            best_overlap = 0.0
            for pred_step in pred_steps:
                pred_keywords = set(pred_step.lower().split())
                overlap = len(true_keywords & pred_keywords) / len(true_keywords | pred_keywords)
                best_overlap = max(best_overlap, overlap)

            # Add weighted score
            total_score += weights[i] * best_overlap

        return total_score / total_weight if total_weight > 0 else 0.0

    def generate_report(
        self,
        metrics: Dict[str, float],
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> str:
        """
        Generate evaluation report.

        Args:
            metrics: Computed metrics
            predictions: Predictions
            ground_truth: Ground truth

        Returns:
            Formatted report string
        """
        report = []
        report.append("=" * 60)
        report.append("HERALD Evaluation Report")
        report.append("=" * 60)
        report.append("")

        # Overall metrics
        report.append("Overall Metrics:")
        report.append(f"  Accuracy:    {metrics['accuracy']:.4f}")
        report.append(f"  PCS:         {metrics['pcs']:.4f}")
        report.append(f"  Consistency: {metrics['consistency']:.4f}")
        report.append(f"  Efficiency:  {metrics['efficiency']:.4f}")
        report.append(f"  TUE:         {metrics['tue']:.4f}")
        report.append("")

        # Dataset statistics
        report.append("Dataset Statistics:")
        report.append(f"  Total examples: {len(predictions)}")

        tool_used = sum(1 for p in predictions if p.get('tool_used', False))
        report.append(f"  Tool usage rate: {tool_used / len(predictions):.2%}")

        avg_confidence = np.mean([p.get('confidence', 0) for p in predictions])
        report.append(f"  Avg confidence: {avg_confidence:.4f}")

        report.append("")
        report.append("=" * 60)

        return '\n'.join(report)
