"""
HERALD Ensemble Architecture
Main ensemble orchestration combining NuminaMath, GPT-4o, and Mistral router.
"""

import torch
import numpy as np
from typing import Dict, Any, List, Optional
from collections import Counter
import math

from models.numina_math_model import NuminaMathModel
from models.gpt4_model import GPT4Model
from models.mistral_router import MistralRouter


class HERALDEnsemble:
    """
    HERALD: Hybrid Ensemble Reasoning with Adaptive Learning and Distillation

    Core ensemble architecture orchestrating three models through adaptive weighting.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize HERALD ensemble.

        Args:
            config: Configuration dictionary
        """
        self.config = config

        # Initialize models
        print("Loading NuminaMath-7B-TIR...")
        self.numina_model = NuminaMathModel(config['models']['numina_math'])

        print("Loading GPT-4o...")
        self.gpt4_model = GPT4Model(config['models']['gpt4'])

        print("Loading Mistral-7B Router...")
        self.mistral_router = MistralRouter(config['models']['mistral_router'])

        # Model weights (updated during ensemble operation)
        self.model_weights = {
            'numina_math': config['models']['numina_math']['weight'],
            'gpt4': config['models']['gpt4']['weight'],
            'mistral': config['models']['mistral_router']['weight']
        }

        # Historical performance tracking
        self.performance_history = {
            'numina_math': [],
            'gpt4': [],
            'mistral': []
        }

        # Calibration parameters
        self.temperature_params = {
            'numina_math': 1.0,
            'gpt4': 1.0,
            'mistral': 1.0
        }

        # Ensemble configuration
        self.gamma = config['calibration']['gamma']
        self.voting_iterations = config['ensemble']['voting_iterations']
        self.entropy_threshold = config['ensemble']['entropy_threshold']
        self.entropy_delta = config['ensemble']['entropy_delta']
        self.early_stopping = config['ensemble']['early_stopping']

    def predict(self, problem: str, problem_features: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Generate ensemble prediction for a problem.

        Args:
            problem: Mathematical problem text
            problem_features: Optional problem features for adaptive weighting

        Returns:
            Ensemble prediction with answer, confidence, reasoning
        """
        # Route problem to determine primary model
        routing_decision = self.mistral_router.route_problem(problem)

        # Get predictions from all models
        predictions = self._get_all_predictions(problem)

        # Apply confidence calibration
        calibrated_predictions = self._calibrate_predictions(predictions)

        # Compute adaptive weights
        adaptive_weights = self._compute_adaptive_weights(
            problem,
            calibrated_predictions,
            problem_features
        )

        # Perform iterative majority voting
        ensemble_result = self._iterative_voting(
            calibrated_predictions,
            adaptive_weights
        )

        # Post-process answer
        final_answer = self._normalize_answer(ensemble_result['answer'])

        return {
            'answer': final_answer,
            'confidence': ensemble_result['confidence'],
            'reasoning': ensemble_result['reasoning'],
            'model_contributions': ensemble_result['contributions'],
            'routing_decision': routing_decision
        }

    def _get_all_predictions(self, problem: str) -> Dict[str, Dict[str, Any]]:
        """
        Get predictions from all models.

        Args:
            problem: Problem text

        Returns:
            Dictionary of predictions from each model
        """
        predictions = {}

        # NuminaMath prediction
        try:
            predictions['numina_math'] = self.numina_model.predict(problem)
        except Exception as e:
            print(f"NuminaMath prediction error: {str(e)}")
            predictions['numina_math'] = {
                'answer': 'Error',
                'confidence': 0.0,
                'reasoning': '',
                'tool_used': False
            }

        # GPT-4 prediction
        try:
            predictions['gpt4'] = self.gpt4_model.predict(problem)
        except Exception as e:
            print(f"GPT-4 prediction error: {str(e)}")
            predictions['gpt4'] = {
                'answer': 'Error',
                'confidence': 0.0,
                'reasoning': '',
                'tool_used': False
            }

        # Mistral prediction
        try:
            predictions['mistral'] = self.mistral_router.predict(problem)
        except Exception as e:
            print(f"Mistral prediction error: {str(e)}")
            predictions['mistral'] = {
                'answer': 'Error',
                'confidence': 0.0,
                'reasoning': '',
                'tool_used': False
            }

        return predictions

    def _calibrate_predictions(self, predictions: Dict[str, Dict]) -> Dict[str, Dict]:
        """
        Apply temperature calibration to confidence scores.

        c_i^cal(x) = σ(f_i(x) / T_i)

        Args:
            predictions: Raw predictions from models

        Returns:
            Predictions with calibrated confidence scores
        """
        calibrated = {}

        for model_name, pred in predictions.items():
            confidence = pred['confidence']
            temperature = self.temperature_params.get(model_name, 1.0)

            # Apply temperature scaling
            # Convert to logit, scale, convert back
            logit = math.log(max(confidence, 1e-10) / max(1 - confidence, 1e-10))
            scaled_logit = logit / temperature
            calibrated_confidence = 1 / (1 + math.exp(-scaled_logit))

            calibrated[model_name] = pred.copy()
            calibrated[model_name]['calibrated_confidence'] = calibrated_confidence

        return calibrated

    def _compute_adaptive_weights(
        self,
        problem: str,
        predictions: Dict[str, Dict],
        features: Optional[Dict] = None
    ) -> Dict[str, float]:
        """
        Compute adaptive ensemble weights based on problem and confidence.

        w_i(x) = exp(γ * c_i^cal(x) * s_i(x)) / Σ_j exp(γ * c_j^cal(x) * s_j(x))

        Args:
            problem: Problem text
            predictions: Calibrated predictions
            features: Optional problem features

        Returns:
            Adaptive weight for each model
        """
        scores = {}

        for model_name, pred in predictions.items():
            # Get calibrated confidence
            c_cal = pred.get('calibrated_confidence', pred['confidence'])

            # Get historical success rate for similar problems
            s_i = self._get_historical_success_rate(model_name, features)

            # Compute score: γ * c_cal * s_i
            scores[model_name] = self.gamma * c_cal * s_i

        # Softmax normalization
        max_score = max(scores.values())
        exp_scores = {k: math.exp(v - max_score) for k, v in scores.items()}
        sum_exp = sum(exp_scores.values())

        weights = {k: v / sum_exp for k, v in exp_scores.items()}

        return weights

    def _get_historical_success_rate(self, model_name: str, features: Optional[Dict]) -> float:
        """
        Get historical success rate for model on similar problems.

        Args:
            model_name: Name of model
            features: Problem features

        Returns:
            Success rate [0, 1]
        """
        history = self.performance_history.get(model_name, [])

        if not history:
            # Default rates based on overall performance
            defaults = {
                'numina_math': 0.78,
                'gpt4': 0.72,
                'mistral': 0.68
            }
            return defaults.get(model_name, 0.7)

        # If features provided, filter by similarity
        if features:
            # Simplified: use recent performance
            recent_history = history[-100:]
            if recent_history:
                return sum(recent_history) / len(recent_history)

        # Overall success rate
        return sum(history) / len(history)

    def _iterative_voting(
        self,
        predictions: Dict[str, Dict],
        weights: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Perform iterative majority voting with entropy-based early stopping.

        H^(k) = -Σ_y p_y^(k) log p_y^(k)

        Args:
            predictions: Model predictions
            weights: Model weights

        Returns:
            Ensemble result with answer and confidence
        """
        # Collect all answers with weights
        answers = []
        answer_weights = []
        reasonings = []

        for model_name, pred in predictions.items():
            if pred['answer'] != 'Error':
                answers.append(pred['answer'])
                answer_weights.append(weights[model_name])
                reasonings.append(f"{model_name}: {pred['reasoning']}")

        if not answers:
            return {
                'answer': 'No valid predictions',
                'confidence': 0.0,
                'reasoning': 'All models failed',
                'contributions': weights
            }

        # Iterative voting with early stopping
        prev_entropy = float('inf')

        for iteration in range(self.voting_iterations):
            # Normalize answers and compute distribution
            answer_probs = self._compute_answer_distribution(answers, answer_weights)

            # Calculate entropy
            entropy = self._calculate_entropy(answer_probs)

            # Check early stopping conditions
            if self.early_stopping:
                if entropy < self.entropy_threshold:
                    break
                if abs(entropy - prev_entropy) < self.entropy_delta:
                    break

            prev_entropy = entropy

        # Select answer with highest weighted probability
        best_answer = max(answer_probs.items(), key=lambda x: x[1])[0]
        best_confidence = answer_probs[best_answer]

        # Combine reasonings
        combined_reasoning = "\n\n".join(reasonings)

        return {
            'answer': best_answer,
            'confidence': best_confidence,
            'reasoning': combined_reasoning,
            'contributions': weights
        }

    def _compute_answer_distribution(
        self,
        answers: List[str],
        weights: List[float]
    ) -> Dict[str, float]:
        """
        Compute weighted probability distribution over answers.

        Args:
            answers: List of answers
            weights: Corresponding weights

        Returns:
            Dictionary mapping answers to probabilities
        """
        # Group by normalized answer
        answer_groups = {}

        for answer, weight in zip(answers, weights):
            normalized = self._normalize_answer(answer)
            if normalized not in answer_groups:
                answer_groups[normalized] = 0.0
            answer_groups[normalized] += weight

        # Normalize to probability distribution
        total_weight = sum(answer_groups.values())
        if total_weight > 0:
            return {k: v / total_weight for k, v in answer_groups.items()}

        return {}

    def _calculate_entropy(self, prob_dist: Dict[str, float]) -> float:
        """
        Calculate Shannon entropy of probability distribution.

        H = -Σ p * log(p)

        Args:
            prob_dist: Probability distribution

        Returns:
            Entropy value
        """
        entropy = 0.0
        for prob in prob_dist.values():
            if prob > 0:
                entropy -= prob * math.log(prob)

        return entropy

    def _normalize_answer(self, answer: str) -> str:
        """
        Normalize answer to canonical form for comparison.

        Args:
            answer: Raw answer string

        Returns:
            Normalized answer
        """
        from sympy import sympify, simplify
        from decimal import Decimal

        try:
            # Try symbolic parsing
            expr = sympify(answer)
            simplified = simplify(expr)
            return str(simplified)
        except:
            pass

        try:
            # Try numeric parsing
            decimal_val = Decimal(answer.strip())
            return str(decimal_val)
        except:
            pass

        # Fallback: string normalization
        normalized = answer.strip().lower()
        normalized = normalized.replace(' ', '')

        return normalized

    def update_performance(self, model_name: str, correct: bool):
        """
        Update historical performance tracking.

        Args:
            model_name: Name of model
            correct: Whether prediction was correct
        """
        if model_name in self.performance_history:
            self.performance_history[model_name].append(1.0 if correct else 0.0)

            # Keep only recent history
            if len(self.performance_history[model_name]) > 1000:
                self.performance_history[model_name] = self.performance_history[model_name][-1000:]

    def calibrate_temperatures(self, validation_data: List[Dict]):
        """
        Calibrate temperature parameters on validation data.

        Args:
            validation_data: Validation examples
        """
        print("Calibrating temperature parameters...")

        models = {
            'numina_math': self.numina_model,
            'gpt4': self.gpt4_model,
            'mistral': self.mistral_router
        }

        for model_name, model in models.items():
            temp = model.calibrate_temperature(validation_data)
            self.temperature_params[model_name] = temp
            print(f"{model_name}: T = {temp:.3f}")
