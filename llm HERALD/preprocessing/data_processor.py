"""
Data Preprocessing and Augmentation Pipeline
Handles bilingual alignment, notation standardization, and augmentation.
"""

import re
import numpy as np
from typing import Dict, Any, List, Tuple
from transformers import AutoTokenizer, AutoModel
import torch
from sympy import sympify, N


class DataProcessor:
    """
    Comprehensive data preprocessing pipeline for mathematical problems.
    Handles bilingual alignment, notation standardization, and augmentation.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize data processor.

        Args:
            config: Configuration dictionary
        """
        self.config = config

        # Load multilingual BERT for alignment
        print("Loading mBERT for bilingual alignment...")
        self.tokenizer = AutoTokenizer.from_pretrained('bert-base-multilingual-cased')
        self.mbert_model = AutoModel.from_pretrained('bert-base-multilingual-cased')
        self.mbert_model.eval()

        # Preprocessing parameters
        self.alignment_threshold = config['preprocessing']['alignment_threshold']
        self.augmentation_factor = config['preprocessing']['augmentation_factor']
        self.epsilon_variation = config['preprocessing']['epsilon_variation']

    def process_dataset(self, raw_data: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """
        Process raw dataset through complete preprocessing pipeline.

        Args:
            raw_data: Raw problem data

        Returns:
            Tuple of (processed_data, flagged_problems)
        """
        print("Processing dataset...")

        processed = []
        flagged = []

        for idx, example in enumerate(raw_data):
            # Bilingual alignment verification
            if not self._verify_alignment(example.get('problem_ru', ''), example.get('problem_en', '')):
                flagged.append(example)
                continue

            # Standardize mathematical notation
            example['problem_en'] = self._standardize_notation(example['problem_en'])
            if 'problem_ru' in example:
                example['problem_ru'] = self._standardize_notation(example['problem_ru'])

            # Classify problem type
            example['problem_type'] = self._classify_problem(example['problem_en'])

            # Segment multi-part problems
            example['segments'] = self._segment_problem(example['problem_en'])

            processed.append(example)

        print(f"Processed {len(processed)} examples, flagged {len(flagged)} for review")

        return processed, flagged

    def _verify_alignment(self, text_ru: str, text_en: str) -> bool:
        """
        Verify bilingual alignment using mBERT embeddings.

        Score_align(x_ru, x_en) = cos(E_mBERT(x_ru), E_mBERT(x_en))

        Args:
            text_ru: Russian text
            text_en: English text

        Returns:
            True if alignment score is above threshold
        """
        if not text_ru or not text_en:
            return True  # Skip if only one language available

        # Get embeddings
        emb_ru = self._get_mbert_embedding(text_ru)
        emb_en = self._get_mbert_embedding(text_en)

        # Compute cosine similarity
        similarity = torch.nn.functional.cosine_similarity(
            emb_ru.unsqueeze(0),
            emb_en.unsqueeze(0)
        ).item()

        return similarity >= self.alignment_threshold

    def _get_mbert_embedding(self, text: str) -> torch.Tensor:
        """
        Get mBERT embedding for text.

        Args:
            text: Input text

        Returns:
            Embedding vector
        """
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512,
            padding=True
        )

        with torch.no_grad():
            outputs = self.mbert_model(**inputs)
            # Use [CLS] token embedding
            embedding = outputs.last_hidden_state[:, 0, :].squeeze(0)

        return embedding

    def _standardize_notation(self, text: str) -> str:
        """
        Standardize mathematical notation.

        x_canonical = T_math(Tokenize(x_raw))

        Args:
            text: Raw text

        Returns:
            Standardized text
        """
        # Convert Russian trigonometric functions
        text = re.sub(r'\btg\b', 'tan', text)
        text = re.sub(r'\bctg\b', 'cot', text)
        text = re.sub(r'\barcsin\b', 'asin', text)
        text = re.sub(r'\barccos\b', 'acos', text)
        text = re.sub(r'\barctg\b', 'atan', text)

        # Standardize decimal separators (comma to period)
        # Be careful to only replace in numeric contexts
        text = re.sub(r'(\d),(\d)', r'\1.\2', text)

        # Normalize multiplication symbols
        text = text.replace('×', '*')
        text = text.replace('·', '*')

        # Normalize division symbols
        text = text.replace('÷', '/')

        # Standardize exponentiation
        text = text.replace('^', '**')

        # Normalize square root
        text = re.sub(r'√\(([^)]+)\)', r'sqrt(\1)', text)
        text = re.sub(r'√(\d+)', r'sqrt(\1)', text)

        return text

    def _classify_problem(self, text: str) -> Dict[str, Any]:
        """
        Classify problem into mathematical categories.

        P(c|x) = softmax(W_c · BERT_cls(x) + b_c)

        Args:
            text: Problem text

        Returns:
            Classification result with category and confidence
        """
        # Simplified rule-based classification
        # In practice, would use trained classifier

        categories = {
            'algebra': ['equation', 'solve', 'polynomial', 'variable', 'expression'],
            'geometry': ['triangle', 'circle', 'angle', 'area', 'volume', 'perimeter'],
            'calculus': ['derivative', 'integral', 'limit', 'differential'],
            'probability': ['probability', 'random', 'expected', 'distribution'],
            'number_theory': ['prime', 'divisible', 'remainder', 'modulo', 'gcd'],
            'combinatorics': ['permutation', 'combination', 'arrange', 'choose'],
        }

        text_lower = text.lower()
        scores = {}

        for category, keywords in categories.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            scores[category] = score

        if max(scores.values()) == 0:
            return {'category': 'general', 'confidence': 0.5}

        best_category = max(scores, key=scores.get)

        return {
            'category': best_category,
            'confidence': scores[best_category] / sum(scores.values()) if sum(scores.values()) > 0 else 0.0
        }

    def _segment_problem(self, text: str) -> List[str]:
        """
        Segment multi-part problems.

        Segments(x) = {s_1, s_2, ..., s_n} where ⋃ s_i = x

        Args:
            text: Problem text

        Returns:
            List of problem segments
        """
        # Look for common multi-part indicators
        patterns = [
            r'\([a-z]\)',  # (a), (b), (c)
            r'\d+\.',      # 1., 2., 3.
            r'Part \d+',   # Part 1, Part 2
        ]

        segments = []
        current_segment = []
        lines = text.split('\n')

        for line in lines:
            is_new_segment = any(re.match(pattern, line.strip()) for pattern in patterns)

            if is_new_segment and current_segment:
                segments.append('\n'.join(current_segment))
                current_segment = [line]
            else:
                current_segment.append(line)

        if current_segment:
            segments.append('\n'.join(current_segment))

        # If no segments found, return entire problem as single segment
        if len(segments) <= 1:
            return [text]

        return segments

    def augment_data(self, data: List[Dict]) -> List[Dict]:
        """
        Augment dataset with variations.

        Args:
            data: Original dataset

        Returns:
            Augmented dataset
        """
        print("Augmenting dataset...")

        augmented = list(data)  # Include original data

        for example in data:
            # Generate augmentation variants
            num_variants = int(self.augmentation_factor)

            for _ in range(num_variants):
                variant = self._create_variant(example)
                if variant:
                    augmented.append(variant)

        print(f"Augmented from {len(data)} to {len(augmented)} examples")

        return augmented

    def _create_variant(self, example: Dict) -> Dict:
        """
        Create augmented variant of an example.

        Args:
            example: Original example

        Returns:
            Augmented variant
        """
        variant = example.copy()

        # Apply numerical variation
        variant['problem_en'] = self._apply_numerical_variation(variant['problem_en'])

        # Update answer accordingly (simplified)
        # In practice, would need to solve the modified problem

        return variant

    def _apply_numerical_variation(self, text: str) -> str:
        """
        Apply numerical variation to problem.

        x_aug = Replace(x, {n_i → n_i * (1 + ε_i)})

        Args:
            text: Original problem text

        Returns:
            Text with varied numbers
        """
        def vary_number(match):
            number = float(match.group(0))

            # Don't vary small integers (likely structural)
            if abs(number) <= 5 and number == int(number):
                return match.group(0)

            # Apply random variation
            epsilon = np.random.normal(0, self.epsilon_variation)
            varied = number * (1 + epsilon)

            # Format appropriately
            if '.' in match.group(0):
                return f"{varied:.2f}"
            else:
                return str(int(round(varied)))

        # Find and replace numbers
        pattern = r'-?\d+\.?\d*'
        varied_text = re.sub(pattern, vary_number, text)

        return varied_text

    def paraphrase_problem(self, text: str) -> str:
        """
        Generate paraphrased version of problem.

        In practice, would use fine-tuned T5 model.
        This is a simplified placeholder.

        Args:
            text: Original problem text

        Returns:
            Paraphrased text
        """
        # Simplified paraphrasing through synonym replacement
        # In production, use fine-tuned T5 or similar

        synonyms = {
            'find': 'determine',
            'calculate': 'compute',
            'solve': 'find the solution to',
            'given': 'provided that',
            'if': 'when',
        }

        paraphrased = text
        for original, replacement in synonyms.items():
            pattern = r'\b' + original + r'\b'
            if np.random.random() < 0.5:  # 50% chance of replacement
                paraphrased = re.sub(pattern, replacement, paraphrased, count=1, flags=re.IGNORECASE)

        return paraphrased

    def normalize_answer(self, answer: str) -> str:
        """
        Normalize answer to canonical representation.

        y_norm = N(y_raw) = Simplify(Parse(y_raw))

        Args:
            answer: Raw answer

        Returns:
            Normalized answer
        """
        # Remove whitespace
        answer = answer.strip()

        # Try symbolic parsing
        try:
            expr = sympify(answer)
            simplified = expr  # Could apply simplify() here
            return str(simplified)
        except:
            pass

        # Try numeric parsing
        try:
            from decimal import Decimal
            decimal_val = Decimal(answer)
            return str(decimal_val)
        except:
            pass

        # Fallback: string normalization
        normalized = answer.lower()
        normalized = normalized.replace(' ', '')

        return normalized
