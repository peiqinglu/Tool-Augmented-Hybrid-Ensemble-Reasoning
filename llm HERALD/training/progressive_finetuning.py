"""
Progressive Curriculum Fine-tuning
Implements curriculum-based training with consistency and retention losses.
"""

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AdamW, get_linear_schedule_with_warmup
from typing import Dict, Any, List, Optional
import numpy as np
from tqdm import tqdm


class ProgressiveFineTuner:
    """
    Progressive fine-tuning with curriculum learning.
    Prevents catastrophic forgetting through elastic weight consolidation.
    """

    def __init__(self, model, config: Dict[str, Any]):
        """
        Initialize progressive fine-tuner.

        Args:
            model: Model to fine-tune
            config: Training configuration
        """
        self.model = model
        self.config = config

        # Training parameters
        self.learning_rate = config['training']['learning_rate']
        self.batch_size = config['training']['batch_size']
        self.num_epochs = config['training']['num_epochs']
        self.gradient_accumulation_steps = config['training']['gradient_accumulation_steps']
        self.max_grad_norm = config['training']['max_grad_norm']

        # Curriculum stages
        self.curriculum_stages = config['training']['curriculum_stages']

        # Fisher information for EWC
        self.fisher_information = {}
        self.original_params = {}

        # Epsilon for consistency checking
        self.epsilon = config['fine_tuning']['epsilon']
        self.alpha_bilingual = config['fine_tuning']['alpha_bilingual']

    def train(
        self,
        train_data: List[Dict],
        validation_data: List[Dict],
        device: str = 'cuda'
    ):
        """
        Execute progressive curriculum fine-tuning.

        L_total^(t) = L_task^(t) + λ₁(t) L_consistency + λ₂(t) L_retention

        Args:
            train_data: Training examples
            validation_data: Validation examples
            device: Device for training
        """
        self.model.to(device)

        # Store original parameters for retention loss
        self._store_original_parameters()

        # Compute Fisher information on pre-training data
        print("Computing Fisher information for EWC...")
        self._compute_fisher_information(train_data[:self.config['fine_tuning']['fisher_samples']], device)

        # Progressive training through curriculum stages
        for stage_idx, stage in enumerate(self.curriculum_stages):
            print(f"\n{'='*60}")
            print(f"Stage {stage_idx + 1}/{len(self.curriculum_stages)}: {stage['name']}")
            print(f"{'='*60}")

            # Filter data by difficulty for this stage
            stage_data = self._filter_data_by_stage(train_data, stage_idx)

            # Train on this curriculum stage
            self._train_stage(
                stage_data,
                validation_data,
                stage,
                device
            )

        print("\nProgressive fine-tuning completed!")

    def _store_original_parameters(self):
        """Store original model parameters for retention loss."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.original_params[name] = param.data.clone()

    def _compute_fisher_information(self, sample_data: List[Dict], device: str):
        """
        Compute Fisher information matrix (diagonal approximation).

        F_j ≈ (1/N) Σ (∂log p(y|x; θ) / ∂θ_j)²

        Args:
            sample_data: Sample of training data
            device: Computing device
        """
        self.model.eval()

        # Initialize Fisher information
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.fisher_information[name] = torch.zeros_like(param.data)

        # Accumulate gradients squared
        for example in tqdm(sample_data, desc="Computing Fisher"):
            # Forward pass
            self.model.zero_grad()

            # Compute loss
            loss = self._compute_example_loss(example, device)

            # Backward pass
            loss.backward()

            # Accumulate squared gradients
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    self.fisher_information[name] += param.grad.data ** 2

        # Average over samples
        n_samples = len(sample_data)
        for name in self.fisher_information:
            self.fisher_information[name] /= n_samples

        self.model.train()

    def _filter_data_by_stage(self, data: List[Dict], stage_idx: int) -> List[Dict]:
        """
        Filter data appropriate for current curriculum stage.

        Args:
            data: Full training data
            stage_idx: Current stage index

        Returns:
            Filtered data for this stage
        """
        # Simplified: divide data into thirds by difficulty
        n = len(data)
        if stage_idx == 0:  # Format adaptation
            # Use easier problems
            return data[:n//3]
        elif stage_idx == 1:  # Intermediate
            return data[n//3:2*n//3]
        else:  # Advanced
            return data[2*n//3:]

    def _train_stage(
        self,
        train_data: List[Dict],
        val_data: List[Dict],
        stage_config: Dict,
        device: str
    ):
        """
        Train model on a single curriculum stage.

        Args:
            train_data: Training data for this stage
            val_data: Validation data
            stage_config: Stage configuration
            device: Training device
        """
        # Create data loader
        dataset = MathDataset(train_data)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        # Initialize optimizer and scheduler
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.learning_rate
        )

        total_steps = len(dataloader) * stage_config['epochs']
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config['training']['warmup_steps'],
            num_training_steps=total_steps
        )

        # Loss weights for this stage
        lambda_consistency = stage_config['lambda_consistency']
        lambda_retention = stage_config['lambda_retention']

        # Training loop
        self.model.train()

        for epoch in range(stage_config['epochs']):
            epoch_loss = 0.0
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")

            for step, batch in enumerate(progress_bar):
                # Compute combined loss
                loss = self._compute_batch_loss(
                    batch,
                    lambda_consistency,
                    lambda_retention,
                    device
                )

                # Gradient accumulation
                loss = loss / self.gradient_accumulation_steps
                loss.backward()

                epoch_loss += loss.item()

                if (step + 1) % self.gradient_accumulation_steps == 0:
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.max_grad_norm
                    )

                    # Optimizer step
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                # Update progress bar
                progress_bar.set_postfix({'loss': epoch_loss / (step + 1)})

            # Validation
            val_acc = self._validate(val_data, device)
            print(f"Epoch {epoch + 1} - Val Accuracy: {val_acc:.4f}")

    def _compute_batch_loss(
        self,
        batch: Dict,
        lambda_consistency: float,
        lambda_retention: float,
        device: str
    ) -> torch.Tensor:
        """
        Compute combined loss for a batch.

        L_total = L_task + λ₁ L_consistency + λ₂ L_retention

        Args:
            batch: Training batch
            lambda_consistency: Weight for consistency loss
            lambda_retention: Weight for retention loss
            device: Device

        Returns:
            Combined loss
        """
        # Task loss
        task_loss = self._compute_task_loss(batch, device)

        # Consistency loss
        consistency_loss = self._compute_consistency_loss(batch, device)

        # Retention loss (EWC)
        retention_loss = self._compute_retention_loss()

        # Combined loss
        total_loss = (
            task_loss +
            lambda_consistency * consistency_loss +
            lambda_retention * retention_loss
        )

        return total_loss

    def _compute_task_loss(self, batch: Dict, device: str) -> torch.Tensor:
        """
        Compute task-specific loss.

        For bilingual training:
        L_bilingual = α L(x_en, y) + (1-α) L(x_ru, y)

        Args:
            batch: Training batch
            device: Device

        Returns:
            Task loss
        """
        # English version loss
        if 'problem_en' in batch:
            inputs_en = self.model.tokenizer(
                batch['problem_en'],
                return_tensors='pt',
                padding=True,
                truncation=True
            ).to(device)

            outputs_en = self.model(**inputs_en, labels=inputs_en['input_ids'])
            loss_en = outputs_en.loss
        else:
            loss_en = 0.0

        # Russian version loss
        if 'problem_ru' in batch:
            inputs_ru = self.model.tokenizer(
                batch['problem_ru'],
                return_tensors='pt',
                padding=True,
                truncation=True
            ).to(device)

            outputs_ru = self.model(**inputs_ru, labels=inputs_ru['input_ids'])
            loss_ru = outputs_ru.loss
        else:
            loss_ru = 0.0

        # Combine with bilingual weight
        loss = self.alpha_bilingual * loss_en + (1 - self.alpha_bilingual) * loss_ru

        return loss

    def _compute_consistency_loss(self, batch: Dict, device: str) -> torch.Tensor:
        """
        Compute mathematical consistency loss.

        L_consistency = Σ max(0, |Eval(y_i) - y_true| - ε)

        Args:
            batch: Training batch
            device: Device

        Returns:
            Consistency loss
        """
        consistency_loss = 0.0

        # Generate predictions
        predictions = []
        for problem in batch['problem_en']:
            pred = self.model.predict(problem)
            predictions.append(pred['answer'])

        # Evaluate consistency
        from sympy import sympify, N

        for pred, true_ans in zip(predictions, batch['answer']):
            try:
                pred_val = float(N(sympify(pred)))
                true_val = float(N(sympify(true_ans)))

                error = abs(pred_val - true_val)
                consistency_loss += max(0.0, error - self.epsilon)
            except:
                # If evaluation fails, penalize
                consistency_loss += 1.0

        return torch.tensor(consistency_loss / len(batch['answer']), device=device)

    def _compute_retention_loss(self) -> torch.Tensor:
        """
        Compute retention loss using Elastic Weight Consolidation.

        L_retention = Σ_j (F_j / 2) (θ_j - θ_j*)²

        Returns:
            Retention loss
        """
        loss = 0.0

        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.fisher_information:
                fisher = self.fisher_information[name]
                original = self.original_params[name]

                # EWC penalty
                loss += (fisher * (param - original) ** 2).sum()

        return loss / 2.0

    def _compute_example_loss(self, example: Dict, device: str) -> torch.Tensor:
        """Compute loss for a single example."""
        inputs = self.model.tokenizer(
            example['problem_en'],
            return_tensors='pt'
        ).to(device)

        outputs = self.model(**inputs, labels=inputs['input_ids'])
        return outputs.loss

    def _validate(self, val_data: List[Dict], device: str) -> float:
        """
        Validate model on validation set.

        Args:
            val_data: Validation data
            device: Device

        Returns:
            Validation accuracy
        """
        self.model.eval()
        correct = 0
        total = len(val_data)

        with torch.no_grad():
            for example in val_data:
                pred = self.model.predict(example['problem_en'])
                if self._check_answer_match(pred['answer'], example['answer']):
                    correct += 1

        self.model.train()
        return correct / total if total > 0 else 0.0

    def _check_answer_match(self, pred: str, true: str, epsilon: float = 1e-6) -> bool:
        """Check if predicted answer matches true answer."""
        from sympy import sympify, simplify

        try:
            pred_expr = sympify(pred)
            true_expr = sympify(true)
            diff = simplify(pred_expr - true_expr)
            return abs(float(diff)) < epsilon
        except:
            return str(pred).strip() == str(true).strip()


class MathDataset(Dataset):
    """Dataset wrapper for mathematical problems."""

    def __init__(self, data: List[Dict]):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
