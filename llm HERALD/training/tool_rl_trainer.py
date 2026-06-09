"""
Tool-Augmented Reinforcement Learning Trainer
Optimizes tool invocation decisions using RL.
"""

import torch
import numpy as np
from typing import Dict, Any, List, Tuple
from collections import deque
import random


class ToolRLTrainer:
    """
    Reinforcement learning trainer for optimizing tool usage.
    Uses Q-learning with experience replay and prioritized sampling.
    """

    def __init__(self, model, config: Dict[str, Any]):
        """
        Initialize RL trainer.

        Args:
            model: Model with tool integration
            config: Training configuration
        """
        self.model = model
        self.config = config

        # Action space: {reason, compute, hybrid}
        self.actions = config['tool_augmentation']['actions']
        self.n_actions = len(self.actions)

        # Q-network
        self.q_network = self._build_q_network()
        self.target_network = self._build_q_network()
        self.target_network.load_state_dict(self.q_network.state_dict())

        # Reward weights
        self.reward_weights = config['tool_augmentation']['reward_weights']

        # RL hyperparameters
        self.gamma = config['tool_augmentation']['gamma_rl']
        self.epsilon = config['tool_augmentation']['epsilon_greedy']
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        # Experience replay buffer
        self.replay_buffer = deque(maxlen=10000)
        self.batch_size = 32

        # Optimizer
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=1e-4)

        # Target network update frequency
        self.target_update_freq = 100
        self.update_counter = 0

    def _build_q_network(self) -> torch.nn.Module:
        """
        Build Q-network for action value estimation.

        π_θ(a|s) = softmax(Q_θ(s, a))

        Returns:
            Q-network module
        """
        hidden_size = self.model.model.config.hidden_size

        return torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(256, self.n_actions)
        ).to(self.model.device)

    def select_action(self, state: torch.Tensor, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state representation
            training: Whether in training mode

        Returns:
            Selected action index
        """
        if training and random.random() < self.epsilon:
            # Random exploration
            return random.randint(0, self.n_actions - 1)
        else:
            # Greedy exploitation
            with torch.no_grad():
                q_values = self.q_network(state)
                return torch.argmax(q_values).item()

    def compute_reward(
        self,
        correct: bool,
        time_taken: float,
        solution_length: int
    ) -> float:
        """
        Compute reward for an action.

        r = w_correct * I[correct] + w_eff * e^(-τt) + w_eleg * brevity

        Args:
            correct: Whether answer is correct
            time_taken: Time taken for solving
            solution_length: Length of solution

        Returns:
            Reward value
        """
        # Correctness reward
        r_correct = 1.0 if correct else 0.0

        # Efficiency reward (exponential decay with time)
        tau = 0.1
        r_efficiency = np.exp(-tau * time_taken)

        # Elegance reward (inversely proportional to length)
        r_elegance = 1.0 / (1.0 + solution_length / 100.0)

        # Weighted combination
        reward = (
            self.reward_weights['correct'] * r_correct +
            self.reward_weights['efficiency'] * r_efficiency +
            self.reward_weights['elegance'] * r_elegance
        )

        return reward

    def store_transition(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        done: bool
    ):
        """
        Store transition in experience replay buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode finished
        """
        self.replay_buffer.append({
            'state': state.cpu(),
            'action': action,
            'reward': reward,
            'next_state': next_state.cpu(),
            'done': done
        })

    def train_step(self):
        """
        Perform one training step using experience replay.

        Q-learning update:
        δ = r + γ max_a' Q_θ'(s', a') - Q_θ(s, a)
        """
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        # Sample batch with prioritized sampling
        batch = self._sample_batch()

        # Extract batch components
        states = torch.stack([t['state'] for t in batch]).to(self.model.device)
        actions = torch.tensor([t['action'] for t in batch], dtype=torch.long).to(self.model.device)
        rewards = torch.tensor([t['reward'] for t in batch], dtype=torch.float).to(self.model.device)
        next_states = torch.stack([t['next_state'] for t in batch]).to(self.model.device)
        dones = torch.tensor([t['done'] for t in batch], dtype=torch.float).to(self.model.device)

        # Compute current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q-values using target network
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)

        # Compute loss
        loss = torch.nn.functional.mse_loss(current_q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        # Update target network periodically
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return loss.item()

    def _sample_batch(self) -> List[Dict]:
        """
        Sample batch from replay buffer with prioritized sampling.

        Returns:
            Batch of transitions
        """
        # Compute TD errors for prioritization
        priorities = []
        for transition in self.replay_buffer:
            state = transition['state'].to(self.model.device)
            action = transition['action']
            reward = transition['reward']
            next_state = transition['next_state'].to(self.model.device)
            done = transition['done']

            with torch.no_grad():
                current_q = self.q_network(state.unsqueeze(0))[0, action]
                next_q = self.target_network(next_state.unsqueeze(0)).max()
                target_q = reward + self.gamma * next_q * (1 - done)
                td_error = abs(current_q - target_q).item()

            priorities.append(td_error + 1e-5)  # Add small constant to avoid zero priority

        # Convert to probabilities
        priorities = np.array(priorities)
        probabilities = priorities / priorities.sum()

        # Sample indices
        indices = np.random.choice(
            len(self.replay_buffer),
            size=min(self.batch_size, len(self.replay_buffer)),
            p=probabilities,
            replace=False
        )

        # Return sampled batch
        return [self.replay_buffer[i] for i in indices]

    def train_on_dataset(
        self,
        dataset: List[Dict],
        num_episodes: int = 1000
    ):
        """
        Train tool usage policy on dataset.

        Args:
            dataset: Training dataset
            num_episodes: Number of training episodes
        """
        print(f"Training tool RL policy for {num_episodes} episodes...")

        episode_rewards = []

        for episode in range(num_episodes):
            # Sample problem
            problem_data = random.choice(dataset)
            problem = problem_data['problem_en']
            true_answer = problem_data['answer']

            # Get initial state representation
            state = self._get_state_representation(problem)

            # Select action
            action_idx = self.select_action(state, training=True)
            action = self.actions[action_idx]

            # Execute action
            import time
            start_time = time.time()

            prediction = self.model.predict(problem, use_tool=action)

            time_taken = time.time() - start_time

            # Compute reward
            correct = self._check_correctness(prediction['answer'], true_answer)
            solution_length = len(prediction['reasoning'])
            reward = self.compute_reward(correct, time_taken, solution_length)

            # Get next state (same problem, but after solution)
            next_state = state  # Simplified

            # Store transition
            self.store_transition(state, action_idx, reward, next_state, done=True)

            # Training step
            loss = self.train_step()

            # Track rewards
            episode_rewards.append(reward)

            # Logging
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(f"Episode {episode + 1}/{num_episodes} - "
                      f"Avg Reward: {avg_reward:.3f}, "
                      f"Epsilon: {self.epsilon:.3f}, "
                      f"Loss: {loss:.4f}")

        print("Tool RL training completed!")

    def _get_state_representation(self, problem: str) -> torch.Tensor:
        """
        Get state representation for problem.

        Args:
            problem: Problem text

        Returns:
            State vector
        """
        # Encode problem using model
        inputs = self.model.tokenizer(
            problem,
            return_tensors='pt',
            truncation=True,
            max_length=512
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.model(
                **inputs,
                output_hidden_states=True
            )

            # Use pooled representation
            state = outputs.hidden_states[-1][:, -1, :].squeeze(0)

        return state

    def _check_correctness(self, pred: str, true: str) -> bool:
        """Check if prediction is correct."""
        from sympy import sympify, simplify

        try:
            pred_expr = sympify(pred)
            true_expr = sympify(true)
            diff = simplify(pred_expr - true_expr)
            return abs(float(diff)) < 1e-6
        except:
            return str(pred).strip() == str(true).strip()

    def save_policy(self, path: str):
        """Save trained policy."""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, path)

    def load_policy(self, path: str):
        """Load trained policy."""
        checkpoint = torch.load(path)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
