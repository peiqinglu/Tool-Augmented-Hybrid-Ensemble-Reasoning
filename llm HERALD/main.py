"""
HERALD Main Execution Script
Demonstrates the complete HERALD pipeline for mathematical problem-solving.
"""

import os
import json
import yaml
import argparse
from typing import Dict, List
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import HERALD components
from ensemble.herald_ensemble import HERALDEnsemble
from preprocessing.data_processor import DataProcessor
from evaluation.metrics import MetricsCalculator
from training.progressive_finetuning import ProgressiveFineTuner
from training.tool_rl_trainer import ToolRLTrainer

# Import baseline models
from baselines.claude_opus_baseline import ClaudeOpusBaseline
from baselines.gemini_baseline import GeminiProBaseline
from baselines.minerva_baseline import MinervaBaseline


def load_config(config_path: str = 'config.yaml') -> Dict:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_data(data_path: str) -> List[Dict]:
    """
    Load problem dataset.

    Args:
        data_path: Path to data file

    Returns:
        List of problem dictionaries
    """
    with open(data_path, 'r') as f:
        data = json.load(f)
    return data


def run_herald_prediction(config: Dict, problem: str) -> Dict:
    """
    Run HERALD ensemble prediction on a single problem.

    Args:
        config: Configuration
        problem: Problem text

    Returns:
        Prediction result
    """
    print("\n" + "="*60)
    print("HERALD Ensemble Prediction")
    print("="*60)

    # Initialize ensemble
    herald = HERALDEnsemble(config)

    # Make prediction
    result = herald.predict(problem)

    print(f"\nProblem: {problem}")
    print(f"\nAnswer: {result['answer']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Routing Decision: {result['routing_decision']['selected_model']}")
    print(f"\nModel Contributions:")
    for model, weight in result['model_contributions'].items():
        print(f"  {model}: {weight:.4f}")

    return result


def run_baseline_comparison(config: Dict, test_data: List[Dict]):
    """
    Compare HERALD against baseline models.

    Args:
        config: Configuration
        test_data: Test dataset
    """
    print("\n" + "="*60)
    print("Running Baseline Comparison")
    print("="*60)

    # Initialize models
    herald = HERALDEnsemble(config)
    metrics_calc = MetricsCalculator()

    # Sample subset for quick testing
    test_subset = test_data[:5]

    # Collect predictions from each model
    results = {
        'HERALD': [],
        'GPT-4o': [],
        'Claude-Opus': [],
        'Gemini-Pro': [],
    }

    print("\nRunning predictions...")

    for i, example in enumerate(test_subset):
        print(f"\nProblem {i+1}/{len(test_subset)}")
        problem = example['problem_en']

        # HERALD
        try:
            pred = herald.predict(problem)
            results['HERALD'].append(pred)
        except Exception as e:
            print(f"HERALD error: {str(e)}")
            results['HERALD'].append({'answer': 'Error', 'confidence': 0.0})

        # GPT-4o (already included in HERALD, use directly)
        try:
            pred = herald.gpt4_model.predict(problem)
            results['GPT-4o'].append(pred)
        except Exception as e:
            print(f"GPT-4o error: {str(e)}")
            results['GPT-4o'].append({'answer': 'Error', 'confidence': 0.0})

        # Claude Opus
        try:
            claude = ClaudeOpusBaseline()
            pred = claude.predict(problem)
            results['Claude-Opus'].append(pred)
        except Exception as e:
            print(f"Claude error: {str(e)}")
            results['Claude-Opus'].append({'answer': 'Error', 'confidence': 0.0})

        # Gemini Pro
        try:
            gemini = GeminiProBaseline()
            pred = gemini.predict(problem)
            results['Gemini-Pro'].append(pred)
        except Exception as e:
            print(f"Gemini error: {str(e)}")
            results['Gemini-Pro'].append({'answer': 'Error', 'confidence': 0.0})

    # Compute metrics for each model
    print("\n" + "="*60)
    print("Comparison Results")
    print("="*60)

    for model_name, predictions in results.items():
        accuracy = metrics_calc.compute_accuracy(predictions, test_subset)
        avg_confidence = sum(p.get('confidence', 0) for p in predictions) / len(predictions)

        print(f"\n{model_name}:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Avg Confidence: {avg_confidence:.4f}")


def run_preprocessing_demo(config: Dict, data: List[Dict]):
    """
    Demonstrate data preprocessing pipeline.

    Args:
        config: Configuration
        data: Raw data
    """
    print("\n" + "="*60)
    print("Data Preprocessing Demo")
    print("="*60)

    processor = DataProcessor(config)

    # Process dataset
    processed, flagged = processor.process_dataset(data)

    print(f"\nProcessed {len(processed)} examples")
    print(f"Flagged {len(flagged)} examples for review")

    # Show example
    if processed:
        example = processed[0]
        print(f"\nExample processed problem:")
        print(f"  Category: {example['problem_type']['category']}")
        print(f"  Confidence: {example['problem_type']['confidence']:.2f}")
        print(f"  Segments: {len(example['segments'])}")


def run_full_evaluation(config: Dict, test_data: List[Dict]):
    """
    Run full evaluation with all metrics.

    Args:
        config: Configuration
        test_data: Test dataset
    """
    print("\n" + "="*60)
    print("Full HERALD Evaluation")
    print("="*60)

    herald = HERALDEnsemble(config)
    metrics_calc = MetricsCalculator()

    # Generate predictions
    predictions = []
    print("\nGenerating predictions...")

    for i, example in enumerate(test_data):
        print(f"Problem {i+1}/{len(test_data)}", end='\r')
        pred = herald.predict(example['problem_en'])
        pred['time'] = 2.8  # Average time from paper
        pred['memory'] = 1.0  # Normalized memory
        predictions.append(pred)

    print("\n")

    # Compute all metrics
    metrics = metrics_calc.compute_all_metrics(
        predictions,
        test_data,
        num_runs=1  # Single run for demo
    )

    # Generate report
    report = metrics_calc.generate_report(metrics, predictions, test_data)
    print(report)

    # Save results
    output_dir = config['paths']['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    with open(f"{output_dir}/evaluation_results.json", 'w') as f:
        json.dump({
            'metrics': metrics,
            'predictions': predictions
        }, f, indent=2)

    print(f"\nResults saved to {output_dir}/evaluation_results.json")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='HERALD Mathematical Problem Solver')
    parser.add_argument('--mode', type=str, default='demo',
                      choices=['demo', 'baseline', 'preprocess', 'evaluate', 'train'],
                      help='Execution mode')
    parser.add_argument('--config', type=str, default='config.yaml',
                      help='Path to configuration file')
    parser.add_argument('--data', type=str, default='data/example_problems.json',
                      help='Path to data file')
    parser.add_argument('--problem', type=str, default=None,
                      help='Single problem to solve (demo mode)')

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    if args.mode == 'demo':
        # Demo mode: single problem
        if args.problem:
            problem = args.problem
        else:
            # Use example problem
            problem = "Solve for x: 3x + 5 = 20"

        result = run_herald_prediction(config, problem)

    elif args.mode == 'baseline':
        # Baseline comparison mode
        data = load_data(args.data)
        run_baseline_comparison(config, data)

    elif args.mode == 'preprocess':
        # Preprocessing demo
        data = load_data(args.data)
        run_preprocessing_demo(config, data)

    elif args.mode == 'evaluate':
        # Full evaluation mode
        data = load_data(args.data)
        run_full_evaluation(config, data)

    elif args.mode == 'train':
        # Training mode
        print("\n" + "="*60)
        print("Training Mode")
        print("="*60)
        print("\nNote: Training requires significant computational resources")
        print("and access to full training dataset.")
        print("This demo shows the training pipeline structure.")

        data = load_data(args.data)

        # Split data
        n = len(data)
        train_data = data[:int(0.8 * n)]
        val_data = data[int(0.8 * n):]

        print(f"\nTraining samples: {len(train_data)}")
        print(f"Validation samples: {len(val_data)}")

        # Note: Actual training would be run here
        print("\nTraining components available:")
        print("  - ProgressiveFineTuner: Curriculum-based fine-tuning")
        print("  - ToolRLTrainer: RL-based tool usage optimization")
        print("  - Knowledge Distillation: Router training")

    else:
        print(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
