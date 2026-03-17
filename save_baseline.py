"""
Save baseline performance after training a task from scratch.
Usage: python save_baseline.py --task_idx 0 --exp_name metaworld_cw10_test --performance 100.0
"""

import json
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Save baseline performance')
    parser.add_argument('--task_idx', type=int, required=True, help='Task index')
    parser.add_argument('--exp_name', type=str, required=True, help='Experiment name')
    parser.add_argument('--performance', type=float, required=True, help='Baseline performance')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    parser.add_argument('--logs_dir', type=str, default='logs', help='Logs directory')
    
    args = parser.parse_args()
    
    # Create baseline directory
    baseline_dir = Path(args.logs_dir) / 'CW10' / f"{args.exp_name}_baselines" / f"seed_{args.seed}"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    
    # Save baseline
    baseline_file = baseline_dir / f'task_{args.task_idx}_baseline.json'
    with open(baseline_file, 'w') as f:
        json.dump({
            'task_idx': args.task_idx,
            'performance': args.performance,
            'exp_name': args.exp_name,
            'seed': args.seed,
        }, f, indent=2)
    
    print(f"Baseline saved: Task {args.task_idx} = {args.performance:.3f}")
    print(f"File: {baseline_file}")


if __name__ == '__main__':
    main()
