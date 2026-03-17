"""
Continual Learning Metrics Calculation for DRAGO
Supports sequential task training with checkpoint loading
"""

import numpy as np
import json
from pathlib import Path
from copy import deepcopy


class ContinualMetrics:
    """
    Track and compute continual learning metrics.
    Supports sequential training where each task is started separately with a checkpoint.
    
    For FWT calculation, baselines can be:
    1. Set manually from external baseline training
    2. Loaded from a baseline file
    3. Approximated (not recommended)
    """
    
    def __init__(self, num_tasks, task_names, save_dir=None, baseline_dir=None):
        self.num_tasks = num_tasks
        self.task_names = task_names
        self.save_dir = Path(save_dir) if save_dir else None
        self.baseline_dir = Path(baseline_dir) if baseline_dir else None
        
        # Performance matrix: perf_matrix[i][j] = performance on task j after training task i
        self.perf_matrix = np.zeros((num_tasks, num_tasks))
        self.perf_matrix.fill(np.nan)
        
        # Baseline performance: training each task from scratch (single-task learning)
        # This is needed for FWT calculation
        self.baseline_perf = np.zeros(num_tasks)
        self.baseline_perf.fill(np.nan)
        
        # Track which tasks have been trained
        self.trained_tasks = set()
        
    def load_baselines_from_dir(self, baseline_dir=None):
        """
        Load baseline performances from a directory.
        Baselines should be stored as JSON files: task_{idx}_baseline.json
        Each file should contain: {"performance": value}
        """
        if baseline_dir:
            self.baseline_dir = Path(baseline_dir)
            
        if not self.baseline_dir or not self.baseline_dir.exists():
            print(f"Warning: Baseline directory not found: {self.baseline_dir}")
            return False
            
        loaded = 0
        for task_idx in range(self.num_tasks):
            baseline_file = self.baseline_dir / f'task_{task_idx}_baseline.json'
            if baseline_file.exists():
                with open(baseline_file, 'r') as f:
                    data = json.load(f)
                    self.baseline_perf[task_idx] = data.get('performance', np.nan)
                    loaded += 1
                    
        print(f"Loaded {loaded}/{self.num_tasks} baselines from {self.baseline_dir}")
        return loaded > 0
        
    def save_state(self, save_path=None):
        """Save the entire state to disk for loading in subsequent runs."""
        if save_path is None and self.save_dir:
            save_path = self.save_dir / 'continual_metrics_state.json'
        elif save_path is None:
            save_path = 'continual_metrics_state.json'
            
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert task_names to regular list (handle OmegaConf ListConfig)
        task_names = list(self.task_names) if hasattr(self.task_names, '__iter__') else self.task_names
        
        state = {
            'num_tasks': self.num_tasks,
            'task_names': task_names,
            'perf_matrix': self.perf_matrix.tolist(),
            'baseline_perf': self.baseline_perf.tolist(),
            'trained_tasks': list(self.trained_tasks),
        }
        
        with open(save_path, 'w') as f:
            json.dump(state, f, indent=2)
        
        return save_path
        
    @classmethod
    def load_state(cls, load_path):
        """Load state from disk."""
        with open(load_path, 'r') as f:
            state = json.load(f)
        
        metrics = cls(
            num_tasks=state['num_tasks'],
            task_names=state['task_names'],
        )
        metrics.perf_matrix = np.array(state['perf_matrix'])
        metrics.baseline_perf = np.array(state['baseline_perf'])
        metrics.trained_tasks = set(state['trained_tasks'])
        
        return metrics
        
    def update_performance(self, task_idx, performances):
        """
        Update performance matrix after training task_idx.
        
        Args:
            task_idx: Current task index
            performances: Dict or list of performances {task_j: perf} or [perf_task_0, perf_task_1, ...]
        """
        if isinstance(performances, dict):
            for j, perf in performances.items():
                if perf is not None and not np.isnan(perf):
                    self.perf_matrix[task_idx][j] = perf
        else:
            for j, perf in enumerate(performances):
                if perf is not None and not np.isnan(perf):
                    self.perf_matrix[task_idx][j] = perf
        
        self.trained_tasks.add(task_idx)
        
    def set_baseline(self, task_idx, performance):
        """
        Set baseline performance for a task (training from scratch).
        This should be called when training a task for the first time without pre-training.
        """
        self.baseline_perf[task_idx] = performance
        
    def get_baseline(self, task_idx):
        """Get baseline performance for a task."""
        return self.baseline_perf[task_idx]
        
    def has_baseline(self, task_idx):
        """Check if baseline exists for a task."""
        return not np.isnan(self.baseline_perf[task_idx])
        
    def compute_forgetting(self, task_idx, current_task_idx=None):
        """
        Compute forgetting for a specific task.
        
        Forgetting = Performance right after training the task - Current performance
        
        Args:
            task_idx: The task to compute forgetting for
            current_task_idx: The current task index (default: last trained task)
        """
        if current_task_idx is None:
            current_task_idx = max(self.trained_tasks) if self.trained_tasks else task_idx
            
        # Performance right after training the task (diagonal element)
        right_after = self.perf_matrix[task_idx][task_idx]
        
        # Current performance (after training current_task_idx)
        current_perf = self.perf_matrix[current_task_idx][task_idx]
        
        if np.isnan(right_after) or np.isnan(current_perf):
            return 0.0
            
        forgetting = right_after - current_perf
        return max(0.0, forgetting)  # Forgetting is non-negative
        
    def compute_average_forgetting(self, up_to_task=None):
        """
        Compute average forgetting over all tasks trained so far.
        
        Args:
            up_to_task: Compute up to this task index (inclusive)
        """
        if up_to_task is None:
            up_to_task = max(self.trained_tasks) if self.trained_tasks else 0
            
        forgettings = []
        for j in range(up_to_task):
            # Only compute forgetting for tasks that were trained before up_to_task
            if j in self.trained_tasks and j < up_to_task:
                f = self.compute_forgetting(j, up_to_task)
                forgettings.append(f)
            
        return np.mean(forgettings) if forgettings else 0.0
        
    def compute_forward_transfer(self, task_idx):
        """
        Compute Forward Transfer for a task.
        
        FWT = (Performance at the beginning of training task_idx with pre-training) 
              - (Baseline performance training from scratch)
              
        Note: In our implementation, we approximate "performance at the beginning" 
        as the performance after training the task with pre-training, because we 
        don't evaluate before training. This gives a conservative estimate of FWT.
        
        A more accurate FWT would require evaluating the task before any training 
        with the pre-trained model.
        """
        if task_idx == 0:
            return 0.0  # No forward transfer for first task
            
        if not self.has_baseline(task_idx):
            return 0.0  # No baseline available
            
        # Performance with pre-training (current performance)
        perf_with_pretrain = self.perf_matrix[task_idx][task_idx]
        
        # Baseline (from scratch)
        baseline = self.baseline_perf[task_idx]
        
        if np.isnan(perf_with_pretrain) or np.isnan(baseline):
            return 0.0
            
        fwt = perf_with_pretrain - baseline
        return fwt
        
    def compute_average_forward_transfer(self, up_to_task=None):
        """Compute average FWT over all tasks."""
        if up_to_task is None:
            up_to_task = max(self.trained_tasks) if self.trained_tasks else 0
            
        fwts = []
        for j in range(1, up_to_task + 1):
            if j in self.trained_tasks:
                fwt = self.compute_forward_transfer(j)
                fwts.append(fwt)
            
        return np.mean(fwts) if fwts else 0.0
        
    def compute_average_success(self, up_to_task=None):
        """
        Compute average success rate over all learned tasks.
        
        Args:
            up_to_task: Compute up to this task index (inclusive)
        """
        if up_to_task is None:
            up_to_task = max(self.trained_tasks) if self.trained_tasks else 0
            
        # Get final performance on each task
        final_perfs = []
        for j in range(up_to_task + 1):
            if j in self.trained_tasks:
                perf = self.perf_matrix[up_to_task][j]
                if not np.isnan(perf):
                    final_perfs.append(perf)
                
        return np.mean(final_perfs) if final_perfs else 0.0
        
    def get_metrics_dict(self, current_task_idx):
        """Get all metrics as a dictionary for logging."""
        metrics = {
            'continual/average_success': self.compute_average_success(current_task_idx),
            'continual/average_forgetting': self.compute_average_forgetting(current_task_idx),
            'continual/average_forward_transfer': self.compute_average_forward_transfer(current_task_idx),
        }
        
        # Per-task metrics
        for j in range(current_task_idx + 1):
            if j in self.trained_tasks:
                metrics[f'continual/task_{j}_final_perf'] = self.perf_matrix[current_task_idx][j]
                metrics[f'continual/task_{j}_name'] = self.task_names[j]
                
                if j < current_task_idx and j in self.trained_tasks:
                    metrics[f'continual/task_{j}_forgetting'] = self.compute_forgetting(j, current_task_idx)
                    
                if j > 0 and self.has_baseline(j):
                    metrics[f'continual/task_{j}_fwt'] = self.compute_forward_transfer(j)
                    
        return metrics
        
    def print_summary(self, current_task_idx):
        """Print summary of metrics."""
        print("\n" + "="*70)
        print("Continual Learning Metrics Summary")
        print("="*70)
        
        avg_success = self.compute_average_success(current_task_idx)
        avg_forgetting = self.compute_average_forgetting(current_task_idx)
        avg_fwt = self.compute_average_forward_transfer(current_task_idx)
        
        print(f"Average Success:     {avg_success:7.3f}")
        print(f"Average Forgetting:  {avg_forgetting:7.3f}")
        print(f"Average FWT:         {avg_fwt:7.3f}")
        print("-"*70)
        
        print(f"\nPer-Task Performance (up to task {current_task_idx}):")
        print(f"{'Task':<5} {'Name':<25} {'Perf':>8} {'Forgetting':>12} {'FWT':>10}")
        print("-"*70)
        
        for j in range(current_task_idx + 1):
            if j not in self.trained_tasks:
                continue
                
            perf = self.perf_matrix[current_task_idx][j]
            name = self.task_names[j][:25]
            
            forget_str = "-"
            if j < current_task_idx:
                forget = self.compute_forgetting(j, current_task_idx)
                forget_str = f"{forget:8.3f}"
                
            fwt_str = "-"
            if j > 0 and self.has_baseline(j):
                fwt = self.compute_forward_transfer(j)
                fwt_str = f"{fwt:8.3f}"
                
            print(f"{j:<5} {name:<25} {perf:8.3f} {forget_str:>12} {fwt_str:>10}")
            
        print("="*70 + "\n")
