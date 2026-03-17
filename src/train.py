from copy import deepcopy
import warnings
warnings.filterwarnings('ignore')
import os
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
os.environ['MUJOCO_GL'] = 'egl'
import torch
import numpy as np
import gym
gym.logger.set_level(40)
import time
import random
from pathlib import Path
from cfg import parse_cfg
from src.env import make_env
from src.algorithm.drago import DRAGO
from algorithm.helper import Episode, ReplayBuffer, PseudoCounts, ContPseudoCounts
from src.continual_metrics import ContinualMetrics
import logger
import torch
import time

torch.backends.cudnn.benchmark = True
__CONFIG__, __LOGS__ = 'cfgs', 'logs'


def set_seed(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


def evaluate(cfg, buffer, env, agent, pre_rollout_agent, pseudo_counts, step, env_step, video):
	"""Evaluate a trained agent and optionally save a video."""
	episode_rewards = []
	for i in range(cfg.num_episodes):
		if video: video.init(env, enabled=(i==0))
		obs, _, _, ep_reward, t = env.reset(), False, False, 0, 0
		if pre_rollout_agent is not None:
			for pre_t in range(cfg.pre_rollout_steps):
				action = pre_rollout_agent.learner.plan(buffer, pseudo_counts, obs, eval_mode=True, step=step, t0=pre_t==0, key='learner')
				obs, _, _, _, _ = env.step(action.cpu().numpy())
				if video: video.record(env)
		while t < cfg.episode_length:
			action = agent.learner.plan(buffer, pseudo_counts, obs, eval_mode=True, step=step, t0=t==0, key='learner')
			next_obs, reward, _, _, info = env.step(action.cpu().numpy())
			obs = next_obs
			ep_reward += reward
			if video: video.record(env)
			t += 1
		assert t == cfg.episode_length
		episode_rewards.append(ep_reward)
		if video: video.save(env_step)
	total_reward = np.nanmean(episode_rewards)
	return total_reward


def evaluate_all_tasks(cfg, agent, task_idx, logger_instance):
	"""
	Evaluate agent on all tasks up to task_idx.
	Returns list of performances [perf_task_0, perf_task_1, ...]
	"""
	performances = []
	for eval_task_idx in range(task_idx + 1):
		# Create environment for this task
		eval_cfg = deepcopy(cfg)
		eval_cfg.task = cfg.tasks[eval_task_idx]
		eval_cfg.task_idx = eval_task_idx
		eval_cfg.horizon = cfg.horizons[eval_task_idx]
		if cfg.env == 'metaworld':
			eval_cfg.coffee_tasks = cfg.coffee_tasks_list[eval_task_idx]
		
		eval_env = make_env(eval_cfg)
		eval_buffer = ReplayBuffer(eval_cfg)
		eval_pseudo_counts = PseudoCounts(eval_cfg) if cfg.env=='minigrid' else ContPseudoCounts(eval_cfg.latent_dim)
		
		# Evaluate
		reward = evaluate(eval_cfg, eval_buffer, eval_env, agent, None, eval_pseudo_counts, 
						 0, 0, logger_instance.video if logger_instance else None)
		performances.append(reward)
		
	return performances


def train(cfg):
	"""Training script for DRAGO. Requires a CUDA-enabled device."""
	assert torch.cuda.is_available()
	set_seed(cfg.seed)
	fp = cfg.ckpt
	start_idx = cfg.task_idx
	pre_rollout_agent = None
	cfg.time_limit = cfg.episode_length * cfg.action_repeat
	
	# Initialize continual learning metrics
	num_tasks = len(cfg.tasks)
	metrics_save_dir = Path().cwd() / __LOGS__ / cfg.task / cfg.exp_name / f"seed_{cfg.seed}"
	metrics_save_dir.mkdir(parents=True, exist_ok=True)
	metrics_state_path = metrics_save_dir / 'continual_metrics_state.json'
	
	# Baseline directory (for FWT calculation)
	baseline_dir = Path().cwd() / __LOGS__ / cfg.task / f"{cfg.exp_name}_baselines" / f"seed_{cfg.seed}"
	
	# Try to load previous metrics state if exists (for sequential task training)
	if metrics_state_path.exists():
		print(f"Loading previous metrics state from: {metrics_state_path}")
		metrics_tracker = ContinualMetrics.load_state(metrics_state_path)
		metrics_tracker.save_dir = metrics_save_dir
		metrics_tracker.baseline_dir = baseline_dir
	else:
		print("Initializing new metrics tracker")
		metrics_tracker = ContinualMetrics(num_tasks, cfg.tasks, save_dir=metrics_save_dir, baseline_dir=baseline_dir)
	
	# Try to load baselines from external files
	metrics_tracker.load_baselines_from_dir()
	
	for task_idx in range(start_idx, len(cfg.tasks)):
		work_dir = Path().cwd() / __LOGS__ / cfg.task / cfg.exp_name\
			/ f"task_idx_{task_idx}" / f"seed_{cfg.seed}"
		if cfg.env == 'metaworld':
			cfg.coffee_tasks = cfg.coffee_tasks_list[task_idx]
		cfg.task_idx = task_idx
		cfg.horizon = cfg.horizons[task_idx]
		cfg.task = cfg.tasks[task_idx]
		cfg.ckpt = fp
		rollout_steps = cfg.episode_length

		# If use reviewer, double the logged rollout steps
		if cfg.ckpt is not None and cfg.use_reviewer:
			rollout_steps = cfg.episode_length * 2

		env, learner_buffer, reviewer_buffer = make_env(cfg), ReplayBuffer(cfg), ReplayBuffer(cfg)
		
		cfg.obs_dim = cfg.obs_shape[0]
		if not cfg.use_encoder:
			cfg.latent_dim = cfg.obs_shape[0]

		if cfg.pre_rollout_ckpt is not None:
			pre_rollout_cfg = deepcopy(cfg)
			pre_rollout_cfg.ckpt = cfg.pre_rollout_ckpt
			pre_rollout_cfg.load_policy = True
			pre_rollout_agent = DRAGO(pre_rollout_cfg)
			
		agent = DRAGO(cfg)
		pseudo_counts = PseudoCounts(cfg) if cfg.env=='minigrid' else\
			  ContPseudoCounts(cfg.latent_dim)
		
		# Run training
		L = logger.Logger(work_dir, cfg)

		episode_idx, start_time = 0, time.time()
		for step in range(0, cfg.train_steps+rollout_steps, rollout_steps):
			# Collect trajectory
			obs = env.reset()
			# Pre-rollout in finetuning
			if cfg.pre_rollout_ckpt is not None:
				for t in range(cfg.pre_rollout_steps):
					action = pre_rollout_agent.learner.plan(learner_buffer, pseudo_counts,\
								 obs, eval_mode=True, step=step, t0=t==0, key='learner')
					obs, _, _, _, _ = env.step(action.cpu().numpy())

			# learner rollout:
			episode = Episode(cfg, obs)
			while len(episode) < cfg.episode_length:
				action = agent.learner.plan(learner_buffer, pseudo_counts,\
							  obs, step=step, t0=episode.first, key='learner')
				obs, reward, terminated, truncated, info = env.step(action.cpu().numpy())
				episode += (obs, action, reward, terminated, truncated)
			assert len(episode) == cfg.episode_length
			learner_buffer += episode
			
			# reviewer rollout
			if cfg.ckpt is not None and cfg.use_reviewer:
				reviewer_episode_reward = 0
				episode_old_reward = 0
				episode_cost = 0
				obs = env.reset()
				review_episode = Episode(cfg, obs)
				encoded_obs = agent.reviewer.model._encoder(torch.tensor([obs],\
				 dtype=torch.float32).to(cfg.device))
				pseudo_counts.update(encoded_obs)
				
				while len(review_episode) < cfg.episode_length:
					action = agent.reviewer.plan(reviewer_buffer, pseudo_counts,\
								  obs, step=step, t0=review_episode.first, key='reviewer')
					next_obs, _, terminated, truncated, _ = env.step(action.cpu().numpy())

					# recompute reviewer reward
					reward, old_wm_reward, cost = agent.reviewer_reward(
						torch.tensor([obs], dtype=torch.float32).to(cfg.device),  
						torch.tensor([next_obs], dtype=torch.float32).to(cfg.device),
						action.unsqueeze(0).to(cfg.device))
					obs = next_obs

					# update pseudo counts
					encoded_obs = agent.reviewer.model._encoder(
						torch.tensor([obs], dtype=torch.float32).to(cfg.device)
						)
					pseudo_counts.update(encoded_obs)

					review_episode += (obs, action, reward, terminated, truncated)
					reviewer_episode_reward += reward
					episode_old_reward += old_wm_reward
					episode_cost -= cost

				assert len(review_episode) == cfg.episode_length
				reviewer_buffer += review_episode

			# Update model
			train_metrics = {}
			if step >= cfg.seed_steps:
				for i in range(cfg.episode_length):
					update_reviewer = cfg.ckpt is not None and cfg.use_reviewer
					train_metrics.update(agent.update(learner_buffer, reviewer_buffer,  
										step+i, update_reviewer=update_reviewer))
			# Log training episode
			episode_idx += 1
			env_step = int(step*cfg.action_repeat)
			common_metrics = {
				'episode': episode_idx,
				'step': step,
				'env_step': env_step,
				'total_time': time.time() - start_time,
				'episode_reward': episode.cumulative_reward,
				'reviewer_episode_reward': reviewer_episode_reward if cfg.use_reviewer and cfg.ckpt is not None else None,
				'old_model_episode_reward': episode_old_reward if cfg.use_reviewer and cfg.ckpt is not None else None,
				'learner_model_episode_cost': episode_cost if cfg.use_reviewer and cfg.ckpt is not None else None}
			
			train_metrics.update(common_metrics)
			L.log(train_metrics, category='train')

			# Save agent periodically
			if env_step % cfg.save_freq == 0:
				_model_dir = work_dir / 'models'
				if not os.path.exists(_model_dir):
					os.makedirs(_model_dir)
				if cfg.save_model:
					fp = f'{_model_dir}/model_{env_step}.pt'
					torch.save(agent.state_dict(), fp)

			# Evaluate periodically
			if env_step % cfg.eval_freq == 0:
				common_metrics['episode_reward'] = evaluate(
					cfg, reviewer_buffer, env, agent, pre_rollout_agent, pseudo_counts, 
					step, env_step, L.video,)
				L.log(common_metrics, category='eval')

		print('Training completed successfully')
		
		# Save model as latest.pt for next task to load
		if cfg.save_model:
			_model_dir = work_dir / 'models'
			if not os.path.exists(_model_dir):
				os.makedirs(_model_dir)
			fp = f'{_model_dir}/latest.pt'
			torch.save(agent.state_dict(), fp)
			print(f'Model saved to: {fp}')
		
		# Evaluate on all tasks up to current task (including previously trained tasks)
		# This is necessary to compute forgetting for previous tasks
		print(f'\nEvaluating on all tasks up to task {task_idx}...')
		all_performances = evaluate_all_tasks(cfg, agent, task_idx, L)
		
		# Update performance matrix
		perf_dict = {j: all_performances[j] for j in range(len(all_performances))}
		metrics_tracker.update_performance(task_idx, perf_dict)
		
		# Set baseline if this task was trained from scratch (no checkpoint)
		# For FWT calculation, we need to know the performance without pre-training
		if not metrics_tracker.has_baseline(task_idx):
			# If no ckpt was provided, this is training from scratch
			# We use the current performance as baseline
			if cfg.ckpt is None or task_idx == 0:
				metrics_tracker.set_baseline(task_idx, all_performances[task_idx])
				print(f'Baseline set for task {task_idx}: {all_performances[task_idx]:.3f} (trained from scratch)')
			else:
				# Try to load baseline from external file
				baseline_loaded = False
				if metrics_tracker.baseline_dir:
					baseline_file = metrics_tracker.baseline_dir / f'task_{task_idx}_baseline.json'
					if baseline_file.exists():
						with open(baseline_file, 'r') as f:
							data = json.load(f)
							baseline_perf = data.get('performance')
							if baseline_perf is not None:
								metrics_tracker.set_baseline(task_idx, baseline_perf)
								print(f'Baseline loaded for task {task_idx}: {baseline_perf:.3f} (from external file)')
								baseline_loaded = True
								
				if not baseline_loaded:
					print(f'Warning: No baseline for task {task_idx}. '
						  f'Run baseline training first: bash run_baselines.sh')
					print(f'FWT calculation for task {task_idx} will be skipped or inaccurate.')
		
		# Save metrics state for next task to load
		state_save_path = metrics_tracker.save_state(metrics_state_path)
		print(f'Metrics state saved to: {state_save_path}')
		
		# Compute and log metrics
		metrics_dict = metrics_tracker.get_metrics_dict(task_idx)
		
		# Print summary
		metrics_tracker.print_summary(task_idx)
		
		# Log to wandb if available
		if hasattr(L, '_wandb') and L._wandb is not None:
			for key, value in metrics_dict.items():
				if isinstance(value, (int, float)):
					L._wandb.log({key: value}, step=task_idx)
		
		# Save detailed metrics to file
		metrics_save_path = work_dir.parent / f'continual_metrics_task_{task_idx}.json'
		with open(metrics_save_path, 'w') as f:
			import json
			json.dump(metrics_dict, f, indent=2)
		print(f'Detailed metrics saved to: {metrics_save_path}')
	
	# Final summary after all tasks
	last_task_idx = max(metrics_tracker.trained_tasks) if metrics_tracker.trained_tasks else 0
	if len(metrics_tracker.trained_tasks) > 1:
		print('\n' + '='*70)
		print('FINAL CONTINUAL LEARNING SUMMARY')
		print('='*70)
		metrics_tracker.print_summary(last_task_idx)
		
		# Save final metrics
		final_metrics_path = metrics_save_dir / 'final_continual_metrics.json'
		with open(final_metrics_path, 'w') as f:
			import json
			final_metrics = metrics_tracker.get_metrics_dict(last_task_idx)
			final_metrics['perf_matrix'] = metrics_tracker.perf_matrix.tolist()
			final_metrics['baseline_perf'] = metrics_tracker.baseline_perf.tolist()
			json.dump(final_metrics, f, indent=2)
		print(f'Final metrics saved to: {final_metrics_path}')
	
	# Finish wandb session after all tasks are completed
	L.finish(agent)


if __name__ == '__main__':
	
	train(parse_cfg(Path().cwd() / __CONFIG__))