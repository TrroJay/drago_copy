#!/bin/bash
# Full DRAGO continual learning training on MetaWorld CW10
# Seeds: 1 and 42

set -e

SEEDS=(1 42)
TASKS=(mw-hammer-v3 mw-push-wall-v3 mw-faucet-close-v3 mw-push-back-v3 mw-stick-pull-v3 mw-handle-press-side-v3 mw-push-v3 mw-shelf-place-v3 mw-window-close-v3 mw-peg-unplug-side-v3)

# Note: cfg.task is 'metaworld' initially, then overridden per-task
# Log path: logs/metaworld/{exp_name}/task_idx_{i}/seed_{seed}/

# Create log directory
mkdir -p logs/drago_training

for SEED in "${SEEDS[@]}"; do
    echo "========================================"
    echo "Starting training with seed $SEED"
    echo "========================================"
    
    for TASK_IDX in {0..9}; do
        TASK=${TASKS[$TASK_IDX]}
        echo ""
        echo "Task $TASK_IDX: $TASK (Seed: $SEED)"
        echo "----------------------------------------"
        
        # Determine checkpoint and starting index
        if [ $TASK_IDX -eq 0 ]; then
            START_IDX=0
            CKPT_ARG=""
            echo "Training from scratch (start_idx=0)"
        else
            START_IDX=$TASK_IDX
            PREV_IDX=$((TASK_IDX - 1))
            CKPT_PATH="logs/metaworld/drago_cw10/task_idx_${PREV_IDX}/seed_${SEED}/models/latest.pt"
            if [ -f "$CKPT_PATH" ]; then
                CKPT_ARG="ckpt=$CKPT_PATH"
                echo "Continuing from: $CKPT_PATH"
            else
                echo "ERROR: Checkpoint not found: $CKPT_PATH"
                exit 1
            fi
        fi
        
        # Run training
        # Use task_idx to specify which task to start from
        PYTHONPATH=/root/bayes-tmp/liaoyuan/code/drago:$PYTHONPATH stdbuf -oL python -u src/train.py task=metaworld seed=$SEED exp_name=drago_cw10 task_idx=$START_IDX $CKPT_ARG 2>&1 | tee logs/drago_training/seed${SEED}_task${TASK_IDX}.log
        
        echo "Task $TASK_IDX completed"
        
        # Verify checkpoint was created
        NEW_CKPT="logs/metaworld/drago_cw10/task_idx_${TASK_IDX}/seed_${SEED}/models/latest.pt"
        if [ ! -f "$NEW_CKPT" ]; then
            echo "WARNING: Expected checkpoint not found: $NEW_CKPT"
        else
            echo "Checkpoint created: $NEW_CKPT"
        fi
    done
    
    echo ""
    echo "Seed $SEED completed!"
    echo ""
done

echo "========================================"
echo "All training completed!"
echo "Seeds: ${SEEDS[@]}"
echo "========================================"
