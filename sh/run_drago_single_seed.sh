#!/bin/bash
# Run DRAGO training for a single seed
# Usage: bash run_drago_single_seed.sh <seed>

SEED=${1:-1}

echo "========================================"
echo "DRAGO Training - Seed $SEED"
echo "========================================"

# Create log directory
mkdir -p logs/drago_training

# Run all 10 tasks sequentially for this seed
for TASK_IDX in {0..9}; do
    echo ""
    echo "Task $TASK_IDX (Seed: $SEED)"
    echo "----------------------------------------"
    
    # Determine checkpoint and starting index
    if [ $TASK_IDX -eq 0 ]; then
        START_IDX=0
        CKPT_ARG=""
        echo "Training from scratch"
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
    PYTHONPATH=/root/bayes-tmp/liaoyuan/code/drago:$PYTHONPATH stdbuf -oL python -u src/train.py task=metaworld seed=$SEED exp_name=drago_cw10 task_idx=$START_IDX $CKPT_ARG 2>&1 | tee logs/drago_training/seed${SEED}_task${TASK_IDX}.log
    
    echo "Task $TASK_IDX completed"
    
    # Verify checkpoint was created
    NEW_CKPT="logs/metaworld/drago_cw10/task_idx_${TASK_IDX}/seed_${SEED}/models/latest.pt"
    if [ -f "$NEW_CKPT" ]; then
        echo "Checkpoint created: $NEW_CKPT"
    else
        echo "WARNING: Expected checkpoint not found: $NEW_CKPT"
    fi
done

echo ""
echo "========================================"
echo "Seed $SEED completed!"
echo "========================================"
