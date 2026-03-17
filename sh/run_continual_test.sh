#!/bin/bash
# MetaWorld CW10 Continual Learning Test Script
# Run tasks sequentially with checkpoint inheritance

set -e

PROJECT_DIR="/root/bayes-tmp/liaoyuan/code/drago"
LOG_DIR="$PROJECT_DIR/logs/CW10/metaworld_cw10_test"
CFG="env=metaworld domain=metaworld_test"

echo "============================================"
echo "MetaWorld CW10 Continual Learning Test"
echo "============================================"
echo ""

# Task 1: Train from scratch
echo "[Task 1/10] Training mw-hammer-v3 from scratch..."
cd $PROJECT_DIR
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH
export MUJOCO_GL=egl
export HTTP_PROXY="http://127.0.0.1:51234"
export HTTPS_PROXY="http://127.0.0.1:51234"
eval "$(conda shell.bash hook)"
conda activate ly_drago

python -u src/train.py $CFG task_idx=0 2>&1 | tee /tmp/continual_task1.log

echo "[Task 1] Completed!"
echo ""

# Task 2-10: Use checkpoint from previous task
for i in {1..9}; do
    TASK_IDX=$i
    PREV_IDX=$((i-1))
    
    # Find the latest checkpoint from previous task
    CKPT_PATH=$(find $LOG_DIR/task_idx_$PREV_IDX -name "*.pt" | sort | tail -1)
    
    if [ -z "$$CKPT_PATH" ]; then
        echo "Error: No checkpoint found for task $PREV_IDX"
        exit 1
    fi
    
    echo "[Task $((i+1))/10] Training with checkpoint from task $PREV_IDX"
    echo "Checkpoint: $CKPT_PATH"
    
    python -u src/train.py $CFG task_idx=$TASK_IDX ckpt="$CKPT_PATH" 2>&1 | tee /tmp/continual_task$((i+1)).log
    
    echo "[Task $((i+1))] Completed!"
    echo ""
done

echo "============================================"
echo "All 10 tasks completed!"
echo "============================================"
