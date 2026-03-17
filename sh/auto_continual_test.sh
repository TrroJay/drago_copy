#!/bin/bash
# Automated Continual Learning Test for MetaWorld CW10

LOG_FILE="/tmp/continual_all_tasks.log"
PROJECT_DIR="/root/bayes-tmp/liaoyuan/code/drago"
CFG="env=metaworld domain=metaworld_test"

cd $PROJECT_DIR
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH
export MUJOCO_GL=egl
export HTTP_PROXY="http://127.0.0.1:51234"
export HTTPS_PROXY="http://127.0.0.1:51234"
eval "$(conda shell.bash hook)"
conda activate ly_drago

echo "============================================" | tee -a $LOG_FILE
echo "Starting Continual Learning Test" | tee -a $LOG_FILE
echo "Group: metaworld_cw10_test_seed1" | tee -a $LOG_FILE
echo "============================================" | tee -a $LOG_FILE

# Task 1: From scratch (already done)
echo "Task 1: mw-hammer-v3 - COMPLETED (from previous run)" | tee -a $LOG_FILE

# Tasks 2-10: Use previous checkpoint
for task_idx in {1..9}; do
    prev_idx=$((task_idx-1))
    
    # Find checkpoint from previous task
    CKPT_PATH=$(find $PROJECT_DIR/logs/CW10/metaworld_cw10_test/task_idx_$prev_idx -name "*.pt" | sort | tail -1)
    
    if [ -z "$CKPT_PATH" ]; then
        echo "ERROR: No checkpoint found for task $prev_idx" | tee -a $LOG_FILE
        exit 1
    fi
    
    echo "" | tee -a $LOG_FILE
    echo "[Task $((task_idx+1))/10] Starting with checkpoint from task $prev_idx" | tee -a $LOG_FILE
    echo "Checkpoint: $CKPT_PATH" | tee -a $LOG_FILE
    echo "Reviewer: ENABLED | VAE: ENABLED" | tee -a $LOG_FILE
    echo "--------------------------------------------" | tee -a $LOG_FILE
    
    # Run training
    python -u src/train.py $CFG task_idx=$task_idx ckpt="$CKPT_PATH" 2>&1 | tee -a $LOG_FILE
    
    echo "[Task $((task_idx+1))] Completed!" | tee -a $LOG_FILE
done

echo "" | tee -a $LOG_FILE
echo "============================================" | tee -a $LOG_FILE
echo "All 10 tasks completed!" | tee -a $LOG_FILE
echo "============================================" | tee -a $LOG_FILE
