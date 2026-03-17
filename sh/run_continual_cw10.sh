#!/bin/bash
# CW10 Continual Learning Test Script
# Logs are saved to the experiment logs directory

PROJECT_DIR="/root/bayes-tmp/liaoyuan/code/drago"
CFG="env=metaworld domain=metaworld_test"
EXP_NAME="metaworld_cw10_test"

# Create logs directory
LOG_DIR="$PROJECT_DIR/logs/CW10/$EXP_NAME"
mkdir -p "$LOG_DIR"

# Log file path
LOG_FILE="$LOG_DIR/training.log"

cd $PROJECT_DIR
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH
export MUJOCO_GL=egl
export HTTP_PROXY="http://127.0.0.1:51234"
export HTTPS_PROXY="http://127.0.0.1:51234"
eval "$(conda shell.bash hook)"
conda activate ly_drago

echo "============================================" | tee -a $LOG_FILE
echo "MetaWorld CW10 Continual Learning Test" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE
echo "============================================" | tee -a $LOG_FILE

# Task 1: Train from scratch
echo "" | tee -a $LOG_FILE
echo "[Task 1/10] Training mw-hammer-v3 from scratch..." | tee -a $LOG_FILE
python -u src/train.py $CFG task_idx=0 2>&1 | tee -a $LOG_FILE

echo "[Task 1] Completed!" | tee -a $LOG_FILE

# Task 2-10: Use checkpoint from previous task
for task_idx in {1..9}; do
    prev_idx=$((task_idx-1))
    
    # Find the latest checkpoint from previous task
    CKPT_PATH=$(find $PROJECT_DIR/logs/CW10/$EXP_NAME/task_idx_$prev_idx -name "*.pt" | sort | tail -1)
    
    if [ -z "$CKPT_PATH" ]; then
        echo "Error: No checkpoint found for task $prev_idx" | tee -a $LOG_FILE
        exit 1
    fi
    
    echo "" | tee -a $LOG_FILE
    echo "[Task $((task_idx+1))/10] Training with checkpoint from task $prev_idx" | tee -a $LOG_FILE
    echo "Checkpoint: $CKPT_PATH" | tee -a $LOG_FILE
    
    python -u src/train.py $CFG task_idx=$task_idx ckpt="$CKPT_PATH" 2>&1 | tee -a $LOG_FILE
    
    echo "[Task $((task_idx+1))] Completed!" | tee -a $LOG_FILE
done

echo "" | tee -a $LOG_FILE
echo "============================================" | tee -a $LOG_FILE
echo "All 10 tasks completed!" | tee -a $LOG_FILE
echo "Log saved to: $LOG_FILE" | tee -a $LOG_FILE
echo "============================================" | tee -a $LOG_FILE
