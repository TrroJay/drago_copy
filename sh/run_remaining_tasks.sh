#!/bin/bash
# Run remaining tasks (3-10)

LOG_FILE="/tmp/continual_task1.log"
PROJECT_DIR="/root/bayes-tmp/liaoyuan/code/drago"
CFG="env=metaworld domain=metaworld_test"

cd $PROJECT_DIR
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH
export MUJOCO_GL=egl
export HTTP_PROXY="http://127.0.0.1:51234"
export HTTPS_PROXY="http://127.0.0.1:51234"
eval "$(conda shell.bash hook)"
conda activate ly_drago

# Continue from task 3 to 10
for task_idx in {3..9}; do
    prev_idx=$((task_idx-1))
    
    # Find checkpoint from previous task
    CKPT_PATH=$(find $PROJECT_DIR/logs/CW10/metaworld_cw10_test/task_idx_$prev_idx -name "*.pt" | sort | tail -1)
    
    if [ -z "$CKPT_PATH" ]; then
        echo "ERROR: No checkpoint found for task $prev_idx" | tee -a $LOG_FILE
        exit 1
    fi
    
    echo "" | tee -a $LOG_FILE
    echo "[Task $((task_idx+1))/10] Training with checkpoint from task $prev_idx" | tee -a $LOG_FILE
    echo "Checkpoint: $CKPT_PATH" | tee -a $LOG_FILE
    echo "--------------------------------------------" | tee -a $LOG_FILE
    
    python -u src/train.py $CFG task_idx=$task_idx ckpt="$CKPT_PATH" 2>&1 | tee -a $LOG_FILE
    
    echo "[Task $((task_idx+1))] Completed!" | tee -a $LOG_FILE
done

echo "" | tee -a $LOG_FILE
echo "============================================" | tee -a $LOG_FILE
echo "All 10 tasks completed!" | tee -a $LOG_FILE
echo "============================================" | tee -a $LOG_FILE
