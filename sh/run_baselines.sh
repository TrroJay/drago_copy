#!/bin/bash
# Train baselines for all tasks (train each task from scratch)

PROJECT_DIR="/root/bayes-tmp/liaoyuan/code/drago"
CFG="env=metaworld domain=metaworld_test"

cd $PROJECT_DIR
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH
export MUJOCO_GL=egl
export HTTP_PROXY="http://127.0.0.1:51234"
export HTTPS_PROXY="http://127.0.0.1:51234"
eval "$(conda shell.bash hook)"
conda activate ly_drago

echo "============================================"
echo "Training Baselines for All Tasks"
echo "============================================"

# Create baseline directory
BASELINE_DIR="$PROJECT_DIR/logs/CW10/metaworld_cw10_test_baselines"
mkdir -p "$BASELINE_DIR"

# Train each task from scratch as baseline
for task_idx in {0..9}; do
    echo ""
    echo "[Baseline $task_idx/10] Training task $task_idx from scratch..."
    echo "--------------------------------------------"
    
    # Train with ckpt=null (from scratch) and save to baseline directory
    python -u src/train.py $CFG \
        task_idx=$task_idx \
        ckpt=null \
        exp_name=metaworld_cw10_test_baselines \
        2>&1 | tee "/tmp/baseline_task_$task_idx.log"
    
    echo "[Baseline $task_idx] Completed!"
done

echo ""
echo "============================================"
echo "All baselines trained!"
echo "Results saved to: $BASELINE_DIR"
echo "============================================"
