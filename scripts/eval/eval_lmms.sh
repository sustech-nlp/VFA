#!/bin/bash
set -ex

MODEL=$1
OUTPUT_ROOT=$2
mkdir -p "$OUTPUT_ROOT"
OUTPUT_ROOT=$(realpath "$OUTPUT_ROOT")

export API_TYPE="azure_msra"
export MODEL_VERSION="gpt-4o"

# TASKS comes from env var `TASKS` (comma-separated) if provided; otherwise use defaults.
# Example:
#   export TASKS="ocrbench_v2,mmbench_en_dev,mmmu_val,mathvista_testmini"
DEFAULT_TASKS=('ocrbench_v2' 'mmbench_en_dev' 'mmmu_val' 'mathvista_testmini')
if [ -n "${TASKS:-}" ]; then
    IFS=',' read -r -a TASKS_ARR <<< "${TASKS}"
else
    TASKS_ARR=("${DEFAULT_TASKS[@]}")
fi

export WORKERS=512 # preprocess workers, exps/mmlm_via_merge/src/Pangea/evaluation/lmms-eval/lmms_eval/models/vllm.py#L24

if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    NUM_GPUS=$(nvidia-smi -L | wc -l)
else
    NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
fi

echo "Model: $MODEL"
echo "Output Directory: $OUTPUT_ROOT"
echo "Tasks: ${TASKS_ARR[*]}"
echo "Number of GPUs: $NUM_GPUS"

source uv_lmms_eval/bin/activate
cd src/lmms-eval


for task in "${TASKS_ARR[@]}"; do
    echo "Evaluating task: $task"
    echo "Output path: ${OUTPUT_ROOT}/${MODEL}/${task}"
    LIMIT_ARGS=""
    if echo "$MODEL" | grep -qi "onevision"; then
        python3 -m lmms_eval \
                --model llava_onevision1_5 \
                --model_args pretrained="$MODEL" \
                --tasks "${task}" \
                --batch_size 1 \
                --log_samples \
                --limit 1000 \
                --log_samples_suffix "${task}" \
                --output_path "${OUTPUT_ROOT}/${MODEL}/${task}"
    else
        python3 -m lmms_eval \
            --model vllm \
            --model_args model="${MODEL}",tensor_parallel_size="${NUM_GPUS}" \
            --tasks "${task}" \
            ${LIMIT_ARGS} \
            --batch_size 8192 \
            --log_samples \
            --limit 1000 \
            --log_samples_suffix "${task}" \
            --output_path "${OUTPUT_ROOT}/${MODEL}/${task}" \
            --gen_kwargs "temperature=0,do_sample=False,top_p=1,seed=42"
            # --overwrite
    fi
    sleep 20
done