SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$(dirname $SCRIPT_DIR)
export TORCHINDUCTOR_CACHE_DIR=$ROOT_DIR/cache/compiled_kernels

export WANDB_API_KEY=
export HF_ENDPOINT=https://hf-mirror.com
# export HF_ENDPOINT=https://huggingface.co
export HF_TOKEN=
export DATABRICKS_TOKEN=
export DATABRICKS_HOST=https://dbc-2fd5e711-6444.cloud.databricks.com
export MLFLOW_TRACKING_URI=databricks
export MLFLOW_REGISTRY_URI=databricks-uc
export MLFLOW_EXPERIMENT_ID=2023218960013352
export MLFLOW_EXPERIMENT_NAME=llama3-8b-eagle3

# train eagle3 for llama3.1-8b
NUM_GPUS=${1:-4}

torchrun \
    --standalone \
    --nproc_per_node $NUM_GPUS \
    $ROOT_DIR/scripts/train_eagle3_online.py \
    --target-model-path meta-llama/Llama-3.1-8B-Instruct \
    --draft-model-config $ROOT_DIR/configs/llama3-8B-eagle3.json \
    --train-data-path $ROOT_DIR/cache/dataset/sharegpt_train.jsonl \
    --output-dir $ROOT_DIR/outputs/llama3-8b-eagle3 \
    --num-epochs 2 \
    --batch-size 2 \
    --learning-rate 1e-4 \
    --max-length 2048 \
    --chat-template llama3 \
    --cache-dir $ROOT_DIR/cache \
    --attention-backend flex_attention \
    --wandb-project llama3-8b-eagle3 \
    --wandb-name online-sharegpt_120k-4GPUs \
    --wandb-key $WANDB_API_KEY \
