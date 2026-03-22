MODEL_NAME=clip+loraseg


DEVICE_ID=0
MODEL_NAME=${1:-$MODEL_NAME}
MODEL_PATH=${2:-$MODEL_PATH}
DEVICE_ID=${3:-$DEVICE_ID}
EMBEDDING_SIZE=${4:-$EMBEDDING_SIZE}
ROOT_PATH="/path/to/coco/train2017"
FAKE_ROOT_PATH="/path/to/DRCT-2M/images/stable-diffusion-v1-4/train2017,/path/to/DRCT-2M/images/stable-diffusion-inpainting/train2017,/path/to/DRCT-2M/fake_rec_images/stable-diffusion-v1-4/train2017"
SAVE_FLAG="lora_normal"
DATASET_NAME=DRCT-2M
INPUT_SIZE=224
BATCH_SIZE=32
TRAIN_FAKE_INDEXES=1
EVAL_FAKE_INDEXES=1
LEARNING_RATE=0.00005

echo FAKE_INDEX:${FAKE_INDEX},MODEL_NAME:${MODEL_NAME},MODEL_PATH:${MODEL_PATH}

export CUDA_VISIBLE_DEVICES=1

CUDA_VISIBLE_DEVICES=2 python train_ppl.py --root_path ${ROOT_PATH} --fake_root_path ${FAKE_ROOT_PATH} --model_name ${MODEL_NAME} \
                --input_size ${INPUT_SIZE} --batch_size ${BATCH_SIZE} --device_id ${DEVICE_ID} \
                --train_fake_indexes ${TRAIN_FAKE_INDEXES} --eval_fake_indexes ${EVAL_FAKE_INDEXES} --lr ${LEARNING_RATE}\
                --save_flag ${SAVE_FLAG} --is_crop --is_amp --dataset_name ${DATASET_NAME} --contrastive --mix --check 1000
