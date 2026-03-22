MODEL_NAME=clip+loraseg

DEVICE_ID=0
MODEL_NAME=${1:-$MODEL_NAME}
MODEL_PATH=${2:-$MODEL_PATH}
DEVICE_ID=${3:-$DEVICE_ID}
EMBEDDING_SIZE=${4:-$EMBEDDING_SIZE}
ROOT_PATH="/path/to/GenImage/imagenet_ai_0419_sdv4/train/nature/"
FAKE_ROOT_PATH="/path/to/GenImage/imagenet_ai_0419_sdv4/train/ai/,/path/to/DR/GenImage/sd_rec_strength_0.25/stable-diffusion-inpainting/train/nature/nocrop,/path/to/DR/GenImage/sd_rec_strength_0.25/stable-diffusion-inpainting/train/ai/nocrop"
SAVE_FLAG="lora_normal"
DATASET_NAME=GenImage
LOSS_NAME="ContrastiveLoss"
INPUT_SIZE=224
BATCH_SIZE=32
CHECK=500
MIXPROB=0.9
MIXRATIO=0.5
TRAIN_FAKE_INDEXES=1
EVAL_FAKE_INDEXES=1
LEARNING_RATE=0.00005

echo FAKE_INDEX:${FAKE_INDEX},MODEL_NAME:${MODEL_NAME},MODEL_PATH:${MODEL_PATH}

python train_ppl.py --root_path ${ROOT_PATH} --fake_root_path ${FAKE_ROOT_PATH} --model_name ${MODEL_NAME} \
                --input_size ${INPUT_SIZE} --batch_size ${BATCH_SIZE} --device_id ${DEVICE_ID} \
                --train_fake_indexes ${TRAIN_FAKE_INDEXES} --eval_fake_indexes ${EVAL_FAKE_INDEXES} --lr ${LEARNING_RATE}\
                --save_flag ${SAVE_FLAG} --is_crop --is_amp --dataset_name ${DATASET_NAME}  --contrastive --mix --smashed --check ${CHECK} --mixprob ${MIXPROB} --mixratio ${MIXRATIO}