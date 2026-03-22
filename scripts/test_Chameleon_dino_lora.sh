MODEL_NAME=dino+lora
MODEL_PATH=/path/to/checkpoint/DRCT_dino_lora_best.pth
DEVICE_ID=2

MODEL_NAME=${1:-$MODEL_NAME}
MODEL_PATH=${2:-$MODEL_PATH}
DEVICE_ID=${3:-$DEVICE_ID}
EMBEDDING_SIZE=${4:-$EMBEDDING_SIZE}
ROOT_PATH=/path/to/Chameleon/
FAKE_ROOT_PATH=''
DATASET_NAME=Chameleon
SAVE_TXT=../output/results/Chameleon_dino_lora.txt
INPUT_SIZE=224
BATCH_SIZE=24
FAKE_INDEXES=(1)
for FAKE_INDEX in ${FAKE_INDEXES[@]}
do
  echo FAKE_INDEX:${FAKE_INDEX},MODEL_NAME:${MODEL_NAME},MODEL_PATH:${MODEL_PATH}
  python train.py --root_path ${ROOT_PATH} --fake_root_path '' --model_name ${MODEL_NAME} \
                  --input_size ${INPUT_SIZE} --batch_size ${BATCH_SIZE} --device_id ${DEVICE_ID} --is_test \
                  --model_path ${MODEL_PATH} --fake_indexes ${FAKE_INDEX} \
                  --dataset_name ${DATASET_NAME} --save_txt ${SAVE_TXT} --is_crop
done
