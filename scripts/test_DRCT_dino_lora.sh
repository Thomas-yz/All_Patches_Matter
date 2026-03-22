MODEL_NAME=dino+lora
MODEL_PATH=/path/to/checkpoint/DRCT_dino_lora_best.pth
DEVICE_ID=0

MODEL_NAME=${1:-$MODEL_NAME}
MODEL_PATH=${2:-$MODEL_PATH}
DEVICE_ID=${3:-$DEVICE_ID}
EMBEDDING_SIZE=${4:-$EMBEDDING_SIZE}
ROOT_PATH=/path/to/MSCOCO/MSCOCO/
FAKE_ROOT_PATH=/path/to/DRCT_2M/images/
DATASET_NAME=DRCT-2M
SAVE_TXT=../output/results/DRCT-2M_dino.txt
INPUT_SIZE=224
BATCH_SIZE=24
FAKE_INDEXES=(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16)
for FAKE_INDEX in ${FAKE_INDEXES[@]}
do
  echo FAKE_INDEX:${FAKE_INDEX}
  python train.py --root_path ${ROOT_PATH} --fake_root_path ${FAKE_ROOT_PATH} --model_name ${MODEL_NAME} \
                --input_size ${INPUT_SIZE} --batch_size ${BATCH_SIZE} --device_id ${DEVICE_ID} \
                --model_path ${MODEL_PATH} --fake_indexes ${FAKE_INDEX} --is_test\
                --save_txt ${SAVE_TXT} --is_crop --dataset_name ${DATASET_NAME}
done
