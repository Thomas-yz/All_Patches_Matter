MODEL_NAME=dino+lora
MODEL_PATH=/path/to/output/GenImage/1/dino+loraseg_224_5e-05_lora_nofake_con_500_1.0_5/weights/800_loss0.5853.pth
DEVICE_ID=6

MODEL_NAME=${1:-$MODEL_NAME}
MODEL_PATH=${2:-$MODEL_PATH}
DEVICE_ID=${3:-$DEVICE_ID}
EMBEDDING_SIZE=${4:-$EMBEDDING_SIZE}
ROOT_PATH=../../../datasets/aigc_detection/GenImage
FAKE_ROOT_PATH=""
DATASET_NAME=GenImage
SAVE_TXT=../output/results/GenImage_rebuttal_dino_lora_nofake.txt
INPUT_SIZE=224
BATCH_SIZE=32
THRESH=0.5
FAKE_INDEXES=(1 2 3 4 5 6 7 8)
for FAKE_INDEX in ${FAKE_INDEXES[@]}
do
  echo FAKE_INDEX:${FAKE_INDEX},MODEL_NAME:${MODEL_NAME},MODEL_PATH:${MODEL_PATH}
  CUDA_VISIBLE_DEVICES=2 python train.py --root_path ${ROOT_PATH} --fake_root_path '' --model_name ${MODEL_NAME} \
                  --input_size ${INPUT_SIZE} --batch_size ${BATCH_SIZE} --device_id ${DEVICE_ID} --is_test \
                  --model_path ${MODEL_PATH} --fake_indexes ${FAKE_INDEX} \
                  --dataset_name ${DATASET_NAME} --save_txt ${SAVE_TXT} --is_crop
done
