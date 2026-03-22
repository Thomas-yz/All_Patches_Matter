import argparse
import warnings
import sys
import os
import numpy as np
# from torchvision.utils import save_image

def get_parser():
    parser = argparse.ArgumentParser(description="AIGCDetection @cby Training")
    parser.add_argument('--save_pic', action='store_true', help='Whether to save pic?')
    parser.add_argument('--noised', action='store_false', help='Whether to using noised pipeline?')
    parser.add_argument('--smashed', action='store_true', help='Whether to using smash pipeline?')
    parser.add_argument('--end_step', default=9, help='When to end noise?')
    parser.add_argument("--model_name", default='resnet3d', help="Setting the model name", type=str)
    parser.add_argument("--embedding_size", default=None, help="Setting the embedding_size", type=int)
    parser.add_argument("--num_classes", default=2, help="Setting the num classes", type=int)
    parser.add_argument('--freeze_extractor', action='store_true', help='Whether to freeze extractor?')
    parser.add_argument("--model_path", default=None, help="Setting the model path", type=str)
    parser.add_argument('--no_strict', action='store_true', help='Whether to load model without strict?')
    parser.add_argument("--root_path", default='/src/Datasets/aigc_datasets/unzip_files/GenImage',
                        help="Setting the root path for dataset loader", type=str)
    parser.add_argument("--fake_root_path", default='',
                        help="Setting the fake root path for dataset loader", type=str)
    parser.add_argument('--is_dire', action='store_true', help='Whether to using DIRE?')
    parser.add_argument("--regex", default='*.*', help="Setting the regex for dataset loader", type=str)
    parser.add_argument('--test_all', action='store_true', help='Whether to test_all?')
    parser.add_argument('--post_aug_mode', default=None, help='Stetting the post aug mode during test phase.')
    parser.add_argument('--save_txt', default=None, help='Stetting the save_txt path.')
    parser.add_argument("--fake_indexes", default='1',
                        help="Setting the fake indexes, multi class using '1,2,3,...' ", type=str)
    parser.add_argument("--train_fake_indexes", default='1',
                        help="Setting the fake indexes, multi class using '1,2,3,...' ", type=str)
    parser.add_argument("--eval_fake_indexes", default='3',
                        help="Setting the fake indexes, multi class using '1,2,3,...' ", type=str)
    parser.add_argument("--dataset_name", default='GenImage', help="Setting the dataset name", type=str)
    parser.add_argument("--device_id", default='0',
                        help="Setting the GPU id, multi gpu split by ',', such as '0,1,2,3'", type=str)
    parser.add_argument("--input_size", default=224, help="Image input size", type=int)
    parser.add_argument('--is_crop', action='store_true', help='Whether to crop image?')
    parser.add_argument("--batch_size", default=64, help="Setting the batch size", type=int)
    parser.add_argument("--epoch_start", default=0, help="Setting the epoch start", type=int)
    parser.add_argument("--num_epochs", default=2, help="Setting the num epochs", type=int)
    parser.add_argument("--num_workers", default=8, help="Setting the num workers", type=int)
    parser.add_argument('--is_warmup', action='store_true', help='Whether to using lr warmup')
    parser.add_argument("--lr", default=5e-4, help="Setting the learning rate", type=float)
    parser.add_argument("--save_flag", default='crop', help="Setting the save flag", type=str)
    parser.add_argument("--sampler_mode", default='', help="Setting the sampler mode", type=str)
    parser.add_argument('--is_test', action='store_true', help='Whether to predict the test set?')
    parser.add_argument('--is_amp', action='store_true', help='Whether to using amp autocast(使用混合精度加速)?')
    parser.add_argument("--inpainting_dir", default='full_inpainting', help="rec_image dir", type=str)
    parser.add_argument("--threshold", default=0.5, help="Setting the valid or testing threshold.", type=float)
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    args = parser.parse_args()

    return args


warnings.filterwarnings("ignore")
sys.path.append('..')
args = get_parser()
os.environ['CUDA_VISIBLE_DEVICES'] = str(args.device_id)

import torch
import torch.nn as nn
import torch.optim as optim
from catalyst.data import BalanceClassSampler
import time
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import gc
from sklearn.metrics import roc_auc_score, recall_score, precision_score, accuracy_score, average_precision_score, f1_score
import pytorch_warmup as warmup

from utils.utils import Logger, AverageMeter, Test_time_agumentation, calculate_fnr
from network.models import get_models
from data.dataset import AIGCDetectionDataset, CLASS2LABEL_MAPPING, Chameleon_LIST, GenImage_LIST, ForenSynths_LIST, UnivFD_LIST, flux_LIST, dit_LIST, Synthbuster_LIST, Synthwildx_LIST, WildRF_LIST, AIGCDetect_LIST, ForenSynths_LIST
from data.transform import create_train_transforms, create_val_transforms

def merge_tensor(img, label, is_train=True):
    def shuffle_tensor(img, label):
        indices = torch.randperm(img.size(0))
        return img[indices], label[indices]
    if isinstance(img, list) and isinstance(label, list):
        img, label = torch.cat(img, dim=0), torch.cat(label, dim=0)
        if is_train:
            img, label = shuffle_tensor(img, label)
    return img, label

# 9 times
def TTA(model_, img, activation=nn.Softmax(dim=1)):
    # original 1
    outputs = activation(model_(img))
    tta = Test_time_agumentation()
    # Horizontal flip + vertical flip (2 images)
    flip_imgs = tta.tensor_flip(img)
    for flip_img in flip_imgs:
        outputs += activation(model_(flip_img))
    # 2*3=6 (2 flipped images * 3 rotations)
    for flip_img in [img, flip_imgs[0]]:
        rot_flip_imgs = tta.tensor_rotation(flip_img)
        for rot_flip_img in rot_flip_imgs:
            outputs += activation(model_(rot_flip_img))

    outputs /= 9

    return outputs

def eval_model(model, epoch, eval_loader, is_save=True, is_tta=False, threshold=0.5, save_txt=None, save_pic = False, index=-1):
    model.eval()
    losses = AverageMeter()
    accuracies = AverageMeter()
    eval_process = tqdm(eval_loader)
    labels = []
    outputs = []
    with torch.no_grad():
        for i, (img, label, img_name) in enumerate(eval_process):
            img, label = merge_tensor(img, label, is_train=False)
            if i > 0 and i % 1 == 0:
                eval_process.set_description("Epoch: %d, Loss: %.4f, Acc: %.4f" %
                                             (epoch, losses.avg, accuracies.avg))
            img, label = img.cuda().float(), label.cuda()

    outputs = torch.cat(outputs, dim=0).cpu().numpy()
    labels = torch.cat(labels, dim=0).cpu().numpy()
    labels[labels > 0] = 1
    ap = average_precision_score(labels, outputs)
    auc = roc_auc_score(labels, outputs)
    recall = recall_score(labels, outputs > threshold)
    precision = precision_score(labels, outputs > threshold)
    binary_acc = accuracy_score(labels, outputs > threshold)

    binary_predictions = np.array([1 if p > threshold else 0 for p in outputs])
    real_indices = np.where(labels == 0)[0]
    r_acc = accuracy_score(labels[real_indices], binary_predictions[real_indices])
    # Calculate fake accuracy (where label is 1)
    fake_indices = np.where(labels == 1)[0]
    f_acc = accuracy_score(labels[fake_indices], binary_predictions[fake_indices])
    f1 = f1_score(labels, outputs > threshold)
    fnr = calculate_fnr(labels, outputs > threshold)
    print(f'AUC:{auc}-Recall:{recall}-Precision:{precision}-BinaryAccuracy:{binary_acc}, F-ACC:{f_acc}-R-ACC:{r_acc}, AP: {ap}, f1:{f1}, fnr:{fnr}')
    if is_save:
        train_logger.log(phase="val", values={
            'epoch': epoch,
            'loss': format(losses.avg, '.4f'),
            'acc': format(accuracies.avg, '.4f'),
            'lr': optimizer.param_groups[0]['lr']
        })
    print("Val:\t Loss:{0:.4f} \t Acc:{1:.4f}".format(losses.avg, accuracies.avg))
    acc_avg = accuracies.avg
    # Garbage collection
    del outputs, labels, losses, accuracies
    gc.collect()

    if save_txt is not None:
        return binary_acc, auc, r_acc, f_acc, ap, recall, precision, f1, fnr
    return acc_avg

# python train.py --device_id=0 --model_name=efficientnet-b0 --input_size=224 --batch_size=48 --fake_indexes=1 --is_amp --save_flag=
if __name__ == '__main__':
    # print(args.threshold)
    batch_size = args.batch_size * torch.cuda.device_count()
    writeFile = f"../output/{args.dataset_name}/{args.fake_indexes.replace(',', '_')}/" \
                f"{args.model_name.split('/')[-1]}_{args.input_size}_{args.lr}_{args.save_flag}/logs"
    store_name = writeFile.replace('/logs', '/weights')
    print(f'Using gpus:{args.device_id},batch size:{batch_size},gpu_count:{torch.cuda.device_count()},num_classes:{args.num_classes}')
    
    is_train = not args.is_test

    # Load model
    model = get_models(model_name=args.model_name, num_classes=args.num_classes,
                       freeze_extractor=args.freeze_extractor, embedding_size=args.embedding_size)
    if args.model_path is not None:
        if is_train:
            model.load_state_dict(torch.load(args.model_path, map_location='cpu')['state_dict'], strict=args.no_strict)
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, args.num_classes)
        else:
            if not 'dino' or 'clip' in args.model_name:
                in_features = model.fc.in_features
                model.fc = nn.Linear(in_features, args.num_classes)
            model.load_state_dict(torch.load(args.model_path, map_location='cpu'), strict=args.no_strict)
        print('Model found in {}'.format(args.model_path))
    else:
        print('No model found, initializing random model.')
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model).cuda()
    else:
        model = model.cuda()
    criterion = nn.CrossEntropyLoss()
    # criterion = LabelSmoothing(smoothing=0.05).cuda(device_id)
    # print(model)
    if is_train:
        pass
    else:
        store_name = os.path.dirname(args.model_path)
        print(store_name)
        start = time.time()
        epoch_start = 1
        num_epochs = 1
        xdl_test = AIGCDetectionDataset(noised=args.noised, smashed=args.smashed, end_step=args.end_step, root_path=args.root_path, fake_root_path=args.fake_root_path, fake_indexes=args.fake_indexes,
                                        phase='test', num_classes=args.num_classes, is_dire=args.is_dire,
                                        post_aug_mode=args.post_aug_mode, regex=args.regex, inpainting_dir=args.inpainting_dir,
                                        transform=create_val_transforms(size=args.input_size, is_crop=args.is_crop)
                                        )
        test_loader = DataLoader(xdl_test, batch_size=batch_size, shuffle=False, num_workers=4)
        test_dataset_len = len(xdl_test)
        print('test_dataset_len:', test_dataset_len)
        out_metrics = eval_model(model, epoch_start, test_loader, is_save=False, is_tta=False,
                                 threshold=args.threshold, save_txt=args.save_txt, save_pic = args.save_pic, index = int(args.fake_indexes))
        print('Total time:', time.time() - start)
        # Save test results
        if args.save_txt is not None:
            os.makedirs(os.path.dirname(args.save_txt), exist_ok=True)
            acc, auc, r_acc, f_acc, ap, recall, precision, f1, fnr = out_metrics
            with open(args.save_txt, 'a') as file:
                print(args.dataset_name)
                if args.dataset_name == 'GenImage':
                    class_name = GenImage_LIST[int(args.fake_indexes)-1]
                elif args.dataset_name == 'ForenSynths':
                    class_name = ForenSynths_LIST[int(args.fake_indexes)-1]
                elif args.dataset_name == 'Chameleon':
                    class_name = Chameleon_LIST[int(args.fake_indexes)-1]
                elif args.dataset_name == 'CNNDetect':
                    class_name = ForenSynths_LIST[int(args.fake_indexes)-1]
                elif args.dataset_name == 'Synthbuster':
                    class_name = Synthbuster_LIST[int(args.fake_indexes)-1]
                elif args.dataset_name == 'Synthwildx':
                    class_name = Synthwildx_LIST[int(args.fake_indexes)-1]
                elif args.dataset_name == 'WildRF':
                    class_name = WildRF_LIST[int(args.fake_indexes)-1]
                elif args.dataset_name == 'AIGCDetect':
                    class_name = AIGCDetect_LIST[int(args.fake_indexes)-1]
                elif args.dataset_name == 'DiTFake':
                    class_name = dit_LIST[int(args.fake_indexes)-1]
                elif args.dataset_name == 'CIVITAI':
                    class_name = flux_LIST[int(args.fake_indexes)-1]
                elif args.dataset_name == 'UnivFD':
                    class_name = UnivFD_LIST[int(args.fake_indexes)-1]
                else:
                    class_name = list(CLASS2LABEL_MAPPING.keys())[int(args.fake_indexes)]
                result_str = f'class_name:{class_name}, model_path:{args.model_path}, post_aug_mode:{args.post_aug_mode}\n' \
                             f'acc:{acc:.4f}, r_acc:{r_acc:.4f}, f_acc:{f_acc:.4f}, ap:{ap:.4f}, auc:{auc:.4f}, recall:{recall:.4f}, precision:{precision:.4f}, ' \
                             f'f1:{f1:.4f}, fnr: {fnr}\n'
                file.write(result_str)
            print(f'The result was saved in {args.save_txt}')
