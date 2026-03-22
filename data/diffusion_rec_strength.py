from diffusers import StableDiffusionInpaintPipeline, AutoPipelineForInpainting
import torch
from PIL import Image
import cv2
import random
import os
import glob
from tqdm import tqdm
import albumentations as A
import gc
import argparse
import numpy as np

GenImage_LIST = [
    'imagenet_ai_0419_sdv4', 'imagenet_ai_0424_sdv5',
    'imagenet_midjourney', 'imagenet_ai_0508_adm', 'imagenet_ai_0424_wukong',
    'imagenet_glide', 'imagenet_ai_0419_vqdm', 'imagenet_ai_0419_biggan'
]

DRCT_2M_LIST = [
    'ldm-text2im-large-256', 'stable-diffusion-v1-4', 'stable-diffusion-v1-5', 'stable-diffusion-2-1',
    'stable-diffusion-xl-base-1.0', 'stable-diffusion-xl-refiner-1.0', 'sd-turbo', 'sdxl-turbo',
    'lcm-lora-sdv1-5', 'lcm-lora-sdxl',  'sd-controlnet-canny',
    'sd21-controlnet-canny', 'controlnet-canny-sdxl-1.0', 'stable-diffusion-inpainting',
    'stable-diffusion-2-inpainting', 'stable-diffusion-xl-1.0-inpainting-0.1',
]

def create_crop_transforms(height=224, width=224):
    aug_list = [
        A.PadIfNeeded(min_height=height, min_width=width, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.CenterCrop(height=height, width=width)
    ]
    return A.Compose(aug_list)


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


def find_nearest_multiple(a, multiple=8):
    """
    找到最接近a的multiple倍数，且该倍数大于a
    """
    n = a // multiple
    remainder = a % multiple
    if remainder == 0:
        # If a is divisible by multiple, then n is a multiple of multiple
        return a
    else:
        # Otherwise, we need to find a larger multiple
        return (n + 1) * multiple


def pad_image_to_size(image, target_width=224, target_height=224, fill_value=255):
    """将图像填充为目标宽度和高度，使用指定的填充值（默认为255）"""
    height, width = image.shape[:2]

    if height < target_height:
        pad_height = target_height - height
        pad_top = pad_height // 2
        pad_bottom = pad_height - pad_top
    else:
        pad_top = pad_bottom = 0

    if width < target_width:
        pad_width = target_width - width
        pad_left = pad_width // 2
        pad_right = pad_width - pad_left
    else:
        pad_left = pad_right = 0

    padded_image = np.pad(
        image,
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode="constant",
        constant_values=fill_value
    )
    return padded_image


def center_crop(image, crop_width, crop_height):
    height, width = image.shape[:2]

    # Calculate starting and ending points of crop region
    if width > crop_width:
        start_x = (width - crop_width) // 2
        end_x = start_x + crop_width
    else:
        start_x, end_x = 0, width
    if height > crop_height:
        start_y = (height - crop_height) // 2
        end_y = start_y + crop_height
    else:
        start_y, end_y = 0, height

    # Implement center crop using array slicing
    cropped_image = image[start_y:end_y, start_x:end_x]
    if cropped_image.shape[0] < crop_height or cropped_image.shape[1] < crop_width:
        cropped_image = pad_image_to_size(cropped_image, target_width=crop_width, target_height=crop_width,
                                          fill_value=255)

    return cropped_image


def stable_diffusion_inpainting(pipe, image, mask_image, prompt, steps=50, height=512, width=512,seed=2023, guidance_scale=7.5, strength=1.0):
    set_seed(int(seed))
    image_pil = Image.fromarray(image)
    mask_image_pil = Image.fromarray(mask_image).convert("L")
    # image and mask_image should be PIL images.
    # The mask structure is white for inpainting and black for keeping as is
    new_image = pipe(prompt=prompt, image=image_pil, mask_image=mask_image_pil,
                     height=height, width=width, num_inference_steps=steps,
                     guidance_scale=guidance_scale, strength=strength).images[0]

    return new_image


def read_image(image_path, max_size=512):
    create_crop_transforms(height=224, width=224)
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # crop image
    height, width = image.shape[:2]
    height = height if height < max_size else max_size
    width = width if width < max_size else max_size
    transform = create_crop_transforms(height=height, width=width)
    image = transform(image=image)["image"]
    # Process multiples of 8
    original_shape = image.shape
    new_height = find_nearest_multiple(original_shape[0], multiple=8)
    new_width = find_nearest_multiple(original_shape[1], multiple=8)
    new_image = np.zeros(shape=(new_height, new_width, 3), dtype=image.dtype)
    new_image[:original_shape[0], :original_shape[1]] = image
    mask_image = np.zeros_like(image)
    del transform
    del image
    gc.collect()
    return new_image, mask_image, original_shape


def func(image_path, save_path, crop_save_path, step=50, max_size=1024, strength=1.0):
    image, mask_image, original_shape = read_image(image_path, max_size)
    # print(image.shape, mask_image.shape, np.unique(mask_image))
    new_image = stable_diffusion_inpainting(pipe, image, mask_image, prompt='', steps=step,height=image.shape[0],width=image.shape[1],
                                            seed=2023, guidance_scale=7.5, strength=strength)
    # Restore to original size
    new_image = new_image.crop(box=(0, 0, original_shape[1], original_shape[0]))
    # Save results
    new_image.save(save_path)
    if not os.path.exists(crop_save_path):
        image = Image.fromarray(image).crop(box=(0, 0, original_shape[1], original_shape[0]))
        image.save(crop_save_path)

def split_list_into_parts(lst, num_parts):
        part_size = len(lst) // num_parts
        remainder = len(lst) % num_parts
        parts = [lst[i * part_size + min(i, remainder):(i + 1) * part_size + min(i + 1, remainder)] for i in range(num_parts)]
        return parts
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate images using Stable Diffusion with Textual Inversion.")
    parser.add_argument("--split", default=0, type=int, required=False, help="Index of the split for processing.")
    parser.add_argument("--strength", type=float, required=True, help="Index of the split for processing.")
    parser.add_argument("--nsplits", default=1, required=False, help="Index of the split for processing.")
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    strength = args.strength
    
    sd_model_names = ["/path/to/stable-diffusion-inpainting",
                    #   "stabilityai/stable-diffusion-2-inpainting",
                    #     "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
                        ]
    inpainting_dirs = ['full_inpainting_sdv1', 
    # 'full_inpainting_sdv2', 
    # 'full_inpainting_sdxl'
    ]


    for sd_model_name, inpainting_dir in zip(sd_model_names, inpainting_dirs):
        if 'xl' in sd_model_name:
            pipe = AutoPipelineForInpainting.from_pretrained(
                sd_model_name,
                torch_dtype=torch.float16,
                variant="fp16",
                safety_checker=None,
                requires_safety_checker=False,  # Disable safety checker
            )
            pipe.enable_xformers_memory_efficient_attention()
            # pipe.enable_model_cpu_offload()
            pipe = pipe.to(device)
        else:
            pipe = StableDiffusionInpaintPipeline.from_pretrained(
                sd_model_name,
                # revision="fp16",
                torch_dtype=torch.float16,
                safety_checker=None,
                requires_safety_checker=False,  # Disable safety checker
            )
            pipe.enable_xformers_memory_efficient_attention()
            # pipe.enable_model_cpu_offload()
            pipe = pipe.to(device)
            
        print(f"Load model successful:{sd_model_name}")

        failed_num = 0
        # Create "SDv1-DR", "SDv2-DR" and "SDXL-DR" from MSCOCO dataset
        for split in ['train']:
        # for split in ['train', 'val']:
            # source_root = f'/path/to/coco/{split}2017'
            # save_root_nocrop = f'/path/to/DRCT-2M/sd_rec_strength_{strength}/{os.path.basename(sd_model_name)}/{split}/nocrop/'
            # save_root_crop = f'/path/to/DRCT-2M/sd_rec_strength_{strength}/{os.path.basename(sd_model_name)}/{split}/crop'
            
            source_root = f'/path/to/GenImage/imagenet_ai_0419_sdv4/{split}/nature'
            save_root_nocrop = f'/path/to/DR/GenImage/sd_rec_strength_{strength}/{os.path.basename(sd_model_name)}/{split}/nature/nocrop/'
            save_root_crop = f'/path/to/DR/GenImage/sd_rec_strength_{strength}/{os.path.basename(sd_model_name)}/{split}/nature/crop'

            os.makedirs(save_root_nocrop, exist_ok=True)
            os.makedirs(save_root_crop, exist_ok=True)

            image_paths = glob.glob(os.path.join(source_root, '*.JPEG'))
            
            image_paths_this_split = split_list_into_parts(image_paths, args.nsplits)[args.split]
            
            for image_filename in image_paths_this_split:
                image_path = os.path.join(source_root, image_filename)
                image_name = os.path.basename(image_path).split('.')[0]
                save_path_nocrop = os.path.join(save_root_nocrop, image_name + '.png')
                save_path_crop = os.path.join(save_root_crop, image_name + '.png')
                
                # If both output files already exist, skip to save time
                if os.path.exists(save_path_nocrop) and os.path.exists(save_path_crop):
                    # Optional: Print skip information for progress confirmation
                    print(f"Skip existing: {image_name}")
                    continue

                os.makedirs(os.path.dirname(save_path_nocrop), exist_ok=True)
                os.makedirs(os.path.dirname(save_path_crop), exist_ok=True)
                try:
                    func(image_path=image_path, save_path=save_path_nocrop, crop_save_path=save_path_crop, step=50, max_size=1024, strength=strength)
                except Exception as e:
                    failed_num += 1
                    print(f'Failed to generate image in {image_path}: {e}')
