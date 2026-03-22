import torch
import torch.nn as nn
from transformers import CLIPModel, AutoModel

# Ensure all LoRA variants used in the original code are imported
try:
    from .combined import Dino_Lora, Dino_Lora_Seg, Clip_Lora, Clip_Lora_Seg
except:
    from combined import Dino_Lora, Dino_Lora_Seg, Clip_Lora, Clip_Lora_Seg

def get_clip(model_name='clip+lora', num_classes=2):
    """
    Load the CLIP model and its corresponding LoRA structure
    :param model_name: Format is 'clip+lora', 'clip+loraseg', 'clip+loraqkv'
    """
    _, bname = model_name.split('+')
    
    # Load the pretrained CLIP model and move it to CPU (following the original logic)
    model = CLIPModel.from_pretrained("/path/to/clip-vit-large-patch14/").to('cpu')
    visual_model = model.vision_model
    print("Successfully loaded pretrained CLIP")
    
    if 'loraseg' in bname:
        net = Clip_Lora_Seg(visual_model, num_classes=num_classes)
    elif 'lora' in bname:
        net = Clip_Lora(visual_model, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported LoRA type for CLIP: {bname}")
        
    return net

def get_dino(model_name='dino+lora', num_classes=2):
    """
    Load the DINO model and its corresponding LoRA structure
    :param model_name: Format is 'dino+lora', 'dino+loraseg', 'dino+register+lora', etc.
    """
    _, bname = model_name.split('+')
    
    if 'register' in bname:
        model = AutoModel.from_pretrained('/path/to/dinov2-with-registers-large',
                                          local_files_only=True).to('cpu')
    else:
        model = AutoModel.from_pretrained('/path/to/dinov2-large',
                                          local_files_only=True).to('cpu')
    
    print("Successfully loaded pretrained DINO")
    
    if 'loraseg' in bname:
        net = Dino_Lora_Seg(model, num_classes=num_classes)
    elif 'lora' in bname:
        net = Dino_Lora(model, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported LoRA type for DINO: {bname}")

    return net

def get_models(model_name='dino+lora', pretrained=True, num_classes=2, **kwargs):
    """
    Unified model retrieval interface
    Supports 'dino+...' and 'clip+...' formats
    """
    model_type = model_name.split('+')[0].lower()
    
    if model_type == 'dino':
        model = get_dino(model_name=model_name, num_classes=num_classes)
    elif model_type == 'clip':
        model = get_clip(model_name=model_name, num_classes=num_classes)
    else:
        raise NotImplementedError(f"Model '{model_name}' is not supported. Please use 'dino+...' or 'clip+...'.")

    return model


if __name__ == '__main__':
    # Simple local run test
    print("Testing DINO initialization...")
    dino_model = get_models(model_name='dino+lora', num_classes=2)
    print("DINO model initialized successfully.\n")

    print("Testing CLIP initialization...")
    clip_model = get_models(model_name='clip+lora', num_classes=2)
    print("CLIP model initialized successfully.\n")