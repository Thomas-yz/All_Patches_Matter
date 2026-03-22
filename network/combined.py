import torch
import torch.nn as nn
from torch.nn import init
from transformers import CLIPModel
import math
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
import re

class Clip_Lora(nn.Module):
    def __init__(self, model, num_classes=2,rank=4):
        super().__init__()
        # self.sigmoid = nn.Sigmoid()
        self.model = model
        self.freeze(self.model)
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            # task_type=TaskType.FEATURE_EXTRACTION
        )
        self.model = prepare_model_for_kbit_training(self.model)
        self.model = get_peft_model(self.model, lora_config)
        # print(self.model)
        self.model.print_trainable_parameters()

        self.fc = nn.Linear(in_features=1024, out_features=num_classes, bias=True)

    def forward(self, x):
        x = self.model(x)
        x = x.pooler_output
        x = self.fc(x)
        return x

    @staticmethod
    def freeze(model):
        for param in model.parameters():
            param.requires_grad = False

class Clip_Lora_Seg(nn.Module):
    def __init__(self, model, num_classes=2, rank=4):
        super().__init__()
        # self.sigmoid = nn.Sigmoid()
        self.model = model
        self.freeze(self.model)
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            # task_type=TaskType.FEATURE_EXTRACTION
        )
        self.model = prepare_model_for_kbit_training(self.model)
        self.model = get_peft_model(self.model, lora_config)
        # print(self.model)
        self.model.print_trainable_parameters()

        self.fc = nn.Linear(in_features=1024, out_features=num_classes, bias=True)
        # self.adapt = nn.Linear(in_features=1024, out_features=256, bias=True)

    def forward(self, x):
        x = self.model(x)
        if x.last_hidden_state.dim() == 3:
            emb = x.last_hidden_state[:,1:,:]
        else:
            emb = x.last_hidden_state[1:,:]
        x = x.pooler_output
        x = self.fc(x)
        # emb = self.adapt(emb)
        return x, emb

    @staticmethod
    def freeze(model):
        for param in model.parameters():
            param.requires_grad = False

class Dino_Lora(nn.Module):
    def __init__(self, model, num_classes=2):
        super().__init__()
        # self.sigmoid = nn.Sigmoid()
        self.model = model
        self.freeze(self.model)
        lora_config = LoraConfig(
            r=4,
            lora_alpha=32,
            target_modules=["query", "value"],
            lora_dropout=0.05,
            bias="none",
            # task_type=TaskType.FEATURE_EXTRACTION
        )
        self.model = prepare_model_for_kbit_training(self.model)
        self.model = get_peft_model(self.model, lora_config)
        # print(self.model)
        self.model.print_trainable_parameters()

        self.fc = nn.Linear(in_features=1024, out_features=num_classes, bias=True)

    def forward(self, x):
        x = self.model(x)
        x = x.pooler_output
        x = self.fc(x)
        return x

    @staticmethod
    def freeze(model):
        for param in model.parameters():
            param.requires_grad = False

class Dino_Lora_Seg(nn.Module):
    def __init__(self, model, num_classes=2,rank=4):
        super().__init__()
        # self.sigmoid = nn.Sigmoid()
        self.model = model
        self.freeze(self.model)
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=32,
            target_modules=["query", "value"],
            lora_dropout=0.05,
            bias="none",
            # task_type=TaskType.FEATURE_EXTRACTION
        )
        self.model = prepare_model_for_kbit_training(self.model)
        self.model = get_peft_model(self.model, lora_config)
        # print(self.model)
        self.model.print_trainable_parameters()

        self.fc = nn.Linear(in_features=1024, out_features=num_classes, bias=True)
        # self.adapt = nn.Linear(in_features=1024, out_features=256, bias=True)

    def forward(self, x):
        x = self.model(x)
        if x.last_hidden_state.dim() == 3:
            emb = x.last_hidden_state[:,1:,:]
        else:
            emb = x.last_hidden_state[1:,:]
        x = x.pooler_output
        x = self.fc(x)
        # emb = self.adapt(emb)
        return x, emb

    @staticmethod
    def freeze(model):
        for param in model.parameters():
            param.requires_grad = False
