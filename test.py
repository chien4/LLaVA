import torch
from PIL import Image
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init

disable_torch_init()

model_path = "liuhaotian/llava-v1.5-7b"
model_base = None

tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path, model_base, model_name="llava"
)

print("Model loaded on:", next(model.parameters()).device)
