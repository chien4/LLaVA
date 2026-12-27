import json
import torch
from PIL import Image

from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path
from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)
from llava.conversation import conv_templates
from llava.utils import disable_torch_init

import warnings
warnings.filterwarnings("ignore")


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_user_text(prompt_template: str, detector_output: dict) -> str:
    """
    Replace placeholder {{DETECTOR_JSON}} in template.
    """
    det_str = json.dumps(detector_output, ensure_ascii=False, indent=2)
    return prompt_template.replace("{{DETECTOR_JSON}}", det_str)


def main():
    disable_torch_init()

    # ---- Paths ----
    model_path = "liuhaotian/llava-v1.5-7b"
    image_path = "oht_experiments/images/frame_0006.png"
    detector_json_path = "oht_experiments/detector_output_0006.json"
    prompt_path = "oht_experiments/prompts/oht_minimal.txt"

    # ---- Load detector output & prompt ----
    detector_output = load_json(detector_json_path)
    prompt_template = load_text(prompt_path)
    user_text = build_user_text(prompt_template, detector_output)

    # ---- Load model ----
    model_name = get_model_name_from_path(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, model_base=None, model_name=model_name, device=device
    )
    model.eval()

    # ---- Load image ----
    image = Image.open(image_path).convert("RGB")

    # ⚠️ 不建議 resize 成 2x（LLaVA 會自己 resize/center-crop 到固定尺寸）
    # image = image.resize((image.width*2, image.height*2))

    image_tensor = process_images([image], image_processor, model.config).to(
        device, dtype=model.dtype
    )

    # ---- Build conversation prompt ----
    conv = conv_templates["llava_v1"].copy()
    if getattr(model.config, "mm_use_im_start_end", False):
        user_msg = f"{DEFAULT_IM_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{DEFAULT_IM_END_TOKEN}\n{user_text}"
    else:
        user_msg = f"{DEFAULT_IMAGE_TOKEN}\n{user_text}"

    conv.append_message(conv.roles[0], user_msg)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(device)

    # ---- Generate ----
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            max_new_tokens=256,
            do_sample=False,  # 讓輸出更穩、可重現
        )

    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    ans = decoded.split("ASSISTANT:")[-1].strip() if "ASSISTANT:" in decoded else decoded.strip()
    print(ans)


if __name__ == "__main__":
    main()
