import torch
from PIL import Image

from llava.model.builder import load_pretrained_model
from llava.mm_utils import (
    process_images,
    tokenizer_image_token,
    get_model_name_from_path,
    KeywordsStoppingCriteria,
)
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


def main():
    disable_torch_init()

    model_path = "liuhaotian/llava-v1.5-7b"
    model_name = get_model_name_from_path(model_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, model_base=None, model_name=model_name, device=device
    )
    model.eval()

    # ---- Load image ----
    image_path = "oht_experiments/images/frame_0004.png"  # <<< 改這裡
    image = Image.open(image_path).convert("RGB")
    image = image.resize((image.width*2, image.height*2))

    image_tensor = process_images([image], image_processor, model.config).to(
        device, dtype=model.dtype
    )

    # # ---- Build prompt with conversation template ----
    # with open("oht_experiments/prompts/oht_minimal.txt", "r", encoding="utf-8") as f:
    #     user_text = f.read()

    user_text = """
        Answer with only "Yes: <bay_id>" or "No". 
        If there is any visible queue pattern, answer "Yes". Otherwise answer "No".

        If answering "Yes", <bay_id> is one or multiple bay numbers selected from: 1,2,3,4,5,6
        """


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

    # ---- Generate (with diagnostics) ----
    output_ids = model.generate(
        input_ids,
        images=image_tensor,
        max_new_tokens=16,
        do_sample=True,
        temperature=0.1,
        top_p=0.9,
    )
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    ans = decoded.split("ASSISTANT:")[-1].strip() if "ASSISTANT:" in decoded else decoded.strip()
    print(ans)

if __name__ == "__main__":
    main()
