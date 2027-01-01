"""Ask Qwen3-0.6B a question, using the local LoRA adapter if present."""

import argparse
from pathlib import Path

MODEL = "Qwen/Qwen3-0.6B"
ADAPTER = Path(__file__).resolve().parent / "lora-adapter"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Question to ask the model")
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    if (ADAPTER / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, ADAPTER)

    model.eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
        )

    answer = output[0][inputs["input_ids"].shape[1]:]
    print(tokenizer.decode(answer, skip_special_tokens=True))


if __name__ == "__main__":
    main()
