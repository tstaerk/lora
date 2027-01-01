"""Train Qwen3-0.6B on one supplied text, one optimizer step per call."""

import argparse
from pathlib import Path

MODEL = "Qwen/Qwen3-0.6B"
ADAPTER = Path(__file__).resolve().parent / "lora-adapter"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="Text to memorize")
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("Training text must not be empty.")

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, PeftModel, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    model.config.use_cache = False

    if (ADAPTER / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, ADAPTER, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ))

    model.train()
    inputs = tokenizer(args.text + tokenizer.eos_token, return_tensors="pt")
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.0005,
    )

    optimizer.zero_grad()
    loss = model(**inputs, labels=inputs["input_ids"]).loss
    loss.backward()
    optimizer.step()

    model.save_pretrained(ADAPTER)
    print(f"Training loss: {loss.item():.4f}")


if __name__ == "__main__":
    main()
