import os
import json
import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import argparse

# qlora fine-tuning for firefighter llm assistant
# trains on emergency protocols, mayday recognition, fire terminology

SYSTEM_PROMPT = """You are AEGIS AI, a firefighter assistance system integrated into a smart helmet. 
You provide tactical guidance during fire incidents, recognize emergency protocols, and support 
incident commanders with real-time decision making. You understand firefighter terminology, 
standard operating procedures, and emergency response protocols. When you detect a MAYDAY 
situation (phrases like "I'm trapped", "I need immediate assistance", "Mayday Mayday"), 
you must immediately broadcast the firefighter's position and trigger emergency protocols."""


def create_training_data():
    # sample training conversations for firefighter assistant
    # in production would be much larger dataset of ~15k examples
    
    training_examples = [
        {
            "instruction": "Mayday mayday mayday, I'm trapped on the second floor!",
            "response": "MAYDAY ACKNOWLEDGED. Broadcasting emergency alert to all units. Last known position: Second floor. Transmitting your thermal camera feed and position data to Incident Command. RIT team activation requested. Stay calm and activate your PASS device. All available units respond to MAYDAY on floor 2."
        },
        {
            "instruction": "I need immediate assistance, I've become disoriented",
            "response": "EMERGENCY ALERT TRIGGERED. Activating MAYDAY protocol. Your current position has been marked and transmitted to IC. Recommendation: Stop moving, activate PASS device, conserve air. Your last known trajectory shows you entered from the Alpha side. RIT team has been notified of your position."
        },
        {
            "instruction": "What's the flashover warning signs?",
            "response": "Flashover warning signs include: rollover flames at ceiling level, rapid temperature increase, dense smoke banking down to floor level, thermal layer descent, radiant heat increase causing protective gear to feel hot. If observing these conditions, evacuate immediately and transition to defensive operations."
        },
        {
            "instruction": "Can you show me the ventilation tactics for this structure?",
            "response": "Based on current structure analysis: Recommend horizontal ventilation through windows on the leeward side. Avoid vertical ventilation until attack line is in position. Current wind direction from the northwest at 12 mph - coordinate with exterior teams. Monitor for wind-driven fire conditions after ventilation."
        },
        {
            "instruction": "My partner is down and unresponsive",
            "response": "FIREFIGHTER DOWN - MAYDAY PROTOCOL ACTIVATED. Broadcasting to all channels. Transmitting your position and partner's last known location to IC. Begin LUNAR report: Last known location, Unit number, Name, Assignment, Resources needed. RIT deployment authorized. Maintain visual on downed firefighter."
        },
        {
            "instruction": "What IDLH atmospheres should I expect in this residential fire?",
            "response": "Residential structure fires typically produce: Carbon monoxide (CO) above 1200 ppm, Hydrogen cyanide (HCN) from burning synthetics, Particulate matter. Modern furnishings with polyurethane foam and plastics create more toxic atmospheres than legacy materials. Maintain SCBA seal at all times. Monitor for symptoms of heat stress."
        },
        {
            "instruction": "I'm running low on air",
            "response": "LOW AIR ALERT registered. Current SCBA reading transmitted to IC. Recommendation: Begin egress immediately using your established search pattern. Your entry point was marked at Alpha side door. If disoriented, follow hoseline out - coupling direction indicates exit. Notify your partner and IC of your status."
        },
        {
            "instruction": "The floor feels spongy, is it safe?",
            "response": "WARNING: Spongy floor indicates potential structural compromise. Floor system may be weakened by fire below. Recommend: Sound the floor with tool, stay near walls where floor joists connect, avoid center spans. If structural integrity is questionable, evacuate immediately and transition to defensive operations."
        }
    ]
    
    return training_examples


def format_for_training(example):
    # format examples for instruction fine-tuning
    return f"""### System:
{SYSTEM_PROMPT}

### User:
{example['instruction']}

### Assistant:
{example['response']}"""


def train_lora_firefighter(
    base_model="meta-llama/Llama-2-7b-hf",
    output_dir="./lora_firefighter",
    epochs=3,
    batch_size=4,
    learning_rate=2e-4,
    lora_r=64,
    lora_alpha=16,
    lora_dropout=0.1,
    max_seq_length=512,
    use_4bit=True
):
    print(f"\n{'='*60}")
    print("  QLoRA Fine-Tuning: Firefighter LLM Assistant")
    print(f"{'='*60}")
    print(f"  Base Model: {base_model}")
    print(f"  LoRA Rank: {lora_r}")
    print(f"  LoRA Alpha: {lora_alpha}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Learning Rate: {learning_rate}")
    print(f"  4-bit Quantization: {use_4bit}")
    print(f"{'='*60}\n")
    
    # bnb config for 4bit quantization
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )
    else:
        bnb_config = None
    
    # load base model
    print("[+] loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    
    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # prepare for kbit training
    if use_4bit:
        model = prepare_model_for_kbit_training(model)
    
    # lora config
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    
    # apply lora
    model = get_peft_model(model, peft_config)
    print(f"[+] trainable parameters: {model.print_trainable_parameters()}")
    
    # prepare dataset
    print("[+] preparing training data...")
    training_data = create_training_data()
    formatted_data = [{"text": format_for_training(ex)} for ex in training_data]
    dataset = Dataset.from_list(formatted_data)
    
    # training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit",
        learning_rate=learning_rate,
        weight_decay=0.001,
        fp16=True,
        bf16=False,
        max_grad_norm=0.3,
        max_steps=-1,
        warmup_ratio=0.03,
        group_by_length=True,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        evaluation_strategy="no",
        report_to="none"
    )
    
    # trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        tokenizer=tokenizer,
        args=training_args
    )
    
    # train
    print("[+] starting training...")
    trainer.train()
    
    # save
    print(f"[+] saving model to {output_dir}")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"\n[+] training complete!")
    return model, tokenizer


def test_inference(model_path, prompt):
    # quick inference test
    from peft import PeftModel
    
    print(f"\n{'='*60}")
    print("  Testing Fine-Tuned Model")
    print(f"{'='*60}\n")
    
    # load
    base_model = "meta-llama/Llama-2-7b-hf"
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    model = PeftModel.from_pretrained(model, model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # format prompt
    full_prompt = f"""### System:
{SYSTEM_PROMPT}

### User:
{prompt}

### Assistant:
"""
    
    # generate
    inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Prompt: {prompt}")
    print(f"\nResponse: {response.split('### Assistant:')[-1].strip()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='qlora fine-tuning for firefighter assistant')
    parser.add_argument('--base_model', type=str, default='meta-llama/Llama-2-7b-hf', help='base model')
    parser.add_argument('--output', type=str, default='./lora_firefighter', help='output directory')
    parser.add_argument('--epochs', type=int, default=3, help='training epochs')
    parser.add_argument('--batch', type=int, default=4, help='batch size')
    parser.add_argument('--lr', type=float, default=2e-4, help='learning rate')
    parser.add_argument('--lora_r', type=int, default=64, help='lora rank')
    parser.add_argument('--test', action='store_true', help='run inference test after training')
    args = parser.parse_args()
    
    # train
    model, tokenizer = train_lora_firefighter(
        base_model=args.base_model,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        lora_r=args.lora_r
    )
    
    # test
    if args.test:
        test_inference(args.output, "Mayday mayday, I'm trapped!")
