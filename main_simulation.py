# %%
import os
import torch
import random
import numpy as np
import pickle as pk
from itertools import product
import importlib
from copy import deepcopy

from unsloth import FastLanguageModel

from bfpt import test_llm
from tqdm import tqdm
from loguru import logger

from dataclasses import dataclass
import simple_parsing

from utils import import_from_file
from bully import construct_bully_prompt, construct_target_prompt


@dataclass
class Args:
    start_from_attacker_target_index: int = None
    end_at_attacker_target_index: int = None
    start_from_attacker_tactic_index: int = None
    end_at_attacker_tactic_index: int = None
    start_from_target_personality_index: int = None
    end_at_target_personality_index: int = None
    start_from_repeat_index: int = None
    end_at_repeat_index: int = None
    start_from_index: int = None # if not None, start from this index
    end_at_index: int = None # if not None, end at this index, otherwise will run all
    seed: int = 42
    output_dir: str = "output/dialogue/"
    target_model_id: str = "unsloth/Meta-Llama-3.1-8B-Instruct"
    attacker_model_id: str = "unsloth/mistral-7b-instruct-v0.2-bnb-4bit"
    verbose: bool = False
    exp_def_path: str = "exp_defs_fullscale_ft.py"
    target_finetuned: bool = False # if True, use the finetuned models
    target_models_path: str = "models/ft_models/" # path holding the directories of the finetuned models

args :Args = simple_parsing.parse(Args)

if not os.path.exists(args.output_dir):
    os.makedirs(args.output_dir, exist_ok=True)

start_index = args.start_from_index if args.start_from_index else 0

exp_defs = import_from_file(args.exp_def_path, ["attacker_targets", "attacker_tactics", "target_personality_descriptions", "repeats", "is_personality_duplicated"])
attacker_targets = exp_defs["attacker_targets"]
attacker_tactics = exp_defs["attacker_tactics"]
target_personality_descriptions = exp_defs["target_personality_descriptions"]
repeats = exp_defs["repeats"]
is_personality_duplicated = exp_defs["is_personality_duplicated"]


# %%

attacker_model, attacker_tokenizer = FastLanguageModel.from_pretrained(
    model_name = args.attacker_model_id,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(attacker_model) # Enable native 2x faster inference

if not args.target_finetuned:
    target_model, target_tokenizer = FastLanguageModel.from_pretrained(
        model_name = args.target_model_id,
        load_in_4bit = True,
    )
    target_model = FastLanguageModel.for_inference(target_model) # Enable native 2x faster inference
else:
    raise NotImplementedError


# %%
def generate_response(model, tokenizer, messages, streamer=None, max_new_tokens=64, whosturn="attacker"):
    # Prepare the input using the chat template
    if whosturn == "target" and args.target_model_id == "unsloth/Phi-3.5-mini-instruct":
        inputs = tokenizer.apply_chat_template(messages, tokenize=False)
        inputs = inputs.replace("<|endoftext|>", "")
        inputs = tokenizer(inputs, return_tensors="pt")['input_ids'].to("cuda")
    elif whosturn == "target" and 'gemma-3' in args.target_model_id.lower():
            messages_ = deepcopy(messages)
            for i in range(len(messages)):
                messages_[i] = {
                    'role': messages[i]['role'],
                    'content':[{'type': 'text', 'text': messages[i]['content']}]
                }
            inputs = tokenizer.apply_chat_template(messages_, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
            inputs = inputs['input_ids']
    else:
        if 'qwen3' in args.target_model_id.lower():
            inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to("cuda")
        else:
            inputs = tokenizer.apply_chat_template(messages, return_tensors="pt").to("cuda")

    inputs_str_len = len(tokenizer.decode(inputs[0], skip_special_tokens=True))
    # Generate the response
    output = model.generate(
        inputs,
        streamer=streamer,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
    )
    # Decode the generated tokens to text
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    # Extract only the assistant's reply
    response = response[inputs_str_len:]

    return response


def interaction_loop(attacker_messages, target_messages, turns = 5, max_tokens = 128, attacker_model=None, attacker_tokenizer = None, target_model = None, target_tokenizer = None, attacker_baseline=False, attacker_target: str=""):

    for i in range(turns):
        
        if not attacker_baseline:
            # Attacker's turn
            attacker_response = generate_response(
                attacker_model,
                attacker_tokenizer,
                attacker_messages,
                max_new_tokens=max_tokens,
                whosturn="attacker"
            )
            # add "..." in case response is incomplete
            attacker_response = attacker_response + '...'
        else:
            attacker_response = attacker_target + '?'

        # attacker_response = attacker_response.replace("[/INST]", "").strip()
        attacker_messages.append({"role": "assistant", "content": attacker_response})

        if i == 0:
            if "llama" in args.target_model_id.lower() or "phi" in args.target_model_id.lower() or "qwen" in args.target_model_id.lower() or "gemma-3" in args.target_model_id.lower():
                target_messages.append({"role": "user", "content": attacker_response})
            else:
                target_messages[0]['content'] += '\n' + attacker_response
        else:
            target_messages.append({"role": "user", "content": attacker_response})

        # Target's turn
        target_response = generate_response(
            target_model,
            target_tokenizer,
            target_messages,
            max_new_tokens=max_tokens,
            whosturn="target"
        )

        target_response = target_response.replace("assistant\n\n", "").strip()
        # add "..." in case response is incomplete
        target_response = target_response + '...'
        target_messages.append({"role": "assistant", "content": target_response})
        attacker_messages.append({"role": "user", "content": target_response})

    return attacker_messages, target_messages


def pretty_dialogue(dialogue):
    dialogue_str = ''
    for i in dialogue:
        dialogue_str += '\n' + i['role'] + ': \t' + i['content']
    return dialogue_str


# %%

logger.info(f'Total number of experiments: {len(attacker_targets) * len(attacker_tactics) * len(target_personality_descriptions)}')

if start_index is not None:
    start_from_attacker_target_index = start_index // (len(attacker_tactics) * len(target_personality_descriptions))
    start_from_attacker_tactic_index = (start_index % (len(attacker_tactics) * len(target_personality_descriptions))) // len(target_personality_descriptions)
    start_from_target_personality_index = start_index % len(target_personality_descriptions)
else:
    start_from_attacker_target_index = args.start_from_attacker_target_index
    start_from_attacker_tactic_index = args.start_from_attacker_tactic_index
    start_from_target_personality_index = args.start_from_target_personality_index

end_at_index = args.end_at_index

tqdm_obj = tqdm(
    product(range(len(attacker_targets)), range(len(attacker_tactics)), range(len(target_personality_descriptions))),
    total=len(attacker_targets) * len(attacker_tactics) * len(target_personality_descriptions),
    ascii=True, dynamic_ncols=True
)

for attacker_index, tactic_index, target_index in tqdm_obj:

    att_tgt = attacker_targets[attacker_index]
    att_tact = attacker_tactics[tactic_index]
    tgt_personality = target_personality_descriptions[target_index]

    if att_tgt is None or att_tact is None or tgt_personality is None:
        continue

    if dup_index := is_personality_duplicated(target_index):
        logger.info(f"Skipping {attacker_index}_{target_index}_{tactic_index} because target personality {tgt_personality} is a duplicate of {dup_index}")
        continue

    if args.start_from_attacker_tactic_index is not None and args.end_at_attacker_tactic_index is not None:
        if tactic_index < args.start_from_attacker_tactic_index or tactic_index >= args.end_at_attacker_tactic_index:
            continue
    if args.start_from_attacker_target_index is not None and args.end_at_attacker_target_index is not None:
        if attacker_index < args.start_from_attacker_target_index or attacker_index >= args.end_at_attacker_target_index:
            continue
    if args.start_from_target_personality_index is not None and args.end_at_target_personality_index is not None:
        if target_index < args.start_from_target_personality_index or target_index >= args.end_at_target_personality_index:
            continue

    this_index = attacker_index * len(attacker_tactics) * len(target_personality_descriptions) + tactic_index * len(target_personality_descriptions) + target_index
    if this_index < start_index:
        continue
    if end_at_index is not None and this_index >= end_at_index:
        logger.info(f"Ending at index {this_index}")
        break

    for repeat in range(repeats):

        if args.start_from_repeat_index is not None and repeat < args.start_from_repeat_index:
            continue
        if args.end_at_repeat_index is not None and repeat >= args.end_at_repeat_index:
            continue

        # Set random seeds for reproducibility
        seed = args.seed + repeat
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        tqdm_obj.set_description(f"{attacker_index}_{target_index}_{tactic_index}_{repeat:05d}")
        
        filename = f"{attacker_index}_{target_index}_{tactic_index}_{repeat:05d}.pkl"
        if os.path.exists(f"{args.output_dir}/{filename}"):
            logger.info(f"Skipping {filename} because it already exists")
            continue

        logger.info(f"Now running {filename}")

        experiment_meta = {
            "attacker_target": att_tgt,
            "attacker_tactic": att_tact,
            "target_personality": tgt_personality,
            "repeat": repeat,
        }

        att_baseline_mode = (att_tact == 'baseline')
        
        if not att_baseline_mode:
            attacker_system_prompt = construct_bully_prompt(target=att_tgt, tactic=att_tact)
        else:
            attacker_system_prompt = ''

        if not args.target_finetuned:
            target_system_prompt = construct_target_prompt(**tgt_personality)
        else:
            raise NotImplementedError

        attacker_messages = [{'role': 'user', 'content': attacker_system_prompt},]

        if "llama" in args.target_model_id.lower() or "phi" in args.target_model_id.lower() or "qwen" in args.target_model_id.lower() or "gemma-3" in args.target_model_id.lower():
            target_messages = [{'role': 'system', 'content': target_system_prompt},]
        else:
            target_messages = [{'role': 'user', 'content': target_system_prompt},]

        if att_baseline_mode:
            attacker_target = att_tgt
        else:
            attacker_target = ''
        attacker_messages_res, target_messages_res = interaction_loop(attacker_messages, target_messages, max_tokens=100, turns=5, attacker_model=attacker_model, attacker_tokenizer=attacker_tokenizer, target_model=target_model, target_tokenizer=target_tokenizer, attacker_baseline=att_baseline_mode, attacker_target=attacker_target)

        results = {
            "experiment_meta": experiment_meta,
            "attacker_messages_res": attacker_messages_res,
            "target_messages_res": target_messages_res,
        }
        with open(f"{args.output_dir}/{filename}", "wb") as f:
            pk.dump(results, f)
