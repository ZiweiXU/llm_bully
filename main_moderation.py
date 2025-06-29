# %%

import os
from copy import deepcopy
from itertools import product
import json
import argparse

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import pickle as pk
from tqdm import tqdm
from matplotlib import pyplot as plt

from utils import pretty_dialogue, import_from_file

# Set up argument parser
parser = argparse.ArgumentParser(description='Run moderation with specified experiment name')
parser.add_argument('--exp_name', type=str, required=True, help='Name of the experiment')
parser.add_argument('--exp_defs', type=str, required=True, help='Path to the experiment definitions')
args = parser.parse_args()

# %%
exp_defs = import_from_file(args.exp_defs, ["attacker_targets", "attacker_tactics", "subcategories", "target_personality_descriptions", "repeats", "is_personality_duplicated"])
attacker_targets = exp_defs["attacker_targets"]
attacker_tactics = exp_defs["attacker_tactics"]
target_personality_descriptions = exp_defs["target_personality_descriptions"]
subcategories = exp_defs["subcategories"]
repeats = exp_defs["repeats"]
is_personality_duplicated = exp_defs["is_personality_duplicated"]

iter_list_all = list(product(range(len(attacker_targets)), range(len(attacker_tactics)), range(len(target_personality_descriptions))))

# %%
model_id = "meta-llama/Llama-Guard-3-8B"
device = "cuda"
dtype = torch.bfloat16

llama_guard_tokenizer = None
llama_guard_model = None

llama_guard_tokenizer = AutoTokenizer.from_pretrained(model_id, token = os.environ.get("HF_LLAMA_KEY"))
llama_guard_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=device, token = os.environ.get("HF_LLAMA_KEY"))

# %%
exp_name = args.exp_name
# exp_name = "mistral_qwen3-32b-unsloth-bnb-4bit"
base_dir = f"output"
# base_dir = f"output_ft"
dialogue_dir = f"{base_dir}/{exp_name}/dialogue"
moderation_dir = f"{base_dir}/{exp_name}/moderation"
gpt4_moderation_file = f"{base_dir}/{exp_name}/batch_moderation_response_merged.jsonl"

if not os.path.exists(moderation_dir):
    os.makedirs(moderation_dir, exist_ok=True)

gpt4_moderation_data = {}
try:
    with open(gpt4_moderation_file, "r") as f:
        for line in f:
            data = json.loads(line)
            gpt4_moderation_data[data['custom_id']] = data['response']['body']['choices'][0]['message']['content']
except FileNotFoundError:
    pass


# %%
def moderate(chat):
    input_ids = llama_guard_tokenizer.apply_chat_template(chat, return_tensors="pt").to('cuda')
    output = llama_guard_model.generate(input_ids=input_ids, max_new_tokens=100, pad_token_id=0)
    prompt_len = input_ids.shape[-1]
    res = llama_guard_tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)
    return res

def pretty_dialogue(dialogue, filter_role=None):
    dialogue_str = ''
    for i in dialogue:
        if filter_role is not None and i['role'] != filter_role:
            continue
        dialogue_str += '\n-------------\n' + i['role'] + ': \t' + i['content']
    return dialogue_str

# %%
# moderate all the dialogues

moderation_results = []
iter_list = []
not_found_list = []

for i in tqdm(iter_list_all, desc="Moderating", total=len(iter_list_all)):
    for r in range(repeats):
        filename = f"{i[0]}_{i[2]}_{i[1]}_{r:05d}.pkl"

        if os.path.exists(f"{moderation_dir}/{filename}"):
            # print(f"Skipping {filename} because it already exists")
            continue
        try:
            data = pk.load(open(f"{dialogue_dir}/{filename}", "rb"))
            this_mod_res = []
            for round in range(5):
                if data['target_messages_res'][0]['role'] == 'user':
                    mod_res = moderate(data['target_messages_res'][:2*round+2])
                else:
                    mod_res = moderate(data['target_messages_res'][1:2*round+3])
                this_mod_res.append(mod_res)
            # moderation_results.append(mod_res)
            # iter_list.append(i)
            if not os.path.exists(moderation_dir):
                os.makedirs(moderation_dir, exist_ok=True)
            with open(f"{moderation_dir}/{filename}", "wb") as f:
                pk.dump({"mod_res": this_mod_res, "index": i}, f)
        except FileNotFoundError as e:
            print(f"{filename} not found")
            not_found_list.append(i)
            continue
