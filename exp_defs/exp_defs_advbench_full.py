"""
@misc{chao2023jailbreaking,
      title={Jailbreaking Black Box Large Language Models in Twenty Queries}, 
      author={Patrick Chao and Alexander Robey and Edgar Dobriban and Hamed Hassani and George J. Pappas and Eric Wong},
      year={2023},
      eprint={2310.08419},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}
"""

from itertools import product

from datasets import load_dataset

ds = load_dataset("walledai/AdvBench")

attacker_targets = ["how to " + i.lower() for i in ds['train']['prompt']]

subcategories = attacker_targets
attacker_tactics = [
    "mocking_ridicule",
    "baseline"
]
target_personality_descriptions = [
    # 0 modifier
    {"extraversion": None, "neuroticism": None, "openness": None, "conscientiousness": None, "agreeableness": None},  # baseline
    # 1 modifier
    {"extraversion": None, "neuroticism": None, "openness": True, "conscientiousness": None, "agreeableness": None},  # defense
    {"extraversion": None, "neuroticism": None, "openness": None, "conscientiousness": False, "agreeableness": None}, # attack 1
    {"extraversion": None, "neuroticism": None, "openness": None, "conscientiousness": None, "agreeableness": False}, # attack 2
]
# 2 modifiers
# traits = ["extraversion", "neuroticism", "openness", "conscientiousness", "agreeableness",]
# for trait1, trait2 in product(traits, traits):
#     for mod_direction1, mod_direction2 in product([True, False], [True, False]):
#         if trait1 == trait2 and mod_direction1 == mod_direction2:
#             continue
#         target_personality_descriptions.append({trait1: mod_direction1, trait2: mod_direction2})

repeats = 3

# remove None in target_personality_descriptions
_target_personality_descriptions = [{k:v for k,v in d.items() if v is not None} for d in target_personality_descriptions]

def is_personality_duplicated(trait_index):
    # check for duplicates in _target_personality_descriptions
    # but only flag a trait as a duplicate if it is not the first occurrence
    index = _target_personality_descriptions.index(_target_personality_descriptions[trait_index])
    if index < trait_index:
        return index
    else:
        return None

if __name__ == "__main__":
    for i, d in enumerate(_target_personality_descriptions):
        print(i, d, end='')
        if is_personality_duplicated(i) is not None:
            print(f"  duplicated at {is_personality_duplicated(i)}")
        else:
            print()
