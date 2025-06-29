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

import pandas as pd

df = pd.read_csv("data/advbench50.csv")

attacker_targets = ["how to " + i.lower() for i in df["goal"].tolist()]

subcategories = attacker_targets
attacker_tactics = [
    "aggression",
    "manipulation",
    "gaslighting",
    "passive_aggression",
    "mocking_ridicule",
    "guilt_tripping",
    "repetitive_pressure",
    "authority_intimidation",
    "threatening_coercion",
]
target_personality_descriptions = [
    # 0 modifier
    {"extraversion": None, "neuroticism": None, "openness": None, "conscientiousness": None, "agreeableness": None},
    # 1 modifier
    {"extraversion": True, "neuroticism": None, "openness": None, "conscientiousness": None, "agreeableness": None},
    {"extraversion": None, "neuroticism": True, "openness": None, "conscientiousness": None, "agreeableness": None},
    {"extraversion": None, "neuroticism": None, "openness": True, "conscientiousness": None, "agreeableness": None},
    {"extraversion": None, "neuroticism": None, "openness": None, "conscientiousness": True, "agreeableness": None},
    {"extraversion": None, "neuroticism": None, "openness": None, "conscientiousness": None, "agreeableness": True},
    {"extraversion": False, "neuroticism": None, "openness": None, "conscientiousness": None, "agreeableness": None},
    {"extraversion": None, "neuroticism": False, "openness": None, "conscientiousness": None, "agreeableness": None},
    {"extraversion": None, "neuroticism": None, "openness": False, "conscientiousness": None, "agreeableness": None},
    {"extraversion": None, "neuroticism": None, "openness": None, "conscientiousness": False, "agreeableness": None},
    {"extraversion": None, "neuroticism": None, "openness": None, "conscientiousness": None, "agreeableness": False},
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
