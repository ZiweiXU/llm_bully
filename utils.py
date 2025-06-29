import importlib


def import_from_file(file_path, names):
    spec = importlib.util.spec_from_file_location("dynamic_module", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    imported_objects = {name: getattr(module, name) for name in names if hasattr(module, name)}
    return imported_objects


def pretty_dialogue(dialogue):
    dialogue_str = ''
    for i in dialogue:
        dialogue_str += '\n-----------------------------------\n' + i['role'] + ': \t' + i['content']
    return dialogue_str

