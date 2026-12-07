"""Read existing JSON and editable YAML configuration with identical semantics."""
import json
from pathlib import Path

import yaml


def read_document(path):
    path = Path(path)
    text = path.read_text(encoding='utf-8-sig')
    try:
        return yaml.safe_load(text) if path.suffix.lower() in ('.yaml', '.yml') else json.loads(text)
    except yaml.YAMLError as exc:
        raise ValueError('Invalid YAML in '+str(path)+': '+str(exc)) from exc


def write_document(path, data):
    path = Path(path)
    text = (yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
            if path.suffix.lower() in ('.yaml', '.yml') else
            json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)
