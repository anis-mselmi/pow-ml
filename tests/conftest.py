import importlib.util

collect_ignore: list[str] = []

if any(importlib.util.find_spec(m) is None for m in ("sqlalchemy", "pyarrow")):
    collect_ignore.append("test_data_phase2.py")

if any(importlib.util.find_spec(m) is None for m in ("torch", "sklearn")):
    collect_ignore.extend(["test_skill_irt.py", "test_serve.py"])

if any(importlib.util.find_spec(m) is None for m in ("torch", "sentence_transformers")):
    collect_ignore.append("test_embed.py")
