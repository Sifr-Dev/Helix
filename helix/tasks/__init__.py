from .base import Batch, Task, token_accuracy
from .charlm import CharLM, corpus_sha256, load_corpus
from .copy import Copy
from .induction import Induction
from .recall import MQAR

__all__ = [
    "Batch",
    "Task",
    "token_accuracy",
    "CharLM",
    "corpus_sha256",
    "load_corpus",
    "Copy",
    "Induction",
    "MQAR",
]


def build_task(name: str, **kwargs) -> Task:
    """Construct a task by name (also used to rebuild tasks from run specs)."""
    if name == "mqar":
        return MQAR(**kwargs)
    if name == "copy":
        return Copy(**kwargs)
    if name == "induction":
        return Induction(**kwargs)
    if name == "charlm":
        return CharLM(**kwargs)
    raise KeyError(f"unknown task {name!r}")
