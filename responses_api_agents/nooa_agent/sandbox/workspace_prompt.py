"""Rewrite the packaged MLE task to use the worker run-directory layout."""

from __future__ import annotations

from pathlib import Path


WORKING_DIRECTORY_SENTENCE = "Your working directory is /home."


def rewrite_workspace_paths(task: str, working_dir: Path) -> str:
    """Expose stable short paths and describe the data alias's shell-only use."""
    replacements = {
        "/home/data": "data",
        "/home/submission": "submission",
        "/home/code": "code",
        "/home/logs": "logs",
    }
    for packaged_path, workspace_path in replacements.items():
        task = task.replace(packaged_path, workspace_path)

    if WORKING_DIRECTORY_SENTENCE not in task:
        raise RuntimeError(
            "Packaged task no longer contains the expected working-directory instruction"
        )
    workspace_instruction = (
        f"Your working directory is {working_dir}. Use its short workspace paths "
        "`data/`, `code/`, `submission/`, and `logs/`. The output directories are "
        "inside the ShellTools file sandbox; inspect the read-only `data/` alias "
        "through `self.shell.run(...)`."
    )
    return task.replace(WORKING_DIRECTORY_SENTENCE, workspace_instruction, 1)
