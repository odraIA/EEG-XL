"""ds004408 entry point for the supervised baseline of d'Ascoli et al.

Same pipeline as scripts.evaluate_ds004408_word_classification (dataset,
split, vocabulary, report); only the training loop is swapped for the one in
brainstorm.dascoli_baseline.
"""

from __future__ import annotations

import sys
from typing import Any

from brainstorm.dascoli_baseline import dascoli_train_and_evaluate
from scripts import evaluate_ds004408_word_classification as ds004408


def _install_baseline(evaluator_module: Any) -> None:
    evaluator_module.train_and_evaluate = dascoli_train_and_evaluate


def main() -> Any:
    ds004408.install_optimized_word_finetuning = _install_baseline
    if not any(
        argument == "--config-name" or argument.startswith("--config-name=")
        for argument in sys.argv[1:]
    ):
        sys.argv.insert(1, "--config-name=ds004408_dascoli_baseline")
    return ds004408.main()


if __name__ == "__main__":
    main()
