"""A shared library for comparison GPU jobs (IDEAS I-285; src/cuneiform/jobs/README.md): a job is a short spec
(jobs/specs/*.py: Spec), run by `python -m cuneiform.jobs SPEC --job NAME [--rehearse | --plan]`: the runner
(scripts/docs/runner.py) starts the spec a GPU line of notebook/QUEUE.md names that way (IDEAS I-525: no wrapper)."""
from .rule import Pair, Verdict, evaluate
from .spec import VERDICTS, Arm, Deviation, PseudoSet, ReadSet, Requirement, Rule, Spec, Train, load, validate

__all__ = ["VERDICTS", "Arm", "Deviation", "Pair", "PseudoSet", "ReadSet", "Requirement", "Rule", "Spec", "Train",
           "Verdict", "evaluate", "load", "validate"]
