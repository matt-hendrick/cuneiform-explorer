"""The typed refusals (IDEAS I-588): a run that must stop raises one of these instead of SystemExit(message).

A refusal is told apart by its type and fields, not its wording: a test checks `pytest.raises(GuardError)` and
`e.value.guard == "sealed"`, so rewording a message breaks nothing, and a caller that must react to one kind catches that
kind. Each kind builds its own plain-English message from its fields: `subject` (what is refused: a path, a set, a
tablet; None when the reason says it all) and `reason`, joined as "<subject>: <reason>"; `ids` holds every id or file
the refusal names (the message shows a few).

  CuneiformError       the base: never raised itself
    MissingInputError  a required input is not there (path: the file or folder looked for)
    GuardError         a leakage or evaluation guard refuses the data (guard: which one, from GUARDS)
    StaleArtifactError a frozen or recorded artifact would be overwritten, or no longer matches what made it
                       (path: the artifact; exists=True: it is there already, "<path> exists: <reason>" unless the
                       site words it otherwise: text). A resume against a differing recorded state is one too (path:
                       the recorded file); a setting with no recorded file behind it is a ConfigError
    ConfigError        a setting, option or input file's content is not one the code accepts (setting: its name)
    CheckFailedError   a check of the code's own output or of records that must agree failed (check: which kind of
                       check, from CHECKS): no input is missing and no setting is wrong, the data contradict
                       themselves
A refusal that fits none of them (an empty result, a failed tool or worker) is the base itself, with subject and reason.

Why the base subclasses SystemExit, against the usual advice to derive from Exception (docs.python.org/3/library/
exceptions.html): every refusal raised SystemExit(message) before, and the migration goes in stages, so the two must
behave alike everywhere at once. As a SystemExit:
  - an uncaught refusal ends the process as SystemExit(message) did: the interpreter prints `code` (the message) to
    stderr, no traceback, exit status 1. That is the one place a refusal becomes the exit message and status; no entry
    point needs a handler of its own (`python -m cuneiform.<module>`, the job library's steps, the scripts);
  - `except Exception` (a fallback, a best-effort loop) still cannot swallow a guard (rule 4);
  - the handlers that catch SystemExit on purpose (they report or record the reason: jobs/steps.py, word_layer,
    scorecard_report, ...) catch it as before, and str(e), e.code and e.args are the message as before. Only a
    handler that prints the type's name shows the kind (GuardError) where it showed SystemExit.
The exceptions are pickled by their fields (a process pool's worker raising one), so the parent gets the same kind."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

# the guards a GuardError names: what refused, a stable name a test or a handler can check
GUARDS = frozenset({
    "sealed",              # a training row is a held-out (sealed) tablet, its text or its photo (sealedsets.train_problem)
    "relatives",           # a training row is the same object as an evaluation tablet (sealedsets.relatives_problem)
    "unmeasured",          # a training row the relatives file never measured (sealedsets.unmeasured_problem)
    "lineage",             # known same-object records outside their lineage (sealedguard.known_same_object)
    "evaluation-text",     # a pool holds an evaluation-side text or a copy of one
    "near-copy-text",      # a frozen or evaluation id with no text to check near-copies against
    "photo-duplicate",     # a test photo near-duplicates a training photo
    "museum-twins",        # the museum-twins file never compared a tablet read
    "set-membership",      # a frozen list holds tablets outside the set it is part of
    "portable",            # a portable read (made without the research guards) given to a research tool
    "unread",              # an evaluation set or draw must be unread: a run already holds (read) its tablets
    "training-twins",      # an evaluation tablet's twin (or its eBL record) is in a training data dir
    "lm",                  # the LM guard refuses a sign LM on a set (lmguard: it may hold the set's texts)
    "val-only",            # a rule is tuned or a word model measured on a set that is not a validation set
    "provisional",         # a compare or decide tool given a read made with a provisional checkpoint
    "unknown-lineage",     # part of a model's lineage could hold any tablet: no out-of-sample claim is possible
    "public-release",      # a public release text names a research term (cuneiform.edition_public)
})

# the checks a CheckFailedError names
CHECKS = frozenset({
    "read-back",           # what was written does not read back (or round-trip) as written
    "agreement",           # two records, lists, definitions or compared runs that must agree do not
    "invariant",           # something the code ensures by construction does not hold (a planted probe missed,
                           # an allocation overshoots, a gradient check fails)
})


def _rebuild(cls: type[CuneiformError], values: dict[str, Any], notes: list[str] | None) -> CuneiformError:
    e = cls(**values)
    if notes is not None:
        e.__notes__ = notes
    return e


@dataclass(eq=False, repr=False, kw_only=True)
class CuneiformError(SystemExit):
    """A refusal: the run stops with message() on stderr, exit status 1 (see the module's docstring)."""
    subject: str | None = None
    reason: str
    ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.ids = tuple(self.ids)
        SystemExit.__init__(self, self.message())     # code = the message: what the interpreter prints, status 1

    def message(self) -> str:
        return self.reason if self.subject is None else f"{self.subject}: {self.reason}"

    def __str__(self) -> str:
        return self.message()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.message()!r})"

    def __reduce__(self) -> tuple[Any, ...]:
        return _rebuild, (type(self), {f.name: getattr(self, f.name) for f in fields(self)},
                          getattr(self, "__notes__", None))


@dataclass(eq=False, repr=False, kw_only=True)
class MissingInputError(CuneiformError):
    """A required input is not there: the run stops rather than go on without it (rule 4)."""
    path: str | None = None


@dataclass(eq=False, repr=False, kw_only=True)
class GuardError(CuneiformError):
    """A leakage or evaluation guard refuses the data."""
    guard: str

    def __post_init__(self) -> None:
        if self.guard not in GUARDS:
            raise ConfigError(subject="GuardError", reason=f"unknown guard {self.guard!r} (errors.GUARDS: "
                              f"{sorted(GUARDS)})", setting="guard")   # still a stop: a caught ValueError would not be
        super().__post_init__()


@dataclass(eq=False, repr=False, kw_only=True)
class StaleArtifactError(CuneiformError):
    """A frozen or recorded artifact would be overwritten (exists=True), or no longer matches what made it.

    text: the whole message where the site words it otherwise ("frozen: X exists; not overwriting"); None: the
    default ("<path> exists: <reason>" with exists, else "<subject>: <reason>")."""
    path: str | None = None
    exists: bool = False
    text: str | None = None

    def __post_init__(self) -> None:
        if self.exists and self.path is None:
            raise ConfigError(subject="StaleArtifactError", reason="exists=True names no path", setting="path")
        super().__post_init__()

    def message(self) -> str:
        if self.text is not None:
            return self.text
        return f"{self.path} exists: {self.reason}" if self.exists else super().message()


@dataclass(eq=False, repr=False, kw_only=True)
class ConfigError(CuneiformError):
    """A setting, option or input file's content is not one the code accepts."""
    setting: str | None = None


@dataclass(eq=False, repr=False, kw_only=True)
class CheckFailedError(CuneiformError):
    """A check of the code's own output, or of records that must agree, failed (check: which kind, from CHECKS)."""
    check: str

    def __post_init__(self) -> None:
        if self.check not in CHECKS:
            raise ConfigError(subject="CheckFailedError", reason=f"unknown check {self.check!r} (errors.CHECKS: "
                              f"{sorted(CHECKS)})", setting="check")
        super().__post_init__()
