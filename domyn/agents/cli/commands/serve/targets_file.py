"""The ``--targets-file`` of ``domyn serve`` and ``domyn connect``: the spaces to serve,
read again while the process runs.

The file is YAML (JSON is YAML too) with a ``targets`` list, each entry the fields of a
``--target``::

    targets:
      - channel_id: 0b6c...
        space_id: a7d7...
        base_url: relay.example.com
      - channel_id: 91fe...
        space_id: 8890...
        base_url: relay.example.com
        configuration_id: cfg-2

``space_id`` and ``base_url`` fall back to ``--space-id`` / ``--base-url`` (or their
``DOMYN_*`` variables) when left out, and ``configuration_id`` to
``--configuration-id`` only when ``space_id`` is left out too, as for ``--target``.
An empty list is refused: a process serving nothing is a mistake more often than not.

Under Kubernetes the file is a ConfigMap mounted as a directory: mounted with
``subPath`` it is never updated.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from domyn.agents.cli.commands.serve.targets import RelayTarget, TargetSetupError, ensure_distinct

# How often the file is read again, in seconds.
POLL_SECONDS = 10.0

TARGET_FIELDS = ("channel_id", "space_id", "base_url", "configuration_id")


@dataclass(frozen=True, slots=True)
class TargetDefaults:
    """What a target's left-out fields fall back to: the shared options of the command."""

    space_id: str = ""
    base_url: str = ""
    configuration_id: str | None = None

    def resolve(self, fields: Mapping[str, str]) -> RelayTarget:
        """The target *fields* name, the fields left out taken from the defaults.

        ``configuration_id`` belongs to a space: the shared one is the shared space's,
        so it is not given to a target that names a space of its own.
        """
        return RelayTarget(
            channel_id=fields["channel_id"],
            space_id=fields.get("space_id") or self.space_id,
            base_url=fields.get("base_url") or self.base_url,
            configuration_id=(
                fields.get("configuration_id")
                or (self.configuration_id if "space_id" not in fields else None)
            ),
        )


def parse_targets(text: str, defaults: TargetDefaults, *, source: str) -> list[RelayTarget]:
    """The targets *text* lists. Every mistake raises ``TargetSetupError`` naming *source*."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise TargetSetupError(f"{source} is not valid YAML: {exc}") from exc
    entries = data.get("targets") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise TargetSetupError(f"{source} must have a 'targets' list (see 'domyn connect --help').")
    if not entries:
        raise TargetSetupError(f"{source} lists no targets.")
    targets = [
        defaults.resolve(_fields(entry, f"{source}, target {number}"))
        for number, entry in enumerate(entries, start=1)
    ]
    for number, target in enumerate(targets, start=1):
        missing = [name for name in ("space_id", "base_url") if not getattr(target, name)]
        if missing:
            raise TargetSetupError(
                f"{source}, target {number} ({target.channel_id}): no {' or '.join(missing)}, "
                "and no --space-id / --base-url to fall back to."
            )
    ensure_distinct(targets)
    return targets


def _fields(entry: Any, where: str) -> dict[str, str]:
    if not isinstance(entry, dict):
        raise TargetSetupError(f"{where} must be a mapping of {', '.join(TARGET_FIELDS)}.")
    unknown = sorted(str(key) for key in entry if key not in TARGET_FIELDS)
    if unknown:
        raise TargetSetupError(
            f"{where}: unknown field {', '.join(unknown)}; expected {', '.join(TARGET_FIELDS)}."
        )
    fields: dict[str, str] = {}
    for key, value in entry.items():
        if value is None:
            continue
        # Unquoted, YAML reads some ids as numbers and changes them on the way:
        # 0012345 is octal (5349), 0x1A is 26, 1_000 is 1000. Their text cannot be
        # recovered, so a number is refused rather than turned back into text.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            raise TargetSetupError(f'{where}: {key} is read as a number; quote it ({key}: "...").')
        if not isinstance(value, str):
            raise TargetSetupError(f"{where}: {key} must be text.")
        if str(value):
            fields[key] = str(value)
    if not fields.get("channel_id"):
        raise TargetSetupError(f"{where} has no channel_id.")
    return fields


def read_targets_file(path: Path) -> str:
    """The file's text. Raises ``TargetSetupError`` when it cannot be read."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TargetSetupError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except UnicodeDecodeError as exc:
        raise TargetSetupError(f"{path} is not UTF-8 text (byte {exc.start}).") from exc
