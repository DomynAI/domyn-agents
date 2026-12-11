"""The ``source`` of an agent's skills or standing instructions, as a configuration writes it.

A source is written as a list, one entry per place it reads, in order, each naming its
own type::

    source:
    - {type: resource, id: autodiscovery, path: skills}
    - {type: resource, id: skills}
    - {type: local_dir, path: ./more-skills}

The form written before, one mapping whose list sits under a key of its type, is still
read::

    source: {type: resource, resource: [{id: autodiscovery, path: skills}, skills]}
    source: {type: local_dir, paths: [a, b], walk: [b]}

The source classes take the mapping (:func:`combined_source` builds it from the list),
so both forms load the same source; :func:`source_entries` turns either into the list,
which is what a configuration is written with (:func:`listed_sources`).

Every entry of one list is of one type for now: the entries of a ``resource`` list are
read as one ``resource`` source, those of a ``local_dir`` list as one ``local_dir``
source, and any other type (``memory``…) takes one entry. A list mixing types is
refused rather than read in part.
"""

from __future__ import annotations

import copy
from typing import Any

SOURCE_KEYS = ("skills", "standing_instructions")
"""The keys of an agent whose mapping holds a ``source``."""


def source_entries(source: Any) -> list[dict[str, Any]]:
    """``source`` as a list of entries, whichever form it is written in; a copy.

    A ``resource`` mapping gives one ``{type: resource, id, path?, walk?}`` entry per
    entry of its ``resource`` list, a ``local_dir`` one ``{type: local_dir, path,
    walk?}`` per path (``walk: true`` for one its ``walk`` lists). Any other mapping is
    one entry as it is, and so is a mapping of the old form this cannot read (a
    ``path`` on a ``resource`` source, which its class refuses with the reason). A list
    is returned entry by entry, an entry in the old form inside it expanded in place.
    Anything else is no entry.
    """
    if isinstance(source, list):
        return [entry for item in source for entry in source_entries(item)]
    if not isinstance(source, dict):
        return []
    kind = source.get("type")
    if kind == "resource" and "resource" in source and "path" not in source:
        refs = source["resource"]
        refs = [refs] if isinstance(refs, str | dict) else refs
        if isinstance(refs, list) and all(isinstance(ref, str | dict) for ref in refs):
            return [
                {"type": "resource", "id": ref} if isinstance(ref, str) else _resource(ref)
                for ref in refs
            ]
    elif kind == "local_dir" and "paths" in source and set(source) <= {"type", "paths", "walk"}:
        paths, walk = source.get("paths") or [], source.get("walk") or []
        if isinstance(paths, list) and isinstance(walk, list):
            walked = {str(one) for one in walk}
            return [
                {
                    "type": "local_dir",
                    "path": path,
                    **({"walk": True} if str(path) in walked else {}),
                }
                for path in paths
            ]
    return [copy.deepcopy(source)]


def _resource(ref: dict[str, Any]) -> dict[str, Any]:
    return {"type": "resource", **copy.deepcopy(ref)}


def combined_source(source: Any) -> Any:
    """The mapping a source class takes, from a source written as a list; anything else
    is returned as it is.

    Raises :class:`ValueError` for an empty list, an entry that is not a mapping naming
    its type, a list mixing types, or two entries of a type that cannot be combined.
    """
    if not isinstance(source, list):
        return source
    for item in source:
        if not isinstance(item, dict) or not isinstance(item.get("type"), str):
            raise ValueError(
                f"each entry of 'source' is a mapping naming its type "
                f"({{type: resource, id: <resource>}}, say), not {item!r}"
            )
    entries = source_entries(source)
    if not entries:
        raise ValueError("'source' lists no entry")
    kinds = list(dict.fromkeys(str(entry.get("type")) for entry in entries))
    if len(kinds) > 1:
        raise ValueError(
            f"the entries of 'source' are all of one type, and these are of {len(kinds)}: "
            f"{', '.join(kinds)}"
        )
    kind = kinds[0]
    if kind == "resource":
        refs: list[Any] = []
        for entry in entries:
            ref = {key: value for key, value in entry.items() if key != "type"}
            refs.append(ref["id"] if set(ref) == {"id"} else ref)
        # One entry alone, as the form written before wrote it.
        return {"type": "resource", "resource": refs[0] if len(refs) == 1 else refs}
    if kind == "local_dir":
        for entry in entries:
            if "path" not in entry or not set(entry) <= {"type", "path", "walk"}:
                raise ValueError(
                    f"a 'local_dir' entry of 'source' is {{type, path, walk}}, not {entry!r}"
                )
        combined: dict[str, Any] = {"type": "local_dir", "paths": [e["path"] for e in entries]}
        walked = [entry["path"] for entry in entries if entry.get("walk")]
        if walked:
            combined["walk"] = walked
        return combined
    if len(entries) > 1:
        raise ValueError(f"'source' lists {len(entries)} entries of type '{kind}': one at most")
    return entries[0]


def written_source(source: Any) -> Any:
    """``source`` in the form a configuration is written with, the list; a source
    already a list, or not a mapping, is returned as it is."""
    if not isinstance(source, dict):
        return source
    return source_entries(source)


def listed_sources(raw: dict[str, Any]) -> dict[str, Any]:
    """A copy of the configuration ``raw`` with every agent's skills and standing
    instructions source written as a list."""
    written = copy.deepcopy(raw)
    for runtime in _runtimes(written):
        runtime["source"] = written_source(runtime["source"])
    return written


def combine_sources(raw: dict[str, Any]) -> dict[str, Any]:
    """``raw`` with every source written as a list turned, in place, into the mapping the
    source classes take; returned for convenience. A list that cannot be combined is
    left as it is, for the loader to refuse with the reason."""
    for runtime in _runtimes(raw):
        try:
            runtime["source"] = combined_source(runtime["source"])
        except ValueError:
            continue
    return raw


def _runtimes(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Every agent's skills and standing instructions mapping that holds a source."""
    found: list[dict[str, Any]] = []
    for agent in raw.get("agents") or []:
        if not isinstance(agent, dict):
            continue
        for key in SOURCE_KEYS:
            runtime = agent.get(key)
            if isinstance(runtime, dict) and "source" in runtime:
                found.append(runtime)
    return found
