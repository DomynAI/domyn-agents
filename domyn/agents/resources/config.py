"""What a configuration's ``resources:`` mean, checked when it loads.

The rules, every one an error naming the key to change (a missing local folder is
the one warning):

1. resource ids are unique, and none equals an agent's name;
2. every id an agent lists or a consumer names is declared;
3. an execution bundle (``shell``, ``browser``) is bound to a resource it can run
   commands in, never one that is not on this machine;
4. a resource's own check passes (``Resource.check``); a local resource's folders
   that do not exist are a warning, since a consumer that needs one fails on use;
5. a consumer that needs a resource names one: a bundle entry on an agent says
   ``{use: <bundle>, workspace: <id>}``, a ``type: resource`` source says
   ``resource:``.

A resource whose ``type`` no class registers (a configuration written for a newer
version, a type whose module is not imported) is not an error: it is skipped with a
warning, and so is everything that names it — a tool bundle bound to it is not
mounted, a source's entry naming it is not read (a source left with none is
removed), an agent's ``resources:`` list leaves it out — each with a warning of its
own saying what the agent runs without.

Nothing is read or created: a resource does something only when a consumer uses it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from domyn.agents.logger import get_logger
from domyn.agents.resources.base import (
    Resource,
    ResourceError,
    UnknownResourceTypeError,
    resolve_resource,
)

EXECUTION_BUNDLES: frozenset[str] = frozenset({"shell", "browser"})
"""Bundles that run a process in their workspace, and so need a local folder."""


class ParsedResources(BaseModel):
    """A configuration's ``resources:``: those it can use, by id, and those skipped
    for a ``type`` no class registers, by id with that type."""

    declared: dict[str, Resource] = Field(default_factory=dict)
    skipped: dict[str, str] = Field(default_factory=dict)

    def skipped_ids(self, ids: Iterable[str]) -> list[str]:
        """Those of ``ids`` that name a skipped resource, in order."""
        return [one for one in ids if one in self.skipped]

    def describe_skipped(self, ids: Iterable[str]) -> str:
        """``'x' (type 'nfs')``, joined: what a warning names."""
        return ", ".join(f"{one!r} (type '{self.skipped[one]}')" for one in ids)


def parse_resources(entries: Iterable[Any]) -> ParsedResources:
    """The ``resources:`` list by id, each one checked (rules 1 and 4); one of an
    unknown type is skipped with a warning."""
    parsed = ParsedResources()
    for index, entry in enumerate(entries or []):
        try:
            resource = resolve_resource(entry)
        except UnknownResourceTypeError as unknown:
            resource_id = unknown.resource_id
            if not isinstance(resource_id, str) or not resource_id:
                raise
            _refuse_duplicate(resource_id, parsed, index)
            parsed.skipped[resource_id] = unknown.resource_type
            get_logger().warning(
                f"{unknown}: skipped. Whatever names it is skipped too (a tool bundle "
                "bound to it is not mounted, skills and instructions are not read from "
                "it). It may be a type of a newer version, or one whose module is not "
                "imported."
            )
            continue
        _refuse_duplicate(resource.id, parsed, index)
        for warning in resource.check():
            get_logger().warning(warning)
        parsed.declared[resource.id] = resource
    return parsed


def _refuse_duplicate(resource_id: str, parsed: ParsedResources, index: int) -> None:
    if resource_id in parsed.declared or resource_id in parsed.skipped:
        raise ResourceError(
            f"Resource id {resource_id!r} is declared twice under 'resources' "
            f"(entry #{index + 1}): ids must be unique"
        )


def check_agent_names(resource_ids: Iterable[str], agent_names: Iterable[str]) -> None:
    """Rule 1, second half: an application may key the files of an agent with no
    resource by its name, so the two namespaces must not meet. The ids of resources
    skipped for an unknown type count too: their type may be known tomorrow, and the
    configuration should not start failing then."""
    clashing = sorted(set(resource_ids) & set(agent_names))
    if clashing:
        raise ResourceError(
            f"Resource id {', '.join(repr(c) for c in clashing)} is also an agent's name: "
            "rename the resource"
        )


@dataclass(frozen=True)
class BundleUse:
    """One entry of an agent's ``tool_bundles:``: which bundle, bound to which resource."""

    bundle: str
    workspace: str


def parse_bundle_use(entry: Any, agent_name: str) -> BundleUse:
    """``{use: <bundle>, workspace: <id>}``, or an error saying how to write it (rule 5).

    A bare bundle name is not parsed here: the loader keeps it as the bundle's own
    ``workspace`` setting (no resource) for configurations written before resources.
    """
    if not isinstance(entry, dict) or not isinstance(entry.get("use"), str):
        raise ResourceError(
            f"Agent {agent_name!r}: a 'tool_bundles' entry must be "
            f"`{{use: <bundle>, workspace: <resource id>}}`, got {entry!r}"
        )
    unknown = sorted(set(entry) - {"use", "workspace"})
    if unknown:
        raise ResourceError(
            f"Agent {agent_name!r}, tool bundle {entry['use']!r}: unknown key "
            f"{', '.join(repr(k) for k in unknown)} (expected 'use' and 'workspace')"
        )
    workspace = entry.get("workspace")
    if not isinstance(workspace, str) or not workspace:
        raise ResourceError(
            f"Agent {agent_name!r} uses tool bundle {entry['use']!r} without a workspace: "
            f"add `workspace: <resource id>` to the entry"
        )
    return BundleUse(bundle=entry["use"], workspace=workspace)


def check_bundle_resource(
    use: BundleUse, bundles: Iterable[str], resource: Resource, agent_name: str
) -> None:
    """Rule 3: what a bundle does must be possible in the resource it is bound to."""
    names = set(bundles)
    where = f"Agent {agent_name!r}, tool bundle {use.bundle!r}"
    if resource.local_roots() is None:
        running = sorted(names & EXECUTION_BUNDLES)
        if running:
            raise ResourceError(
                f"{where}: {', '.join(running)} runs commands in its workspace, and "
                f"resource {resource.id!r} ({resource.type}) is not a folder on this "
                "machine. Bind the bundle to a local_dir resource."
            )
        if "files" in names:
            # Valid in the design; the file tools work on local paths until they are
            # moved onto the file-store view and tested there.
            raise ResourceError(
                f"{where}: the files bundle cannot work on resource {resource.id!r} "
                f"({resource.type}) yet. Bind it to a local_dir resource; this resource "
                "can be read through skills and instructions."
            )


def resolve_ids(ids: Iterable[str], declared: Mapping[str, Resource], where: str) -> list[Resource]:
    """Rule 2: the resources ``ids`` name, in order."""
    found: list[Resource] = []
    for one in ids:
        if not isinstance(one, str) or one not in declared:
            raise ResourceError(
                f"{where} names resource {one!r}, which no 'resources:' entry declares"
            )
        found.append(declared[one])
    return found


def effective_resources(*groups: Iterable[Resource]) -> list[Resource]:
    """The union of an agent's list and every reference, first appearance first."""
    seen: dict[str, Resource] = {}
    for group in groups:
        for one in group:
            seen.setdefault(one.id, one)
    return list(seen.values())
