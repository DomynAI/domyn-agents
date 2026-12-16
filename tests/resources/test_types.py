"""A resource type is its class: the tag is a class attribute, and the class is
registered under it."""

from typing import ClassVar

import pytest
from pydantic import ValidationError

from domyn.agents.resources import LocalDirResource, Resource
from domyn.agents.resources.base import resolve_resource


class TestTheTag:
    def test_it_is_not_a_field(self) -> None:
        assert "type" not in LocalDirResource.model_fields
        assert LocalDirResource(id="a", paths=["."]).type == "local_dir"

    def test_a_mapping_naming_the_type_loads(self) -> None:
        resource = resolve_resource({"id": "a", "type": "local_dir", "paths": ["."]})
        assert isinstance(resource, LocalDirResource)

    def test_a_mapping_naming_another_type_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="type 'remote_store' is not LocalDirResource's"):
            LocalDirResource.model_validate({"id": "a", "type": "remote_store", "paths": ["."]})

    def test_a_key_the_type_does_not_have_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="readonly"):
            resolve_resource({"id": "a", "type": "local_dir", "paths": ["."], "readonly": True})

    def test_it_is_dumped(self) -> None:
        dumped = LocalDirResource(id="a", paths=["."]).model_dump()
        assert dumped == {"id": "a", "type": "local_dir", "read_only": False, "paths": ["."]}
        assert resolve_resource(dumped) == LocalDirResource(id="a", paths=["."])


class TestRegistration:
    def test_a_type_of_its_own_adds_fields_and_registers(self) -> None:
        class Shared(LocalDirResource):
            type: ClassVar[str] = "test_shared"
            server: str

        try:
            resource = resolve_resource(
                {"id": "s", "type": "test_shared", "paths": ["."], "server": "h"}
            )
            assert isinstance(resource, Shared)
            assert resource.model_dump()["type"] == "test_shared"
            assert Resource._registry["local_dir"] is LocalDirResource
        finally:
            del Resource._registry["test_shared"]

    def test_a_subclass_with_no_tag_of_its_own_replaces_nothing(self) -> None:
        class Tweaked(LocalDirResource):
            pass

        assert Tweaked.type == "local_dir"
        assert Resource._registry["local_dir"] is LocalDirResource
