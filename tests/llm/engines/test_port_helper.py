"""The ports the engine tests start servers on.

A Windows runner reserves ranges of ports (Hyper-V, WinNAT) and refuses a bind there with
WinError 10013: the helper once handed out a block inside one, and three port tests failed
there for a reason that had nothing to do with the code under test.
"""

import os
from collections.abc import Iterator

import pytest

from . import fake_llama
from .fake_llama import PORT_BLOCK, PORT_CEILING, PORT_FLOOR, free_port_range


@pytest.fixture(autouse=True)
def fresh() -> Iterator[None]:
    """The answer is kept per process: these tests ask with their own idea of what is free."""
    free_port_range.cache_clear()
    yield
    free_port_range.cache_clear()


def _first_block_start() -> int:
    blocks = (PORT_CEILING - PORT_FLOOR) // PORT_BLOCK
    return PORT_FLOOR + (os.getpid() % blocks) * PORT_BLOCK


def test_the_ports_are_a_block_below_the_systems_dynamic_ranges() -> None:
    ports = free_port_range()

    assert len(ports) == PORT_BLOCK
    assert ports.start >= PORT_FLOOR and ports.stop <= PORT_CEILING
    assert ports.stop <= 32768, "Linux hands out its ephemeral ports from 32768"
    assert ports.start not in range(19000, 19100), "a developer's own server"


def test_a_smaller_width_is_the_start_of_the_same_block() -> None:
    assert free_port_range(2) == range(free_port_range().start, free_port_range().start + 2)


def test_a_block_the_system_refuses_is_passed_over(monkeypatch: pytest.MonkeyPatch) -> None:
    """What Windows' reserved ranges do: no bind is allowed in the first block."""
    first = _first_block_start()
    monkeypatch.setattr(
        fake_llama, "port_is_free", lambda port: not first <= port < first + PORT_BLOCK
    )

    ports = free_port_range()

    assert ports.start != first
    assert not set(ports) & set(range(first, first + PORT_BLOCK))
    assert ports.start >= PORT_FLOOR and ports.stop <= PORT_CEILING


def test_one_port_of_a_block_taken_is_enough_to_pass_it_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _first_block_start()
    monkeypatch.setattr(fake_llama, "port_is_free", lambda port: port != first + PORT_BLOCK - 1)

    assert free_port_range().start != first


def test_it_does_not_hop_to_the_neighbouring_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """The next block is the one a worker with the next process id takes."""
    first = _first_block_start()
    monkeypatch.setattr(
        fake_llama, "port_is_free", lambda port: not first <= port < first + PORT_BLOCK
    )

    assert abs(free_port_range().start - first) > 10 * PORT_BLOCK


def test_asked_again_a_test_gets_the_ports_it_was_given(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its own server may be on them by then, and it must still mean the same ports."""
    given = free_port_range()
    monkeypatch.setattr(fake_llama, "port_is_free", lambda port: False)

    assert free_port_range() == given


def test_with_nothing_free_it_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fake_llama, "port_is_free", lambda port: False)

    with pytest.raises(RuntimeError, match="no block of 20 free ports"):
        free_port_range()
