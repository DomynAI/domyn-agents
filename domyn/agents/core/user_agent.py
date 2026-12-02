"""The ``User-Agent`` of every request domyn makes: ``DomynAgents/<version>``.

``DOMYN_USER_AGENT`` replaces it for the whole process (``domyn.agents.settings``). It is
read when a request is built, never when this module is imported: the CLI loads ``.env``
after importing its commands, and a variable kept there must still count.

A ``User-Agent`` the caller sets itself wins, in any case of the name: the headers of an
endpoint configured with its own, or of one request. Clients go through ``http_client``,
requests without one through ``with_user_agent``, and a WebSocket gets the header among its
``additional_headers`` with ``user_agent_header=None``, or the library would add its own.
``tests/core/test_user_agent.py`` fails on a client or a request built any other way.

A client handed in by the caller (a hook's ``httpx_client``, a decision model's ``client``)
is the caller's and is left as it is. Out of reach: the Domyn platform SDK, whose requests
are its own, and the browser, which has to look like the browser it is.
"""

from collections.abc import Mapping
from typing import Any

import httpx

USER_AGENT_HEADER = "User-Agent"


def user_agent() -> str:
    """The process's ``User-Agent``: ``DOMYN_USER_AGENT``, else ``DomynAgents/<version>``."""
    from domyn.agents.settings import settings

    return settings.user_agent


def with_user_agent(headers: Mapping[str, str] | None = None) -> dict[str, str]:
    """``headers`` plus our ``User-Agent``, unless they name one already."""
    merged = dict(headers or {})
    if not any(name.lower() == USER_AGENT_HEADER.lower() for name in merged):
        merged[USER_AGENT_HEADER] = user_agent()
    return merged


def http_client(**kwargs: Any) -> httpx.AsyncClient:
    """An ``httpx.AsyncClient`` sending our ``User-Agent``, built from httpx's own arguments.

    Headers given to a single request still replace the client's, so a provider's
    configured ``User-Agent`` reaches the server unchanged.
    """
    kwargs["headers"] = with_user_agent(kwargs.get("headers"))
    return httpx.AsyncClient(**kwargs)
