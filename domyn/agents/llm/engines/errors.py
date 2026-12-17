"""The one error the local engine raises, so a caller catches one type."""


class LocalEngineError(Exception):
    """The engine cannot run Domyn Edge here. The message says what to do about it."""
