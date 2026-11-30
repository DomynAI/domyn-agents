class RestHookError(Exception):
    def __init__(self, error_code: str | int, error_message: str):
        self.error_code = error_code
        self.error_message = error_message
        super().__init__(f"{error_code}: {error_message}")


class LLMRequestHookError(Exception):
    """A ``pre_llm_call`` hook failed with ``break_on_error``: the request is not sent.

    The message names the hook and the error's code only; the hook's own message,
    which may carry request content, is on ``error_message``.
    """

    def __init__(self, hook_name: str | None, error_code: str | int, error_message: str):
        self.hook_name = hook_name
        self.error_code = error_code
        self.error_message = error_message
        super().__init__(f"pre_llm_call hook {hook_name!r} failed ({error_code}): request not sent")
