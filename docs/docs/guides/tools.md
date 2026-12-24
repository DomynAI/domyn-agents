---
title: Tools
sidebar_label: Tools
description: "Give agents tools: Python functions, streaming tools and remote MCP servers"
---

# Tools

Tools are how an agent acts: it calls them to search, read data, call an API or change something. A tool can be a Python function, an async generator that streams its output, or a tool on a remote MCP server. The model decides when to call a tool from its name, its description and the description of its arguments, so those three matter as much as the code.

## Function tools

Wrap any Python function in a `FunctionTool`:

```python
from domyn.agents import FunctionTool


async def search_documents(query: str, max_results: int = 5) -> str:
    """Search the document store for relevant content.

    Args:
        query: The search query in natural language.
        max_results: Maximum number of results to return.
    """
    results = await perform_search(query, limit=max_results)
    return format_results(results)


tool = FunctionTool(func=search_documents)
```

Then pass it to an agent with `Agent(..., tools=[tool])`.

The model sees the function's name, `search_documents`, and what its signature and its docstring say. The function can be sync or async, and what it returns is what the model reads as the tool's result.

### Signature and docstring

The signature says what an argument **is**, the docstring says what it is **for**:

| What the model is told | Where it comes from |
|---|---|
| What the tool does | The docstring, up to the `Args:` section |
| An argument's type | The annotation: `max_results: int` |
| Its limits or allowed values | The annotation: `Field(ge=1)`, `Literal`, `Enum`, `BaseModel` (see [Constraints on the arguments](#constraints-on-the-arguments)) |
| Whether it is required | The signature: an argument without a default value is required |
| What it means | Its line under `Args:` in the docstring |

The two are merged into one description of the argument. **If both give the same information, a type or a description, the docstring has priority**: see [Which one has priority](#which-one-has-priority).

For `search_documents` above, the model is given:

```json
{
  "name": "search_documents",
  "description": "Search the document store for relevant content.",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "The search query in natural language."},
      "max_results": {"type": "integer", "description": "Maximum number of results to return."}
    },
    "required": ["query"]
  }
}
```

To see it for a tool of yours, print `tool.tool_definition`.

Things to know when you write a tool:

- **Always write the type in the annotation.** The docstring does not need it: `query: The search query` is enough. You can repeat it there for whoever reads the code, `query (str): The search query`, as long as the two are the same (see [below](#which-one-has-priority)).
- **Do not use `from __future__ import annotations`** in the file that defines a tool: it turns the annotations into text, and `FunctionTool(...)` raises an `AttributeError`.
- **Describe every argument or none.** Once a docstring has an `Args:` section, an argument missing from it makes `FunctionTool(...)` raise a `ValidationError`. The arguments the model never sees, those [the runner gives](#what-the-runner-gives-a-tool) and the [config parameters](#config-parameters), can be left out. Without an `Args:` section the model only reads `Parameter query`.
- **Say what happens when an argument is left out.** The model is told that `max_results` is optional, but not that its default is 5, unless the argument has a `Field`. When it matters, write it: `Maximum number of results to return, 5 when not given.`

#### Everything in the signature

An argument can also be described entirely in the signature, with no `Args:` section: type, limits, [other names](#other-names-for-an-argument) and description sit together in its `Field`. This is how the built-in tools are written:

```python
from typing import Annotated

from pydantic import Field


def get_forecast(
    city: Annotated[str, Field(description="The city name.", alias="town")],
    days: Annotated[int, Field(ge=1, le=7, description="How many days to return.")] = 1,
) -> str:
    """Get the weather forecast for a city."""
    ...
```

- The docstring then only says what the tool does. **Leave out the `Args:` section**: what it says of an argument has priority over the signature.
- For a description alone, `Annotated[str, "The city name."]` is enough.
- With a `Field`, the model is also told the default value: here, 1 for `days`.

Choose one style per tool. The signature is best when arguments have limits or other names, the docstring when they only need a few words.

#### Optional arguments

An argument is optional when the signature gives it a default value:

| Signature | Left out | The model sends `null` |
|---|---|---|
| `days: int = 5` | `5` | `5` |
| `days: Annotated[int, Field(ge=1)] = 5` | `5` | `5` |
| `days: int \| None = None` | `None` | `None` |

Use `int | None = None` when the function has to know that the argument was not given. The docstring can say it too, `days (int, optional): How many days`, but it does not decide: without a default in the signature the argument stays required.

#### Which one has priority

The docstring can state a type too, in brackets: `max_results (int): Maximum number of results`. When the signature and the docstring disagree:

- **Type and description**: the docstring has priority.
- **Limits and allowed values**: only the signature can give them. They are kept unless the docstring states a different type.
- **Required or not, and the default**: always the signature.

For example:

| Signature | Docstring | The model sees |
|---|---|---|
| `size: int` | `size: How big` | `integer` |
| `size` | `size (int): How big` | `integer` |
| `size: Annotated[int, Field(ge=1)]` | `size (int): How big` | `integer`, at least 1: they agree, so the limit is kept |
| `size: int` | `size (str): How big` | `string` |
| `size: Annotated[int, Field(ge=1)]` | `size (str): How big` | `string`, **without the limit** |
| `size: Annotated[int, Field(description="Width")]` | `size: How big` | `integer`, described as "How big" |
| `size` | nothing | no type |

The type the model sees is also the one its calls are checked against. With `size: int` and `size (str)`, the function receives a string: a docstring left behind when the signature changes gives the function the wrong type, with no error. If you write the type in both places, change both together.

### Constraints on the arguments

What the annotation says about an argument is given to the model and checked when it calls the tool: pydantic's `Field` constraints, the values of a `Literal` or an `Enum`, the fields of a `BaseModel`.

```python
from typing import Literal

from pydantic import Field


def book_table(
    guests: int = Field(2, ge=1, le=10, description="How many people"),
    area: Literal["inside", "terrace"] = "inside",
) -> str:
    """Book a table."""
    ...
```

`Annotated[int, Field(ge=1, le=10)]` works in the same way. When a value is not valid the function does not run: the model reads what is wrong (`invalid argument "guests": Input should be less than or equal to 10, got 99`) and can call the tool again. For a tool that asks for [approval](approvals.md), this happens before the user is asked, unless the tool has an updater `PRE_TOOL_CALL` [hook](hooks.md): the hook may correct the arguments, so they are checked after it.

What the function receives:

- **Plain values** are converted to the annotated type: `"3"` for an `int` arrives as `3`.
- **A `BaseModel`** arrives as a `dict`, checked and with the defaults of its fields filled in, not as an instance. Call `Room(**room)` for one.
- **An `Enum`, a `date` and other types** arrive as the model sent them, for example the string `"red"`.
- **`null`** for an argument with a default arrives as the default, unless its type accepts `None`. So does an empty string for a number or a boolean.

A docstring can only give a type: write a range or the allowed values in the annotation. An argument with no type in either place, or of a type pydantic does not know, is not checked. To check nothing, create the tool with `FunctionTool(func=..., validate_arguments=False)`.

### Other names for an argument

Models sometimes send an argument under a name they know from other tools: `town` instead of `city`. List those names in the annotation, and the call works instead of failing:

```python
from typing import Annotated

from pydantic import AliasChoices, Field


def get_forecast(
    city: Annotated[str, Field(validation_alias=AliasChoices("town", "location"))],
    days: Annotated[int, Field(alias="num_days")] = 1,
) -> str:
    """Get the weather forecast for a city.

    Args:
        city: The city name.
        days: How many days, 1 when not given.
    """
    ...
```

- `alias` takes one name, a string. For more than one, use `validation_alias=AliasChoices("town", "location")`.
- The model is only told the parameter's own name, `city`. The function always receives that one, and so does the [approval](approvals.md) request.
- If a call has both names, the parameter's own wins.
- Aliases match exactly, uppercase and lowercase included. One that is already the name of another argument, or of [a value the runner gives](#what-the-runner-gives-a-tool), is ignored.
- Only list names that mean the same thing. `timeout_ms` is not an alias of a `timeout` in seconds: the value would be read in the wrong unit.

For a function you cannot change, give them to the tool: `FunctionTool(func=get_forecast, argument_aliases={"city": ["town", "location"]})`. The two ways add up.

### What the runner gives a tool

Besides the model's arguments, a tool can receive values only the runner knows: who the user is, which conversation it runs in, the conversation's state. Declare a parameter annotated `ToolContext`, under any name, to receive them all:

```python
from domyn.agents.tools import ToolContext


async def my_orders(status: str, ctx: ToolContext) -> str:
    """List the user's orders.

    Args:
        status: Which orders, `open` or `closed`.
    """
    orders = await fetch_orders(user=ctx.run_config["user_id"], status=status)
    return format_orders(orders)
```

`ctx` is not part of the tool's arguments: the model never sees it and cannot set it. A `ToolContext` has `conversation_id`, `user_id`, `agent_name`, `agent_call_id` (the call to a sub-agent the tool runs in, empty for the agent the conversation is addressed to), `call_id`, `run_config` (what the application passed to `Runner.run`, read-only: changing it raises a `TypeError`, `dict(ctx.run_config)` is a copy you can change), `state` (see [Conversation state](conversations-and-memory.md#conversation-state)) and `call_metadata` (what a `PRE_TOOL_CALL` hook added for the call). Called directly, outside a runner, the tool gets an empty one.

A tool can also declare some of these by name: `run_config`, `state`, `conversation_id`, `agent_call_id` and `call_metadata`, which are left out of its arguments in the same way.

The model sets only the arguments the tool declares. Anything else it sends with a call is dropped before the call is approved and run, and so is any of the names above: a value the runner supplies is always the runner's. A model sending one of them has usually been told to by something it read, a page or a file, and the runner logs a warning saying so.

### Registering a tool with `@tool`

The `@tool()` decorator turns a function into a `FunctionTool` and registers it by name, so a [YAML configuration](configuration.md) can refer to it with `reference:`:

```python
from domyn.agents.core.decorators import tool


@tool()
async def search_documents(query: str) -> str:
    """Search documents."""
    ...
```

`name` and `description` override the defaults: `@tool(name="search", description="Search documents")`.

:::warning
Always write the parentheses. A bare `@tool` without them does not raise an error, but leaves a function that is not a tool.
:::

### Config parameters

Some arguments should come from your configuration, not from the model: an API key, a tenant id, an internal URL. Declare them as `ConfigParam`s:

```python
from domyn.agents.tools import ConfigParam


async def call_api(query: str, api_key: str) -> str:
    """Call an external API."""
    return await make_request(query, api_key=api_key)


tool = FunctionTool(
    func=call_api,
    config_params=[ConfigParam(name="api_key", value="sk-...", is_secret=True)],
)
```

A config parameter is left out of the arguments the model sees, so the model never knows it exists. Its value is passed to the function on every call.

### Requiring approval

A tool can require a person to approve each call before it runs:

```python
from domyn.agents import ApprovalType

refund_tool = FunctionTool(func=process_refund, approval_type=ApprovalType.USER_CONFIRM)
```

| `approval_type` | The person can |
|---|---|
| `ApprovalType.USER_CONFIRM` | Approve or refuse the call |
| `ApprovalType.PARAMS_UPDATE` | Also change the arguments before approving |

Instead of running the tool, the runner emits a `TOOL_NEEDS_FEEDBACK` event and waits for the answer. How to answer it, and how approvals can be remembered, is in [Tool approvals](approvals.md).

## Streaming tools

A tool that takes a while can show progress while it works. Write it as an async generator and wrap it in a `StreamableFunctionTool`:

```python
from domyn.agents import Part
from domyn.agents.tools.base import UpdateToolResult
from domyn.agents.tools import (
    StreamableFunctionTool,
    StreamableToolResult,
)


async def analyze_dataset(dataset_id: str):
    """Analyze a dataset."""
    yield StreamableToolResult(data=Part(text="Loading the dataset...\n"))
    data = await load_data(dataset_id)

    yield UpdateToolResult(data={"loaded": len(data)})
    result = await run_analysis(data)

    yield f"Analysis complete: {result.summary}"


tool = StreamableFunctionTool(func=analyze_dataset)
```

What the generator yields decides where it goes:

| Yielded value | Becomes |
|---|---|
| `StreamableToolResult(data=Part(text=...))` | Text shown to the user right away, as a partial `RESPONSE` event. The model reads it too, appended to the tool's result. |
| `UpdateToolResult(data={...})` | A `TOOL_UPDATE` event carrying the data, for a progress bar or a status line in your interface. The model does not see it. |
| Any other value | The tool's result, the one the model reads. When there are several, only the last one counts. |

When the agent runs as a sub-agent, or its planner runs with `use_stop=True`, its text chunks are not shown to the user: they are added to the tool's result instead.

## MCP tools

An agent can use the tools of a remote [MCP](https://modelcontextprotocol.io) server over streamable HTTP.

### Using every tool of a server

Declare the server on the agent, then call `initialize_mcp_tools()` to fetch its tools:

```python
from domyn.agents import Agent
from domyn.agents.tools.mcp import MCPServerStreamableHTTPConfig

agent = Agent(
    name="MyAgent",
    description="Agent with remote tools",
    instruction="...",
    llm_provider=llm,
    mcp_servers=[
        MCPServerStreamableHTTPConfig(
            name="analytics",
            url="https://analytics.example.com/mcp",
        )
    ],
)

await agent.initialize_mcp_tools()
```

After the call, `agent.tools` holds one tool for each tool of the server, with the name and description the server gives it. Until you call it, the agent has none of them, and nothing tells you so.

:::note
An agent loaded from a YAML file with `load_application_from_file` is already initialized. Call `initialize_mcp_tools()` only for an agent you build in Python.
:::

Set `tool_autodiscovery=False` to declare a server without fetching its tools.

### Using a single tool

To use one tool of a server, create an `MCPTool` and initialize it:

```python
from domyn.agents import MCPTool

search_tool = MCPTool(
    server_url="https://api.example.com/mcp",
    tool_name="search",
)
await search_tool.initialize()
agent.tools.append(search_tool)
```

You can also put it in `Agent(..., tools=[search_tool])` and let `agent.initialize_mcp_tools()` initialize it with the others.

### Authentication

For a server that takes a token or an API key, pass it as a header:

```python
MCPServerStreamableHTTPConfig(
    name="analytics",
    url="https://analytics.example.com/mcp",
    headers={"Authorization": "Bearer <token>"},
)
```

`MCPTool` takes the same `headers` argument.

For a server that requires OAuth, set `use_oauth=True`. The first time the agent connects, a browser window opens for you to sign in. With `use_oauth=True` alone, the tokens are kept in memory, so you sign in again each time the process starts. To keep them on disk, under `~/.domyn/mcp_oauth/`, use an OAuth provider of type `local`, as below.

```python
MCPServerStreamableHTTPConfig(
    name="secure_service",
    url="https://api.example.com/mcp",
    use_oauth=True,
)
```

By default the agent asks for the `read` scope and registers itself as "Domyn Agent". To change that, build the OAuth settings yourself and pass them as `oauth_provider`:

```python
from domyn.agents.tools.mcp.oauth_providers import OAuthProviderConfig, build_oauth_provider

url = "https://api.example.com/mcp"
oauth = OAuthProviderConfig(name="my_oauth", scopes=["read", "write"], client_name="My Agent")

MCPServerStreamableHTTPConfig(
    name="secure_service",
    url=url,
    use_oauth=True,
    oauth_provider=build_oauth_provider(oauth, url),
)
```

An `OAuthProviderConfig` is of type `local` unless you set `type="in_memory"`, so the tokens of this example are kept on disk, under `~/.domyn/mcp_oauth/`. In YAML, the same settings go in a named `oauth_providers:` entry. See [YAML configuration](configuration.md).

## Several calls at once

A model can ask for several tools in one answer: read three files, query two servers. The calls that need no approval run at the same time, so the turn waits for the slowest of them rather than for their sum, and their results reach the model together in its next request.

A call to a tool that requires approval runs alone and in order: everything the model asked for before it has finished, and nothing after it has started. Those are the calls another may depend on, such as writing a file and then running the tests, and an approval is asked about a call that has not begun. While the approval is pending, the calls after it wait; they run once it is answered, before the model is asked again. See [Tool approvals](approvals.md#several-calls-in-one-answer).

Tools that act on something the next call reads, such as a browser's page, can be kept in order without an approval by sharing a `concurrency_key`: calls of one answer to tools with the same key run one after the other, in the order the model made them, while the rest of the answer still runs alongside them. The browser tools share `browser`:

```python
FunctionTool(func=insert_row, concurrency_key="db")
FunctionTool(func=read_table, concurrency_key="db")
```

A call waiting for its turn holds none of the `max_parallel_tool_calls` places.

It is on by default, and an option of the planner strategy, so each agent decides. Turn it off and every call runs after the one before it, in order:

```python
from domyn.agents.planner_strategy import ToolUseWithThoughtPlannerStrategy

planner = ToolUseWithThoughtPlannerStrategy(parallel_tool_calls=False)
```

or, in YAML:

```yaml
planner_strategies:
  - name: one_at_a_time
    type: tool_use_thought
    parallel_tool_calls: false
```

How many run at the same time at most is the `Runner`'s: `Runner(max_parallel_tool_calls=4)` (default 8). The limit is for the whole turn, sub-agents running together included.

Tools that run together share the conversation's `state`, so a tool that changes it should not assume another one is not changing it at the same time.

## Tool hooks

A hook runs your code around every call of a tool: to check or clean the arguments, to change the result, or to log. Write it with `@hook` and attach it to the tool with `hooks=`:

```python
from domyn.agents.core.decorators import hook
from domyn.agents.hooks import HookPhase


@hook(trigger=HookPhase.PRE_TOOL_CALL)
def strip_query(tool, tool_args):
    tool_args["query"] = tool_args["query"].strip()
    return {"new_tool_args": tool_args}


@hook(trigger=HookPhase.POST_TOOL_CALL)
def shorten_result(tool, result):
    result.data = result.data[:2000]
    return result


@hook(trigger=HookPhase.PRE_TOOL_CALL, is_listener=True)
def log_call(tool, tool_args):
    print(f"Calling {tool.name} with query={tool_args['query']!r}")


tool = FunctionTool(func=search_documents, hooks=[strip_query, shorten_result, log_call])
```

| Trigger | Runs | The function receives | To change something, return |
|---|---|---|---|
| `PRE_TOOL_CALL` | Before the tool runs | `tool`, `tool_args` | `{"new_tool_args": tool_args}` |
| `POST_TOOL_CALL` | After the tool returns | `tool`, `result` (a `ToolResult`, with the return value in `result.data`) | The `ToolResult`, or `{"new_result": result}` |

The function must have parameters with these names: a hook missing one is refused when it is defined. `tool_args` holds the arguments of the call, together with a few keys the runner adds, such as `state` and `conversation_id`.

A hook is an **updater** by default: hooks of this kind run one after the other, each receiving what the previous one returned. With `is_listener=True` it is a **listener**: listeners run concurrently, after the updaters, and what they return is ignored.

`PRE_TOOL_CALL` runs after the decision to run the tool has been taken. A hook that must allow or refuse a call uses `PRE_TOOL_APPROVAL` instead. Every trigger, and hooks on agents, are covered in [Hooks](hooks.md).
