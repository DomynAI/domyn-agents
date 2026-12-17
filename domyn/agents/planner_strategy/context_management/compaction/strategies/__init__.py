"""The replaceable part of compaction: what to do once it is needed.

One module per strategy (``noop``, ``prune_only``, ``two_phase``, ``agentic``), the
interface they share (``base``) and the names configuration gives them (``registry``).
Beside them, the parts of strategies: ``splitter``, ``summarizer``, and ``compact_context``,
the tool ``agentic`` offers the model. ``pruning`` is one level up on purpose: replay
uses it whichever strategy is mounted.

Like the package above, this file imports nothing: a name is imported from its module.
"""
