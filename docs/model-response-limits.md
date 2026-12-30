# Milestone 15 — Bound model decision payloads

The model adapter returns untrusted JSON text. Exact schema validation and a
registered tool allowlist already existed, but the parser accepted arbitrarily
long strings and escaped lone UTF-16 surrogate code points. For example, a
synthetic model could send a 65,537-byte action text, which reached the local
tool callback, or a finish string containing an escaped lone surrogate,
which was accepted despite being impossible to encode as strict UTF-8.

The model response boundary now enforces fixed per-decision byte budgets and
valid Unicode text before any action or completion is accepted.

| Limit | Maximum (inclusive) |
| --- | ---: |
| Raw JSON response, strict UTF-8 encoded size | 512 KiB (524,288 bytes) |
| Decoded action text or finish output | 64 KiB (65,536 bytes) |
| Decoded tool name | 256 bytes |

The raw limit applies to the entire JSON response, including formatting,
whitespace and escapes, before JSON decoding. A code-point length check
rejects strings already known to be too large before allocating an encoded
copy. The encoded size is checked too, because multibyte Unicode can exceed
a byte budget before reaching the equivalent character count.

Decoded string fields are checked separately: JSON escapes can introduce
invalid lone surrogates even when the raw JSON was valid UTF-8. Valid
multilingual text, correctly paired escapes, empty strings and whitespace
are preserved. The parser neither normalizes nor truncates text. The existing
exact schema, duplicate-key rejection and registered tool name checks remain.

## Runtime behavior

A limit or encoding violation raises `ModelResponseError`. Through
`ModelPlanner`, the bounded runtime returns a failed result with no successful
final output and no approval request or tool execution for the rejected
decision. Any earlier accepted observations remain part of the result.
Reported error messages do not echo the offending response or its fields.

These are default limits for the structured model path only. The original
deterministic CLI and trusted Python planner behavior are unchanged. A host
that registers tools for use by a model must choose names within the tool
name limit.

## Reproduce and verify offline

```python
import json
from agent.models import MAX_DECISION_TEXT_BYTES, ModelResponseError, parse_decision

raw = json.dumps({"type": "finish", "output": "x" * (MAX_DECISION_TEXT_BYTES + 1)})
try:
    parse_decision(raw, ())
except ModelResponseError:
    print("oversized output rejected")
else:
    raise AssertionError("Oversized output was accepted")
```

```sh
python -m unittest discover -s tests -p 'test_model_limits.py' -v
python -m unittest discover -s tests -q
```

The focused regression suite exercises exact boundaries, multibyte text,
escape expansion, invalid Unicode both before and after JSON decoding,
registered name limits, preservation of earlier observations and rejection
before approval or tool execution.

## Safety limitations

This is a local parser and decision-payload guard, not a streaming transport
limit, sandbox or complete memory budget. A model adapter may already have
buffered its response before returning the string. Live adapters must enforce
their own request and response size limits and transport deadlines before
buffering; this module does not activate any live provider or network access.

The byte caps do not apply to the model request, host-supplied input, memory
or tool-returned observations. They do not make valid text safe for arbitrary
tools: paths, URLs, commands and instruction-like text still require the
appropriate tool-specific validation and permission checks. Valid UTF-8 can
include control characters. No change to repository access or runtime approval
policy is involved.
