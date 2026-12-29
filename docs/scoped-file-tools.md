# Milestone 11 — Restricted local file reads

An agent that processes local notes needs a way to read selected input files,
without receiving the host's general filesystem access. The
`agent.file_tools.restricted_file_tool` context manager provides one narrowly
scoped tool, `read_scoped_text`. It is not registered in the default CLI.

## Offline note report

Run the following example from the repository root on a supported POSIX
system. It creates a disposable nonconfidential fixture, reads that exact
file through the runtime, and counts its words. The approval callback is a
deterministic **test double**, not a real human approval service.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.core import Status, Tool, ToolRegistry, run_agent
from agent.file_tools import restricted_file_tool
from agent.permissions import ApprovalRequest, ToolPermission
from agent.planning import SequentialPlanner

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "note.txt").write_text("review the report", encoding="utf-8")

    def fixture_approval(request):
        return request == ApprovalRequest("read_scoped_text", "note.txt")

    with restricted_file_tool(root, ("note.txt",)) as reader:
        registry = ToolRegistry((
            reader,
            Tool("count_words", lambda text: str(len(text.split())), ToolPermission.READ_ONLY),
        ), approval=fixture_approval)
        planner = SequentialPlanner("note report", ("read_scoped_text", "count_words"), registry)
        result = run_agent("note report", "note.txt", planner, registry, max_steps=3)
        assert result.status is Status.COMPLETED
        assert result.output == "3"
        print(result.output)
```

A real host must connect its own trusted approval interface and show the
specific relative path and scope being requested. The tool always has
`APPROVAL_REQUIRED` permission and no automatic retries. Missing or declined
approvals stop the runtime before the file callback. A granted approval is
not a replacement for scope validation. Never use an unconditional allow-all
callback for real inputs.

The same tool can be used by the existing structured model planner. Its
action's `text` is the relative path, not a shell command, URL, glob or JSON
object. Only the trusted host chooses the root, allowlist and byte limit.

## Scope rules

- Pass an absolute, non-filesystem-root input directory and an immutable tuple
  of 1–128 unique exact relative paths. Path strings consist of 1–16 slash-
  separated components of 1–128 ASCII letters, digits, underscores, hyphens
  or dots, with each component starting with a letter or digit. Paths may be
  up to 512 characters. No normalization, absolute paths, dot-prefixed names,
  traversal, backslashes, globs, whitespace or directory listing.
- The root directory is opened when the context is entered and its descriptor
  remains pinned until context exit. Directory-relative opens reject symlinks
  at each step, including a symlink at the root itself. Intermediate objects
  must be directories. Leaves must be regular, single-link files on the
  root's device; different-device paths are refused.
- Pre-open metadata and descriptor checks reject known special files, leaf
  substitutions and detectable changes. Reads consume at most the byte cap
  plus one byte in total, even if a file grows. The default size cap is
  64 KiB per call, configurable from 1 byte to 1 MiB by the host.
- Return exact strict UTF-8 text (including whitespace); fail rather than
  truncate or replace invalid bytes. Reject files that changed detectably
  during the read. Empty files are valid.
- Directory and file descriptors are closed on completion or failure.
  The tool rejects calls after the enclosing scope has closed. Use the
  registry and context in a single trusted host thread.
- No file writes, directory creation, network operations, environment reads,
  commands or credential handling are provided by this tool. It fails closed
  on systems lacking the required POSIX descriptor-relative primitives.

## Trust boundary and limitations

This is a restricted input capability, not an operating-system sandbox. Use a
dedicated local nonconfidential input directory whose contents, ancestors and
mount configuration are controlled by the host. The host may stage copies of
approved documents there. Do not point it at a home directory, source tree
with secrets, virtual filesystem, network mount or locations with untrusted
local writers. The descriptor checks reduce path substitution risks but do
not guarantee isolation from a concurrently malicious local process,
same-device bind mounts, or a hard link whose other name was removed earlier.
Metadata checks are best effort and do not provide a transactional snapshot.
The filesystem is not made read-only; the tool itself does not write.

The registry is the approval boundary; trusted Python code that directly calls
a tool callback bypasses the registry. Do not expose tool objects, this context
manager or arbitrary Python execution to a model. The runtime still has
cooperative deadlines, not hard cancellation of a blocked filesystem call.

File text is untrusted data and may contain instructions or sensitive
information. An observation may subsequently be given to a model adapter
or included in a run result. File approval alone does not authorize remote
transmission, retention, publication or actions suggested by file content.
Use offline adapters and nonconfidential fixtures until the host has reviewed
the relevant privacy and permission boundaries.

Only the file reader is implemented here. HTTP access, file writes, live
provider integrations and automatic disclosure remain out of scope.

## Verification

```sh
python -m unittest discover -s tests -p 'test_file_tools.py' -v
python -m unittest discover -s tests -q
```

The tests use disposable directories and offline adapters. They cover path
rejection, approval denials, links and nonregular objects, file size and
encoding, detectable replacement/growth, descriptor lifetime, and runtime
integration. POSIX-dependent tests are skipped on unsupported platforms;
configuration and fail-closed behavior are still tested.
