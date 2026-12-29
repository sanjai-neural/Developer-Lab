# Milestone 9 — Host-driven task scheduling

The agent can queue one-shot, host-defined run requests for a particular instant.
Scheduling is separate from planning and execution: a trusted host selects the goal,
input, planner, due time, and budget, then explicitly asks the scheduler to attempt
due work. It uses the existing agent runtime, including permission checks, exact
human approvals, cooperative deadlines and opt-in safe tool retries.

## Offline example

The following example uses a fixed clock instant for reproducibility. It works
with the existing offline planner, without waiting for or importing a workflow
engine, contacting a service, or opening a database.

```python
from datetime import datetime, timedelta, timezone

from agent.planner import local_registry, offline_planner
from agent.scheduling import ScheduledTask, TaskScheduler

scheduler = TaskScheduler(local_registry())
due = datetime(2030, 1, 1, 12, tzinfo=timezone.utc)

scheduler.schedule(ScheduledTask(
    "note-report", due, "normalize and count", "  hello   world  ",
    offline_planner, max_steps=3,
))

assert scheduler.run_due(due - timedelta(seconds=1)) == ()
runs = scheduler.run_due(due)
assert len(runs) == 1
assert runs[0].task_id == "note-report"
assert runs[0].result.status.value == "completed"
assert runs[0].result.output == "2"
assert scheduler.pending() == ()
assert scheduler.run_due(due) == ()  # not silently repeated
```

A real host could choose a due instant using
`datetime.now(timezone.utc) + timedelta(minutes=5)` and later pass
`datetime.now(timezone.utc)` to `run_due` when it is ready to execute.
No clock-driven worker is started by this module.

## Queue and execution contract

- Each pending request has a unique case-sensitive ID of 1–64 ASCII characters,
  starting with a letter (then letters, digits, underscore or hyphen).
  Requests are immutable; a host can cancel and explicitly schedule a new one.
- Due times and tick times must be timezone-aware datetimes. They are normalized
  to UTC; the host is responsible for selecting valid local times and handling
  daylight-saving ambiguities. Naive datetimes are rejected.
- The in-memory queue defaults to 32 pending tasks (configurable 1–128). A
  duplicate pending ID or full queue is rejected without eviction or replacement.
  `pending()` returns an immutable tuple of requests in due-time order.
- `run_due(now, max_tasks=1)` attempts only tasks due at the supplied instant,
  up to the explicit batch limit (1–16). Equal due times run in insertion order.
  It does not continuously poll the clock or execute newly due tasks mid-tick.
- Each attempt removes its request before executing it and yields a
  `TaskRun(task_id, due_at, result)`. Failed, denied, timed-out or
  budget-exhausted runs are not automatically retried or rescheduled by the
  scheduler. Other independently queued jobs in the selected batch can still
  run. Existing within-run retries remain opt-in and read-only.
- A host can explicitly schedule a new request with a previously completed or
  cancelled ID. IDs identify pending requests, not durable idempotency keys.
  Each attempt starts a fresh runtime state with empty session memory. Supply a
  fresh planner per task if it contains mutable model state.

## Boundaries and limitations

The scheduler is a single-threaded, host-controlled queue, not an operating
system scheduler, cron parser, recurring task service, database, or durable job
runner. It never starts a background thread, daemon, external integration, or
file write. The host chooses when to invoke it; missed ticks do not cause work
until the next explicit tick. A tick prevents reentrant execution or queue
mutation, but instances are not thread-safe. Cancellation affects pending work
only. Execution is serial and each task retains its own existing run and tool
deadlines, not a hard deadline across a batch. The optional injected clock
must be monotonic; it governs execution deadlines, not the calendar schedule.

The scheduler does not grant tools permission. Only register trusted tools and
provide a real human approval callback when necessary. Never configure blanket
approval for scheduled tasks. A missing approval is a terminal result, not a
promise that the task will execute later. The existing cooperative timeout
cannot forcibly interrupt arbitrary synchronous code.

An interrupted or crashing process may lose pending tasks and results. Removing
a request before its attempt prevents automatic in-memory replay, but does not
provide durable exactly-once delivery or evidence that a side effect did not
occur. If a tick is interrupted, earlier results from that batch may not reach
the host. Durable queues, authenticated task creation, recovery and per-call
audit evidence require later milestones.

Task goals, input and results may be sensitive. Keep queue instances and
returned results inside the trusted host boundary; their repr omits payloads,
but the values are still present on the objects. No automatic logging,
persistence, model access to the queue, secret storage, or external actions are
introduced.
