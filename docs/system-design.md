# System design exercises

## First experiment: local JSON inspection

A CLI avoids a server and persistent storage. The current inspector reads a JSON file locally and reports a small summary. For larger inputs, measure peak memory and latency before selecting a streaming approach. Consider malformed input, file permissions, and Unicode in future tests.
