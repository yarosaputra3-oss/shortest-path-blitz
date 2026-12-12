# Shortest Path Solver

A fast, stdlib-only Python solver for batched shortest-path queries on
directed graphs with non-negative integer weights.

## Usage

Input (stdin): first line `N M Q`, then `M` edges `u v w`, then `Q`
queries `s t`. Node ids may be 0-based or 1-based (auto-detected).
Output: one distance per query, `-1` if unreachable.

```bash
python3 main.py < input.txt
python3 test_solver.py   # correctness tests vs Bellman-Ford
python3 bench.py         # large sparse-graph benchmark
```

## Approach

- One-shot C-speed tokenisation and int conversion of the whole input.
- Queries grouped per source; duplicates and `s == t` answered directly.
- Few targets per source: bidirectional Dijkstra.
- Many targets per source: single Dijkstra with early stop, using
  distance-level buckets with an adaptive switch to a binary heap.
- Special cases: all-zero weights (reachability DFS) and {0,1} weights
  (0-1 BFS).

## Verification

- 22 hand cases, 400 random small graphs vs Bellman-Ford, medium graphs
  and a forced bucket-to-heap switch case: all pass.
- Benchmark (Python 3.12): N=200k, M=1M, Q=50 grouped queries in ~3.9s
  including parse; parse+build floor ~1.5s per 1M edges.
