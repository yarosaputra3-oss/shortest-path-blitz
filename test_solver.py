#!/usr/bin/env python3
"""Local tests for main.py: hand cases + randomized vs Bellman-Ford.

Run: python3 test_solver.py   (exit 0 = all pass)
No platform interaction; everything is local and deterministic (seeded).
"""

import random
import subprocess
import sys

from main import (
    bidirectional_dijkstra,
    dijkstra_group,
    reachable_group,
    solve_bytes,
    zero_one_bfs_group,
)

FAILURES = []


def check(name, got, expected):
    if got != expected:
        FAILURES.append((name, got, expected))
        print(f"FAIL {name}: got {got!r} expected {expected!r}")


# ---------------------------------------------------------------- hand cases
# (name, input, expected output)
HAND = [
    ("simple 0-based",
     "3 2 1\n0 1 5\n1 2 7\n0 2\n", "12\n"),
    ("simple 1-based (id == N present)",
     "3 2 1\n1 2 5\n2 3 7\n1 3\n", "12\n"),
    ("ambiguous ids 1..N-1 (shift-invariant)",
     "5 2 1\n1 2 5\n2 3 7\n1 3\n", "12\n"),
    ("unreachable",
     "3 1 1\n0 1 5\n0 2\n", "-1\n"),
    ("directed: reverse not allowed",
     "2 1 2\n0 1 5\n0 1\n1 0\n", "5\n-1\n"),
    ("s == t, no edges",
     "1 0 1\n0 0\n", "0\n"),
    ("s == t with self-loop",
     "2 1 1\n0 0 3\n0 0\n", "0\n"),
    ("zero-weight chain beats positive shortcut",
     "4 3 1\n0 1 0\n1 2 0\n0 2 9\n0 2\n", "0\n"),  # node 3 isolated, unused
    ("multi-edge: cheapest wins",
     "2 3 1\n0 1 9\n0 1 2\n0 1 7\n0 1\n", "2\n"),
    ("self-loop does not help",
     "2 2 1\n0 0 0\n0 1 4\n0 1\n", "4\n"),
    ("diamond",
     "4 4 1\n0 1 1\n0 2 10\n1 3 1\n2 3 1\n0 3\n", "2\n"),
    ("0-1 weights",
     "4 4 1\n0 1 1\n1 3 1\n0 2 0\n2 3 1\n0 3\n", "1\n"),
    ("all-zero weights, reachable + unreachable",
     "4 2 2\n0 1 0\n1 2 0\n0 2\n0 3\n", "0\n-1\n"),
    ("multiple queries, same source (grouped Dijkstra)",
     "4 3 3\n0 1 1\n1 2 2\n2 3 3\n0 1\n0 2\n0 3\n", "1\n3\n6\n"),
    ("multiple queries, distinct sources (bidirectional)",
     "4 3 3\n0 1 1\n1 2 2\n2 3 3\n0 3\n1 3\n3 0\n", "6\n5\n-1\n"),
    ("duplicate queries",
     "2 1 3\n0 1 8\n0 1\n0 1\n0 1\n", "8\n8\n8\n"),
    ("large weights (exact big ints)",
     "3 2 1\n0 1 1000000000000\n1 2 1000000000000\n0 2\n",
     "2000000000000\n"),
    ("extra whitespace / blank lines tolerated",
     "  3   2 1 \n\n0 1 5\n 1 2 7\n0 2\n", "12\n"),
    ("no queries",
     "2 1 0\n0 1 5\n", ""),
    ("empty input", "", ""),
    ("zero-weight cycle",
     "3 3 1\n0 1 0\n1 0 0\n1 2 5\n0 2\n", "5\n"),
    ("longer hop count but cheaper",
     "5 5 1\n0 4 100\n0 1 1\n1 2 1\n2 3 1\n3 4 1\n0 4\n", "4\n"),
]


def bellman_ford(n, edges, source):
    dist = [float("inf")] * n
    dist[source] = 0
    for _ in range(n - 1):
        changed = False
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            break
    return dist


def build_adj(n, edges, reverse=False):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        if reverse:
            adj[v].append((u, w))
        else:
            adj[u].append((v, w))
    return adj


def random_tests(trials=400):
    rng = random.Random(20261212)
    total_queries = 0
    for trial in range(trials):
        n = rng.randint(1, 12)
        m = rng.randint(0, 3 * n)
        wmax = rng.choice([0, 1, 2, 5, 20])
        edges = [(rng.randrange(n), rng.randrange(n), rng.randint(0, wmax))
                 for _ in range(m)]
        q = rng.randint(0, 10)
        queries = [(rng.randrange(n), rng.randrange(n)) for _ in range(q)]
        base = rng.choice([0, 1])  # exercise both index conventions
        lines = [f"{n} {m} {q}"]
        lines += [f"{u + base} {v + base} {w}" for u, v, w in edges]
        lines += [f"{s + base} {t + base}" for s, t in queries]
        data = ("\n".join(lines) + "\n").encode()

        expected = []
        cache = {}
        for s, t in queries:
            if s not in cache:
                cache[s] = bellman_ford(n, edges, s)
            d = cache[s][t]
            expected.append("-1" if d == float("inf") else str(d))
        exp = "\n".join(expected) + ("\n" if q else "")
        check(f"random[{trial}] n={n} m={m} wmax={wmax} base={base}",
              solve_bytes(data), exp)
        total_queries += q

        # Direct unit checks of each search routine, all pairs.
        adj = build_adj(n, edges)
        radj = build_adj(n, edges, reverse=True)
        for s in range(n):
            ref = bellman_ford(n, edges, s)
            targets = set(range(n))
            got = dijkstra_group(adj, s, targets)
            for t in range(n):
                exp_d = -1 if ref[t] == float("inf") else ref[t]
                check(f"dijkstra_group t={trial} {s}->{t}",
                      got.get(t, -1), exp_d)
                check(f"bidirectional t={trial} {s}->{t}",
                      bidirectional_dijkstra(adj, radj, s, t), exp_d)
            if wmax <= 1:
                got01 = zero_one_bfs_group(adj, s, targets)
                for t in range(n):
                    exp_d = -1 if ref[t] == float("inf") else ref[t]
                    check(f"zero_one_bfs t={trial} {s}->{t}",
                          got01.get(t, -1), exp_d)
            if wmax == 0:
                gotr = reachable_group(adj, s, targets)
                for t in range(n):
                    exp_d = -1 if ref[t] == float("inf") else 0
                    check(f"reachable t={trial} {s}->{t}",
                          gotr.get(t, -1), exp_d)
    return total_queries


def medium_and_switch_tests():
    rng = random.Random(99)
    # Medium graphs vs Bellman-Ford (exercises bucket levels at scale).
    for trial, wmax in enumerate([3, 10, 10**6]):
        n, m, q = 200, 1200, 12
        edges = [(rng.randrange(n), rng.randrange(n), rng.randint(0, wmax))
                 for _ in range(m)]
        queries = [(rng.randrange(n), rng.randrange(n)) for _ in range(q)]
        lines = [f"{n} {m} {q}"]
        lines += [f"{u} {v} {w}" for u, v, w in edges]
        lines += [f"{s} {t}" for s, t in queries]
        cache, expected = {}, []
        for s, t in queries:
            if s not in cache:
                cache[s] = bellman_ford(n, edges, s)
            d = cache[s][t]
            expected.append("-1" if d == float("inf") else str(d))
        check(f"medium[{trial}] wmax={wmax}",
              solve_bytes(("\n".join(lines) + "\n").encode()),
              "\n".join(expected) + "\n")
    # Force bucket -> heap switch: long path, one distance level per node,
    # > 4096 settled nodes, grouped (2 targets from same source).
    n = 20000
    lines = [f"{n} {n-1} 2"]
    lines += [f"{i} {i+1} 1000000" for i in range(n - 1)]
    lines += [f"0 {n-1}", f"0 {n//2}"]
    check("bucket->heap switch (long path)",
          solve_bytes(("\n".join(lines) + "\n").encode()),
          f"{(n-1)*1000000}\n{(n//2)*1000000}\n")


def subprocess_smoke():
    proc = subprocess.run(
        [sys.executable, "main.py"],
        input=b"3 2 1\n0 1 5\n1 2 7\n0 2\n",
        capture_output=True, timeout=30,
    )
    check("subprocess smoke stdout", proc.stdout.decode(), "12\n")
    check("subprocess smoke rc", proc.returncode, 0)


def main():
    for name, data, expected in HAND:
        check(f"hand: {name}", solve_bytes(data.encode()), expected)
    print(f"hand cases: {len(HAND)}")
    nq = random_tests()
    print(f"random graphs: 400 (queries via solve_bytes: {nq}; "
          f"plus all-pairs unit checks per routine)")
    medium_and_switch_tests()
    print("medium + switch cases: 4")
    subprocess_smoke()
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURE(S)")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
