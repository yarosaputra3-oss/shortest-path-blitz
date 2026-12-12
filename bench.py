#!/usr/bin/env python3
"""Local benchmark for main.py on large sparse graphs.

Generation time is NOT counted; only solve_bytes() (parse + build + search)
is timed, in-process. Run: python3 bench.py
"""

import gc
import random
import resource
import time

from main import solve_bytes


def make_input(n, edges, queries):
    parts = [f"{n} {len(edges)} {len(queries)}"]
    parts += [f"{u} {v} {w}" for u, v, w in edges]
    parts += [f"{s} {t}" for s, t in queries]
    return ("\n".join(parts) + "\n").encode()


def random_sparse(rng, n, m, wmax=10):
    return [(rng.randrange(n), rng.randrange(n), rng.randint(1, wmax))
            for _ in range(m)]


def run(name, data):
    t0 = time.perf_counter()
    out = solve_bytes(data)
    dt = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    lines = out.count("\n")
    print(f"{name}: input {len(data)/1e6:.1f} MB, {lines} answers, "
          f"{dt:.2f} s, peak RSS so far {rss_mb:.0f} MB")
    return dt


def main():
    gc.disable()  # mirror solver main() under judge conditions
    rng = random.Random(42)

    # A: grouped queries -- 5 sources x 10 targets on one big sparse graph.
    n, m = 200_000, 1_000_000
    edges = random_sparse(rng, n, m)
    sources = [rng.randrange(n) for _ in range(5)]
    queries = [(s, rng.randrange(n)) for s in sources for _ in range(10)]
    data_a = make_input(n, edges, queries)
    run(f"A grouped   N={n} M={m} Q=50 (5 sources)", data_a)

    # B: same graph, 20 single-target sources -> bidirectional Dijkstra.
    queries_b = [(rng.randrange(n), rng.randrange(n)) for _ in range(20)]
    run(f"B bidir     N={n} M={m} Q=20 (20 sources)",
        make_input(n, edges, queries_b))

    # F: same graph, 25 sources x 2 targets -> bidirectional per target
    # (avg degree 5, group size 2 <= bidir_limit 4).
    queries_f = [(rng.randrange(n), rng.randrange(n)) for _ in range(50)]
    # rebuild as 25 sources x 2 to exercise grouping decision
    src_f = [rng.randrange(n) for _ in range(25)]
    queries_f = [(s, rng.randrange(n)) for s in src_f for _ in range(2)]
    run(f"F bidir x2  N={n} M={m} Q=50 (25 sources x2)",
        make_input(n, edges, queries_f))
    del edges, data_a

    # C: parse+build overhead only (Q=0), same size.
    edges = random_sparse(rng, n, m)
    run(f"C parse     N={n} M={m} Q=0", make_input(n, edges, []))
    del edges

    # D: worst case for bidirectional: a long directed path, 1 far query.
    n2 = 500_000
    path = [(i, i + 1, 1) for i in range(n2 - 1)]
    run(f"D path      N={n2} M={n2-1} Q=1 (0 -> {n2-1})",
        make_input(n2, path, [(0, n2 - 1)]))
    del path

    # E: 0-1 weights, grouped (0-1 BFS path).
    n3, m3 = 200_000, 1_000_000
    edges01 = [(rng.randrange(n3), rng.randrange(n3), rng.randint(0, 1))
               for _ in range(m3)]
    queries_e = [(s, rng.randrange(n3)) for s in sources for _ in range(10)]
    run(f"E 0-1 BFS   N={n3} M={m3} Q=50 (5 sources)",
        make_input(n3, edges01, queries_e))


if __name__ == "__main__":
    main()
