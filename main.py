#!/usr/bin/env python3.13
"""Shortest Path Blitz solver.

Input (stdin, whitespace separated):
    N M Q
    M lines: u v w     directed edge u -> v, integer weight w >= 0
    Q lines: s t
Output: one line per query, exact minimum distance s -> t, or -1.

Node indexing is not specified in the brief, so it is detected from data:
  * any id == 0            -> 0-based
  * else any id == N       -> 1-based (ids are 1..N, shifted by -1)
  * else (all ids in 1..N-1, or all in a strict subset): ambiguous, but
    harmless -- interpreting them as 0-based vs 1-based only relabels every
    node uniformly, which preserves all distances. We keep them as-is.

Strategy (adaptive, all exact for w >= 0):
  * Queries grouped by source. A source with many distinct targets is
    answered by ONE Dijkstra run with early stop once every target of
    that source has been settled (popped from the heap).
  * A source with few targets uses bidirectional Dijkstra per target
    (forward + reverse graph), which typically explores far less of a
    branching sparse graph. The crossover depends on average degree:
    limit is 4 targets/source at avg degree >= 4, 2 at >= 2.5, else 1
    (path/tree-like graphs gain little from bidirectionality, and
    unreachable targets can make it explore both components).
    Repeated identical queries are cached.
  * Special cases by max edge weight: all-zero weights -> plain DFS/BFS
    reachability; weights in {0,1} -> 0-1 BFS (deque) instead of a heap.
    Both still group by source with early stop.

Complexities (per source group): Dijkstra O((M' + N') log N') over the
explored subgraph; bidirectional similar over the two explored frontiers;
0-1 BFS / reachability O(M' + N'). Memory O(N + M).
"""

import gc
import sys
from collections import deque
from heapq import heapify, heappop, heappush

INF = float("inf")


def dijkstra_group(adj, source, targets):
    """Exact distances from source to each node in `targets` (a set).

    Early-stops as soon as every target has been settled.
    Returns dict target -> distance (missing target = unreachable).

    Bucket-first Dijkstra: nodes are grouped in dict buckets keyed by
    tentative distance, with a small heap over distinct distance values
    only. When many nodes share few distance levels (small integer
    weights on a branching graph) this avoids a heap push/pop per edge
    relaxation and measured ~2x faster than plain heap Dijkstra locally.
    When distance levels proliferate (~one per settled node: huge
    weights or path-like graphs) it switches mid-run to plain heap
    Dijkstra, reusing dist[] and the current frontier, so the downside
    is bounded to the first few thousand settled nodes.
    """
    dist = [INF] * len(adj)
    dist[source] = 0
    remaining = set(targets)
    found = {}
    push, pop = heappush, heappop

    buckets = {0: [source]}
    level_heap = [0]
    buckets_created = 1
    settled = 0
    done = bytearray(len(adj))
    heap = None  # set when switching to plain heap Dijkstra

    while level_heap and remaining:
        if settled > 4096 and buckets_created * 2 > settled:
            # Too many distance levels: convert frontier to a node heap.
            heap = [(d, v) for d, nodes in buckets.items() for v in nodes]
            heapify(heap)
            buckets = None
            break
        d = pop(level_heap)
        bucket = buckets.pop(d, None)
        if bucket is None:
            continue
        for u in bucket:
            if done[u] or dist[u] != d:
                continue
            done[u] = 1
            settled += 1
            if u in remaining:
                found[u] = d
                remaining.discard(u)
                if not remaining:
                    return found
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    b = buckets.get(nd)
                    if b is None:
                        buckets[nd] = [v]
                        push(level_heap, nd)
                        buckets_created += 1
                    else:
                        b.append(v)

    if heap is not None:
        while heap and remaining:
            d, u = pop(heap)
            if done[u] or d != dist[u]:
                continue
            done[u] = 1
            if u in remaining:
                found[u] = d
                remaining.discard(u)
                if not remaining:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))
    return found


def zero_one_bfs_group(adj, source, targets):
    """0-1 BFS (all weights 0 or 1); same contract as dijkstra_group."""
    dist = [INF] * len(adj)
    dist[source] = 0
    dq = deque([source])
    done = bytearray(len(adj))
    remaining = set(targets)
    found = {}
    while dq and remaining:
        u = dq.popleft()
        if done[u]:
            continue
        done[u] = 1
        d = dist[u]
        if u in remaining:
            # Deque pops are in non-decreasing distance order, so the
            # first pop of a node carries its final distance.
            found[u] = d
            remaining.discard(u)
            if not remaining:
                break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                if w:
                    dq.append(v)
                else:
                    dq.appendleft(v)
    return found


def reachable_group(adj, source, targets):
    """All weights are 0: distance is 0 if reachable, else unreachable."""
    seen = bytearray(len(adj))
    seen[source] = 1
    stack = [source]
    remaining = set(targets)
    found = {}
    while stack and remaining:
        u = stack.pop()
        if u in remaining:
            found[u] = 0
            remaining.discard(u)
            if not remaining:
                break
        for v, _w in adj[u]:
            if not seen[v]:
                seen[v] = 1
                stack.append(v)
    return found


def bidirectional_dijkstra(adj, radj, source, target):
    """Exact single-pair distance, or -1. Correct for w >= 0 incl. w == 0.

    mu = best complete s-t path seen so far (via a meeting node or a
    crossing edge; tentative opposite-side distances still correspond to
    real paths, so mu is always a valid upper bound). Stop when the sum
    of both heap minima >= mu: no unexplored path can beat mu.
    Dict distances keep this O(frontier), not O(N), for local searches.
    """
    if source == target:
        return 0
    dist_f = {source: 0}
    dist_r = {target: 0}
    heap_f = [(0, source)]
    heap_r = [(0, target)]
    mu = INF
    push, pop = heappush, heappop
    while heap_f and heap_r:
        # Clean stale heap tops so the termination test uses true minima.
        while heap_f and heap_f[0][0] != dist_f.get(heap_f[0][1]):
            pop(heap_f)
        while heap_r and heap_r[0][0] != dist_r.get(heap_r[0][1]):
            pop(heap_r)
        if not heap_f or not heap_r:
            break
        if heap_f[0][0] + heap_r[0][0] >= mu:
            break
        if heap_f[0][0] <= heap_r[0][0]:
            d, u = pop(heap_f)
            other = dist_r.get(u)
            if other is not None and d + other < mu:
                mu = d + other
            for v, w in adj[u]:
                nd = d + w
                if nd < dist_f.get(v, INF):
                    dist_f[v] = nd
                    push(heap_f, (nd, v))
                    other = dist_r.get(v)
                    if other is not None and nd + other < mu:
                        mu = nd + other
        else:
            d, u = pop(heap_r)
            other = dist_f.get(u)
            if other is not None and d + other < mu:
                mu = d + other
            for v, w in radj[u]:  # radj edge u<-v means original v -> u
                nd = d + w
                if nd < dist_r.get(v, INF):
                    dist_r[v] = nd
                    push(heap_r, (nd, v))
                    other = dist_f.get(v)
                    if other is not None and nd + other < mu:
                        mu = nd + other
    return mu if mu != INF else -1


def solve_bytes(data: bytes) -> str:
    if not data.strip():
        return ""
    # One-shot C-speed tokenisation + int conversion of the whole input.
    nums = list(map(int, data.split()))
    if len(nums) < 3:
        return ""
    n, m, q = nums[0], nums[1], nums[2]
    # Defensive clamp if input is truncated (spec says it will not be).
    avail = (len(nums) - 3) // 1
    m = max(0, min(m, avail // 3))
    q = max(0, min(q, (avail - 3 * m) // 2))

    e0 = 3
    e1 = e0 + 3 * m
    us = nums[e0:e1:3]
    vs = nums[e0 + 1:e1:3]
    ws = nums[e0 + 2:e1:3]
    ss = nums[e1:e1 + 2 * q:2]
    ts = nums[e1 + 1:e1 + 2 * q:2]
    del nums

    # Detect 0-based vs 1-based (see module docstring).
    ids_min = INF
    ids_max = -1
    for part in (us, vs, ss, ts):
        if part:
            lo = min(part)
            hi = max(part)
            if lo < ids_min:
                ids_min = lo
            if hi > ids_max:
                ids_max = hi
    offset = 1 if (ids_min >= 1 and ids_max == n) else 0
    size = max(n, ids_max - offset + 1, 1)

    max_w = max(ws) if ws else 0

    # Group queries by source; answer s == t and duplicates directly.
    answers = [None] * q
    groups = {}          # source -> {target: [query indices]}
    for i in range(q):
        s = ss[i] - offset
        t = ts[i] - offset
        if s == t:
            answers[i] = 0
        else:
            groups.setdefault(s, {}).setdefault(t, []).append(i)

    # Reverse graph only pays off for few-target sources (bidirectional).
    avg_deg = m / size if size else 0
    bidir_limit = 4 if avg_deg >= 4 else 2 if avg_deg >= 2.5 else 1
    need_reverse = max_w > 1 and any(
        len(tg) <= bidir_limit for tg in groups.values())

    adj = [[] for _ in range(size)]
    if need_reverse:
        radj = [[] for _ in range(size)]
        for u, v, w in zip(us, vs, ws):
            u -= offset
            v -= offset
            if u != v:  # self-loop with w >= 0 can never improve a path
                adj[u].append((v, w))
                radj[v].append((u, w))
    else:
        radj = None
        for u, v, w in zip(us, vs, ws):
            u -= offset
            v -= offset
            if u != v:
                adj[u].append((v, w))
    del us, vs, ws, ss, ts

    for s, target_map in groups.items():
        targets = set(target_map)
        if max_w == 0:
            found = reachable_group(adj, s, targets)
            for t, idxs in target_map.items():
                ans = found.get(t, -1)
                for i in idxs:
                    answers[i] = ans
        elif max_w == 1:
            found = zero_one_bfs_group(adj, s, targets)
            for t, idxs in target_map.items():
                ans = found.get(t, -1)
                for i in idxs:
                    answers[i] = ans
        elif len(targets) <= bidir_limit:
            for t, idxs in target_map.items():
                ans = bidirectional_dijkstra(adj, radj, s, t)
                for i in idxs:
                    answers[i] = ans
        else:
            found = dijkstra_group(adj, s, targets)
            for t, idxs in target_map.items():
                ans = found.get(t, -1)
                for i in idxs:
                    answers[i] = ans

    return "\n".join(map(str, answers)) + ("\n" if q else "")


def main() -> None:
    # One-shot process, acyclic data structures: cyclic GC only costs time
    # (measured 7-35% on the local benchmark). Refcounting still frees.
    gc.disable()
    # Harness mode (make.fun program/v1): one case file <id>.in under
    # MAKEFUN_INPUT_DIR (default /input), answer to <id>.out under
    # MAKEFUN_OUTPUT_DIR (default /output), stdin closed. Without input
    # files there, fall back to stdin -> stdout (the brief's wording).
    import os

    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if not names:
        sys.stdout.buffer.write(solve_bytes(sys.stdin.buffer.read()).encode())
        return
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        out = solve_bytes(data)
        if not out:
            out = "\n"
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write(out)


if __name__ == "__main__":
    main()
