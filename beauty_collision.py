"""Complete LETTER SIDs without expanding any token vocabulary."""
from collections import defaultdict
import numpy as np


def assign(rows, seen, state, seed, width=512):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row["clusters"])
        if len(key)!=3 or not all(type(v) is int and 0<=v<width for v in key):
            raise ValueError("Invalid raw LETTER code")
        groups[key].append(int(row["item_id"]))
    ids = {i for group in groups.values() for i in group}
    if not rows or len(ids)!=len(rows) or not seen.issubset(ids):
        raise ValueError("Missing or repeated item")
    # Keep upstream order and one RNG permutation per original triple. Reserve
    # every original slot before assigning any overflow into a destination.
    rng = np.random.default_rng(seed)
    used = {k:min(len(v),width) for k,v in groups.items()}
    mapping, free, pending = {}, {}, []
    cost = 0.0
    overflow = 0
    for (a,b,c), items in groups.items():
        key = (a,b,c)
        suffix = rng.permutation(width).tolist()
        extra = len(items)-width
        if extra>0:
            overflow += 1
            unseen = sorted(i for i in items if i not in seen)
            if len(unseen)<extra:
                raise ValueError("Overflow would require moving a seen item")
            # Cost of moving to the nearest available third centroid, keeping
            # the first two levels fixed. CPU float64, ties by item and token.
            books = [state[f"codebooks.{j}"].detach().cpu().double().numpy() for j in range(3)]
            cf = state["cf_embeddings"].detach().cpu().double().numpy()
            if books[2].shape[0]!=width:
                raise ValueError("Wrong checkpoint width")
            residual = cf[unseen]-books[0][a]-books[1][b]
            z = books[2]
            dist = (z*z).sum(1)[None,:]-2*(residual@z.T)
            dist -= dist[:,c,None].copy()
            if not np.isfinite(dist).all():
                raise ValueError("Invalid distance")
            chosen = set()
            for _ in range(extra):
                for t in range(width):
                    if used.get((a,b,t),0)>=width:
                        dist[:,t]=np.inf
                r,t = map(int,np.unravel_index(dist.argmin(),dist.shape))
                if not np.isfinite(dist[r,t]):
                    raise ValueError("No free slot for this two-token prefix")
                target = (a,b,t)
                used[target] = used.get(target,0)+1
                pending.append((unseen[r],target))
                chosen.add(unseen[r])
                cost += float(dist[r,t])
                dist[r,:]=np.inf
            items = [i for i in items if i not in chosen]
        for i,k in zip(items,suffix):
            mapping[i]=[a,width+b,2*width+c,3*width+k]
    # For new arrivals, draw from only the unoccupied suffixes. This cannot
    # change any originally valid SID or the permutation stream above.
    occupied = defaultdict(set)
    for a,b,c,k in mapping.values():
        occupied[a,b-width,c-2*width].add(k-3*width)
    for i,key in pending:
        if key not in free:
            free[key]=[int(k) for k in rng.permutation(width) if k not in occupied[key]]
        a,b,c=key
        mapping[i]=[a,width+b,2*width+c,3*width+free[key].pop()]
    if set(mapping)!=ids or len({tuple(v) for v in mapping.values()})!=len(ids):
        raise ValueError("Nonunique full SID")
    return mapping, dict(items=len(ids),seen=len(seen),unique_triples=len(groups),
                         max_group=max(map(len,groups.values())),overflow_groups=overflow,
                         moved_unseen=len(pending),moved_seen=0,delta_squared_error=cost)
