"""What a track sounds like, as numbers: the style model's embeddings, kept and compared.

The style model (tagger.py) turns each ~2-second stretch of audio into an "embedding": 1280 numbers that describe
how it sounds (timbre, texture, production, style), one a second. Two stretches that sound alike get embeddings that
point the same way. That makes questions answerable that our own measurements can't: does this track sound like my
others, which of its sections sounds like the reference's chorus, which of my tracks sound like each other.

Everything here is plain numpy, so it can be tested without the model:
- encode / decode: a vector as a short text (float16, base64), small enough to keep in a result's JSON;
- cosine, centroid, spread: how alike two vectors are, the average of several, how far several stray from it;
- section_vectors: one vector per section of a track, from the per-second embeddings;
- kmeans, best_k: groups among a musician's tracks ("sub-styles");
- percentile: a raw similarity read against a baseline of unrelated tracks ("closer than 80% of unrelated pairs"),
  since a cosine on its own means little;
- pca_2d: tracks placed on a flat map, for a picture.

Vectors are only ever compared with vectors from the same model (the "model" stored next to each), so a change
of model, or the test stand-in, never mixes two different spaces.
"""

import base64

import numpy as np

DIM = 1280
MIN_GROUP_TRACKS = 6  # groups ("sub-styles") need at least two tracks per group of the smallest split (k = 2, 3)


def l2norm(v):
    """The vector scaled to length 1 (a zero vector stays zero)."""
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def encode(v):
    """A vector -> short text for JSON: float16, base64 (1280 numbers -> about 3.4 KB)."""
    return base64.b64encode(np.asarray(v, dtype=np.float16).tobytes()).decode("ascii")


def decode(s):
    """encode()'s text -> the vector (float32)."""
    return np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32)


def cosine(a, b):
    """How alike two vectors point: 1 the same direction, 0 unrelated, -1 opposite."""
    a, b = l2norm(a), l2norm(b)
    return float(np.dot(a, b)) if a.any() and b.any() else 0.0


def centroid(vecs):
    """The average direction of several vectors (normalised), or None for none."""
    vecs = [l2norm(v) for v in vecs]
    return l2norm(np.mean(vecs, axis=0)) if vecs else None


def spread(vecs):
    """How far several vectors stray from their average: the mean cosine distance (1 - cosine) to the centroid.
    0 when they all point the same way; None for fewer than two."""
    if len(vecs) < 2:
        return None
    c = centroid(vecs)
    return float(np.mean([1 - cosine(v, c) for v in vecs]))


def section_vectors(patch_embs, patch_sec, sections, patch_len=2.048):
    """One vector per section: the average of the per-second embeddings whose patch is centred inside the section's
    [start, end), normalised. patch i covers i * patch_sec to i * patch_sec + patch_len seconds. A section too short
    to hold a patch centre takes the patch centred nearest its middle, so every section gets a vector.
    sections: [{"start": s, "end": s, ...}] -> [vector, ...] in the same order ([] with no patches)."""
    pe = np.asarray(patch_embs, dtype=np.float32)
    if pe.ndim != 2 or not len(pe):
        return []
    centres = np.arange(len(pe)) * patch_sec + patch_len / 2
    out = []
    for s in sections:
        inside = (centres >= s["start"]) & (centres < s["end"])
        if inside.any():
            out.append(l2norm(pe[inside].mean(axis=0)))
        else:
            out.append(l2norm(pe[int(np.argmin(np.abs(centres - (s["start"] + s["end"]) / 2)))]))
    return out


def kmeans(vecs, k, iters=50, seed=0):
    """Plain k-means on normalised vectors, by cosine (spherical k-means): -> (labels, centres). Starts from the
    k-means++ choice of seeds with a fixed random seed, so the same input always gives the same groups."""
    x = np.array([l2norm(v) for v in vecs])
    rng = np.random.default_rng(seed)
    centres = [x[rng.integers(len(x))]]
    while len(centres) < k:  # k-means++: each next seed far from the ones chosen
        d = np.min([1 - x @ c for c in centres], axis=0).clip(0)
        centres.append(x[rng.choice(len(x), p=d / d.sum())] if d.sum() > 0 else x[rng.integers(len(x))])
    centres = np.array(centres)
    labels = None
    for _ in range(iters):
        new = np.argmax(x @ centres.T, axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        centres = np.array([l2norm(x[labels == j].mean(axis=0)) if (labels == j).any() else centres[j]
                            for j in range(k)])
    return labels, centres


def silhouette(vecs, labels):
    """How well each vector sits in its own group rather than the next nearest (cosine distance), averaged: -1 to 1,
    higher is clearer. 0 when there's only one group."""
    x = np.array([l2norm(v) for v in vecs])
    labels = np.asarray(labels)
    groups = sorted(set(labels.tolist()))
    if len(groups) < 2:
        return 0.0
    d = 1 - x @ x.T
    scores = []
    for i in range(len(x)):
        own = labels == labels[i]
        if own.sum() < 2:
            scores.append(0.0)  # a group of one says nothing about fit
            continue
        a = d[i, own].sum() / (own.sum() - 1)
        b = min(d[i, labels == g].mean() for g in groups if g != labels[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


def best_k(vecs, ks=(2, 3, 4), min_silhouette=0.25):
    """The number of groups that splits the vectors most clearly, judged by the silhouette, or None when there
    are too few vectors (MIN_GROUP_TRACKS) or no split is clear (silhouette below min_silhouette, the usual
    threshold below which clusters are considered not to be there)."""
    if len(vecs) < MIN_GROUP_TRACKS:
        return None
    best = None
    for k in ks:
        if k * 2 > len(vecs):  # each group needs at least two tracks to mean anything
            break
        labels, _ = kmeans(vecs, k)
        s = silhouette(vecs, labels)
        if s >= min_silhouette and (best is None or s > best[1]):
            best = (k, s, labels)
    return best and {"k": best[0], "silhouette": round(best[1], 3), "labels": best[2].tolist()}


def percentile(sim, baseline):
    """The share of unrelated pairs (baseline: their cosines) that are less alike than sim, 0-100. None without a
    baseline. "Closer than 80% of unrelated pairs" reads far better than a bare cosine of 0.71."""
    base = np.sort(np.asarray(baseline, dtype=np.float32))
    if not len(base):
        return None
    return round(100.0 * float(np.searchsorted(base, sim, side="left")) / len(base), 1)


def pca_2d(vecs):
    """Vectors -> (x, y) points on the plane that shows their differences best (the first two principal
    components, by SVD). Fewer than two vectors: all at the origin."""
    x = np.array([l2norm(v) for v in vecs])
    if len(x) < 2:
        return [(0.0, 0.0)] * len(x)
    x = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    pts = u[:, :2] * s[:2]
    if pts.shape[1] < 2:
        pts = np.hstack([pts, np.zeros((len(pts), 1))])
    return [(round(float(a), 4), round(float(b), 4)) for a, b in pts]
