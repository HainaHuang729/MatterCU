"""Periodic geometry and occupational symmetry orbits of a finite supercell."""

from itertools import combinations, product
from math import comb

import numpy as np
from scipy.spatial import cKDTree


def _translations(bounds):
    return np.array(list(product(*(range(-int(n), int(n) + 1) for n in bounds))))


def shortest_image(lattice):
    """Shortest nonzero lattice translation, including combinations in oblique cells."""
    upper = np.linalg.norm(lattice, axis=1).min()
    dual_norm = np.linalg.norm(np.linalg.inv(lattice), axis=0)
    shifts = _translations(np.ceil(upper * dual_norm))
    return float(np.linalg.norm(shifts[np.any(shifts, axis=1)] @ lattice, axis=1).min())


def site_distances(material):
    """Exact minimum-image distances between sites, also for unreduced lattice bases."""
    cell = material.lattice
    frac = material.frac_coords
    delta = frac[:, None, :] - frac[None, :, :]
    delta -= np.rint(delta)
    cart = delta @ cell
    distances = np.linalg.norm(cart, axis=-1)
    metric = cell @ cell.T
    if not np.allclose(metric, np.diag(np.diag(metric)), atol=1e-12, rtol=0):
        # A closer image must have every fractional component within R * |a_i*|.
        bounds = np.floor(0.5 + distances.max() * np.linalg.norm(np.linalg.inv(cell), axis=0) + 1e-12)
        for shift in _translations(bounds) @ cell:
            distances = np.minimum(distances, np.linalg.norm(cart + shift, axis=-1))
    return distances


def site_permutations(material):
    """All species-preserving space-group permutations modulo the supercell translations.

    An integer rotation maps each basis vector to a lattice vector of the same
    length and preserves the Gram matrix. One anchor site then fixes the translation.
    """
    cell = material.lattice
    gram = cell @ cell.T
    squared_lengths = np.diag(gram)
    tolerance = 1e-7 * squared_lengths.max()
    dual_norm = np.linalg.norm(np.linalg.inv(cell), axis=0)
    vectors = _translations(np.ceil(np.sqrt(squared_lengths.max() + tolerance) * dual_norm))
    lengths = np.sum((vectors @ cell) ** 2, axis=1)
    shells = [vectors[np.abs(lengths - value) <= tolerance] for value in squared_lengths]
    frac = material.frac_coords % 1.0
    tree = cKDTree(frac, boxsize=1.0)
    colors = [(s.species, s.magnetic, s.spin, s.ion_type) for s in material.sites]
    # Use the least frequent decoration to minimize candidate translations.
    palette = {color: i for i, color in enumerate(dict.fromkeys(colors))}
    color_ids = np.array([palette[color] for color in colors])
    anchors = np.flatnonzero(color_ids == np.argmin(np.bincount(color_ids)))
    permutations = set()
    for rows in product(*shells):
        rotation = np.array(rows)
        if not np.allclose(rotation @ gram @ rotation.T, gram, atol=tolerance, rtol=0):
            continue
        rotated = frac @ rotation
        for anchor in anchors:
            coords = (rotated + (frac[anchor] - rotated[anchors[0]])) % 1.0
            error, indices = tree.query(coords, p=np.inf)
            if (
                error.max() <= 1e-6
                and np.array_equal(color_ids[indices], color_ids)
                and len(set(indices)) == len(frac)
            ):
                permutations.add(tuple(indices))
    if not permutations:
        raise ValueError("Supercell sites must occupy distinct periodic positions")
    return np.array(sorted(permutations))


def distinct_configurations(indices, count, permutations, limit, rng):
    """Yield a representative and its exact orbit size for each retained configuration."""
    total = comb(len(indices), count)
    if total <= max(4096, 32 * limit):
        choices = list(combinations(indices, count))
        rng.shuffle(choices)
    else:
        choices = (tuple(sorted(rng.choice(indices, count, replace=False))) for _ in range(64 * limit))
    seen = set()
    n_retained = 0
    for chosen in choices:
        if chosen in seen:
            continue
        orbit = {tuple(row) for row in np.sort(permutations[:, chosen], axis=1)}
        seen.update(orbit)
        yield tuple(int(i) for i in min(orbit)), len(orbit)
        n_retained += 1
        if n_retained == limit:
            break
