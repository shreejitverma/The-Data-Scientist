"""Numbers quoted in 06-Geospatial-Data-Science.md.

Run from this folder: python geospatial_data_science.py
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.neighbors import BallTree

R_EARTH_KM = 6371.0088  # mean Earth radius (IUGG)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(a))


def equirectangular_km(lat1, lon1, lat2, lon2):
    x = np.radians(lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2))
    y = np.radians(lat2 - lat1)
    return R_EARTH_KM * np.hypot(x, y)


def example_1_distances() -> None:
    nyc, london = (40.7128, -74.0060), (51.5074, -0.1278)
    d = haversine_km(*nyc, *london)
    naive_deg = np.hypot(nyc[0] - london[0], nyc[1] - london[1])
    naive_km = naive_deg * 111.195
    print(f"ex1 NYC-London haversine={d:.0f} km; naive degrees*111 km={naive_km:.0f} km")
    assert round(d) == 5570 and round(naive_km) == 8302
    assert round(naive_km / d - 1, 2) == 0.49

    # Two points in Oslo (60 N): 0.01 degree east versus 0.01 degree north.
    east = haversine_km(59.91, 10.75, 59.91, 10.76)
    north = haversine_km(59.91, 10.75, 59.92, 10.75)
    print(f"ex1 at 60N: 0.01 deg east={east * 1000:.0f} m, 0.01 deg north={north * 1000:.0f} m")
    assert round(east * 1000) == 557 and round(north * 1000) == 1112

    # The flat (equirectangular) approximation is fine for city-scale distances.
    pts = [(40.7128, -74.0060, 40.7580, -73.9855), (40.7128, -74.0060, 51.5074, -0.1278)]
    errs = [abs(equirectangular_km(*p) / haversine_km(*p) - 1) for p in pts]
    print(f"ex1 equirectangular relative error: city={errs[0]:.1e} transatlantic={errs[1]:.3f}")
    assert errs[0] < 1e-8 and round(errs[1], 3) == 0.045

    # Web Mercator scale factor 1/cos(lat): lengths and areas inflate toward the poles.
    for lat in (0, 45, 60, 70):
        k = 1 / np.cos(np.radians(lat))
        print(f"ex1 mercator lat={lat:2d} length scale={k:.2f} area scale={k**2:.2f}")
    assert round(1 / np.cos(np.radians(60)) ** 2, 2) == 4.0
    assert (
        round(1 / np.cos(np.radians(45)), 2) == 1.41
        and round(1 / np.cos(np.radians(45)) ** 2, 2) == 2.0
    )
    assert round(1 / np.cos(np.radians(60)), 2) == 2.0
    assert round(1 / np.cos(np.radians(70)) ** 2, 2) == 8.55


BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"


def geohash(lat: float, lon: float, precision: int) -> str:
    lat_rng, lon_rng = [-90.0, 90.0], [-180.0, 180.0]
    bits, even, out, ch = 0, True, [], 0
    while len(out) < precision:
        rng, val = (lon_rng, lon) if even else (lat_rng, lat)
        mid = (rng[0] + rng[1]) / 2
        ch <<= 1
        if val >= mid:
            ch |= 1
            rng[0] = mid
        else:
            rng[1] = mid
        even = not even
        bits += 1
        if bits == 5:
            out.append(BASE32[ch])
            bits, ch = 0, 0
    return "".join(out)


def example_2_geohash() -> None:
    gh = geohash(57.64911, 10.40744, 11)
    print(f"ex2 geohash(57.64911, 10.40744)={gh}")
    assert gh == "u4pruydqqvj", "Wikipedia reference example"
    # Cell size: precision p has 5p bits, ceil(5p/2) for longitude and floor(5p/2) for latitude.
    for p in (5, 6, 7):
        lon_bits, lat_bits = (5 * p + 1) // 2, 5 * p // 2
        h = 180 / 2**lat_bits * 111.195
        w = 360 / 2**lon_bits * 111.195
        print(f"ex2 precision {p}: cell about {w:.3f} x {h:.3f} km at the equator")
    # Boundary effect: two points 22 m apart on either side of a cell edge share no prefix.
    a, b = geohash(0.0001, -0.0001, 6), geohash(0.0001, 0.0001, 6)
    gap = haversine_km(0.0001, -0.0001, 0.0001, 0.0001) * 1000
    print(f"ex2 points {gap:.0f} m apart: {a} vs {b}")
    assert (a, b) == ("ebpbpb", "s00000") and round(gap) == 22
    sizes = {p: round(360 / 2 ** ((5 * p + 1) // 2) * 111.195, 3) for p in (5, 6, 7)}
    assert sizes == {5: 4.886, 6: 1.222, 7: 0.153}
    assert round(180 / 2 ** (5 * 6 // 2) * 111.195, 3) == 0.611


def example_3_spatial_join() -> None:
    """Nearest-store join with a haversine BallTree, versus brute force."""
    rng = np.random.default_rng(0)
    customers = np.column_stack([rng.uniform(40.6, 40.9, 5000), rng.uniform(-74.1, -73.8, 5000)])
    stores = np.column_stack([rng.uniform(40.6, 40.9, 40), rng.uniform(-74.1, -73.8, 40)])
    tree = BallTree(np.radians(stores), metric="haversine")
    dist, idx = tree.query(np.radians(customers), k=1)
    dist_km = dist[:, 0] * R_EARTH_KM
    brute = haversine_km(
        customers[:, None, 0], customers[:, None, 1], stores[None, :, 0], stores[None, :, 1]
    )
    assert np.array_equal(idx[:, 0], brute.argmin(axis=1))
    # Euclidean on raw degrees picks a different store for some customers.
    dlat = customers[:, None, 0] - stores[None, :, 0]
    dlon = customers[:, None, 1] - stores[None, :, 1]
    deg = np.hypot(dlat, dlon)
    wrong = float(np.mean(deg.argmin(axis=1) != idx[:, 0]))
    print(f"ex3 median distance to nearest store={np.median(dist_km):.2f} km")
    print(f"ex3 share assigned to the wrong store by degree-Euclidean={wrong:.3f}")
    assert round(float(np.median(dist_km)), 2) == 2.22
    assert round(wrong, 3) == 0.100
    assert round(np.cos(np.radians(40.75)), 2) == 0.76


def morans_i(z: np.ndarray, W: np.ndarray) -> float:
    z = z - z.mean()
    return float(len(z) / W.sum() * (z @ W @ z) / (z @ z))


def grid_weights(n: int) -> np.ndarray:
    """Rook contiguity on an n x n grid: neighbors share an edge."""
    W = np.zeros((n * n, n * n))
    for r in range(n):
        for c in range(n):
            k = r * n + c
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < n and cc < n:
                    W[k, rr * n + cc] = W[rr * n + cc, k] = 1
    return W


def example_4_morans_i() -> None:
    rng = np.random.default_rng(1)
    n = 20
    W = grid_weights(n)
    smooth = gaussian_filter(rng.normal(size=(n, n)), sigma=2).ravel()
    noise = rng.normal(size=n * n)
    checker = np.indices((n, n)).sum(axis=0).ravel() % 2 * 1.0
    res = {}
    for name, z in (("smoothed field", smooth), ("white noise", noise), ("checkerboard", checker)):
        obs = morans_i(z, W)
        perms = np.array([morans_i(rng.permutation(z), W) for _ in range(999)])
        p = (1 + np.sum(np.abs(perms) >= abs(obs))) / 1000
        res[name] = (obs, p)
        print(f"ex4 {name}: Moran's I={obs:.3f} permutation p={p:.3f}")
    print(f"ex4 expected I under no autocorrelation={-1 / (n * n - 1):.4f}")
    assert abs(res["smoothed field"][0] - 0.916) < 0.001 and res["smoothed field"][1] == 0.001
    assert (
        abs(res["white noise"][0] - (-0.019)) < 0.001 and abs(res["white noise"][1] - 0.618) < 0.005
    )
    assert res["checkerboard"] == (-1.0, 0.001)
    assert round(-1 / (n * n - 1), 4) == -0.0025


def example_5_spatial_cv() -> None:
    """Random K-fold versus spatial block CV for a model that can memorize location."""
    rng = np.random.default_rng(2)
    n = 120
    field = gaussian_filter(rng.normal(size=(n, n)), sigma=8)
    field = field / field.std()
    m = 3000
    r, c = rng.integers(0, n, m), rng.integers(0, n, m)
    covariate = rng.normal(size=m)
    y = field[r, c] + 0.5 * covariate + rng.normal(0, 0.5, m)
    X = np.column_stack([r, c, covariate])
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=0, n_jobs=1)
    random_cv = cross_val_score(
        model, X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="r2"
    )
    blocks = (r // 24) * 5 + (c // 24)  # 25 blocks of 24 x 24 cells
    spatial_cv = cross_val_score(model, X, y, cv=GroupKFold(5), groups=blocks, scoring="r2")
    # Ground truth for "a new region": train on the west 60 percent, test on the east 40.
    west = c < 72
    model.fit(X[west], y[west])
    r2_new_region = r2_score(y[~west], model.predict(X[~west]))
    lin = LinearRegression().fit(X[west][:, [2]], y[west])
    r2_lin = r2_score(y[~west], lin.predict(X[~west][:, [2]]))
    print(f"ex5 random 5-fold R2={random_cv.mean():.3f} spatial 5-fold R2={spatial_cv.mean():.3f}")
    print(f"ex5 R2 on an unseen region: forest={r2_new_region:.3f} covariate-only={r2_lin:.3f}")
    # Forest scores move in the third decimal across platforms (the blurred field differs in its
    # last bits, which flips near-tied splits), so they are asserted within 0.02 to 0.1.
    assert abs(random_cv.mean() - 0.76) < 0.02 and abs(spatial_cv.mean() - 0.47) < 0.03
    assert abs(r2_new_region - (-0.85)) < 0.1 and abs(r2_lin - (-0.027)) < 0.001
    assert random_cv.mean() - spatial_cv.mean() > 0.2 and r2_new_region < r2_lin < 0
    assert abs(spatial_cv.mean() - r2_new_region) < abs(random_cv.mean() - r2_new_region)


if __name__ == "__main__":
    example_1_distances()
    example_2_geohash()
    example_3_spatial_join()
    example_4_morans_i()
    example_5_spatial_cv()
