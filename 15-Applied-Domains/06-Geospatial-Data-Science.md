---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [train-validation-test-splits-and-cross-validation, distance-similarity-and-kernels]
est_hours: 4
sources: [Rey Arribas-Bel and Wolf - Geographic Data Science with Python - CRC 2023, Snyder - Map Projections - A Working Manual - USGS Professional Paper 1395 1987, Moran - Notes on continuous stochastic phenomena - Biometrika 1950, Roberts et al - Cross-validation strategies for data with temporal spatial hierarchical or phylogenetic structure - Ecography 2017, https://h3geo.org/docs/]
---

# Geospatial Data Science

Location data looks like two ordinary numeric columns, and treating it that way is the source of most geospatial bugs.
Latitude and longitude are angles on a sphere, nearby observations are not independent, and a model that memorizes where things are can look excellent in cross-validation and fail in the next city.

## TL;DR

- Coordinates live in a **coordinate reference system (CRS)**: WGS84 latitude and longitude (EPSG:4326) for storage, a **projected** CRS in meters for area, buffers and Euclidean distance.
- Use the **haversine** great-circle formula for distances on lat/lon; Euclidean distance on degrees is wrong because a degree of longitude shrinks by $\cos(\text{latitude})$.
- **Spatial joins** (point in polygon, nearest neighbor) need a spatial index (R-tree, ball tree) to avoid comparing every pair.
- **Geohash** and **H3** discretize the globe into hierarchical cells for bucketing, joins and aggregation; H3's hexagons have uniform neighbors, geohash's rectangles have edge effects.
- **Tobler's first law**: near things are more related than distant things; **Moran's I** measures it, and it breaks the independence assumption behind random cross-validation.
- Use **spatial cross-validation** (blocks or regions as groups) whenever the model will predict at new locations.

## Learning objectives

- Choose a geographic or projected CRS for a task and explain the distortion each introduces.
- Compute haversine distances and know when a flat approximation is acceptable.
- Perform point-in-polygon and nearest-neighbor spatial joins with a spatial index.
- Encode points to geohash and H3 cells and pick a resolution.
- Compute Moran's I with a permutation test and interpret it.
- Design a spatial cross-validation scheme and explain why random K-fold is optimistic.

## Core concepts

### Coordinate reference systems and projections

A **geographic CRS** describes positions on an ellipsoid with angles: latitude $\phi$ (north-south, $-90$ to $90$) and longitude $\lambda$ (east-west, $-180$ to $180$).
WGS84 (EPSG:4326), used by GPS, is the default for storage and exchange.
Watch the axis order: most libraries and GeoJSON use (longitude, latitude), while people say "lat, long".

A **projected CRS** flattens the ellipsoid onto a plane in meters, and every projection distorts something: area, shape, distance or direction (Snyder 1987).

| Projection family | Preserves | Typical use |
| :--- | :--- | :--- |
| Web Mercator (EPSG:3857) | Local shape (conformal) | Web map tiles; never for areas or distances |
| UTM zones (EPSG:326xx) | Near-true distances within a 6-degree zone | Local analysis in meters |
| Equal-area (Albers, Lambert azimuthal) | Area | Density maps, choropleths, area statistics |
| Equirectangular | Nothing in particular; simple | Quick plots, small-area approximations |

Mercator's scale factor is $1/\cos\phi$, so at 60 degrees north lengths are doubled and areas quadrupled; at 70 degrees areas are 8.55 times too large.
That is why Greenland looks the size of Africa.

> [!warning] Buffers and areas in degrees are meaningless
> `point.buffer(0.01)` in EPSG:4326 makes an ellipse in Oslo that reaches 1,112 m north and south of the point but only 557 m east and west.
> Reproject to a local metric CRS (`gdf.to_crs(gdf.estimate_utm_crs())`) before buffering, measuring area or clustering with Euclidean distance.

### Distances on the sphere

The **haversine** formula gives the great-circle distance between $(\phi_1, \lambda_1)$ and $(\phi_2, \lambda_2)$:

$$
d = 2R \arcsin\sqrt{\sin^2\frac{\Delta\phi}{2} + \cos\phi_1\cos\phi_2\sin^2\frac{\Delta\lambda}{2}},
$$

with $R \approx 6371$ km.
It treats Earth as a sphere, with error up to about 0.5 percent against the ellipsoid; use geodesic (Vincenty or Karney) formulas from `pyproj.Geod` when you need meters of accuracy over long distances.

For short distances the **equirectangular approximation** $d \approx R\sqrt{(\Delta\lambda \cos\bar\phi)^2 + (\Delta\phi)^2}$ is fast and accurate; the $\cos\bar\phi$ factor is exactly what plain Euclidean distance on degrees forgets.

### Vector data and spatial joins

Vector data is points, lines and polygons (stored as WKT, WKB, GeoJSON, GeoParquet, shapefiles).
Raster data is a grid of cells (satellite imagery, elevation) and is processed like an image.

A **spatial join** attaches attributes by location instead of by key:

- **Point in polygon**: which census tract, delivery zone or country contains each point.
- **Nearest neighbor**: the closest store, sensor or road to each customer.
- **Within distance**: all points within 500 m.

A naive join compares every point with every geometry, $O(nm)$.
Spatial indexes cut that: an **R-tree** indexes bounding boxes (used by GeoPandas, PostGIS, shapely's STRtree), and a **ball tree** with the haversine metric answers nearest-neighbor queries on lat/lon directly (`sklearn.neighbors.BallTree(metric="haversine")`, inputs in radians).

Not executed here: geopandas and shapely are not installed in this vault's environment.

```python
import geopandas as gpd

pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326")
zones = gpd.read_file("zones.geojson").to_crs("EPSG:4326")
joined = gpd.sjoin(pts, zones, how="left", predicate="within")
nearest = gpd.sjoin_nearest(pts.to_crs(3857), stores.to_crs(3857), distance_col="m")
```

For analytics at scale, DuckDB's spatial extension and PostGIS run the same joins in SQL; see [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md).

### Discrete global grids: geohash and H3

Grid systems turn a location into a cell id, a string or integer you can group by, join on and use as a categorical feature.

| System | Cell shape | Hierarchy | Neighbors | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Geohash | Rectangles from interleaved lat/lon bits, base-32 | Prefix = parent cell | 8, at varying distances | Cells shrink in width toward the poles; nearby points across a cell edge can share no prefix |
| H3 (Uber) | Hexagons on an icosahedron (plus 12 pentagons) | Approximate: a parent covers about 7 children | 6, all equidistant | Uniform adjacency suits smoothing, kernels and movement |
| S2 (Google) | Quadrilaterals on a cube projected to the sphere | Exact quadtree | 4 or 8 | Good for region covering and range queries |

Geohash precision $p$ uses $5p$ bits: precision 5 is about 4.9 by 4.9 km at the equator, 6 is about 1.2 by 0.6 km and 7 about 153 by 153 m.
The serving side of these indexes (ride matching, surge pricing) is in [The-Distinguished-Engineer ride-sharing design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/02-Case-Studies/06-Ride-Sharing-Service/design.md).

Not executed here: h3 is not installed in this vault's environment (h3-py v4 API).

```python
import h3

cell = h3.latlng_to_cell(40.7128, -74.0060, 8)  # resolution 8, cells about 0.7 km^2
ring = h3.grid_disk(cell, 1)  # the cell and its 6 neighbors
```

### Spatial autocorrelation

Tobler's first law of geography: "everything is related to everything else, but near things are more related than distant things" (Tobler 1970).
House prices, disease rates, crop yields and store sales are all smooth over space.

**Moran's I** measures it with a spatial weights matrix $W$ ($w_{ij} > 0$ for neighbors):

$$
I = \frac{n}{\sum_{ij} w_{ij}} \cdot \frac{\sum_{ij} w_{ij}(z_i - \bar z)(z_j - \bar z)}{\sum_i (z_i - \bar z)^2}.
$$

- $I$ near $+1$: similar values cluster; near $-1$: neighbors alternate like a checkerboard; under no autocorrelation $E[I] = -1/(n-1)$, essentially 0.
- Test it by permutation: shuffle values across locations many times and see where the observed $I$ falls.
- **Weights**: contiguity (shared border, "rook" or "queen"), $k$ nearest neighbors, or distance bands; results depend on the choice.
- Local versions (LISA, Anselin 1995) flag hot spots and outliers; PySAL's `esda` implements both.

Positive autocorrelation means $n$ nearby observations carry less information than $n$ independent ones, so naive standard errors are too small and random train-test splits leak.

### Spatial cross-validation

If training and test points are interleaved, every test point has a near-identical training neighbor, and a flexible model (random forest on coordinates, kNN) scores well by interpolation.
That estimate is right only if you will deploy to the same places.

```mermaid
flowchart TD
    A[Where will the model predict?] --> B{At locations between training points?}
    B -- yes --> C[Random K-fold is acceptable; still check residual autocorrelation]
    B -- no --> D{New areas or regions?}
    D -- yes --> E[Spatial block CV: GroupKFold on grid blocks or regions, blocks larger than the autocorrelation range]
    D -- no --> F[Buffered leave-one-out: drop training points within a distance of each test point]
```

Make blocks at least as large as the range over which residuals are correlated (estimate it from a variogram or from Moran's I at increasing distances), and match the distance between training and test data to the deployment distance (Roberts et al. 2017; Ploton et al. 2020).
General validation design is in [Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md).

### Features from location

- Distances to points of interest (nearest station, coast, competitor), computed with haversine or in a projected CRS.
- Counts and densities within radii or within H3 cells and their rings.
- Target or covariate aggregates over neighboring cells, computed out of fold to avoid leakage.
- Raw coordinates or cell ids let trees memorize location: helpful for interpolation, harmful for extrapolation, as Example 5 shows.

## Worked examples

All numbers below are computed in [code/geospatial_data_science.py](code/geospatial_data_science.py).

### Example 1: distances and distortion

- New York to London by haversine: 5,570 km.
  Treating degrees as a flat grid and multiplying by 111 km per degree gives 8,302 km, 49 percent too long, because it counts each degree of longitude at its equatorial length.
- In Oslo (about 60 degrees north), 0.01 degree north is 1,112 m but 0.01 degree east is only 557 m.
- The equirectangular approximation is within $10^{-8}$ of haversine across Manhattan, but off by 4.5 percent for New York to London.
- Web Mercator inflates lengths by 1.41 at 45 degrees and 2.00 at 60 degrees, and areas by 2.00 and 4.00.

### Example 2: geohash by hand

The encoder alternately halves the longitude and latitude ranges, writing a 1 when the point is in the upper half, and maps each 5 bits to a base-32 character.
It reproduces the standard reference value: (57.64911, 10.40744) encodes to `u4pruydqqvj`.

Two points 22 m apart, just north of the equator on either side of the prime meridian, encode to `ebpbpb` and `s00000` at precision 6: no shared prefix at all.
Prefix matching alone misses neighbors across cell edges; always also check the 8 neighboring cells.

### Example 3: nearest-store spatial join

5,000 customers and 40 stores are scattered over a box around New York.
A haversine ball tree returns the same nearest store as brute force for every customer, with a median distance of 2.22 km.
Using Euclidean distance on raw degrees assigns 10.0 percent of customers to the wrong store, because at 40.7 degrees north a degree of longitude is only 76 percent of a degree of latitude.

### Example 4: Moran's I on a grid

On a 20 by 20 grid with rook contiguity weights, each tested against 999 random permutations:

| Field | Moran's I | Permutation p-value |
| :--- | :--- | :--- |
| Smoothed noise (Gaussian blur, sigma 2 cells) | about 0.916 | 0.001 |
| White noise | about -0.019 | about 0.62 |
| Checkerboard of 0s and 1s | -1.000 | 0.001 |

The expected value under no autocorrelation is $-1/399 = -0.0025$.
With 999 permutations, 0.001 is the smallest p-value the test can report.

### Example 5: random versus spatial cross-validation

A target is a smooth spatial field (Gaussian-blurred noise with sigma 8 cells on a 120 by 120 grid, so correlated over 20 to 30 cells) plus $0.5 \times$ a covariate plus noise, sampled at 3,000 random points.
A random forest uses the two coordinates and the covariate.

| Validation | $R^2$ |
| :--- | :--- |
| Random 5-fold CV | about 0.76 |
| Spatial 5-fold CV on 25 blocks of 24 by 24 cells | 0.44 to 0.50 |
| Train on the west 60 percent, test on the east 40 percent | -0.95 to -0.75 |
| Same split, linear model on the covariate only | about -0.027 |

Forest scores move slightly across platforms, so the spatial and new-region rows give the ranges the example asserts.

- Random K-fold says the model explains three quarters of the variance; that is interpolation between neighbors.
- Spatial blocks cut the estimate to between 0.44 and 0.50, much closer to the truth for new places.
- Predicting a whole new region is harder still: the forest extrapolates the coordinates of the western edge and does far worse than predicting the mean, while the location-free model is merely uninformative.
  The block size must match how far deployment is from the training data, and coordinate features should be dropped when the model must travel.

## Pitfalls

- **Swapping latitude and longitude.**
  Points land in the ocean or Antarctica; check ranges and plot a sample on a map.
- **Euclidean distance, buffers or areas on degrees.**
  Use haversine or reproject to a metric CRS first.
- **Mixing CRSs in a join.**
  GeoPandas warns, other tools silently produce empty joins; set and check `crs` on every layer.
- **Web Mercator for analysis.**
  It is for displaying tiles; its areas and distances are wrong away from the equator.
- **Geohash prefix as a proximity test.**
  Neighbors across a cell edge share no prefix; query the neighboring cells too, or use H3 rings.
- **Random cross-validation on spatial data.**
  It rewards memorizing location; use spatial blocks matching the deployment scenario.
- **Ignoring the modifiable areal unit problem.**
  Aggregating to different zones (zip codes versus tracts) can change or reverse correlations; report results at more than one scale.
- **Choropleths of raw counts.**
  Big areas and populous areas dominate; map rates or densities, with an equal-area projection.

## Flashcards

#flashcards/ds/app

Why is Euclidean distance on latitude and longitude wrong?
?
A degree of longitude spans $111\cos\phi$ km, shrinking toward the poles, while a degree of latitude is about 111 km everywhere; the sphere also curves.
Use haversine or project to meters.

What is EPSG:4326, and when do you leave it?
?
WGS84 latitude and longitude, the storage default; reproject to a metric projected CRS (UTM, equal-area) before measuring distances, areas or buffers.

How much does Web Mercator inflate area at 60 degrees latitude?
?
By $1/\cos^2 60° = 4$ times.

Geohash versus H3: what is the key structural difference?
?
Geohash cells are rectangles from interleaved bits with prefix hierarchy and unequal neighbor distances; H3 cells are hexagons with six equidistant neighbors.

What does Moran's I measure, and what are its extremes?
?
Spatial autocorrelation: near $+1$ when similar values cluster, near $-1$ for a checkerboard pattern, and about $-1/(n-1)$ (essentially 0) with no spatial structure.

How do you test Moran's I for significance without distributional assumptions?
?
Permute the values across locations many times, recompute $I$ each time, and compare the observed $I$ to that distribution.

Why does random K-fold overestimate performance on spatial data?
?
Test points have near-identical training neighbors, so a flexible model scores well by interpolation, which does not carry over to new areas.

How should you choose block size for spatial cross-validation?
?
At least the range of residual autocorrelation, and matched to how far the deployment locations are from the training data.

What does a spatial index do for a spatial join?
?
It prunes candidate pairs using bounding boxes (R-tree) or distance bounds (ball tree), avoiding the $O(nm)$ comparison of every point with every geometry.

## Connections

- Before this: [Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md) and [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).
- Related: [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md), [Mixed-Effects and Hierarchical Models](../06-Statistics-for-Data-Science/10-Mixed-Effects-and-Hierarchical-Models.md) for region-level pooling, [Density-Based Clustering](../10-Unsupervised-Learning/04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md), which accepts a haversine metric for hot-spot detection, and [Difference-in-Differences](../07-Experimentation-and-Causal-Inference/10-Difference-in-Differences-and-Synthetic-Control.md) for geo experiments.
- Applications: [Marketing Mix Models and geo experiments](08-Marketing-Analytics-Attribution-and-Marketing-Mix-Models.md).
- In The-Distinguished-Engineer: [ride-sharing design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/02-Case-Studies/06-Ride-Sharing-Service/design.md) for H3 and geohash indexes in serving.
- Labs: [Geographic data with Basemap](../90-Archive/05-EDA-and-Visualization/MatPlotLib/04.13-Geographic-Data-With-Basemap.ipynb) for map projections and plotting.

## Further reading

- Rey, Arribas-Bel and Wolf, [*Geographic Data Science with Python*](https://geographicdata.science/book/) (CRC 2023): spatial weights, autocorrelation and clustering with PySAL; free online.
- Snyder, *Map Projections: A Working Manual*, USGS Professional Paper 1395 (1987): the reference on what each projection preserves.
- Moran, "Notes on continuous stochastic phenomena", *Biometrika* 37 (1950).
- Anselin, "Local indicators of spatial association: LISA", *Geographical Analysis* 27 (1995).
- Tobler, "A computer movie simulating urban growth in the Detroit region", *Economic Geography* 46 (1970): the first law of geography.
- Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", *Ecography* 40 (2017).
- Ploton et al., "Spatial validation reveals poor predictive performance of large-scale ecological mapping models", *Nature Communications* 11 (2020).
- [H3 documentation](https://h3geo.org/docs/), [GeoPandas documentation](https://geopandas.org/en/stable/) and [PySAL esda](https://pysal.org/esda/).
