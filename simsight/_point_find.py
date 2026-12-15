import numpy as np
from numba import njit,prange

from ._compute import X_H, MU_H, MU_E   # electron-density constants, shared with _compute
from ._utils import _Counting_Sort

# Periodic boundaries: the box is periodic, and sub sightlines run face to face, so the point finders work with
# (point, image) pairs: the point index and the image shift (in units of the box size, each -1, 0 or 1) through which
# the point's kernel reaches the ray. A point can reach a ray through two images (e.g. at both ends of a sub sightline).
# Sightlines only store the unique point indices; Compute_Sightline recovers the images with _Refine_Near_Ray, the
# same exact test, on just those points.

# -- The 27 periodic images, as shifts in units of the box size -- #
SHIFTS = np.array([(i,j,k) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)], dtype=np.int8)


@njit(parallel=True)
def _Points_In_Periodic_Box(lo, hi, points, box_size):
    """
    Mask of points inside the box lo < p < hi, where the box can run over the edges of the periodic simulation box.
    """
    n = points.shape[0]
    inside = np.empty(n, dtype=np.bool_)

    for i in prange(n):
        ok = True
        for a in range(3):
            if (points[i,a] - lo[a]) % box_size >= hi[a] - lo[a]:     # distance past lo, wrapped into [0, box_size)
                ok = False
        inside[i] = ok

    return inside


def _Ray_Box(ray_origin, ray_length, ray_direction, pad):
    """
    Box around a ray segment, padded by pad in every direction.
    """
    ray_end = ray_origin + ray_length * ray_direction
    lo = np.minimum(ray_origin, ray_end) - pad
    hi = np.maximum(ray_origin, ray_end) + pad
    return lo, hi


def _Refine_Near_Ray(points, candidates_idx, radii, ray_origin, ray_length, ray_direction, box_size):
    """
    Exact test over the periodic images of each candidate: keep each (point, image) whose distance to the ray
    segment is within the point's radius. Returns the point indices and their image shifts (in units of box_size).
    A point can appear more than once, if the ray passes near two of its images (e.g. at both ends). The ray lies
    inside the box, so a shifted image can only reach it if the point is within its largest radius of the face it
    is shifted across: only those points are tested for each shift.
    """

    pts = points[candidates_idx]
    r2 = radii[candidates_idx]**2
    pad = np.sqrt(np.max(r2)) if len(r2) > 0 else 0.0

    near_low = pts < pad                    # could reach the ray through an image shifted by +box_size
    near_high = pts > box_size - pad        # could reach the ray through an image shifted by -box_size

    found_idx = []
    found_shift = []
    for shift in SHIFTS:

        # -- Candidates that could reach the ray through this image -- #
        ok = np.ones(len(pts), dtype=bool)
        for a in range(3):
            if shift[a] == 1:
                ok &= near_low[:, a]
            elif shift[a] == -1:
                ok &= near_high[:, a]
        sub = np.where(ok)[0]

        p_vec   = pts[sub] + shift * box_size - ray_origin
        t       = np.clip(p_vec @ ray_direction, 0, ray_length)
        dist_sq = np.sum((p_vec - t[:, np.newaxis] * ray_direction)**2, axis=1)
        mask    = dist_sq <= r2[sub]

        found_idx.append(candidates_idx[sub[mask]])
        found_shift.append(np.tile(shift, (np.sum(mask), 1)))

    return np.concatenate(found_idx), np.concatenate(found_shift).astype(np.int8)


def _Giant_Candidates(giant_idx, giant_pts, giant_radii, ray_origin, ray_length, ray_direction, box_size):
    """
    Giants (the largest kernels, left out of the tree / voxel grid) whose padded box overlaps the ray.
    """
    if len(giant_idx) == 0:
        return np.array([], dtype=np.int64)
    lo, hi = _Ray_Box(ray_origin, ray_length, ray_direction, np.max(giant_radii))
    return giant_idx[_Points_In_Periodic_Box(lo, hi, giant_pts, box_size)]


# -- Cylinder: no architecture -- #

def _Points_Near_Ray_Cylinder(points, ray_origin, ray_length, ray_direction, radii, box_size):
    """
    Find all (point, image) pairs whose radius overlaps with a ray, without any architecture: a periodic box around
    the ray (padded by the largest radius) picks candidates, then the exact test.
    """
    lo, hi = _Ray_Box(ray_origin, ray_length, ray_direction, np.nanmax(radii))
    candidates_idx = np.where(_Points_In_Periodic_Box(lo, hi, points, box_size))[0]

    return _Refine_Near_Ray(points, candidates_idx, radii, ray_origin, ray_length, ray_direction, box_size)


# -- Tree -- #

def Build_Tree(coords, box_size, exclude=None):
    """
    Periodic KDTree of the points (the largest kernels, exclude = True, are left out and tested individually).
    """
    from scipy.spatial import cKDTree
    keep = np.arange(len(coords)) if exclude is None else np.where(~exclude)[0]
    tree = cKDTree(np.mod(coords[keep], box_size), boxsize=box_size)
    return {'tree': tree, 'keep': keep}


def _Points_Near_Ray_Tree(architecture, points, ray_origin, ray_length, ray_direction, radii, coarse_radius,
                          giant_idx, giant_pts, giant_radii, box_size):
    """
    Find all (point, image) pairs whose radius overlaps with a ray, using a periodic KDTree.
    """
    tree, keep = architecture['tree'], architecture['keep']

    # -- Sample the ray closely enough that no point within coarse_radius of it is missed -- #
    nsteps = max(int(ray_length / coarse_radius * 3), 2)
    ray_points = np.mod(np.linspace(ray_origin, ray_origin + ray_length * ray_direction, nsteps), box_size)
    step = ray_length / (nsteps - 1)

    # -- A point within coarse_radius of the ray is within this of the nearest sample -- #
    found = tree.query_ball_point(ray_points, r=np.sqrt(coarse_radius**2 + (step / 2)**2))
    candidates_idx = keep[np.unique(np.concatenate(found)).astype(np.int64)] if any(len(f) for f in found) else np.array([], dtype=np.int64)

    giants = _Giant_Candidates(giant_idx, giant_pts, giant_radii, ray_origin, ray_length, ray_direction, box_size)
    candidates_idx = np.union1d(candidates_idx, giants)

    return _Refine_Near_Ray(points, candidates_idx, radii, ray_origin, ray_length, ray_direction, box_size)


# -- Voxel grid -- #

def Build_Voxel_Grid(coords, voxel_size, box_size, exclude=None):
    """
    Sort points into a periodic grid of voxels (flat key (i * grid_size + j) * grid_size + k). The voxel size is
    rounded up so a whole number of voxels fits the box exactly (so wrapped neighbours are true neighbours), and is
    never smaller than voxel_size. The indices of the points in voxel `key` are order[offsets[key]:offsets[key + 1]].
    Points with exclude = True (e.g. the largest kernels, handled separately) are left out.
    """

    grid_size = max(int(box_size / voxel_size), 1)
    voxel_size = box_size / grid_size
    if grid_size**3 >= 2**31:
        raise ValueError(f'voxel grid too fine ({grid_size}^3 voxels)')

    flat = np.zeros(len(coords), dtype=np.int32)
    for axis, mult in ((0, grid_size * grid_size), (1, grid_size), (2, 1)):
        ijk = np.floor(coords[:, axis] / voxel_size).astype(np.int32) % grid_size
        ijk *= mult
        flat += ijk
        del ijk
    if exclude is not None:
        flat[exclude] = -1

    order, offsets = _Counting_Sort(flat, grid_size**3)
    del flat

    return {'order': order, 'offsets': offsets, 'grid_size': grid_size, 'voxel_size': float(voxel_size),
            'coords': coords}


def _Points_Near_Ray_Voxel(architecture, ray_origin, ray_length, ray_direction, radii,
                           giant_idx, giant_pts, giant_radii, box_size):
    """
    Find all (point, image) pairs whose radius overlaps with a ray, using the periodic voxel grid.
    """

    order = architecture['order']
    vox_offsets = architecture['offsets']
    coords = architecture['coords']
    grid_size = architecture['grid_size']
    voxel_size = architecture['voxel_size']

    # -- Walk the ray, collecting candidate voxels -- #
    nsteps = max(int(ray_length / voxel_size * 1.5), 2)
    ray_points = np.linspace(ray_origin, ray_origin + ray_length * ray_direction, nsteps)
    ray_ijk = np.floor(ray_points / voxel_size).astype(np.int64)

    # -- Voxels the ray passes between consecutive samples: steps are shorter than a voxel, so along each axis
    #    the index is one of the two samples' indices (8 combinations) -- #
    a, b = ray_ijk[:-1], ray_ijk[1:]
    passed = [np.where(np.array(bits, dtype=bool), b, a) for bits in np.ndindex(2, 2, 2)]
    passed = np.unique(np.concatenate(passed), axis=0)

    # -- All 27 neighbours of every voxel passed, wrapped around the box -- #
    nb_ijk = (passed[:, None, :] + SHIFTS[None, :, :]).reshape(-1, 3) % grid_size
    keys = np.unique(nb_ijk[:, 0] * grid_size * grid_size + nb_ijk[:, 1] * grid_size + nb_ijk[:, 2])
    keys = keys[vox_offsets[keys + 1] > vox_offsets[keys]]

    arrays = [order[vox_offsets[k]:vox_offsets[k + 1]] for k in keys]
    candidates_idx = np.unique(np.concatenate(arrays)) if arrays else np.array([], dtype=np.int64)

    giants = _Giant_Candidates(giant_idx, giant_pts, giant_radii, ray_origin, ray_length, ray_direction, box_size)
    candidates_idx = np.union1d(candidates_idx, giants)

    return _Refine_Near_Ray(coords, candidates_idx, radii, ray_origin, ray_length, ray_direction, box_size)



# -- Overarching function -- #

def Points_In_Sightline(sightline,snapshot,architecture,points,radii,coarse_radius,findtype,box_size,
                        giant_idx=None,giant_pts=None,giant_radii=None):
    """
    Find the points whose kernels reach each sub sightline in this snapshot (through any periodic image), filling
    sub_PointsIdx with their unique indices. Sub sightlines that already have points are skipped.
    """

    for i in range(sightline.num_sub_sightlines):
        if sightline.sub_Snapshots[i] != snapshot or len(sightline.sub_PointsIdx[i]) > 0:
            continue

        ray_origin, ray_length, ray_direction = sightline.sub_Origins[i], sightline.sub_Lengths[i], sightline.direction_vector

        if findtype == 'tree':
            idx = _Points_Near_Ray_Tree(architecture,points,ray_origin,ray_length,ray_direction,radii,coarse_radius,
                                               giant_idx,giant_pts,giant_radii,box_size)
        elif findtype == 'voxel':
            idx = _Points_Near_Ray_Voxel(architecture,ray_origin,ray_length,ray_direction,radii,
                                                giant_idx,giant_pts,giant_radii,box_size)
        elif findtype == 'cylinder':
            idx = _Points_Near_Ray_Cylinder(points,ray_origin,ray_length,ray_direction,radii,box_size)
        else:
            raise ValueError(f"Unknown findtype '{findtype}'. Use 'voxel', 'tree' or 'cylinder'.")

        sightline.sub_PointsIdx[i] = np.unique(idx[0])     # idx is (indices, shifts); images are recovered in Compute_Sightline

    return sightline


# -- Gas within R200c of crossed halos -- #

HALO_GAS_FIELDS = ['Masses','StarFormationRate','ElectronAbundance']     # what Halo_Gas_Weights needs

def Halo_Gas_Weights(data):
    """
    Per-particle weights for the halo gas sums: gas mass [1e10 Msun], and DM-equivalent gas mass -- the gas mass
    that, fully ionised, has the same free electrons as the particle's non-star-forming ionised gas. For fully
    ionised gas this equals the gas mass (X_H MU_H / MU_E x_e = 1).
    """
    w_gas = np.asarray(data['Masses'], dtype=np.float32)
    w_dm = (w_gas * (data['StarFormationRate'] == 0) * data['ElectronAbundance'] * (X_H * MU_H / MU_E)).astype(np.float32)
    return w_gas, w_dm


@njit(parallel=True, cache=True, fastmath=True)
def _Sum_Gas_In_Spheres(centres, radii, coords, w_gas, w_dm, order, offsets, grid_size, voxel_size, box):
    """Sum w_gas / w_dm over the points within radii of centres (periodic), visiting only the voxels each sphere touches."""
    n = radii.shape[0]
    gas = np.zeros(n)
    dm = np.zeros(n)
    count = np.zeros(n, dtype=np.int64)
    for h in prange(n):
        R = radii[h]
        if R <= 0.0:
            continue
        R2 = R * R

        # -- voxel index ranges covering the sphere along each axis: the in-box part, plus wrapped parts -- #
        c = np.empty(3)
        ranges = np.empty((3, 3, 2), dtype=np.int64)
        n_ranges = np.zeros(3, dtype=np.int64)
        for a in range(3):
            ca = centres[h, a] % box
            c[a] = ca
            lo, hi = ca - R, ca + R
            m = 0
            ranges[a, m, 0] = min(int(max(lo, 0.0) / voxel_size), grid_size - 1)
            ranges[a, m, 1] = min(int(min(hi, box) / voxel_size), grid_size - 1)
            m += 1
            if lo < 0.0:
                ranges[a, m, 0] = min(int((lo + box) / voxel_size), grid_size - 1)
                ranges[a, m, 1] = grid_size - 1
                m += 1
            if hi > box:
                ranges[a, m, 0] = 0
                ranges[a, m, 1] = min(int((hi - box) / voxel_size), grid_size - 1)
                m += 1
            n_ranges[a] = m

        for ri in range(n_ranges[0]):
            for vi in range(ranges[0, ri, 0], ranges[0, ri, 1] + 1):
                for rj in range(n_ranges[1]):
                    for vj in range(ranges[1, rj, 0], ranges[1, rj, 1] + 1):
                        for rk in range(n_ranges[2]):
                            for vk in range(ranges[2, rk, 0], ranges[2, rk, 1] + 1):
                                key = (vi * grid_size + vj) * grid_size + vk
                                for s in range(offsets[key], offsets[key + 1]):
                                    q = order[s]
                                    dx = coords[q, 0] - c[0]
                                    dy = coords[q, 1] - c[1]
                                    dz = coords[q, 2] - c[2]
                                    dx -= box * np.floor(dx / box + 0.5)
                                    dy -= box * np.floor(dy / box + 0.5)
                                    dz -= box * np.floor(dz / box + 0.5)
                                    if dx * dx + dy * dy + dz * dz <= R2:
                                        gas[h] += w_gas[q]
                                        dm[h] += w_dm[q]
                                        count[h] += 1
    return gas, dm, count


def Crossed_Halo_Gas(sightlines, snapshot, voxel_grid, w_gas, w_dm, box_size):
    """
    Gas within R200c of every halo crossed by a sightline in this snapshot, from the gas already in memory
    (voxel_grid from Build_Voxel_Grid over the same particles; weights from Halo_Gas_Weights). Each crossing's halo
    copy gets 'GasMass' = gas within R200c [Msun] (the catalogue/FoF value is kept as 'GasMassFoF'), 'GasMassDM' =
    DM-equivalent gas within R200c [Msun] and 'NGasR200c'. Halos that already have 'GasMassFoF' are skipped.
    Returns the number of distinct halos measured.
    """
    crossings = {}
    for sl in sightlines:
        for i in np.flatnonzero(np.asarray(sl.sub_Snapshots) == snapshot):
            for halo in sl.sub_Halos[i]:
                if halo is not None and 'GasMassFoF' not in halo:
                    crossings.setdefault(int(halo['ID']), []).append(halo)
    if not crossings:
        return 0

    ids = list(crossings)
    centres = np.array([crossings[i][0]['Pos'] for i in ids], dtype=np.float64)
    radii = np.array([crossings[i][0]['Radius'] for i in ids], dtype=np.float64)
    gas, dm, count = _Sum_Gas_In_Spheres(centres, radii, voxel_grid['coords'], w_gas, w_dm,
                                         voxel_grid['order'], voxel_grid['offsets'], voxel_grid['grid_size'],
                                         voxel_grid['voxel_size'], float(box_size))
    for k, hid in enumerate(ids):
        for halo in crossings[hid]:
            halo['GasMassFoF'] = halo['GasMass']
            halo['GasMass'] = float(gas[k] * 1e10)
            halo['GasMassDM'] = float(dm[k] * 1e10)
            halo['NGasR200c'] = int(count[k])
    return len(ids)


# -- Halos crossed by sightlines -- #

@njit(cache=True, fastmath=True, nogil=True, parallel=True)
def _Halos_Near_Ray(origin, direction, length, com, radii):
    N = radii.shape[0]

    impact     = np.empty(N, dtype=np.float64)
    intersects = np.zeros(N, dtype=np.bool_)
    partial    = np.zeros(N, dtype=np.bool_)

    for i in prange(N):
        impact[i] = 0.0

        if radii[i] <= 0.0:
            continue

        hx = com[i, 0] - origin[0]
        hy = com[i, 1] - origin[1]
        hz = com[i, 2] - origin[2]

        dot = hx * direction[0] + hy * direction[1] + hz * direction[2]

        px = dot * direction[0]
        py = dot * direction[1]
        pz = dot * direction[2]

        dx = hx - px
        dy = hy - py
        dz = hz - pz

        impact_param = (dx*dx + dy*dy + dz*dz) ** 0.5
        impact[i]    = impact_param

        if impact_param < radii[i]:
            half_chord = (radii[i]**2 - impact_param**2) ** 0.5
            t_enter = dot - half_chord
            t_exit  = dot + half_chord

            intersects[i] = (t_exit >= 0.0) and (t_enter <= length)
            partial[i]    = intersects[i] and (t_enter < 0.0 or t_exit > length)

            if partial[i]:
                t_clamped = min(max(dot, 0.0), length)
                cx = hx - t_clamped * direction[0]
                cy = hy - t_clamped * direction[1]
                cz = hz - t_clamped * direction[2]
                impact[i] = (cx*cx + cy*cy + cz*cz) ** 0.5
            else:
                impact[i] = impact_param

    return intersects, partial, impact


def _Halos_Near_Segment(tree, com, search_radii, max_search, ray_origin, ray_length, ray_direction, box_size):
    """
    Halos (and the periodic image of each) whose search radius reaches a ray segment. tree is a periodic KDTree of
    the halo centres. Returns the halo indices, their image shifts (in units of box_size) and the shifted centres.
    """

    nsteps = max(int(2 * ray_length / max_search), 2)
    sample_pts = np.mod(np.linspace(ray_origin, ray_origin + ray_length * ray_direction, nsteps), box_size)
    step = ray_length / (nsteps - 1)

    found = tree.query_ball_point(sample_pts, r=np.sqrt(max_search**2 + (step / 2)**2))
    candidates = np.unique(np.concatenate(found)).astype(np.int64) if any(len(f) for f in found) else np.array([], dtype=np.int64)

    hits, shifts = _Refine_Near_Ray(com, candidates, search_radii, ray_origin, ray_length, ray_direction, box_size)

    return hits, shifts, com[hits] + shifts * box_size


_Z_OF_D = {}

def _Redshift_Of_Distance(cosmo, distance):
    """z at comoving distance [ckpc], interpolated on a table built once per cosmology (z_at_value per halo is slow
    with the many halos kept out to a few R200c). Distances < 0 (halo centre behind the sightline start) give z = 0."""
    import astropy.units as u

    key = repr(cosmo)
    if key not in _Z_OF_D:
        z_grid = np.linspace(0, 10, 10001)
        _Z_OF_D[key] = (cosmo.comoving_distance(z_grid).to(u.kpc).value, z_grid)
    d_grid, z_grid = _Z_OF_D[key]
    return np.interp(np.maximum(distance, 0.0), d_grid, z_grid)


def Halos_In_Sightline(sightline, snapshot, halos, com, radii, tree, max_radius, cosmo, box_size, search_factor=1):
    """
    Halos (and the periodic image of each) within search_factor * R200c of each sub sightline of this snapshot. tree
    is a periodic KDTree of the halo centres. Each halo dict gets 'Pos' (the centre of the image the ray passes),
    'HaloDist' (closest distance from that centre to the sub sightline segment), 'ImpactParam' (impact parameter for
    halos crossing R200c, None when the crossing is cut by the segment end; HaloDist for the rest) and 'Redshift'.
    Halos beyond R200c are kept so the halo boundary can be varied later, selecting by HaloDist <= n_r200 * Radius.
    """

    from ._compute import Transform_Points

    search_radii = radii * search_factor
    max_search = max_radius * search_factor

    for i in range(sightline.num_sub_sightlines):

        if sightline.sub_Snapshots[i] != snapshot:
            continue

        SL = sightline.get_subsightline(i)

        hits, shifts, hit_com = _Halos_Near_Segment(tree, com, search_radii, max_search, SL.origin, SL.length,
                                                    SL.direction_vector, box_size)

        if len(hits) == 0:
            sightline.sub_Halos[i] = [None]
            continue

        # -- Impact parameter from the R200c crossing itself (halos not crossing R200c: HaloDist) -- #
        crossed, partial, impact = _Halos_Near_Ray(SL.origin, SL.direction_vector, SL.length, hit_com, radii[hits])

        # -- Closest distance from each centre to the segment -- #
        rel = hit_com - SL.origin
        t = np.clip(rel @ SL.direction_vector, 0.0, SL.length)
        halo_dist = np.linalg.norm(rel - t[:, None] * SL.direction_vector[None, :], axis=1)

        prelength = np.nansum(sightline.sub_Lengths[:i])
        redshifts = _Redshift_Of_Distance(cosmo, prelength + Transform_Points(SL, hit_com)[:, 2])

        impact = np.where(crossed, impact, halo_dist)

        result = []
        for k, j in enumerate(hits):
            halo_dict = dict(halos[j])
            halo_dict['Pos'] = hit_com[k].copy()      # the image the ray passes (own copy, not a view of the catalogue)
            halo_dict['ImpactParam'] = None if partial[k] else np.float32(impact[k])
            halo_dict['HaloDist'] = np.float32(halo_dist[k])
            halo_dict['Redshift'] = np.float32(0 if (halo_dict['ImpactParam'] is None and i == 0) else redshifts[k])
            result.append(halo_dict)

        sightline.sub_Halos[i] = result

    return sightline
