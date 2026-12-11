import numpy as np

# -- Electron-density constants (Prochaska & Zheng 2019 convention), shared with _point_find and the modelling -- #
X_H  = 0.76                              # hydrogen mass fraction (ElectronAbundance is per H atom)
MU_H = 1.0 / X_H                         # mass per H atom [m_p]
MU_E = 1.0 + (1.0 - X_H) / (2.0 * X_H)   # electrons per H atom, fully ionised H and He
M_P  = 1.67e-24                          # proton mass [g]

# -- Simulation units -- #
MASS_UNIT = 1.988e43                     # 10^10 Msun [g]
KPC       = 3.086e21                     # [cm]


def Transform_Points(sightline, points, inverse=False):
    """
    Transform points between Cartesian coordinates and the sightline's basis coordinates. 
    """

    # Rearrange so basis order is v2, v3, v1 → X, Y, Z
    tm = sightline.transformation_matrix[:, [1, 2, 0]]

    if inverse:
        # Transform from basis coords back to Cartesian
        return (points @ tm.T) + sightline.origin
    else:
        # Transform from Cartesian to basis coords
        return (points - sightline.origin) @ tm



def Compute_Sightline(sightline,sim,data,observable,snapshot):
    """
    Compute an observable's field along the portion (sub_sightlines) of a sightline that is in this snapshot.
    For each sub sightline, the periodic images of its points that reach the ray are recovered (the same exact test
    as point finding, so a point can appear twice, e.g. at both ends), each particle's quantity per gram is
    calculated (the observable's particle function), deposited along the ray by the sim (process_data), and
    converted to a physical density.
    """

    from ._point_find import _Refine_Near_Ray     # here, not at the top: _point_find imports from this module

    results = []

    # -- Iterate over sub sightlines -- #
    for i in range(sightline.num_sub_sightlines):
        if sightline.sub_Snapshots[i] == snapshot:  # check if sub sightline in this snapshot

            if len(sightline.sub_Compute[i]) > 0:
                continue

            idx = sightline.sub_PointsIdx[i]    # sub sightline idx pointing to which points matter

            if len(idx) > 0:

                #  Generate a Sightline object to perform basis transformation
                subSL = sightline.get_subsightline(idx=i)

                # Isolate data that is needed for this sightline
                used_fields = {k: v[idx] for k, v in data.items()}

                # Periodic images of each point that reach the ray, moved to where the ray sees them
                radii = sim.radius_mapping(used_fields)
                k, shift = _Refine_Near_Ray(used_fields['Coordinates'],np.arange(len(idx)),radii,
                                            sightline.sub_Origins[i],sightline.sub_Lengths[i],sightline.direction_vector,sim.box_size)
                coords = used_fields['Coordinates'][k] + shift * sim.box_size
                used_fields = {key: v[k] for key, v in used_fields.items() if key != 'Coordinates'}

                transformed_points = Transform_Points(subSL, coords)

                # Quantity per gram for each particle
                particle_compute = observable['particle_func'](used_fields)

                # Deposit along the ray, in simulation units (per 10^10 Msun per ckpc^3)
                compute_field, lengths, ids = sim.process_data(transformed_points,used_fields,particle_compute,sightline.sub_Lengths[i])

                # Convert to physical: per cm^3
                z = sightline.sub_BoxRedshifts[i]
                compute_field = compute_field * MASS_UNIT / KPC**3 * (1+z)**3

                results.append((i,compute_field,lengths,idx[k[ids]]))

    return results



def Field_To_Observable(compute_field,lengths,redshift,C,p):
    """
    Integrate a physical field over each cell: C * Q * (1+z)^-p * dl, with dl the physical path length in pc.
    lengths are the cells' comoving lengths in ckpc.
    """

    dl = lengths * 1000 / (1+redshift)      # ckpc -> physical pc

    return C * compute_field * (1+redshift)**(-p) * dl



# ------------------------------- OBSERVABLES ------------------------------- #


def Particle_DM(data):
    """
    Free electrons per gram of each particle (ElectronAbundance is per H atom). Star-forming gas is cut: its
    electrons are sub-grid ISM.
    """

    return data['ElectronAbundance'] * X_H / M_P * (data['StarFormationRate'] == 0)





OBSERVABLES = {'DM': {'particle_func': Particle_DM,
                      'fields': ['ElectronAbundance','StarFormationRate'],
                      'C': 1, 'p': 1,
                      'field_units': 'cm^-3',
                      'units': 'pc cm^-3'}}