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

                # Vector fields (e.g. MagneticField) -> their component along the ray
                for f in observable['vectors']:
                    used_fields[f] = used_fields[f] @ sightline.direction_vector

                # Periodic images of each point that reach the ray, moved to where the ray sees them
                radii = sim.radius_mapping(used_fields)
                k, shift = _Refine_Near_Ray(used_fields['Coordinates'],np.arange(len(idx)),radii,
                                            sightline.sub_Origins[i],sightline.sub_Lengths[i],sightline.direction_vector,sim.box_size)
                coords = used_fields['Coordinates'][k] + shift * sim.box_size
                used_fields = {key: v[k] for key, v in used_fields.items() if key != 'Coordinates'}

                transformed_points = Transform_Points(subSL, coords)

                # Quantity per gram for each particle (physical, at the snapshot's redshift)
                z = sightline.sub_BoxRedshifts[i]
                particle_compute = observable['particle_func'](used_fields, z)

                # Deposit along the ray, in simulation units (per 10^10 Msun per ckpc^3)
                compute_field, lengths, ids = sim.process_data(transformed_points,used_fields,particle_compute,sightline.sub_Lengths[i])

                # Convert to physical: per cm^3
                compute_field = compute_field * (MASS_UNIT / KPC**3) * (1+z)**3     # one factor: MASS_UNIT alone overflows float32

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

# -- Physical constants (cgs) -- #
K_B     = 1.380649e-16      # Boltzmann constant [erg / K]
SIGMA_T = 6.6524587e-25     # Thomson cross section [cm^2]
ME_C2   = 8.1871057e-7      # electron rest energy [erg]
C_LIGHT = 2.99792458e10     # speed of light [cm / s]
PC      = 3.0857e18         # parsec [cm]
GAMMA   = 5.0 / 3.0         # adiabatic index of the gas
B_UNIT  = 2.60              # TNG magnetic field unit, (UnitPressure)^1/2 [uG]


def _Free_Electrons(data):
    """
    Free electrons per gram of each particle (ElectronAbundance is per H atom). Star-forming gas is cut: its
    electrons are sub-grid ISM.
    """

    return data['ElectronAbundance'] * X_H / M_P * (data['StarFormationRate'] == 0)


def Particle_DM(data, redshift):
    """
    Free electrons per gram.
    """

    return _Free_Electrons(data)


def Particle_RM(data, redshift):
    """
    Free electrons per gram times the magnetic field along the ray [uG]. MagneticField is in TNG's units,
    h / a^2 (UnitPressure)^1/2, with the h already taken out when loading.
    """

    B_par = data['MagneticField'] * (1+redshift)**2 * B_UNIT
    return _Free_Electrons(data) * B_par


def Particle_tSZ(data, redshift):
    """
    Free electrons per gram times k_B T [erg]. T from InternalEnergy [(km/s)^2], with the mean molecular weight from
    the electron abundance.
    """

    mu = 4 / (1 + 3*X_H + 4*X_H*data['ElectronAbundance'])
    T = (GAMMA - 1) * data['InternalEnergy'] * 1e10 * mu * M_P / K_B
    return _Free_Electrons(data) * K_B * T


def Particle_kSZ(data, redshift):
    """
    Free electrons per gram times the peculiar velocity along the ray [cm/s], > 0 moving away from the observer.
    Velocities are in km sqrt(a) / s.
    """

    v_par = data['Velocities'] * 1e5 / np.sqrt(1+redshift)
    return _Free_Electrons(data) * v_par


# 'vectors' are turned into their component along the ray before the particle function sees them
OBSERVABLES = {'DM':  {'particle_func': Particle_DM,
                       'fields': ['ElectronAbundance','StarFormationRate'], 'vectors': [],
                       'C': 1, 'p': 1, 'field_units': 'cm^-3', 'units': 'pc cm^-3'},

               'RM':  {'particle_func': Particle_RM,
                       'fields': ['ElectronAbundance','StarFormationRate','MagneticField'], 'vectors': ['MagneticField'],
                       'C': 0.812, 'p': 2, 'field_units': 'cm^-3 uG', 'units': 'rad m^-2'},

               'tSZ': {'particle_func': Particle_tSZ,
                       'fields': ['ElectronAbundance','StarFormationRate','InternalEnergy'], 'vectors': [],
                       'C': SIGMA_T / ME_C2 * PC, 'p': 0, 'field_units': 'erg cm^-3', 'units': 'y'},

               'kSZ': {'particle_func': Particle_kSZ,
                       'fields': ['ElectronAbundance','StarFormationRate','Velocities'], 'vectors': ['Velocities'],
                       'C': -SIGMA_T / C_LIGHT * PC, 'p': 0, 'field_units': 'cm^-2 s^-1', 'units': 'dT/T'}}
