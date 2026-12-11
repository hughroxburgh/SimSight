import os

import caesar
from readgadget import readsnap
import yt
yt.funcs.mylog.setLevel(50)
from time import time as clock
from copy import deepcopy
from glob import glob

import numpy as np
from astropy.cosmology import FlatLambdaCDM

from .._utils import _Progress_Print, _Smart_Tqdm

class SIMBA_SightlineSim():
    def __init__(self,data_path,snap_files,halo_files):

        self.data_path = data_path      # Overall path to the simulation data
        self.snap_files = snap_files    # pattern of the snapshot files, e.g. 'snap_m100n1024_{snap:03d}.hdf5'
        self.halo_files = halo_files    # pattern of the halo files, e.g. 'Groups/fof_subhalo_tab_{snap:03d}.hdf5'

        self.snaps = self._find_snapshots(snap_files)               # Reverse sorted list of snapshot numbers for which files exist
        sim = self._SimbaCaesarManipulation(self.snaps.max())       # Load the simulation at the highest snapshot to get cosmology and box size

        self.hub = sim.simulation.hubble_constant
        self.cosmo = FlatLambdaCDM(H0=sim.simulation.hubble_constant*100, Om0=sim.simulation.omega_matter,Ob0=sim.simulation.omega_baryon)
        self.box_size = sim.simulation.boxsize.value+0
        self.name = 'SIMBA'

        self.kernel = 1     # The kernel type for SPH interpolation: 1 = Cubic Spline
        self._point_find_fields = ['SmoothingLength']      # Fields needed for point finding, used in _point_find.py
        self._compute_fields = ['Masses','SmoothingLength']              # Fields needed for computing observables, used in _compute.py

        self._halo_cache = None     # Cache for halo data to avoid reloading from disk if the same snapshot is requested multiple times

        self.get_redshifts()    # get redshifts for all snapshots 

    def _find_snapshots(self,pattern):
        """
        Find which snapshots have a file matching pattern, e.g. 'snap_m100n1024_{snap:03d}.hdf5'.
        """

        start, end = pattern.split('{snap')
        end = end.split('}')[1]
        start = os.path.join(self.data_path,start)

        snaps = []
        for f in glob(f'{start}*{end}'):
            num = f[len(start):len(f)-len(end)]
            if num.isdigit():
                snaps.append(int(num))

        if len(snaps) == 0:
            raise FileNotFoundError(f'No files matching {pattern} in {self.data_path}')

        return np.array(sorted(snaps))[::-1]

    def get_redshifts(self,snaps=None):
        """
        Get redshifts for the snaps in use.
        """

        redshifts = np.array([0,1.6742000e-02, 3.3612000e-02, 5.0617000e-02, 6.7760000e-02, 8.5046000e-02, 1.0247900e-01, 1.2006500e-01,
                        1.3780700e-01, 1.5571200e-01, 1.7378400e-01, 1.9202900e-01, 2.1045100e-01, 2.2905700e-01, 2.4785200e-01, 2.6684200e-01,
                        2.8603400e-01, 3.0543200e-01, 3.2504400e-01, 3.4487600e-01, 3.6493400e-01, 3.8522500e-01, 4.0575700e-01, 4.2653700e-01,
                        4.4757100e-01, 4.6886800e-01, 4.9043500e-01, 5.1228000e-01, 5.3441200e-01, 5.5683900e-01, 5.7956900e-01, 6.0261200e-01,
                        6.2597600e-01, 6.4967200e-01, 6.7370900e-01, 6.9809600e-01, 7.2284500e-01, 7.4796500e-01, 7.7346900e-01, 7.9936600e-01,
                        8.2566900e-01, 8.5238900e-01, 8.7954000e-01, 9.0713200e-01,  9.3518100e-01, 9.6369900e-01, 9.9270000e-01, 1.0221980e+00,
                        1.0522080e+00, 1.0827470e+00, 1.1138280e+00, 1.1454700e+00, 1.1776880e+00, 1.2105010e+00, 1.2439260e+00, 1.2779810e+00,
                        1.3126870e+00, 1.3480630e+00, 1.3841300e+00, 1.4209090e+00, 1.4584220e+00, 1.4966930e+00, 1.5357450e+00, 1.5756030e+00,
                        1.6162920e+00, 1.6578390e+00, 1.7002710e+00, 1.7436170e+00, 1.7879060e+00, 1.8331690e+00, 1.8794390e+00, 1.9267470e+00,
                        1.9751290e+00, 2.0246210e+00, 2.0752590e+00, 2.1270830e+00, 2.1801320e+00, 2.2344490e+00, 2.2900770e+00, 2.3470620e+00,
                        2.4054520e+00, 2.4652950e+00, 2.5266440e+00, 2.5895520e+00,  2.6540760e+00, 2.7202730e+00, 2.7882060e+00, 2.8579380e+00,
                        2.9295360e+00, 3.0030700e+00, 3.0786140e+00, 3.1562440e+00, 3.2360400e+00, 3.3180860e+00, 3.4024710e+00, 3.4892870e+00,
                        3.5786300e+00, 3.6706020e+00, 3.7653110e+00, 3.8628680e+00,  3.9633920e+00, 4.0670060e+00, 4.1738410e+00, 4.2840340e+00,
                        4.3977300e+00, 4.5150820e+00, 4.6362510e+00, 4.7614050e+00, 4.8907250e+00, 5.0244000e+00, 5.1626300e+00, 5.3056270e+00,
                        5.4536150e+00, 5.6068300e+00, 5.7655260e+00, 5.9299680e+00, 6.1004390e+00, 6.2772410e+00, 6.4606930e+00, 6.6511360e+00,
                        6.8489310e+00, 7.0544630e+00, 7.2681450e+00, 7.4904150e+00,   7.7217420e+00, 7.9626280e+00, 8.2136080e+00, 8.4752570e+00,
                        8.7481910e+00, 9.0330710e+00, 9.3306070e+00, 9.6415620e+00, 9.9667590e+00, 1.0307082e+01, 1.0663489e+01, 1.1037011e+01,
                        1.1428765e+01, 1.1839961e+01, 1.2271910e+01, 1.2726037e+01, 1.3203888e+01, 1.3707152e+01, 1.4237665e+01, 1.4797437e+01,
                        1.5388664e+01, 1.6013753e+01, 1.6675347e+01, 1.7376352e+01, 1.8119968e+01, 1.8909730e+01, 1.9749544e+01, 9.9000000e+01]).astype(np.float32)

        if snaps is not None:
            self.snaps = np.sort(snaps)[::-1]

        self.redshifts = redshifts[::-1][self.snaps]
    
    def _SimbaSnapManipulation(self,snap_num):
        """
        Path to the snapshot file for snapshot number snap_num.
        """

        return os.path.join(self.data_path,self.snap_files.format(snap=snap_num))

    def _SimbaCaesarManipulation(self,snap_num):
        """
        Load the Caesar halo catalogue for snapshot number snap_num.
        """

        return caesar.load(os.path.join(self.data_path,self.halo_files.format(snap=snap_num)))



    # ------------------------------- LOAD PARTICLE DATA ------------------------------- #


    
    def _load_electron_abundnace(self,snap_file):
        """
        Specific for extracting electron abundance from the Grackle fields in SIMBA snapshots. The electron abundance is calculated as:
        ne = (HII + HeII/4 + 2*HeIII/4) / xH, where xH is the hydrogen mass fraction (0.76 for SIMBA).
        """

        HII     = readsnap(snap_file, 'GrackleHII',   'gas',units=0,suppress=1)  # mass fraction
        HeII    = readsnap(snap_file, 'GrackleHeII',  'gas',units=0,suppress=1)  # mass fraction
        HeIII   = readsnap(snap_file, 'GrackleHeIII', 'gas',units=0,suppress=1)

        xH = 0.76

        ElectronAbundance = (HII + HeII/4 + 2*HeIII/4) / xH

        del HII
        del HeII
        del HeIII

        return ElectronAbundance
    
    def load_data(self,particle_type,fields,snap_num,verbose=True):
        """
        Load particle data. 
        """

        if verbose:
            msg = f"    loading {self.name} snapshot {snap_num} data"
            print(msg,end='\r',flush=True)
            ts = clock()

        fields = deepcopy(fields)

        # Map the requested fields to the actual field names in the snapshot files
        field_transfer = {'Coordinates':'pos',
                         'Density':'rho',
                         'ElectronAbundance':'ne',
                         'StarFormationRate':'sfr',
                         'Masses': 'mass',
                         'SmoothingLength':'hsml',
                         'ParticleIDs' : 'pid',
                         'Metallicity' : 'z',
                         'StellarFormationTime' : 'age',
                         'InternalEnergy' : 'u',
                         'Velocities' : 'vel'}

        snap_file = self._SimbaSnapManipulation(snap_num)    # Get a path to the snapshot file for the given snapshot number

        data = {}

        # -- Electron abundance needs to be calculated explicitly from the Grackle fields -- #
        if 'ElectronAbundance' in fields:
            data['ElectronAbundance'] = self._load_electron_abundnace(snap_file)    
            fields.remove('ElectronAbundance')

        # -- Load the remaining fields using readsnap -- #
        for field in fields:
            if field not in field_transfer:
                raise ValueError(f"{self.name} snapshots have no '{field}' field (e.g. MagneticField: SIMBA is not an MHD run)")
            true_field = field_transfer[field]
            data[field] = readsnap(snap_file, true_field, particle_type, units=0, suppress=1)

        # -- Convert the units of the loaded data to physical -- #
        if 'Coordinates' in fields:
            data['Coordinates'] = data['Coordinates'] / self.hub
        if 'Density' in fields:
            data['Density'] = data['Density'] * self.hub**2
        if 'Masses' in fields:
            data['Masses']  /= self.hub
        if 'SmoothingLength' in fields:
            # GIZMO's SmoothingLength is the full kernel support radius (W = 0 beyond it), in ckpc/h
            data['SmoothingLength'] = data['SmoothingLength'] / self.hub
        
        if verbose:
            _Progress_Print(msg,ts)

        return data



    # ------------------------------- LOAD HALO DATA ------------------------------- #
    

    
    def _load_particle_ids(self,snap_num,stars=True,gas=True):
        """
        Load the particle IDs for stars and/or gas in the given snapshot number. 
        This is used to cache the particle IDs for halos, so that they can be quickly accessed without having to reload the entire halo catalogue.
        """

        msg = '    loading particle ID cache'
        print(msg, end='\r')
        ts = clock()

        # -- If the halo cache is not loaded or is for a different snapshot, load the halos for the given snapshot number -- #
        if self._halo_cache is None or self._halo_cache['snapshot'] != snap_num:
            self.load_halos(snap_num,return_dict=False)

        # -- Load the particle IDs for stars and/or gas and store them in the halo cache -- #
        if stars:
            self._halo_cache['star_ids'] = self.load_data('stars',['ParticleIDs'],snap_num,verbose=False)['ParticleIDs']
        if gas:
            self._halo_cache['gas_ids'] = self.load_data('gas',['ParticleIDs'],snap_num,verbose=False)['ParticleIDs']

        _Progress_Print(msg,ts)


    def load_halos(self,snap_num,return_dict=True,cache_stars_particles=False, cache_gas_particles=False,verbose=False):
        """
        Load halos for a given snapshot. 
        If return_dict is True, return a list of dictionaries with halo properties. If False, return the full caesar halo objects.
        """

        if verbose:
            msg = f"    loading {self.sim.name} snapshot {snap_num} halos"
            ts = clock()
            print(msg, end='\r', flush=True)

        sim = self._SimbaCaesarManipulation(snap_num)   # Load the caesar halo catalogue for the given snapshot number

        self._halo_cache = {'snapshot': snap_num,       # Cache the data
                            'halos_full': sim.halos}

        # If requested, load the particle IDs for stars and/or gas and store them in the halo cache
        if cache_stars_particles or cache_gas_particles:
            self._load_particle_ids(snap_num,stars=cache_stars_particles,gas=cache_gas_particles)


        if return_dict:

            n = len(sim.halos)

            pos      = np.array(sim._halo_data['minpotpos'][:],                        dtype=np.float32)    # Center of potential position
            nstar    = np.array(sim._halo_data['nstar'][:],                             dtype=np.int32)     # Number of star particles in the halo
            r200c    = np.array(sim._halo_dicts['virial_quantities']['r200c'][:],       dtype=np.float32)   # Virial radius of the halo
            m200c    = np.array(sim._halo_dicts['virial_quantities']['m200c'][:],       dtype=np.float32)   # Virial mass of the halo
            gas_mass = np.array(sim._halo_dicts['masses']['gas'][:],                    dtype=np.float32)   # Mass of gas in the halo
            stellar  = np.array(sim._halo_dicts['masses']['stellar'][:],                dtype=np.float32)   # Mass of stars in the halo

            halos = [
                {
                    'ID':          i,
                    'Pos':         pos[i],
                    'Radius':      r200c[i],
                    'TotalMass':   m200c[i],
                    'GasMass':     gas_mass[i],
                    'StellarMass': stellar[i],
                    'NumStars':    nstar[i],
                }
                for i in _Smart_Tqdm(range(n), desc=f'    generating snap {snap_num} halos dict')
            ]

            del pos, nstar, r200c, m200c, gas_mass, stellar

            if verbose:
                _Progress_Print(msg, ts)

            return halos

        
    def load_halo(self,snap_num,halo_id,load_stars=False,load_gas=True): 
        """
        Load an individual halo, both its properties and optionally the particle IDs of its stars and/or gas particles.
        """

        # If the halo cache is not loaded or is for a different snapshot, load the halos for the given snapshot number
        if self._halo_cache is None or self._halo_cache['snapshot'] != snap_num:
            self.load_halos(snap_num,return_dict=False)

        # If requested, load the particle IDs for stars and/or gas and store them in the halo cache
        if load_stars or load_gas:
            self._load_particle_ids(snap_num,stars=load_stars,gas=load_gas)

        # Access the halo from the cache and construct a dictionary with its properties
        c = self._halo_cache
        halo = c['halos_full'][halo_id]

        halo_dict = {'ID' : halo_id,
                     'Pos' : halo.minpotpos.value.astype(np.float32),
                     'Radius' : halo.virial_quantities['r200c'].value.astype(np.float32),
                     'TotalMass' : halo.virial_quantities['m200c'].value.astype(np.float32),
                     'GasMass' : halo.masses['gas'].value.item(),
                     'StellarMass' : halo.masses['stellar'].value.item(),
                     "NumStars" : halo.nstar
                    #  'GalaxyIDs' : halo.galaxy_index_list
                     }
        
        if load_stars:
            halo_dict['StarsParticleIDs'] = c['star_ids'][halo.slist]

        if load_gas:
            halo_dict['GasParticleIDs'] = c['gas_ids'][halo.glist]
        
        return halo_dict



    # ------------------------------- PROCESS DATA ------------------------------- #

    
    
    def radius_mapping(self,data):
        """
        Returns effective radii for finding points of impact to ray: the kernel support radius.
        """

        return data['SmoothingLength']

    
    def process_data(self,transformed_points,data,particle_compute,length):
        """
        Process the particle data along a sightline.
        This is where the SPH interpolation is performed: each particle's quantity per unit mass "particle_compute" is spread
        over the ray with its kernel, giving the density of that quantity (Q) along the sightline.
        """

        from ._sph_compute import Find_Intersection_Intervals, Build_Sparse_Weights, Kernel_Sum, Nearest_Particle

        t_res = 10 # Define fine grid spacing in ckpc

        # Midpoints of full cells
        t_grid = np.arange(t_res/2, length, t_res)
        lengths = np.full_like(t_grid, t_res, dtype=float)

        # Append last partial segment if it exists
        if length % t_res > 0:
            t_grid = np.append(t_grid, length)          # sample at exact endpoint
            lengths = np.append(lengths, length % t_res)     # segment length = leftover

        # _sph_compute uses the Monaghan convention (support 2h); GIZMO's SmoothingLength is the support radius,
        # so h = SmoothingLength / 2. The cubic spline is then identical to GIZMO's.
        h_kernel = data['SmoothingLength'] / 2

        # Find the intervals along the ray where each particle's kernel contributes to the sightline
        particle_intervals = Find_Intersection_Intervals(transformed_points,h_kernel)

        # Build a matrix for how much weight each particle contributes to each point along the sightline
        weight_matrix = Build_Sparse_Weights(t_grid,transformed_points,h_kernel,
                                            particle_intervals[:,0].astype(int),particle_intervals[:,1],particle_intervals[:,2],self.kernel)
        p_idx, g_idx, weights = weight_matrix   # p_idx = particle indices, g_idx = grid indices, weights = contribution weights

        # Density of the quantity along the sightline: the same sum, with each particle's mass times its q
        compute_field = np.zeros_like(t_grid)
        Kernel_Sum(compute_field, p_idx, g_idx, weights, data['Masses'] * particle_compute)

        ids = Nearest_Particle(t_grid,transformed_points)

        return compute_field, lengths, ids