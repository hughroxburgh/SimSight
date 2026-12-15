import multiprocessing
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor

import warnings
warnings.filterwarnings('ignore')
from glob import glob
import os

from time import time as clock
import numpy as np

from .sims import load_sim
from ._visualiser_class import VisualSim
from ._utils import _Progress_Print, _Smart_Tqdm, _Is_Interactive,Cleanup_Memory,_Snapshots_Done, _Need_Points, _Halo_Gas_Needed


class SightlineSim():

    def __init__(self,sim,data_path,num_cores=None,backend='threading',**sim_kwargs):
        """
        sim : which simulation suite, 'TNG' or 'SIMBA'.
        data_path : where the simulation data is stored.
        num_cores : cores used for parallel steps (default: all available).
        backend : joblib backend for the parallel steps.
        **sim_kwargs : passed to the simulation's loader, e.g. snap_files and halo_files for SIMBA.
        """

        # -- Set up init -- #
        self.data_path = data_path      # path to simulation data
        self.backend = backend          # joblib backend for parallel steps
        if num_cores is None:
            self.num_cores = int(multiprocessing.cpu_count())
        else:
            self.num_cores = num_cores  

        # -- Select Simulation Suite -- #
        self.sim = load_sim(sim,data_path,**sim_kwargs)
        print(f'Initialised {self.sim.name}',flush=True)

        # -- Visualiser -- #
        self.Vis = VisualSim(self)

        self._cylinder_max = 10
        self._findtype_calibrated = False
        self._halo_search_factor = 5.0


    
    # ------------------------------- GENERATING / PARTITIONING SIGHTLINES ------------------------------- #



    def generate_sightlines(self,redshift,n_sightlines=1,method='random',origin=None,direction_vector=None):
        """
        Generate Sightline objects with random (isotropic) or HEALPix directions.

        - redshift : float or function
            redshift the sightlines reach: one value for all, or a function of n returning n redshifts, e.g.
            lambda n: np.random.uniform(0.1,1,n), or a scipy distribution's .rvs. 'fullsky' takes a single value.
        - n_sightlines : int
            number of sightlines. For 'fullsky', rounded to the nearest HEALPix pixel count.
        - method : str
            'random' -- random origins in the box and isotropic directions.
            'fullsky' -- one origin, directions on a HEALPix grid.
        - origin : array
            origin for every sightline (default: random, one per sightline for 'random').
        - direction_vector : array
            direction for every sightline (default: random isotropic). Only for 'random'.
        """

        from ._sightline_class import Sightline

        if method == 'random':

            if origin is None:
                origins = np.random.rand(n_sightlines,3).astype(np.float32)*self.sim.box_size
            else:
                origins = np.tile(origin,(n_sightlines,1)).astype(np.float32)

            if direction_vector is None:
                # isotropic: a 3D Gaussian is spherically symmetric, so its direction is uniform on the sphere
                # (a cube-uniform draw favours the box diagonals, up to (sqrt 3)^3 ~ 5x per solid angle)
                directions = np.random.normal(size=(n_sightlines,3)).astype(np.float32)
                directions /= np.linalg.norm(directions,axis=1,keepdims=True)
            else:
                directions = np.tile(direction_vector,(n_sightlines,1)).astype(np.float32)

        elif method == 'fullsky':

            import healpy as hp

            if callable(redshift):
                raise ValueError("'fullsky' takes a single redshift")

            nside = np.sqrt(n_sightlines/12)
            nside = np.round(nside).astype(int)
            n = hp.nside2npix(nside)
            ipix = np.arange(n)
            x, y, z = hp.pix2vec(nside, ipix)
            directions = np.column_stack([x, y, z]).astype(np.float32)
            n_sightlines = len(directions)
            if origin is None:
                origin = np.random.rand(1,3).astype(np.float32)*self.sim.box_size
            origins = np.tile(origin, (n_sightlines, 1)).astype(np.float32)
            print(f'N HEALpix sightlines = {n_sightlines}, origin = {origin}',flush=True)

        else:
            raise ValueError(f"Unknown method '{method}'. Use 'random' or 'fullsky'.")

        # -- Draw redshifts -- #
        if callable(redshift):
            redshifts = np.asarray(redshift(n_sightlines))
        else:
            redshifts = np.full(n_sightlines,redshift)

        sightlines = []
        for i in range(n_sightlines):
            SL = Sightline(origin=origins[i],direction_vector=directions[i],target_redshift=redshifts[i])
            SL.sightline_idx = i
            sightlines.append(SL)

        return sightlines
    

    def _generate_and_partition_sightlines(self,n_sightlines,redshift,parallel=True,method='random',origin=None):
        """
        Generate sightlines and partition them.
        """

        # -- Generate sightlines -- #
        sightlines = self.generate_sightlines(redshift,n_sightlines,method,origin)

        # -- Partition the first sightline (the rest follow, and the snapshots needed are reported at the end) -- #
        sightlines[0].partition(self.sim,verbose=False)

        # -- Partition remaining sightlines -- #
        if parallel:
            sightlines[1:] = Parallel(n_jobs=self.num_cores,backend=self.backend)(
                delayed(sl.partition)(self.sim,verbose=False) for sl in _Smart_Tqdm(sightlines[1:],desc='Creating all sightlines')
                )
        else:

            for sl in _Smart_Tqdm(sightlines[1:],desc='Creating all sightlines'):
                sl.partition(self.sim,verbose=False)

        print(f'Snapshots needed: {max(int(sl.sub_Snapshots[-1]) for sl in sightlines) + 1}',flush=True)

        return sightlines

    def _setup_sightlines(self,n_sightlines,redshift,sightlines,method,origin,save_path,parallel):
        """
        Sightlines to run: the ones given, else loaded from save_path, else new ones.

        - redshift : float or function
            a number extends given / loaded sightlines to it. A distribution (function of n) leaves them at their
            own redshifts, and is only drawn from for new sightlines.
        - n_sightlines : int
            given / loaded sightlines are topped up to this many with new ones.
        """

        if sightlines is None and save_path is not None:
            sightlines = self.load_sightlines(save_path)

        # -- Nothing to start from: new sightlines -- #
        if sightlines is None:
            if n_sightlines is None or redshift is None:
                raise ValueError('Provide n_sightlines and redshift, or sightlines / a save_path to load from')
            return self._generate_and_partition_sightlines(n_sightlines,redshift,parallel,method,origin)

        sightlines = list(sightlines)
        n_existing = len(sightlines)

        # -- Extend existing sightlines (only to a fixed redshift) -- #
        if redshift is not None and not callable(redshift):
            for sl in sightlines:
                sl.extend(self.sim,redshift)

        # -- Top up with new sightlines -- #
        if n_sightlines is not None and n_sightlines > n_existing:
            if method != 'random':
                raise ValueError("Can only top up sightlines with method='random'")

            if redshift is None:
                redshift = max([sl.target_redshift for sl in sightlines])

            new = self._generate_and_partition_sightlines(n_sightlines-n_existing,redshift,parallel,method,origin)
            for i, sl in enumerate(new):
                sl.sightline_idx = n_existing + i       # continue the numbering of the existing sightlines
            sightlines.extend(new)

        return sightlines
    


    # ------------------------------- LOADING / SAVING SIGHTLINES ------------------------------- #



    def load_sightlines(self,directory_path=None,percent=100,sl_files=None,with_pidx=False):
        """
        Load sightlines from a directory or a list of files.
        """

        import pickle
        from glob import glob

        if directory_path is not None and sl_files is not None:
            raise ValueError('"directory_path" and "sl_path" cannot both be provided!')
        
        elif directory_path is not None:
            if os.path.exists(directory_path):

                if not _Is_Interactive():
                    msg = f"Loading sightlines"
                    ts = clock()
                    print(msg,end='\r',flush=True)

                files = sorted(glob(f'{directory_path}/*.pkl'))
                if len(files) > 0:
                    n_files = int(percent*len(files)/100)
                    sightlines = []
                    for file in _Smart_Tqdm(files[:n_files],desc='Loading sightlines'):
                        sightline_idx = int(file.split('_')[-1].split('.pkl')[0])
                        with open(file,'rb') as f:
                            SL = pickle.load(f)
                            SL.sightline_idx = sightline_idx
                            if getattr(SL,'cosmo',None) is None:    # saved before sightlines kept their cosmology
                                SL.cosmo = self.sim.cosmo

                        if with_pidx:
                            # entries can be ['Removed'], [] or arrays of indices (a snapshot computed but not
                            # reduced), so never compare them with == directly
                            removed = [i for i, p in enumerate(SL.sub_PointsIdx)
                                       if len(p) == 1 and isinstance(p[0], str) and p[0] == 'Removed']
                            if len(removed) > 0:
                                path = f'{directory_path}/sightline_{sightline_idx}_PointsIdx.npy'
                                if not os.path.exists(path):
                                    e = f'No stored PointsIdx found for sightline {sightline_idx}'
                                    raise FileExistsError(e)
                                saved = np.load(path,allow_pickle=True).tolist()
                                for i in removed:
                                    SL.sub_PointsIdx[i] = saved[i] if i < len(saved) else []

                        sightlines.append(SL)


                    
                    if not _Is_Interactive():
                        _Progress_Print(msg,ts)
                        
                    return np.array(sightlines)
            else:
                print('No sightlines saved in directory_path.',flush=True)
                return None
            
        else:
            n_files = int(percent*len(sl_files)/100)
            sightlines = []
            for file in _Smart_Tqdm(sl_files[:n_files],desc='Loading sightlines'):
                sightline_idx = int(file.split('_')[-1].split('.pkl')[0])
                with open(file,'rb') as f:
                    SL = pickle.load(f)
                    SL.sightline_idx = sightline_idx
                    if getattr(SL,'cosmo',None) is None:
                        SL.cosmo = self.sim.cosmo
                    sightlines.append(SL)

            return np.array(sightlines)
                    

    def save_sightlines(self, sightlines, save_path):
        """
        Save sightlines to a directory, removing any previously saved sightlines that are no longer present.
        """

        if not _Is_Interactive():
            msg = f"    saving sightlines to {save_path}"
            ts = clock()
            print(msg, end='\r', flush=True)

        files = glob(f'{save_path}/*.pkl')

        def _save_one(sl):
            return sl.save(save_path, return_file=True)

        saved_files = Parallel(n_jobs=self.num_cores, backend='loky')(
            delayed(_save_one)(sl)
            for sl in _Smart_Tqdm(sightlines, desc='    saving sightlines')
        )

        get_reusable_executor().shutdown(wait=True)

        saved_set = set(saved_files)
        for file in files:
            if file not in saved_set:
                os.remove(file)

        if not _Is_Interactive():
            _Progress_Print(msg, ts)

        Cleanup_Memory()



    # ------------------------------- COMPUTATION ARCHITECTURE ------------------------------- #

    def _auto_findtype(self,sightlines,snap,need_gas):
        """
        Cheaper point finder for this snapshot: voxel if more than self.cylinder_max sightlines need point finding,
        or if the halo gas sums need the voxel grid anyway; cylinder otherwise.
        """

        n = len(_Need_Points(sightlines,snap))

        if need_gas or n > self._cylinder_max:
            findtype = 'voxel'
        else:
            findtype = 'cylinder'

        print(f'    {n} sightlines need point finding -> {findtype} (cylinder_max = {self._cylinder_max})',flush=True)

        return findtype


    def _calibrate_findtype(self,sightlines,snap,data,radii,coarse_radius,build_time):
        """
        Time one cylinder search and set self.cylinder_max = voxel build time / cylinder time: the number of
        sightlines above which building the voxel grid is cheaper. Both scale with the particle number, so it holds
        for the rest of the run. Calibrated as if serial: cylinder searches are memory bound and don't scale well
        with cores, so this errs towards building the grid.
        """

        from ._point_find import Points_In_Sightline

        sl = _Need_Points(sightlines,snap)[0]
        todo = [i for i in range(sl.num_sub_sightlines) if sl.sub_Snapshots[i] == snap and len(sl.sub_PointsIdx[i]) == 0]

        ts = clock()
        Points_In_Sightline(sl,snap,None,data['Coordinates'],radii,coarse_radius,'cylinder',self.sim.box_size)
        cylinder_time = clock() - ts

        for i in todo:
            sl.sub_PointsIdx[i] = []        # undo, so the voxel search fills it like every other sightline

        self._cylinder_max = max(1, int(build_time / cylinder_time))
        self._findtype_calibrated = True

        print(f'    calibrated: voxel build {build_time:.1f}s, cylinder {cylinder_time:.1f}s -> cylinder_max = {self._cylinder_max}',flush=True)


    def _finder_architecture(self,data,findtype,percentile=99.9):
        """
        Point finding architecture: either a KDTree or a voxel grid, with the largest kernels (giants) tested individually. 
        """

        # -- Define particle radii and the maximum radius to search within -- #
        radii = self.sim.radius_mapping(data)
        coarse_radius = np.percentile(radii,percentile)
        giant_bool = radii > coarse_radius
        giant_idx = np.where(giant_bool)[0]
        giant_pts = data['Coordinates'][giant_idx]
        giant_radii = radii[giant_idx]

        ts = clock()
        if findtype == 'tree':
                
            from ._point_find import Build_Tree

            #  -- Generate KDTree of all points in simulation -- #
            msg = f"    generating KDTree"
            print(msg,end='\r')
            tree = Build_Tree(data['Coordinates'], self.sim.box_size, exclude=giant_bool)
            _Progress_Print(msg,ts)

            return tree, radii, coarse_radius, giant_idx, giant_pts, giant_radii

        elif findtype == 'voxel':

            from ._point_find import Build_Voxel_Grid

            msg = f"    generating voxelgrid"
            print(msg,end='\r')

            # -- Voxels of the coarse radius; the largest kernels (giants) are tested individually instead -- #
            voxel_grid = Build_Voxel_Grid(data['Coordinates'], coarse_radius, self.sim.box_size, exclude=giant_bool)

            _Progress_Print(msg,ts)

            Cleanup_Memory()

            return voxel_grid, radii, coarse_radius, giant_idx, giant_pts, giant_radii

        elif findtype == 'cylinder':

            return data['Coordinates'], radii, coarse_radius, None, None, None

    def _voxel_grid(self,data,percentile=99.9):
        """
        The voxel grid the 'voxel' point finder builds (same voxel size and giant exclusion), for snapshots where
        point finding was skipped. data needs the point-finding fields.
        """
        from ._point_find import Build_Voxel_Grid

        radii = self.sim.radius_mapping(data)
        coarse_radius = np.percentile(radii,percentile)
        return Build_Voxel_Grid(data['Coordinates'], coarse_radius, self.sim.box_size, exclude=radii > coarse_radius)
        


    # ------------------------------- FIND POINTS / HALOS IN GIVEN SIGHTLINES ------------------------------- #



    def _snapshot_points_in_sightlines(self,sightlines,snapshot,architecture,points,radii,coarse_radius,findtype,
                                       giant_idx,giant_pts,giant_radii,parallel=False):
        """
        Find the points in the sightlines that are in this snapshot, using the given architecture (tree or voxel grid).
        """
        
        if not _Is_Interactive():
            msg = f"    finding points in sightlines"
            ts = clock()
            print(msg,end='\r',flush=True)

        from ._point_find import Points_In_Sightline
        
        if parallel:
            sightlines = Parallel(n_jobs=self.num_cores, backend=self.backend)(
                delayed(Points_In_Sightline)(sl, snapshot, architecture,points,radii,coarse_radius,findtype,self.sim.box_size,giant_idx,giant_pts,giant_radii)
                for sl in _Smart_Tqdm(sightlines, desc=f"    finding points in sightlines [snap {snapshot}]")
            )
        else:
            for sl in _Smart_Tqdm(sightlines, desc=f"    finding points in sightlines [snap {snapshot}]"):
                Points_In_Sightline(sl,snapshot,architecture,points,radii,coarse_radius,findtype,self.sim.box_size,giant_idx,giant_pts,giant_radii)

        if not _Is_Interactive():
            _Progress_Print(msg,ts)


    def _snapshot_compute_sightlines(self, sightlines, data, observable, snapshot,parallel=False):
        """
        Run compute in all sightlines for this snapshot.
        """

        from ._compute import Compute_Sightline

        if not _Is_Interactive():
            msg = f"    computing snapshot sightlines"
            ts = clock()
            print(msg,end='\r',flush=True)

        if parallel:
            results = Parallel(n_jobs=self.num_cores, backend='threading')(
                delayed(Compute_Sightline)(sl, self.sim, data, observable, snapshot)
                for sl in _Smart_Tqdm(sightlines, desc=f"    computing snapshot sightlines [snap {snapshot}]")
            )
        else:
            results = [Compute_Sightline(sl, self.sim, data, observable, snapshot)
                    for sl in _Smart_Tqdm(sightlines, desc=f"    computing snapshot sightlines [snap {snapshot}]")]

        for sl, sl_results in zip(sightlines, results):
            for sub_idx, compute_field, lengths, ids in sl_results:
                sl.sub_Compute[sub_idx] = compute_field
                sl.sub_Grid[sub_idx] = lengths
                sl.sub_Cells[sub_idx] = ids

        if not _Is_Interactive():
            _Progress_Print(msg,ts)


    def _snapshot_reduce_sightlines(self, sightlines, save_path,parallel=False):
        """
        Reduce all sightlines for this snapshot.
        """

        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'

        if not _Is_Interactive():
            msg = f"    reducing sightlines"
            ts = clock()
            print(msg,end='\r',flush=True)

        def _reduce_one(sl, grid_resolution, save_path):

            sl.reduce(grid_resolution=grid_resolution,
                    save_points_path=save_path)
            
            return sl

        if parallel:
            results = Parallel(n_jobs=self.num_cores, backend='loky',max_nbytes=None)(
                delayed(_reduce_one)(sl, 100, save_path)
                for sl in _Smart_Tqdm(sightlines, desc='    reducing sightlines')
            )

            get_reusable_executor().shutdown(wait=True)

            sightlines[:] = results

        else:
            for i in _Smart_Tqdm(range(len(sightlines)), desc='    reducing sightlines'):
                sightlines[i].reduce(grid_resolution=100,save_points_path=save_path)
                
        if not _Is_Interactive():
            _Progress_Print(msg,ts)

        Cleanup_Memory()


    def _snapshot_find_halos_in_sightlines(self,sightlines,snap,parallel=False):
        """
        Find the halos each sightline crosses in this snapshot. Needs only the halo catalogue, not the particles.
        """

        from scipy.spatial import cKDTree
        from ._point_find import Halos_In_Sightline,_Halos_Near_Ray

        halos = self.sim.load_halos(self.sim.snaps[snap])
        radii = np.array([h['Radius'] for h in halos], dtype=np.float64)
        com   = np.array([h['Pos']    for h in halos], dtype=np.float64)
        tree       = cKDTree(np.mod(com,self.sim.box_size), boxsize=self.sim.box_size)
        max_radius = float(radii.max())

        # -- Warm up numba kernel (pays JIT cost once, on main thread) -- #
        _Halos_Near_Ray(np.zeros(3,dtype=np.float64),np.array([1.,0.,0.],dtype=np.float64),1.0,com[:1],radii[:1])

        if not _Is_Interactive():
            msg = f"    finding halos in sightlines"
            ts = clock()
            print(msg, end='\r', flush=True)

        if parallel:
            Parallel(n_jobs=self.num_cores, backend=self.backend)(
                delayed(Halos_In_Sightline)(sl, snap, halos, com, radii, tree, max_radius,self.sim.cosmo,self.sim.box_size,self._halo_search_factor)
                for sl in _Smart_Tqdm(sightlines, desc='    finding halos in sightlines'))
        else:
            for sl in _Smart_Tqdm(sightlines, desc='    finding halos in sightlines'):
                Halos_In_Sightline(sl, snap, halos, com, radii, tree, max_radius,self.sim.cosmo,self.sim.box_size,self._halo_search_factor)

        if not _Is_Interactive():
            _Progress_Print(msg, ts)

        del halos,radii,com,tree
        Cleanup_Memory()


    def _snapshot_halo_gas(self,sightlines,snap,data,voxel_grid=None):
        """
        Gas within R200c of the halos crossed in this snapshot. Uses voxel_grid if given (e.g. the one point
        finding built), otherwise builds it from data.
        """

        from ._point_find import Crossed_Halo_Gas, Halo_Gas_Weights

        if voxel_grid is None:
            voxel_grid = self._voxel_grid(data)
        weights = Halo_Gas_Weights(data)

        msg = f"    gas within R200c of crossed halos"
        ts = clock()
        print(msg,end='\r',flush=True)
        n_halos = Crossed_Halo_Gas(sightlines, snap, voxel_grid, *weights, self.sim.box_size)
        _Progress_Print(f'{msg} ({n_halos} halos)',ts)

        return n_halos



    # ------------------------------- MAIN FUNCTIONS ------------------------------- #

    def _choose_observable(self,name):
        """
        Get an observable from OBSERVABLES.
        """

        from ._compute import OBSERVABLES

        if name not in OBSERVABLES:
            raise ValueError(f"Unknown observable '{name}'. Available: {list(OBSERVABLES.keys())}")

        return OBSERVABLES[name]

    def _load_fields(self,data,fields,snap):
        """
        Load the fields not already in data (data can be None) and add them to it.
        """

        if data is None:
            data = {}

        missing = [f for f in fields if f not in data]
        if len(missing) > 0:
            data = data | self.sim.load_data(particle_type='gas',fields=missing,snapNum=self.sim.snaps[snap])

        return data

    
    def assign_sightline_to_halos(self,sightlines,method='sphere'):
        """
        Attribute each sightline cell to a halo or to the IGM.

        - sightlines : list
            sightlines to assign, with halos already found.
        - method : str
            'sphere' -- a cell belongs to a halo if it lies within the halo's radius (needs only the halos).
            'particles' -- a cell belongs to a halo if its particle is a member of that halo in the catalogue
            (loads ParticleIDs each snapshot).
        """

        if method == 'sphere':
            for sl in _Smart_Tqdm(sightlines,desc='    assigning halo contribution using spherical approx'):
                sl.assign_to_halos()

        elif method == 'particles':

            n_snaps = max(int(np.max(sl.sub_Snapshots)) for sl in sightlines) + 1
            print(f'Using halo particle membership (snapshots required: {n_snaps})',flush=True)

            for snap in range(n_snaps):
                print(f'\n------Snapshot {snap}------',flush=True)

                data = self.sim.load_data(particle_type='gas',fields=['ParticleIDs'],snapNum=self.sim.snaps[snap])

                for sl in _Smart_Tqdm(sightlines,desc='    assigning halo contribution'):
                    sl.assign_to_halos(method=method,particle_ids=data['ParticleIDs'],snapshot=snap,sim=self.sim)

                del data
                Cleanup_Memory()

        else:
            raise ValueError(f"Unknown method '{method}'. Use 'sphere' or 'particles'.")


    def run_simsight(self,n_sightlines=None,redshift=None,sightlines=None,method='random',origin=None,
                        observable='DM',findtype='auto',find_halos=False,halo_gas=False,reduce_sightlines=False,
                        save_path=None,save_pointsidx=True,max_snaps=None,plot_sightlines=False,halo_search_factor=5,
                        parallel_slgen=False,parallel_findpts=False,parallel_compute=False,parallel_halos=False,parallel_reduce=False):
            """
            Trace sightlines through the simulation and compute an observable along them, snapshot by snapshot:
            find halos (catalogue only) -> find points -> halo gas sums -> compute -> assign and reduce -> save.
            Particle fields are loaded just before the step that needs them, so point finding runs with only the
            point-finding fields in memory. Every step is skipped where it's already done, so a run resumes from save_path.

            # ---- Arguments ---- #

            - n_sightlines : int
                number of sightlines (tops up loaded / given sightlines to this many).
            - redshift : float or function
                redshift the sightlines reach.
            - sightlines : list
                sightlines to run, instead of generating new ones.
            - method : str
                how new sightlines are generated: 'random' or 'fullsky'.
            - origin : array
                origin for new sightlines (default: random).

            - observable : str
                name in OBSERVABLES, e.g. 'DM'.
            - findtype : str
                point finding method: 'voxel', 'cylinder', 'tree', or 'auto' (default). 'auto' picks per snapshot:
                voxel when more than self._cylinder_max sightlines need point finding (or the halo gas sums need the
                grid anyway), cylinder otherwise. self._cylinder_max is measured the first time a voxel grid is built.
            - find_halos : bool
                find the halos each sightline crosses.
            - halo_gas : bool
                also sum the gas within R200c of each crossed halo (needs find_halos).
            - reduce_sightlines : bool
                merge cells away from halos (needs find_halos).

            - max_snaps : int
                only process the first max_snaps snapshots (e.g. for quick tests).
            - save_path : str
                directory to save sightlines to after each snapshot, and to resume from.
            - save_pointsidx : bool
                keep each sightline's particle indices on disk when reducing.
            - plot_sightlines : bool
                plot the first 20 sightlines over the particles at snapshot 0.
            - parallel_slgen, parallel_findpts, parallel_compute, parallel_halos, parallel_reduce : bool
                run that step in parallel.
            """

            from ._point_find import HALO_GAS_FIELDS

            if (halo_gas or reduce_sightlines) and not find_halos:
                raise ValueError('halo_gas and reduce_sightlines need find_halos=True')

            # -- Observable and the fields it needs -- #
            observable_name = observable
            observable = self._choose_observable(observable_name)

            # -- Fields needed for point finding, computing, and halo gas sums -- #
            point_find_fields = ['Coordinates'] + self.sim._point_find_fields
            compute_fields = ['Coordinates'] + self.sim._compute_fields + observable['fields']
            gas_fields = point_find_fields + HALO_GAS_FIELDS          # point-finding fields for the voxel grid

            # -- Sightlines: given, loaded, or new -- #
            sightlines = self._setup_sightlines(n_sightlines,redshift,sightlines,method,origin,save_path,parallel_slgen)
            for sl in sightlines:
                sl.observable = observable_name

            snaps_required = max(sl.sub_Snapshots[-1] for sl in sightlines) + 1
            if max_snaps is not None:
                snaps_required = min(snaps_required, max_snaps)

            for snap in range(snaps_required):

                # -- What still needs doing in this snapshot -- #
                need_halos = find_halos and snap >= _Snapshots_Done(sightlines, ptfind=False, grid=False, halos=True)
                need_ptfind = snap >= _Snapshots_Done(sightlines, grid=False)
                need_compute = snap >= _Snapshots_Done(sightlines, grid=True)
                need_gas = halo_gas and (need_halos or _Halo_Gas_Needed(sightlines,snap))

                if not (need_halos or need_ptfind or need_compute or need_gas):
                    continue

                print(f'\n------Snapshot {snap}------',flush=True)

                # -- 1. Halos: catalogue only, before any particles are loaded -- #
                if need_halos:
                    self._halo_search_factor = halo_search_factor 
                    self._snapshot_find_halos_in_sightlines(sightlines,snap,parallel_halos)

                data = None
                architecture = None
                snap_findtype = None

                # -- 2. Point finding -- #
                if need_ptfind:
                    data = self._load_fields(data,point_find_fields,snap)

                    snap_findtype = findtype
                    if findtype == 'auto':
                        snap_findtype = self._auto_findtype(sightlines,snap,need_gas)

                    ts = clock()
                    architecture, radii, coarse_radius, giant_idx, giant_pts, giant_radii = self._finder_architecture(data,snap_findtype)
                    build_time = clock() - ts

                    # -- First voxel grid of an auto run: measure where cylinder stops being cheaper -- #
                    if findtype == 'auto' and snap_findtype == 'voxel' and not self._findtype_calibrated:
                        self._calibrate_findtype(sightlines,snap,data,radii,coarse_radius,build_time)

                    self._snapshot_points_in_sightlines(sightlines,snap,architecture,data['Coordinates'],radii,coarse_radius,snap_findtype,
                                                        giant_idx,giant_pts,giant_radii,parallel_findpts)
                    del radii, giant_idx, giant_pts, giant_radii

                    if plot_sightlines and snap == 0:
                        self.Vis.plot_many_sightlines(sightlines,n_sightlines=min(len(sightlines),20),points=data['Coordinates'],n_subsightlines=1)

                # -- 3. Halo gas sums -- #
                if need_gas:
                    data = self._load_fields(data,gas_fields,snap)
                    voxel_grid = architecture if snap_findtype == 'voxel' else None      # otherwise built from data
                    self._snapshot_halo_gas(sightlines,snap,data,voxel_grid)
                    del voxel_grid

                del architecture
                Cleanup_Memory()

                # -- 4. Compute -- #
                if need_compute:
                    data = self._load_fields(data,compute_fields,snap)
                    self._snapshot_compute_sightlines(sightlines,data,observable,snap,parallel_compute)

                del data
                Cleanup_Memory()

                # -- 5. Assign cells to halos and reduce -- #
                if find_halos:
                    self.assign_sightline_to_halos(sightlines)
                    if reduce_sightlines:
                        self._snapshot_reduce_sightlines(sightlines,save_path if save_pointsidx else None,parallel_reduce)

                # -- 6. Save -- #
                if save_path is not None:
                    self.save_sightlines(sightlines,save_path)

            return np.array(sightlines)



    def find_halos_in_sightlines(self,sightlines,halo_gas=False,parallel=False,save_path=None,max_snaps=None,halo_search_factor=5):
        """
        Find the halos each sightline crosses, snapshot by snapshot, from the halo catalogues only. Snapshots already
        done are skipped, so this can be run on sightlines traced without halos.

        # ---- Arguments ---- #

        - sightlines : list
            sightlines to find halos in.
        - halo_gas : bool
            also sum the gas within R200c of each crossed halo. Loads the particles each snapshot (run_simsight does
            it with the particles it already has in memory).
        - parallel : bool
            find halos in the sightlines in parallel.
        - save_path : str
            if given, save the sightlines here after each snapshot.
        - max_snaps : int
            only process the first max_snaps snapshots.
        - halo_search_factor : float
            search for halos within halo_search_factor * R200c of the sightline. 
        """

        from ._point_find import HALO_GAS_FIELDS

        self._halo_search_factor = halo_search_factor 

        gas_fields = ['Coordinates'] + self.sim._point_find_fields + HALO_GAS_FIELDS     # point-finding fields for the voxel grid

        n_snaps = max(int(np.max(sl.sub_Snapshots)) for sl in sightlines) + 1
        if max_snaps is not None:
            n_snaps = min(n_snaps, max_snaps)

        for snap in range(n_snaps):

            # -- What still needs doing in this snapshot -- #
            need_halos = snap >= _Snapshots_Done(sightlines, ptfind=False, grid=False, halos=True)
            need_gas = halo_gas and (need_halos or _Halo_Gas_Needed(sightlines,snap))

            if not (need_halos or need_gas):
                continue

            print(f'\n------Snapshot {snap}------',flush=True)

            # -- Halos -- #
            if need_halos:
                self._snapshot_find_halos_in_sightlines(sightlines,snap,parallel)

            # -- Halo gas sums -- #
            if need_gas:
                data = self._load_fields(None,gas_fields,snap)
                self._snapshot_halo_gas(sightlines,snap,data)
                del data
                Cleanup_Memory()

            if save_path is not None:
                self.save_sightlines(sightlines,save_path)

        return sightlines

    def filter_sightlines(self,sightlines,redshift=None,dvec_thresh=None,
                          min_halo_effmass=None,max_halo_effmass=None,
                          min_halo_effip=None,max_halo_effip=None,
                          min_halo_purity=None,max_halo_purity=None,
                          min_num_halos=None,max_num_halos=None):
        """
        Mask of the sightlines that pass the cuts (see Sightline.filter for the halo cuts).

        # ---- Arguments ---- #

        - sightlines : list
        - redshift : float
            only halos (and cells) out to this redshift (default: each sightline's target_redshift).
        - dvec_thresh : float
            drop sightlines whose direction brings them back within this distance [ckpc] of a periodic copy of
            their own start within their length (they would see the same structure twice).
        - min/max_halo_effmass, min/max_halo_effip, min/max_halo_purity, min/max_num_halos :
            halo cuts, passed to Sightline.filter.
        """

        sightlines = np.asarray(sightlines)
        mask = np.ones(len(sightlines), dtype=bool)

        if dvec_thresh is not None:
            print('Calculating Direction Vector Filter')
            l_max = np.float32(self.sim.cosmo.comoving_distance(
                redshift if redshift is not None else sightlines[0].target_redshift
            ).value * 1000)

            # -- Periodic copies of the start point within l_max (lattice of box offsets, excluding the start itself) -- #
            n_max = int(np.ceil(l_max / self.sim.box_size)) + 2
            v = np.arange(-n_max, n_max + 1, dtype=np.float32) * self.sim.box_size
            ii, jj, kk = np.meshgrid(v, v, v, indexing="ij")
            grid = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1)
            grid_sq = np.sum(grid ** 2, axis=1)
            keep = np.any(grid != 0, axis=1) & (grid_sq <= l_max ** 2)

            # float64: pd2 = grid_sq - proj^2 is a small difference of two large numbers
            grid = grid[keep].astype(np.float64)
            grid_sq = grid_sq[keep].astype(np.float64)

            dvecs = np.array([sl.direction_vector for sl in sightlines], dtype=np.float64)
            lengths = np.array([sl.length for sl in sightlines], dtype=np.float64)

            eps_min = np.full(len(sightlines), np.inf, dtype=np.float64)

            # -- Closest approach of each ray to any copy within its length, in batches to limit memory -- #
            chunk = 512
            for start in range(0, len(sightlines), chunk):
                nh      = dvecs[start : start + chunk]
                l_chunk = lengths[start : start + chunk]

                proj = grid @ nh.T
                in_range = (proj > 1e-6) & (proj <= l_chunk[None, :])

                pd2 = grid_sq[:, None] - proj ** 2
                np.maximum(pd2, 0.0, out=pd2)
                pd2[~in_range] = np.inf

                eps_min[start : start + chunk] = np.sqrt(pd2.min(axis=0))

            mask &= eps_min >= dvec_thresh

        where = np.where(mask)[0]
        for i,sl in enumerate(_Smart_Tqdm(sightlines[mask],desc='Filtering sightlines')):
            mask[where[i]] = sl.filter(redshift=redshift,
                                       min_halo_effmass=min_halo_effmass,max_halo_effmass=max_halo_effmass,
                                       min_halo_effip=min_halo_effip,max_halo_effip=max_halo_effip,
                                       min_halo_purity=min_halo_purity,max_halo_purity=max_halo_purity,
                                       min_num_halos=min_num_halos,max_num_halos=max_num_halos)

        return mask
