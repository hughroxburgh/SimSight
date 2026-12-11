import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from numba import njit
import os
import pickle
from copy import deepcopy

from scipy.spatial.distance import cdist

from astropy.cosmology import z_at_value
import astropy.units as u

from ._compute import Transform_Points, Field_To_Observable, OBSERVABLES
from ._utils import _Get_Colours


class Sightline():

    def __init__(self,target_redshift=None,length=None,origin=None,direction_vector=None,end_point=None,box_size=None,parent_sightline=True):
        """
        A sightline through the simulation, split into sub sightlines: one per box crossing, each in one snapshot.

        Geometry (origins, lengths, sub_Grid) is comoving, in simulation units (ckpc). The traced field (sub_Compute)
        is physical, in the observable's field units (e.g. cm^-3 for DM).

        # ---- Arguments ---- #

        - target_redshift : float
            redshift the sightline reaches (sets the length).
        - length : float
            comoving length [ckpc], instead of target_redshift.
        - origin : array
            3D origin of the sightline.
        - direction_vector : array
            3D direction of the sightline.
        - end_point : array
            instead of direction_vector: the direction is chosen to go from origin to end_point (at roughly length,
            through periodic copies of the box, if length is given).
        - box_size : float
            box size [ckpc], needed with end_point and length.
        - parent_sightline : bool
            False for the lightweight sub sightline objects made by get_subsightline.
        """

        # -- Validate inputs -- #
        self._validate_inputs(origin,target_redshift,length,end_point,direction_vector)

        self.origin = np.array(origin)
        self.length = length
        self.target_redshift = target_redshift

        self.sightline_idx = 0

        # -- Calculate direction vector and find resulting vector basis -- #
        self._process_direction_vector(direction_vector,end_point,box_size)
        self._find_vector_basis()

        if parent_sightline:
            # -- Preallocate variables -- #
            self.sub_Origins = None
            self.sub_Lengths = None
            self.sub_PointsIdx = None
            self.sub_BoxRedshifts = None
            self.sub_Snapshots = None
            self.sub_Compute = None             # observable's field along the ray (physical, e.g. n_e [cm^-3] for DM)
            self.sub_Grid = None                # cell lengths [ckpc]
            self.sub_Cells = None               # particle nearest each cell
            self.sub_Halos = None
            self.sub_CellConditions = None      # 0 = IGM, 1 = in a halo
            self.sub_HaloAssignment = None      # ID of the halo each cell is in (-1 = IGM)
            self.min_halo_mass = None           # M200c floor [Msun]: lighter halos count as IGM (assign_to_halos)

            self.observable = None              # name in OBSERVABLES of what sub_Compute holds (set by run_simsight)

            self.num_sub_sightlines = None      # number of sub sightlines

    def _validate_inputs(self,origin,target_redshift,length,end_point,direction_vector):
        """
        Validate inputs. 
        """

        if origin is None:
            e = print("Please specify origin!")
            raise ValueError(e)               

        if (target_redshift is not None) & (length is not None):
            e = print("Don't specify both redshift and length!")
            raise ValueError(e)     
        
        if (direction_vector is not None) & (end_point is not None): 
            e = print("Don't specify both direction vector and end point!")
            raise ValueError(e)

    def _process_direction_vector(self,direction_vector,end_point,box_size,num_boxes=100):
        """
        Used for calculating unit direction vector from input or choosing one if given an 'end_point' and desired 'length'
        """

        if direction_vector is not None:    # else, if given direction vector, normalise and use
            vector = np.array(direction_vector).astype(np.float32)
            self.direction_vector = vector / np.linalg.norm(vector)

        elif (end_point is not None) & (self.length is None):    # else, if given end_point with no desired length, choose most direct direction_vector
            vector = (np.array(end_point) - np.array(self.origin)).astype(np.float32)
            self.length = np.linalg.norm(vector).astype(np.float32)
            self.direction_vector = vector / self.length

        elif (end_point is not None):   # else, calculate direction vector that creates a ray with 'length' from origin to end_point. Checks closest loc out of 'num_boxes^3' attempts
            
            # generate same location in every box 
            xPoints = np.arange(end_point[0],end_point[0]+num_boxes*box_size,box_size)
            yPoints = np.arange(end_point[0],end_point[0]+num_boxes*box_size,box_size)
            zPoints = np.arange(end_point[0],end_point[0]+num_boxes*box_size,box_size)
            x,y,z = np.array(np.meshgrid(xPoints,yPoints,zPoints)).reshape(3,num_boxes**3)
            end_points = np.array(list(zip(x,y,z)))

            # calculate distance from origin and choose distance closest to 'length'
            d = cdist(np.array([self.origin]),end_points)
            true_end_point = end_points[np.argmin(abs(d-self.length))]  

            # set direction vector
            vector = true_end_point-self.origin
            self.length = np.linalg.norm(vector).astype(np.float32)
            self.direction_vector = (vector / self.length).astype(np.float32)


    def __str__(self):
        # Controls what shows up when you use print(obj)
        return f"Sightline(Origin={self.origin}\n\
          Target Redshift={self.target_redshift}\n\
          Direction={self.direction_vector}\n\
          Num SubSightlines={self.num_sub_sightlines})"
        
    def __repr__(self):
        # Controls what shows up when you just type obj in the interpreter
        return f"Sightline(Origin={self.origin}\n\
          Target Redshift={self.target_redshift}\n\
          Direction={self.direction_vector}\n\
          Num SubSightlines={self.num_sub_sightlines})"

    def sightline_distance(self,cosmo):
        """
        Adds a length based on input redshift for given sightline.
        """

        if self.target_redshift is not None:    # calculate comoving distance from redshift
            self.length = np.float32(cosmo.comoving_distance(self.target_redshift).value*1000)

        else:   # calculate redshift from comoving distance
            self.target_redshift = z_at_value(cosmo.comoving_distance, self.length*u.kpc)

    def _find_vector_basis(self):

        """
        Computes an orthonormal basis aligned with the direction vector.
        """
        v1 = np.asarray(self.direction_vector, dtype=np.float64)
        v1 /= np.linalg.norm(v1)

        # Choose a reference vector that is not colinear
        if abs(v1[2]) < 0.9:
            v2 = np.array([0.0, 0.0, 1.0])
        else:
            v2 = np.array([1.0, 0.0, 0.0])

        # Gram-Schmidt process to get orthogonal vectors
        v2 -= np.dot(v2, v1) * v1
        v2 /= np.linalg.norm(v2)

        v3 = np.cross(v1, v2)

        # Final basis and transformation matrix
        self.basis_vectors = np.stack((v1, v2, v3), axis=0).astype(np.float32)
        self.transformation_matrix = self.basis_vectors.T


    # ------------- Function for plotting ------------- #

    def gen_line(self,subsightline=None,n_samples=1000):
        """
        Generates a 3D line for the sightline.
        """

        if self.length is None:
            e = 'Sightline has no length!'
            raise AttributeError(e)
        
        if subsightline is None:
            origin = self.origin
            length = self.length
        else:
            origin = self.sub_Origins[subsightline]
            length = self.sub_Lengths[subsightline]

        line = np.linspace(origin,origin+self.direction_vector*length,n_samples).astype(np.float32)

        return line     



    # ------------- Partitioning full sightline into subsightlines ------------- #

    @staticmethod
    @njit(fastmath=True)
    def _find_exterior_rays(origin, length, direction_vector, box_size):
        """ 
        Finds origins and lengths PACMAN style for sightlines that would otherwise exit the box. 
        """

        max_lengths = np.empty(3, dtype=np.float64)

        # Compute distance to next boundary along each axis
        for i in range(3):
            if direction_vector[i] > 0:
                max_lengths[i] = (box_size - origin[i]) / direction_vector[i]
            elif direction_vector[i] < 0:
                max_lengths[i] = origin[i] / np.abs(direction_vector[i])
            else:
                # Ray parallel to this axis → infinite distance
                max_lengths[i] = 1e20

        # Find the first boundary hit
        clipped_length = np.min(max_lengths)
        if clipped_length > length:
            return None, None
        
        axis = np.argmin(max_lengths)  # axis of first intersection

        # Compute new origin after wrapping
        next_origin = origin + direction_vector * clipped_length


        # Wrap along the intersected axis
        if direction_vector[axis] > 0:
            next_origin[axis] = 0.0
        else:
            next_origin[axis] = box_size


        return next_origin, length-clipped_length
    
    @staticmethod
    def _check_final_overshoot(origins,lengths,min_length,direction_vector,box_size):  
        """
        Checks if there are any subsightline lengths that are too small (e.g. near corners of boxes).
        """      

        # Merge tiny lengths into the final segment
        final_lengths = []
        final_origins = []
        carry = 0.0
        for i,l in enumerate(lengths):
            if l >= min_length:
                final_lengths.append(l)
                final_origins.append(origins[i])
            else:
                carry += l
        final_lengths[-1] += carry  # add all tiny leftovers to the last segment

        # -- Generate ray and find where it is outside the box -- #
        final_ray = np.linspace(origins[-1],origins[-1]+direction_vector*final_lengths[-1],1000) 
        ray_out_box = final_ray[~((final_ray[:,0]<=box_size) & (final_ray[:,0]>=0) & 
                                (final_ray[:,1]<=box_size) & (final_ray[:,1]>=0) & 
                                (final_ray[:,2]<=box_size) & (final_ray[:,2]>=0))]

        # -- If outside, take where it is first outside box, calculate length remaining, and return new origin with box length subtracted -- #
        if len(ray_out_box) > 0:
            new_origin = ray_out_box[0]
            correct_index = np.argmax(abs(new_origin-box_size/2))
            if new_origin[correct_index] >box_size/2:
                new_origin[correct_index] = box_size
                outside_length = np.linalg.norm(ray_out_box[-1]-new_origin)
                new_origin[correct_index] = 0
            else:
                new_origin[correct_index] = 0
                outside_length = np.linalg.norm(ray_out_box[-1]-new_origin)
                new_origin[correct_index] = box_size

            if outside_length >= min_length:
                final_lengths.append(outside_length)
                final_origins.append(new_origin)


        return final_origins,final_lengths

    @staticmethod
    def _iterate_pacman_paths(origin,length,direction_vector,box_size,min_length=20):
        """
        Collects the origins and lengths of each sub sightline in this sightline.
        """

        current_origin = origin
        current_length = length

        origins = []
        lengths = []
        while current_origin is not None:
            origins.append(current_origin)
            lengths.append(current_length)
            current_origin,current_length = Sightline._find_exterior_rays(current_origin,current_length,direction_vector,box_size)        
        lengths.append(0)
        lengths = -1*np.diff(lengths)

        if len(lengths[lengths<min_length]) > 0:
            origins,lengths = Sightline._check_final_overshoot(origins,lengths,min_length,direction_vector,box_size)

        return origins,lengths

    def _discrete_snapshots(self,cosmo,redshifts,box_size,verbose):
        """
        Calculates origins and lengths of sightlines required to traverse different redshifts.
        """            

        # -- Finds the mid points of snapshot redshifts and distances -- #
        mid_redshifts = (redshifts[:-1]+redshifts[1:])/2   # z_i + z_i+1 / 2 
        mid_redshifts = mid_redshifts[:len(mid_redshifts[mid_redshifts<self.target_redshift])+1]

        mid_distances = cosmo.comoving_distance(mid_redshifts).value*1000

        snaps_required = len(mid_distances)

        # -- Generate list of distances traversed in each snapshots -- #
        if snaps_required > 1:
            discrete_distances = np.diff(mid_distances)
            discrete_distances = np.insert(discrete_distances,0,mid_distances[0])
            discrete_distances[-1] = self.length-mid_distances[-2]
        else:
            discrete_distances = [self.length]

        # -- Generate list of origin points for each snapshot used -- #
        discrete_origins = []
        for d in mid_distances[:-1]:
            discrete_origins.append(self.origin + self.direction_vector*d)
        discrete_origins = np.insert(discrete_origins,0,self.origin).reshape(snaps_required,3)

        # -- If any origins are outside the box, put them in the box -- #
        for i,origin in enumerate(discrete_origins):
            for j in range(3):
                if not (0 <= origin[j] <= box_size):
                    discrete_origins[i,j] -= box_size * (origin[j] // box_size)

        if verbose:
            print(f'Snapshots Needed: {snaps_required}',flush=True)

        return discrete_origins,discrete_distances,redshifts[:snaps_required]    
        
    def partition(self,sim,verbose=True):
        """
        Subdivides Sightline into the number of sightlines needed based on redshift traversal and pacman.
        """
        # -- Convert redshift to length or vice versa -- #
        self.sightline_distance(sim.cosmo)

        # -- Calculate origins and lengths for each snapshot -- #
        snapshot_origins,snapshot_distances,redshifts = self._discrete_snapshots(sim.cosmo,sim.redshifts,sim.box_size,verbose)

        # -- Allocate -- #
        self.sub_Origins = []
        self.sub_Lengths = []
        self.sub_BoxRedshifts = []
        self.sub_Snapshots = []

        # -- Partition each snapshot sightline -- #
        count = 0
        for i in range(len(snapshot_origins)):
            sub_origins,sub_lengths = self._iterate_pacman_paths(snapshot_origins[i],snapshot_distances[i],self.direction_vector,sim.box_size)
            for j in range(len(sub_origins)):

                self.sub_Origins.append(sub_origins[j])
                self.sub_Lengths.append(sub_lengths[j])
                self.sub_BoxRedshifts.append(redshifts[i])
                self.sub_Snapshots.append(i)

                count += 1

        self.num_sub_sightlines = count  

        self.sub_PointsIdx = [[] for i in range(self.num_sub_sightlines)]
        self.sub_Halos = [[] for i in range(self.num_sub_sightlines)]
        self.sub_Compute = [[] for i in range(self.num_sub_sightlines)]
        self.sub_Grid = [[] for i in range(self.num_sub_sightlines)]
        self.sub_Cells = [[] for i in range(self.num_sub_sightlines)]
        self.sub_HaloAssignment = [[] for i in range(self.num_sub_sightlines)]
        self.sub_CellConditions = [[] for i in range(self.num_sub_sightlines)]

        self.sub_Origins = np.array(self.sub_Origins).astype(np.float32)
        self.sub_Lengths = np.array(self.sub_Lengths).astype(np.float32)
        self.sub_BoxRedshifts = np.array(self.sub_BoxRedshifts)
        self.sub_Snapshots = np.array(self.sub_Snapshots).astype(int)

        return self



    # ------------- Altering/saving/extending/reducing sightline ------------- #


    @staticmethod
    def _halos_within(halos, n_r200=1, min_mass=None):
        """
        Halos of one sub-sightline within n_r200 * R200c of it ([None] if none; [] = not searched yet, kept).
        Halo finding keeps halos out to a few R200c (SightlineSim.halo_search_factor) so the boundary can be varied
        later; halos found before 'HaloDist' existed were all crossed (HaloDist = 0). n_r200=None returns them all.
        min_mass [Msun]: also drop halos with M200c (TotalMass) below it -- below the mass resolution they are not
        treated as halos, and their cells as IGM (see assign_to_halos).
        """
        if len(halos) == 0 or halos == [None] or (n_r200 is None and min_mass is None):
            return halos
        kept = [h for h in halos if h is not None
                and (n_r200 is None or h.get('HaloDist', 0) <= n_r200 * h['Radius'])
                and (min_mass is None or h['TotalMass'] >= min_mass)]
        return kept if len(kept) > 0 else [None]

    def observable_cells(self,idx):
        """
        The observable (e.g. DM) contributed by each cell of sub sightline idx: C * Q * (1+z)^-p * dl, from its field.
        """

        obs = OBSERVABLES[self.observable]
        return Field_To_Observable(np.asarray(self.sub_Compute[idx]),np.asarray(self.sub_Grid[idx]),self.sub_BoxRedshifts[idx],obs['C'],obs['p'])

    def get_subsightline(self,idx,with_values=False,n_r200=1):
        """
        Returns a Sightline object for the sub sightline at idx. with_values also copies its traced values and the
        halos within n_r200 * R200c.
        """

        subsightline = Sightline(length=self.sub_Lengths[idx],
                         direction_vector=self.direction_vector,
                         origin=self.sub_Origins[idx],
                         parent_sightline=False)

        if with_values:
            subsightline.sub_BoxRedshifts = self.sub_BoxRedshifts[idx]
            subsightline.sub_Grid = self.sub_Grid[idx]
            subsightline.sub_Compute = self.sub_Compute[idx]
            subsightline.sub_CellConditions = self.sub_CellConditions[idx]
            subsightline.sub_HaloAssignment = self.sub_HaloAssignment[idx]
            subsightline.sub_Halos = self._halos_within(self.sub_Halos[idx], n_r200, self.min_halo_mass)
            subsightline.observable = self.observable

        return subsightline

    def save(self,save_path,return_file=False):
        """
        Save sightline out to where it is so far.
        """

        # -- Make save path if needed -- #
        if not os.path.exists(save_path):
            os.makedirs(save_path, exist_ok=True)

        # -- Generate save file name -- #
        snapshot_reached = self.sub_Snapshots[self.subsightline_reached()-1]
        save_name = f'sightline_z{self.target_redshift:.3f}_snap{snapshot_reached}_{self.sightline_idx}'

        # -- Save to pkl file -- #
        with open(f'{save_path}/{save_name}.pkl','wb') as f:
            pickle.dump(self,f)

        if return_file:
            return f'{save_path}/{save_name}.pkl'

    def extend(self,sim,redshift):
        """
        Extends the number of subsightlines if self.target_redshift is changed, whilst retaining current information.
        """

        if redshift > self.target_redshift:
            sl_copy = deepcopy(self)
            sl_copy.target_redshift = redshift
            sl_copy.partition(sim,verbose=False)

            n = self.subsightline_reached() - 1

            if n > 0:
                for i in range(n):
                    sl_copy.sub_PointsIdx[i]      = self.sub_PointsIdx[i]
                    sl_copy.sub_Grid[i]           = self.sub_Grid[i]
                    sl_copy.sub_Cells[i]          = self.sub_Cells[i]
                    sl_copy.sub_Compute[i]        = self.sub_Compute[i]
                    sl_copy.sub_Halos[i]          = self.sub_Halos[i]
                    sl_copy.sub_HaloAssignment[i] = self.sub_HaloAssignment[i]
                    sl_copy.sub_CellConditions[i] = self.sub_CellConditions[i]

            # Copy data back into self (mutate in place)
            self.num_sub_sightlines = sl_copy.num_sub_sightlines

            self.sub_PointsIdx          = sl_copy.sub_PointsIdx
            self.sub_Grid               = sl_copy.sub_Grid
            self.sub_Cells              = sl_copy.sub_Cells
            self.sub_Compute            = sl_copy.sub_Compute
            self.sub_Halos              = sl_copy.sub_Halos
            self.sub_HaloAssignment     = sl_copy.sub_HaloAssignment
            self.sub_CellConditions     = sl_copy.sub_CellConditions

            self.sub_Lengths = sl_copy.sub_Lengths
            self.sub_BoxRedshifts = sl_copy.sub_BoxRedshifts
            self.sub_Origins = sl_copy.sub_Origins
            self.sub_Snapshots = sl_copy.sub_Snapshots
            self.target_redshift = sl_copy.target_redshift
            self.length = sl_copy.length

    def _save_pointsidx(self,save_path):

        # -- Make save path if needed -- #
        if not os.path.exists(save_path):
            os.makedirs(save_path, exist_ok=True)

        save_name = f'sightline_{self.sightline_idx}_PointsIdx.npy'

        # Load existing or initialise
        if os.path.exists(f'{save_path}/{save_name}'):
            saved = np.load(f'{save_path}/{save_name}', allow_pickle=True).tolist()
            if len(saved) < self.num_sub_sightlines:
                saved += [[] for _ in range(self.num_sub_sightlines - len(saved))]
        else:
            saved = [[] for _ in range(self.num_sub_sightlines)]

        # Update saved with any newly filled indices
        for i, pidx in enumerate(self.sub_PointsIdx):
            if len(pidx) > 0 and pidx[0] != 'Removed':
                saved[i] = pidx

        np.save(f'{save_path}/{save_name}', np.array(saved, dtype=object), allow_pickle=True)

    def reset_compute(self):
        """
        Clear the traced fields (grid, compute, halo assignment) but keep the partition, the found particles
        (sub_PointsIdx) and halos, so run_simsight recomputes the ray without redoing point finding.
        PointsIdx removed by reduce() must be restored first (load_sightlines(..., with_pidx=True)).
        """
        if any(len(p) > 0 and p[0] == 'Removed' for p in self.sub_PointsIdx):
            raise ValueError("sub_PointsIdx were removed by reduce(); load with load_sightlines(..., with_pidx=True)")

        n = self.num_sub_sightlines
        self.sub_Compute = [[] for _ in range(n)]
        self.sub_Grid = [[] for _ in range(n)]
        self.sub_Cells = [[] for _ in range(n)]
        self.sub_CellConditions = [[] for _ in range(n)]
        self.sub_HaloAssignment = [[] for _ in range(n)]
        return self

    def reduce(self, grid_resolution, save_points_path=None, halo_zones=((2, 0), (5, 50))):
        """
        Reduce the resolution away from halos and remove PointsIdx. Only do after halo assignment is complete.

        Each cell is merged by its distance to the nearest kept halo (sub_Halos, out to SightlineSim.halo_search_factor
        R200c) in units of that halo's R200c: within halo_zones[k][0] R200c, cells are merged up to halo_zones[k][1]
        ckpc (0 = native); beyond the last zone, up to grid_resolution ckpc. So by default: native (10 ckpc) within
        2 R200c, 50 ckpc out to 5 R200c, grid_resolution beyond, and the halo boundary can later be moved anywhere
        inside 2 R200c (or, at 50 ckpc, inside 5 R200c) without recomputing. Cells assigned to a halo are never merged.
        Merged cells take the length-weighted mean of the field (each sub sightline is at one redshift, so the
        observable is conserved).

        # ---- Arguments ---- #

        - grid_resolution : float
            cell length [ckpc] far from halos.
        - save_points_path : str
            if given, save the PointsIdx here before removing them (see load_sightlines(..., with_pidx=True)).
        - halo_zones : tuple
            (edge [R200c], cell length [ckpc]) pairs, as above.
        """

        if save_points_path is not None:
            self._save_pointsidx(save_points_path)

        field_names = ['sub_Grid', 'sub_Compute', 'sub_HaloAssignment', 'sub_CellConditions', 'sub_Cells']

        n_subsightlines = self.subsightline_reached(grid=True, halos=True)

        for i in range(n_subsightlines):

            grid_src = self.sub_Grid[i]
            n_cells = len(grid_src)
            if n_cells == 0:
                continue

            self.sub_PointsIdx[i] = ['Removed']

            native = np.nanmedian(grid_src)
            if np.nanmax(grid_src) > 1.01 * native:       # already reduced (unreduced cells are all <= native)
                continue

            # -- Merge factor per cell, from the distance to the nearest halo -- #
            factor = np.full(n_cells, max(int(grid_resolution // native), 1))

            halos = [h for h in self.sub_Halos[i] if h is not None]
            if len(halos) > 0:
                subSL = self.get_subsightline(i)
                z_edges = np.concatenate(([0.0], np.cumsum(grid_src)))
                z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])

                pos = Transform_Points(subSL, np.array([h['Pos'] for h in halos]))
                radii = np.maximum(np.array([h['Radius'] for h in halos], dtype=float), 1e-10)
                dist2 = ((pos[:, 0]**2 + pos[:, 1]**2)[:, None] + (pos[:, 2][:, None] - z_mid[None, :])**2) / radii[:, None]**2
                r_scaled = np.sqrt(dist2.min(axis=0))           # distance to the nearest halo [R200c]

                for edge, target in sorted(halo_zones, reverse=True):     # inner zones overwrite outer ones
                    factor[r_scaled < edge] = max(int(target // native), 1)

            factor[self.sub_CellConditions[i] != 0] = 1

            if np.all(factor == 1):
                continue

            # -- Runs of equal factor: native runs copied, the others merged factor cells at a time -- #
            new = {name: [] for name in field_names}
            change = np.flatnonzero(np.diff(factor)) + 1
            for start, stop in zip(np.concatenate(([0], change)), np.concatenate((change, [n_cells]))):

                f = factor[start]
                if f == 1:
                    for name in field_names:
                        new[name].append(np.asarray(getattr(self, name)[i][start:stop]))
                    continue

                idx = np.arange(0, stop - start, f)
                dl = grid_src[start:stop]
                grid = np.add.reduceat(dl, idx)
                compute = np.add.reduceat(np.asarray(self.sub_Compute[i][start:stop]) * dl, idx) / grid     # length-weighted mean

                new['sub_Grid'].append(grid)
                new['sub_Compute'].append(compute)
                new['sub_HaloAssignment'].append(np.full(len(grid), -1))
                new['sub_CellConditions'].append(np.zeros(len(grid), dtype='int8'))
                new['sub_Cells'].append(np.full(len(grid), -1))

            for name in field_names:
                getattr(self, name)[i] = np.concatenate(new[name])

    # ------------- Sightline information readout / plotting ------------- #

    def readout_subsightlines(self,number=None):
        """
        Prints out sub sightline information.
        """

        if self.num_sub_sightlines is not None:
            number = min(v for v in [self.num_sub_sightlines, number] if v is not None)

            for i in range(number):

                points_idx = self.sub_PointsIdx[i]
                if len(points_idx) > 4:
                    display_points = list(points_idx[:4]) + ["..."]
                else:
                    display_points = list(points_idx)

                if len(self.sub_Halos[i]) > 4:
                    display_radii = [h['Radius'] for h in self.sub_Halos[i][:4]] + ["..."]
                else:
                    display_radii = [h['Radius'] if h is not None else None for h in self.sub_Halos[i]]

                msg = f"Sub sightline #{i}: Origin = {self.sub_Origins[i]}\n\
                  Length = {self.sub_Lengths[i]}\n\
                  Box Redshift = {self.sub_BoxRedshifts[i]}\n\
                  Snapshot = {self.sub_Snapshots[i]}\n\
                  PointsIdx = {display_points} (length = {len(points_idx)})\n\
                  Halos: Radii:{display_radii} (length = {sum(1 for h in self.sub_Halos[i] if h is not None)})"

                if len(self.sub_Compute[i]) > 0:
                    msg += f"\n\
                  Grid = {list(self.sub_Grid[i][:4]) + ['...']}\n\
                  Cells = {list(self.sub_Cells[i][:4]) + ['...']}\n\
                  Compute = {list(self.sub_Compute[i][:4]) + ['...']})"
                    
                if self.sub_HaloAssignment is not None:
                    msg += f"\n\
                  HaloAssignment = {list(self.sub_HaloAssignment[i][:4]) + ['...']}\n\
                  CellConditions = {list(self.sub_CellConditions[i][:4]) + ['...']})"
                  

                print(msg)
                print('\n')

        else:
            raise ValueError('No sub sightlines! Run .partition()!')
        
    def plot_subsightline(self,idx,points=None,halos=True,compute=True,dark_mode=False):
        """
        Plot the halos / coordinates in the transformed basis of a given sub sightline. Also plots the "compute".
        """

        if (points is None) & (halos is None):
            e = "Provide either points or halos! What's the point otherwise??"
            raise ValueError(e)
        
        else:

            zlims = [0,self.sub_Lengths[idx]]

            with plt.style.context('dark_background' if dark_mode else 'default'):
                fig, ax = plt.subplots(ncols=3,figsize=(12,8))
                if compute:
                    if len(self.sub_Compute[idx]) > 0:
                        plt.close()
                        fig, ax = plt.subplots(ncols=4,figsize=(12,8))

                        positions = np.concatenate([[0], np.cumsum(self.sub_Grid[idx])])
                        y = np.repeat(positions, 2)[1:-1]   # duplicate edges, drop first and last to match density
                        x = np.repeat(self.sub_Compute[idx], 2) 
                        ax[3].plot(x,y)
                        ax[3].set_ylim(zlims[0],zlims[1])
                        ax[3].set_xlabel(f"{self.observable} field [{OBSERVABLES[self.observable]['field_units']}]")
                        ax[3].set_ylabel('z [ckpc]')

                subSL = self.get_subsightline(idx)

                ax[0].axvline(0,alpha=0.5,c='k')
                ax[0].axhline(0,alpha=0.5,c='k')
                ax[0].set_aspect('equal')
                ax[0].set_xlabel('x [ckpc]')
                ax[0].set_ylabel('y [ckpc]')

                ax[1].axvline(0,alpha=0.5,c='k')
                ax[1].set_aspect('equal')
                ax[1].set_xlabel('x [ckpc]')
                ax[1].set_ylabel('z [ckpc]')
                ax[1].set_ylim(zlims[0],zlims[1])

                ax[2].axvline(0,alpha=0.5,c='k')
                ax[2].set_aspect('equal')
                ax[2].set_xlabel('y [ckpc]')
                ax[2].set_ylabel('z [ckpc]')
                ax[2].set_ylim(zlims[0],zlims[1])
            
                if points is not None:
                    in_points = points[self.sub_PointsIdx[idx]]
                    transformed_points = Transform_Points(subSL,in_points)
                    ax[0].scatter(transformed_points[:,0],transformed_points[:,1],s=1)
                    ax[1].scatter(transformed_points[:,0],transformed_points[:,2],s=1)
                    ax[2].scatter(transformed_points[:,1],transformed_points[:,2],s=1)

                if halos:

                    plot_halos = self._halos_within(self.sub_Halos[idx])
                    if any(h is not None for h in plot_halos):

                        coms = np.array([h['Pos'] for h in plot_halos])
                        coms = Transform_Points(subSL,coms)

                        max_r = max(max(h['Radius'] for h in plot_halos),500)
                        max_xy = np.max(np.abs(coms[:, :2])) + max_r
                    
                        for i in range(len(plot_halos)):
                            x,y,z = coms[i]

                            patch = Circle((x,y),radius=plot_halos[i]['Radius'],facecolor='none',edgecolor='r',alpha=0.5)
                            ax[0].add_patch(patch)

                            patch = Circle((x,z),radius=plot_halos[i]['Radius'],facecolor='none',edgecolor='r',alpha=0.5)
                            ax[1].add_patch(patch)

                            patch = Circle((y,z),radius=plot_halos[i]['Radius'],facecolor='none',edgecolor='r',alpha=0.5)
                            ax[2].add_patch(patch)
                        
                        ax[0].set_xlim(-max_xy, max_xy)
                        ax[0].set_ylim(-max_xy, max_xy)
                        ax[1].set_xlim(-max_xy, max_xy)
                        ax[2].set_xlim(-max_xy, max_xy)
            
                plt.show()

                    
    def plot_compute(self,idx=None,mode='field',return_data=False,logspace=True,dark_mode=False,
                     xlims=None,redshift=None,cosmo=None,halos=True):
        """
        Combines all computed sub sightlines into one profile along the ray, coloured by sub sightline.

        # ---- Arguments ---- #

        - idx : int
            only this sub sightline (default: all computed).
        - mode : str
            'field' -- the observable's field per cell (e.g. n_e for DM).
            'cumulative' -- the observable accumulated along the ray (e.g. DM).
        - return_data : bool
            also return the plotted x, y.
        - logspace : bool
            log y axis.
        - xlims : tuple
            x limits [ckpc].
        - redshift, cosmo : float, astropy cosmology
            only show cells starting before the comoving distance to redshift.
        - halos : bool
            shade the cells assigned to each halo (needs assign_to_halos), labelled "<ID>_<subsightline>".
        """

        if mode not in ('field', 'cumulative'):
            raise ValueError("mode must be 'field' or 'cumulative'!")

        obs = OBSERVABLES[self.observable]

        # -- Comoving distance cut (from the start of the plotted section) -- #
        if redshift is not None:
            if cosmo is None:
                raise ValueError('cosmo is needed to convert redshift to comoving distance!')
            offset = np.nansum(np.concatenate(self.sub_Grid[:idx])) if idx else 0.
            cut = cosmo.comoving_distance(redshift).to(u.kpc).value - offset
        else:
            cut = np.inf

        subs = [idx] if idx is not None else list(range(self.subsightline_reached()))

        # -- Colours spread over the sub sightlines that are actually shown (those starting before the cut) -- #
        starts = np.concatenate(([0.], np.cumsum([np.nansum(self.sub_Grid[sub]) for sub in subs])))[:-1]
        subs = [sub for sub, start in zip(subs, starts) if start < cut]
        cmap = _Get_Colours(len(subs),dark_mode)

        with plt.style.context('dark_background' if dark_mode else 'default'):
            plt.figure(figsize=(8,4))
            plt.xlabel("Distance along ray [ckpc]")

            if mode == 'cumulative':
                plt.ylabel(f"Cumulative {self.observable} [{obs['units']}]")
            else:
                plt.ylabel(f"{self.observable} field [{obs['field_units']}]")

            if logspace:
                plt.yscale('log')

            xs = []
            ys = []
            cumulated_length = 0
            cumulated_value = 0
            for i, sub in enumerate(subs):
                if cumulated_length >= cut:
                    break

                lengths = np.asarray(self.sub_Grid[sub])
                keep = (np.cumsum(lengths) - lengths + cumulated_length) < cut
                x = np.cumsum(lengths)[keep] + cumulated_length
                if mode == 'cumulative':
                    y = np.cumsum(self.observable_cells(sub))[keep] + cumulated_value
                else:
                    y = np.asarray(self.sub_Compute[sub])[keep]

                plt.step(x, y, color=cmap[i], where='pre')

                if halos and self.sub_HaloAssignment is not None and len(self.sub_HaloAssignment[sub]) == len(lengths):
                    assignment = np.asarray(self.sub_HaloAssignment[sub])[keep]
                    starts = x - lengths[keep]
                    ids = {int(h['ID']) for h in self.sub_Halos[sub] if h is not None}
                    for hid in np.unique(assignment):
                        if hid not in ids:          # -1 = IGM (overlapping halos' cells hold summed IDs, skipped)
                            continue
                        cells = assignment == hid
                        lo, hi = starts[cells].min(), x[cells].max()
                        plt.axvspan(lo, hi, color=cmap[i], alpha=0.4 if dark_mode else 0.2, lw=0)
                        plt.annotate(f'{hid}_{sub}', xy=(0.5 * (lo + hi), 1.0), xycoords=plt.gca().get_xaxis_transform(),
                                     xytext=(0, 3), textcoords='offset points',          # starts just above the axis
                                     rotation=90, ha='center', va='bottom', fontsize=7)

                cumulated_length += np.nansum(lengths)
                xs.extend(x)
                ys.extend(y)
                if mode == 'cumulative' and len(y) > 0:
                    cumulated_value = y[-1]

                if len(x) > 0:
                    plt.axvline(x[-1],alpha=0.3,c=cmap[i],linestyle=':')

            if xlims is None:
                plt.xlim(0,min(cumulated_length,cut))
            else:
                plt.xlim(xlims[0],xlims[1])

            plt.show()

            if return_data:
                return np.array(xs),np.array(ys)



    # ------------- Computation / environment partitioning ------------- #

    def assign_to_halos(self,method='sphere',particle_ids=None,snapshot=None,sim=None,min_mass=None):
        """
        Assign grid cells to halos. Either through spherical r200c check, or through halo membership.
        min_mass [Msun]: halos with M200c below it are ignored (e.g. below the simulation's mass resolution), so their
        cells stay IGM (CellConditions 0); remembered as self.min_halo_mass, which halo_info and the model then use.
        """

        self.min_halo_mass = min_mass

        num_sub_sightlines = self.subsightline_reached(halos=True)

        for i in range(num_sub_sightlines):

            self.sub_HaloAssignment[i] = np.full(self.sub_Grid[i].shape[0],-1)
            self.sub_CellConditions[i] = np.full(self.sub_Grid[i].shape[0],0).astype('int8')

            if self.sub_Halos[i] == [None]:
                continue
            

            if method == 'sphere':

                subSL = self.get_subsightline(i)
                
                z_edges = np.concatenate(([0.0], np.cumsum(self.sub_Grid[i]))) # z-midpoints of each segment
                z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])  

                # Extract halo data (halos above the mass floor only)
                halos_i = [h for h in self.sub_Halos[i] if h is not None and (min_mass is None or h['TotalMass'] >= min_mass)]
                if len(halos_i) == 0:
                    continue
                halo_positions = np.array([Transform_Points(subSL,halo['Pos']) for halo in halos_i])
                radii = np.array([halo['Radius'] for halo in halos_i])
                ids = np.array([halo['ID'] for halo in halos_i])

                # Distance from (0,0,z_mid) to halo COM
                dx2 = halo_positions[:, 0][:, None]**2
                dy2 = halo_positions[:, 1][:, None]**2
                dz2 = (halo_positions[:, 2][:, None] - z_mid[None, :])**2
                dist2 = dx2 + dy2 + dz2

                # Find grid points inside halos
                inside = dist2 <= radii[:, None]**2     # (Nhalo, Nseg)

                for j in range(inside.shape[0]):
                    self.sub_HaloAssignment[i] += inside[j,:].astype(int) * (ids[j]+1)

                self.sub_CellConditions[i][np.where(self.sub_HaloAssignment[i]>-1)[0]] = 1

            elif method == 'particles':

                if self.sub_Snapshots[i] != snapshot:
                    continue
                
                cell_ids = particle_ids[self.sub_Cells[i]]

                for halo in self._halos_within(self.sub_Halos[i], min_mass=min_mass):
                    if halo is None:
                        continue

                    halo_info = sim.load_halo(sim.snaps[snapshot],halo['ID'])  # Load in info for this halo
                    
                    inside_array = np.isin(cell_ids, halo_info['ParticleIDs'])
                    self.sub_HaloAssignment[i][inside_array] = halo['ID']
                    self.sub_CellConditions[i][inside_array] = 1

    def subsightline_reached(self,ptfind=True,grid=True,halos=False,assigned=False):
        """
        Number of leading sub sightlines that have completed every requested stage.
        """

        checks = []
        if ptfind:
            checks.append(next((i for i, h in enumerate(self.sub_PointsIdx)  if len(h) == 0), self.num_sub_sightlines))
        if grid:
            checks.append(next((i for i, h in enumerate(self.sub_Grid)  if len(h) == 0), self.num_sub_sightlines))
        if halos:
            checks.append(next((i for i, h in enumerate(self.sub_Halos) if h == []), self.num_sub_sightlines))
        if assigned:
            checks.append(next((i for i, h in enumerate(self.sub_CellConditions) if len(h) == 0), self.num_sub_sightlines))

        return min(checks)

    def redshift_reached(self,cosmo,environment='Total'):
        """
        Maximum redshift reached in computation (for 'IGM' / 'CGM', also with halos found).
        """

        halos = environment.lower() != 'total'

        num_sub_sightlines = self.subsightline_reached(grid=True,halos=halos)
        valid = [sl for sl in self.sub_Grid[:num_sub_sightlines] if len(sl) > 0]
        full_grid = np.nansum(np.concatenate(valid)) if valid else 0.0

        return z_at_value(cosmo.comoving_distance, full_grid*u.kpc).value if full_grid > 0. else 0.

    def extract_compute(self, cosmo, redshift=None, environment='Total'):
        """
        The observable (e.g. DM) accumulated along the sightline out to redshift, from all cells ('Total'), the IGM
        cells or the cells in halos ('CGM').

        # ---- Arguments ---- #

        - cosmo : astropy cosmology
            to convert redshift to comoving distance.
        - redshift : float or array
            redshift(s) to accumulate out to: the cells ending before that distance (default: every computed cell).
        - environment : str
            'Total', 'IGM' or 'CGM' (the last two need assign_to_halos).
        """

        if (environment.lower() != 'total') & (self.sub_CellConditions is None):
            e = 'Cell partitioning to igm / cgm not complete yet! Call "self.assign_to_halos()"'
            raise ValueError(e)

        condition_map = {'total': [0, 1], 'igm': [0], 'cgm': [1]}
        good_conditions = condition_map[environment.lower()]

        halos = environment.lower() != 'total'
        num_sub_sightlines = self.subsightline_reached(grid=True,halos=halos)

        full_grid = np.cumsum(np.concatenate(self.sub_Grid[:num_sub_sightlines]))
        full_values = np.concatenate([self.observable_cells(i) for i in range(num_sub_sightlines)])
        if environment.lower() != 'total':
            cell_conditions = np.concatenate(self.sub_CellConditions[:num_sub_sightlines])
        else:
            cell_conditions = np.zeros(len(full_values))

        good = np.isin(cell_conditions,good_conditions)

        # -- Everything computed so far -- #
        if redshift is None:
            return np.nansum(full_values[good])

        z = np.atleast_1d(redshift)
        lengths = cosmo.comoving_distance(z).value * 1000.0

        # -- Cells that end before each distance -- #
        values = []
        for L in lengths:
            i = np.searchsorted(full_grid, L, side='right')
            values.append(np.nansum(full_values[:i][good[:i]]))

        return values[0] if np.isscalar(redshift) else np.array(values)


    def halo_info(self, with_compute=False, redshift=None, n_r200=1, min_mass='auto'):
        """
        Halos traversed, keyed '<ID>_<subsightline>': those within n_r200 * R200c of the sightline.

        # ---- Arguments ---- #

        - with_compute : bool
            also give each halo 'Compute': the observable (e.g. DM) from the cells assigned to it.
        - redshift : float
            only halos at lower redshift.
        - n_r200 : float
            only halos within n_r200 * R200c of the sightline (None = all kept).
        - min_mass : float or 'auto'
            only halos with M200c >= it [Msun]; 'auto' = the floor the cells were assigned with (self.min_halo_mass,
            set by assign_to_halos), so halo_info and the IGM / CGM split agree; None = no floor.
        """
        if isinstance(min_mass, str):
            min_mass = self.min_halo_mass

        num_sub_sightlines = self.subsightline_reached(grid=False, halos=True, assigned=with_compute)

        halos_traversed = {}
        for i in range(num_sub_sightlines):
            halos_i = self._halos_within(self.sub_Halos[i], n_r200, min_mass)
            if halos_i == [None]:
                continue

            values = self.observable_cells(i) if with_compute else None

            for halo in halos_i:
                if redshift is not None and 'Redshift' in halo and halo['Redshift'] >= redshift:
                    continue

                key = f"{halo['ID']}_{i}"
                halos_traversed[key] = deepcopy(halo)
                halos_traversed[key]['Subsightline'] = i
                if with_compute:
                    halos_traversed[key]['Compute'] = np.nansum(values[self.sub_HaloAssignment[i] == halo['ID']])

        return halos_traversed


    def filter(self, cosmo, redshift=None,
               min_halo_effmass=None, max_halo_effmass=None,
               min_halo_effip=None, max_halo_effip=None,
               min_halo_purity=None, max_halo_purity=None,
               min_num_halos=None, max_num_halos=None,
               return_effs=False):
        """
        Whether the sightline passes cuts on the halos it crosses (out to redshift). The effective halo mass, impact
        parameter and purity weight each halo by its share of the observable from halo cells ('Compute' in halo_info).

        # ---- Arguments ---- #

        - cosmo : astropy cosmology
        - redshift : float
            only halos (and cells) out to this redshift (default: target_redshift).
        - min/max_halo_effmass : float
            cut on the effective halo mass [Msun] (observable-weighted mean of log10 M200c).
        - min/max_halo_effip : float
            cut on the effective impact parameter [R200c].
        - min/max_halo_purity : float
            cut on 1 / (1 + spread of log10 M200c about the effective mass).
        - min/max_num_halos : int
            cut on the number of halos crossed.
        - return_effs : bool
            return (log10 effective mass, effective impact parameter, purity) instead of True.
        """

        if redshift is None:
            redshift = self.target_redshift

        halos = self.halo_info(with_compute=True,redshift=redshift)

        if min_num_halos is not None and len(halos) < min_num_halos:
            return False
        if max_num_halos is not None and len(halos) > max_num_halos:
            return False

        eff_needed = (min_halo_effmass is not None) or (max_halo_effmass is not None) or \
            (min_halo_effip is not None) or (max_halo_effip is not None) or \
            (min_halo_purity is not None) or (max_halo_purity is not None) or return_effs

        if not eff_needed or len(halos) == 0:
            return True

        total_halo = self.extract_compute(cosmo, redshift=redshift, environment='CGM')

        weights = []
        masses = []
        impact_ratios = []
        for halo in halos.values():
            if halo['ImpactParam'] is None:
                return False
            weights.append(halo['Compute'] / total_halo)
            masses.append(halo['TotalMass'])
            impact_ratios.append(halo['ImpactParam'] / halo['Radius'])

        weights = np.array(weights)
        log_masses = np.log10(np.array(masses))
        impact_ratios = np.array(impact_ratios)
        weights_sum = np.nansum(weights)

        log_m_eff = np.nansum(weights * log_masses) / weights_sum
        m_eff = 10 ** log_m_eff
        spread = np.sqrt(np.nansum(weights * (log_masses - log_m_eff) ** 2) / weights_sum)
        purity = 1 / (1 + spread)
        ip_eff = np.nansum(weights * impact_ratios) / weights_sum

        if min_halo_effmass is not None and m_eff < min_halo_effmass:
            return False
        if max_halo_effmass is not None and m_eff > max_halo_effmass:
            return False
        if min_halo_effip is not None and ip_eff < min_halo_effip:
            return False
        if max_halo_effip is not None and ip_eff > max_halo_effip:
            return False
        if min_halo_purity is not None and purity < min_halo_purity:
            return False
        if max_halo_purity is not None and purity > max_halo_purity:
            return False

        return (log_m_eff,ip_eff,purity) if return_effs else True
