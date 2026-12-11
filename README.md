# SimSight

Ray tracing line-of-sight observables through cosmological hydrodynamical simulations.

SimSight shoots sightlines through simulation boxes, stitching snapshots together so each sightline reaches a chosen
redshift, and integrates an observable along them, such as the dispersion measure (DM) of a fast radio burst. Every
cell along a sightline is attributed to the halo it lies in, or to the intergalactic medium (IGM), so the observable
can be split into its halo and IGM parts.

- **Simulations:** IllustrisTNG (Voronoi cells) and SIMBA / SIMBA-C (SPH particles). New suites are added as a single
  adapter module (see below).
- **Observables:** DM is built in and tested. Others that are integrals of the local gas state, such as rotation
  measure (RM, needs a magnetic field, so MHD runs like TNG) and the thermal / kinetic Sunyaev-Zel'dovich effects,
  can be added as a few lines each (see below), but are **not validated**.
- **Halos:** the halos each sightline passes within a few R200c of, the cells inside each, and optionally the gas
  mass within R200c of every crossed halo.
- **Periodic boundaries** are handled for both particles and halos.
- **Resumable:** progress is saved after every snapshot, and an interrupted run picks up where it stopped.

## Installation

```bash
pip install "SimSight[tng] @ git+https://github.com/hughroxburgh/SimSight.git"
```

Use `[simba]` instead of `[tng]` for SIMBA, and add `fullsky` (e.g. `[tng,fullsky]`) for HEALPix sightline
directions and full-sky maps.

## Quick start

```python
from simsight import SightlineSim

# -- TNG: the standard directory layout from the TNG website -- #
ss = SightlineSim('tng', '/path/to/TNG100-1/output')

# -- SIMBA: file name patterns ({snap} is the snapshot number), relative to data_path or absolute -- #
ss = SightlineSim('simba', '/path/to/simba/m100n1024',
                  snap_files='snap_m100n1024_{snap:03d}.hdf5',
                  halo_files='Groups/m100n1024_{snap:03d}.hdf5')

# -- 1000 sightlines out to z = 1, with the halos they cross -- #
sightlines = ss.run_simsight(n_sightlines=1000, redshift=1.0, observable='DM',
                             find_halos=True, halo_gas=True, reduce_sightlines=True,
                             save_path='sightlines/')
```

The redshift can instead be a distribution: any function of `n` returning `n` redshifts, e.g. a scipy
distribution's `.rvs`. Changing `n_sightlines` then draws more from the same distribution.

```python
from scipy import stats
sightlines = ss.run_simsight(n_sightlines=1000, redshift=stats.gamma(2, scale=0.3).rvs, save_path='sightlines/')
```

Reading the results:

```python
sl = sightlines[0]
sl.extract_compute(ss.sim.cosmo)                               # total DM [pc cm^-3]
sl.extract_compute(ss.sim.cosmo, redshift=0.5)                 # DM out to z = 0.5
sl.extract_compute(ss.sim.cosmo, environment='IGM')            # IGM part ('CGM' for the halo part)
sl.halo_info(with_compute=True)                                # halos crossed, each with its DM
sl.plot_compute(mode='cumulative')                             # DM along the ray

ss.Vis.distribution(sightlines)                                # DM distribution over sightlines
ss.Vis.halo_partition(sightlines)                              # halo / IGM split per sightline
```

## How it works

For each snapshot a sightline passes through:

1. **Halos:** halos within a few R200c of each sub sightline are found from the halo catalogue.
2. **Point finding:** the particles / cells whose extent reaches the ray are found, with a voxel grid when many
   sightlines pass through the snapshot and a direct search when only a few do (`findtype='auto'`, calibrated on
   the first snapshot).
3. **Halo gas** (optional): the gas within R200c of every crossed halo is summed.
4. **Compute:** each particle's quantity per unit mass (e.g. free electrons per gram) is spread along the ray with
   the SPH kernel (SIMBA) or taken from the cell the ray is in (TNG), giving the observable's density along the ray
   (e.g. the free electron density), stored in physical units.
5. **Assign and reduce:** cells are attributed to halos or the IGM, and merged to coarser resolution away from halos.

Geometry is stored in comoving simulation units (ckpc); fields are stored physical (cgs).

## Adding an observable

An observable is an entry in `OBSERVABLES` in `simsight/_compute.py`:

```python
def Particle_DM(data):
    """
    Free electrons per gram of each particle. Star-forming gas is cut.
    """
    return data['ElectronAbundance'] * X_H / M_P * (data['StarFormationRate'] == 0)

OBSERVABLES = {'DM': {'particle_func': Particle_DM,                   # quantity per gram, per particle
                      'fields': ['ElectronAbundance','StarFormationRate'],
                      'C': 1, 'p': 1,                                  # observable = C * sum Q (1+z)^-p dl [pc]
                      'field_units': 'cm^-3',
                      'units': 'pc cm^-3'}}
```

The deposited field `Q` is the density of the particle quantity along the ray, and the observable is

$$\mathcal{O} = C \sum_i Q_i\,(1+z_i)^{-p}\,dl_i$$

with $dl$ the physical path length in pc. For example, RM has $Q = n_e B_\parallel$, $p = 2$ and $C = 0.812$
(rad m$^{-2}$ for $B$ in μG). The fields an observable needs must be loadable by each simulation's adapter.

## Adding a simulation

A simulation is a module in `simsight/sims/` defining a class with:

| attribute / method | |
|---|---|
| `name`, `cosmo`, `box_size` | name, astropy cosmology, box size [ckpc] |
| `snaps`, `redshifts` | available snapshot numbers and their redshifts, from low to high redshift |
| `_point_find_fields`, `_compute_fields` | fields (besides `Coordinates`) point finding / depositing need |
| `load_data(particle_type, fields, snap_num)` | gas fields in comoving simulation units (ckpc, 10^10 Msun) |
| `load_halos(snap_num)` | halo catalogue: list of dicts with `ID`, `Pos`, `Radius` (R200c), `TotalMass`, `GasMass` |
| `radius_mapping(data)` | each particle's / cell's extent [ckpc] |
| `process_data(points, data, q, length)` | deposit `q` along the ray: returns the field, cell lengths, nearest particles |

and is added to `load_sim` in `simsight/sims/__init__.py`.

## Citation

If you use SimSight, please cite Roxburgh et al. (in prep).

## License

MIT (see `LICENSE`).
