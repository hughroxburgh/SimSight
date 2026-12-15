# SimSight

Ray tracing line-of-sight observables through cosmological hydrodynamical simulations.

SimSight shoots sightlines through simulation boxes, stitching snapshots together so each sightline reaches a chosen
redshift, and integrates an observable along them, such as the dispersion measure (DM) of a fast radio burst. Every
cell along a sightline is attributed to the halo it lies in, or to the intergalactic medium (IGM), so the observable
can be split into its halo and IGM parts.

- **Simulations:** IllustrisTNG (Voronoi cells) and SIMBA / SIMBA-C (SPH particles).
- **Observables:** dispersion measure (DM), rotation measure (RM), and the thermal and kinetic Sunyaev-Zel'dovich
  effects (tSZ, kSZ). DM is tested; the others are **not yet validated**.
- **Halos:** the halos each sightline passes within a few virial radii of, the cells inside each, and optionally the gas
  mass of every crossed halo.
- **Resumable:** progress is saved after every snapshot, and an interrupted run picks up where it stopped.

![Full-sky DM map](docs/images/fullsky.png)

## Installation

```bash
pip install "SimSight[tng] @ git+https://github.com/hughroxburgh/SimSight.git"
```

Use `[simba]` instead of `[tng]` for SIMBA.

## Quick start

```python
from simsight import SightlineSim

# -- TNG: the standard directory layout from the TNG website -- #
sim = SightlineSim('tng', '/path/to/TNG100-1/output')

# -- SIMBA: file name patterns ({snap} is the snapshot number), relative to data_path or absolute -- #
sim = SightlineSim('simba', '/path/to/simba/m100n1024',
                   snap_files='snap_m100n1024_{snap:03d}.hdf5',
                   halo_files='Groups/m100n1024_{snap:03d}.hdf5')

# -- 1000 sightlines out to z = 1, with the halos they cross -- #
sightlines = sim.run_simsight(n_sightlines=1000, redshift=1.0, observable='DM',
                              find_halos=True, halo_gas=True, reduce_sightlines=True,
                              save_path='sightlines/')
```

The redshift can instead be a distribution: any function of `n` returning `n` redshifts, e.g. a scipy
distribution's `.rvs`. Changing `n_sightlines` then draws more from the same distribution.

```python
from scipy import stats
sightlines = sim.run_simsight(n_sightlines=1000, redshift=stats.gamma(2, scale=0.3).rvs, save_path='sightlines/')
```

For a full-sky map, give the sightlines HEALPix directions from a single origin:

```python
sightlines = sim.run_simsight(n_sightlines=3072, redshift=0.5, method='fullsky', save_path='fullsky/')
sim.Vis.fullsky_image(sightlines)
```

An example run on TNG, with saved output and plots, can be found in the [`examples`](examples) folder. It is a
step-by-step walkthrough that runs on the [TNG JupyterHub](https://www.tng-project.org/data/lab/):
[`examples/tutorial_tng.ipynb`](examples/tutorial_tng.ipynb).

## Reading the results

```python
cosmo = sim.sim.cosmo
sl = sightlines[0]

sl.extract_compute(cosmo)                                      # total DM [pc cm^-3]
sl.extract_compute(cosmo, redshift=0.5)                        # DM out to z = 0.5
sl.extract_compute(cosmo, environment='IGM')                   # IGM part ('CGM' for the halo part)
sl.halo_info(with_compute=True)                                # halos crossed, each with its DM

sim.Vis.distribution(sightlines)                               # DM distribution over sightlines
sim.Vis.halo_partition(sightlines)                             # halo / IGM split per sightline
```

The free electron density along a single sightline, with the halos it crosses shaded (`sl.plot_compute()`):

![DM along one sightline](docs/images/plot_compute.png)

## Observables

Each observable is the density of a quantity along the ray, $Q$, integrated over the physical path length $dl$ (in pc)
with its own redshift weighting:

$$\mathcal{O} = C \sum_i Q_i\,(1+z_i)^{-p}\,dl_i$$

| `observable` | $Q$ | $p$ | units | needs |
|---|---|---|---|---|
| `'DM'` | $n_e$ | 1 | pc cm$^{-3}$ | |
| `'RM'` | $n_e B_\parallel$ | 2 | rad m$^{-2}$ | a magnetic field (MHD runs, e.g. TNG; not SIMBA) |
| `'tSZ'` | $n_e k_B T$ | 0 | Compton $y$ | |
| `'kSZ'` | $n_e v_\parallel$ | 0 | $\Delta T / T$ | |

$n_e$ counts the free electrons of non-star-forming gas (star-forming gas is sub-grid ISM). $B_\parallel$ and
$v_\parallel$ are the components along the ray, with $v_\parallel > 0$ moving away from the observer.

## Other simulations

SimSight is designed to be simple to connect to new simulations. If you would like to use it with another suite, open
an issue or get in touch.

## Citation

If you use SimSight, please cite Roxburgh et al. (in prep).

## License

MIT (see `LICENSE`).
