import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from contextlib import contextmanager

from tqdm import tqdm
import imageio
import io
from ._utils import _Get_Colours


class VisualSim():

    def __init__(self,parent,dark_mode=False):
        """
        Plotting for a SightlineSim: sightlines in 3D, and the observable's distributions, statistics and halo / IGM
        split over many sightlines. The observable's name and units come from the sightlines (sightline.observable).

        # ---- Arguments ---- #

        - parent : SightlineSim
            the SightlineSim this belongs to (for the sim and filter_sightlines).
        - dark_mode : bool
            plot on a dark background.
        """

        self.parent = parent
        self.sim = self.parent.sim

        self.fig = None
        self.ax = None

        self.dark_mode = dark_mode

    @contextmanager
    def _style(self):
        style = 'dark_background' if self.dark_mode else 'default'
        with plt.style.context(style):
            plt.rcParams.update({
                'font.family': 'serif',
                'font.size': 14,
                'axes.labelsize': 14,
                'axes.titlesize': 15,
                'xtick.labelsize': 10,
                'ytick.labelsize': 10,
                'legend.fontsize': 12,
            })
            yield

    def _label(self, sightlines):
        """
        Name and units of the observable the sightlines hold, e.g. ('DM', 'pc cm^-3').
        """

        from ._compute import OBSERVABLES

        name = sightlines[0].observable
        return name, OBSERVABLES[name]['units']

    def _redshifts(self, sightlines, redshift, environment):
        """
        The requested redshifts that the sightlines reach, plus the furthest reached if any are beyond it.
        """

        max_redshift = sightlines[0].redshift_reached(self.sim.cosmo, environment=environment)
        redshift_input = np.atleast_1d(redshift if redshift is not None else max_redshift)
        redshifts = [z for z in redshift_input if z <= max_redshift]
        if max(redshift_input) > max_redshift:
            redshifts.append(max_redshift)

        return redshifts

    def _save_or_show(self, fig, frames, gif_path):
        """
        Keep the figure as a gif frame (if gif_path), otherwise show it.
        """

        if gif_path is not None:
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=100)
            buf.seek(0)
            frames.append(imageio.imread(buf))
            buf.close()
            plt.close(fig)
        else:
            plt.show()

    def _resolve_filter(self, sightlines, filt=None, sweep_param=None, sweep_values=None, cmap='viridis'):
        """
        Groups of sightlines to plot: all, those passing filt (kwargs of filter_sightlines), or one group per value
        of sweep_param (with its colour).
        """
        sightlines = np.asarray(sightlines)
        base_kwargs = dict(filt) if filt is not None else {}

        if sweep_param is None:
            if filt is None:
                return [(None, sightlines, None)]
            mask = self.parent.filter_sightlines(sightlines, **base_kwargs)
            return [(None, sightlines[mask], None)]

        if sweep_values is None or len(sweep_values) == 0:
            raise ValueError("sweep_values must be provided when sweep_param is set")

        cmap_obj = plt.get_cmap(cmap)
        n = len(sweep_values)
        results = []
        for i, val in enumerate(sweep_values):
            kwargs = dict(base_kwargs)
            kwargs[sweep_param] = val
            mask = self.parent.filter_sightlines(sightlines, **kwargs)
            color = cmap_obj(i / max(n - 1, 1))

            if isinstance(val, (int, float)) and abs(val) >= 100000:
                exponent = int(np.floor(np.log10(abs(val))))
                mantissa = val / 10**exponent
                if abs(mantissa) >= 10:
                    mantissa /= 10
                    exponent += 1
                mantissa_str = f'{int(mantissa)}' if mantissa == int(mantissa) else f'{mantissa:.2g}'
                val_str = rf'${mantissa_str}\times10^{{{exponent}}}$'
            else:
                val_str = str(val)

            results.append((f'{sweep_param}={val_str}', sightlines[mask], color))
        return results

    # ------------- miscellaneous functions ------------- #

    def plot3d(self):
        """
        Generates a 3D MPL box for plotting.
        """

        with self._style():
            # fig, ax = plt.subplots()

            self.fig = plt.figure(figsize=(10,10))
            self.ax = self.fig.add_subplot(projection='3d')
            self.ax.set_xlim3d(0,self.sim.box_size)
            self.ax.set_ylim3d(0,self.sim.box_size)
            self.ax.set_zlim3d(0,self.sim.box_size)
            self.ax.set_xlabel('X [kpc]')
            self.ax.set_ylabel('Y [kpc]')
            self.ax.set_zlabel('Z [kpc]') 

    # ------------- Plotting sightlines ------------- #

    def plot_sightline(self,sightline,points=None,n_subsightlines='all',colour=None,halos=True):
        """
        Plot a sightline's sub sightlines (or the points found along them) and the halos it crosses, on the 3D box
        from plot3d.

        # ---- Arguments ---- #

        - sightline : Sightline
        - points : array
            particle coordinates: plot the points found along each sub sightline instead of the ray.
        - n_subsightlines : int or 'all'
            number of sub sightlines to plot.
        - colour : str
            one colour for the whole sightline (default: blue -> red along it).
        - halos : bool
            plot the halos within R200c of the sightline.
        """

        if n_subsightlines == 'all':
            n_subsightlines = sightline.num_sub_sightlines

        if colour is None:
            cmap = _Get_Colours(n_subsightlines,dark_mode=self.dark_mode)
        else:
            if isinstance(colour, str):
                cmap = np.full(n_subsightlines, colour, dtype=object) 
            else:
                cmap = np.empty(n_subsightlines, dtype=object)
                cmap[:] = [colour]

        if points is not None:
            for i,idx in enumerate(sightline.sub_PointsIdx[:n_subsightlines]):
                if len(idx) == 0 or isinstance(idx[0], str):        # not found yet, or removed by reduce
                    continue
                self.ax.scatter(points[idx][:,0],
                                points[idx][:,1],
                                points[idx][:,2],s=10,depthshade=True,alpha = 0.4,color=cmap[i])
                
        else:
            for i in range(n_subsightlines):
                origin = sightline.sub_Origins[i]
                ray = sightline.gen_line(subsightline=i)
                if colour is not None:
                    if i == 0:
                        self.ax.scatter(origin[0],origin[1],origin[2],s=10,facecolor=cmap[i],edgecolor='black' if not self.dark_mode else 'white')
                else:
                    self.ax.scatter(origin[0],origin[1],origin[2],s=10,facecolor=cmap[i],edgecolor='black' if not self.dark_mode else 'white')
                self.ax.plot(ray[:,0],ray[:,1],ray[:,2],color=cmap[i])

        if halos:

            theta = np.linspace(0,np.pi,100)
            phi = np.linspace(0,2*np.pi,100)
            theta,phi = np.meshgrid(theta,phi)
            for i,halos in enumerate(sightline.sub_Halos[:n_subsightlines]):
                for halo in sightline._halos_within(halos):
                    if halo is not None:
                        x = halo['Pos'][0]+halo['Radius']*np.sin(theta)*np.cos(phi)
                        y = halo['Pos'][1]+halo['Radius']*np.sin(theta)*np.sin(phi)
                        z = halo['Pos'][2]+halo['Radius']*np.cos(theta)
                        self.ax.plot_surface(x,y,z,color=cmap[i],alpha=0.8)

    def plot_many_sightlines(self,sightlines,n_sightlines,points=None,n_subsightlines='all',halos=False):
        """
        Plot n_sightlines randomly chosen sightlines on one 3D box (arguments as plot_sightline).
        """

        idx = np.random.choice(len(sightlines),size=n_sightlines, replace=False)

        colours = _Get_Colours(n_sightlines,dark_mode=self.dark_mode)

        self.plot3d()
        for ii,idx in enumerate(idx):
            self.plot_sightline(sightlines[idx],points,n_subsightlines,colour=colours[ii],halos=halos) 



    # ------------- Data results visualisation ------------- #

    def fullsky_image(self,sightlines,cmap=None,colour='dodgerblue',cutoff=99.5,
                      redshift=None,gif_path=None,environment='Total'):
        """
        Mollweide map of the observable for sightlines with HEALPix directions (method='fullsky').

        # ---- Arguments ---- #

        - sightlines : list
            the full HEALPix set of sightlines.
        - cmap : colormap
            default: black -> colour -> white.
        - colour : str
            middle colour of the default colormap.
        - cutoff : float
            percentile of the values the colour scale stops at.
        - redshift : float or array
            redshift(s) to accumulate out to, one map each (default: as far as computed).
        - gif_path : str
            save the maps as a gif here instead of showing them.
        - environment : str
            'Total', 'IGM' or 'CGM'.
        """

        import healpy as hp

        name, units = self._label(sightlines)

        if cmap is None:
            colors = ["black", colour, "white"]
            cmap = mcolors.LinearSegmentedColormap.from_list("black_colour_white", colors)

        dvecs = np.array([sl.direction_vector for sl in sightlines])

        redshifts = self._redshifts(sightlines, redshift, environment)
        vals = np.array([sl.extract_compute(self.sim.cosmo,redshifts,environment) for sl in tqdm(sightlines,desc=f'Getting {environment} {name}')])

        npix = len(sightlines)

        try:
            nside = hp.npix2nside(npix)
        except ValueError:
            raise ValueError('Sightline number not drawn from healpix')

        ipix = hp.vec2pix(nside, dvecs[:,0], dvecs[:,1], dvecs[:,2])

        frames = []
        for i in tqdm(range(len(redshifts))):
            z = redshifts[i]
            vs = vals[:,i]

            m = np.full(npix, hp.UNSEEN, dtype=float)
            acc = np.zeros(npix, dtype=float)
            cnt = np.zeros(npix, dtype=int)
            np.add.at(acc, ipix, vs)
            np.add.at(cnt, ipix, 1)
            mask = cnt > 0
            m[mask] = acc[mask] / cnt[mask]

            maxval = np.percentile(vs, cutoff)

            with self._style():
                hp.mollview(m, unit=f'{name} [{units}]', title=f'{self.sim.name} FullSky {name} Map to z = {z:.2g}',
                            badcolor="lightgray", cmap=cmap, max=maxval, min=0)
                self._save_or_show(plt.gcf(), frames, gif_path)

        if gif_path is not None:
            imageio.mimsave(f'{gif_path}/{name}_fullsky.gif', frames, duration=5000/len(frames))


    def distribution(self, sightlines, cutoff=98, bins=100, redshift=None, xlims=None,
                     gif_path=None, environment='Total',
                     filt=None, sweep_param=None, sweep_values=None, sweep_cmap='viridis'):
        """
        Histogram of the observable over sightlines, out to each redshift.

        # ---- Arguments ---- #

        - sightlines : list
        - cutoff : float
            leave out values above this percentile.
        - bins : int
            number of histogram bins.
        - redshift : float or array
            redshift(s) to accumulate out to, one plot each (default: as far as computed).
        - xlims : tuple
            x limits.
        - gif_path : str
            save the plots as a gif here instead of showing them.
        - environment : str
            'Total', 'IGM' or 'CGM'.
        - filt : dict
            only sightlines passing filter_sightlines(**filt).
        - sweep_param, sweep_values, sweep_cmap : str, list, str
            one histogram per value of this filter_sightlines argument.
        """

        name, units = self._label(sightlines)
        colours = {'Total':_Get_Colours(3,self.dark_mode)[0],'CGM':_Get_Colours(3,self.dark_mode)[1],'IGM':_Get_Colours(3,self.dark_mode)[2]}

        redshifts = self._redshifts(sightlines, redshift, environment)

        groups = self._resolve_filter(sightlines, filt=filt, sweep_param=sweep_param,
                                      sweep_values=sweep_values, cmap=sweep_cmap)
        sweeping = sweep_param is not None

        # -- Values per group: {label: (vals, colour)} -- #
        group_data = {}
        for label, group_sightlines, sweep_color in groups:
            if len(group_sightlines) == 0:
                print(f'Skipping {label}: filter left 0 sightlines')
                continue
            vals = np.array([sl.extract_compute(self.sim.cosmo,redshifts,environment)
                             for sl in tqdm(group_sightlines, desc=f'Getting {environment} {name}'
                                            + (f' [{label}]' if label else ''))])
            group_data[label] = (vals, sweep_color)

        frames = []
        for i in tqdm(range(len(redshifts))):
            z = redshifts[i]

            with self._style():

                fig,ax = plt.subplots()
                ax.set_title(f'{self.sim.name} {environment} {name} Distribution to z = {z:.2g}')
                ax.set_xlabel(f'{name} [{units}]')
                ax.set_ylabel('Probability Density')

                legend_handles = []
                for label, (vals, sweep_color) in group_data.items():
                    vs = vals[:,i]
                    maxval = np.percentile(vs, cutoff)
                    color = sweep_color if sweeping else colours[environment]
                    ax.hist(vs[vs < maxval], bins=bins, density=True, color=color, alpha=0.5, histtype='bar')

                    if sweeping:
                        legend_handles.append(Line2D([0], [0], color=sweep_color, linestyle='-', label=label))

                if not sweeping:
                    legend_handles.append(Patch(facecolor=colours[environment], alpha=0.5, label=environment))
                ax.legend(handles=legend_handles)

                if xlims is not None:
                    ax.set_xlim(xlims[0],xlims[1])

                self._save_or_show(fig, frames, gif_path)

        if gif_path is not None:
            imageio.mimsave(f'{gif_path}/{name}_distribution.gif', frames, duration=5000/len(frames))


    def cumulative_stats(self, sightlines, stat='mean', bins=10, redshift=None,
                         yscale='linear', environment='Total',
                         filt=None, sweep_param=None, sweep_values=None, sweep_cmap='viridis'):
        """
        Mean (or standard deviation) over sightlines of the observable accumulated out to redshift z, against z.

        # ---- Arguments ---- #

        - sightlines : list
        - stat : str
            'mean' or 'std'.
        - bins : int
            number of redshifts between 0 and the furthest reached (or redshift).
        - redshift : float
            furthest redshift to plot.
        - yscale : str
            'linear' or 'log'.
        - environment : str
            'Total', 'IGM', 'CGM', or 'separate' (all three).
        - filt : dict
            only sightlines passing filter_sightlines(**filt).
        - sweep_param, sweep_values, sweep_cmap : str, list, str
            one line per value of this filter_sightlines argument (not with environment='separate').
        """

        if sweep_param is not None and environment == 'separate':
            raise ValueError("environment='separate' can't be combined with sweep_param "
                             "(both use color to encode different things) — pick one environment.")

        name, units = self._label(sightlines)
        colours = {'Total':_Get_Colours(3,self.dark_mode)[0],'CGM':_Get_Colours(3,self.dark_mode)[1],'IGM':_Get_Colours(3,self.dark_mode)[2]}
        if environment == 'separate':
            environments = ['Total','CGM','IGM']
            check_env = 'CGM'
        else:
            environments = [environment]
            check_env = environment

        stat_map = {'mean': {'func':np.nanmean, 'name': 'Mean'},
                    'std' : {'func':np.nanstd, 'name': 'Standard Deviation'}}

        groups = self._resolve_filter(sightlines, filt=filt, sweep_param=sweep_param,
                                      sweep_values=sweep_values, cmap=sweep_cmap)
        sweeping = sweep_param is not None

        with self._style():

            fig,ax = plt.subplots()
            ax.set_xlabel('Redshift')
            ax.set_ylabel(f'Cumulative {stat_map[stat]["name"]} {name} [{units}]')
            ax.set_title(f'{self.sim.name} {stat_map[stat]["name"]} {name}')
            if yscale == 'log':
                ax.set_yscale('log')

            legend_handles = []
            if not sweeping:
                for env in environments:
                    legend_handles.append(Line2D([0], [0], color=colours[env], marker='x', linestyle='none', label=env))

            for label, group_sightlines, sweep_color in groups:

                if len(group_sightlines) == 0:
                    print(f'Skipping {label}: filter left 0 sightlines')
                    continue

                r = np.nanmin([group_sightlines[0].redshift_reached(self.sim.cosmo, environment=check_env),
                               np.nan if redshift is None else redshift])
                redshifts = np.linspace(0, r, bins)

                for env in environments:
                    vals = np.array([sl.extract_compute(self.sim.cosmo,redshifts,env)
                                     for sl in tqdm(group_sightlines, desc=f'Getting {env} {name}'
                                                    + (f' [{label}]' if label else ''))])
                    stats = stat_map[stat]['func'](vals, axis=0)
                    line_color = sweep_color if sweeping else colours[env]
                    ax.plot(redshifts, stats, 'x-', color=line_color)

                if sweeping:
                    legend_handles.append(Line2D([0], [0], color=sweep_color, linestyle='-', label=label))

            ax.legend(handles=legend_handles)

            plt.show()


    def halo_partition(self, sightlines, cutoff=98, redshift=None, plottype='hist', gif_path=None, filt=None):
        """
        The observable of each sightline split into its IGM and halo (CGM) parts, out to each redshift.

        # ---- Arguments ---- #

        - sightlines : list
        - cutoff : float
            y limit at this percentile of the totals ('hist').
        - redshift : float or array
            redshift(s) to accumulate out to, one plot each (default: as far as computed).
        - plottype : str
            'hist' -- stacked IGM and CGM, sightlines sorted by total.
            'scatter' -- IGM and CGM fractions against the total.
        - gif_path : str
            save the plots as a gif here instead of showing them.
        - filt : dict
            only sightlines passing filter_sightlines(**filt).
        """

        name, units = self._label(sightlines)

        if filt is not None:
            mask = self.parent.filter_sightlines(sightlines, **filt)
            sightlines = np.asarray(sightlines)[mask]

        redshifts = self._redshifts(sightlines, redshift, 'IGM')

        colours = {'CGM':_Get_Colours(3,self.dark_mode)[1],'IGM':_Get_Colours(3,self.dark_mode)[2]}

        vals_cgm = np.array([sl.extract_compute(self.sim.cosmo,redshifts,environment='CGM') for sl in tqdm(sightlines,desc=f'Getting CGM {name}')])
        vals_igm = np.array([sl.extract_compute(self.sim.cosmo,redshifts,environment='IGM') for sl in tqdm(sightlines,desc=f'Getting IGM {name}')])

        order = np.argsort(vals_cgm[:, -1]+vals_igm[:, -1])
        maxval = np.percentile(vals_cgm[:, -1]+vals_igm[:, -1], cutoff)

        frames = []
        for i in tqdm(range(len(redshifts))):
            z = redshifts[i]
            v_cgm = vals_cgm[:,i]
            v_igm = vals_igm[:,i]
            v_tot = v_cgm + v_igm

            with self._style():
                fig, ax = plt.subplots()

                if plottype == 'hist':
                    x = np.arange(len(v_tot))
                    ax.fill_between(x, 0, v_igm[order], label='IGM',color=colours['IGM'])
                    ax.fill_between(x, v_igm[order], v_igm[order] + v_cgm[order], label='CGM',color=colours['CGM'])
                    ax.set_xlabel('Sightlines')
                    ax.set_ylabel(f'{name} [{units}]')
                    ax.set_ylim(0, maxval)

                elif plottype == 'scatter':
                    ax.scatter(v_tot, v_igm / v_tot, s=10, alpha=0.6, label='IGM fraction',c=colours['IGM'])
                    ax.scatter(v_tot, v_cgm / v_tot, s=10, alpha=0.6, label='CGM fraction',c=colours['CGM'])
                    ax.set_xlabel(f'Total {name} [{units}]')
                    ax.set_ylabel(f'Fractional {name} Contribution')

                else:
                    raise ValueError(f"Unknown plottype '{plottype}'. Use 'hist' or 'scatter'.")

                ax.set_title(f'{self.sim.name} {name} Partition to z = {z:.2g}')
                ax.legend()

                self._save_or_show(fig, frames, gif_path)

        if gif_path is not None:
            imageio.mimsave(f'{gif_path}/{name}_partition.gif', frames, duration=5000/len(frames))
