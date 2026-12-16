"""Draw Fig. 2 through Fig. 11 at their physical sizes in the CAS manuscript."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, PercentFormatter
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image, ImageEnhance

import plot_style as style


HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
MAPS = HERE.parents[1] / 'traffic' / 'data' / 'maps'
PDF = HERE / 'pdf'
SVG = HERE / 'svg'
OUT = HERE / 'qa'
SKILL = Path.home() / '.codex' / 'skills' / 'nature-figure' / 'scripts'
WIDTH = style.TEXT_WIDTH


class Panels:
    """Compose and measure a grid before exporting LaTeX's individual panels."""

    def __init__(self, number, rows, columns, fraction, height, margins, *, gap=.02):
        row_heights = [height] * rows if isinstance(height, (int, float)) else height
        total_height = sum(row_heights)
        self.figure = plt.figure(figsize=(WIDTH / 72, total_height / 72))
        self.number = number
        self.axes = []
        self.tiles = []
        gutter = WIDTH * gap
        widths_by_row = [(fraction,) * columns] * rows if isinstance(fraction, (int, float)) else fraction
        if isinstance(margins[0], (int, float)):
            margins = [margins] * (rows * columns)
        insets = iter(margins)
        self.row_labels = []
        for row, fractions in enumerate(widths_by_row):
            row_width = WIDTH * sum(fractions) + gutter * (len(fractions) - 1)
            x = (WIDTH - row_width) * .5
            y = sum(row_heights[row+1:])
            panel_height = row_heights[row]
            labels = []
            for width in fractions:
                tile_width = WIDTH * width
                left, bottom, right, top = next(insets)
                label = 'abcdef'[len(self.axes)]
                self.tiles.append(Bbox.from_bounds(x / 72, y / 72, tile_width / 72, panel_height / 72))
                self.axes.append(self.figure.add_axes(((x + left) / WIDTH, (y + bottom) / total_height,
                                                       (tile_width - left - right) / WIDTH,
                                                       (panel_height - bottom - top) / total_height), label=label))
                labels.append(label)
                x += tile_width + gutter
            self.row_labels.append(labels)

    def render(self):
        name = f'fig{self.number:02d}'
        if (SKILL / 'audit_panel_alignment.py').is_file():
            sys.path.insert(0, str(SKILL))
            from audit_panel_alignment import require_matplotlib_panel_alignment
            rectangular = len({len(row) for row in self.row_labels}) == 1
            require_matplotlib_panel_alignment(
                self.figure, json_out=OUT / f'{name}.alignment.json', strict=True,
                row_groups=[row for row in self.row_labels if len(row) > 1],
                column_groups=list(zip(*self.row_labels)) if rectangular and len(self.row_labels) > 1 else [],
            )
        for ax, box in zip(self.axes, self.tiles):
            for other in self.axes:
                other.set_visible(other is ax)
            file = f'{name}{ax.get_label()}'
            self.figure.savefig(PDF / f'{file}.pdf', bbox_inches=box, dpi=450)
            self.figure.savefig(SVG / f'{file}.svg', bbox_inches=box, dpi=450)
        for ax in self.axes:
            ax.set_visible(True)
        self.figure.savefig(OUT / f'{name}.png', dpi=600)
        plt.close(self.figure)


def horizontal_grid(ax):
    ax.grid(axis='y')


def zero_reference(ax):
    ax.axhline(0, color=style.REFERENCE, linestyle=style.REFERENCE_DASH, linewidth=.85, zorder=1.5)


def method_legend(number, methods):
    fig = plt.figure(figsize=(WIDTH / 72, (28 if len(methods) > 5 else 19) / 72))
    handles = [Line2D([], [], label=method, **style.method_line(method)) for method in methods]
    fig.legend(handles=handles, loc='center', ncol=4 if len(methods) > 5 else 5,
               handlelength=2.35, columnspacing=1.55, handletextpad=.55, labelspacing=.45)
    fig.savefig(PDF / f'fig{number:02d}_legend.pdf')
    plt.close(fig)


def panel_title(ax, title, *, numbered=True, weight='normal', **position):
    heading = f'({ax.get_label()}) {title}' if numbered else title
    ax.set_title(heading, fontfamily='Times New Roman',
                 fontsize=10, fontweight=weight, pad=5, **position)


def parity_panels(number, rows):
    side, left, bottom, top = 123, 43, 31, 19
    fraction, gap = (.40, .014) if number in (2, 5) else (style.PARITY, .024)
    right = WIDTH * fraction - left - side
    return Panels(number, rows, 2, fraction, side + bottom + top,
                  (left, bottom, right, top), gap=gap)


def parity_axes(ax, limits, xlabel, ylabel):
    ax.set(xlim=limits, ylim=limits, xlabel=xlabel, ylabel=ylabel)
    ax.set_aspect('equal', adjustable='box')


def plot_agreement(number, arrays, metadata):
    synthetic = number == 2
    grid = parity_panels(number, 2 if synthetic else 1)
    metric = 'objective' if synthetic else 'NRMSE'
    network_name = {'2corridor': 'One-way corridor', '3junction': 'Freeway junction'}
    for i, (ax, panel) in enumerate(zip(grid.axes, metadata)):
        points = arrays[f'fig{number:02d}_{i}']
        if synthetic:
            low, high = panel['bounds']
        else:
            low, high = points.min(), points.max()
        pad = (.045 if synthetic else .06) * (high - low)
        limits = (low - pad, high + pad)
        ax.plot(limits, limits, color=style.REFERENCE, ls=style.REFERENCE_DASH, lw=1.0, zorder=1.5)
        ax.scatter(*points.T, s=5 if synthetic else 14, color=style.SCATTER,
                   alpha=.28 if synthetic else .58, linewidth=0, zorder=2)
        parity_axes(ax, limits, f'HF {metric}', f'LF {metric}')
        horizontal_grid(ax)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(4))
            if not synthetic:
                axis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.text(.055, .94, f"Spearman {panel['rho']:.3f}", transform=ax.transAxes,
                fontsize=8.25, va='top')
        title = f"{panel['case']}, LF bias scale {panel['bias']:g}" if synthetic else network_name[panel['case']]
        panel_title(ax, title, numbered=False, weight='bold', loc='left')
    grid.render()


def trajectory(ax, x, arrays, prefix, methods):
    for method in reversed(methods):
        values = arrays[f'{prefix}_{method}']
        if method == 'BBOT':
            low, center, high = np.quantile(values, [.25, .5, .75], axis=0)
            ax.fill_between(x, low, high, step='post', color=style.RED,
                            alpha=style.SHADE_ALPHA, linewidth=0)
        else:
            center = np.quantile(values, .5, axis=0)
        ax.step(x, center, where='post', zorder=4 if method == 'BBOT' else 3,
                **style.method_line(method))
    horizontal_grid(ax)


def plot_synthetic(arrays, methods, metadata):
    grid = Panels(3, 2, 2, .465, 153, (45, 32, 8, 19), gap=.014)
    for i, (ax, panel) in enumerate(zip(grid.axes, metadata)):
        trajectory(ax, arrays['synthetic_hf_counts'], arrays, f'fig03_{i}', methods)
        ax.set(xlim=(32, 688), xticks=[32, 192, 352, 512, 672],
               ylim=(0, 23) if i < 2 else (48, 305),
               yticks=[0, 5, 10, 15, 20] if i < 2 else [50, 100, 150, 200, 250, 300],
               xlabel='Completed HF evaluations', ylabel='Simple regret')
        panel_title(ax, f"{panel['case']}, LF bias scale {panel['bias']:g}",
                    numbered=False, weight='bold', loc='left')
    method_legend(3, methods)
    grid.render()


def plot_maps(metadata):
    grid = Panels(4, 1, 2, style.PAIR, 174, (2, 2, 2, 2))
    motorway_color = style.INK
    ramp_color = '#64727C'
    zone_edge = '#335A82'
    for i, (ax, panel) in enumerate(zip(grid.axes, metadata)):
        case = panel['case']
        geometry = json.loads((MAPS / f'{case}_map.json').read_text(encoding='utf-8'))
        x0, y0, x1, y1 = geometry['bounds']
        with Image.open(MAPS / f'{case}_usgs.jpg') as source:
            image = ImageEnhance.Color(source.convert('RGB')).enhance(.62)
            image = Image.blend(image, Image.new('RGB', image.size, 'white'), .46)
        ax.imshow(image, extent=(x0, x1, y0, y1), interpolation='antialiased', zorder=0)
        for zone in map(np.asarray, geometry['zones']):
            ax.fill(*zone.T, facecolor=style.PALE_BLUE, edgecolor=zone_edge, alpha=.62, lw=.75, zorder=1)
        for road_type, color, width, order in (('ramps', ramp_color, .74, 2),
                                                 ('motorways', motorway_color, 1.18, 3)):
            for line in map(np.asarray, geometry[road_type]):
                ax.plot(*line.T, color='white', lw=width + .86, solid_capstyle='round', zorder=order)
                ax.plot(*line.T, color=color, lw=width, solid_capstyle='round', zorder=order + .1)
        monitors = np.asarray(sorted(geometry['monitors'].values(), key=lambda point: point[0]))
        ax.scatter(*monitors.T, s=22 if i == 0 else 16, color=style.RED,
                   edgecolor='white', lw=.65, zorder=5)
        if i == 0:
            backed = dict(facecolor='white', edgecolor='none', alpha=.88, pad=.9)
            for number, point in enumerate(monitors, 1):
                ax.annotate(f'D{number}', xy=point, xytext=(0, 12 if number in (3, 5) else 6),
                            textcoords='offset points', ha='center', va='bottom', fontsize=8,
                            bbox=backed, zorder=6)
        sx, sy = x0 + .05*(x1-x0), y0 + .07*(y1-y0)
        ax.plot([sx, sx + 1000], [sy, sy], color='white', lw=3, solid_capstyle='butt', zorder=6)
        ax.plot([sx, sx + 1000], [sy, sy], color=motorway_color, lw=1.2, solid_capstyle='butt', zorder=7)
        ax.annotate('1 km', xy=(sx + 500, sy), xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8, zorder=7)
        ax.text(.95, .875, 'N', transform=ax.transAxes, ha='center', va='top', fontsize=8.2, zorder=7)
        ax.annotate('', xy=(.95, .96), xytext=(.95, .895), xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='-|>', color=motorway_color, lw=.85, mutation_scale=7), zorder=7)
        ax.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[], yticks=[], aspect='equal')
        for edge in ax.spines.values():
            edge.set(visible=True, color=style.REFERENCE, lw=.65)
    legend = plt.figure(figsize=(WIDTH / 72, 20 / 72))
    handles = [Line2D([], [], color=motorway_color, lw=1.18, label='Motorway'),
               Line2D([], [], color=ramp_color, lw=.82, label='Ramp or access link'),
               Patch(facecolor=style.PALE_BLUE, edgecolor=zone_edge, linewidth=.75, label='Traffic analysis zone'),
               Line2D([], [], ls='none', marker='o', ms=4.7, mfc=style.RED, mec='white', label='Monitored link')]
    legend.legend(handles=handles, loc='center', ncol=4, handlelength=1.75,
                  columnspacing=1.7, handletextpad=.55)
    legend.savefig(PDF / 'fig04_legend.pdf')
    plt.close(legend)
    grid.render()


def plot_traffic(arrays, metadata, methods):
    grid = Panels(6, 2, 3, style.TRIPLE, 119, (43, 31, 10, 8), gap=.012)
    method_legend(6, methods)
    xlabels = {0: 'Completed HF evaluations', 1: 'Elapsed time (min)', 2: 'HF-equivalent cost'}
    for row, panel in enumerate(metadata):
        for col, dimension in enumerate((0, 2, 1)):
            ax = grid.axes[row * 3 + col]
            prefix = f'fig06_{row}_{dimension}'
            trajectory(ax, arrays[f'{prefix}_x'], arrays, prefix, methods)
            ax.set(xlabel=xlabels[dimension], ylabel='Best HF NRMSE',
                   ylim=(.040, .265) if row == 0 else (.213, .535),
                   yticks=[.05, .10, .15, .20, .25] if row == 0 else [.22, .30, .40, .50])
            if dimension == 0:
                ax.xaxis.label.set_fontsize(9)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            if col == 2:
                ax.axhline(panel['threshold'], color=style.REFERENCE, ls=':', lw=.9)
    grid.render()


def plot_detectors(arrays):
    grid = parity_panels(7, 1)
    for i, (ax, title) in enumerate(zip(grid.axes, ('One-way corridor', 'Freeway junction'))):
        observed = arrays[f'fig07_{i}_observed']
        low, center, high = np.quantile(arrays[f'fig07_{i}_simulated'], [.25, .5, .75], axis=0)
        minimum, maximum = min(low.min(), observed.min()), max(high.max(), observed.max())
        pad = .045 * (maximum - minimum)
        limits = (minimum - pad, maximum + pad)
        ax.plot(limits, limits, ls=style.REFERENCE_DASH, lw=1.0, color=style.REFERENCE, zorder=1.5)
        ax.errorbar(observed, center, yerr=(center - low, high - center), fmt='o', color=style.BLUE,
                    markerfacecolor='white', markeredgewidth=1.0,
                    ms=style.MARKER_SIZE, elinewidth=style.CI_WIDTH, capsize=style.CAP_SIZE, zorder=2.5)
        parity_axes(ax, limits, 'Observed count (veh)', 'Simulated count (veh)')
        ax.grid()
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        panel_title(ax, title, numbered=False, weight='bold', loc='left')
    grid.render()


def plot_ablation(arrays, metadata):
    grid = Panels(8, 1, 2, style.PAIR, 142, [(49, 31, 14, 8), (50, 31, 12, 8)])
    trajectory_ax, budget_ax = grid.axes
    methods = metadata['ablation_methods']
    method_legend(8, methods)
    ticks = [20, 84, 148, 212, 276, 320]
    trajectory(trajectory_ax, arrays['fig08a_x'], arrays, 'fig08a', methods)
    trajectory_ax.set(xlim=(20, 320), xticks=ticks,
                      xlabel='Completed HF evaluations', ylabel='Best HF NRMSE')

    x, center, low, high = arrays['fig08c'].T
    zero_reference(budget_ax)
    budget_ax.errorbar(x, center, yerr=(center-low, high-center), fmt='o-', color=style.BLUE,
                       linewidth=1.55, markerfacecolor='white', markersize=3.7,
                       markeredgewidth=1.0, capsize=2.1, capthick=1.05,
                       elinewidth=style.CI_WIDTH, zorder=3)
    budget_ax.set(xlim=(9, 333), ylim=(-.047, .014), xticks=ticks,
                  yticks=[-.04, -.02, 0, .01], xlabel='Completed HF evaluations',
                  ylabel='Paired NRMSE difference')
    horizontal_grid(budget_ax)
    grid.render()


def plot_batch_size(arrays, sizes):
    grid = Panels(9, 1, 2, style.PAIR, 147, (47, 35, 12, 9))
    positions = np.arange(len(sizes))
    names = (('fig09_final', 'Final HF NRMSE'), ('fig09_time', 'Elapsed time (min)'))
    for i, (ax, (key, ylabel)) in enumerate(zip(grid.axes, names)):
        values = arrays[key]
        ax.boxplot(values.T, positions=positions, widths=.44, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=style.PALE_BLUE, edgecolor=style.BLUE, linewidth=.85),
                   medianprops=dict(color=style.BLUE, linewidth=1.45),
                   whiskerprops=dict(color=style.INK, linewidth=.8),
                   capprops=dict(color=style.INK, linewidth=.8))
        rng = np.random.default_rng(62)
        for group, observations in enumerate(values):
            ax.scatter(group + rng.uniform(-.14, .14, len(observations)), observations,
                       color=style.POINT_GRAY, s=13, alpha=.46, linewidths=0, zorder=3)
        ax.set(xticks=positions, xticklabels=sizes, xlabel='Batch size', ylabel=ylabel)
        if i == 0:
            ax.axhline(.070, color=style.REFERENCE, linewidth=.85, linestyle=':', zorder=1.5)
        horizontal_grid(ax)
    grid.render()


def plot_rank_cost(arrays, metadata):
    cmap = LinearSegmentedColormap.from_list('blue_white_red',
                                            ['#285578', '#7CA8C4', '#FFFFFF', '#D89196', '#A73748'])
    norm = TwoSlopeNorm(vmin=-30, vcenter=0, vmax=30)
    margins = [(52, 29, 57, 39), (52, 29, 57, 13), (52, 29, 57, 13)]
    grid = Panels(10, 3, 1, style.WIDE, [159, 133, 133], margins)
    ratios = metadata['heatmap_ratios']
    rho = arrays['fig10_rho']
    centers = np.arange(len(rho))
    header_y = 1.04
    for ax, panel in zip(grid.axes, metadata['heatmaps']):
        budget = panel['budget']
        change = arrays[f'fig10_{budget}_change']
        assert np.max(np.abs(change)) < 30
        for j, band in enumerate(panel['bands']):
            low = ratios.index(band['ratios'][0]) - .5
            high = ratios.index(band['ratios'][-1]) + .5
            middle = (low + high) / 2
            ax.pcolormesh(np.arange(len(rho) + 1) - .5, [low, high], change[j:j+1],
                          cmap=cmap, norm=norm, edgecolors='white', linewidth=.6, rasterized=False)
            ax.text(1.023, middle, str(band['hf']), transform=ax.get_yaxis_transform(),
                    va='center', ha='left', fontsize=8.25)
        ax.set(xlim=(-.5, 9.5), ylim=(-.5, 9.5), xticks=centers, yticks=np.arange(len(ratios)),
               xticklabels=[f'{v:.2f}' for v in rho],
               yticklabels=[f'{100*float(ratio):g}' for ratio in ratios],
               ylabel='LF-to-HF cost (%)', xlabel='HF–LF Spearman correlation')
        ax.tick_params(axis='both', length=0, pad=3.2)
        ax.text(0, header_y, f'({ax.get_label()}) {budget} HF equivalents',
                transform=ax.transAxes, ha='left', va='baseline',
                fontfamily='Times New Roman', fontsize=9, fontweight='bold', color='black')
        ax.text(1.023, header_y, 'BBOT HF evaluations', transform=ax.transAxes,
                ha='center', va='baseline', fontsize=8.5)

    first_panel = grid.axes[0]
    bar_ax = first_panel.inset_axes([.33, 1.30, .34, .055])
    colorbar = grid.figure.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar_ax,
                                    orientation='horizontal', ticks=np.arange(-30, 31, 10))
    colorbar.outline.set_linewidth(.55)
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor('face')
    bar_ax.tick_params(length=2, pad=1, labelsize=7)
    bar_ax.set_xlabel('Relative change in mean simple regret (%)', fontsize=7, labelpad=1.5)
    grid.render()


def plot_extended(arrays):
    grid = Panels(11, 1, 2, style.PAIR, 155, (54, 35, 13, 9))
    charts = [arrays['fig11_count'], arrays['fig11_cost']]
    lower = np.floor(min(0, min(chart[:, 2].min() for chart in charts)) / 10) * 10
    upper = np.ceil(max(0, max(chart[:, 3].max() for chart in charts)) / 10) * 10
    for i, (ax, chart) in enumerate(zip(grid.axes, charts)):
        x, center, low, high = chart.T
        zero_reference(ax)
        ax.fill_between(x, low, high, step='post', color=style.BLUE, alpha=style.CI_ALPHA,
                        linewidth=0, zorder=2)
        ax.step(x, center, where='post', color=style.BLUE, linewidth=1.75, zorder=3)
        ax.set(xlim=(438, 1040), ylim=(lower, upper), xticks=[480 if i == 0 else 500, 672, 768, 1024],
               yticks=np.arange(lower, upper + 1, 10),
               xlabel=('Completed HF evaluations', 'Budget (HF equivalents)')[i],
               ylabel='Change in mean\nsimple regret')
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        horizontal_grid(ax)
    grid.render()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    available = range(2, 12)
    parser.add_argument('figures', nargs='*', type=int, help='Figure numbers. Defaults to manuscript Figs. 2–10.')
    args = parser.parse_args()
    selected = args.figures or range(2, 11)
    if set(selected).difference(available):
        parser.error('Select figures 2 through 11.')
    PDF.mkdir(exist_ok=True)
    SVG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    findfont(FontProperties(family='Arial'), fallback_to_default=False)
    style.apply_style()
    arrays = np.load(DATA / 'plot_values.npz')
    meta = json.loads((DATA / 'metadata.json').read_text(encoding='utf-8'))
    jobs = {2: (plot_agreement, (2, arrays, meta['synthetic'])),
            3: (plot_synthetic, (arrays, meta['methods'], meta['synthetic'])),
            4: (plot_maps, (meta['traffic'],)),
            5: (plot_agreement, (5, arrays, meta['traffic'])),
            6: (plot_traffic, (arrays, meta['traffic'], meta['methods'])),
            7: (plot_detectors, (arrays,)),
            8: (plot_ablation, (arrays, meta)),
            9: (plot_batch_size, (arrays, meta['batch_sizes'])),
            10: (plot_rank_cost, (arrays, meta)),
            11: (plot_extended, (arrays,))}
    for number in selected:
        draw, arguments = jobs[number]
        draw(*arguments)
        print(f'Fig. {number}: exported vector PDF panels.', flush=True)


if __name__ == '__main__':
    main()
