"""Physical sizes and shared visual conventions for the BBOT figures."""

import matplotlib as mpl


TEXT_WIDTH = 466.58  # PDF points inside the CAS single-column text block.
PAIR = .485
PARITY = .42
TRIPLE = .321
WIDE = .96
GRID = '#E5E9ED'
INK = '#303840'
REFERENCE = '#929AA3'
BLUE = '#285578'
SCATTER = '#356F9E'
PALE_BLUE = '#D8E7F2'
POINT_GRAY = '#626E78'
RED = '#B23A48'
SHADE_ALPHA = .16
CI_ALPHA = .20
CI_WIDTH = 1.15
CAP_SIZE = 2.6
MARKER_SIZE = 4.2
REFERENCE_DASH = (0, (4, 3))

METHOD_COLORS = {
    'BBOT': RED,
    'TuRBO-TS': BLUE,
    'parallel MF-MES': '#8064A2',
    'KB': '#4F91B5',
    'LP': '#66876E',
    'Vanilla BO': '#C58A3A',
    'SAASBO': '#7D8790',
    'Random Search': '#B0B7BF',
    'BBOT-PM-penalty': BLUE,
    'BBOT-raw-penalty': '#C58A3A',
    'BBOT-PM': '#7D8790',
    'BBOT-cLF': '#4F91B5',
}
LINE_STYLES = {
    'BBOT': '-',
    'TuRBO-TS': (0, (5, 1.6, 1, 1.6)),
    'parallel MF-MES': (0, (5, 2)),
    'KB': (0, (2.5, 1.5)),
    'LP': (0, (3, 1.5, 1, 1.5)),
    'Vanilla BO': (0, (6, 2, 2, 2)),
    'SAASBO': (0, (1.1, 1.65)),
    'Random Search': (0, (8, 3)),
    'BBOT-PM-penalty': (0, (5, 1.6, 1, 1.6)),
    'BBOT-raw-penalty': (0, (5, 2)),
    'BBOT-PM': (0, (1.1, 1.65)),
    'BBOT-cLF': (0, (2.5, 1.5)),
}


def apply_style():
    mpl.rcParams.update({
        'font.family': 'Arial',
        'font.size': 8.5,
        'axes.labelsize': 10,
        'axes.labelweight': 'normal',
        'axes.labelpad': 4,
        'axes.spines.right': False,
        'axes.spines.top': False,
        'axes.linewidth': 1.15,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'axes.axisbelow': True,
        'text.color': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'xtick.labelsize': 8.25,
        'ytick.labelsize': 8.25,
        'xtick.major.width': .95,
        'ytick.major.width': .95,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'xtick.major.pad': 3.3,
        'ytick.major.pad': 3.3,
        'grid.color': GRID,
        'grid.linewidth': .5,
        'legend.frameon': False,
        'legend.fontsize': 8.5,
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
    })


def method_line(method):
    return {
        'color': METHOD_COLORS[method],
        'linestyle': LINE_STYLES[method],
        'linewidth': 1.9 if method == 'BBOT' else 1.2,
    }
