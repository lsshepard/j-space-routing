"""Phase 2 figures for writeup.tex (figures/p2/). Reads the analyser reports in results/p2/.

Usage (from the repo root; needs matplotlib):  python scripts/p2_figures.py
"""
import re
import numpy as np
import matplotlib
CI = re.compile(r'([+-]?\d+\.\d+)\s*\[([+-]?\d+\.\d+),\s*([+-]?\d+\.\d+)\]')
def parse(path):
    txt = open(path).read()
    allu = txt.split('## All units')[1].split('## Units correct')[0]
    out = {'arms': {}, 'layers': {}, 'readout': {}, 'acc': {}}
    for sec in re.split(r'\n### ', allu)[1:]:
        fam = sec.split(':')[0]
        if fam.startswith('Per-layer'):
            lines = [l for l in sec.splitlines() if l.startswith('|')]
            hdr = [c.strip() for c in lines[0].strip('|').split('|')]
            for l in lines[2:]:
                c = [x.strip() for x in l.strip('|').split('|')]
                out['layers'][(c[0], c[1])] = dict(zip(hdr[2:], map(float, c[2:])))
            continue
        lines = [l for l in sec.splitlines() if l.startswith('|')]
        hdr = [c.strip() for c in lines[0].strip('|').split('|')][2:]
        for l in lines[2:]:
            c = [x.strip() for x in l.strip('|').split('|')]
            if c[1] != 'shift (layer-mean)': continue
            for arm, v in zip(hdr, c[2:]):
                m = CI.match(v)
                if m: out['arms'][(fam, c[0], arm)] = tuple(map(float, m.groups()))
    # behaviour
    beh = txt.split('## Behaviour')[1].split('## All units')[0]
    for l in beh.splitlines():
        c = [x.strip() for x in l.strip('|').split('|')]
        if len(c) == 6 and c[0].startswith('F'): out['acc'][(c[0], c[1])] = float(c[3])
    ro = txt.split('## Readout')[1]
    for l in ro.splitlines():
        c = [x.strip() for x in l.strip('|').split('|')]
        if len(c) >= 8 and c[0].startswith('F'):
            out['readout'][(c[0], c[1], c[2])] = float(c[3])
    return out
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter
R = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/'
OUT = R + 'figures/p2/'
L = parse(R + 'results/p2/llama3.1-8b-it_report.md')
Q = parse(R + 'results/p2/qwen3.5-4b_report.md')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.linewidth': 0.6, 'axes.edgecolor': '#52514e',
    'xtick.color': '#52514e', 'ytick.color': '#52514e', 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.labelcolor': '#0b0b0b', 'legend.frameon': False, 'pdf.fonttype': 42})
COL = {'N': '#8a8985', 'A': '#1baf7a', 'R': '#2a78d6', 'T': '#eb6834'}
NAME = {'N': 'N (not needed)', 'A': 'A (automatic)', 'R': 'R (report)', 'T': 'T (transform)'}
FAMS = [('F1', 'passage language'), ('F2', 'capital → country'), ('F3', 'code language'), ('F4', 'tense'),
        ('F5', 'sentiment'), ('F6', 'country → capital'), ('F7', 'arithmetic'), ('F8', 'rhyme (null)'),
        ('F9', 'year bridge (neg.)')]
VERD = {'L': {'F1': 'S', 'F2': 'S', 'F3': 'no T', 'F4': 'C', 'F5': 'S*', 'F6': 'S', 'F7': 'invalid', 'F8': 'ctrl', 'F9': 'ctrl'},
        'Q': {'F1': 'S', 'F2': 'S', 'F3': 'no T', 'F4': 'C', 'F5': 'S*', 'F6': 'S', 'F8': 'ctrl'}}
LIN = 0.1
def symlog(ax):
    ax.set_xscale('symlog', linthresh=LIN, linscale=0.6)
    ticks = [0, 0.1, 0.3, 1, 3, 10]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter(['0', '0.1', '0.3', '1', '3', '10']))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlim(-0.06, 14)

# ---------- Figure 1: per-arm J-lens swap shift ----------
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.9), sharey=True)
arms = ['N', 'A', 'R', 'T']
off = {'N': -0.27, 'A': -0.09, 'R': 0.09, 'T': 0.27}
for ax, D, key, title in [(axes[0], L, 'L', 'Llama-3.1-8B-Instruct'), (axes[1], Q, 'Q', 'Qwen3.5-4B')]:
    for i, (f, nm) in enumerate(FAMS):
        y = len(FAMS) - 1 - i
        if i % 2 == 0: ax.axhspan(y - 0.5, y + 0.5, color='#f1f0ec', lw=0, zorder=0)
        if (f, 'jlens', 'N') not in D['arms']:
            ax.text(0.5, y, 'not run (digit tokenization)', fontsize=7, color='#8a8985', va='center', ha='left',
                    transform=ax.get_yaxis_transform())
            continue
        for a in arms:
            v = D['arms'].get((f, 'jlens', a))
            if v is None: continue
            excluded = (a == 'T' and f == 'F3')
            m, lo, hi = v
            ax.plot([lo, hi], [y + off[a]] * 2, color=COL[a], lw=1.1, solid_capstyle='round', zorder=2)
            ax.plot(m, y + off[a], 'o', ms=4.2, mfc='white' if excluded else COL[a], mec=COL[a], mew=1.0, zorder=3)
        ax.text(1.02, y, VERD[key][f], fontsize=7, color='#52514e', va='center', ha='left', transform=ax.get_yaxis_transform(), clip_on=False)
    ax.axvline(0, color='#52514e', lw=0.6, zorder=1)
    ax.axvline(LIN, color='#c3c2b7', lw=0.5, ls=(0, (2, 2)), zorder=1)
    symlog(ax)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('logit-difference shift toward partner (symlog)')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
axes[0].set_yticks(range(len(FAMS)))
axes[0].set_yticklabels([f'{f}  {n}' for f, n in FAMS][::-1])
axes[0].set_ylim(-0.6, len(FAMS) - 0.4)
axes[0].tick_params(axis='y', length=0)
h = [plt.Line2D([], [], marker='o', ls='-', color=COL[a], ms=4.2, lw=1.1, label=NAME[a]) for a in arms]
fig.legend(handles=h, loc='upper center', ncol=4, bbox_to_anchor=(0.56, 1.0), fontsize=8, handlelength=1.5)
fig.tight_layout(rect=(0, 0, 0.97, 0.94), w_pad=3.2)
fig.savefig(OUT + 'p2_arm_shifts.png', dpi=300, bbox_inches='tight')

# ---------- Figure 2: readout cannot separate arms, swap can (Llama) ----------
fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.5), sharex='col')
sel = [('F1', ['N', 'A', 'R', 'T'], {}), ('F2', ['N', 'R', 'T_latent'], {'T_latent': 'T'}), ('F6', ['N', 'R', 'T_letter'], {'T_letter': 'T'})]
for j, (f, arm_list, alias) in enumerate(sel):
    labs = [alias.get(a, a) for a in arm_list]
    x = np.arange(len(arm_list))
    hit = [L['readout'][(f, a, 'jlens')] for a in arm_list]
    T_ = [a if a not in ('T',) or f != 'F2' else 'T' for a in arm_list]
    sh = [L['arms'][(f, 'jlens', a)] for a in arm_list]
    cols = [COL[l] for l in labs]
    a0, a1 = axes[0, j], axes[1, j]
    a0.bar(x, hit, width=0.62, color=cols, edgecolor='white', lw=0)
    for xi, hv in zip(x, hit): a0.text(xi, hv + 0.03, f'{hv:.2f}', ha='center', fontsize=7, color='#52514e')
    a0.set_ylim(0, 1.18); a0.set_yticks([0, 0.5, 1])
    a1.bar(x, [s[0] for s in sh], width=0.62, color=cols, lw=0,
           yerr=[[s[0] - s[1] for s in sh], [s[2] - s[0] for s in sh]], error_kw=dict(lw=0.8, capsize=2, ecolor='#52514e'))
    a1.set_ylim(-0.3, 7.2)
    a1.set_xticks(x); a1.set_xticklabels(labs)
    a0.set_title(f'{f}: ' + dict(FAMS)[f], fontsize=9)
    for a in (a0, a1):
        for s in ('top', 'right'): a.spines[s].set_visible(False)
        a.axhline(0, color='#52514e', lw=0.6)
    if j == 0:
        a0.set_ylabel('X readable at cue\n(J-lens rank ≤ 10)')
        a1.set_ylabel('J-lens swap shift\n(logits)')
fig.tight_layout(h_pad=0.6, w_pad=1.2)
fig.savefig(OUT + 'p2_readout_vs_swap.png', dpi=300, bbox_inches='tight')

print('ok')
