"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        PLANTAR PRESSURE DEEP LEARNING PIPELINE — STEP 2                    ║
║        Full Visualization Dashboard (2 pages)                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

Run AFTER 01_foot_pipeline.py.

Generates two high-resolution PNG dashboards:

  page1_model_analysis.png
    • KPI cards (accuracy, dataset size, features, STL count)
    • Label distribution bar chart
    • Training loss curve
    • Confusion matrix
    • Per-class precision / recall / F1
    • Pressure heat-maps for each foot type
    • Center of Pressure (CoP) trajectories

  page2_orthotic_design.png
    • Orthotic prescription cards per foot type
    • 2D insole height maps (top view + colour scale)
    • 3D surface insole previews
    • Before vs after CoP correction simulation
    • Gait abnormality annotations
    • Mean pressure by region (grouped bar)
    • Top feature importance (between-class variance)

Requirements:
  pip install numpy pandas matplotlib scikit-learn
"""

import numpy as np
import pandas as pd
import pickle
import json
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
INPUT_DIR  = 'BM_Results'     # where 01_foot_pipeline.py saved its artifacts
OUTPUT_DIR = 'BM_Results'     # where to write PNG files
DPI        = 150     # output resolution

# Insole generation params (must match 01_foot_pipeline.py)
BASE_THICKNESS = 5.0
MAX_ARCH_HEIGHT = 8.0
MAX_HEEL_HEIGHT = 6.0
MAX_FORE_HEIGHT = 5.0
NORMAL_EXTRA    = 1.5
INSOLE_GRID     = 40

# ──────────────────────────────────────────────────────────────────────────────
# COLOUR THEME  (GitHub-dark inspired)
# ──────────────────────────────────────────────────────────────────────────────
DARK_BG  = '#0d1117'
CARD_BG  = '#161b22'
ACCENT1  = '#58a6ff'    # blue
ACCENT2  = '#3fb950'    # green
ACCENT3  = '#ff7b72'    # red/orange
ACCENT4  = '#d2a8ff'    # purple
GRID_COL = '#21262d'
TEXT_COL = '#e6edf3'
MUT_COL  = '#8b949e'

PRESSURE_CMAP = LinearSegmentedColormap.from_list(
    'pressure',
    ['#0d1117', '#1f4068', '#1b6ca8', '#4fc3f7', '#ffeb3b', '#ff7043', '#b71c1c']
)
INSOLE_CMAP = LinearSegmentedColormap.from_list(
    'insole',
    ['#0d1117', '#1a3a5c', '#2196f3', '#4caf50', '#ffeb3b', '#ff5722']
)

FOOT_COLORS = {'Flat Foot': ACCENT3, 'Cavus Foot': ACCENT4, 'Normal': ACCENT2}
FOOT_ICONS  = {'Flat Foot': '🦶',    'Cavus Foot': '⚡',     'Normal': '✅'}


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def style_ax(ax, title='', xlabel='', ylabel=''):
    """Apply dark-theme styling to a matplotlib Axes."""
    ax.set_facecolor(CARD_BG)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COL)
    ax.tick_params(colors=MUT_COL, labelsize=9)
    ax.xaxis.label.set_color(MUT_COL)
    ax.yaxis.label.set_color(MUT_COL)
    if title:
        ax.set_title(title, color=TEXT_COL, fontsize=11, fontweight='bold', pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(color=GRID_COL, linewidth=0.5, alpha=0.7)
    return ax


def pressure_to_heightmap(heel_p, mid_p, fore_p, foot_type, grid_size=INSOLE_GRID):
    """Rebuild insole height map (mirrors 01_foot_pipeline.py logic)."""
    hm = np.zeros((grid_size, grid_size), dtype=np.float32)
    cx = grid_size // 2
    for i in range(grid_size):
        for j in range(grid_size):
            norm_y = i / grid_size
            w = 0.3 + 0.3 * norm_y
            if abs(j - cx) < cx * w:
                hm[i, j] = BASE_THICKNESS
    for i in range(grid_size):
        for j in range(grid_size):
            if hm[i, j] == 0:
                continue
            ny = i / grid_size
            nx = j / grid_size
            if foot_type == 'Flat Foot':
                if 0.35 < ny < 0.65 and 0.4 < nx < 0.65:
                    d = np.sqrt((ny - 0.5) ** 2 + (nx - 0.5) ** 2)
                    hm[i, j] += max(0.0, MAX_ARCH_HEIGHT * (1.0 - d / 0.2))
            elif foot_type == 'Cavus Foot':
                dh = np.sqrt((ny - 0.10) ** 2 + (nx - 0.5) ** 2)
                df_ = np.sqrt((ny - 0.85) ** 2 + (nx - 0.5) ** 2)
                hm[i, j] += max(0.0, MAX_HEEL_HEIGHT * (1.0 - dh / 0.2))
                hm[i, j] += max(0.0, MAX_FORE_HEIGHT * (1.0 - df_ / 0.25))
            else:
                hm[i, j] += NORMAL_EXTRA
    return hm


def draw_foot_outline(ax, theta):
    """Draw schematic foot regions (heel / arch / forefoot) as filled ellipses."""
    regions = [
        (0.12, 0.50, 0.12, 0.22),   # heel   (cy, cx, ry, rx)
        (0.45, 0.48, 0.15, 0.16),   # arch
        (0.78, 0.50, 0.18, 0.24),   # forefoot
    ]
    for cy, cx, ry, rx in regions:
        ex = cx + rx * np.cos(theta)
        ey = cy + ry * np.sin(theta)
        ax.fill(ex, ey, color=GRID_COL, alpha=0.5)
        ax.plot(ex, ey, color=MUT_COL, linewidth=0.8, alpha=0.6)


# ──────────────────────────────────────────────────────────────────────────────
# LOAD ARTIFACTS
# ──────────────────────────────────────────────────────────────────────────────
print("Loading saved artifacts …")
df         = pd.read_csv(f'{INPUT_DIR}/df_labeled.csv')
loss_curve = np.load(f'{INPUT_DIR}/loss_curve.npy')
cm         = np.load(f'{INPUT_DIR}/confusion_matrix.npy')
with open(f'{INPUT_DIR}/stats.json') as f:
    stats = json.load(f)
with open(f'{INPUT_DIR}/model.pkl', 'rb') as f:
    art = pickle.load(f)

class_names = stats['class_names']
acc         = stats['accuracy']

# Rebuild insole height maps
insole_data = {}
for ft in ['Flat Foot', 'Cavus Foot', 'Normal']:
    sample = df[df['foot_type'] == ft].iloc[0]
    insole_data[ft] = pressure_to_heightmap(
        sample['heel_pressure'],
        sample['midfoot_pressure'],
        sample['forefoot_pressure'],
        ft,
    )
print(f"  Loaded: {len(df)} rows | accuracy={acc*100:.1f}% | classes={class_names}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — MODEL ANALYSIS & PRESSURE MAPS
# ══════════════════════════════════════════════════════════════════════════════
print("\nRendering Page 1 — Model Analysis & Pressure Maps …")

fig1 = plt.figure(figsize=(22, 28), facecolor=DARK_BG)
gs1  = GridSpec(5, 4, figure=fig1, hspace=0.45, wspace=0.35,
                left=0.06, right=0.97, top=0.95, bottom=0.04)

# ── Banner ────────────────────────────────────────────────────────────────────
ax_b = fig1.add_axes([0, 0.955, 1, 0.045])
ax_b.set_facecolor('#1c2128')
ax_b.text(
    0.5, 0.5,
    '🦶  PLANTAR PRESSURE DEEP LEARNING PIPELINE  —  FOOT CLASSIFICATION & ORTHOTIC DESIGN',
    ha='center', va='center', color=TEXT_COL, fontsize=13, fontweight='bold',
    transform=ax_b.transAxes,
)
ax_b.axis('off')

# ── Row 0 : KPI cards ─────────────────────────────────────────────────────────
kpis = [
    ('Dataset',       '1,280', 'sensor readings',            ACCENT1),
    ('Features',      '18',    'biomechanical signals',       ACCENT2),
    ('Accuracy',      f'{acc*100:.1f}%', 'MLP  128→64→32',  ACCENT3),
    ('STL Files',     '3',     '3D-printable insoles',        ACCENT4),
]
for k, (lbl, val, sub, col) in enumerate(kpis):
    ax = fig1.add_subplot(gs1[0, k])
    ax.set_facecolor(CARD_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(col); sp.set_linewidth(2)
    ax.text(0.5, 0.70, val,  ha='center', fontsize=28, fontweight='bold',
            color=col, transform=ax.transAxes)
    ax.text(0.5, 0.38, lbl,  ha='center', fontsize=11, color=TEXT_COL,
            transform=ax.transAxes, fontweight='bold')
    ax.text(0.5, 0.12, sub,  ha='center', fontsize=8,  color=MUT_COL,
            transform=ax.transAxes)
    ax.axis('off')

# ── Row 1 : Label distribution + Loss curve ───────────────────────────────────
ax_dist = fig1.add_subplot(gs1[1, :2])
counts = [stats['label_dist'].get(c, 0) for c in class_names]
bars   = ax_dist.bar(class_names, counts,
                     color=[FOOT_COLORS[c] for c in class_names],
                     edgecolor=DARK_BG, linewidth=1.5, width=0.55)
for bar, cnt in zip(bars, counts):
    ax_dist.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                 str(cnt), ha='center', color=TEXT_COL, fontsize=11, fontweight='bold')
style_ax(ax_dist, 'Dataset Label Distribution', '', 'Sample Count')

ax_loss = fig1.add_subplot(gs1[1, 2:])
ax_loss.plot(loss_curve, color=ACCENT1, linewidth=2.5, label='Training Loss')
ax_loss.fill_between(range(len(loss_curve)), loss_curve, alpha=0.15, color=ACCENT1)
ax_loss.axhline(min(loss_curve), color=ACCENT2, linestyle='--', linewidth=1.2,
                label=f'Best: {min(loss_curve):.4f}')
style_ax(ax_loss, f'Model Training Loss  (Accuracy: {acc*100:.1f}%)', 'Epoch', 'Cross-Entropy Loss')
ax_loss.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=9)

# ── Row 2 : Confusion matrix + Per-class metrics ──────────────────────────────
ax_cm = fig1.add_subplot(gs1[2, :2])
im_cm = ax_cm.imshow(cm, cmap='Blues', aspect='auto')
for i in range(len(class_names)):
    for j in range(len(class_names)):
        ax_cm.text(j, i, str(int(cm[i, j])), ha='center', va='center',
                   color='white' if cm[i, j] > cm.max() * 0.5 else TEXT_COL,
                   fontsize=14, fontweight='bold')
ax_cm.set_xticks(range(len(class_names))); ax_cm.set_yticks(range(len(class_names)))
ax_cm.set_xticklabels(class_names, color=MUT_COL, fontsize=9)
ax_cm.set_yticklabels(class_names, color=MUT_COL, fontsize=9)
ax_cm.set_facecolor(CARD_BG)
for sp in ax_cm.spines.values(): sp.set_edgecolor(GRID_COL)
ax_cm.set_title('Confusion Matrix', color=TEXT_COL, fontsize=11, fontweight='bold', pad=8)
plt.colorbar(im_cm, ax=ax_cm, fraction=0.046)

ax_met = fig1.add_subplot(gs1[2, 2:])
x  = np.arange(len(class_names))
w  = 0.26
for mi, (met, col) in enumerate(zip(['precision', 'recall', 'f1-score'],
                                    [ACCENT1, ACCENT2, ACCENT3])):
    vals = [stats['report'][c][met] for c in class_names]
    ax_met.bar(x + mi * w, vals, w, label=met.capitalize(),
               color=col, edgecolor=DARK_BG, linewidth=1)
ax_met.set_xticks(x + w)
ax_met.set_xticklabels(class_names, color=MUT_COL, fontsize=9)
ax_met.set_ylim(0, 1.15)
style_ax(ax_met, 'Per-Class Metrics', '', 'Score')
ax_met.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=9)

# ── Row 3 : Pressure heat-maps ────────────────────────────────────────────────
for ci, ft in enumerate(['Flat Foot', 'Cavus Foot', 'Normal']):
    ax  = fig1.add_subplot(gs1[3, ci])
    smp = df[df['foot_type'] == ft].iloc[0]
    prs = [smp['heel_pressure'], smp['midfoot_pressure'], smp['forefoot_pressure']]

    # Build stylised foot-shaped pressure grid (60 × 30 pixels)
    fg = np.zeros((60, 30))
    for i in range(10, 22):   # heel
        for j in range(7, 23):
            if (i - 16) ** 2 / 36 + (j - 15) ** 2 / 25 < 1:
                fg[i, j] = prs[0] / 200
    for i in range(22, 38):   # midfoot
        for j in range(9, 20):
            fg[i, j] = prs[1] / 150
    for i in range(38, 55):   # forefoot
        for j in range(6, 24):
            if abs(j - 15) < 9 - abs(i - 46) * 0.15:
                fg[i, j] = prs[2] / 250

    ax.imshow(fg, cmap=PRESSURE_CMAP, vmin=0, vmax=1.2, aspect='auto', origin='lower')
    ax.set_facecolor(DARK_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(FOOT_COLORS[ft]); sp.set_linewidth(2)
    ax.set_title(f'{FOOT_ICONS[ft]} {ft}', color=FOOT_COLORS[ft], fontsize=11, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    for yp, lab, pr in zip([12, 28, 46], ['Heel', 'Arch', 'Fore'], prs):
        ax.text(27, yp, f'{pr:.0f}N', color='white', fontsize=8, fontweight='bold',
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.6))

# Pressure colour-bar legend
ax_cb = fig1.add_subplot(gs1[3, 3])
ax_cb.set_facecolor(CARD_BG)
for sp in ax_cb.spines.values(): sp.set_edgecolor(GRID_COL)
grad = np.linspace(0, 1, 256).reshape(256, 1)
ax_cb.imshow(grad, cmap=PRESSURE_CMAP, aspect='auto', origin='lower', extent=[0, 1, 0, 200])
ax_cb.set_xticks([])
ax_cb.set_yticks([0, 50, 100, 150, 200])
ax_cb.set_yticklabels(['0N', '50N', '100N', '150N', '200N+'], color=MUT_COL, fontsize=8)
ax_cb.set_title('Pressure\nScale', color=TEXT_COL, fontsize=10, fontweight='bold')

# ── Row 4 : CoP trajectories ──────────────────────────────────────────────────
theta = np.linspace(0, 2 * np.pi, 100)
for ci, ft in enumerate(['Flat Foot', 'Cavus Foot', 'Normal']):
    ax  = fig1.add_subplot(gs1[4, ci])
    sub = df[df['foot_type'] == ft].sample(
        min(80, len(df[df['foot_type'] == ft])), random_state=42
    )
    draw_foot_outline(ax, theta)
    ax.scatter(sub['cop_x'], sub['cop_y'],
               c=range(len(sub)), cmap='plasma', s=15, alpha=0.7, zorder=3)
    mcx, mcy = sub['cop_x'].mean(), sub['cop_y'].mean()
    ax.scatter([mcx], [mcy], color='white', s=120, marker='*', zorder=5,
               edgecolors=FOOT_COLORS[ft], linewidth=1.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_facecolor(DARK_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(FOOT_COLORS[ft]); sp.set_linewidth(1.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'CoP Trajectory — {ft}', color=FOOT_COLORS[ft], fontsize=10, fontweight='bold')
    ax.text(0.5, -0.06, f'Mean CoP: ({mcx:.2f}, {mcy:.2f})',
            ha='center', transform=ax.transAxes, color=MUT_COL, fontsize=8)

# CoP interpretation legend
ax_ci = fig1.add_subplot(gs1[4, 3])
ax_ci.set_facecolor(CARD_BG)
for sp in ax_ci.spines.values(): sp.set_edgecolor(GRID_COL)
ax_ci.axis('off')
legend_rows = [
    ('CoP Interpretation',           TEXT_COL, 11, 'bold'),
    ('',                              TEXT_COL,  8, 'normal'),
    ('★ = Mean CoP position',         TEXT_COL,  9, 'normal'),
    ('',                              TEXT_COL,  8, 'normal'),
    ('Flat Foot:',                    ACCENT3,   9, 'bold'),
    ('Medial shift → overpronation',  MUT_COL,   8, 'normal'),
    ('plantar fasciitis risk',         MUT_COL,   8, 'normal'),
    ('',                              TEXT_COL,  8, 'normal'),
    ('Cavus Foot:',                   ACCENT4,   9, 'bold'),
    ('Lateral shift → supination',    MUT_COL,   8, 'normal'),
    ('ankle instability risk',         MUT_COL,   8, 'normal'),
    ('',                              TEXT_COL,  8, 'normal'),
    ('Normal:',                       ACCENT2,   9, 'bold'),
    ('Central CoP, balanced gait',    MUT_COL,   8, 'normal'),
    ('optimal biomechanics',           MUT_COL,   8, 'normal'),
]
for idx, (txt, col, sz, wt) in enumerate(legend_rows):
    ax_ci.text(0.07, 0.95 - idx * 0.065, txt, transform=ax_ci.transAxes,
               color=col, fontsize=sz, fontweight=wt, va='top')

page1_path = f'{OUTPUT_DIR}/page1_model_analysis.png'
fig1.savefig(page1_path, dpi=DPI, bbox_inches='tight', facecolor=DARK_BG)
plt.close(fig1)
print(f"  ✓ Saved: {page1_path}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — ORTHOTIC DESIGN & BEFORE / AFTER SIMULATION
# ══════════════════════════════════════════════════════════════════════════════
print("Rendering Page 2 — Orthotic Design & Before/After …")

fig2 = plt.figure(figsize=(22, 28), facecolor=DARK_BG)
gs2  = GridSpec(5, 4, figure=fig2, hspace=0.45, wspace=0.35,
                left=0.06, right=0.97, top=0.95, bottom=0.04)

ax_b2 = fig2.add_axes([0, 0.955, 1, 0.045])
ax_b2.set_facecolor('#1c2128')
ax_b2.text(
    0.5, 0.5,
    '🖨️  CUSTOM ORTHOTIC DESIGN  —  HEIGHT MAPS  •  3D INSOLE PREVIEW  •  BEFORE / AFTER SIMULATION',
    ha='center', va='center', color=TEXT_COL, fontsize=13, fontweight='bold',
    transform=ax_b2.transAxes,
)
ax_b2.axis('off')

# ── Row 0 : Prescription cards ────────────────────────────────────────────────
prescriptions = {
    'Flat Foot':  ('Arch Support Insole',      '• Medial arch rise\n• Correct overpronation\n• Redistribute midfoot load', ACCENT3, '↑ Arch\nHeight'),
    'Cavus Foot': ('Shock Absorption Insole',  '• Heel + forefoot padding\n• Lateral wedge\n• Reduce tibia bone stress',   ACCENT4, '⊙ Shock\nAbsorb'),
    'Normal':     ('Minimal Support Insole',   '• Thin uniform layer\n• Maintain natural gait\n• Light cushioning only',    ACCENT2, '≈ Light\nSupport'),
}
for k, (ft, (title, desc, col, badge)) in enumerate(prescriptions.items()):
    ax = fig2.add_subplot(gs2[0, k])
    ax.set_facecolor(CARD_BG)
    for sp in ax.spines.values(): sp.set_edgecolor(col); sp.set_linewidth(2)
    ax.text(0.5, 0.90, FOOT_ICONS[ft] + ' ' + ft,
            ha='center', transform=ax.transAxes, color=col, fontsize=10, fontweight='bold')
    ax.text(0.5, 0.76, title,
            ha='center', transform=ax.transAxes, color=TEXT_COL, fontsize=9, fontweight='bold')
    for li, line in enumerate(desc.split('\n')):
        ax.text(0.07, 0.60 - li * 0.14, line, transform=ax.transAxes,
                color=MUT_COL, fontsize=8.5)
    ax.text(0.85, 0.5, badge, ha='center', va='center', transform=ax.transAxes,
            color=col, fontsize=9, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor=DARK_BG, edgecolor=col, linewidth=1.5))
    ax.axis('off')

# STL info card
ax_si = fig2.add_subplot(gs2[0, 3])
ax_si.set_facecolor(CARD_BG)
for sp in ax_si.spines.values(): sp.set_edgecolor(ACCENT1); sp.set_linewidth(2)
ax_si.text(0.5, 0.88, '🖨️ STL Specifications',
           ha='center', transform=ax_si.transAxes, color=ACCENT1, fontsize=11, fontweight='bold')
stl_specs = [
    'Format     : Binary STL',
    'Grid       : 40 × 40 cells',
    'Cell size  : 3 mm',
    'Triangles  : 1,480 / file',
    'Base       : 5 mm',
    'Max height : 13 mm',
    '',
    'Material   : TPU flexible',
    'Printer    : FDM / SLA',
    'Slicer     : Cura / PrusaSlicer',
]
for li, line in enumerate(stl_specs):
    ax_si.text(0.07, 0.78 - li * 0.077, line, transform=ax_si.transAxes,
               color=MUT_COL, fontsize=8)
ax_si.axis('off')

# ── Row 1 : Height maps (top view) ────────────────────────────────────────────
for ci, ft in enumerate(['Flat Foot', 'Cavus Foot', 'Normal']):
    ax = fig2.add_subplot(gs2[1, ci])
    hm = insole_data[ft]
    im = ax.imshow(hm, cmap=INSOLE_CMAP, aspect='auto', origin='lower')
    ax.set_title(f'{FOOT_ICONS[ft]} Height Map — {ft}',
                 color=FOOT_COLORS[ft], fontsize=10, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_edgecolor(FOOT_COLORS[ft]); sp.set_linewidth(2)
    plt.colorbar(im, ax=ax, fraction=0.046, label='mm',
                 pad=0.04).ax.tick_params(colors=MUT_COL, labelsize=7)
    ax.text(0.5, -0.06,
            f'Max: {hm.max():.1f}mm  |  Min (foot): {hm[hm > 0].min():.1f}mm',
            ha='center', transform=ax.transAxes, color=MUT_COL, fontsize=8)

ax_hp = fig2.add_subplot(gs2[1, 3])
for ft, col in zip(['Flat Foot', 'Cavus Foot', 'Normal'], [ACCENT3, ACCENT4, ACCENT2]):
    profile = insole_data[ft][:, INSOLE_GRID // 2]
    ax_hp.plot(profile, label=ft, color=col, linewidth=2.5)
ax_hp.fill_between(range(INSOLE_GRID), 0, insole_data['Flat Foot'][:, INSOLE_GRID // 2],
                   alpha=0.07, color=ACCENT3)
style_ax(ax_hp, 'Insole Profile (Medial Cross-Section)', 'Position (Heel→Toe)', 'Height (mm)')
ax_hp.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=8)

# ── Row 2 : 3D surface insole previews ───────────────────────────────────────
for ci, ft in enumerate(['Flat Foot', 'Cavus Foot', 'Normal']):
    ax  = fig2.add_subplot(gs2[2, ci], projection='3d')
    hm  = insole_data[ft]
    x_g = np.arange(hm.shape[1])
    y_g = np.arange(hm.shape[0])
    Xg, Yg = np.meshgrid(x_g, y_g)
    hm_plot = np.where(hm > 0, hm, np.nan)
    ax.plot_surface(Xg, Yg, hm_plot, cmap=INSOLE_CMAP, alpha=0.9,
                    linewidth=0, antialiased=True)
    ax.set_facecolor(DARK_BG)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor(GRID_COL)
    ax.tick_params(colors=MUT_COL, labelsize=6)
    ax.set_title(f'3D Insole — {ft}', color=FOOT_COLORS[ft], fontsize=10, fontweight='bold', pad=8)
    ax.view_init(elev=35, azim=-60)
    ax.set_xlabel('Width', color=MUT_COL, fontsize=7)
    ax.set_ylabel('Length', color=MUT_COL, fontsize=7)
    ax.set_zlabel('Height (mm)', color=MUT_COL, fontsize=7)

# 3D print workflow panel
ax_pw = fig2.add_subplot(gs2[2, 3])
ax_pw.set_facecolor(CARD_BG)
for sp in ax_pw.spines.values(): sp.set_edgecolor(ACCENT1); sp.set_linewidth(2)
ax_pw.axis('off')
ax_pw.text(0.5, 0.95, '🖨️ 3D Print Workflow',
           ha='center', va='top', transform=ax_pw.transAxes,
           color=ACCENT1, fontsize=11, fontweight='bold')
workflow = [
    ('1', 'Classify Foot Type',  'Run DL model on sensor data',  ACCENT2),
    ('2', 'Generate Height Map', 'Pressure → 3D surface array',  ACCENT1),
    ('3', 'Export STL File',     'Binary STL, 1480 triangles',   ACCENT3),
    ('4', 'Slice & Print',       'TPU, 0.2mm layers, 35% infill',ACCENT4),
    ('5', 'Fit & Validate',      'Re-scan, verify correction',   ACCENT2),
]
for si, (num, title, sub, col) in enumerate(workflow):
    yp = 0.82 - si * 0.17
    ax_pw.add_patch(plt.Circle((0.12, yp + 0.02), 0.06, color=col,
                                transform=ax_pw.transAxes, zorder=3))
    ax_pw.text(0.12, yp + 0.02, num, ha='center', va='center',
               transform=ax_pw.transAxes, color='white', fontsize=10, fontweight='bold')
    ax_pw.text(0.23, yp + 0.065, title, transform=ax_pw.transAxes,
               color=TEXT_COL, fontsize=9, fontweight='bold')
    ax_pw.text(0.23, yp - 0.02,  sub,   transform=ax_pw.transAxes,
               color=MUT_COL, fontsize=8)

# ── Row 3 : Before vs After CoP ───────────────────────────────────────────────
for ci, ft in enumerate(['Flat Foot', 'Cavus Foot', 'Normal']):
    ax  = fig2.add_subplot(gs2[3, ci])
    sub = df[df['foot_type'] == ft].sample(
        min(60, len(df[df['foot_type'] == ft])), random_state=7
    )
    bcx, bcy = sub['cop_x'].values, sub['cop_y'].values

    # Simulate post-orthotic correction (linear interpolation toward neutral 0.5)
    if ft == 'Flat Foot':
        acx = bcx * 0.70 + 0.45 * 0.30   # push CoP laterally (away from medial)
        acy = bcy * 0.90 + 0.45 * 0.10
    elif ft == 'Cavus Foot':
        acx = bcx * 0.60 + 0.50 * 0.40   # push CoP medially
        acy = bcy * 0.85 + 0.45 * 0.15
    else:
        acx = bcx * 0.95 + 0.50 * 0.05   # minimal shift
        acy = bcy * 0.97 + 0.45 * 0.03

    draw_foot_outline(ax, theta)
    ax.scatter(bcx, bcy, c=ACCENT3, s=18, alpha=0.5, label='Before',         marker='o')
    ax.scatter(acx, acy, c=ACCENT2, s=18, alpha=0.5, label='After Orthotic', marker='^')
    ax.annotate('', xy=(acx.mean(), acy.mean()), xytext=(bcx.mean(), bcy.mean()),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))
    ax.scatter([bcx.mean()], [bcy.mean()], color=ACCENT3, s=100, marker='*', zorder=5)
    ax.scatter([acx.mean()], [acy.mean()], color=ACCENT2, s=100, marker='*', zorder=5)

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_facecolor(DARK_BG)
    for sp in ax.spines.values(): sp.set_edgecolor(FOOT_COLORS[ft]); sp.set_linewidth(1.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'Before vs After — {ft}', color=FOOT_COLORS[ft], fontsize=10, fontweight='bold')
    ax.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL,
              fontsize=8, loc='lower right')
    shift = np.sqrt((acx.mean() - bcx.mean()) ** 2 + (acy.mean() - bcy.mean()) ** 2)
    ax.text(0.5, -0.07, f'CoP Shift: {shift:.3f} units  →  correction applied',
            ha='center', transform=ax.transAxes, color=MUT_COL, fontsize=8)

# Gait abnormality info panel
ax_ga = fig2.add_subplot(gs2[3, 3])
ax_ga.set_facecolor(CARD_BG)
for sp in ax_ga.spines.values(): sp.set_edgecolor(ACCENT1); sp.set_linewidth(2)
ax_ga.axis('off')
ax_ga.text(0.5, 0.97, 'Gait Abnormality Links',
           ha='center', va='top', transform=ax_ga.transAxes,
           color=ACCENT1, fontsize=11, fontweight='bold')
gait_entries = [
    (ACCENT3, 'Flat Foot',   'Overpronation · medial CoP\nPlantar fasciitis risk\nKnee valgus stress'),
    (ACCENT4, 'Cavus Foot',  'Supination · lateral CoP\nAnkle instability risk\nStress fracture risk'),
    (ACCENT2, 'Normal',      'Neutral gait · central CoP\nBalanced load distribution\nOptimal biomechanics'),
]
for gi, (col, ft, desc) in enumerate(gait_entries):
    y0 = 0.82 - gi * 0.30
    ax_ga.add_patch(mpatches.FancyBboxPatch(
        (0.04, y0 - 0.08), 0.92, 0.24,
        boxstyle='round,pad=0.02', facecolor=DARK_BG,
        edgecolor=col, linewidth=1.5, transform=ax_ga.transAxes
    ))
    ax_ga.text(0.10, y0 + 0.11, ft,   transform=ax_ga.transAxes, color=col,    fontsize=9, fontweight='bold')
    ax_ga.text(0.10, y0 - 0.04, desc, transform=ax_ga.transAxes, color=MUT_COL, fontsize=7.5)

# ── Row 4 : Pressure by region + Feature importance ───────────────────────────
ax_reg = fig2.add_subplot(gs2[4, :2])
ft_order = ['Flat Foot', 'Cavus Foot', 'Normal']
regions  = ['heel_pressure', 'midfoot_pressure', 'forefoot_pressure']
r_labels = ['Heel', 'Midfoot', 'Forefoot']
r_colors = [ACCENT1, ACCENT3, ACCENT2]
xb = np.arange(len(ft_order))
w  = 0.28
for ri, (reg, lbl, col) in enumerate(zip(regions, r_labels, r_colors)):
    means = [df[df['foot_type'] == ft][reg].mean() for ft in ft_order]
    ax_reg.bar(xb + ri * w, means, w, label=lbl,
               color=col, edgecolor=DARK_BG, linewidth=1, alpha=0.9)
ax_reg.set_xticks(xb + w)
ax_reg.set_xticklabels(ft_order, color=MUT_COL, fontsize=9)
style_ax(ax_reg, 'Mean Pressure by Region & Foot Type', '', 'Pressure (N)')
ax_reg.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=9)

ax_fi = fig2.add_subplot(gs2[4, 2:])
feat_imp = []
for feat in art['features']:
    if feat in df.columns:
        class_means = [df[df['foot_type'] == c][feat].mean() for c in class_names]
        feat_imp.append(float(np.std(class_means)))
    else:
        feat_imp.append(0.0)

feat_short = [
    f.replace('_pressure', '_P').replace('orientation_', 'ori_')
     .replace('emg_muscle', 'EMG').replace('tibia_bone_force', 'Tibia')
     .replace('forefoot', 'FF').replace('midfoot', 'MF')
    for f in art['features']
]
top_idx = np.argsort(feat_imp)[-12:]
colors_fi = plt.cm.plasma(np.linspace(0.2, 0.9, 12))
ax_fi.barh([feat_short[i] for i in top_idx],
           [feat_imp[i]   for i in top_idx],
           color=colors_fi, edgecolor=DARK_BG, linewidth=0.8)
ax_fi.set_facecolor(CARD_BG)
for sp in ax_fi.spines.values(): sp.set_edgecolor(GRID_COL)
ax_fi.tick_params(colors=MUT_COL, labelsize=8)
ax_fi.set_title('Top Feature Importance (Between-Class Variance)',
                color=TEXT_COL, fontsize=11, fontweight='bold', pad=8)
ax_fi.set_xlabel('Importance Score', color=MUT_COL, fontsize=9)
ax_fi.grid(axis='x', color=GRID_COL, linewidth=0.5, alpha=0.7)

page2_path = f'{OUTPUT_DIR}/page2_orthotic_design.png'
fig2.savefig(page2_path, dpi=DPI, bbox_inches='tight', facecolor=DARK_BG)
plt.close(fig2)
print(f"  ✓ Saved: {page2_path}")

print("\n  All visualizations complete!")
