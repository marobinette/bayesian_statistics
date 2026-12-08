"""
Flowchart of the modeling workflow for Portfolio 6, using the step names and colors of
Figure 1 in Module 20 (Gelman et al., Bayesian Workflow, Fig. 2.1).

One row per model; columns are the workflow steps. Arrows between rows show how each
model was modified. Writes figures/workflow.png and figures/workflow.pdf.

Usage (from any directory): python portfolio/6/scripts/workflow_diagram.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIGURES = Path(__file__).resolve().parent.parent / 'figures'   # portfolio/6/figures

# Colors from the Module 20 figure
GREEN, YELLOW, PINK, BLUE, ORANGE, GRAY = '#ccf5cc', '#ffff99', '#f5b8f5', '#c6f2f7', '#fcd9b0', '#f2f2f2'

COL_X = [0.9, 3.3, 5.7, 8.1, 10.75]          # column centers
COL_W = [2.0, 2.2, 2.2, 2.2, 2.7]            # column widths
ROW_Y = [8.4, 6.6, 4.8, 3.0, 1.2]            # row centers
BOX_H = 1.2

fig, ax = plt.subplots(figsize=(12.5, 9.4))
ax.set(xlim=(-0.3, 12.3), ylim=(-0.4, 10.0))
ax.axis('off')


def box(col, row, text, color, bold=False, fontsize=8.2):
    x, y, w = COL_X[col], ROW_Y[row], COL_W[col]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - BOX_H / 2), w, BOX_H, boxstyle='round,pad=0.03,rounding_size=0.08',
                                facecolor=color, edgecolor='black', linewidth=0.8))
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, fontweight='bold' if bold else 'normal',
            linespacing=1.3, wrap=True)


def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', color='black', linewidth=0.9, shrinkA=0, shrinkB=0))


def right_arrows(row):
    for c in range(4):
        arrow(COL_X[c] + COL_W[c] / 2, ROW_Y[row], COL_X[c + 1] - COL_W[c + 1] / 2, ROW_Y[row])


# Column headers (Module 20 step names)
headers = ['Model', 'Prior predictive check', 'Fit the model and\ndiagnose convergence',
           'Visualize and check\na fitted model', 'Decision']
for c, h in enumerate(headers):
    ax.text(COL_X[c], 9.45, h, ha='center', va='center', fontsize=9, fontweight='bold', linespacing=1.2)
ax.plot([-0.2, 12.2], [9.1, 9.1], color='gray', linewidth=0.6)

# Model 1: complete pooling
box(0, 0, 'Pick an initial model\n\nModel 1:\ncomplete pooling\n(rating only)', GREEN, fontsize=8)
box(1, 0, 'Wide, medium, narrow\npriors for α, β\n→ narrow prior\nprovisionally accepted', YELLOW)
box(2, 0, 'Model converges\n(no divergences,\n$\\hat{R}$ ≈ 1, ESS > 1,800)', YELLOW)
box(3, 0, 'Posterior predictive check:\n59 of 135 families outside\ntheir 90% interval', PINK)
box(4, 0, 'Fit to data is problematic\n→ Modify the model:\nEnrich/expand the model\n(add an effect per opening)', PINK)
right_arrows(0)

# Model 2: hierarchical, non-centered
box(0, 1, 'Model 2:\nhierarchical opening\neffects (non-centered)', BLUE)
box(1, 1, 'Half-normal prior on τ\n(justified by the\neffect sizes it allows)', GRAY)
box(2, 1, 'Model converges, but\nlow ESS (α ≈ 260) and\nslow warmup\n(α–u ridge)', PINK)
box(3, 1, '—\n(fit not checked until\ncomputation is repaired)', GRAY, fontsize=7.8)
box(4, 1, 'Diagnose & address\ncomputational issues:\nReparametrize\n(center the opening levels)', PINK)
right_arrows(1)

# Model 3: hierarchical, centered
box(0, 2, 'Model 3:\nsame model,\ncentered', BLUE)
box(1, 2, '—\n(same priors\nas Model 2)', GRAY, fontsize=7.8)
box(2, 2, 'Computation improved\nESS of α ≈ 3,300,\nwarmup 4× faster,\nsame posterior', YELLOW)
box(3, 2, 'Posterior predictive check:\n1 of 135 families outside;\nper-game spread too small\n(blunders cluster in games)', YELLOW)
box(4, 2, 'Relationship to scientific goals:\nquestion is "given rating," but\none slope for all openings is\nassumed → Enrich/expand the\nmodel (a slope per opening)', ORANGE, fontsize=7.8)
right_arrows(2)

# Model 4: opening-specific rating slopes
box(0, 3, 'Model 4:\nopening-specific\nrating slopes', BLUE)
box(1, 3, 'Half-normal priors\non $\\tau_\\beta$ compared\n→ Normal⁺(0, 0.25)\nprovisionally accepted', YELLOW)
box(2, 3, 'Model converges\n(no divergences,\n$\\hat{R}$ ≤ 1.011, ESS ≥ 500)', YELLOW)
box(3, 3, 'Rating check: 1 of 87 cells\noutside (was 8); LOO favors\nModel 4. Color check: 14 of\n58 family × color cells outside', PINK, fontsize=7.8)
box(4, 3, 'Fit to data is problematic\n→ Modify the model:\nEnrich/expand the model\n(a color effect per opening)', PINK)
right_arrows(3)

# Model 5: opening-specific color effects
box(0, 4, 'Model 5 (final):\nopening-specific\ncolor effects', BLUE, bold=True)
box(1, 4, 'Half-normal priors\non $\\tau_\\gamma$ compared\n→ Normal⁺(0, 0.25)\nprovisionally accepted', YELLOW)
box(2, 4, 'Model converges\n(no divergences,\n$\\hat{R}$ ≤ 1.013, ESS ≥ 370)', YELLOW)
box(3, 4, 'Posterior predictive check:\n0 of 58 family × color cells\noutside (was 14); other\nchecks unchanged', YELLOW)
box(4, 4, 'Model is provisionally\naccepted → Using the model:\nP(blunder | opening,\nrating, color)', ORANGE)
right_arrows(4)

# Arrows from each decision to the next model ("Modify the model" loops)
for r in range(4):
    x_dec = COL_X[4]
    y_top = ROW_Y[r] - BOX_H / 2
    y_mid = (ROW_Y[r] + ROW_Y[r + 1]) / 2
    ax.plot([x_dec, x_dec], [y_top, y_mid], color='black', linewidth=0.9)
    ax.plot([x_dec, COL_X[0]], [y_mid, y_mid], color='black', linewidth=0.9)
    arrow(COL_X[0], y_mid, COL_X[0], ROW_Y[r + 1] + BOX_H / 2)

# Legend
legend = [(GREEN, 'Starting point'), (BLUE, 'Model version'), (YELLOW, 'Provisionally accepted / converges'),
          (PINK, 'Problem found'), (ORANGE, 'Driven by the scientific question'), (GRAY, 'Step not needed')]
legend_x = [-0.1, 1.55, 3.3, 6.35, 8.15, 10.65]   # spaced by label length
for x, (color, label) in zip(legend_x, legend):
    ax.add_patch(FancyBboxPatch((x, -0.3), 0.3, 0.22, boxstyle='round,pad=0.01', facecolor=color,
                                edgecolor='black', linewidth=0.6))
    ax.text(x + 0.4, -0.19, label, va='center', fontsize=7.8)

plt.tight_layout()
plt.savefig(FIGURES / 'workflow.png', dpi=300, bbox_inches='tight')
plt.savefig(FIGURES / 'workflow.pdf', bbox_inches='tight')
print(f"Wrote {FIGURES / 'workflow.png'} and {FIGURES / 'workflow.pdf'}")
