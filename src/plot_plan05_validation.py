"""Create the Plan05 GMM future-outcome contrast figure from saved bootstrap tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PRIMARY = {
    'next_basket_size': ('Next basket size', 'Distinct products'),
    'next_reorder_rate': ('Next reorder rate', 'Proportion'),
    'next_new_product_count': ('Next new products', 'Distinct products'),
    'next_gap': ('Next order gap', 'Days (capped at 30)'),
}
COHORTS = ['3–5', '6–10', '11–20', '21–50', '51–99']


def plot_validation(pairwise_path: Path, output_dir: Path, model_id: str) -> tuple[Path, Path]:
    """Plot fixed GMM cluster contrasts and paired-user bootstrap intervals."""
    frame = pd.read_csv(pairwise_path)
    frame = frame[(frame.model_id == model_id) & frame.history_cohort.isin(COHORTS)]
    if set(frame.outcome.unique()) != set(PRIMARY) or len(frame) != len(PRIMARY) * len(COHORTS):
        raise ValueError('Saved primary outcome contrasts are incomplete')
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3), facecolor='white')
    for ax, (outcome, (title, unit)), panel in zip(
            axes.flat, PRIMARY.items(), 'ABCD', strict=True):
        selected = frame[frame.outcome == outcome].set_index('history_cohort').reindex(COHORTS)
        y = list(range(len(COHORTS)))
        values = selected.mean_difference.to_numpy(float)
        low = selected.ci_low.to_numpy(float)
        high = selected.ci_high.to_numpy(float)
        ax.errorbar(values, y, xerr=[values-low, high-values], fmt='o', color='#3C78B5',
                    ecolor='#3C78B5', elinewidth=.8, capsize=2.2, markersize=3.4)
        ax.axvline(0, color='#6C757D', linewidth=.65)
        labels = [f'{cohort} ({int(a):,}/{int(b):,})'
                  for cohort, a, b in zip(COHORTS, selected.n_a, selected.n_b, strict=True)]
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_title(title, loc='left', pad=5, fontweight='bold')
        ax.set_xlabel(f'Cluster 0 − cluster 1 ({unit})')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(.55)
        ax.spines['bottom'].set_linewidth(.55)
        ax.tick_params(width=.55, length=2)
        ax.grid(False)
        ax.text(-.14, 1.06, panel, transform=ax.transAxes, fontweight='bold',
                fontsize=9, va='bottom')
    fig.suptitle('GMM tied k=2: future outcomes within prior-order cohorts',
                 fontsize=8.5, y=.995)
    fig.text(.5, .005,
             'Points are observed mean differences; bars are paired-user percentile 95% CIs '
             '(500 resamples, seed 5100). Labels show prior orders (n0/n1). '
             'Outcome eligibility requires an observed released final basket.',
             ha='center', va='bottom', fontsize=6.5, wrap=True)
    fig.tight_layout(rect=(0, .055, 1, .96), h_pad=1.4, w_pad=1.6)
    pdf, png = output_dir/'fig_plan05_future_by_history.pdf', \
        output_dir/'fig_plan05_future_by_history.png'
    fig.savefig(pdf, bbox_inches='tight')
    fig.savefig(png, dpi=360, bbox_inches='tight')
    plt.close(fig)
    return pdf, png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairwise', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model-id', required=True)
    args = parser.parse_args()
    for path in plot_validation(args.pairwise, args.output_dir, args.model_id):
        print(path)


if __name__ == '__main__':
    main()
