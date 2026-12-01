"""Render a publication-sized raw profile table without comparing incompatible units."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_profiles(profiles: pd.DataFrame, output: Path) -> dict[str, Path]:
    """Export one model's supplied medians as vector PDF, 300-dpi PNG and provenance.

    Rows retain input feature order. An optional ``unit`` column supplies upstream
    units; otherwise units are explicitly marked as defined in the upstream schema.
    No scaling, fitting, ranking or inferred segment names are introduced.
    """
    required = {'cluster', 'feature', 'median'}
    if profiles.empty or not required.issubset(profiles):
        raise ValueError('A nonempty profile table with cluster, feature, median is required')
    if 'model_id' in profiles and profiles.model_id.nunique(dropna=False) != 1:
        raise ValueError('Render one model per profile table')
    if profiles[['cluster', 'feature']].isna().any().any():
        raise ValueError('Cluster and feature labels must be complete')
    if profiles.duplicated(['cluster', 'feature']).any():
        raise ValueError('Duplicate cluster/feature cells')
    values = profiles['median'].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError('Median statistics must be finite or missing')
    features = profiles.feature.drop_duplicates().tolist()
    clusters = profiles.cluster.drop_duplicates().tolist()
    table = profiles.pivot(index='feature', columns='cluster', values='median')
    table = table.reindex(index=features, columns=clusters)
    units = {}
    for feature in features:
        supplied = profiles.loc[profiles.feature.eq(feature), 'unit'].dropna().unique() \
            if 'unit' in profiles else []
        if len(supplied) > 1:
            raise ValueError(f'Inconsistent feature units: {feature}')
        units[str(feature)] = str(supplied[0]) if len(supplied) else 'upstream raw units'
    labels = [fill(f'{feature} [{units[str(feature)]}]', 42) for feature in features]
    lines = sum(max(1, label.count('\n') + 1) for label in labels)
    height_mm = max(34, 17 + 6 * lines)
    cell_text = [[label] + ['NA' if pd.isna(value) else f'{value:.4g}' for value in row]
                 for label, row in zip(labels, table.to_numpy(), strict=True)]
    style = {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 8, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(183 / 25.4, height_mm / 25.4))
        ax.set_axis_off()
        artist = ax.table(cellText=cell_text,
                          colLabels=['Feature [unit]'] + [f'Cluster {c}' for c in clusters],
                          cellLoc='right', colLoc='right', loc='center',
                          colWidths=[.44] + [.56 / len(clusters)] * len(clusters))
        artist.auto_set_font_size(False)
        artist.set_fontsize(8)
        base_height = .8 / (lines + 1)
        for (row, col), cell in artist.get_celld().items():
            cell.set_facecolor('white')
            cell.set_edgecolor('#6C757D')
            cell.set_linewidth(.4)
            cell.visible_edges = 'B' if row == 0 else ''
            if row == 0:
                cell.get_text().set_color('#3C78B5')
                cell.get_text().set_weight('bold')
                cell.set_height(base_height * 1.3)
            else:
                cell.set_height(base_height * (labels[row - 1].count('\n') + 1))
            if col == 0:
                cell.get_text().set_ha('left')
        fig.subplots_adjust(left=.02, right=.98, bottom=.04, top=.96)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        paths = {extension: output / f'fig_plan05_profiles.{extension}'
                 for extension in ('pdf', 'png')}
        paths['metadata'] = output / 'fig_plan05_profiles.json'
        try:
            for extension in ('pdf', 'png'):
                fig.savefig(paths[extension], dpi=300)
        finally:
            plt.close(fig)
    source = profiles.to_json(orient='split', double_precision=15)
    metadata = {
        'generator': __name__, 'source_hash': hashlib.sha256(source.encode()).hexdigest(),
        'source': 'supplied profile statistics; no raw dataset access',
        'question': 'What are the raw median feature values in each cluster?',
        'statistic': 'per-user median in raw feature units',
        'normalization': 'none; numeric table without color scale',
        'width_mm': 183, 'height_mm': height_mm, 'png_dpi': 300, 'font_size_pt': 8,
        'units': units, 'clusters': [str(cluster) for cluster in clusters],
        'features': [str(feature) for feature in features], 'missing_display': 'NA',
        'data_ranges': {str(feature): {
            'min': float(table.loc[feature].min()) if table.loc[feature].notna().any() else None,
            'max': float(table.loc[feature].max()) if table.loc[feature].notna().any() else None,
        } for feature in features},
        'caption': 'Per-user raw feature medians by cluster. Brackets give feature units. '
                   'NA denotes an undefined or unavailable median. No color normalization is used.',
        'sample_counts': profiles[[column for column in
                                    ('cluster', 'feature', 'n', 'n_valid', 'n_missing')
                                    if column in profiles]].to_dict('records'),
    }
    paths['metadata'].write_text(json.dumps(metadata, indent=2, default=str, allow_nan=False)
                                 + '\n', encoding='utf-8')
    return paths
