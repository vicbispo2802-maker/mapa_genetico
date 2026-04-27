#!/usr/bin/env python3
import argparse
import html
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# =========================
# Identidade visual Petnext
# =========================
PETNEX_NAVY = "#27496D"
PETNEX_ORANGE = "#F28A2E"
PETNEX_BLUE = "#4A7AA5"
BG_LIGHT = "#F4F7F9"
CARD_WHITE = "#FFFFFF"
GRID_LIGHT = "#D7E1E8"
TEXT_DARK = "#2A455E"
TEXT_MUTED = "#6F8598"
SOFT_PANEL = "#EDF3F7"
DEFAULT_CLADE_COLOR = "#B6C4CF"

DIVERGENT_COLOR_SEQUENCE = [
    "#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2",
    "#7E6148", "#B09C85", "#DC0000", "#7F3C8D", "#11A579", "#3969AC", "#F2B701",
    "#E73F74", "#80BA5A", "#E68310", "#008695", "#CF1C90", "#F97B72", "#4B4B8F",
    "#A5AA99", "#6C4E23", "#D684BD", "#1F78B4", "#33A02C", "#FB9A99", "#CAB2D6",
    "#FF7F00", "#6A3D9A", "#B15928", "#17BECF", "#BCBD22", "#D62728", "#2CA02C",
    "#9467BD", "#8C564B", "#E377C2", "#7F7F7F", "#393B79"
]


def build_clade_palette(group_names):
    unique = list(sorted(set(group_names), key=lambda x: str(x)))
    palette = {}

    if len(unique) <= len(DIVERGENT_COLOR_SEQUENCE):
        for i, group_name in enumerate(unique):
            palette[group_name] = DIVERGENT_COLOR_SEQUENCE[i]
        return palette

    golden_ratio = 0.618033988749895
    for i, group_name in enumerate(unique):
        hue = (0.11 + i * golden_ratio) % 1.0
        palette[group_name] = to_hex(plt.cm.hsv(hue)[:3])

    return palette


def clean_text(value, fallback="Não informado"):
    if pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback


def json_for_html(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).replace('</', '<\\/')


def derive_output_paths(out_html: Path, out_tsv: str | None, out_json: str | None, out_validation_tsv: str | None):
    stem = out_html.with_suffix("")
    tsv_path = Path(out_tsv) if out_tsv else stem.with_name(stem.name + "_points.tsv")
    json_path = Path(out_json) if out_json else stem.with_name(stem.name + "_config.json")
    validation_path = Path(out_validation_tsv) if out_validation_tsv else stem.with_name(stem.name + "_validation.tsv")
    return tsv_path, json_path, validation_path


def load_sscore(path: str):
    try:
        df = pd.read_csv(path, sep=r"\s+")
    except FileNotFoundError:
        sys.exit(f"ERRO: arquivo não encontrado: {path}")

    if '#IID' in df.columns:
        df = df.rename(columns={'#IID': 'IID'})

    pc_cols = [c for c in df.columns if c.startswith('PC') and c.endswith('_SUM')]
    if not pc_cols:
        sys.exit("ERRO: o arquivo .sscore não contém colunas PC*_SUM válidas.")
    return df, pc_cols


def mode_or_first(series: pd.Series):
    series = series.dropna()
    if series.empty:
        return np.nan
    mode = series.mode()
    return mode.iat[0] if not mode.empty else series.iloc[0]


def load_metadata(meta_path: str, clade_col: str, display_group_col: str | None, override_tsv: str | None):
    try:
        meta = pd.read_csv(meta_path, sep='\t')
    except FileNotFoundError:
        sys.exit(f"ERRO: metadata não encontrado em {meta_path}")

    required = {'IID', 'Breed', clade_col}
    missing = required - set(meta.columns)
    if missing:
        sys.exit(f"ERRO: metadata precisa conter as colunas {sorted(required)}. Ausentes: {sorted(missing)}")

    meta = meta.copy()
    meta['Clade'] = meta[clade_col].astype(str)

    if display_group_col and display_group_col in meta.columns:
        meta['Display_Group'] = meta[display_group_col].astype(str)
    else:
        meta['Display_Group'] = meta['Clade']

    if override_tsv:
        try:
            overrides = pd.read_csv(override_tsv, sep='\t')
        except FileNotFoundError:
            sys.exit(f"ERRO: arquivo de override de grupo visual não encontrado em {override_tsv}")
        required_override = {'Breed', 'Display_Group'}
        missing_override = required_override - set(overrides.columns)
        if missing_override:
            sys.exit(
                f"ERRO: o arquivo --display_group_override_tsv precisa conter {sorted(required_override)}. "
                f"Ausentes: {sorted(missing_override)}"
            )
        overrides = overrides[['Breed', 'Display_Group']].drop_duplicates('Breed')
        meta = meta.merge(
            overrides.rename(columns={'Display_Group': 'Display_Group_override'}),
            on='Breed',
            how='left'
        )
        meta['Display_Group'] = meta['Display_Group_override'].fillna(meta['Display_Group'])
        meta = meta.drop(columns=['Display_Group_override'])

    return meta


def parse_validation_breeds(value: str):
    if not value:
        return []
    return [v.strip() for v in value.split(',') if v.strip()]


def transform_pc_space(df_ref: pd.DataFrame, df_pat: pd.DataFrame, pc_cols: list[str], pc_space_mode: str):
    X_ref = df_ref[pc_cols].to_numpy(dtype=float)
    X_pat = df_pat[pc_cols].to_numpy(dtype=float)

    if pc_space_mode == 'raw':
        return X_ref, X_pat, 'raw PCs'

    scaler = StandardScaler()
    X_ref_scaled = scaler.fit_transform(X_ref)
    X_pat_scaled = scaler.transform(X_pat)
    return X_ref_scaled, X_pat_scaled, 'z-scored PCs'


def compute_medoid_row(group_df: pd.DataFrame, pc_cols_model: list[str]) -> pd.Series:
    X = group_df[pc_cols_model].to_numpy(dtype=float)
    if len(group_df) == 1:
        return group_df.iloc[0]
    target = np.median(X, axis=0)
    idx = int(np.argmin(np.linalg.norm(X - target, axis=1)))
    return group_df.iloc[idx]


def build_breed_representatives(df_ref_model: pd.DataFrame,
                                pc_cols_model: list[str],
                                center_mode: str,
                                min_breed_n: int):
    breed_sizes = df_ref_model.groupby('Breed').size().rename('Breed_N').reset_index()
    keep_breeds = set(breed_sizes.loc[breed_sizes['Breed_N'] >= min_breed_n, 'Breed'])
    df_work = df_ref_model[df_ref_model['Breed'].isin(keep_breeds)].copy().reset_index(drop=True)
    if df_work.empty:
        sys.exit("ERRO: nenhuma raça permaneceu após o filtro --min_breed_n.")

    rows = []
    for breed, group in df_work.groupby('Breed', sort=True):
        group = group.copy().reset_index(drop=True)
        breed_n = int(len(group))
        clade = mode_or_first(group['Clade'])
        display_group = mode_or_first(group['Display_Group'])

        if center_mode == 'mean':
            center_vec = group[pc_cols_model].mean(axis=0).to_numpy(dtype=float)
            iid = f"{breed}__mean_center"
            point_type = 'mean_center'
            point_label = f"{breed} • centro médio"
        elif center_mode == 'median':
            center_vec = group[pc_cols_model].median(axis=0).to_numpy(dtype=float)
            iid = f"{breed}__median_center"
            point_type = 'median_center'
            point_label = f"{breed} • centro robusto"
        elif center_mode == 'medoid':
            medoid_row = compute_medoid_row(group, pc_cols_model)
            center_vec = medoid_row[pc_cols_model].to_numpy(dtype=float)
            iid = str(medoid_row['IID']) if 'IID' in medoid_row else f"{breed}__medoid"
            point_type = 'medoid'
            point_label = f"{breed} • representante medoid"
        else:
            raise ValueError(f"center_mode inválido: {center_mode}")

        row = {
            'IID': iid,
            'Breed': breed,
            'Clade': clade,
            'Display_Group': display_group,
            'Breed_N': breed_n,
            'Atlas_Point_Type': point_type,
            'Atlas_Point_Label': point_label,
        }
        for i, col in enumerate(pc_cols_model):
            row[col] = float(center_vec[i])
        rows.append(row)

    reps = pd.DataFrame(rows)
    if reps.empty:
        sys.exit("ERRO: a tabela de representantes por raça ficou vazia.")
    return reps.sort_values('Breed').reset_index(drop=True)


def build_group_centers(df_ref_model: pd.DataFrame, group_col: str, pc_cols_model: list[str]):
    rows = []
    for group_name, group in df_ref_model.groupby(group_col, sort=True):
        center_vec = group[pc_cols_model].median(axis=0).to_numpy(dtype=float)
        row = {group_col: group_name}
        for i, col in enumerate(pc_cols_model):
            row[col] = float(center_vec[i])
        rows.append(row)
    return pd.DataFrame(rows)


def compute_axis_ranges(points_df: pd.DataFrame):
    axis = {}
    for coord in ['x', 'y', 'z']:
        vals = points_df[coord].to_numpy(dtype=float)
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        span = max(vmax - vmin, 1.0)
        pad = 0.18 * span
        axis[f'{coord}_range'] = [vmin - pad, vmax + pad]
        axis[f'{coord}_span'] = span
    return axis

def build_points_table(breed_plot_df: pd.DataFrame,
                       embedded_patient: np.ndarray,
                       sample_name: str,
                       palette: dict[str, str]):
    ref_points = breed_plot_df.copy().reset_index(drop=True)
    ref_points['point_type'] = 'reference'
    ref_points['sample_label'] = ref_points['Atlas_Point_Label']
    ref_points['display_name'] = ref_points['Breed']
    ref_points['color'] = ref_points['Display_Group'].map(lambda x: palette.get(x, DEFAULT_CLADE_COLOR))
    ref_points['size'] = np.maximum(6.0, np.sqrt(ref_points['Breed_N'].astype(float)) * 1.9)
    ref_points['line_width'] = 1.0
    ref_points['symbol'] = 'circle'
    ref_points['hover_title'] = ref_points['Breed']
    ref_points['hover_subtitle'] = ref_points['Display_Group']
    ref_points['opacity'] = 0.90

    patient_row = pd.DataFrame([
        {
            'IID': sample_name,
            'Atlas_Point_Type': 'patient',
            'Atlas_Point_Label': sample_name,
            'Breed': sample_name,
            'Clade': 'Paciente',
            'Display_Group': 'Paciente',
            'Breed_N': 1,
            'x': float(embedded_patient[0]),
            'y': float(embedded_patient[1]),
            'z': float(embedded_patient[2]),
            'point_type': 'patient',
            'sample_label': sample_name,
            'display_name': sample_name,
            'color': PETNEX_ORANGE,
            'size': 12,
            'line_width': 3.0,
            'symbol': 'diamond',
            'hover_title': sample_name,
            'hover_subtitle': 'Paciente',
            'opacity': 1.0,
        }
    ])

    points = pd.concat([ref_points, patient_row], ignore_index=True)
    columns = [
        'point_type', 'IID', 'Atlas_Point_Type', 'Atlas_Point_Label', 'Breed', 'Clade', 'Display_Group', 'Breed_N',
        'x', 'y', 'z', 'color', 'size', 'line_width', 'symbol', 'sample_label', 'display_name', 'hover_title',
        'hover_subtitle', 'opacity'
    ]
    return points[columns]

def build_validation_table(validation_breeds: list[str], breed_centers_df: pd.DataFrame, group_centers_df: pd.DataFrame, group_col: str):
    if not validation_breeds:
        return pd.DataFrame()

    breed_centers = breed_centers_df.copy().reset_index(drop=True)
    pc_cols_model = [c for c in breed_centers.columns if c.startswith('__MODEL_PC_')]
    rows = []

    for focal in validation_breeds:
        focal_df = breed_centers[breed_centers['Breed'] == focal]
        if focal_df.empty:
            rows.append({
                'Focal_Breed': focal,
                'Status': 'NOT_FOUND',
                'Neighbor_Rank': np.nan,
                'Neighbor_Breed': np.nan,
                'Neighbor_Display_Group': np.nan,
                'Neighbor_Clade': np.nan,
                'PC_Distance': np.nan,
                'Nearest_Group': np.nan,
                'Nearest_Group_Distance': np.nan,
            })
            continue

        focal_row = focal_df.iloc[0]
        focal_vec = focal_row[pc_cols_model].to_numpy(dtype=float)

        others = breed_centers[breed_centers['Breed'] != focal].copy()
        others['PC_Distance'] = np.linalg.norm(others[pc_cols_model].to_numpy(dtype=float) - focal_vec, axis=1)
        others = others.sort_values('PC_Distance').reset_index(drop=True)

        groups = group_centers_df.copy()
        groups['Group_Distance'] = np.linalg.norm(groups[pc_cols_model].to_numpy(dtype=float) - focal_vec, axis=1)
        groups = groups.sort_values('Group_Distance').reset_index(drop=True)
        nearest_group_name = groups.iloc[0][group_col] if not groups.empty else np.nan
        nearest_group_dist = float(groups.iloc[0]['Group_Distance']) if not groups.empty else np.nan

        for rank, (_, row) in enumerate(others.head(8).iterrows(), start=1):
            rows.append({
                'Focal_Breed': focal,
                'Status': 'OK',
                'Neighbor_Rank': rank,
                'Neighbor_Breed': row['Breed'],
                'Neighbor_Display_Group': row['Display_Group'],
                'Neighbor_Clade': row['Clade'],
                'PC_Distance': float(row['PC_Distance']),
                'Nearest_Group': nearest_group_name,
                'Nearest_Group_Distance': nearest_group_dist,
            })

    return pd.DataFrame(rows)


def build_config(sample_name: str,
                 clade_col: str,
                 display_group_col_used: str,
                 main_points_df: pd.DataFrame,
                 ordered_groups: list[str],
                 group_counts: dict[str, int],
                 closest_clades: list[dict],
                 closest_breeds: list[dict],
                 group_palette: dict[str, str],
                 pc_space_label: str,
                 center_mode: str,
                 perplexity: int,
                 n_breed_points: int,
                 n_breeds: int,
                 proj_neighbors: int):
    axis = compute_axis_ranges(main_points_df)

    center_mode_label = {
        'mean': 'um centro médio por raça',
        'median': 'um centro robusto por raça',
        'medoid': 'um representante medoid por raça',
    }.get(center_mode, 'um ponto por raça')

    return {
        'title': f"Assinatura Genômica 3D — {sample_name.replace('_', ' ')}",
        'subtitle': (
            f"Atlas t-SNE 3D fixo com {center_mode_label}. As listas laterais usam distâncias reais no espaço de {pc_space_label}; "
            "a posição 3D serve para leitura espacial dos grupos, não para preservar distância exata entre todas as raças."
        ),
        'plot_title': 'Mapa 3D de Proximidade Genética (t-SNE 3D)',
        'plot_description': (
            'Gire, aproxime e explore o atlas em três dimensões. Cada ponto representa uma raça no atlas fixo, e o paciente é projetado depois no mapa, '
            'sem recalcular o t-SNE. Use este painel para ler regiões e vizinhanças, não como uma régua geométrica.'
        ),
        'note': (
            f"Proximidade inferencial: '{clade_col}'. Grupo visual: '{display_group_col_used}'. Atlas com {n_breed_points} pontos / {n_breeds} raças / "
            f"perplexity={perplexity}. Projeção do paciente por KNNRegressor com k={proj_neighbors}. Mapa em 3D prioriza separação visual de regiões."
        ),
        'brand': 'petnext',
        'ordered_groups': [
            {
                'name': clean_text(group_name, 'Grupo não informado'),
                'color': group_palette.get(group_name, DEFAULT_CLADE_COLOR),
                'count': int(group_counts.get(group_name, 0)),
            }
            for group_name in ordered_groups
        ],
        'closest_clades': closest_clades[:6],
        'closest_breeds': closest_breeds[:10],
        'x_range': axis['x_range'],
        'y_range': axis['y_range'],
        'z_range': axis['z_range'],
        'camera': {
            'eye': {'x': 1.55, 'y': 1.35, 'z': 1.10},
            'up': {'x': 0, 'y': 0, 'z': 1},
            'center': {'x': 0, 'y': 0, 'z': 0},
        },
        'theme': {
            'bg': BG_LIGHT,
            'card': CARD_WHITE,
            'grid': GRID_LIGHT,
            'text_dark': TEXT_DARK,
            'text_muted': TEXT_MUTED,
            'soft_panel': SOFT_PANEL,
            'patient_color': PETNEX_ORANGE,
            'brand_color': PETNEX_NAVY,
        },
    }


def build_html(points_df: pd.DataFrame, config: dict) -> str:
    points_json = json_for_html(points_df.to_dict(orient='records'))
    config_json = json_for_html(config)

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>PetNex — Assinatura Genômica 3D</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;800&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg-gradient: radial-gradient(circle at 0% 0%, #fdfeff 0%, #eef3f7 100%);
      --accent: #F28A2E;
      --brand-blue: #27496D;
      --glass: rgba(255, 255, 255, 0.7);
      --border: rgba(39, 73, 109, 0.12);
      --shadow: 0 20px 50px rgba(0, 0, 0, 0.05);
      --text-main: #1A2E44;
    }}

    body {{
      margin: 0;
      font-family: 'Plus Jakarta Sans', sans-serif;
      background: var(--bg-gradient);
      color: var(--text-main);
      height: 100vh;
      overflow: hidden;
    }}

    .app-container {{
      display: grid;
      grid-template-columns: 1fr 380px;
      height: 100vh;
    }}

    /* Mapa */
    .map-area {{
      position: relative;
      padding: 20px;
    }}

    #plot {{
      width: 100%;
      height: 100%;
      border-radius: 30px;
      background: var(--glass);
      backdrop-filter: blur(10px);
      border: 1px solid var(--border);
    }}

    /* Painel Lateral */
    .sidebar {{
      background: var(--glass);
      backdrop-filter: blur(20px);
      border-left: 1px solid var(--border);
      padding: 30px;
      display: flex;
      flex-direction: column;
      gap: 25px;
      overflow-y: auto;
    }}

    .header h1 {{
      font-weight: 800;
      font-size: 24px;
      margin: 0;
      letter-spacing: -1px;
      color: var(--brand-blue);
    }}

    .patient-card {{
      background: white;
      padding: 20px;
      border-radius: 20px;
      border: 1px solid var(--accent);
      box-shadow: 0 10px 20px rgba(242, 138, 46, 0.1);
    }}

    .patient-name {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      color: var(--accent);
    }}

    .clade-tag {{
      font-size: 11px;
      text-transform: uppercase;
      background: #fdf2e9;
      padding: 4px 8px;
      border-radius: 6px;
      margin-top: 5px;
      display: inline-block;
    }}

    .section-title {{
      font-size: 13px;
      text-transform: uppercase;
      font-weight: 700;
      color: #8A9BB0;
      letter-spacing: 1px;
      margin-bottom: 15px;
    }}

    .breed-list {{
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}

    .breed-item {{
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 10px;
      background: rgba(255,255,255,0.5);
      border-radius: 12px;
      transition: 0.2s;
    }}

    .breed-item:hover {{
      background: white;
      transform: translateX(5px);
    }}

    .color-dot {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
    }}

    .breed-info b {{ font-size: 14px; }}
    .breed-info p {{ margin: 0; font-size: 12px; color: #6B8193; }}

    .distance {{
      margin-left: auto;
      font-size: 12px;
      font-weight: 600;
      color: var(--brand-blue);
    }}

    .footer-note {{
      margin-top: auto;
      font-size: 11px;
      color: #8A9BB0;
      line-height: 1.5;
    }}
  </style>
</head>
<body>

<div class="app-container">
  <main class="map-area">
    <div id="plot"></div>
  </main>

  <aside class="sidebar">
    <div class="header">
      <div style="font-size: 12px; font-weight: 800; color: var(--accent); margin-bottom: 5px;">PETNEX ANALYTICS</div>
      <h1>Assinatura Genômica</h1>
    </div>

    <div class="patient-card">
      <div class="patient-name" id="patient-name-display"><span>🐾</span> Carregando...</div>
      <div class="clade-tag" id="patient-id-display">ID: ...</div>
    </div>

    <div class="analysis">
      <div class="section-title">Raças mais próximas</div>
      <div class="breed-list" id="closest-breeds"></div>
    </div>

    <div class="analysis">
      <div class="section-title">Clados dominantes</div>
      <div class="breed-list" id="closest-clades"></div>
    </div>

    <div class="footer-note">
      * O mapa 3D utiliza t-SNE para representação espacial de proximidade. Bolhas coloridas indicam a dispersão genética de cada grupo visual.
    </div>
  </aside>
</div>

<script>
const POINTS = {points_json};
const CONFIG = {config_json};

function renderUI() {{
    const patient = POINTS.find(p => p.point_type === "patient");
    
    // Atualiza nome e ID do paciente dinamicamente
    document.getElementById('patient-name-display').innerHTML = `<span>🐾</span> ${{patient.display_name}}`;
    document.getElementById('patient-id-display').innerText = `ID: ${{patient.IID}}`;

    const breedContainer = document.getElementById('closest-breeds');
    CONFIG.closest_breeds.forEach(b => {{
        breedContainer.innerHTML += `
            <div class="breed-item">
                <div class="color-dot" style="background:${{b.color}}"></div>
                <div class="breed-info"><b>${{b.breed}}</b><p>${{b.display_group}}</p></div>
                <div class="distance">${{Math.round(b.distance)}}</div>
            </div>`;
    }});

    const cladeContainer = document.getElementById('closest-clades');
    CONFIG.closest_clades.forEach(c => {{
        cladeContainer.innerHTML += `
            <div class="breed-item">
                <div class="color-dot" style="background:${{c.color}}"></div>
                <div class="breed-info"><b>${{c.name}}</b></div>
                <div class="distance">${{Math.round(c.distance)}}</div>
            </div>`;
    }});
}}

function initPlot() {{
    const traces = [];
    const refPoints = POINTS.filter(p => p.point_type === "reference");
    const patient = POINTS.find(p => p.point_type === "patient");

    // 1. Agrupar por Clado para as bolhas (Alpha Hull)
    const groups = [...new Set(refPoints.map(p => p.Display_Group))];
    
    groups.forEach(g => {{
        const pts = refPoints.filter(p => p.Display_Group === g);
        if (pts.length >= 4) {{
            traces.push({{
                type: 'mesh3d',
                x: pts.map(p => p.x),
                y: pts.map(p => p.y),
                z: pts.map(p => p.z),
                alphahull: 7, 
                opacity: 0.12,
                color: pts[0].color,
                name: g,
                hoverinfo: 'skip'
            }});
        }}
    }});

    // 2. Pontos das raças (agora exibindo Raça, Grupo e Clado no hover)
    traces.push({{
        type: 'scatter3d',
        mode: 'markers',
        x: refPoints.map(p => p.x),
        y: refPoints.map(p => p.y),
        z: refPoints.map(p => p.z),
        customdata: refPoints.map(p => [p.Breed, p.Display_Group, p.Clade]),
        marker: {{
            size: 5,
            color: refPoints.map(p => p.color),
            opacity: 0.9,
            line: {{ color: 'rgba(255,255,255,0.7)', width: 1 }}
        }},
        hovertemplate: '<b>Raça: %{{customdata[0]}}</b><br>Grupo: %{{customdata[1]}}<br>Clado: %{{customdata[2]}}<extra></extra>'
    }});

    // 3. Destaque do Paciente
    traces.push({{
        type: 'scatter3d',
        mode: 'markers',
        x: [patient.x],
        y: [patient.y],
        z: [patient.z],
        customdata: [[patient.display_name]],
        marker: {{
            size: 14,
            color: '#F28A2E',
            symbol: 'diamond',
            line: {{ color: 'white', width: 2 }}
        }},
        name: patient.display_name,
        hovertemplate: '<b>PACIENTE: %{{customdata[0]}}</b><extra></extra>'
    }});

    const layout = {{
        showlegend: false,
        margin: {{l:0, r:0, b:0, t:0}},
        paper_bgcolor: 'rgba(0,0,0,0)',
        hoverlabel: {{
            bgcolor: '#FFFFFF',
            bordercolor: 'rgba(39,73,109,0.15)',
            font: {{ family: '"Plus Jakarta Sans", sans-serif', size: 13, color: '#1A2E44' }}
        }},
        scene: {{
            xaxis: {{ visible: false }},
            yaxis: {{ visible: false }},
            zaxis: {{ visible: false }},
            camera: {{ eye: {{x: 1.8, y: 1.8, z: 1.2}} }},
            aspectmode: 'data'
        }}
    }};

    Plotly.newPlot('plot', traces, layout, {{responsive: true, displayModeBar: false}});
}}

renderUI();
initPlot();
</script>
</body>
</html>"""

    return (
        template
        .replace("__TITLE__", html.escape(config["title"]))
        .replace("__POINTS_JSON__", points_json)
        .replace("__CONFIG_JSON__", config_json)
        .replace("__BRAND_COLOR__", config["theme"]["brand_color"])
        .replace("__PATIENT_COLOR__", config["theme"]["patient_color"])
        .replace("__BLUE_COLOR__", PETNEX_BLUE)
    )

def main():
    parser = argparse.ArgumentParser(
        description='Exporta um atlas t-SNE 3D fixo, limpo e estável, com um representante por raça e projeção out-of-sample do paciente.'
    )
    parser.add_argument('--sscore', required=True, help='Caminho do arquivo .sscore do paciente')
    parser.add_argument('--sample', required=True, help='Nome da amostra/paciente')
    parser.add_argument('--out_html', required=True, help='Caminho de saída do HTML interativo')
    parser.add_argument('--out_tsv', default=None, help='TSV auxiliar com os pontos')
    parser.add_argument('--out_json', default=None, help='JSON auxiliar com layout/configuração')
    parser.add_argument('--out_validation_tsv', default=None, help='TSV auxiliar com checagem manual de raças críticas')
    parser.add_argument('--ref_sscore', default='/data/ANCESTRY/ANCESTRY_V7/03_pca_space/v3_150k_baseline.sscore', help=argparse.SUPPRESS)
    parser.add_argument('--meta', default='/data/ANCESTRY/ANCESTRY_V7/02_metadata/merged_metadata_V9.tsv', help=argparse.SUPPRESS)
    parser.add_argument('--clade_col', default='Parker_Clade_NEW', choices=['Report_Clade', 'ML_Clade', 'Parker_Clade_NEW'], help='Coluna inferencial usada para proximidade real')
    parser.add_argument('--display_group_col', default=None, help='Coluna visual usada para cor/legenda. Se omitida, usa --clade_col')
    parser.add_argument('--display_group_override_tsv', default=None, help='TSV opcional com colunas Breed e Display_Group para sobrescrever o grupo visual por raça')
    parser.add_argument('--pc_space_mode', default='raw', choices=['raw', 'zscore'], help='Modo do espaço de PCs para mapa/proximidade')
    parser.add_argument('--center_mode', default='median', choices=['mean', 'median', 'medoid'], help='Como resumir cada raça no atlas fixo')
    parser.add_argument('--min_breed_n', type=int, default=1, help='Descarta raças com menos de N indivíduos na referência')
    parser.add_argument('--tsne_perplexity', type=int, default=15, help='Perplexity alvo do t-SNE; o script ajusta se necessário')
    parser.add_argument('--proj_neighbors', type=int, default=8, help='Número de vizinhos do modelo de projeção KNN sobre os centros raciais')
    parser.add_argument('--random_state', type=int, default=42, help='Seed do t-SNE e da projeção')
    parser.add_argument('--validation_breeds', default='Golden Retriever,Labrador Retriever,Chesapeake Bay Retriever,Flat-Coated Retriever,Curly-Coated Retriever,Newfoundland,Nova Scotia Duck Tolling Retriever', help='Lista separada por vírgula de raças para checagem manual')
    args = parser.parse_args()

    print(f'🧬 Gerando atlas t-SNE 3D fixo limpo para: {args.sample}...')

    out_html = Path(args.out_html)
    out_tsv, out_json, out_validation_tsv = derive_output_paths(out_html, args.out_tsv, args.out_json, args.out_validation_tsv)

    df_pat, pc_cols = load_sscore(args.sscore)
    if df_pat.shape[0] != 1:
        sys.exit('ERRO: o arquivo .sscore do paciente deve conter exatamente uma linha de amostra.')

    df_ref, ref_pc_cols = load_sscore(args.ref_sscore)
    missing_pc = [c for c in pc_cols if c not in ref_pc_cols]
    if missing_pc:
        sys.exit(f'ERRO: as PCs abaixo não foram encontradas no arquivo de referência: {missing_pc}')

    meta = load_metadata(
        meta_path=args.meta,
        clade_col=args.clade_col,
        display_group_col=args.display_group_col,
        override_tsv=args.display_group_override_tsv,
    )

    df_ref = df_ref.merge(meta[['IID', 'Breed', 'Clade', 'Display_Group']], on='IID', how='inner')
    if df_ref.empty:
        sys.exit('ERRO: nenhuma amostra de referência pôde ser associada ao metadata via IID.')

    df_ref = df_ref.dropna(subset=['Breed', 'Clade', 'Display_Group']).copy().reset_index(drop=True)
    if df_ref.empty:
        sys.exit('ERRO: após remover linhas sem Breed/Clade/Display_Group, a referência ficou vazia.')

    X_ref_model, X_pat_model, pc_space_label = transform_pc_space(df_ref, df_pat, pc_cols, args.pc_space_mode)
    pc_cols_model = [f'__MODEL_PC_{i + 1}' for i in range(len(pc_cols))]
    df_ref_model = df_ref.copy().reset_index(drop=True)
    df_ref_model[pc_cols_model] = X_ref_model

    breed_centers = build_breed_representatives(
        df_ref_model=df_ref_model,
        pc_cols_model=pc_cols_model,
        center_mode=args.center_mode,
        min_breed_n=args.min_breed_n,
    )

    X_breed = breed_centers[pc_cols_model].to_numpy(dtype=float)
    n_breeds = X_breed.shape[0]
    if n_breeds <= 3:
        sys.exit('ERRO: há poucas raças após a filtragem para construir um t-SNE estável.')

    perplexity = int(min(args.tsne_perplexity, max(2, n_breeds - 1)))
    if perplexity < 5 and n_breeds >= 6:
        perplexity = 5

    tsne = TSNE(
        n_components=3,
        perplexity=perplexity,
        init='pca',
        random_state=args.random_state,
        learning_rate='auto',
    )
    tsne_ref = tsne.fit_transform(X_breed)

    proj_neighbors = min(max(2, args.proj_neighbors), n_breeds)
    projector = KNeighborsRegressor(n_neighbors=proj_neighbors, weights='distance')
    projector.fit(X_breed, tsne_ref)
    tsne_pat = projector.predict(X_pat_model)[0]

    breed_plot_df = breed_centers[['IID', 'Atlas_Point_Type', 'Atlas_Point_Label', 'Breed', 'Clade', 'Display_Group', 'Breed_N']].copy()
    breed_plot_df['x'] = tsne_ref[:, 0]
    breed_plot_df['y'] = tsne_ref[:, 1]
    breed_plot_df['z'] = tsne_ref[:, 2]

    display_group_palette = build_clade_palette(breed_plot_df['Display_Group'].values)

    breed_centers = breed_centers.copy().reset_index(drop=True)
    breed_centers['dist_to_patient'] = np.linalg.norm(
        breed_centers[pc_cols_model].to_numpy(dtype=float) - X_pat_model[0], axis=1
    )
    breed_centers = breed_centers.sort_values('dist_to_patient').reset_index(drop=True)
    closest_breeds = [
        {
            'breed': clean_text(row['Breed']),
            'display_group': clean_text(row['Display_Group'], 'Grupo não informado'),
            'clade': clean_text(row['Clade'], 'Clado não informado'),
            'distance': float(row['dist_to_patient']),
            'color': display_group_palette.get(row['Display_Group'], DEFAULT_CLADE_COLOR),
        }
        for _, row in breed_centers.head(10).iterrows()
    ]

    clade_centers = build_group_centers(df_ref_model, 'Clade', pc_cols_model)
    clade_centers['dist_to_patient'] = np.linalg.norm(
        clade_centers[pc_cols_model].to_numpy(dtype=float) - X_pat_model[0], axis=1
    )
    clade_centers = clade_centers.sort_values('dist_to_patient').reset_index(drop=True)
    closest_clades = [
        {
            'name': clean_text(row['Clade'], 'Clado não informado'),
            'distance': float(row['dist_to_patient']),
            'color': PETNEX_BLUE,
        }
        for _, row in clade_centers.head(6).iterrows()
    ]

    group_counts = (
        df_ref_model.groupby('Display_Group')['Breed']
        .nunique()
        .sort_values(ascending=False)
        .to_dict()
    )
    ordered_groups = list(group_counts.keys())

    points_df = build_points_table(
        breed_plot_df=breed_plot_df,
        embedded_patient=tsne_pat,
        sample_name=args.sample,
        palette=display_group_palette,
    )

    display_group_col_used = args.display_group_col if (args.display_group_col and args.display_group_col in meta.columns) else args.clade_col
    if args.display_group_override_tsv:
        display_group_col_used = f"{display_group_col_used} + overrides"

    config = build_config(
        sample_name=args.sample,
        clade_col=args.clade_col,
        display_group_col_used=display_group_col_used,
        main_points_df=points_df,
        ordered_groups=ordered_groups,
        group_counts=group_counts,
        closest_clades=closest_clades,
        closest_breeds=closest_breeds,
        group_palette=display_group_palette,
        pc_space_label=pc_space_label,
        center_mode=args.center_mode,
        perplexity=perplexity,
        n_breed_points=n_breeds,
        n_breeds=int(df_ref_model['Breed'].nunique()),
        proj_neighbors=proj_neighbors,
    )

    validation_df = build_validation_table(
        validation_breeds=parse_validation_breeds(args.validation_breeds),
        breed_centers_df=breed_centers,
        group_centers_df=clade_centers,
        group_col='Clade',
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_validation_tsv.parent.mkdir(parents=True, exist_ok=True)

    points_df.to_csv(out_tsv, sep='\t', index=False)
    out_json.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    out_html.write_text(build_html(points_df, config), encoding='utf-8')
    validation_df.to_csv(out_validation_tsv, sep='\t', index=False)

    print(f'✅ HTML salvo em: {out_html}')
    print(f'✅ TSV salvo em: {out_tsv}')
    print(f'✅ JSON salvo em: {out_json}')
    print(f'✅ Validação salva em: {out_validation_tsv}')
    print(
        f'ℹ️ Atlas fixo limpo 3D: {n_breeds} pontos / {df_ref_model["Breed"].nunique()} raças / '
        f'center_mode={args.center_mode} / pc_space_mode={args.pc_space_mode} / perplexity={perplexity} / projeção KNN k={proj_neighbors}'
    )


if __name__ == '__main__':
    main()
