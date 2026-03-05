import dash
import dash_bootstrap_components as dbc
from dash import dcc, html, Input, Output, State
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
import umap
import json
import requests
from PIL import Image
import io
import base64
from sklearn.decomposition import PCA

# --- Load Configuration ---
with open('config2.json', 'r') as f:
    config = json.load(f)

# --- Load Data ---
embeddings = np.load(config['embed_filename'])
metadata = pd.read_csv(config['filename'])
assert embeddings.shape[0] == len(metadata)

# Feature dims & names
feature_dims = [feat['dim'] for feat in config['features'].values()]
feature_names = list(config['features'].keys())
embed_size = config['embedding_size']

# Load preprocessed image cache
with open(config['img_cache'], 'r') as f:
    image_cache = json.load(f)

# --- Compute UMAP embeddings once ---
# concept_umap = umap.UMAP(
#     n_components=2,
#     n_neighbors=20,
#     min_dist=0.99,
#     # random_state=42,
#     # init='pca'
# )
concept_umap = PCA(n_components=2)
concept_umap_results = concept_umap.fit_transform(embeddings[:, feature_dims])

# all_umap = umap.UMAP(
#     n_components=2,
#     n_neighbors=20,
#     min_dist=0.99,
#     # random_state=42,
#     # init='pca'
# )
all_umap = PCA(n_components=2)
all_umap_results = all_umap.fit_transform(embeddings)

# --- Precompute feature direction vectors in UMAP space ---
concept_feature_vectors = []
for dim in feature_dims:
    unit = np.zeros(len(feature_dims))
    unit[dim] = 1
    vec2d = concept_umap.transform(unit.reshape(1, -1))
    concept_feature_vectors.append(vec2d[0])

all_feature_vectors = []
for dim in feature_dims:
    unit = np.zeros(embed_size)
    unit[dim] = 1
    vec2d = all_umap.transform(unit.reshape(1, -1))
    all_feature_vectors.append(vec2d[0])

# --- Dash App Setup ---
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title=config['dataset_name'],
    suppress_callback_exceptions=True
)

app.layout = dbc.Container(fluid=True, style={"backgroundColor": "#F8F9FA"}, children=[
    dbc.Row(dbc.Col(html.H1(config['dataset_name'],
                            className="text-center text-primary my-4",
                            style={"fontFamily": "Arial, sans-serif"}))),
    dbc.Row([
        # Sidebar
        dbc.Col(
            dbc.Card(dbc.CardBody([
                html.H5("Controls", className="card-title"),
                html.Label("Visualization Mode", className="mt-3"),
                dcc.RadioItems(
                    id="vis-mode",
                    options=[
                        {'label': 'Direct Dimensions', 'value': 'direct'},
                        {'label': 'Concept Axes (UMAP)', 'value': 'concept'},
                        {'label': 'Remaining Dimensions (UMAP)', 'value': 'remaining'}
                    ],
                    value='direct', className="mb-3"
                ),
                html.Label("X-Axis", className="mt-3"),
                dcc.Dropdown(id="x-axis", clearable=False),
                html.Label("Y-Axis", className="mt-3"),
                dcc.Dropdown(id="y-axis", clearable=False),
                html.Label("Display Mode", className="mt-3"),
                dcc.RadioItems(
                    id="display-mode",
                    options=[
                        {'label': 'Images', 'value': 'images'},
                        {'label': 'Colored Points', 'value': 'colored'}
                    ],
                    value='colored', className="mb-3"
                ),
                html.Label("Color by", className="mt-3"),
                dcc.Dropdown(
                    id="color-column",
                    options=[{"label": c, "value": c} for c in config["vis_columns"]],
                    value=config["vis_columns"][0],
                    clearable=False
                ),
                html.Label("Year range", className="mt-3"),
                dbc.Row([
                    dbc.Col([
                        dbc.Input(
                            id="year-start",
                            type="number",
                            min=int(metadata.year.min()),
                            max=int(metadata.year.max()),
                            value=int(metadata.year.min()),
                            className="mb-2"
                        ),
                        html.Label("Start Year", className="text-muted small")
                    ], width=6),
                    dbc.Col([
                        dbc.Input(
                            id="year-end",
                            type="number",
                    min=int(metadata.year.min()),
                    max=int(metadata.year.max()),
                            value=int(metadata.year.max()),
                            className="mb-2"
                        ),
                        html.Label("End Year", className="text-muted small")
                    ], width=6)
                ]),
            ]), style={"height": "90vh", "overflowY": "auto", "borderRadius": "10px"}),
            width=3
        ),
        # Main Content
        dbc.Col([
            # Graph Card
            dbc.Card([
                dbc.CardBody(
                    dcc.Graph(id="embedding-scatter",
                              config={"displayModeBar": True,
                                      "modeBarButtonsToRemove": ["toImage"]}),
                ),
                # Info Display
                dbc.CardFooter([
                    html.Div(id="info-content", className="mt-2")
                ])
            ], style={"borderRadius": "10px"})
        ], width=9)
    ], className="g-4 mb-4")
])

# --- Callbacks to populate axis dropdowns ---
@app.callback(
    [Output("x-axis", "options"), Output("y-axis", "options")],
    Input("vis-mode", "value")
)
def update_axis_options(vis_mode):
    if vis_mode == 'direct':
        opts = [{"label": "{name} (Dim {dim})".format(name=name, dim=dim['dim']), "value": name} 
                for name, dim in config['features'].items()]
    else:
        opts = [{"label": "Axis 1", "value": "Axis 1"}, {"label": "Axis 2", "value": "Axis 2"}]
    return opts, opts

@app.callback(
    [Output("x-axis", "value"), Output("y-axis", "value")],
    [Input("vis-mode", "value"), Input("x-axis", "options"), Input("y-axis", "options")]
)
def set_axis_defaults(vis_mode, x_opts, y_opts):
    return x_opts[0]['value'], y_opts[1]['value']

# --- Unified update callback ---
@app.callback(
    [Output("embedding-scatter", "figure"),
     Output("info-content", "children"),
     Output("info-content", "style")],
    [Input("x-axis", "value"),
     Input("y-axis", "value"),
     Input("color-column", "value"),
     Input("year-start", "value"),
     Input("year-end", "value"),
     Input("display-mode", "value"),
     Input("vis-mode", "value"),
     Input("embedding-scatter", "clickData")]
)
def update_embedding_scatter(x_dim, y_dim, color_col, year_start, year_end,
                             display_mode, vis_mode, click_data):

    mask = metadata.year.between(year_start, year_end)
    df = metadata.loc[mask].reset_index(drop=True)

    if vis_mode == 'direct':
        x_idx = config['features'][x_dim]['dim']
        y_idx = config['features'][y_dim]['dim']
        coords = embeddings[mask][:, [x_idx, y_idx]]
        x_lbl, y_lbl = f"{x_dim} (Dim {x_idx})", f"{y_dim} (Dim {y_idx})"
    elif vis_mode == 'concept':
        coords = concept_umap_results[mask]
        x_lbl, y_lbl = "Concept Axis 1", "Concept Axis 2"
    else:
        coords = all_umap_results[mask]
        x_lbl, y_lbl = "UMAP Axis 1", "UMAP Axis 2"

    fig = go.Figure()

    if vis_mode in ('concept', 'remaining'):
        vectors = concept_feature_vectors if vis_mode == 'concept' else all_feature_vectors
        for name, (vx, vy) in zip(feature_names, vectors):
            # Calculate angle in degrees (0-360) for the arrow
            angle = np.degrees(np.arctan2(vx, vy))  # Switched vx and vy
            fig.add_trace(go.Scatter(
                x=[0, vx], y=[0, vy],
                mode='lines', name=name,
                line=dict(width=2)
            ))
            # Add arrow at the end point
            fig.add_trace(go.Scatter(
                x=[vx], y=[vy],
                mode='markers', name=name,
                marker=dict(
                    symbol='arrow',
                    size=15,
                    angle=angle,
                    color='rgba(0, 0, 0, 1)',  # Match line color
                    line=dict(width=0)  # Remove outline
                ),
                showlegend=False
            ))

    if display_mode == 'images':
        # Filter valid image indices
        valid_indices = [idx for idx in df.index if str(idx) in image_cache]
        df_valid = df.loc[valid_indices].reset_index(drop=True)
        coords_valid = coords[valid_indices]

        fig.update_layout(images=[
            dict(
                source=image_cache[str(idx)],
                x=coords_valid[i, 0],
                y=coords_valid[i, 1],
                xref="x",
                yref="y",
                sizex=0.1 if vis_mode == 'direct' else 0.5,
                sizey=0.1 if vis_mode == 'direct' else 0.5,
                xanchor="center",
                yanchor="middle",
                layer="above"
            ) for i, idx in enumerate(valid_indices)
        ])

        fig.add_trace(go.Scatter(
            x=coords_valid[:, 0], y=coords_valid[:, 1],
            mode='markers',
            marker=dict(size=8, opacity=0),
            customdata=df_valid[config['info_columns']].values,
            # hovertemplate='<br>'.join(
            #     f'<b>{c}:</b> %{{customdata[{i}]}}'
            #     for i, c in enumerate(config['info_columns'])
            # )
        ))
    else:
        if df[color_col].dtype == 'object' or df[color_col].dtype.name == 'category':
            unique_vals = df[color_col].unique()
            color_scale = px.colors.qualitative.Safe
            for idx, val in enumerate(unique_vals):
                df_subset = df[df[color_col] == val]
                coords_subset = coords[df[color_col] == val]
                fig.add_trace(go.Scatter(
                    x=coords_subset[:, 0], y=coords_subset[:, 1],
                    mode='markers',
                    marker=dict(size=8, opacity=0.8, color=color_scale[idx % len(color_scale)]),
                    name=str(val),
                    customdata=df_subset[config['info_columns']].values,
                    # hovertemplate='<br>'.join(
                    #     f'<b>{c}:</b> %{{customdata[{i}]}}'
                    #     for i, c in enumerate(config['info_columns'])
                    # )
                ))
        else:
            fig.add_trace(go.Scatter(
                x=coords[:, 0], y=coords[:, 1], mode='markers',
                marker=dict(size=8, opacity=0.8, color=df[color_col], colorscale='Viridis', colorbar=dict(title=color_col)),
                customdata=df[config['info_columns']].values,
                # hovertemplate='<br>'.join(
                #     f'<b>{c}:</b> %{{customdata[{i}]}}'
                #     for i, c in enumerate(config['info_columns'])
                # )
            ))

    fig.update_layout(
        template='plotly_white',
        xaxis_title=x_lbl, yaxis_title=y_lbl,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(showticklabels=False),
        yaxis=dict(showticklabels=False),
        hovermode='closest',
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        ),
        autosize=True,
        scene=dict(aspectratio=dict(x=1, y=1))
    )

    if click_data:
        idx = click_data['points'][0]['pointIndex']
        point_info = df.iloc[idx]
        info_content = html.Div([
            html.P(f"{c}: {point_info[c]}") for c in config['info_columns']
        ])
        info_style = {"display": "block"}
    else:
        info_content = html.Div("Click a point to see details")
        info_style = {"display": "none"}

    return fig, info_content, info_style



if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=8050)
