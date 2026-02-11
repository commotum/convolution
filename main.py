from __future__ import annotations

import ast
import base64
import io
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html
from dash.exceptions import PreventUpdate
from plotly.subplots import make_subplots

DEFAULT_N_MIN = -12
DEFAULT_N_MAX = 12
MAX_DOMAIN_SAMPLES = 801
PLAY_INTERVAL_MS = 650

COLOR_X = "#1F77B4"
COLOR_H = "#D62728"
COLOR_Y = "#2CA02C"
COLOR_FLIP = "#9467BD"
COLOR_SHIFT = "#FF7F0E"
COLOR_PRODUCT = "#17BECF"
COLOR_CUMSUM = "#8C564B"
COLOR_PRODUCT_POS = "#2E8B57"
COLOR_PRODUCT_NEG = "#C0392B"

SOURCE_OPTIONS = [
    {"label": "Expression", "value": "expression"},
    {"label": "Sinusoid", "value": "sinusoid"},
    {"label": "CSV Upload", "value": "csv"},
]

BIN_OPS = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    ast.Pow: np.power,
}

UNARY_OPS = {
    ast.UAdd: lambda value: value,
    ast.USub: np.negative,
}

CONSTANTS = {
    "pi": np.pi,
    "e": np.e,
}


def unit_step(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return (arr >= 0).astype(float)


def delta(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return np.isclose(arr, 0.0).astype(float)


FUNCTIONS = {
    "u": unit_step,
    "delta": delta,
    "sin": np.sin,
    "cos": np.cos,
    "exp": np.exp,
    "abs": np.abs,
    "sqrt": np.sqrt,
}


def make_empty_figure(title: str, message: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white",
        title=title,
        height=260,
        margin={"l": 45, "r": 20, "t": 45, "b": 40},
    )
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 13},
    )
    return fig


def stem_lines(axis: np.ndarray, values: np.ndarray) -> tuple[list[float | None], list[float | None]]:
    x_line: list[float | None] = []
    y_line: list[float | None] = []
    for n_idx, y_idx in zip(axis, values):
        x_line.extend([float(n_idx), float(n_idx), None])
        y_line.extend([0.0, float(y_idx), None])
    return x_line, y_line


def add_stem(
    fig: go.Figure,
    axis: np.ndarray,
    values: np.ndarray,
    name: str,
    color: str,
    row: int | None = None,
    col: int | None = None,
    opacity: float = 1.0,
    showlegend: bool = True,
) -> None:
    x_line, y_line = stem_lines(axis, values)
    line_trace = go.Scatter(
        x=x_line,
        y=y_line,
        mode="lines",
        line={"color": color, "width": 2},
        name=name,
        opacity=opacity,
        showlegend=showlegend,
    )
    marker_trace = go.Scatter(
        x=axis,
        y=values,
        mode="markers",
        marker={"color": color, "size": 7},
        name=name,
        opacity=opacity,
        showlegend=False,
    )
    if row is None:
        fig.add_trace(line_trace)
        fig.add_trace(marker_trace)
    else:
        fig.add_trace(line_trace, row=row, col=col)
        fig.add_trace(marker_trace, row=row, col=col)


def sequence_figure(
    axis: np.ndarray,
    values: np.ndarray,
    title: str,
    color: str,
    highlight_n: int | None = None,
) -> go.Figure:
    fig = go.Figure()
    add_stem(fig, axis, values, title, color)
    fig.add_hline(y=0.0, line={"color": "#777", "width": 1})
    if highlight_n is not None and int(axis[0]) <= highlight_n <= int(axis[-1]):
        idx = highlight_n - int(axis[0])
        y_value = float(values[idx])
        fig.add_vline(x=highlight_n, line={"color": "#E74C3C", "dash": "dash"})
        fig.add_trace(
            go.Scatter(
                x=[highlight_n],
                y=[y_value],
                mode="markers",
                marker={"color": "#E74C3C", "size": 11, "symbol": "diamond"},
                name=f"n={highlight_n}",
                showlegend=False,
            )
        )
    fig.update_layout(
        template="plotly_white",
        title=title,
        height=250,
        margin={"l": 45, "r": 20, "t": 45, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    fig.update_xaxes(title_text="n", dtick=1)
    fig.update_yaxes(title_text="Amplitude")
    return fig


def sanitize_expression(expression: str) -> str:
    raw = (expression or "").strip()
    if not raw:
        raise ValueError("Expression is empty.")
    if "=" in raw:
        raw = raw.split("=", maxsplit=1)[1].strip()
    raw = raw.replace("δ", "delta")
    raw = raw.replace("^", "**")
    raw = re.sub(r"\bstep\s*\(", "u(", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\bdirac\s*\(", "delta(", raw, flags=re.IGNORECASE)
    raw = raw.replace("[", "(").replace("]", ")")
    # Allow implicit multiplication for adjacent grouped terms, e.g. (n-3)(u(n-4)-u(n-8)).
    raw = re.sub(r"(?<=\))\s*(?=\()", "*", raw)
    if not raw:
        raise ValueError("Expression is empty after preprocessing.")
    return raw


def evaluate_ast(node: ast.AST, n_axis: np.ndarray) -> np.ndarray | float:
    if isinstance(node, ast.Expression):
        return evaluate_ast(node.body, n_axis)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError("Only numeric constants are allowed.")
    if isinstance(node, ast.Name):
        if node.id == "n":
            return n_axis.astype(float)
        if node.id in CONSTANTS:
            return float(CONSTANTS[node.id])
        raise ValueError(f"Unsupported name '{node.id}'.")
    if isinstance(node, ast.BinOp):
        op = BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError("Unsupported binary operator.")
        left = evaluate_ast(node.left, n_axis)
        right = evaluate_ast(node.right, n_axis)
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        op = UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("Unsupported unary operator.")
        operand = evaluate_ast(node.operand, n_axis)
        return op(operand)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct function calls are allowed.")
        func_name = node.func.id
        func = FUNCTIONS.get(func_name)
        if func is None:
            raise ValueError(f"Unsupported function '{func_name}'.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")
        args = [evaluate_ast(arg, n_axis) for arg in node.args]
        try:
            return func(*args)
        except TypeError as exc:
            raise ValueError(f"Invalid arguments for '{func_name}'.") from exc
    raise ValueError(f"Unsupported syntax element: {type(node).__name__}.")


def evaluate_expression(expression: str, n_axis: np.ndarray) -> np.ndarray:
    cleaned = sanitize_expression(expression)
    try:
        parsed = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {cleaned}") from exc
    result = evaluate_ast(parsed, n_axis)
    result_array = np.asarray(result, dtype=float)
    if result_array.ndim == 0:
        return np.full(n_axis.shape, float(result_array), dtype=float)
    if result_array.shape != n_axis.shape:
        if result_array.size == 1:
            return np.full(n_axis.shape, float(result_array.flat[0]), dtype=float)
        raise ValueError("Expression did not produce one value per n.")
    return result_array


def build_domain(n_min: int, n_max: int) -> np.ndarray:
    if n_min >= n_max:
        raise ValueError("n_min must be smaller than n_max.")
    sample_count = (n_max - n_min) + 1
    if sample_count > MAX_DOMAIN_SAMPLES:
        raise ValueError(
            f"Domain is too large ({sample_count} samples). Limit is {MAX_DOMAIN_SAMPLES}."
        )
    return np.arange(n_min, n_max + 1, dtype=int)


def sample_on_axis(axis: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    out = np.zeros(query.shape, dtype=float)
    start = int(axis[0])
    idx = query - start
    valid = (idx >= 0) & (idx < len(values))
    out[valid] = values[idx[valid]]
    return out


def parse_csv_signal(contents: str | None) -> tuple[np.ndarray, np.ndarray]:
    if not contents:
        raise ValueError("CSV mode selected but no file is uploaded.")
    if "," not in contents:
        raise ValueError("Upload payload is malformed.")
    _, encoded = contents.split(",", maxsplit=1)
    decoded = base64.b64decode(encoded)
    text = decoded.decode("utf-8", errors="replace")
    frame = pd.read_csv(io.StringIO(text), comment="#", header=None)
    if frame.empty:
        raise ValueError("CSV is empty.")

    if frame.shape[1] == 1:
        values = pd.to_numeric(frame.iloc[:, 0], errors="coerce").dropna()
        if values.empty:
            raise ValueError("CSV contains no numeric values.")
        axis = np.arange(0, len(values), dtype=int)
        return axis, values.to_numpy(dtype=float)

    n_raw = pd.to_numeric(frame.iloc[:, 0], errors="coerce")
    v_raw = pd.to_numeric(frame.iloc[:, 1], errors="coerce")
    mask = (~n_raw.isna()) & (~v_raw.isna())
    if not mask.any():
        raise ValueError("CSV needs at least one numeric (n, value) row.")
    n_values = np.rint(n_raw[mask].to_numpy(dtype=float)).astype(int)
    y_values = v_raw[mask].to_numpy(dtype=float)

    grouped = pd.Series(y_values, index=n_values).groupby(level=0).sum().sort_index()
    axis = np.arange(grouped.index.min(), grouped.index.max() + 1, dtype=int)
    values = np.zeros(axis.shape, dtype=float)
    values[grouped.index.to_numpy() - axis[0]] = grouped.to_numpy(dtype=float)
    return axis, values


def build_signal(
    source: str,
    expression: str,
    amp: float | None,
    freq: float | None,
    phase: float | None,
    csv_contents: str | None,
    domain_axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    if source == "expression":
        values = evaluate_expression(expression, domain_axis)
        return domain_axis, values, f"expression: {sanitize_expression(expression)}"

    if source == "sinusoid":
        a = float(1.0 if amp is None else amp)
        f = float(0.10 if freq is None else freq)
        p = float(0.0 if phase is None else phase)
        values = a * np.sin((2.0 * np.pi * f * domain_axis) + p)
        return domain_axis, values, f"sinusoid: {a:.3g} * sin(2π*{f:.3g}*n + {p:.3g})"

    if source == "csv":
        axis, values = parse_csv_signal(csv_contents)
        return axis, values, f"csv: n=[{int(axis[0])}, {int(axis[-1])}] ({len(axis)} samples)"

    raise ValueError(f"Unknown signal source: {source}")


def convolve_signals(
    x_axis: np.ndarray, x_values: np.ndarray, h_axis: np.ndarray, h_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y_values = np.convolve(x_values, h_values, mode="full")
    y_axis = np.arange(
        int(x_axis[0]) + int(h_axis[0]),
        int(x_axis[-1]) + int(h_axis[-1]) + 1,
        dtype=int,
    )
    return y_axis, y_values


def build_slider_marks(axis: np.ndarray) -> dict[int, str]:
    if axis.size == 0:
        return {0: "0"}
    left = int(axis[0])
    right = int(axis[-1])
    if left == right:
        return {left: str(left)}
    span = right - left
    tick_step = max(1, int(math.ceil(span / 8)))
    marks = {value: str(value) for value in range(left, right + 1, tick_step)}
    if right not in marks:
        marks[right] = str(right)
    return marks


def clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(upper, value))


def build_intermediate_figure(data: dict[str, Any], n0: int) -> tuple[go.Figure, str]:
    x_axis = np.asarray(data["x_axis"], dtype=int)
    x_values = np.asarray(data["x_values"], dtype=float)
    h_axis = np.asarray(data["h_axis"], dtype=int)
    h_values = np.asarray(data["h_values"], dtype=float)
    y_axis = np.asarray(data["y_axis"], dtype=int)
    y_values = np.asarray(data["y_values"], dtype=float)

    m_min = min(int(x_axis[0]), -int(h_axis[-1]), n0 - int(h_axis[-1]))
    m_max = max(int(x_axis[-1]), -int(h_axis[0]), n0 - int(h_axis[0]))
    m_axis = np.arange(m_min, m_max + 1, dtype=int)

    x_m = sample_on_axis(x_axis, x_values, m_axis)
    h_flip = sample_on_axis(h_axis, h_values, -m_axis)
    h_shift = sample_on_axis(h_axis, h_values, n0 - m_axis)
    product = x_m * h_shift
    eps = 1e-10
    overlap_mask = (np.abs(x_m) > eps) & (np.abs(h_shift) > eps)
    if np.any(overlap_mask):
        overlap_axis = m_axis[overlap_mask]
        focus_left = int(overlap_axis[0]) - 1
        focus_right = int(overlap_axis[-1]) + 1
    else:
        focus_left = int(m_axis[0])
        focus_right = int(m_axis[-1])

    term_mask = np.abs(product) > eps
    if not np.any(term_mask):
        term_mask = overlap_mask
    term_axis = m_axis[term_mask]
    term_product = product[term_mask]
    if term_axis.size == 0:
        term_axis = np.asarray([int(m_axis[0])], dtype=int)
        term_product = np.asarray([0.0], dtype=float)
    cumulative_terms = np.cumsum(term_product)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.10,
        subplot_titles=(
            f"Step 1: Align x[m] with shifted h[{n0}-m] (flip shown faintly as h[-m])",
            "Step 2: Pointwise Contributions x[m]h[n-m] (green +, red -)",
            "Step 3: Running Sum of Contributions",
        ),
    )
    add_stem(fig, m_axis, x_m, "x[m]", COLOR_X, row=1, col=1)
    add_stem(fig, m_axis, h_flip, "h[-m]", COLOR_FLIP, row=1, col=1, opacity=0.35)
    add_stem(fig, m_axis, h_shift, f"h[{n0}-m]", COLOR_SHIFT, row=1, col=1)
    fig.add_vrect(
        x0=focus_left - 0.5,
        x1=focus_right + 0.5,
        fillcolor="rgba(255, 193, 7, 0.10)",
        line_width=0,
        row=1,
        col=1,
    )

    positive_terms = np.where(term_product > 0.0, term_product, 0.0)
    negative_terms = np.where(term_product < 0.0, term_product, 0.0)
    fig.add_trace(
        go.Bar(
            x=term_axis,
            y=positive_terms,
            name="positive terms",
            marker_color=COLOR_PRODUCT_POS,
            opacity=0.95,
            hovertemplate="m=%{x}<br>x[m]h[n-m]=%{y:.4g}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=term_axis,
            y=negative_terms,
            name="negative terms",
            marker_color=COLOR_PRODUCT_NEG,
            opacity=0.95,
            hovertemplate="m=%{x}<br>x[m]h[n-m]=%{y:.4g}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=term_axis,
            y=term_product,
            mode="markers",
            marker={"color": COLOR_PRODUCT, "size": 6},
            name="term value",
            hovertemplate="m=%{x}<br>x[m]h[n-m]=%{y:.4g}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=term_axis,
            y=cumulative_terms,
            mode="lines+markers",
            line={"color": COLOR_CUMSUM, "width": 3, "shape": "hv"},
            marker={"size": 6},
            name="running sum",
            hovertemplate="m=%{x}<br>sum=%{y:.6g}<extra></extra>",
        ),
        row=3,
        col=1,
    )

    y_n0 = float(sample_on_axis(y_axis, y_values, np.asarray([n0], dtype=int))[0])
    fig.add_hline(y=0.0, row=1, col=1, line={"color": "#777", "width": 1})
    fig.add_hline(y=0.0, row=2, col=1, line={"color": "#777", "width": 1})
    fig.add_hline(y=0.0, row=3, col=1, line={"color": "#777", "width": 1})
    fig.add_hline(
        y=y_n0,
        row=3,
        col=1,
        line={"color": "#5D6D7E", "dash": "dash", "width": 2},
        annotation_text=f"final y[{n0}] = {y_n0:.6g}",
        annotation_position="top left",
    )
    fig.add_annotation(
        text=f"y[{n0}] = Σ x[m]h[{n0}-m] = {np.sum(product):.6g}",
        xref="paper",
        yref="paper",
        x=0.99,
        y=0.01,
        xanchor="right",
        yanchor="bottom",
        showarrow=False,
        font={"size": 13},
        bgcolor="rgba(255,255,255,0.80)",
    )
    fig.update_layout(
        template="plotly_white",
        height=760,
        margin={"l": 45, "r": 20, "t": 70, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hovermode="x",
        barmode="overlay",
    )
    fig.update_xaxes(title_text="m", dtick=1, row=1, col=1)
    fig.update_xaxes(title_text="m (active overlap)", dtick=1, range=[focus_left, focus_right], row=2, col=1)
    fig.update_xaxes(title_text="m (active overlap)", dtick=1, range=[focus_left, focus_right], row=3, col=1)
    fig.update_yaxes(title_text="Amplitude", row=1, col=1)
    fig.update_yaxes(title_text="Term Value", row=2, col=1)
    fig.update_yaxes(title_text="Running Sum", row=3, col=1)

    displayed_count = min(8, len(term_product))
    sum_terms = [f"{term_product[idx]:+.3g}" for idx in range(displayed_count)]
    terms_preview = " ".join(sum_terms)
    if len(term_product) > displayed_count:
        terms_preview = f"{terms_preview} + ..."
    if not terms_preview:
        terms_preview = "0"
    equation = f"y[{n0}] = {terms_preview} = {y_n0:.6g}"
    return fig, equation


def signal_editor(prefix: str, title: str, default_expression: str) -> html.Div:
    return html.Div(
        [
            html.H4(title, style={"margin": "10px 0 8px 0"}),
            html.Label("Source", style={"fontWeight": 600}),
            dcc.Dropdown(
                id=f"{prefix}-source",
                options=SOURCE_OPTIONS,
                value="expression",
                clearable=False,
            ),
            html.Label("Expression", style={"fontWeight": 600, "marginTop": "8px", "display": "block"}),
            dcc.Textarea(
                id=f"{prefix}-expression",
                value=default_expression,
                style={"width": "100%", "height": "70px", "fontFamily": "monospace"},
            ),
            html.Label("Sinusoid amplitude", style={"fontWeight": 600, "marginTop": "8px", "display": "block"}),
            dcc.Input(id=f"{prefix}-amp", type="number", value=1.0, step=0.1, style={"width": "100%"}),
            html.Label("Sinusoid frequency (cycles/sample)", style={"fontWeight": 600, "marginTop": "8px", "display": "block"}),
            dcc.Input(id=f"{prefix}-freq", type="number", value=0.10, step=0.01, style={"width": "100%"}),
            html.Label("Sinusoid phase (rad)", style={"fontWeight": 600, "marginTop": "8px", "display": "block"}),
            dcc.Input(id=f"{prefix}-phase", type="number", value=0.0, step=0.1, style={"width": "100%"}),
            html.Label("CSV Upload", style={"fontWeight": 600, "marginTop": "8px", "display": "block"}),
            dcc.Upload(
                id=f"{prefix}-upload",
                children=html.Div(["Drop CSV here or ", html.A("select file")]),
                multiple=False,
                style={
                    "width": "100%",
                    "height": "60px",
                    "lineHeight": "60px",
                    "borderWidth": "1px",
                    "borderStyle": "dashed",
                    "borderRadius": "6px",
                    "textAlign": "center",
                    "marginBottom": "12px",
                },
            ),
        ],
        style={"borderBottom": "1px solid #ddd", "paddingBottom": "10px", "marginBottom": "10px"},
    )


app = Dash(__name__)
app.title = "Discrete Convolution Explorer"

app.layout = html.Div(
    [
        dcc.Store(id="signals-store"),
        dcc.Interval(id="play-interval", interval=PLAY_INTERVAL_MS, disabled=True),
        html.Div(
            [
                html.H3("Discrete Convolution Explorer", style={"marginTop": "0"}),
                html.P(
                    "Try expressions like u[n]-u[n-4], (n-3)(u[n-4]-u[n-8]), delta[n-2], sin(0.2*pi*n), "
                    "or switch either signal to CSV.",
                    style={"fontSize": "0.95rem"},
                ),
                html.H4("Domain", style={"marginBottom": "8px"}),
                html.Label("n_min", style={"fontWeight": 600}),
                dcc.Input(
                    id="n-min",
                    type="number",
                    value=DEFAULT_N_MIN,
                    step=1,
                    style={"width": "100%", "marginBottom": "8px"},
                ),
                html.Label("n_max", style={"fontWeight": 600}),
                dcc.Input(
                    id="n-max",
                    type="number",
                    value=DEFAULT_N_MAX,
                    step=1,
                    style={"width": "100%", "marginBottom": "10px"},
                ),
                signal_editor("x", "x[n]", "u[n] - u[n-4]"),
                signal_editor("h", "h[n]", "u[n] - u[n-2]"),
            ],
            style={
                "width": "360px",
                "minWidth": "320px",
                "maxHeight": "100vh",
                "overflowY": "auto",
                "padding": "16px",
                "borderRight": "1px solid #ddd",
                "background": "linear-gradient(180deg, #F4F7FF 0%, #EEF3FF 100%)",
            },
        ),
        html.Div(
            [
                html.Div(
                    id="status",
                    style={"marginBottom": "10px", "fontFamily": "'IBM Plex Mono', monospace"},
                ),
                dcc.Graph(id="x-graph"),
                dcc.Graph(id="h-graph"),
                dcc.Graph(id="y-graph"),
                html.H4("Convolution Step Viewer", style={"marginBottom": "8px"}),
                html.Div(
                    [
                        html.Button(
                            "Back",
                            id="back-button",
                            n_clicks=0,
                            style={"padding": "8px 12px", "borderRadius": "8px", "border": "1px solid #AAB3C5"},
                        ),
                        html.Button(
                            "Play",
                            id="play-button",
                            n_clicks=0,
                            style={
                                "padding": "8px 14px",
                                "borderRadius": "8px",
                                "border": "1px solid #AAB3C5",
                                "fontWeight": 700,
                            },
                        ),
                        html.Button(
                            "Next",
                            id="next-button",
                            n_clicks=0,
                            style={"padding": "8px 12px", "borderRadius": "8px", "border": "1px solid #AAB3C5"},
                        ),
                    ],
                    style={"display": "flex", "gap": "8px", "marginBottom": "10px"},
                ),
                dcc.Slider(
                    id="n-slider",
                    min=-1,
                    max=1,
                    value=0,
                    step=1,
                    marks={-1: "-1", 0: "0", 1: "1"},
                    updatemode="drag",
                    tooltip={"always_visible": True},
                ),
                html.Div(id="n-equation", style={"margin": "8px 0 12px 0", "fontWeight": 600}),
                dcc.Graph(id="intermediate-graph"),
            ],
            style={
                "flex": "1",
                "padding": "14px 18px 16px 18px",
                "background": "linear-gradient(140deg, #FAFCFF 0%, #F2F8FF 100%)",
            },
        ),
    ],
    style={
        "display": "flex",
        "minHeight": "100vh",
        "fontFamily": "'Space Grotesk', 'Fira Sans', sans-serif",
    },
)


@app.callback(
    Output("x-graph", "figure"),
    Output("h-graph", "figure"),
    Output("signals-store", "data"),
    Output("status", "children"),
    Output("n-slider", "min"),
    Output("n-slider", "max"),
    Output("n-slider", "value"),
    Output("n-slider", "marks"),
    Output("play-interval", "disabled"),
    Output("play-button", "children"),
    Input("x-source", "value"),
    Input("x-expression", "value"),
    Input("x-amp", "value"),
    Input("x-freq", "value"),
    Input("x-phase", "value"),
    Input("x-upload", "contents"),
    Input("h-source", "value"),
    Input("h-expression", "value"),
    Input("h-amp", "value"),
    Input("h-freq", "value"),
    Input("h-phase", "value"),
    Input("h-upload", "contents"),
    Input("n-min", "value"),
    Input("n-max", "value"),
    State("n-slider", "value"),
)
def update_signals(
    x_source: str,
    x_expression: str,
    x_amp: float | None,
    x_freq: float | None,
    x_phase: float | None,
    x_upload_contents: str | None,
    h_source: str,
    h_expression: str,
    h_amp: float | None,
    h_freq: float | None,
    h_phase: float | None,
    h_upload_contents: str | None,
    n_min_value: float | None,
    n_max_value: float | None,
    current_n0: float | None,
 ) -> tuple[go.Figure, go.Figure, dict[str, Any] | None, str, int, int, int, dict[int, str], bool, str]:
    try:
        n_min = int(DEFAULT_N_MIN if n_min_value is None else n_min_value)
        n_max = int(DEFAULT_N_MAX if n_max_value is None else n_max_value)
        domain_axis = build_domain(n_min, n_max)

        x_axis, x_values, x_note = build_signal(
            source=x_source,
            expression=x_expression,
            amp=x_amp,
            freq=x_freq,
            phase=x_phase,
            csv_contents=x_upload_contents,
            domain_axis=domain_axis,
        )
        h_axis, h_values, h_note = build_signal(
            source=h_source,
            expression=h_expression,
            amp=h_amp,
            freq=h_freq,
            phase=h_phase,
            csv_contents=h_upload_contents,
            domain_axis=domain_axis,
        )
        y_axis, y_values = convolve_signals(x_axis, x_values, h_axis, h_values)

        slider_min = int(y_axis[0])
        slider_max = int(y_axis[-1])
        if current_n0 is None:
            slider_value = clamp(0, slider_min, slider_max)
        else:
            slider_value = clamp(int(current_n0), slider_min, slider_max)

        store_data = {
            "x_axis": x_axis.tolist(),
            "x_values": x_values.tolist(),
            "h_axis": h_axis.tolist(),
            "h_values": h_values.tolist(),
            "y_axis": y_axis.tolist(),
            "y_values": y_values.tolist(),
        }

        x_fig = sequence_figure(x_axis, x_values, "x[n]", COLOR_X)
        h_fig = sequence_figure(h_axis, h_values, "h[n]", COLOR_H)
        status = (
            f"x[n] -> {x_note} | h[n] -> {h_note} | "
            f"expression/sinusoid domain: n in [{n_min}, {n_max}]"
        )
        return (
            x_fig,
            h_fig,
            store_data,
            status,
            slider_min,
            slider_max,
            slider_value,
            build_slider_marks(y_axis),
            True,
            "Play",
        )
    except Exception as exc:  # noqa: BLE001
        error_message = f"Error: {exc}"
        return (
            make_empty_figure("x[n]", error_message),
            make_empty_figure("h[n]", error_message),
            None,
            error_message,
            -1,
            1,
            0,
            {-1: "-1", 0: "0", 1: "1"},
            True,
            "Play",
        )


@app.callback(
    Output("n-slider", "value", allow_duplicate=True),
    Output("play-interval", "disabled", allow_duplicate=True),
    Output("play-button", "children", allow_duplicate=True),
    Input("back-button", "n_clicks"),
    Input("play-button", "n_clicks"),
    Input("next-button", "n_clicks"),
    Input("play-interval", "n_intervals"),
    State("n-slider", "value"),
    State("n-slider", "min"),
    State("n-slider", "max"),
    State("play-interval", "disabled"),
    prevent_initial_call=True,
)
def control_step_slider(
    back_clicks: int,
    play_clicks: int,
    next_clicks: int,
    n_intervals: int,
    slider_value: float | None,
    slider_min: float | None,
    slider_max: float | None,
    interval_disabled: bool | None,
) -> tuple[int, bool, str]:
    del back_clicks, play_clicks, next_clicks, n_intervals
    if slider_min is None or slider_max is None:
        raise PreventUpdate

    lower = int(slider_min)
    upper = int(slider_max)
    current = clamp(int(lower if slider_value is None else slider_value), lower, upper)
    is_disabled = bool(True if interval_disabled is None else interval_disabled)
    trigger = ctx.triggered_id

    if trigger == "back-button":
        return clamp(current - 1, lower, upper), True, "Play"
    if trigger == "next-button":
        return clamp(current + 1, lower, upper), True, "Play"
    if trigger == "play-button":
        new_disabled = not is_disabled
        return current, new_disabled, ("Pause" if not new_disabled else "Play")
    if trigger == "play-interval":
        if is_disabled:
            raise PreventUpdate
        advanced = current + 1
        if advanced > upper:
            advanced = lower
        return advanced, False, "Pause"

    raise PreventUpdate


@app.callback(
    Output("y-graph", "figure"),
    Output("intermediate-graph", "figure"),
    Output("n-equation", "children"),
    Input("signals-store", "data"),
    Input("n-slider", "value"),
)
def update_convolution_views(
    data: dict[str, Any] | None, slider_n0: float | None
) -> tuple[go.Figure, go.Figure, str]:
    if not data:
        placeholder = make_empty_figure("Convolution", "Enter valid x[n] and h[n].")
        return placeholder, placeholder, "y[n] is unavailable."
    y_axis = np.asarray(data["y_axis"], dtype=int)
    y_values = np.asarray(data["y_values"], dtype=float)
    n0 = clamp(int(0 if slider_n0 is None else slider_n0), int(y_axis[0]), int(y_axis[-1]))
    y_fig = sequence_figure(y_axis, y_values, "y[n] = x[n] * h[n]", COLOR_Y, highlight_n=n0)
    intermediate_fig, equation = build_intermediate_figure(data, n0)
    return y_fig, intermediate_fig, equation


def main() -> None:
    app.run(host="127.0.0.1", port=8050, debug=True)


if __name__ == "__main__":
    main()
