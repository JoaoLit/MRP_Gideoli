import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging
from typing import List, Dict, Optional
import io

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="MRP · Gestão de Demanda",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="📦"
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #F7F8FA; }

    /* KPI cards */
    .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px; }
    .kpi-card {
        background: #fff;
        border-radius: 12px;
        padding: 20px 24px;
        border-left: 4px solid #2563EB;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .kpi-card.green  { border-color: #16A34A; }
    .kpi-card.amber  { border-color: #D97706; }
    .kpi-card.red    { border-color: #DC2626; }
    .kpi-card.blue   { border-color: #2563EB; }
    .kpi-label { font-size: 12px; font-weight: 600; color: #6B7280; text-transform: uppercase; letter-spacing: .05em; }
    .kpi-value { font-size: 28px; font-weight: 700; color: #111827; margin: 4px 0 2px; }
    .kpi-sub   { font-size: 12px; color: #9CA3AF; }

    /* Section header */
    .sec-header {
        font-size: 18px; font-weight: 700; color: #111827;
        margin: 28px 0 16px; padding-bottom: 8px;
        border-bottom: 2px solid #E5E7EB;
    }

    /* Traffic-light badge */
    .badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 11px; font-weight: 600;
    }
    .badge-red    { background:#FEE2E2; color:#991B1B; }
    .badge-amber  { background:#FEF3C7; color:#92400E; }
    .badge-green  { background:#D1FAE5; color:#065F46; }
    .badge-blue   { background:#DBEAFE; color:#1E40AF; }

    /* Alert boxes */
    .alert-red   { background:#FEF2F2; border:1px solid #FECACA; border-radius:8px; padding:12px 16px; color:#7F1D1D; }
    .alert-amber { background:#FFFBEB; border:1px solid #FDE68A; border-radius:8px; padding:12px 16px; color:#78350F; }
    .alert-green { background:#F0FDF4; border:1px solid #BBF7D0; border-radius:8px; padding:12px 16px; color:#14532D; }

    /* Streamlit overrides */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: #fff; border-radius: 8px; padding: 8px 20px;
        font-weight: 500; border: 1px solid #E5E7EB;
    }
    .stTabs [aria-selected="true"] {
        background: #2563EB !important; color: #fff !important;
        border-color: #2563EB !important;
    }
    div[data-testid="stMetricValue"] { font-size: 22px !important; }
    .block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data(uploaded_file) -> Optional[pd.DataFrame]:
    try:
        # Tenta calamine (muito mais rapido); cai para openpyxl se nao instalado
        try:
            import python_calamine  # noqa
            engine = "calamine"
        except ImportError:
            engine = "openpyxl"

        # Le apenas cabecalho para detectar colunas
        header_df = pd.read_excel(uploaded_file, nrows=0, engine=engine)
        raw_cols  = header_df.columns.str.upper().str.strip().tolist()

        # Normaliza acentos (EMISSAO / EMISSAO)
        col_map = {}
        import unicodedata
        for c in raw_cols:
            norm = "".join(
                ch for ch in unicodedata.normalize("NFD", c)
                if unicodedata.category(ch) != "Mn"
            )
            if norm != c:
                col_map[c] = norm

        required = {"EMISSAO", "ITEM", "SUBGRUPO", "QUANTIDADE", "VALOR"}
        available = {col_map.get(c, c) for c in raw_cols}
        missing   = required - available
        if missing:
            st.error(f"❌ Colunas faltando: {', '.join(missing)}")
            return None

        # Ler so as colunas necessarias (evita carregar colunas extras)
        inv_map  = {v: k for k, v in col_map.items()}
        use_orig = [inv_map.get(c, c) for c in required]

        df = pd.read_excel(uploaded_file, usecols=use_orig, engine=engine)

        # Rename e limpeza vetorizada
        df.columns = df.columns.str.upper().str.strip()
        if col_map:
            df.rename(columns=col_map, inplace=True)

        df["DATA"]       = pd.to_datetime(df["EMISSAO"], dayfirst=True, errors="coerce")
        df               = df.dropna(subset=["DATA"])

        # Categoricals economizam memoria e aceleram groupby
        df["ITEM"]       = df["ITEM"].astype(str).str.strip().astype("category")
        df["SUBGRUPO"]   = df["SUBGRUPO"].astype(str).str.strip().astype("category")

        df["QUANTIDADE"] = pd.to_numeric(df["QUANTIDADE"], errors="coerce").fillna(0).astype("float32")
        df["VALOR"]      = pd.to_numeric(df["VALOR"],      errors="coerce").fillna(0).astype("float32")

        df.sort_values("DATA", inplace=True)
        df.reset_index(drop=True, inplace=True)

        df["ANO"]     = df["DATA"].dt.year.astype("int16")
        df["MES"]     = df["DATA"].dt.month.astype("int8")
        df["ANO_MES"] = df["DATA"].dt.to_period("M")

        return df

    except Exception as e:
        st.error(f"❌ Erro ao carregar: {e}")
        return None


def z_for_service(sl: float) -> float:
    return {0.90: 1.282, 0.95: 1.645, 0.99: 2.326}.get(sl, 1.645)



def monthly_demand(df: pd.DataFrame, group_col: str, group_val: str) -> pd.Series:
    """Retorna série mensal de QUANTIDADE para um grupo."""
    sub = df[df[group_col] == group_val]
    return sub.groupby('ANO_MES')['QUANTIDADE'].sum()



def status_trend(beta: float) -> str:
    if beta > 0.5:  return "↑ Crescendo"
    if beta < -0.5: return "↓ Caindo"
    return "→ Estável"


def priority_label(cv: float) -> str:
    if cv > 50: return "🔴 Alta"
    if cv > 25: return "🟡 Média"
    return "🟢 Baixa"


def abc_class(pct_cum: float) -> str:
    if pct_cum <= 80: return "A"
    if pct_cum <= 95: return "B"
    return "C"


# ─────────────────────────────────────────────
# ANÁLISE VECTORIZADA (subgrupo e item)
# ─────────────────────────────────────────────

def _compute_monthly_pivot(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Pivot mensal de QUANTIDADE: linhas=ANO_MES, colunas=grupo."""
    return df.pivot_table(
        index='ANO_MES', columns=group_col,
        values='QUANTIDADE', aggfunc='sum', fill_value=0
    )


def _vectorized_stats(pivot: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula mean/std/cv para todas as colunas do pivot de uma vez.
    Usa IQR para remover outliers coluna a coluna via apply (uma passagem).
    """
    def col_stats(s):
        v = s.values.astype(float)
        q1, q3 = np.percentile(v, [25, 75])
        iqr = q3 - q1
        filt = v[(v >= q1 - 1.5*iqr) & (v <= q3 + 1.5*iqr)]
        if len(filt) == 0:
            filt = v
        m  = float(np.mean(filt))
        sd = float(np.std(filt, ddof=1)) if len(filt) > 1 else 0.0
        cv = sd / m * 100 if m > 0 else 0.0
        return pd.Series({'mean': m, 'std': sd, 'cv': cv})

    return pivot.apply(col_stats, axis=0).T  # shape: (n_groups, 3)


def _vectorized_trend(pivot: pd.DataFrame) -> pd.DataFrame:
    """Regressão linear para todas as colunas do pivot numa passagem."""
    x = np.arange(len(pivot), dtype=float)
    Y = pivot.values.astype(float)          # shape: (n_months, n_groups)
    n = len(x)
    if n < 3:
        return pd.DataFrame(
            {'beta': 0.0, 'r2': 0.0},
            index=pivot.columns
        )

    xm   = x.mean()
    xvar = ((x - xm) ** 2).sum()
    ym   = Y.mean(axis=0)                   # (n_groups,)
    beta = ((x - xm) @ (Y - ym)) / xvar    # (n_groups,)

    yhat     = xm * beta + ym + np.outer(x - xm, beta)  # (n_months, n_groups)
    ss_res   = ((Y - yhat) ** 2).sum(axis=0)
    ss_tot   = ((Y - ym) ** 2).sum(axis=0)
    r2       = np.where(ss_tot > 0, 1 - ss_res / ss_tot, 0.0)

    return pd.DataFrame({'beta': beta, 'r2': r2}, index=pivot.columns)


@st.cache_data(show_spinner=False)
def build_subgroup_table(df: pd.DataFrame, lead_time: int, sl: float) -> pd.DataFrame:
    pivot  = _compute_monthly_pivot(df, 'SUBGRUPO')
    stats  = _vectorized_stats(pivot)
    trends = _vectorized_trend(pivot)

    # Aggregates that don't need the pivot
    agg = df.groupby('SUBGRUPO', observed=True).agg(
        n_items   =('ITEM',       'nunique'),
        total_qtd =('QUANTIDADE', 'sum'),
        total_fat =('VALOR',      'sum'),
    )

    z  = z_for_service(sl)
    lt = lead_time / 30.0

    rows = []
    for sg in agg.index:
        m  = float(stats.loc[sg, 'mean'])
        sd = float(stats.loc[sg, 'std'])
        cv = float(stats.loc[sg, 'cv'])
        b  = float(trends.loc[sg, 'beta'])
        r2 = float(trends.loc[sg, 'r2'])
        ss = z * sd * np.sqrt(lt)
        em = m * lt
        pr = em + ss
        mx = pr + m
        rows.append({
            'Subgrupo':           sg,
            'Itens únicos':       int(agg.loc[sg, 'n_items']),
            'Total vendido':      int(agg.loc[sg, 'total_qtd']),
            'Faturamento':        float(agg.loc[sg, 'total_fat']),
            'Demanda média/mês':  round(m,  1),
            'Desvio padrão':      round(sd, 2),
            'CV (%)':             round(cv, 1),
            'Estoque Mínimo':     round(em, 1),
            'Estoque Segurança':  round(ss, 1),
            'Ponto Reposição':    round(pr, 1),
            'Estoque Máximo':     round(mx, 1),
            'Tendência':          status_trend(b),
            'β₁':                 round(b,  3),
            'R²':                 round(r2, 3),
            'Prioridade':         priority_label(cv),
        })

    out = pd.DataFrame(rows).sort_values('Faturamento', ascending=False)
    total = out['Faturamento'].sum()
    out['Fat. acum. (%)'] = (out['Faturamento'].cumsum() / total * 100).round(1)
    out['Classe ABC'] = out['Fat. acum. (%)'].apply(abc_class)
    return out


@st.cache_data(show_spinner=False)
def build_item_table(df: pd.DataFrame, subgroup: Optional[str],
                     lead_time: int, sl: float, min_sales: int = 5) -> pd.DataFrame:
    sub = df if subgroup is None else df[df['SUBGRUPO'] == subgroup]

    # Filtra itens abaixo do mínimo antes de qualquer cálculo
    qtd_por_item = sub.groupby('ITEM', observed=True)['QUANTIDADE'].sum()
    itens_validos = qtd_por_item[qtd_por_item >= min_sales].index
    sub = sub[sub['ITEM'].isin(itens_validos)]

    if sub.empty:
        return pd.DataFrame()

    pivot  = _compute_monthly_pivot(sub, 'ITEM')
    stats  = _vectorized_stats(pivot)
    trends = _vectorized_trend(pivot)

    agg = sub.groupby('ITEM', observed=True).agg(
        subgrupo  =('SUBGRUPO',   'first'),
        total_qtd =('QUANTIDADE', 'sum'),
        total_fat =('VALOR',      'sum'),
    )

    z  = z_for_service(sl)
    lt = lead_time / 30.0

    rows = []
    for item in agg.index:
        m  = float(stats.loc[item, 'mean'])
        sd = float(stats.loc[item, 'std'])
        cv = float(stats.loc[item, 'cv'])
        b  = float(trends.loc[item, 'beta'])
        r2 = float(trends.loc[item, 'r2'])
        ss = z * sd * np.sqrt(lt)
        em = m * lt
        pr = em + ss
        mx = pr + m
        rows.append({
            'Item':               item,
            'Subgrupo':           str(agg.loc[item, 'subgrupo']),
            'Total vendido':      int(agg.loc[item, 'total_qtd']),
            'Faturamento':        float(agg.loc[item, 'total_fat']),
            'Demanda média/mês':  round(m,  1),
            'Desvio padrão':      round(sd, 2),
            'CV (%)':             round(cv, 1),
            'Estoque Mínimo':     round(em, 1),
            'Estoque Segurança':  round(ss, 1),
            'Ponto Reposição':    round(pr, 1),
            'Estoque Máximo':     round(mx, 1),
            'Tendência':          status_trend(b),
            'β₁':                 round(b,  3),
            'R²':                 round(r2, 3),
            'Prioridade':         priority_label(cv),
        })

    out = pd.DataFrame(rows).sort_values('Faturamento', ascending=False)
    if out.empty:
        return out
    total = out['Faturamento'].sum()
    out['Fat. acum. (%)'] = (out['Faturamento'].cumsum() / total * 100).round(1)
    out['Classe ABC'] = out['Fat. acum. (%)'].apply(abc_class)
    return out

# ─────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────

PALETTE = {
    'blue':   '#2563EB',
    'green':  '#16A34A',
    'amber':  '#D97706',
    'red':    '#DC2626',
    'purple': '#7C3AED',
    'gray':   '#6B7280',
}

def chart_monthly(series: pd.Series, title: str,
                  es: float, em: float, mx: float) -> go.Figure:
    idx = series.index.astype(str)
    y   = series.values

    # Moving average
    ma = pd.Series(y).rolling(3, min_periods=1).mean().values

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=idx, y=y, name='Demanda real',
        marker_color=PALETTE['blue'], opacity=0.7
    ))
    fig.add_trace(go.Scatter(
        x=idx, y=ma, name='Média móvel 3m',
        mode='lines', line=dict(color=PALETTE['amber'], width=2.5, dash='dot')
    ))

    # Horizontal reference lines
    for val, label, color in [
        (em, 'Estoque Mínimo',    PALETTE['amber']),
        (es, 'Estoque Segurança', PALETTE['red']),
        (mx, 'Estoque Máximo',    PALETTE['green']),
    ]:
        fig.add_hline(
            y=val, line_dash='dash', line_color=color, line_width=1.8,
            annotation_text=f"  {label}: {val:.0f}",
            annotation_position="right",
            annotation_font_size=11,
            annotation_font_color=color,
        )

    fig.update_layout(
        title=dict(text=title, font_size=15, font_color='#111827'),
        height=340,
        margin=dict(l=0, r=120, t=40, b=0),
        plot_bgcolor='#FAFAFA',
        paper_bgcolor='#FAFAFA',
        legend=dict(orientation='h', y=-0.15),
        hovermode='x unified',
        yaxis_title='Quantidade',
        xaxis_title='',
    )
    return fig


def chart_abc_bar(df_abc: pd.DataFrame, label_col: str) -> go.Figure:
    colors = {'A': PALETTE['blue'], 'B': PALETTE['amber'], 'C': PALETTE['gray']}
    top = df_abc.head(30)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=top[label_col], y=top['Faturamento'],
        marker_color=[colors.get(c, PALETTE['gray']) for c in top['Classe ABC']],
        name='Faturamento',
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=top[label_col], y=top['Fat. acum. (%)'],
        mode='lines+markers', name='% Acumulado',
        line=dict(color=PALETTE['red'], width=2.5),
    ), secondary_y=True)
    fig.add_hline(y=80, line_dash='dash', line_color=PALETTE['green'],
                  annotation_text='A 80%', secondary_y=True)
    fig.add_hline(y=95, line_dash='dash', line_color=PALETTE['amber'],
                  annotation_text='B 95%', secondary_y=True)
    fig.update_layout(height=380, plot_bgcolor='#FAFAFA', paper_bgcolor='#FAFAFA',
                      margin=dict(l=0, r=0, t=10, b=0), hovermode='x unified',
                      legend=dict(orientation='h', y=-0.2))
    fig.update_yaxes(title_text='Faturamento (R$)', secondary_y=False)
    fig.update_yaxes(title_text='% Acumulado', secondary_y=True, range=[0, 110])
    return fig


def chart_scatter_cv(df_t: pd.DataFrame, label_col: str) -> go.Figure:
    color_map = {'🔴 Alta': PALETTE['red'], '🟡 Média': PALETTE['amber'], '🟢 Baixa': PALETTE['green']}
    df_t = df_t.copy()
    df_t['_size'] = df_t['Faturamento'].clip(lower=0)
    fig = px.scatter(
        df_t, x='Demanda média/mês', y='CV (%)',
        size='_size', color='Prioridade',
        color_discrete_map=color_map,
        hover_name=label_col,
        hover_data={'Estoque Mínimo': True, 'Estoque Segurança': True, 'Tendência': True},
        title='Variabilidade × Demanda média',
        labels={'Demanda média/mês': 'Demanda média (un/mês)', 'CV (%)': 'Coeficiente de Variação (%)'},
    )
    fig.add_hline(y=25, line_dash='dot', line_color=PALETTE['amber'], annotation_text=' CV 25%')
    fig.add_hline(y=50, line_dash='dot', line_color=PALETTE['red'],   annotation_text=' CV 50%')
    fig.update_layout(height=380, plot_bgcolor='#FAFAFA', paper_bgcolor='#FAFAFA',
                      margin=dict(l=0, r=0, t=40, b=0))
    return fig


def chart_stock_waterfall(row: pd.Series) -> go.Figure:
    labels = ['Consumo\nno Lead Time', '+ Estoque\nSegurança', '= Ponto de\nReposição', 'Estoque\nMáximo']
    values = [
        row['Estoque Mínimo'],
        row['Estoque Segurança'],
        row['Ponto Reposição'],
        row['Estoque Máximo'],
    ]
    colors = [PALETTE['blue'], PALETTE['red'], PALETTE['amber'], PALETTE['green']]

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=[f"{v:.0f}" for v in values],
        textposition='outside',
    ))
    fig.update_layout(
        title='Composição do Estoque (unidades)',
        height=320,
        plot_bgcolor='#FAFAFA',
        paper_bgcolor='#FAFAFA',
        margin=dict(l=0, r=0, t=40, b=0),
        yaxis_title='Unidades',
        showlegend=False,
    )
    return fig


def chart_heatmap_seasonality(df: pd.DataFrame, items: List[str], group_col: str) -> go.Figure:
    meses = ['Jan','Fev','Mar','Abr','Mai','Jun','Jul','Ago','Set','Out','Nov','Dez']
    matrix, labels = [], []
    for item in items[:25]:
        sub = df[df[group_col] == item]
        med_geral = sub.groupby('ANO_MES')['QUANTIDADE'].sum().mean()
        if med_geral == 0:
            continue
        row_vals = []
        for m in range(1, 13):
            med_m = sub[sub['MES'] == m]['QUANTIDADE'].sum()
            meses_distintos = sub[sub['MES'] == m]['ANO'].nunique()
            med_m = med_m / meses_distintos if meses_distintos > 0 else 0
            row_vals.append(round(med_m / med_geral * 100, 1))
        matrix.append(row_vals)
        labels.append(item)
    if not matrix:
        return go.Figure()
    fig = go.Figure(go.Heatmap(
        z=matrix, x=meses, y=labels,
        colorscale='RdYlGn',
        text=np.round(matrix, 0),
        texttemplate='%{text}',
        textfont_size=9,
        colorbar=dict(title='Índice\nSazonal'),
        zmid=100,
    ))
    fig.update_layout(
        title='Sazonalidade mensal (índice: 100 = média)',
        height=max(300, len(labels) * 26 + 80),
        margin=dict(l=0, r=0, t=40, b=0),
        xaxis_title='Mês',
    )
    return fig


# ─────────────────────────────────────────────
# RENDER HELPERS
# ─────────────────────────────────────────────

def kpi_card(label: str, value: str, sub: str = '', color: str = 'blue') -> str:
    return f"""
    <div class="kpi-card {color}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>"""


def render_kpis(df: pd.DataFrame, sg_table: pd.DataFrame):
    total_fat   = df['VALOR'].sum()
    total_qtd   = int(df['QUANTIDADE'].sum())
    n_itens     = df['ITEM'].nunique()
    n_subgrupos = df['SUBGRUPO'].nunique()
    alta        = len(sg_table[sg_table['Prioridade'] == '🔴 Alta'])
    crescendo   = len(sg_table[sg_table['Tendência'] == '↑ Crescendo'])
    ticket_med  = df['VALOR'].sum() / len(df) if len(df) else 0

    st.markdown(f"""
    <div class="kpi-grid">
        {kpi_card("Faturamento total", f"R$ {total_fat:,.0f}", f"{n_subgrupos} subgrupos · {n_itens} itens", "blue")}
        {kpi_card("Total vendido", f"{total_qtd:,} un", f"ticket médio R$ {ticket_med:.2f}", "green")}
        {kpi_card("Subgrupos críticos", str(alta), "CV > 50% · alta variabilidade", "red")}
        {kpi_card("Subgrupos em crescimento", str(crescendo), "tendência positiva de demanda", "green")}
    </div>
    """, unsafe_allow_html=True)


def style_priority(val):
    if '🔴' in str(val): return 'background-color:#FEE2E2; color:#7F1D1D'
    if '🟡' in str(val): return 'background-color:#FEF9C3; color:#713F12'
    if '🟢' in str(val): return 'background-color:#DCFCE7; color:#14532D'
    return ''

def style_abc(val):
    if val == 'A': return 'background-color:#DBEAFE; color:#1E40AF; font-weight:700'
    if val == 'B': return 'background-color:#FEF3C7; color:#92400E; font-weight:700'
    if val == 'C': return 'background-color:#F3F4F6; color:#374151'
    return ''


def render_table(df_t: pd.DataFrame, money_cols=(), int_cols=(), pct_cols=(), float_cols=()):
    if df_t.empty:
        st.info("Nenhum dado disponível.")
        return
    fmt = {}
    for c in money_cols: fmt[c] = 'R$ {:,.0f}'
    for c in int_cols:   fmt[c] = '{:,.0f}'
    for c in pct_cols:   fmt[c] = '{:.1f}%'
    for c in float_cols: fmt[c] = '{:.1f}'

    styled = df_t.style.format(fmt)
    if 'Prioridade' in df_t.columns:
        styled = styled.applymap(style_priority, subset=['Prioridade'])
    if 'Classe ABC' in df_t.columns:
        styled = styled.applymap(style_abc, subset=['Classe ABC'])
    if 'Faturamento' in df_t.columns:
        styled = styled.background_gradient(subset=['Faturamento'], cmap='Blues')

    st.dataframe(styled, use_container_width=True, height=420)


# ─────────────────────────────────────────────
# TABS PRINCIPAIS
# ─────────────────────────────────────────────

def tab_overview(df: pd.DataFrame, sg_table: pd.DataFrame):
    st.markdown('<div class="sec-header">📊 Dashboard Executivo</div>', unsafe_allow_html=True)
    render_kpis(df, sg_table)

    col1, col2 = st.columns(2)
    with col1:
        fat_m = df.groupby('ANO_MES')['VALOR'].sum().reset_index()
        fat_m['ANO_MES'] = fat_m['ANO_MES'].astype(str)
        fig = px.area(fat_m, x='ANO_MES', y='VALOR',
                      title='Faturamento mensal histórico',
                      labels={'VALOR': 'R$', 'ANO_MES': ''})
        fig.update_traces(line_color=PALETTE['blue'], fillcolor='rgba(37,99,235,0.12)')
        fig.update_layout(height=320, plot_bgcolor='#FAFAFA', paper_bgcolor='#FAFAFA',
                          margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        top_sg = df.groupby('SUBGRUPO')['VALOR'].sum().sort_values(ascending=False).head(8)
        fig2 = px.bar(top_sg, orientation='h',
                      title='Top 8 subgrupos por faturamento',
                      labels={'value': 'R$', 'SUBGRUPO': ''})
        fig2.update_traces(marker_color=PALETTE['blue'])
        fig2.update_layout(height=320, plot_bgcolor='#FAFAFA', paper_bgcolor='#FAFAFA',
                           margin=dict(l=0, r=0, t=40, b=0), showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="sec-header">🗂️ Resumo MRP por Subgrupo</div>', unsafe_allow_html=True)
    render_table(
        sg_table[['Subgrupo','Classe ABC','Itens únicos','Total vendido','Faturamento',
                  'Demanda média/mês','Estoque Mínimo','Estoque Segurança',
                  'Ponto Reposição','Estoque Máximo','Prioridade','Tendência']],
        money_cols=('Faturamento',),
        float_cols=('Demanda média/mês','Estoque Mínimo','Estoque Segurança',
                    'Ponto Reposição','Estoque Máximo'),
    )

    # Alertas
    criticos = sg_table[sg_table['Prioridade'] == '🔴 Alta']
    if not criticos.empty:
        nomes = ', '.join(criticos['Subgrupo'].tolist())
        st.markdown(f"""
        <div class="alert-red">
        <strong>⚠️ {len(criticos)} subgrupo(s) com alta variabilidade de demanda</strong><br>
        {nomes}<br>
        <small>CV &gt; 50% — revise o estoque de segurança e monitore com frequência.</small>
        </div>
        """, unsafe_allow_html=True)


def tab_subgrupo(df: pd.DataFrame, sg_table: pd.DataFrame, lead_time: int, sl: float):
    st.markdown('<div class="sec-header">📦 Análise por Subgrupo</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        sgs = ['Todos'] + sorted(df['SUBGRUPO'].unique().tolist())
        sg_sel = st.selectbox('Selecione o subgrupo', sgs, key='sg_sel')
    with col2:
        abc_filter = st.multiselect('Classe ABC', ['A','B','C'], default=['A','B','C'], key='sg_abc')

    df_show = sg_table[sg_table['Classe ABC'].isin(abc_filter)]

    # Gráficos de visão geral
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(chart_abc_bar(df_show, 'Subgrupo'), use_container_width=True)
    with col2:
        st.plotly_chart(chart_scatter_cv(df_show, 'Subgrupo'), use_container_width=True)

    # Drill-down subgrupo específico
    if sg_sel != 'Todos':
        row = sg_table[sg_table['Subgrupo'] == sg_sel].iloc[0]
        st.markdown(f'<div class="sec-header">🔎 Detalhe — {sg_sel}</div>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Estoque Mínimo',   f"{row['Estoque Mínimo']:.0f} un",    help="Consumo durante o lead time")
        c2.metric('Estoque Segurança',f"{row['Estoque Segurança']:.0f} un", help=f"Z × σ × √(LT/30)  —  {int(sl*100)}% nível de serviço")
        c3.metric('Ponto Reposição',  f"{row['Ponto Reposição']:.0f} un",   help="Mínimo + Segurança")
        c4.metric('Estoque Máximo',   f"{row['Estoque Máximo']:.0f} un",    help="Ponto reposição + 1 mês de demanda")

        col1, col2 = st.columns(2)
        with col1:
            series = monthly_demand(df, 'SUBGRUPO', sg_sel)
            st.plotly_chart(
                chart_monthly(series, f'Demanda mensal — {sg_sel}',
                              row['Estoque Segurança'], row['Estoque Mínimo'], row['Estoque Máximo']),
                use_container_width=True
            )
        with col2:
            st.plotly_chart(chart_stock_waterfall(row), use_container_width=True)

        # Heatmap sazonalidade dos itens desse subgrupo
        itens_sg = sorted(df[df['SUBGRUPO'] == sg_sel]['ITEM'].unique().tolist())
        if itens_sg:
            st.plotly_chart(
                chart_heatmap_seasonality(df[df['SUBGRUPO'] == sg_sel], itens_sg, 'ITEM'),
                use_container_width=True
            )

    st.markdown('<div class="sec-header">📋 Tabela Completa de Subgrupos</div>', unsafe_allow_html=True)
    render_table(
        df_show[['Subgrupo','Classe ABC','Itens únicos','Faturamento',
                 'Demanda média/mês','CV (%)','Estoque Mínimo','Estoque Segurança',
                 'Ponto Reposição','Estoque Máximo','Tendência','R²','Prioridade']],
        money_cols=('Faturamento',),
        pct_cols=(),
        float_cols=('Demanda média/mês','CV (%)','Estoque Mínimo','Estoque Segurança',
                    'Ponto Reposição','Estoque Máximo','R²'),
    )


def tab_item(df: pd.DataFrame, lead_time: int, sl: float):
    st.markdown('<div class="sec-header">🔍 Análise por Item (SKU)</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        sgs = ['Todos'] + sorted(df['SUBGRUPO'].unique().tolist())
        sg_sel = st.selectbox('Filtrar por subgrupo', sgs, key='item_sg')
    with col2:
        abc_f = st.multiselect('Classe ABC', ['A','B','C'], default=['A','B'], key='item_abc')
    with col3:
        min_sales = st.number_input('Qtd mínima vendida', 1, 1000, 10, key='item_min')

    subgroup_filter = None if sg_sel == 'Todos' else sg_sel
    with st.spinner('Calculando...'):
        item_table = build_item_table(df, subgroup_filter, lead_time, sl, min_sales)

    if item_table.empty:
        st.info("Nenhum item encontrado com os filtros aplicados.")
        return

    item_table_show = item_table[item_table['Classe ABC'].isin(abc_f)]

    st.info(f"**{len(item_table_show)}** itens exibidos de {len(item_table)} filtrados.")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(chart_abc_bar(item_table_show.head(30), 'Item'), use_container_width=True)
    with col2:
        st.plotly_chart(chart_scatter_cv(item_table_show, 'Item'), use_container_width=True)

    # Drill-down item
    itens_list = item_table_show['Item'].tolist()
    if itens_list:
        item_sel = st.selectbox('Detalhes de um item específico', ['—'] + itens_list[:200])

        if item_sel != '—':
            row = item_table_show[item_table_show['Item'] == item_sel].iloc[0]
            st.markdown(f'<div class="sec-header">🔎 Detalhe — {item_sel}</div>', unsafe_allow_html=True)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric('Estoque Mínimo',    f"{row['Estoque Mínimo']:.0f} un")
            c2.metric('Estoque Segurança', f"{row['Estoque Segurança']:.0f} un")
            c3.metric('Ponto Reposição',   f"{row['Ponto Reposição']:.0f} un")
            c4.metric('Estoque Máximo',    f"{row['Estoque Máximo']:.0f} un")

            col1, col2 = st.columns(2)
            with col1:
                series = monthly_demand(df, 'ITEM', item_sel)
                st.plotly_chart(
                    chart_monthly(series, f'Demanda — {item_sel}',
                                  row['Estoque Segurança'], row['Estoque Mínimo'], row['Estoque Máximo']),
                    use_container_width=True
                )
            with col2:
                st.plotly_chart(chart_stock_waterfall(row), use_container_width=True)

    st.markdown('<div class="sec-header">📋 Tabela de Itens</div>', unsafe_allow_html=True)
    render_table(
        item_table_show[['Item','Subgrupo','Classe ABC','Faturamento',
                         'Demanda média/mês','CV (%)','Estoque Mínimo','Estoque Segurança',
                         'Ponto Reposição','Estoque Máximo','Tendência','R²','Prioridade']],
        money_cols=('Faturamento',),
        float_cols=('Demanda média/mês','CV (%)','Estoque Mínimo','Estoque Segurança',
                    'Ponto Reposição','Estoque Máximo','R²'),
    )


def tab_export(df: pd.DataFrame, sg_table: pd.DataFrame,
               lead_time: int, sl: float):
    st.markdown('<div class="sec-header">📥 Exportar Dados</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        csv_sg = sg_table.to_csv(index=False, encoding='utf-8-sig')
        st.download_button("📥 MRP por Subgrupo (CSV)", csv_sg,
                           "mrp_subgrupos.csv", "text/csv")

    with col2:
        if st.button("🔄 Gerar Excel Completo (todas as abas)", type='primary'):
            with st.spinner("Gerando..."):
                item_table = build_item_table(df, None, lead_time, sl, min_sales=1)
                buf = io.BytesIO()
                with pd.ExcelWriter(buf, engine='openpyxl') as w:
                    # Resumo
                    resumo = pd.DataFrame({
                        'Parâmetro': ['Lead Time (dias)', 'Nível de Serviço', 'Período início', 'Período fim',
                                      'Total subgrupos', 'Total itens', 'Faturamento total'],
                        'Valor': [lead_time, f"{sl*100:.0f}%",
                                  df['DATA'].min().strftime('%d/%m/%Y'),
                                  df['DATA'].max().strftime('%d/%m/%Y'),
                                  df['SUBGRUPO'].nunique(), df['ITEM'].nunique(),
                                  f"R$ {df['VALOR'].sum():,.2f}"]
                    })
                    resumo.to_excel(w, sheet_name='Resumo', index=False)
                    sg_table.to_excel(w, sheet_name='MRP Subgrupos', index=False)
                    item_table.to_excel(w, sheet_name='MRP Itens', index=False)

                buf.seek(0)
                st.success("✅ Relatório pronto!")
                st.download_button(
                    "📥 Download Excel",
                    buf,
                    f"mrp_completo_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    # ── Sidebar ──────────────────────────────
    with st.sidebar:
        st.markdown("## 📦 MRP · Gestão de Demanda")
        st.markdown("---")
        uploaded = st.file_uploader("Upload da planilha Excel", type=['xlsx'])

        if uploaded:
            st.markdown("### ⚙️ Parâmetros MRP")
            lead_time = st.number_input("Lead time (dias)", 1, 120, 30,
                                        help="Prazo médio de reposição do fornecedor")
            sl = st.select_slider(
                "Nível de serviço",
                options=[0.90, 0.95, 0.99],
                value=0.95,
                format_func=lambda x: f"{int(x*100)}%"
            )
            st.markdown("---")
            st.markdown("""
            **📐 Fórmulas utilizadas**

            `Estoque Mínimo`  
            = Demanda_média × (LT / 30)

            `Estoque Segurança`  
            = Z × σ × √(LT / 30)

            `Ponto de Reposição`  
            = Mínimo + Segurança

            `Estoque Máximo`  
            = Reposição + Demanda_média
            """)
            with st.expander("ℹ️ Formato esperado"):
                st.markdown("""
                Colunas obrigatórias:
                - `EMISSAO` — data da compra
                - `ITEM` — código do SKU
                - `SUBGRUPO` — família
                - `QUANTIDADE` — qtd comprada
                - `VALOR` — valor desembolsado
                """)

    # ── Body ─────────────────────────────────
    if not uploaded:
        st.markdown("""
        ## 👋 Bem-vindo ao Sistema MRP

        Faça upload da sua planilha Excel na barra lateral para começar.

        O sistema calculará automaticamente:
        - **Estoque mínimo** (cobertura do lead time)
        - **Estoque de segurança** (proteção contra variabilidade)
        - **Ponto de reposição** e **estoque máximo**
        - Classificação **ABC** e análise de **tendência**

        Tudo organizado por **subgrupo** e **item individual**.
        """)
        with st.expander("Ver exemplo de estrutura"):
            st.dataframe(pd.DataFrame({
                'EMISSAO':    ['01/01/2024','02/01/2024','03/01/2024'],
                'ITEM':       ['SKU-001','SKU-002','SKU-001'],
                'SUBGRUPO':   ['Família A','Família B','Família A'],
                'QUANTIDADE': [10, 5, 8],
                'VALOR':      [150.0, 200.5, 120.0],
            }))
        return

    with st.status("⏳ Carregando dados...", expanded=False) as status:
        st.write("📖 Lendo planilha Excel...")
        df = load_data(uploaded)
        if df is None:
            return
        st.write(f"✅ {len(df):,} linhas carregadas")
        st.write("🔢 Calculando MRP por subgrupo...")
        sg_table = build_subgroup_table(df, lead_time, sl)
        st.write(f"✅ {len(sg_table)} subgrupos processados")
        status.update(label="✅ Pronto!", state="complete", expanded=False)

    # Dica de performance (so mostra se calamine nao estiver instalado)
    try:
        import python_calamine  # noqa
    except ImportError:
        st.sidebar.info(
            "💡 **Leitura 3x mais rápida:**\n\n"
            "```\npip install python-calamine\n```"
        )

    st.markdown(
        f"<small style='color:#6B7280'>📅 Período: "
        f"**{df['DATA'].min().strftime('%d/%m/%Y')}** a "
        f"**{df['DATA'].max().strftime('%d/%m/%Y')}** · "
        f"{df['SUBGRUPO'].nunique()} subgrupos · "
        f"{df['ITEM'].nunique():,} itens · "
        f"{len(df):,} registros</small>",
        unsafe_allow_html=True
    )

    t1, t2, t3, t4 = st.tabs([
        "📊 Dashboard",
        "📦 Por Subgrupo",
        "🔍 Por Item (SKU)",
        "📥 Exportar",
    ])

    with t1: tab_overview(df, sg_table)
    with t2: tab_subgrupo(df, sg_table, lead_time, sl)
    with t3: tab_item(df, lead_time, sl)
    with t4: tab_export(df, sg_table, lead_time, sl)


if __name__ == "__main__":
    main()