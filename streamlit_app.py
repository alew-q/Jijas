
import os
import numpy as np
import pandas as pd
import joblib
from collections import defaultdict
import streamlit as st

st.set_page_config(page_title="LaLiga - Predicción W/D/L", page_icon="⚽", layout="centered")

CSV_PATH   = os.getenv("CSV_PATH", "matches_laliga.csv")
MODEL_CAL  = os.getenv("MODEL_PATH", "model_kaggle_laliga_previo_calibrado.joblib")
MODEL_RAW  = os.getenv("RAW_MODEL_PATH", "model_kaggle_laliga_previo_raw.joblib")

# -------- Utilidades compartidas --------
def norm_team(s: str) -> str:
    s = str(s)
    return (s.replace('.', '')
             .replace('-', ' ')
             .replace('Atlético', 'Atletico')
             .replace('Athletic Club', 'Athletic Bilbao')
             .strip().lower())

@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    for c in ['team', 'opponent']:
        df[c] = df[c].apply(norm_team)
    df['teams_key'] = df.apply(lambda r: ' | '.join(sorted([r['team'], r['opponent']])), axis=1)
    df['match_id']  = df['date'].astype(str) + ' :: ' + df['teams_key']
    return df.sort_values('date').reset_index(drop=True)

@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return joblib.load(path)

@st.cache_data(show_spinner=False)
def build_feature_store(df_raw: pd.DataFrame) -> pd.DataFrame:
    mini = df_raw[['date','team','opponent','venue','result','gf','ga','xg','xga','poss','match_id','season']].copy()

    def add_team_rolling_features(team_df: pd.DataFrame) -> pd.DataFrame:
        t = team_df.sort_values('date').copy()
        t['pts'] = t['result'].map({'W':3,'D':1,'L':0}).fillna(0)
        for N in [5,10]:
            t[f'roll{N}_gf']   = t['gf'].shift(1).rolling(N, min_periods=1).mean()
            t[f'roll{N}_ga']   = t['ga'].shift(1).rolling(N, min_periods=1).mean()
            t[f'roll{N}_xg']   = t['xg'].shift(1).rolling(N, min_periods=1).mean()
            t[f'roll{N}_xga']  = t['xga'].shift(1).rolling(N, min_periods=1).mean()
            t[f'roll{N}_poss'] = t['poss'].shift(1).rolling(N, min_periods=1).mean()
            t[f'roll{N}_pts']  = t['pts'].shift(1).rolling(N, min_periods=1).mean()
        t['prev_date'] = t['date'].shift(1)
        t['rest_days'] = (t['date'] - t['prev_date']).dt.days.clip(lower=0).fillna(7)
        return t

    mini = mini.groupby('team', group_keys=False).apply(add_team_rolling_features)

    def compute_elo(g: pd.DataFrame, k=20, base=1500) -> pd.DataFrame:
        g = g.sort_values('date').copy()
        elo = defaultdict(lambda: base)
        pre = []
        for _, r in g.iterrows():
            a, b = r['team'], r['opponent']
            Ra, Rb = elo[a], elo[b]
            Ea = 1 / (1 + 10 ** ((Rb - Ra)/400))
            Sa = {'W':1, 'D':0.5, 'L':0}.get(r['result'], 0.5)
            pre.append(Ra)
            elo[a] = Ra + k * (Sa - Ea)
        g['elo_pre'] = pre
        return g

    mini = mini.groupby('season', group_keys=False).apply(compute_elo)

    def h2h_recent(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values('date').copy()
        g['h2h_team_pts'] = g['result'].map({'W':3,'D':1,'L':0}).shift(1).rolling(5, min_periods=1).sum()
        return g

    mini = mini.groupby(['team','opponent'], group_keys=False).apply(h2h_recent)
    return mini

def feature_vector(mini: pd.DataFrame, home: str, away: str):
    def latest(team):
        t = mini[mini['team']==team].sort_values('date')
        return t.iloc[-1] if len(t) else None
    h = latest(home); a = latest(away)
    if h is None or a is None:
        raise ValueError("No hay historial suficiente para alguno de los equipos.")
    feats = {}
    for k in ['gf','ga','xg','xga','poss','pts']:
        feats[f'diff_{k}_5']  = float(h.get(f'roll5_{k}', 0))  - float(a.get(f'roll5_{k}', 0))
        feats[f'diff_{k}_10'] = float(h.get(f'roll10_{k}', 0)) - float(a.get(f'roll10_{k}', 0))
    feats['diff_elo']  = float(h.get('elo_pre',1500)) - float(a.get('elo_pre',1500))
    feats['diff_rest'] = float(h.get('rest_days',7)) - float(a.get('rest_days',7))
    feats['diff_h2h']  = float(h.get('h2h_team_pts',0)) - float(a.get('h2h_team_pts',0))

    feature_cols = [f'diff_{k}_{w}' for k in ['gf','ga','xg','xga','poss','pts'] for w in ['5','10']]
    feature_cols += ['diff_elo','diff_rest','diff_h2h']

    x = np.array([[feats.get(c, 0.0) for c in feature_cols]])
    return x, feats

# --------- Carga de artefactos ---------
st.sidebar.title("⚙️ Configuración")
st.sidebar.info("Este demo usa el modelo entrenado y calibrado con data historica de La Liga 2019 - 2025.")

df = load_csv(CSV_PATH)
mini = build_feature_store(df)

teams = sorted(df['team'].unique())
display_names = [t.title() for t in teams]

models = {}
if os.path.exists(MODEL_CAL):
    models["Calibrado (recomendado)"] = load_model(MODEL_CAL)
if os.path.exists(MODEL_RAW):
    models["Raw (sin calibrar)"] = load_model(MODEL_RAW)
if not models:
    st.error("No se encontró ningún archivo de modelo. Sube el .joblib al repo / proyecto.")
    st.stop()

model_name = st.sidebar.selectbox("Modelo a usar", list(models.keys()))
model = models[model_name]

st.title("⚽ Predicción LaLiga - Probabilidades W/D/L")
st.caption("Entrenado con estadísticas históricas a nivel equipo (Kaggle).")

col1, col2 = st.columns(2)
home_disp = col1.selectbox("Equipo local", display_names, index=0)
away_disp = col2.selectbox("Equipo visitante", display_names, index=1 if len(display_names)>1 else 0)

# Map back to normalized keys
def to_key(name_disp): return name_disp.lower()

home = to_key(home_disp); away = to_key(away_disp)

go = st.button("Calcular probabilidades", type="primary")
if go:
    if home == away:
        st.warning("Selecciona equipos distintos.")
    else:
        try:
            x, feats = feature_vector(mini, home, away)
            p = model.predict_proba(x)[0]
            pH, pD, pA = [float(v) for v in p]
            st.subheader(f"{home_disp} vs {away_disp}")
            st.write("**Probabilidades:**")
            c1, c2, c3 = st.columns(3)
            c1.metric("Victoria local (H)", f"{pH*100:.2f}%")
            c2.metric("Empate (D)", f"{pD*100:.2f}%")
            c3.metric("Victoria visitante (A)", f"{pA*100:.2f}%")

            chart_df = pd.DataFrame({"resultado":["H","D","A"], "probabilidad":[pH,pD,pA]}).set_index("resultado")
            st.bar_chart(chart_df)

            with st.expander("🔬 Features utilizadas (diferencias home-away)"):
                st.json({k: round(v,4) for k,v in feats.items()})
            st.caption(f"Modelo: {model_name}")
        except Exception as e:
            st.error(str(e))