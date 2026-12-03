import math
import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None


def _gerar_serie_simulada(periodos: int = 120, semente: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(semente)
    datas = pd.date_range("2026-01-01", periods=periodos, freq="D")
    retornos = rng.normal(loc=0.0012, scale=0.018, size=periodos)
    precos = 100.0 * np.cumprod(1.0 + retornos)
    return pd.DataFrame({"Date": datas, "Close": np.round(precos, 4)})


def obter_dados_ativos(simbolo: str = "BTC-USD", periodo: str = "6mo", usar_simulado: bool = False) -> tuple[pd.DataFrame, str]:
    if not usar_simulado and yf is not None:
        try:
            df = yf.download(simbolo, period=periodo, interval="1d", progress=False, auto_adjust=True)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.reset_index()
                col_data = "Date" if "Date" in df.columns else df.columns[0]
                if "Close" in df.columns:
                    out = df[[col_data, "Close"]].rename(columns={col_data: "Date"}).dropna()
                    out["Close"] = pd.to_numeric(out["Close"], errors="coerce")
                    out = out.dropna()
                    if len(out) >= 30:
                        return out.reset_index(drop=True), "yfinance"
        except Exception:
            pass

    return _gerar_serie_simulada(periodos=120, semente=42), "simulado_local"


def calcular_rsi(serie_fechamento: pd.Series, janela: int = 14) -> pd.Series:
    delta = serie_fechamento.diff()
    ganho = delta.clip(lower=0.0)
    perda = -delta.clip(upper=0.0)

    media_ganho = ganho.ewm(alpha=1.0 / janela, min_periods=janela, adjust=False).mean()
    media_perda = perda.ewm(alpha=1.0 / janela, min_periods=janela, adjust=False).mean()

    rs = media_ganho / media_perda.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def executar_backtest(
    df: pd.DataFrame,
    media_rapida: int = 9,
    media_lenta: int = 21,
    janela_rsi: int = 14,
    rsi_compra: float = 35.0,
    rsi_venda: float = 70.0,
) -> dict:
    if len(df) <= max(media_rapida, media_lenta, janela_rsi):
        raise ValueError("Serie historica curta para os parametros escolhidos.")

    dados = df.copy()
    dados["sma_rapida"] = dados["Close"].rolling(window=media_rapida).mean()
    dados["sma_lenta"] = dados["Close"].rolling(window=media_lenta).mean()
    dados["rsi"] = calcular_rsi(dados["Close"], janela=janela_rsi)
    dados["retorno_ativo"] = dados["Close"].pct_change().fillna(0.0)

    # Sinal: comprado (1) quando media rapida > media lenta ou RSI sobrevendido; fora (0) quando RSI sobrecomprado ou cruzamento de baixa
    sinal = np.zeros(len(dados), dtype=int)
    posicao = 0
    for i in range(len(dados)):
        r = dados["rsi"].iloc[i]
        fast = dados["sma_rapida"].iloc[i]
        slow = dados["sma_lenta"].iloc[i]

        if not math.isnan(fast) and not math.isnan(slow):
            if fast > slow and r < rsi_venda:
                posicao = 1
            elif fast < slow or r > rsi_venda:
                posicao = 0
            elif r < rsi_compra:
                posicao = 1
        sinal[i] = posicao

    dados["posicao_anterior"] = pd.Series(sinal, index=dados.index).shift(1).fillna(0).astype(int)
    dados["retorno_estrategia"] = dados["posicao_anterior"] * dados["retorno_ativo"]

    curva_capital = (1.0 + dados["retorno_estrategia"]).cumprod()
    pico = curva_capital.cummax()
    drawdown = (curva_capital - pico) / pico
    max_drawdown_pct = round(float(abs(drawdown.min()) * 100.0), 2)

    operacoes_ativas = dados[dados["posicao_anterior"] == 1]["retorno_estrategia"]
    total_trades = int((dados["posicao_anterior"].diff().abs() == 1).sum())
    acertos = int((operacoes_ativas > 0).sum())
    taxa_acerto_pct = round((acertos / len(operacoes_ativas) * 100.0), 2) if len(operacoes_ativas) > 0 else 0.0
    retorno_total_pct = round(float((curva_capital.iloc[-1] - 1.0) * 100.0), 2)

    ultimo_rsi = round(float(dados["rsi"].iloc[-1]), 2)
    sinal_atual = "COMPRA" if sinal[-1] == 1 else "NEUTRO/VENDA"

    return {
        "total_candles": int(len(dados)),
        "sinal_atual": sinal_atual,
        "ultimo_rsi": ultimo_rsi,
        "retorno_total_pct": retorno_total_pct,
        "taxa_acerto_pct": taxa_acerto_pct,
        "max_drawdown_pct": max_drawdown_pct,
        "transicoes_sinal": total_trades,
        "preco_final": round(float(dados["Close"].iloc[-1]), 4),
    }
