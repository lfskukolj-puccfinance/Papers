"""
hedge_dinamico.py  (v2)
=======================
Hedge estático vs. dinâmico (MQO, EWMA, DCC-GARCH) com custos de transação e
banda de inércia, avaliação estritamente fora da amostra. Implementa a
metodologia da Seção 4 do artigo, na mesma notação.

Notação (Seção 4.10)
--------------------
  h*_t   razão-alvo (estimador)           h_exec_t  razão executada
  m      frequência de verificação (dias) delta     largura da banda
  c      custo por unidade negociada      kappa     carregamento/margem diário
  c_roll custo de rolagem                 phi       aversão ao risco
  p      nível de cauda (ES_p)            ell, B    bloco e réplicas do bootstrap
  W, K   janela de estimação e reestimação (dias);  n_train = N_train

Convenções
----------
- rS, rF: retornos logarítmicos diários da carteira (à vista) e do futuro.
- h*_t usa apenas informação até t-1. A razão h_exec_t é aplicada ao retorno do dia t.
- r_H,t = rS_t - h_exec_t * rF_t - c|Δh_exec_t| - kappa|h_exec_t| - c_roll|h_exec_t|·1{rolagem}
- Toda avaliação recomeça do zero na janela avaliada (h_0 = 0; o custo de entrada é cobrado).

O que mudou em relação à v1
---------------------------
 1. Notação do artigo (phi, p, kappa, ell) e custo de rolagem (c_roll + máscara de rolagem).
 2. Banda "até a borda" (mode="edge") além de "até o alvo" (mode="target").
 3. Número inteiro de contratos (parâmetro `lot`) e retornos simples (`simple=True`).
 4. δ* escolhido FORA da janela de avaliação: janela de seleção [T0,T1) + avaliação [T1,T],
    e variante com seleção em janela expansiva. A v1 escolhia δ na própria amostra avaliada.
 5. Fronteira custo x risco por (modelo, m, δ, modo); resultados por regime (calmaria/estresse).
 6. Inferência: Diebold-Mariano, bootstrap em blocos e Model Confidence Set (Hansen et al., 2011).
 7. DCC: checagem de convergência/estacionariedade dos GARCH, com reaproveitamento dos
    parâmetros anteriores se o ajuste falhar (contador de falhas é impresso).
 8. Construção de séries contínuas de futuros por contrato e máscara de rolagem.
 9. Critério de seleção de δ* configurável (`select_by`). O padrão deixou de ser a utilidade com a média
    amostral, que é dominada por ruído: veja `_score`.
10. Grade de δ proporcional ao desvio-padrão de h* na janela de seleção (`delta_mode="std"`),
    com aviso quando δ* cai no limite superior da grade.
11. Testes: coluna com a diferença de redução de variância em pontos percentuais, além da razão de variâncias.
12. Dados gratuitos (seção 5b): Yahoo Finance, índice como proxy do futuro e séries contínuas com rolagem neutralizada.
13. Figuras do artigo (seção 6b): `paper_figures`; a série de razões-alvo agora também é salva em CSV.
14. Testes também contra o MQO em janela móvel (benchmark simples mais exigente): `testes_vs_rolling`.
15. Posição inicial da avaliação = média de h* dos `h0_window` dias anteriores (evita que uma banda larga congele o
    h* de um único dia).
16. `data_quality_report` e `drop_flagged_days`: diagnóstico de falhas de dados (dias de maior divergência r_S x r_F).
17. Robustez (seção 6c): `run_robustness`, `scenario_summary`, `fig_robustez` (inclui GJR-GARCH no DCC).
18. Várias carteiras (seção 6d): `basket_study`, `basket_summary`, `fig_basket_study`.

Dependências: numpy, pandas, scipy, arch   (pip install arch)
"""
from __future__ import annotations

import argparse
import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize
from scipy.stats import norm

TRADING_DAYS = 252


# ======================================================================
# 0. CONFIGURAÇÃO
# ======================================================================
@dataclass
class Config:
    n_train: int = 1000            # N_train: janela inicial de estimação (~4 anos)
    window_ols: int = 250          # W do MQO em janela móvel
    window_dcc: int = 1000         # W do DCC-GARCH
    refit_every: int = 21          # K: reestimação (dias)
    lam: float = 0.94              # lambda do EWMA
    c: float = 0.0002              # custo por unidade de nocional negociada (AJUSTE à B3)
    kappa: float = 0.0             # carregamento/margem diário (AJUSTE)
    c_roll: float = 0.0            # custo de rolagem por unidade de nocional rolado (AJUSTE)
    phi: float = 5.0               # aversão ao risco
    p: float = 0.05                # nível de cauda do ES
    delta_mode: str = "std"        # "std": grade em múltiplos do desvio-padrão de h*; "abs": usa `deltas`
    deltas_sd: tuple = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)   # múltiplos de sd(h*) (modo "std")
    deltas: tuple = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)       # valores absolutos (modo "abs")
    every_grid: tuple = (1, 5, 21)  # m: diário, semanal, mensal
    mode: str = "target"           # regra principal: "target" ou "edge"
    select_days: int = 504         # tamanho da janela de seleção de δ* (~2 anos)
    reselect_every: int = 63       # reseleção na janela expansiva (dias)
    h0_window: int = 21            # posição inicial da avaliação: média de h* dos N dias anteriores (0: h* de um dia)
    select_by: str = "cost_var"    # critério de δ*: "cost_var" | "utility" | "variance" | "es" | "var_tol"
    select_tol: float = 0.005      # "var_tol": maior δ com variância <= (1+tol) x mínima (sensível a tol)
    simple: bool = False           # True: agrega com retornos simples (robustez)
    lot: float | None = None       # h correspondente a 1 contrato (valor do contrato / valor da carteira)
    n_boot: int = 2000             # B
    ell: int = 20                  # comprimento do bloco
    seed: int = 0
    gjr: bool = False                  # True: GJR-GARCH (assimétrico) no 1º passo do DCC


# ======================================================================
# 1. ESTIMADORES DA RAZÃO-ALVO h*_t  (Seção 4.3)
# ======================================================================
def ols_hedge(rS, rF, n_train, window=250, refit_every=21, rolling=True):
    """h = Cov(rS,rF)/Var(rF). rolling=False: estima em [0,n_train) e congela (MQO estático)."""
    rS, rF = np.asarray(rS, float), np.asarray(rF, float)
    n = len(rS)
    h = np.full(n, np.nan)

    def beta(a, b):
        return np.cov(a, b, ddof=1)[0, 1] / np.var(b, ddof=1)

    if not rolling:
        h[n_train:] = beta(rS[:n_train], rF[:n_train])
        return h
    for t0 in range(n_train, n, refit_every):
        t1 = min(t0 + refit_every, n)
        lo = max(0, t0 - window)
        h[t0:t1] = beta(rS[lo:t0], rF[lo:t0])
    return h


def ewma_hedge(rS, rF, lam=0.94, init_window=60):
    """EWMA (RiskMetrics): h_t = cov_SF,t / var_F,t, com recursão que usa só dados até t-1."""
    rS, rF = np.asarray(rS, float), np.asarray(rF, float)
    n = len(rS)
    var_f, cov_sf = np.empty(n), np.empty(n)
    var_f[0] = np.var(rF[:init_window])
    cov_sf[0] = np.cov(rS[:init_window], rF[:init_window])[0, 1]
    for t in range(1, n):
        var_f[t] = lam * var_f[t - 1] + (1 - lam) * rF[t - 1] ** 2
        cov_sf[t] = lam * cov_sf[t - 1] + (1 - lam) * rS[t - 1] * rF[t - 1]
    return cov_sf / var_f


# --- DCC-GARCH ---------------------------------------------------------
def _garch_spec(r, dist, gjr):
    return arch_model(r, mean="Constant", vol="GARCH", p=1, o=1 if gjr else 0, q=1,
                      dist="t" if dist == "t" else "normal")


def _garch_ok(fit, gjr):
    """Convergiu e satisfaz omega>0 e alpha+beta(+gamma/2)<1 (estacionariedade)."""
    if fit.convergence_flag != 0:
        return False
    pr = fit.params
    persist = pr["alpha[1]"] + pr["beta[1]"] + (0.5 * pr["gamma[1]"] if gjr else 0.0)
    return bool(pr["omega"] > 0 and persist < 1.0)


def _dcc_filter(z, a, b, Qbar):
    """rho[t] = correlação PREVISTA para t com z até t-1 (Q_t = (1-a-b)Qbar + a z z' + b Q_{t-1})."""
    T = len(z)
    c = 1.0 - a - b
    q11, q12, q22 = Qbar[0, 0], Qbar[0, 1], Qbar[1, 1]
    b11, b12, b22 = c * q11, c * q12, c * q22
    rho = np.empty(T)
    for t in range(T):
        if t > 0:
            z1, z2 = z[t - 1]
            q11 = b11 + a * z1 * z1 + b * q11
            q12 = b12 + a * z1 * z2 + b * q12
            q22 = b22 + a * z2 * z2 + b * q22
        rho[t] = q12 / np.sqrt(q11 * q22)
    return rho


def _dcc_negloglik(params, z, Qbar):
    """-L_C: log-verossimilhança gaussiana (QML) da parte de correlação."""
    a, b = params
    if a < 0 or b < 0 or a + b >= 0.9999:
        return 1e10
    rho = np.clip(_dcc_filter(z, a, b, Qbar), -0.9999, 0.9999)
    one_m = 1.0 - rho ** 2
    quad = (z[:, 0] ** 2 + z[:, 1] ** 2 - 2 * rho * z[:, 0] * z[:, 1]) / one_m
    ll = np.log(one_m) + quad - (z[:, 0] ** 2 + z[:, 1] ** 2)
    return 0.5 * ll.sum()


def dcc_hedge(rS, rF, n_train, window=1000, refit_every=21, dist="t", gjr=False):
    """
    h*_t = rho_t * sigma_S,t / sigma_F,t  (DCC-GARCH bivariado, Engle 2002), em dois passos.
    Reestima a cada `refit_every` dias com a janela [t0-window, t0); entre reestimações o
    filtro roda diariamente com parâmetros fixos. Qbar é calculado SÓ com a janela de
    estimação (sem informação posterior). Se um GARCH não converge ou viola a
    estacionariedade, reaproveita os parâmetros da reestimação anterior.
    """
    rS = 100.0 * np.asarray(rS, float)   # escala em % (estabilidade numérica)
    rF = 100.0 * np.asarray(rF, float)
    n = len(rS)
    h = np.full(n, np.nan)
    prev = [None, None]
    n_fallback = 0
    warm = np.array([0.02, 0.95])

    for t0 in range(n_train, n, refit_every):
        t1 = min(t0 + refit_every, n)
        lo = max(0, t0 - window)
        ntr = t0 - lo

        sig, resid = [], []
        for i, r in enumerate((rS, rF)):
            fit = _garch_spec(r[lo:t0], dist, gjr).fit(disp="off", show_warning=False)
            params = fit.params
            if not _garch_ok(fit, gjr):
                if prev[i] is not None:
                    params = prev[i]
                    n_fallback += 1
            else:
                prev[i] = fit.params
            filt = _garch_spec(r[lo:t1], dist, gjr).fix(params)
            sig.append(np.asarray(filt.conditional_volatility))
            resid.append(np.asarray(filt.resid))

        z = np.column_stack([resid[0] / sig[0], resid[1] / sig[1]])
        Qbar = (z[:ntr].T @ z[:ntr]) / ntr
        opt = minimize(_dcc_negloglik, x0=warm, args=(z[:ntr], Qbar), method="L-BFGS-B",
                       bounds=[(1e-6, 0.5), (1e-6, 0.9998)])
        a, b = opt.x
        warm = opt.x                                   # ponto inicial da próxima reestimação
        rho = _dcc_filter(z, a, b, Qbar)
        h[t0:t1] = rho[ntr:] * sig[0][ntr:] / sig[1][ntr:]

    if n_fallback:
        warnings.warn(f"dcc_hedge: {n_fallback} ajustes GARCH reaproveitaram parâmetros anteriores.")
    return h


# ======================================================================
# 2. REBALANCEAMENTO, CUSTOS E BACKTEST  (Seções 4.5 e 4.6)
# ======================================================================
def apply_rebalance(h_target, delta=0.0, every=1, mode="target", lot=None, h0=None):
    """
    Posição executada a partir da razão-alvo.
      every : m, verifica ajuste a cada `every` dias (1=diário, 5=semanal, 21=mensal)
      delta : δ, banda (escalar ou vetor por dia, p.ex. na seleção expansiva)
      mode  : "target" leva a posição ao alvo quando |h* - h_exec| > δ;
              "edge"   leva só até a borda da banda (Constantinides; Davis-Norman)
      lot   : h de 1 contrato (escalar/vetor); None = contratos contínuos
      h0    : posição inicial; None = h*_0. (A entrada inicial é cobrada em `backtest`.)
    """
    h_target = np.asarray(h_target, float)
    n = len(h_target)
    delta = np.broadcast_to(np.asarray(delta, float), (n,))
    lots = None if lot is None else np.broadcast_to(np.asarray(lot, float), (n,))

    def snap(x, i):
        return x if lots is None else np.round(x / lots[i]) * lots[i]

    h_exec = np.empty(n)
    cur = snap(h_target[0] if h0 is None else h0, 0)
    h_exec[0] = cur
    for i in range(1, n):
        gap = h_target[i] - cur
        if i % every == 0 and abs(gap) > delta[i]:
            if mode == "target":
                cur = snap(h_target[i], i)
            elif mode == "edge":
                cur = snap(cur + np.sign(gap) * (abs(gap) - delta[i]), i)
            else:
                raise ValueError("mode deve ser 'target' ou 'edge'")
        h_exec[i] = cur
    return h_exec


def backtest(rS, rF, h_exec, c=0.0002, kappa=0.0, c_roll=0.0, roll_mask=None, simple=False):
    """
    Retorno líquido diário. Custos: c|Δh| + kappa|h| + c_roll|h|·1{rolagem}.
    simple=True converte os retornos log em simples antes de agregar (robustez).
    Devolve (r_net, |Δh|, custos).
    """
    rS, rF, h = (np.asarray(x, float) for x in (rS, rF, h_exec))
    if simple:
        rS, rF = np.expm1(rS), np.expm1(rF)
    dh = np.abs(np.diff(h, prepend=0.0))
    costs = c * dh + kappa * np.abs(h)
    if roll_mask is not None and c_roll:
        costs = costs + c_roll * np.abs(h) * np.asarray(roll_mask, float)
    return rS - h * rF - costs, dh, costs


# ======================================================================
# 3. MÉTRICAS E TESTES  (Seções 4.7 a 4.9)
# ======================================================================
def to_kind(r, simple):
    r = np.asarray(r, float)
    return np.expm1(r) if simple else r


def max_drawdown(r, simple=False):
    wealth = np.cumprod(1.0 + r) if simple else np.exp(np.cumsum(r))
    peak = np.maximum.accumulate(wealth)
    return float(np.max(1.0 - wealth / peak))


def utility(r, phi=5.0):
    """U = mu_a - (phi/2) sigma2_a, anualizados."""
    r = np.asarray(r, float)
    return r.mean() * TRADING_DAYS - 0.5 * phi * r.var(ddof=1) * TRADING_DAYS


def u_key(phi):
    return f"Utilidade (φ={phi:g})"


def evaluate(r_net, r_unh, dh, costs, phi=5.0, p=0.05, simple=False):
    """Métricas de uma estratégia. r_unh: retorno da carteira sem hedge, no mesmo tipo (log/simples)."""
    r_net, r_unh = np.asarray(r_net, float), np.asarray(r_unh, float)
    cut = np.quantile(r_net, p)
    return {
        "Red. variância (%)": 100 * (1 - r_net.var(ddof=1) / r_unh.var(ddof=1)),
        "Vol anual (%)": 100 * np.sqrt(r_net.var(ddof=1) * TRADING_DAYS),
        f"ES {int(round((1 - p) * 100))}% diário (%)": -100 * r_net[r_net <= cut].mean(),
        "Retorno anual (%)": 100 * r_net.mean() * TRADING_DAYS,
        u_key(phi): utility(r_net, phi),
        "Max drawdown (%)": 100 * max_drawdown(r_net, simple),
        "Turnover anual": dh.sum() * TRADING_DAYS / len(dh),
        "Custo anual (bps)": 1e4 * costs.sum() * TRADING_DAYS / len(costs),
    }


def diebold_mariano(r_a, r_b):
    """DM sobre perdas r_H^2, variância de longo prazo de Newey-West (Bartlett, L=⌊T^(1/3)⌋).
    Estatística < 0: A tem perda menor que B. Devolve (estatística, p-valor bilateral)."""
    d = np.asarray(r_a) ** 2 - np.asarray(r_b) ** 2
    n = len(d)
    L = int(np.floor(n ** (1 / 3)))
    dc = d - d.mean()
    lrv = dc @ dc / n
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / np.sqrt(lrv / n)
    return stat, 2 * (1 - norm.cdf(abs(stat)))


def bootstrap_var_ratio(r_a, r_b, n_boot=2000, ell=20, seed=0):
    """Bootstrap em blocos móveis (pares preservados) de Var(A)/Var(B). Devolve (razão, IC95%)."""
    r_a, r_b = np.asarray(r_a), np.asarray(r_b)
    n = len(r_a)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / ell))
    starts = rng.integers(0, n - ell + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(ell)[None, None, :]).reshape(n_boot, -1)[:, :n]
    ratios = r_a[idx].var(axis=1, ddof=1) / r_b[idx].var(axis=1, ddof=1)
    return r_a.var(ddof=1) / r_b.var(ddof=1), np.quantile(ratios, [0.025, 0.975])


def model_confidence_set(net_returns: dict, size=0.10, reps=1000, ell=20, seed=0):
    """MCS (Hansen, Lunde e Nason, 2011) sobre perdas r_H^2. Devolve DataFrame com p-valor e pertinência."""
    from arch.bootstrap import MCS
    losses = pd.DataFrame({k: np.asarray(v) ** 2 for k, v in net_returns.items()})
    dup = losses.T.duplicated()                    # perdas idênticas zeram a variância da diferença
    if dup.any():
        print(f"[MCS: removidas estratégias com perdas idênticas a outra: {list(losses.columns[dup.values])}]")
        losses = losses.loc[:, ~dup.values]
    mcs = MCS(losses, size=size, reps=reps, block_size=ell, method="r", seed=seed)
    mcs.compute()
    out = mcs.pvalues.copy()
    out.columns = ["p-valor MCS"]
    out["No MCS"] = [k in set(mcs.included) for k in out.index]
    return out


def stress_mask(rF, window=21, q=0.80, min_hist=252):
    """
    Regime de estresse CAUSAL: vol realizada de `window` dias (até t-1) acima do quantil q
    do histórico de vol até t-1. Dias sem histórico mínimo contam como calmaria.
    Para eventos específicos (2008, 2015-16, 2020), passe uma máscara própria.
    """
    vol = pd.Series(np.asarray(rF, float)).rolling(window).std().shift(1)
    thr = vol.expanding(min_periods=min_hist).quantile(q).shift(1)
    return (vol > thr).fillna(False).values


# ======================================================================
# 4. FRONTEIRA E SELEÇÃO DE δ  (Seção 4.8)
# ======================================================================
def _run(rS, rF, h_t, cfg: Config, roll_mask=None, delta=0.0, every=1, mode=None, costs_on=True, h0=None):
    mode = mode or cfg.mode
    h_exec = apply_rebalance(h_t, delta=delta, every=every, mode=mode, lot=cfg.lot, h0=h0)
    kw = dict(c=cfg.c, kappa=cfg.kappa, c_roll=cfg.c_roll) if costs_on else dict(c=0.0, kappa=0.0, c_roll=0.0)
    return backtest(rS, rF, h_exec, roll_mask=roll_mask, simple=cfg.simple, **kw)


def delta_grid(h_t, cfg: Config, n_scale=None):
    """
    Grade de δ de um estimador. Modo "std": múltiplos do desvio-padrão de h* na janela de seleção
    (as primeiras `select_days` observações fora da amostra), de modo que a grade tenha a mesma
    escala em hedge direto (h* quase constante) e cruzado (h* volátil) e não use dados posteriores.
    Devolve (grade de δ, sd de h* ou None).
    """
    if cfg.delta_mode == "abs":
        return np.array(cfg.deltas, float), None
    n_scale = n_scale or cfg.select_days
    sd = float(np.nanstd(np.asarray(h_t[:n_scale], float), ddof=1))
    return np.array(cfg.deltas_sd, float) * sd, sd


def delta_frontier(rS, rF, h_t, cfg: Config, roll_mask=None, every=1, mode=None, deltas=None, scale=None):
    """Fronteira custo x risco: uma linha por δ (Figura 2). `scale` = sd(h*), para reportar δ em σ."""
    deltas = cfg.deltas if deltas is None else deltas
    rU = to_kind(rS, cfg.simple)
    rows = []
    for d in deltas:
        r, dh, cs = _run(rS, rF, h_t, cfg, roll_mask, d, every, mode)
        row = evaluate(r, rU, dh, cs, cfg.phi, cfg.p, cfg.simple)
        row["delta"] = float(d)
        row["delta_sd"] = float(d) / scale if scale else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("delta")


def _score(r, costs, cfg: Config):
    """
    Pontuação (a maximizar) de uma estratégia na janela de seleção.
      cost_var : -(phi/2)·variância anual - custo anual médio. É a utilidade média-variância SEM a média
                 amostral de r_S - h·r_F, que é ruído e domina a utilidade (a média de r_H quase não
                 depende de δ no que é economicamente relevante). Preserva o trade-off custo x risco.
      utility  : utilidade média-variância completa (comportamento da v2.0).
      variance : -variância (ignora custos, pois eles quase não alteram a variância).
      es       : -ES_p.
    """
    r, costs = np.asarray(r, float), np.asarray(costs, float)
    if cfg.select_by == "cost_var":
        return -0.5 * cfg.phi * r.var(ddof=1) * TRADING_DAYS - costs.mean() * TRADING_DAYS
    if cfg.select_by == "utility":
        return utility(r, cfg.phi)
    if cfg.select_by == "variance":
        return -r.var(ddof=1)
    if cfg.select_by == "es":
        return r[r <= np.quantile(r, cfg.p)].mean()
    raise ValueError("select_by inválido: " + str(cfg.select_by))


def choose_delta(stats: dict, cfg: Config):
    """stats: {δ: (r_net, custos)}. Devolve (δ*, Series de pontuações). Empate: o menor δ."""
    ds = sorted(stats)
    if cfg.select_by == "var_tol":      # regra de inércia: o MAIOR δ cuja variância é quase a mínima
        v = pd.Series({d: np.var(stats[d][0], ddof=1) for d in ds})
        ok = [d for d in ds if v[d] <= (1 + cfg.select_tol) * v.min()]
        return float(max(ok)), -v
    sc = pd.Series({d: _score(stats[d][0], stats[d][1], cfg) for d in ds})
    top = sc.max()
    return float(min(d for d in ds if sc[d] >= top - 1e-12)), sc


def select_delta(rS, rF, h_t, cfg: Config, roll_mask=None, every=1, split=None, deltas=None):
    """δ* na janela de seleção [0, split), com estratégias de δ fixo desde o início, pelo critério `select_by`."""
    split = split or cfg.select_days
    deltas = cfg.deltas if deltas is None else deltas
    stats = {}
    for d in deltas:
        r, _, cs = _run(rS[:split], rF[:split], h_t[:split], cfg,
                        None if roll_mask is None else roll_mask[:split], d, every)
        stats[float(d)] = (r, cs)
    return choose_delta(stats, cfg)


def expanding_delta(rS, rF, h_t, cfg: Config, roll_mask=None, every=1, start=None, deltas=None):
    """
    Seleção em janela expansiva: a cada `reselect_every` dias escolhe δ, pelo critério `select_by`, entre as
    estratégias de δ fixo em [0, s) e o aplica em [s, s+reselect). Devolve o vetor δ_t a partir de `start`.
    """
    start = start or cfg.select_days
    deltas = cfg.deltas if deltas is None else deltas
    n = len(h_t)
    paths = {}
    for d in deltas:
        r, _, cs = _run(rS, rF, h_t, cfg, roll_mask, d, every)
        paths[float(d)] = (r, cs)
    delta_t = np.full(n, np.nan)
    for s in range(start, n, cfg.reselect_every):
        best, _ = choose_delta({d: (p[0][:s], p[1][:s]) for d, p in paths.items()}, cfg)
        delta_t[s:min(s + cfg.reselect_every, n)] = best
    return delta_t[start:]


# ======================================================================
# 5. DADOS
# ======================================================================
def ind_roll_mask(index, days_before=2):
    """
    Máscara de rolagem APROXIMADA do IND: vencimento na quarta-feira mais próxima do dia 15
    dos meses pares; rolagem `days_before` pregões antes; o custo cai no 1º dia do novo contrato.
    ATENÇÃO: confirme o calendário oficial da B3 e use `active_contracts` com datas reais.
    """
    index = pd.DatetimeIndex(index)
    mask = np.zeros(len(index), bool)
    for y in range(index[0].year, index[-1].year + 1):
        for mth in (2, 4, 6, 8, 10, 12):
            d15 = pd.Timestamp(y, mth, 15)
            exp = d15 + pd.Timedelta(days=(2 - d15.weekday() + 3) % 7 - 3)   # quarta mais próxima
            k = index.searchsorted(exp, side="right") - 1 - days_before
            if 0 <= k + 1 < len(index) and k >= 0:
                mask[k + 1] = True
    mask[0] = False
    return mask


def active_contracts(index, expiries: dict, roll_days_before=2):
    """Contrato mantido em cada dia de retorno (de t-1 a t): o de menor vencimento ainda não rolado."""
    index = pd.DatetimeIndex(index)
    order = sorted(expiries, key=lambda c: expiries[c])
    roll_pos = {c: index.searchsorted(pd.Timestamp(expiries[c]), side="right") - 1 - roll_days_before
                for c in order}
    act = []
    for i in range(len(index)):
        act.append(next((c for c in order if i <= roll_pos[c]), order[-1]))
    return pd.Series(act, index=index)


def futures_returns_from_contracts(prices_wide: pd.DataFrame, active: pd.Series):
    """Retorno log do futuro DENTRO de cada contrato (sem salto de rolagem) e máscara de rolagem."""
    lp = np.log(prices_wide.reindex(active.index))
    prev = lp.shift(1)
    r = pd.Series(np.nan, index=active.index)
    for c in active.unique():
        m_ = active == c
        r[m_] = (lp[c] - prev[c])[m_]
    roll = (active != active.shift(1)).to_numpy(copy=True)
    roll[0] = False
    return r, roll


def load_real_data(path_spot, path_fut_wide, path_expiries, col_spot="close",
                   roll_days_before=2):
    """
    path_spot: CSV (data, close) AJUSTADO por proventos/desdobramentos.
    path_fut_wide: CSV com data no índice e uma coluna de preço por contrato (ex.: INDG26).
    path_expiries: CSV com colunas contract, expiry.
    Devolve (DataFrame com S e F, máscara de rolagem).
    """
    s = pd.read_csv(path_spot, index_col=0, parse_dates=True)[col_spot]
    f = pd.read_csv(path_fut_wide, index_col=0, parse_dates=True)
    ex = pd.read_csv(path_expiries, parse_dates=["expiry"]).set_index("contract")["expiry"].to_dict()
    idx = s.index.intersection(f.index)
    act = active_contracts(idx, ex, roll_days_before)
    rF, roll = futures_returns_from_contracts(f, act)
    rS = np.log(s.reindex(idx)).diff()
    df = pd.concat([rS, rF], axis=1, keys=["S", "F"])
    ok = df.dropna().index
    keep = df.index.isin(ok)
    return df[keep], roll[keep]


def simulate_data(n=3500, seed=42, kind="cross"):
    """
    Dados sintéticos para testar o pipeline (NÃO tire conclusões deles).
    kind="cross": carteira com beta e risco idiossincrático maiores em dois períodos de estresse.
    kind="direct": carteira ≈ o próprio índice do futuro (correlação ~1, h* ~ 1).
    """
    rng = np.random.default_rng(seed)
    nu = 6
    eps = rng.standard_t(nu, n) / np.sqrt(nu / (nu - 2))
    omega, alpha, beta = 2e-6, 0.08, 0.90
    sig2 = np.empty(n); mk = np.empty(n)
    sig2[0] = omega / (1 - alpha - beta)
    mk[0] = np.sqrt(sig2[0]) * eps[0]
    for t in range(1, n):
        sig2[t] = omega + alpha * mk[t - 1] ** 2 + beta * sig2[t - 1]
        mk[t] = np.sqrt(sig2[t]) * eps[t]
    stress = np.zeros(n)
    stress[int(n * .63):int(n * .66)] = 1.0
    stress[int(n * .86):int(n * .90)] = 1.0
    stress = pd.Series(stress).rolling(15, min_periods=1, center=True).mean().values
    rF = mk + rng.normal(0, 0.0010 * (1 + stress), n)
    if kind == "direct":
        rS = mk + rng.normal(0, 0.0006, n)
    else:
        rS = (0.95 + 0.30 * stress) * mk + rng.normal(0, 0.0040 * (1 + 2 * stress), n)
    idx = pd.bdate_range("2010-01-04", periods=n)
    return pd.DataFrame({"S": rS, "F": rF}, index=idx)


# ======================================================================
# 5b. DADOS GRATUITOS (Yahoo Finance + índice como proxy do futuro)
# ======================================================================
# ATENÇÃO METODOLÓGICA: sem séries de futuros por contrato, o "futuro" é aproximado pelo próprio índice
# (modo "índice") ou por uma série contínua gratuita com os saltos de rolagem neutralizados (modo "contínua").
# Nos dois casos o risco de base (futuro x índice) fica de fora, ou é mal medido. Serve para validar o pipeline e
# como análise preliminar; um artigo precisa declarar isso, ou trazer futuros por contrato.
import re


def download_prices(tickers, start="2008-01-01", end=None):
    """Preços de fechamento AJUSTADOS (proventos e desdobramentos) do Yahoo Finance, via yfinance."""
    import yfinance as yf
    if isinstance(tickers, str):
        tickers = [tickers]
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False)
    px = raw["Close"] if "Close" in raw else raw
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    px = px.dropna(how="all")
    vazios = [c for c in px.columns if px[c].notna().sum() == 0]
    if vazios:   # ticker inexistente/deslistado no Yahoo: coluna toda NaN zeraria a cesta (basket_returns exige todos os ativos)
        warnings.warn(f"download_prices: sem dados no Yahoo, ticker(s) removido(s): {vazios}")
        print(f"[aviso] sem dados no Yahoo, removido(s): {vazios}")
        px = px.drop(columns=vazios)
    px.index = pd.DatetimeIndex(px.index).tz_localize(None)
    return px


def basket_returns(prices: pd.DataFrame, weights: dict | None = None, max_abs_ret=None, return_details=False):
    """
    Retorno log diário de uma cesta com pesos CONSTANTES (rebalanceamento diário). Só usa dias com todos os ativos.
    `max_abs_ret` (ex.: 0.4): descarta os dias em que algum ativo tem |retorno simples| acima do limite, o que costuma ser
    desdobramento/bonificação SEM ajuste nos dados (ex.: -50% num ativo). Cuidado com o limite: quedas reais de 30% existem.
    Devolve (série, nº de dias sem preço), ou (série, nº de dias sem preço, datas descartadas) com return_details=True.
    Atenção: usar a composição ATUAL do índice introduz viés de sobrevivência.
    """
    px = prices.dropna()
    dropped = len(prices) - len(px)
    if weights is None:
        w = np.full(px.shape[1], 1.0 / px.shape[1])
    else:
        w = np.asarray([weights[c] for c in px.columns], float)
        w = w / w.sum()
    simple = px.pct_change().dropna()
    capped = []
    if max_abs_ret:
        bad = (simple.abs().max(axis=1) > max_abs_ret).values
        capped = list(simple.index[bad])
        simple = simple[~bad]
    ser = pd.Series(np.log1p(simple.values @ w), index=simple.index, name="S")
    return (ser, dropped, capped) if return_details else (ser, dropped)


def basket_outlier_report(prices: pd.DataFrame, top=10, cap=0.4):
    """Maiores retornos diários individuais dos ativos da cesta. |r| > cap sugere desdobramento/bonificação sem ajuste."""
    r = prices.dropna().pct_change().dropna()
    absr = r.abs().values
    flat = np.argsort(absr, axis=None)[::-1][:top]
    ii, jj = np.unravel_index(flat, absr.shape)
    out = pd.DataFrame({"data": r.index[ii], "ativo": r.columns[jj], "retorno (%)": 100 * r.values[ii, jj]})
    out["provável evento sem ajuste"] = out["retorno (%)"].abs() > 100 * cap
    return out


_PRICE_NAMES = ("close", "price", "fechamento", "último", "ultimo", "adj close", "adj_close")


def _to_number(x):
    s = str(x).strip().replace(" ", "")
    try:
        if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):          # 169,650  ou  1,234.5
            return float(s.replace(",", ""))
        if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", s):          # 169.650  ou  1.234,5
            return float(s.replace(".", "").replace(",", "."))
        return float(s.replace(",", "."))
    except ValueError:
        return np.nan


def parse_price_csv(path, dayfirst=True, price_col=None):
    """
    Lê um CSV de preços (Investing.com em inglês ou português, Kaggle, etc.): data na 1ª coluna e uma coluna de
    preço (Close, Price, Último...). Aceita separadores de milhar com ponto ou vírgula. Devolve Series ordenada.
    `dayfirst=True` para datas dd/mm/aaaa ou dd.mm.aaaa; use False para mm/dd/aaaa.
    """
    df = pd.read_csv(path, dtype=str)
    col = price_col or next((c for c in df.columns if c.strip().lower() in _PRICE_NAMES), None)
    if col is None:
        raise ValueError(f"coluna de preço não encontrada em {list(df.columns)}; passe price_col=...")
    dates = pd.to_datetime(df[df.columns[0]], dayfirst=dayfirst, errors="coerce")
    ser = pd.Series([_to_number(v) for v in df[col]], index=dates).dropna()
    ser = ser[~ser.index.isna()].sort_index()
    return ser[~ser.index.duplicated(keep="last")]


def fix_continuous_rolls(rF, rI, calendar_mask, k=4.0, before=10, after=3):
    """
    Neutraliza saltos de rolagem numa série CONTÍNUA de futuros. Em cada janela em torno de uma rolagem do calendário
    (aproximado), o dia em que (r_F - r_índice) mais se afasta da mediana, se passar de k desvios robustos (MAD), é
    tratado como dia de rolagem: seu retorno é substituído pelo retorno do índice. Devolve (r_F corrigido, máscara de
    rolagem, datas sinalizadas). INSPECIONE as datas: elas não são verdade absoluta.
    """
    rF = pd.Series(rF).copy()
    rI = pd.Series(rI)
    diff = rF - rI
    med = diff.median()
    mad = 1.4826 * (diff - med).abs().median()
    dev = (diff - med).abs()
    flagged = set()
    for pos in np.flatnonzero(np.asarray(calendar_mask)):
        lo, hi = max(0, pos - before), min(len(diff), pos + after + 1)
        seg = dev.iloc[lo:hi]
        if seg.notna().any() and seg.max() > k * mad:
            flagged.add(lo + int(np.nanargmax(seg.values)))
    flagged = sorted(flagged)
    out = rF.copy()
    out.iloc[flagged] = rI.iloc[flagged]
    roll = np.zeros(len(rF), bool)
    roll[flagged] = True
    return out, roll, rF.index[flagged]


def proxy_dataset(spot_ret: pd.Series, index_px: pd.Series, fut_px: pd.Series | None = None, k=4.0):
    """
    Monta (DataFrame S/F, máscara de rolagem, informações) com dados gratuitos.
      fut_px=None : F = retorno do índice (proxy sem base); rolagem pelo calendário aproximado do IND.
      fut_px      : série contínua de preços do futuro; saltos de rolagem neutralizados por `fix_continuous_rolls`.
    """
    idx = spot_ret.index.intersection(index_px.index)
    if fut_px is not None:
        idx = idx.intersection(fut_px.index)
    rI = np.log(index_px.reindex(idx)).diff()
    rS = spot_ret.reindex(idx)
    cal = ind_roll_mask(idx)
    info = {}
    if fut_px is None:
        rF, roll = rI.copy(), cal
        info["modo"] = "índice como proxy do futuro (sem risco de base); rolagem pelo calendário aproximado"
    else:
        rF_raw = np.log(fut_px.reindex(idx)).diff()
        rF, roll, dates = fix_continuous_rolls(rF_raw, rI, cal, k=k)
        anos = max((idx[-1] - idx[0]).days / 365.25, 1e-9)
        info["modo"] = "série contínua com saltos de rolagem neutralizados"
        info["rolagens_sinalizadas"] = len(dates)
        info["rolagens_por_ano"] = round(len(dates) / anos, 2)           # esperado: ~6 para o IND
        info["datas"] = [d.date().isoformat() for d in dates]
    df = pd.concat([rS, rF], axis=1, keys=["S", "F"])
    ok = df.notna().all(axis=1).values
    df, roll = df[ok], np.asarray(roll)[ok]
    if len(df):
        info["base_vol_anual_pct"] = round(100 * float((df["F"] - np.log(index_px.reindex(df.index)).diff()).std()
                                                       * np.sqrt(TRADING_DAYS)), 2) if fut_px is not None else 0.0
        info["corr_S_F"] = round(float(df["S"].corr(df["F"])), 4)
        info["dias"] = len(df)
    return df, roll, info


def _tests_table(strat: dict, base_name: str, r_unh, cfg: Config):
    """DM, razão de variâncias (bootstrap em blocos) e ΔVR (p.p.) de cada estratégia contra `base_name`."""
    base = strat[base_name][0]
    rows = {}
    for k, v in strat.items():
        if k == base_name:
            continue
        st, pv = diebold_mariano(v[0], base)
        ratio, ci = bootstrap_var_ratio(v[0], base, cfg.n_boot, cfg.ell, cfg.seed)
        dvr = 100 * (base.var(ddof=1) - v[0].var(ddof=1)) / np.asarray(r_unh).var(ddof=1)
        rows[k] = {"DM": st, "p-valor DM": pv, "Razão Var": ratio, "IC95% inf": ci[0], "IC95% sup": ci[1],
                   "Δ Red. var. (p.p.)": dvr}
    return pd.DataFrame(rows).T


def _resid_z(df):
    S, F = df["S"].values, df["F"].values
    b = np.cov(S, F, ddof=1)[0, 1] / np.var(F, ddof=1)
    e = S - b * F
    med = np.median(e)
    mad = 1.4826 * np.median(np.abs(e - med))
    return b, e, (e - med) / mad


def data_quality_report(df: pd.DataFrame, top=10, z_flag=6.0):
    """
    Diagnóstico de qualidade dos dados. Mede a divergência entre r_S e beta·r_F (resíduo do MQO, padronizado por
    desvio robusto/MAD) e lista os `top` dias mais extremos. Num hedge DIRETO (ETF contra o índice) o resíduo deve ser
    minúsculo; dias extremos costumam ser falhas de dados (proventos, preços ruins). Devolve (tabela, resumo).
    """
    b, e, z = _resid_z(df)
    tab = pd.DataFrame({"r_S (%)": 100 * df["S"].values, "r_F (%)": 100 * df["F"].values,
                        "resíduo (%)": 100 * e, "z": z}, index=df.index)
    worst = tab.reindex(tab["z"].abs().sort_values(ascending=False).index).head(top)
    resumo = {"dias": len(df), "corr(S,F)": round(float(np.corrcoef(df["S"], df["F"])[0, 1]), 4),
              "beta (MQO)": round(float(b), 4),
              "vol anual do resíduo (%)": round(100 * float(np.std(e, ddof=1) * np.sqrt(TRADING_DAYS)), 2),
              f"dias com |z|>{z_flag:g}": int((np.abs(z) > z_flag).sum()),
              "dias com r_S=0 e |r_F|>1% (preço parado?)": int(((df["S"].abs() < 1e-12) & (df["F"].abs() > 0.01)).sum())}
    return worst, resumo


def drop_flagged_days(df: pd.DataFrame, roll_mask, z_flag=6.0):
    """Remove os dias com |z| > z_flag (ver `data_quality_report`). Devolve (df, máscara de rolagem, datas removidas).
    Use com critério: em hedge cruzado, resíduos grandes podem ser reais (caudas pesadas)."""
    _, _, z = _resid_z(df)
    keep = np.abs(z) <= z_flag
    return df[keep], np.asarray(roll_mask)[keep], list(df.index[~keep])


def descriptive_stats(cases: dict):
    """
    Tabela 1: estatísticas descritivas dos retornos diários (à vista S e futuro/proxy F) por caso.
    `cases`: {nome: DataFrame com colunas S e F}. Inclui assimetria, curtose em excesso, extremos, correlação S-F e o p-valor
    do teste ARCH-LM (5 defasagens; precisa de statsmodels, que acompanha o `arch`).
    """
    from scipy.stats import kurtosis, skew
    rows = {}
    for nome, d in cases.items():
        corr = float(np.corrcoef(d["S"], d["F"])[0, 1])
        for col, lab in (("S", "à vista"), ("F", "futuro (proxy)")):
            r = d[col].to_numpy(float)
            try:
                from statsmodels.stats.diagnostic import het_arch
                p_arch = float(het_arch(r - r.mean(), nlags=5)[1])
            except Exception:                                   # noqa: BLE001
                p_arch = np.nan
            rows[(nome, lab)] = {"Obs.": len(r), "Média anual (%)": 100 * r.mean() * TRADING_DAYS,
                                 "Vol anual (%)": 100 * r.std(ddof=1) * np.sqrt(TRADING_DAYS), "Assimetria": skew(r),
                                 "Curtose (exc.)": kurtosis(r), "Mín. (%)": 100 * r.min(), "Máx. (%)": 100 * r.max(),
                                 "corr(S,F)": corr, "p-valor ARCH-LM(5)": p_arch}
    out = pd.DataFrame(rows).T
    out.index.names = ["caso", "série"]
    return out


# ======================================================================
# 6. PIPELINE COMPLETO
# ======================================================================
def run_pipeline(name, rets: pd.DataFrame, cfg: Config, roll_mask=None, outdir="resultados"):
    os.makedirs(outdir, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.float_format", "{:,.2f}".format)
    save = lambda df, f: df.to_csv(os.path.join(outdir, f"{name}_{f}.csv"), float_format="%.6f")

    rS, rF = rets["S"].values, rets["F"].values
    n = len(rets)
    ntr = cfg.n_train
    print(f"\n{'=' * 72}\nCASO: {name}   (n={n}, N_train={ntr}, fora da amostra: {n - ntr} dias)\n{'=' * 72}")

    # ---- 1) razões-alvo ---------------------------------------------------
    targets = {
        "Ingênuo (h=1)": np.where(np.arange(n) >= ntr, 1.0, np.nan),
        "MQO estático": ols_hedge(rS, rF, ntr, rolling=False),
        "MQO rolling": ols_hedge(rS, rF, ntr, cfg.window_ols, cfg.refit_every),
        f"EWMA ({cfg.lam:g})": ewma_hedge(rS, rF, cfg.lam),
        "DCC-GARCH (t)": dcc_hedge(rS, rF, ntr, cfg.window_dcc, cfg.refit_every, "t", cfg.gjr),
    }
    dynamic = ["MQO rolling", f"EWMA ({cfg.lam:g})", "DCC-GARCH (t)"]
    S, F = rS[ntr:], rF[ntr:]
    tg = {k: v[ntr:] for k, v in targets.items()}
    rm = None if roll_mask is None else np.asarray(roll_mask)[ntr:]
    stress = stress_mask(rF)[ntr:]
    rU = to_kind(S, cfg.simple)

    diag = pd.DataFrame({k: pd.Series(v).describe()[["mean", "std", "min", "max"]] for k, v in tg.items()}).T
    res = {"cfg": cfg, "dynamic": dynamic, "razao_alvo": diag,
           "targets": pd.DataFrame(tg, index=rets.index[ntr:])}
    save(res["targets"], "razoes_alvo_serie")
    print("\n--- Razão-alvo h* fora da amostra ---")
    print(diag)
    save(diag, "razao_alvo")

    # ---- 2) bruto x líquido, rebalanceamento diário ------------------------
    def table(costs_on):
        rows = {}
        for k, v in tg.items():
            r, dh, cs = _run(S, F, v, cfg, rm, costs_on=costs_on)
            rows[k] = evaluate(r, rU, dh, cs, cfg.phi, cfg.p, cfg.simple)
        return pd.DataFrame(rows).T
    gross, net = table(False), table(True)
    print(f"\n--- Sem hedge: vol anual {100 * S.std(ddof=1) * np.sqrt(TRADING_DAYS):.2f}% ---")
    print("\n--- BRUTO (sem custos), rebalanceamento diário ---"); print(gross)
    print("\n--- LÍQUIDO, rebalanceamento diário (δ=0, m=1) ---"); print(net)
    save(gross, "bruto"); save(net, "liquido_diario")
    res.update(bruto=gross, liquido=net)

    # ---- 3) fronteira completa: modelo x modo x m x δ ----------------------
    grid, scale = {}, {}
    for mdl in dynamic:
        grid[mdl], scale[mdl] = delta_grid(tg[mdl], cfg)
    if cfg.delta_mode == "std":
        print("\n--- Grade de δ em múltiplos de sd(h*) na janela de seleção ---")
        print(pd.DataFrame({m_: {"sd(h*)": scale[m_], "δ máx": grid[m_].max()} for m_ in dynamic}).T)
    res["grade_delta"] = {m_: grid[m_] for m_ in dynamic}
    parts = []
    for mdl in dynamic:
        for mode in ("target", "edge"):
            for m_ in cfg.every_grid:
                fr = delta_frontier(S, F, tg[mdl], cfg, rm, every=m_, mode=mode,
                                    deltas=grid[mdl], scale=scale[mdl])
                fr.insert(0, "m", m_); fr.insert(0, "modo", mode); fr.insert(0, "modelo", mdl)
                parts.append(fr.reset_index())
    frontier = pd.concat(parts, ignore_index=True)
    save(frontier, "fronteira")
    res["fronteira"] = frontier
    show = frontier[(frontier.modelo == "DCC-GARCH (t)") & (frontier.modo == cfg.mode) & (frontier.m == 1)]
    print(f"\n--- Fronteira, DCC-GARCH, m=1, modo={cfg.mode} ---")
    print(show.drop(columns=["modelo", "modo", "m"]).set_index("delta"))

    # ---- 4) δ* fora da janela de avaliação ---------------------------------
    sp = cfg.select_days
    if n - ntr <= sp + 252:
        print("\n[aviso] janela fora da amostra curta demais para separar seleção e avaliação.")
        return res
    Se, Fe = S[sp:], F[sp:]
    rUe = to_kind(Se, cfg.simple)
    rme = None if rm is None else rm[sp:]
    stress_e = stress[sp:]

    def h0_of(h_full):
        """Posição inicial da avaliação: média de h* dos `h0_window` dias ANTERIORES a T1 (só passado)."""
        if cfg.h0_window <= 0:
            return None
        seg = np.asarray(h_full[max(0, sp - cfg.h0_window):sp], float)
        return float(np.nanmean(seg)) if np.isfinite(seg).any() else None

    strat = {}   # nome -> (r_net, dh, costs)
    for k in ("Ingênuo (h=1)", "MQO estático"):
        strat[k] = _run(Se, Fe, tg[k][sp:], cfg, rme, h0=h0_of(tg[k]))
    chosen, avisos = {}, []
    for mdl in dynamic:
        gmax = float(np.max(grid[mdl]))
        d_star, _ = select_delta(S, F, tg[mdl], cfg, rm, every=1, split=sp, deltas=grid[mdl])
        chosen[mdl] = d_star
        if gmax > 0 and d_star >= gmax - 1e-12:
            avisos.append(f"{mdl}: δ* no LIMITE SUPERIOR da grade ({d_star:.3g}); amplie a grade.")
        h0_m = h0_of(tg[mdl])
        strat[f"{mdl}, δ=0"] = _run(Se, Fe, tg[mdl][sp:], cfg, rme, delta=0.0, h0=h0_m)
        strat[f"{mdl}, δ*={d_star:.3g}"] = _run(Se, Fe, tg[mdl][sp:], cfg, rme, delta=d_star, h0=h0_m)
        dl = expanding_delta(S, F, tg[mdl], cfg, rm, every=1, start=sp, deltas=grid[mdl])
        share = float(np.mean(dl >= gmax - 1e-12)) if gmax > 0 else 0.0
        if share > 0.5:
            avisos.append(f"{mdl}: seleção expansiva no limite superior em {100 * share:.0f}% dos dias.")
        strat[f"{mdl}, δ* expansivo"] = _run(Se, Fe, tg[mdl][sp:], cfg, rme, delta=dl, h0=h0_m)

    sel = pd.DataFrame({k: evaluate(v[0], rUe, v[1], v[2], cfg.phi, cfg.p, cfg.simple)
                        for k, v in strat.items()}).T
    desc = {k: (f"{v:.3g} ({v / scale[k]:.2g}σ)" if scale[k] else f"{v:.3g}") for k, v in chosen.items()}
    print(f"\n--- AVALIAÇÃO em [T1,T] ({len(Se)} dias); δ* escolhido nos {sp} dias anteriores "
          f"(critério: {cfg.select_by}): {desc} ---")
    print(sel)
    for a in avisos:
        print("[aviso] " + a)
    save(sel, "avaliacao_delta_selecionado")
    res.update(avaliacao=sel, delta_escolhido=chosen, avisos_grade=avisos)

    # ---- 5) regimes (H4) ---------------------------------------------------
    reg = {}
    for k, (r, dh, cs) in strat.items():
        for lab, mk in (("calmaria", ~stress_e), ("estresse", stress_e)):
            if mk.sum() >= 20:
                reg[(k, lab)] = evaluate(r[mk], rUe[mk], dh[mk], cs[mk], cfg.phi, cfg.p, cfg.simple)
    regimes = pd.DataFrame(reg).T
    regimes.index.names = ["estratégia", "regime"]
    print(f"\n--- Por regime (estresse = {100 * stress_e.mean():.1f}% dos dias) ---")
    print(regimes[["Red. variância (%)", u_key(cfg.phi), "Turnover anual", "Custo anual (bps)"]])
    save(regimes, "regimes")
    res["regimes"] = regimes

    # ---- 6) testes: cada estratégia vs MQO estático e vs MQO rolling --------
    tests = _tests_table(strat, "MQO estático", rUe, cfg)
    tests_roll = _tests_table(strat, "MQO rolling, δ=0", rUe, cfg)
    cab = "(DM; razão de variâncias com bootstrap; Δ em p.p. de redução de variância)"
    print(f"\n--- Testes vs MQO estático {cab} ---"); print(tests)
    print(f"\n--- Testes vs MQO rolling, o benchmark simples mais exigente {cab} ---"); print(tests_roll)
    save(tests, "testes"); save(tests_roll, "testes_vs_rolling")
    res["testes"], res["testes_vs_rolling"] = tests, tests_roll
    try:
        mcs = model_confidence_set({k: v[0] for k, v in strat.items()}, 0.10, 1000, cfg.ell, cfg.seed)
        print("\n--- Model Confidence Set (10%) sobre perdas r_H^2 ---")
        print(mcs)
        save(mcs, "mcs")
        res["mcs"] = mcs
    except Exception as e:                                    # noqa: BLE001
        print(f"\n[MCS não calculado: {e}]")
    return res


# ======================================================================
# 6b. FIGURAS DO ARTIGO (300 dpi, rótulos em português, decimais com vírgula)
# ======================================================================
_YK, _XK = "Red. variância (%)", "Custo anual (bps)"
_COR = {"EWMA (0.94)": "#d95f02", "DCC-GARCH (t)": "#1b9e77", "MQO rolling": "#7570b3"}
_NOME_CASO = {"direto": "Hedge direto", "direct": "Hedge direto", "cruzado": "Hedge cruzado", "cross": "Hedge cruzado",
              "cruzado_alt": "Hedge cruzado (cesta alternativa)"}


def _pt(x, _pos=None):
    return f"{x:g}".replace(".", ",")


# Nomes internos (chaves das tabelas e dos CSVs) -> rótulos exibidos nas figuras, na notação do artigo
_ROTULO = {"MQO rolling": "MQO em janela móvel", "EWMA (0.94)": "EWMA (λ = 0,94)", "EWMA": "EWMA (λ = 0,94)",
           "Ingênuo (h=1)": "Ingênuo ($h$ = 1)", "Ingênuo (h = 1)": "Ingênuo ($h$ = 1)"}
_ROT_CEN = {"Sem o crash de 26/10/2026": "sem o crash de 26/10/2026",
            "h0 = h* de um dia": "$h_0$ = $h^*$ de um dia", "h0 = média de 5 dias": "$h_0$ = média de 5 dias",
            "h0 = média de 63 dias": "$h_0$ = média de 63 dias",
            "utility": "utilidade $U$ completa", "variance": "variância líquida", "es": "ES de 95%",
            "var_tol": "tolerância de variância",
            "contratos inteiros (1 = 0,02)": "contratos inteiros (lote de 2%)",
            "contratos inteiros (1 = 0,05)": "contratos inteiros (lote de 5%)",
            "c = 1 bp": "$c$ = 1 bp", "c = 5 bps": "$c$ = 5 bps", "c_roll = 5 bps": r"$c_{\mathrm{roll}}$ = 5 bps",
            "κ = 0,1 bp/dia": "$\\kappa$ = 0,1 bp/dia", "MQO W = 120": "MQO, $W$ = 120", "MQO W = 500": "MQO, $W$ = 500",
            "EWMA λ = 0,90": "EWMA, $\\lambda$ = 0,90", "EWMA λ = 0,97": "EWMA, $\\lambda$ = 0,97",
            "DCC W = 500": "DCC, $W$ = 500", "DCC W = 1500": "DCC, $W$ = 1.500",
            "janela de seleção 252": "janela de 252 dias", "janela de seleção 756": "janela de 756 dias",
            "m = 5 (semanal)": "$m$ = 5 (semanal)", "m = 21 (mensal)": "$m$ = 21 (mensal)"}
_ROT_GRUPO = {}


def _rot(nome):
    return _ROTULO.get(nome, nome)


def _titulo(nome):
    return next((v for k, v in _NOME_CASO.items() if nome.endswith(k)), nome)


def load_case_from_csv(folder, name):
    """Recarrega as tabelas de um caso salvo por run_pipeline (CSV) no formato esperado pelas figuras."""
    p = lambda f: os.path.join(folder, f"{name}_{f}.csv")
    case = {"fronteira": pd.read_csv(p("fronteira")),
            "liquido": pd.read_csv(p("liquido_diario"), index_col=0),
            "avaliacao": pd.read_csv(p("avaliacao_delta_selecionado"), index_col=0)}
    rg = pd.read_csv(p("regimes"))
    case["regimes"] = rg.set_index(list(rg.columns[:2]))
    if os.path.exists(p("razoes_alvo_serie")):
        case["targets"] = pd.read_csv(p("razoes_alvo_serie"), index_col=0, parse_dates=True)
    return case


def fig_frontier(cases, path, mode="target", ylim=None, annotate=(0.0, 1.0, 2.0, 4.0), baseline="MQO rolling"):
    """
    Fronteira custo x risco: Δ da redução de variância contra `baseline` (p.p.; "MQO rolling" ou "MQO estático") e custo
    anual (escala log). Os demais benchmarks entram como pontos. `ylim=None`: automático (corta pontos < -3,2 p.p.).
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter
    marcas = {"Ingênuo (h=1)": ("*", _rot("Ingênuo (h=1)")), "MQO estático": ("D", "MQO estático"),
              "MQO rolling": ("s", _rot("MQO rolling"))}
    refs = [k for k in marcas if k != baseline]
    pref = lambda s_: s_[(s_.modo == mode) & (s_.m == 1)]
    if ylim is None:                                       # limites comuns a todos os casos
        ys = []
        for res in cases.values():
            liq, f = res["liquido"], pref(res["fronteira"])
            base = liq.loc[baseline, _YK]
            ys += list(f[f.modelo != "MQO rolling"][_YK] - base) + [liq.loc[k, _YK] - base for k in refs]
        ylim = (max(min(ys), -3.2) - 0.15, max(ys) + 0.35)
    with plt.rc_context({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, len(cases), figsize=(3.3 * len(cases) + 0.5, 3.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (nome, res) in zip(axes, cases.items()):
            liq = res["liquido"]
            base = liq.loc[baseline, _YK]
            f = pref(res["fronteira"])
            mdls = [m_ for m_ in f.modelo.unique() if m_ != "MQO rolling"]
            for j_, mdl in enumerate(mdls):
                s_ = f[f.modelo == mdl].sort_values("delta")
                y = s_[_YK].values - base
                ax.plot(s_[_XK], y, "-o", ms=3, lw=1, color=_COR.get(mdl), label=_rot(mdl))  # o que passa do eixo é cortado
                acima = j_ % 2 == 0                        # rótulos de um modelo acima da linha, do outro abaixo
                for (_, r), yy in zip(s_.iterrows(), y):
                    if yy >= ylim[0] and any(abs(r.get("delta_sd", np.nan) - a_) < 1e-9 for a_ in annotate):
                        ax.annotate(f"{_pt(r['delta_sd'])}σ", (r[_XK], yy), fontsize=6, color=_COR.get(mdl),
                                    xytext=(0, 4 if acima else -5), textcoords="offset points",
                                    ha="center", va="bottom" if acima else "top")
                cort = s_[y < ylim[0]]                     # pontos abaixo do eixo: um único rótulo por modelo
                if len(cort):
                    ax.annotate(", ".join(f"{_pt(v)}σ" for v in cort["delta_sd"]) + " ↓",
                                (cort[_XK].iloc[0], ylim[0]), fontsize=6, color=_COR.get(mdl),
                                xytext=(-4, 4) if acima else (4, 4), textcoords="offset points",
                                ha="right" if acima else "left", va="bottom")
            for k in refs:
                mk, nm = marcas[k]
                ax.scatter(liq.loc[k, _XK], liq.loc[k, _YK] - base, marker=mk, s=34, color="k", zorder=5, label=nm)
            ax.axhline(0, ls="--", lw=0.8, color="gray")
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(FuncFormatter(_pt))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_formatter(FuncFormatter(_pt))
            ax.set_ylim(*ylim)
            ax.set_title(_titulo(nome), fontsize=9)
            ax.set_xlabel("Custo anual (bps, escala log)")
        axes[0].set_ylabel(f"Δ redução de variância vs {_rot(baseline)} (p.p.)")
        axes[0].legend(fontsize=6.5, loc="lower right", frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)
    return path


def fig_cost_vs_delta(cases, path, mode="target"):
    """Custo anual de negociação contra a largura da banda (em múltiplos de sd de h*)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter
    with plt.rc_context({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, len(cases), figsize=(3.3 * len(cases) + 0.5, 3.0), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (nome, res) in zip(axes, cases.items()):
            f = res["fronteira"]
            f = f[(f.modo == mode) & (f.m == 1)]
            for mdl in [m_ for m_ in f.modelo.unique() if m_ != "MQO rolling"]:
                s_ = f[f.modelo == mdl].sort_values("delta_sd")
                ax.plot(s_["delta_sd"], s_[_XK], "-o", ms=3, lw=1, color=_COR.get(mdl), label=_rot(mdl))
            ax.axhline(res["liquido"].loc["MQO rolling", _XK], ls="--", lw=0.9, color=_COR["MQO rolling"],
                       label=f"{_rot('MQO rolling')} (δ = 0)")
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]))
            ax.yaxis.set_major_formatter(FuncFormatter(_pt))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title(_titulo(nome), fontsize=9)
            ax.set_xlabel(r"Largura da banda δ (múltiplos de $\sigma_{h^*}$)")
        axes[0].set_ylabel("Custo anual (bps, escala log)")
        axes[0].legend(fontsize=6.5, frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)
    return path


def fig_regimes(cases, path):
    """Redução de variância em calmaria e estresse, por estratégia (período de avaliação [T1,T])."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    base = [("Ingênuo (h=1)", "Ingênuo"), ("MQO estático", "MQO est."), ("MQO rolling, δ=0", "MQO móvel"),
            ("EWMA (0.94), δ=0", "EWMA"), ("DCC-GARCH (t), δ=0", "DCC")]
    with plt.rc_context({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, len(cases), figsize=(3.3 * len(cases) + 0.5, 3.1), sharey=False)
        axes = np.atleast_1d(axes)
        for ax, (nome, res) in zip(axes, cases.items()):
            rg = res["regimes"]
            nomes = [n for n in rg.index.get_level_values(0).unique()]
            star = next((n for n in nomes if n.startswith("DCC-GARCH (t), δ*=")), None)
            lista = base + ([(star, "DCC δ*")] if star else [])
            for j, (lab, curto) in enumerate(lista):
                if (lab, "calmaria") not in rg.index or (lab, "estresse") not in rg.index:
                    continue
                c_, e_ = rg.loc[(lab, "calmaria"), _YK], rg.loc[(lab, "estresse"), _YK]
                ax.plot([j, j], [c_, e_], color="gray", lw=0.8, zorder=1)
                ax.scatter(j, c_, marker="o", s=22, color="#1f78b4", zorder=3, label="Calmaria" if j == 0 else None)
                ax.scatter(j, e_, marker="s", s=22, color="#e31a1c", zorder=3, label="Estresse" if j == 0 else None)
            ax.set_xticks(range(len(lista)))
            ax.set_xticklabels([c for _, c in lista], rotation=30, ha="right")
            ax.yaxis.set_major_formatter(FuncFormatter(_pt))
            ax.set_title(_titulo(nome), fontsize=9)
            ax.set_ylabel("Redução de variância (%)")
        axes[0].legend(fontsize=6.5, frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)
    return path


def fig_targets(cases, path):
    """Razões-alvo h* ao longo do tempo (exige `targets` em cada caso)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    with plt.rc_context({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(len(cases), 1, figsize=(6.3, 2.4 * len(cases)), sharex=False)
        axes = np.atleast_1d(axes)
        for ax, (nome, res) in zip(axes, cases.items()):
            t = res["targets"]
            ax.plot(t.index, t["MQO estático"], "--", lw=1.1, color="k", label="MQO estático")
            for k in ("MQO rolling", "EWMA (0.94)", "DCC-GARCH (t)"):
                ax.plot(t.index, t[k], lw=0.8, color=_COR[k], label=_rot(k))
            ax.set_ylabel("$h_t^*$")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.2f}".replace(".", ",")))
            ax.set_title(_titulo(nome), fontsize=9)
        axes[0].legend(fontsize=6.5, ncol=4, frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)
    return path


def paper_figures(cases: dict, outdir="resultados/figuras", **kw):
    """Gera as figuras do artigo. `cases`: {nome: resultado de run_pipeline ou load_case_from_csv}. Devolve {figura: caminho}."""
    os.makedirs(outdir, exist_ok=True)
    out = {}
    if all("targets" in r for r in cases.values()):
        out["razoes_alvo"] = fig_targets(cases, os.path.join(outdir, "fig_razoes_alvo.png"))
    out["fronteira"] = fig_frontier(cases, os.path.join(outdir, "fig_fronteira.png"), **kw)
    out["custo_banda"] = fig_cost_vs_delta(cases, os.path.join(outdir, "fig_custo_banda.png"))
    out["regimes"] = fig_regimes(cases, os.path.join(outdir, "fig_regimes.png"))
    return out


# ======================================================================
# 6c. ROBUSTEZ (Seção 6): o resultado principal sobrevive a escolhas arbitrárias?
# ======================================================================
def get_targets(rS, rF, cfg: Config, cache: dict | None = None):
    """Razões-alvo dos estimadores dinâmicos (série completa), com memoização por parâmetros.
    O MQO rolling, o EWMA e o DCC só dependem de (janela, reestimação, λ, n_train): cenários que mudam só
    custos, banda ou critério de seleção reaproveitam as séries (o DCC é a parte lenta)."""
    cache = {} if cache is None else cache
    ntr = cfg.n_train
    rS, rF = np.asarray(rS, float), np.asarray(rF, float)
    k_ols = ("ols", cfg.window_ols, cfg.refit_every, ntr)
    k_ew = ("ewma", cfg.lam)
    k_dcc = ("dcc", cfg.window_dcc, cfg.refit_every, ntr, cfg.gjr)
    if k_ols not in cache:
        cache[k_ols] = ols_hedge(rS, rF, ntr, cfg.window_ols, cfg.refit_every)
    if k_ew not in cache:
        cache[k_ew] = ewma_hedge(rS, rF, cfg.lam)
    if k_dcc not in cache:
        cache[k_dcc] = dcc_hedge(rS, rF, ntr, cfg.window_dcc, cfg.refit_every, "t", cfg.gjr)
    return {"MQO rolling": cache[k_ols], "EWMA": cache[k_ew], "DCC-GARCH (t)": cache[k_dcc]}


def scenario_summary(rets: pd.DataFrame, cfg: Config, roll_mask=None, cache: dict | None = None,
                     data_end=None, every=1):
    """
    Um cenário: EWMA e DCC (com δ=0 e com δ* escolhido na janela de seleção) contra o MQO rolling com δ=0,
    na janela de avaliação [n_train+select_days, T]. Usa apenas informação causal; `data_end` trunca a amostra
    depois de estimar (as razões-alvo só dependem do passado). Devolve DataFrame (uma linha por modelo x variante).
    """
    cache = {} if cache is None else cache
    n_full = len(rets)
    rS_f, rF_f = rets["S"].values, rets["F"].values
    tg_full = get_targets(rS_f, rF_f, cfg, cache)
    n = n_full if data_end is None else int((rets.index <= pd.Timestamp(data_end)).sum())
    ntr, sp = cfg.n_train, cfg.select_days
    if n - ntr <= sp + 252:
        return pd.DataFrame()
    rm_full = None if roll_mask is None else np.asarray(roll_mask)
    S, F = rS_f[ntr:n], rF_f[ntr:n]
    rm = None if rm_full is None else rm_full[ntr:n]
    tg = {k: np.asarray(v)[ntr:n] for k, v in tg_full.items()}
    Se, Fe = S[sp:], F[sp:]
    rme = None if rm is None else rm[sp:]
    rUe = to_kind(Se, cfg.simple)
    var_u = np.var(rUe, ddof=1)

    def h0_of(h):
        if cfg.h0_window <= 0:
            return None
        seg = np.asarray(h[max(0, sp - cfg.h0_window):sp], float)
        return float(np.nanmean(seg)) if np.isfinite(seg).any() else None

    base_r, base_dh, base_cs = _run(Se, Fe, tg["MQO rolling"][sp:], cfg, rme, delta=0.0, every=every,
                                    h0=h0_of(tg["MQO rolling"]))
    base_var = np.var(base_r, ddof=1)
    rows = []
    for mdl in ("EWMA", "DCC-GARCH (t)"):
        grid, scale = delta_grid(tg[mdl], cfg)
        d_star, _ = select_delta(S, F, tg[mdl], cfg, rm, every=every, split=sp, deltas=grid)
        h0 = h0_of(tg[mdl])
        for var, d in (("δ=0", 0.0), ("δ*", d_star)):
            r, dh, cs = _run(Se, Fe, tg[mdl][sp:], cfg, rme, delta=d, every=every, h0=h0)
            _, pv = diebold_mariano(r, base_r)
            rows.append({
                "modelo": mdl, "variante": var,
                "ΔVR vs MQO rolling (p.p.)": 100 * (base_var - np.var(r, ddof=1)) / var_u,
                "p-valor DM": pv,
                "Red. variância (%)": 100 * (1 - np.var(r, ddof=1) / var_u),
                "Custo anual (bps)": 1e4 * cs.mean() * TRADING_DAYS,
                "Custo MQO rolling (bps)": 1e4 * base_cs.mean() * TRADING_DAYS,
                "δ* (σ)": (d / scale) if (var == "δ*" and scale) else (0.0 if var == "δ=0" else np.nan),
                "n_aval": len(Se),
            })
    out = pd.DataFrame(rows)
    out["Dinâmico supera o MQO rolling (p<0,05)"] = (out["ΔVR vs MQO rolling (p.p.)"] > 0) & (out["p-valor DM"] < 0.05)
    return out


def robustness_scenarios(data_end_no_crash="2026-10-23", slow=True):
    """Lista de cenários: (grupo, rótulo, alterações em Config, data_end, m). `slow=False` omite os que reestimam o DCC."""
    sc = [("Base", "Base", {}, None, 1)]
    if data_end_no_crash:
        sc.append(("Amostra", "Sem o crash de 26/10/2026", {}, data_end_no_crash, 1))
    sc += [("Posição inicial", f"h0 = média de {w} dias" if w else "h0 = h* de um dia", {"h0_window": w}, None, 1)
           for w in (0, 5, 63)]
    sc += [("Critério de δ*", f"{c}", {"select_by": c}, None, 1)
           for c in ("utility", "variance", "es", "var_tol")]
    sc += [("Banda", "grade absoluta", {"delta_mode": "abs"}, None, 1),
           ("Banda", "banda até a borda", {"mode": "edge"}, None, 1),
           ("Frequência", "m = 5 (semanal)", {}, None, 5),
           ("Frequência", "m = 21 (mensal)", {}, None, 21),
           ("Contratos", "contratos inteiros (1 = 0,02)", {"lot": 0.02}, None, 1),
           ("Contratos", "contratos inteiros (1 = 0,05)", {"lot": 0.05}, None, 1),
           ("Retornos", "retornos simples", {"simple": True}, None, 1),
           ("Custos", "c = 1 bp", {"c": 0.0001}, None, 1),
           ("Custos", "c = 5 bps", {"c": 0.0005}, None, 1),
           ("Custos", "c_roll = 5 bps", {"c_roll": 0.0005}, None, 1),
           ("Custos", "κ = 0,1 bp/dia", {"kappa": 1e-5}, None, 1),
           ("Janelas", "MQO W = 120", {"window_ols": 120}, None, 1),
           ("Janelas", "MQO W = 500", {"window_ols": 500}, None, 1),
           ("Janelas", "EWMA λ = 0,90", {"lam": 0.90}, None, 1),
           ("Janelas", "EWMA λ = 0,97", {"lam": 0.97}, None, 1),
           ("Seleção", "janela de seleção 252", {"select_days": 252}, None, 1),
           ("Seleção", "janela de seleção 756", {"select_days": 756}, None, 1)]
    if slow:
        sc += [("Janelas", "DCC W = 500", {"window_dcc": 500}, None, 1),
               ("Janelas", "DCC W = 1500", {"window_dcc": 1500}, None, 1),
               ("Janelas", "reestimação a cada 63 dias", {"refit_every": 63}, None, 1),
               ("Especificação", "GJR-GARCH no DCC", {"gjr": True}, None, 1)]
    return sc


def run_robustness(cases: dict, cfg: Config, scenarios=None, outdir="resultados", slow=True,
                   data_end_no_crash="2026-10-23"):
    """
    cases: {nome: (DataFrame com S e F, máscara de rolagem)}. Roda `scenario_summary` em cada cenário e caso.
    Salva `robustez.csv` em outdir. Devolve o DataFrame longo (caso, grupo, cenário, modelo, variante, ...).
    """
    import dataclasses
    scenarios = robustness_scenarios(data_end_no_crash, slow) if scenarios is None else scenarios
    os.makedirs(outdir, exist_ok=True)
    parts = []
    for nome, (rets, roll) in cases.items():
        cache = {}
        print(f"\n[robustez] caso {nome}: {len(scenarios)} cenários")
        for grupo, rotulo, over, data_end, every in scenarios:
            cfg_s = dataclasses.replace(cfg, **over)
            df = scenario_summary(rets, cfg_s, roll, cache, data_end=data_end, every=every)
            if df.empty:
                print(f"   - {rotulo}: janela curta demais, ignorado")
                continue
            df.insert(0, "cenário", rotulo); df.insert(0, "grupo", grupo); df.insert(0, "caso", nome)
            parts.append(df)
            print(f"   ok {grupo} | {rotulo}")
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    out.to_csv(os.path.join(outdir, "robustez.csv"), index=False, float_format="%.6f")
    return out


def fig_robustez(df, path, variant="delta0", figsize=None, fs=8, clip=None, dpi=300):
    """ΔVR (p.p.) contra o MQO rolling em cada cenário, por caso; marcador cheio = DM com p<0,05 (a favor ou contra).
    figsize: (largura, altura) em polegadas (padrão: grande, para a tela); fs: fonte dos rótulos;
    clip: piso do eixo x (p.p.): valores abaixo são desenhados no piso com o marcador "◄"."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    var = "δ=0" if variant == "delta0" else "δ*"
    casos = list(dict.fromkeys(df["caso"]))
    cen = list(dict.fromkeys(zip(df["grupo"], df["cenário"])))
    ordem_g = list(dict.fromkeys(g for g, _ in cen))           # cenários do mesmo grupo ficam juntos
    cen = sorted(cen, key=lambda k: ordem_g.index(k[0]))
    labels = [f"{_ROT_GRUPO.get(g, g)}: {_ROT_CEN.get(c, c)}" if g != c else c for g, c in cen]
    cor = {"EWMA": _COR["EWMA (0.94)"], "DCC-GARCH (t)": _COR["DCC-GARCH (t)"]}
    figsize = figsize or (5.2 * len(casos) + 2.2, 0.27 * len(cen) + 1.6)
    fig, axs = plt.subplots(1, len(casos), figsize=figsize, sharey=True, squeeze=False)
    for ax, caso in zip(axs[0], casos):
        sub = df[(df["caso"] == caso) & (df["variante"] == var)]
        for mdl, dy in (("EWMA", -0.16), ("DCC-GARCH (t)", 0.16)):
            s = sub[sub["modelo"] == mdl].set_index(["grupo", "cenário"])
            ys = np.array([i + dy for i, k in enumerate(cen) if k in s.index])
            vals = np.array([s.loc[k, "ΔVR vs MQO rolling (p.p.)"] for k in cen if k in s.index])
            sig = np.array([s.loc[k, "p-valor DM"] < 0.05 for k in cen if k in s.index])
            low = np.zeros(len(vals), bool)
            if clip is not None:
                low = vals < clip
                vals = np.where(low, clip, vals)
            for m_, mk, lab in ((~low, "o", ""), (low, "<", " (abaixo do eixo)")):
                for sg, face in ((True, cor[mdl]), (False, "white")):
                    k_ = m_ & (sig == sg)
                    if k_.any():
                        ax.scatter(vals[k_], ys[k_], s=22 if fs < 8 else 34, marker=mk, facecolors=face,
                                   edgecolors=cor[mdl], linewidths=1.2, zorder=3,
                                   label=(f"{_rot(mdl)}, {'p < 0,05' if sg else 'n.s.'}" if not lab else None))
        ax.axvline(0, color="k", lw=1, ls="--")
        if clip is not None:
            ax.set_xlim(left=clip - 0.15 * abs(clip))
        ax.set_title(_titulo(caso), fontsize=fs + 2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: _pt(round(x, 2))))
        ax.tick_params(axis="x", labelsize=fs)
        ax.grid(axis="x", alpha=0.25)
        ax.set_yticks(range(len(cen))); ax.set_yticklabels(labels, fontsize=fs)
        ax.set_ylim(len(cen) - 0.5, -0.5)
    hd_ = {}
    for a_ in axs[0]:
        for h, l in zip(*a_.get_legend_handles_labels()):
            hd_.setdefault(l, h)
    ordem = [f"{_rot(m_)}, {s_}" for m_ in ("EWMA", "DCC-GARCH (t)") for s_ in ("p < 0,05", "n.s.")]
    ordem = [k for k in ordem if k in hd_]
    fig.legend([hd_[k] for k in ordem], ordem, loc="lower center", ncol=4, fontsize=fs, frameon=False)
    fig.supxlabel(f"Δ redução de variância vs {_rot('MQO rolling')} (p.p.)", fontsize=fs, y=0.035)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path



# ======================================================================
# 6d. VÁRIAS CARTEIRAS: o resultado do hedge cruzado vale para outras cestas?
# ======================================================================
UNIVERSO_PADRAO = ("PETR4.SA, VALE3.SA, ITUB4.SA, BBDC4.SA, ABEV3.SA, BBAS3.SA, WEGE3.SA, B3SA3.SA, RENT3.SA, SUZB3.SA, "
                   "GGBR4.SA, LREN3.SA, CSNA3.SA, USIM5.SA, CMIG4.SA, CPLE6.SA, SBSP3.SA, JBSS3.SA, BRFS3.SA, CYRE3.SA, "
                   "MRVE3.SA, TOTS3.SA, RADL3.SA, EQTL3.SA, ITSA4.SA, GOAU4.SA, PSSA3.SA, BRKM5.SA, CSAN3.SA, MULT3.SA, "
                   "BRAP4.SA, TAEE11.SA, CPFE3.SA, EMBR3.SA, KLBN11.SA")


def _basket_eval(d: pd.DataFrame, roll, cfg: Config, include_dcc=False):
    """Avalia, sem banda e com rebalanceamento diário, as razões de hedge de uma carteira contra o MQO rolling."""
    rS, rF = d["S"].values, d["F"].values
    ntr, sp = cfg.n_train, cfg.select_days
    tg = {"Ingênuo (h = 1)": np.ones(len(rS)),
          "MQO estático": ols_hedge(rS, rF, ntr, cfg.window_ols, cfg.refit_every, rolling=False),
          "MQO rolling": ols_hedge(rS, rF, ntr, cfg.window_ols, cfg.refit_every, rolling=True),
          "EWMA": ewma_hedge(rS, rF, cfg.lam)}
    if include_dcc:
        tg["DCC-GARCH (t)"] = dcc_hedge(rS, rF, ntr, cfg.window_dcc, cfg.refit_every, "t", cfg.gjr)
    a = ntr + sp
    Se, Fe = rS[a:], rF[a:]
    rme = None if roll is None else np.asarray(roll)[a:]
    var_u = np.var(to_kind(Se, cfg.simple), ddof=1)
    out = {}
    for k, h in tg.items():
        r, _dh, cs = _run(Se, Fe, np.asarray(h, float)[a:], cfg, rme, delta=0.0, every=1)
        out[k] = (r, cs)
    base_r = out["MQO rolling"][0]
    base_var = np.var(base_r, ddof=1)
    rows = []
    for k, (r, cs) in out.items():
        if k == "MQO rolling":
            continue
        _, pv = diebold_mariano(r, base_r)
        rows.append({"modelo": k,
                     "ΔVR vs MQO rolling (p.p.)": 100 * (base_var - np.var(r, ddof=1)) / var_u,
                     "p-valor DM": pv,
                     "Red. variância (%)": 100 * (1 - np.var(r, ddof=1) / var_u),
                     "Red. variância MQO rolling (%)": 100 * (1 - base_var / var_u),
                     "Custo anual (bps)": 1e4 * cs.mean() * TRADING_DAYS,
                     "Custo MQO rolling (bps)": 1e4 * out["MQO rolling"][1].mean() * TRADING_DAYS,
                     "corr(S,F)": float(np.corrcoef(Se, Fe)[0, 1]), "n_aval": len(Se)})
    return rows


def basket_study(px: pd.DataFrame, index_px: pd.Series, cfg: Config, n_baskets=40, size=10, seed=0,
                 include_dcc=False, fut_px=None, max_abs_ret=0.4, outdir="resultados"):
    """
    Sorteia `n_baskets` cestas de `size` ações (pesos iguais) do universo `px` e compara, em cada uma, o hedge ingênuo,
    o MQO estático, o EWMA (e, opcionalmente, o DCC-GARCH) com o MQO rolling, fora da amostra e sem banda, na mesma
    janela de avaliação do artigo. Salva `cestas.csv`. Cestas com histórico curto são descartadas.
    """
    rng = np.random.default_rng(seed)
    cols = [c for c in px.columns if px[c].notna().sum() > cfg.n_train + cfg.select_days + 252]
    os.makedirs(outdir, exist_ok=True)
    rows, vistos = [], set()
    tent = 0
    while len(vistos) < n_baskets and tent < 20 * n_baskets:
        tent += 1
        cesta = tuple(sorted(rng.choice(cols, size=size, replace=False)))
        if cesta in vistos:
            continue
        rS, _desc, _lim = basket_returns(px[list(cesta)], max_abs_ret=max_abs_ret, return_details=True)
        d, roll, _info = proxy_dataset(rS, index_px, fut_px)
        if len(d) < cfg.n_train + cfg.select_days + 252:
            continue
        vistos.add(cesta)
        for r in _basket_eval(d, roll, cfg, include_dcc):
            r.update({"cesta": len(vistos), "ativos": " ".join(c.replace(".SA", "") for c in cesta),
                      "início": d.index[0].date().isoformat()})
            rows.append(r)
        print(f"   cesta {len(vistos)}/{n_baskets}: {len(d)} dias desde {d.index[0].date()}")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(outdir, "cestas.csv"), index=False, float_format="%.6f")
    return out


def basket_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Resumo por modelo: distribuição de ΔVR contra o MQO rolling e contagem de diferenças significativas (p<0,05)."""
    g = df.groupby("modelo", sort=False)
    out = pd.DataFrame({
        "Cestas": g.size(),
        "Mediana ΔVR (p.p.)": g["ΔVR vs MQO rolling (p.p.)"].median(),
        "P10": g["ΔVR vs MQO rolling (p.p.)"].quantile(0.10),
        "P90": g["ΔVR vs MQO rolling (p.p.)"].quantile(0.90),
        "% acima do MQO rolling": 100 * g["ΔVR vs MQO rolling (p.p.)"].apply(lambda x: (x > 0).mean()),
        "Sig. a favor": g.apply(lambda x: int(((x["ΔVR vs MQO rolling (p.p.)"] > 0) & (x["p-valor DM"] < 0.05)).sum())),
        "Sig. contra": g.apply(lambda x: int(((x["ΔVR vs MQO rolling (p.p.)"] < 0) & (x["p-valor DM"] < 0.05)).sum())),
        "Custo mediano (bps)": g["Custo anual (bps)"].median(),
    })
    return out


def fig_basket_study(df: pd.DataFrame, path, fs=9, figsize=(7.5, 3.8), dpi=300):
    """ΔVR contra o MQO rolling em cada cesta (um ponto por cesta); marcador cheio = DM com p<0,05."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    mods = list(dict.fromkeys(df["modelo"]))
    cores = {"Ingênuo (h = 1)": "#666666", "MQO estático": "#a6761d", "EWMA": _COR["EWMA (0.94)"],
             "DCC-GARCH (t)": _COR["DCC-GARCH (t)"]}
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=figsize)
    for i, m in enumerate(mods):
        s = df[df["modelo"] == m]
        y = i + rng.uniform(-0.18, 0.18, len(s))
        sig = (s["p-valor DM"] < 0.05).values
        x = s["ΔVR vs MQO rolling (p.p.)"].values
        c = cores.get(m, "#333333")
        ax.scatter(x[sig], y[sig], s=18, color=c, zorder=3)
        ax.scatter(x[~sig], y[~sig], s=18, facecolors="white", edgecolors=c, linewidths=1.0, zorder=3)
        ax.plot([np.median(x)] * 2, [i - 0.3, i + 0.3], color="k", lw=1.6, zorder=4)
    ax.axvline(0, color="k", lw=1, ls="--")
    ax.set_yticks(range(len(mods))); ax.set_yticklabels([_rot(m_) for m_ in mods], fontsize=fs)
    ax.set_ylim(len(mods) - 0.5, -0.5)
    ax.set_xlabel(f"Δ redução de variância vs {_rot('MQO rolling')} (p.p.)", fontsize=fs)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: _pt(round(v, 2))))
    ax.tick_params(axis="x", labelsize=fs)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ======================================================================
# 7. EXECUÇÃO
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--outdir", default="resultados")
    ap.add_argument("--n", type=int, default=3500, help="tamanho da amostra sintética")
    ap.add_argument("--real", nargs=3, metavar=("SPOT.csv", "FUT_WIDE.csv", "EXPIRIES.csv"),
                    help="usa dados reais (veja load_real_data) em vez de sintéticos")
    ap.add_argument("--quick", action="store_true", help="teste rápido (amostra e janelas menores)")
    args = ap.parse_args()

    cfg = Config()
    if args.quick:
        cfg = Config(n_train=500, window_dcc=500, select_days=300, reselect_every=63, n_boot=300)
        args.n = min(args.n, 1700)

    if args.real:
        data, roll = load_real_data(*args.real)
        run_pipeline("real", data, cfg, roll, args.outdir)
    else:
        for kind in ("cross", "direct"):
            d = simulate_data(args.n, kind=kind)
            run_pipeline(f"sim_{kind}", d, cfg, ind_roll_mask(d.index), args.outdir)
