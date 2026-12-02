"""
Testes de integridade de hedge_dinamico.py.

Uso:  python test_hedge_dinamico.py        (ou: pytest -q test_hedge_dinamico.py)
Coloque este arquivo na mesma pasta de hedge_dinamico.py.
O teste mais importante é `test_sem_lookahead`: alterar dados FUTUROS não pode mudar nenhuma razão-alvo passada.
"""
import contextlib
import io
import tempfile
import warnings

import numpy as np
import pandas as pd

import hedge_dinamico as hd

warnings.simplefilter("ignore")


def _mudo():
    """Silencia os prints do módulo durante os testes."""
    return contextlib.redirect_stdout(io.StringIO())


# ---------------------------------------------------------------- sem look-ahead
def test_sem_lookahead():
    d = hd.simulate_data(900, kind="cross")
    rS, rF = d.S.values, d.F.values
    ntr = 500
    k = ntr + 53                                   # data de corte dentro do período de avaliação
    rS2, rF2 = rS.copy(), rF.copy()
    rS2[k:] *= 3.0                                 # destrói o futuro (a partir de k)
    rF2[k:] = rF2[k:][::-1] * 2.0
    estimadores = {
        "MQO rolling": lambda a, b: hd.ols_hedge(a, b, ntr, 250, 21),
        "MQO estático": lambda a, b: hd.ols_hedge(a, b, ntr, rolling=False),
        "EWMA": lambda a, b: hd.ewma_hedge(a, b, 0.94),
        "DCC-GARCH": lambda a, b: hd.dcc_hedge(a, b, ntr, 500, 21, "t"),
    }
    for nome, f in estimadores.items():
        h1, h2 = f(rS, rF), f(rS2, rF2)
        assert np.allclose(h1[:k], h2[:k], equal_nan=True, atol=1e-10), f"look-ahead em {nome}"
        if nome != "MQO estático":                 # sanidade: o futuro alterado muda h* depois de k
            assert not np.allclose(h1[k:], h2[k:], equal_nan=True), f"{nome} ignora os dados"


# ---------------------------------------------------------------- regras de rebalanceamento
def _alvo(n=400, seed=1):
    return 1 + np.cumsum(np.random.default_rng(seed).normal(0, 0.03, n))


def test_banda_ate_o_alvo():
    ht, delta = _alvo(), 0.10
    he = hd.apply_rebalance(ht, delta, 1, "target")
    trades = np.where(np.abs(np.diff(he)) > 1e-12)[0] + 1
    assert np.allclose(he[trades], ht[trades])                  # ao negociar, vai ao alvo
    assert np.all(np.abs(ht - he) <= delta + 1e-12)             # nunca excede a banda


def test_banda_ate_a_borda():
    ht, delta = _alvo(), 0.10
    he = hd.apply_rebalance(ht, delta, 1, "edge")
    trades = np.where(np.abs(np.diff(he)) > 1e-12)[0] + 1
    assert np.allclose(np.abs(ht[trades] - he[trades]), delta)  # ao negociar, para na borda
    assert np.all(np.abs(ht - he) <= delta + 1e-12)


def test_frequencia_m():
    he = hd.apply_rebalance(_alvo(), 0.0, 5, "target")
    trades = np.where(np.abs(np.diff(he)) > 1e-12)[0] + 1
    assert np.all(trades % 5 == 0)


def test_contratos_inteiros():
    he = hd.apply_rebalance(_alvo(), 0.0, 1, "target", lot=0.07)
    assert np.allclose(he / 0.07, np.round(he / 0.07))


# ---------------------------------------------------------------- custos e retornos
def test_custos_entrada_carry_e_rolagem():
    r, dh, cs = hd.backtest([0, 0, 0], [0, 0, 0], [0.5, 0.5, 0.8], c=0.001, kappa=0.0001,
                            c_roll=0.002, roll_mask=[False, False, True])
    # dia 1: entrada 0.5·c + carry; dia 2: só carry; dia 3: 0.3·c + carry + rolagem
    assert np.allclose(cs, [0.5 * 0.001 + 0.5 * 0.0001,
                            0.5 * 0.0001,
                            0.3 * 0.001 + 0.8 * 0.0001 + 0.8 * 0.002])
    assert np.allclose(r, -cs)


def test_retornos_simples():
    r, _, cs = hd.backtest([0.01], [0.02], [0.5], c=0.0002, simple=True)
    assert np.isclose(r[0], np.expm1(0.01) - 0.5 * np.expm1(0.02) - 0.0002 * 0.5)


# ---------------------------------------------------------------- futuros e rolagem
def test_serie_continua_sem_salto_de_rolagem():
    idx = pd.bdate_range("2020-01-02", periods=160)
    base = np.cumsum(np.random.default_rng(0).normal(0, 0.01, 160)) + 10
    ex = {"A": idx[60], "B": idx[120], "C": idx[159]}
    P = pd.DataFrame({"A": np.exp(base), "B": np.exp(base) * 1.05, "C": np.exp(base) * 1.10}, index=idx)
    act = hd.active_contracts(idx, ex, roll_days_before=2)
    rF, roll = hd.futures_returns_from_contracts(P, act)
    assert np.allclose(rF.values[1:], np.diff(base))             # prêmios entre contratos não viram retorno
    assert list(idx[roll]) == [idx[59], idx[119]]               # 1º dia do novo contrato


def test_ind_roll_mask_seis_por_ano():
    m = hd.ind_roll_mask(pd.bdate_range("2015-01-01", "2019-12-31"))
    assert m.sum() == 30 and not m[0]


# ---------------------------------------------------------------- seleção de δ
def _stats(n=500, seed=0):
    base = np.random.default_rng(seed).normal(0, 0.01, n)
    mk = lambda sd, anual: (base * sd - anual / 252, np.full(n, anual / 252))   # (retorno líquido, custo diário)
    return {0.0: mk(1.000, 0.0010), 0.1: mk(1.003, 0.0004), 0.2: mk(1.020, 0.0001), 0.3: mk(1.080, 0.00005)}


def test_criterios_de_selecao():
    st = _stats()
    escolha = lambda **kw: hd.choose_delta(st, hd.Config(**kw))[0]
    assert escolha(select_by="cost_var") == 0.1                  # troca variância x custo
    assert escolha(select_by="variance") == 0.0                  # só risco: ignora custos
    assert escolha(select_by="var_tol", select_tol=0.01) == 0.1  # maior δ com variância ~mínima


def test_empate_escolhe_o_menor_delta():
    base = np.random.default_rng(0).normal(0, 0.01, 300)
    st = {0.2: (base, np.zeros(300)), 0.3: (base.copy(), np.zeros(300))}
    assert hd.choose_delta(st, hd.Config(select_by="variance"))[0] == 0.2


def test_grade_em_sigma_e_causal():
    rng = np.random.default_rng(0)
    h = 1 + 0.1 * rng.standard_normal(600)
    cfg = hd.Config(select_days=300)
    g1, sd1 = hd.delta_grid(h, cfg)
    h2 = h.copy()
    h2[300:] *= 5                                                # mudar o que vem depois da janela de seleção
    g2, _ = hd.delta_grid(h2, cfg)
    assert np.allclose(g1, g2) and np.isclose(g1.max(), cfg.deltas_sd[-1] * sd1)
    assert np.allclose(hd.delta_grid(h, hd.Config(delta_mode="abs"))[0], hd.Config().deltas)


def test_mcs_remove_perdas_identicas():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, 500)
    with _mudo():
        out = hd.model_confidence_set({"a": base, "b": base.copy(), "c": base * 1.5}, size=0.1, reps=200)
    assert "b" not in out.index and {"a", "c"} <= set(out.index)


def test_regime_de_estresse_e_causal():
    rF = np.random.default_rng(0).normal(0, 0.01, 800)
    st1 = hd.stress_mask(rF)
    rF2 = rF.copy()
    rF2[500:] *= 10
    st2 = hd.stress_mask(rF2)
    assert np.array_equal(st1[:500], st2[:500])                  # o futuro não muda a classificação passada
    assert st2[500:].mean() > st1[500:].mean()


# ---------------------------------------------------------------- dados gratuitos
def _csv(tmp, nome, texto):
    p = tmp + "/" + nome
    open(p, "w", encoding="utf-8").write(texto)
    return p


def test_parse_price_csv_formatos():
    with tempfile.TemporaryDirectory() as tmp:
        iso = _csv(tmp, "a.csv", "Date,Open,High,Low,Close,Volume\n2020-01-03,1,1,1,119500.5,9\n2020-01-02,1,1,1,118000,9\n")
        en = _csv(tmp, "b.csv", '"Date","Price","Open","High","Low","Vol.","Change %"\n'
                                '"Nov 04, 2026","169,650","168,815","170,025","168,430","56.84K","+1.25%"\n'
                                '"Nov 03, 2026","167,551","169,345","169,345","166,430","64.48K","-1.54%"\n')
        pt = _csv(tmp, "c.csv", '"Data","Último","Abertura","Máxima","Mínima","Vol.","Var%"\n'
                                '"04.11.2026","169.650","168.815","170.025","168.430","56,84K","1,25%"\n'
                                '"03.11.2026","167.551","169.345","169.345","166.430","64,48K","-1,54%"\n')
        a, b, c = hd.parse_price_csv(iso), hd.parse_price_csv(en, dayfirst=False), hd.parse_price_csv(pt)
    assert list(a.values) == [118000.0, 119500.5] and a.index.is_monotonic_increasing      # ordena por data
    assert list(b.values) == [167551.0, 169650.0] and b.index[-1] == pd.Timestamp("2026-11-04")
    assert list(c.values) == [167551.0, 169650.0] and c.index[-1] == pd.Timestamp("2026-11-04")


def test_fix_continuous_rolls_detecta_e_neutraliza_saltos():
    idx = pd.bdate_range("2015-01-02", periods=1500)
    rng = np.random.default_rng(0)
    rI = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    rF = rI + rng.normal(0, 0.0008, len(idx))
    cal = hd.ind_roll_mask(idx)
    saltos = [p - 3 for p in np.flatnonzero(cal)[3:-3]]                 # salto 3 pregões antes do calendário aproximado
    rF.iloc[saltos] += 0.012
    fix, roll, datas = hd.fix_continuous_rolls(rF, rI, cal)
    assert set(np.flatnonzero(roll)) == set(saltos)                      # pegou exatamente os saltos
    assert np.allclose(fix.iloc[saltos].values, rI.iloc[saltos].values)  # e neutralizou
    assert (fix - rI).abs().max() < 0.006                                # sem saltos residuais


def test_basket_returns_pesos_constantes():
    px = pd.DataFrame({"A": [100.0, 110.0, 121.0], "B": [100.0, 90.0, 99.0]}, index=pd.bdate_range("2020-01-01", periods=3))
    s, dropped = hd.basket_returns(px)
    assert dropped == 0 and np.allclose(s.values, np.log1p([0.5 * 0.10 + 0.5 * -0.10, 0.5 * 0.10 + 0.5 * 0.10]))
    s2, _ = hd.basket_returns(px, weights={"A": 3, "B": 1})
    assert np.isclose(s2.iloc[0], np.log1p(0.75 * 0.10 + 0.25 * -0.10))


def test_proxy_dataset_indice_e_continua():
    idx = pd.bdate_range("2012-01-02", periods=1600)
    rng = np.random.default_rng(1)
    rI = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    index_px = np.exp(rI.cumsum()) * 50000
    rS = 0.9 * rI + rng.normal(0, 0.004, len(idx))
    d1, roll1, info1 = hd.proxy_dataset(rS.iloc[1:], index_px)               # modo índice
    assert np.allclose(d1["F"].values, np.log(index_px).diff().reindex(d1.index).values) and roll1.sum() > 20
    fut = np.exp((rI + rng.normal(0, 0.0008, len(idx))).cumsum()) * 52000
    d2, roll2, info2 = hd.proxy_dataset(rS.iloc[1:], index_px, fut)           # modo contínua (sem saltos injetados)
    assert info2["corr_S_F"] > 0.9 and len(d2) == len(roll2) and "datas" in info2


# ---------------------------------------------------------------- fumaça: pipeline completo
def test_pipeline_rapido():
    cfg = hd.Config(n_train=500, window_dcc=500, select_days=300, n_boot=100)
    d = hd.simulate_data(1400, kind="cross")
    with tempfile.TemporaryDirectory() as tmp, _mudo():
        res = hd.run_pipeline("teste", d, cfg, hd.ind_roll_mask(d.index), outdir=tmp)
    for k in ("razao_alvo", "bruto", "liquido", "fronteira", "avaliacao", "regimes", "testes", "testes_vs_rolling",
              "delta_escolhido"):
        assert k in res, k
    assert "MQO estático" not in res["testes"].index and "MQO estático" in res["testes_vs_rolling"].index
    assert "MQO rolling, δ=0" not in res["testes_vs_rolling"].index and "MQO rolling, δ=0" in res["testes"].index
    assert (res["liquido"]["Custo anual (bps)"] >= res["bruto"]["Custo anual (bps)"] - 1e-9).all()


def test_cesta_descarta_dias_com_desdobramento_sem_ajuste():
    idx = pd.bdate_range("2020-01-01", periods=6)
    px = pd.DataFrame({"A": [100, 101, 50.5, 51, 51.5, 52], "B": [100, 100.5, 101, 101.5, 102, 102.5]}, index=idx, dtype=float)
    rel = hd.basket_outlier_report(px, top=2, cap=0.4)
    assert rel.iloc[0]["ativo"] == "A" and rel.iloc[0]["data"] == idx[2] and bool(rel.iloc[0]["provável evento sem ajuste"])
    s, _, descartados = hd.basket_returns(px, max_abs_ret=0.4, return_details=True)
    assert descartados == [idx[2]] and idx[2] not in s.index and len(s) == 4
    s2, _ = hd.basket_returns(px)                                     # sem limite: o dia ruim fica
    assert idx[2] in s2.index and s2.loc[idx[2]] < -0.2


def test_relatorio_conta_dias_de_preco_parado():
    idx = pd.bdate_range("2015-01-02", periods=500)
    rng = np.random.default_rng(1)
    F = pd.Series(rng.normal(0, 0.01, 500), index=idx)
    S = F.copy()
    F.iloc[100] = 0.03
    S.iloc[100] = 0.0                                                  # ETF sem preço novo enquanto o índice sobe 3%
    _, resumo = hd.data_quality_report(pd.DataFrame({"S": S, "F": F}))
    assert resumo["dias com r_S=0 e |r_F|>1% (preço parado?)"] >= 1


def test_estatisticas_descritivas():
    d = hd.simulate_data(900, kind="cross")
    tab = hd.descriptive_stats({"sim_cross": d})
    assert list(tab.index.get_level_values(1)) == ["à vista", "futuro (proxy)"] and (tab["Obs."] == 900).all()
    assert tab["Curtose (exc.)"].iloc[0] > 0 and 0 < tab["corr(S,F)"].iloc[0] < 1 and tab["p-valor ARCH-LM(5)"].notna().all()


def test_posicao_inicial_h0():
    he = hd.apply_rebalance(np.array([1.2, 1.3, 0.7, 0.8]), delta=10.0, h0=0.9)      # banda larga: nunca negocia
    assert np.allclose(he, 0.9)
    assert np.allclose(hd.apply_rebalance(np.array([1.2, 1.3]), delta=10.0), 1.2)    # sem h0: usa h*_0
    assert hd.Config().h0_window == 21


def test_relatorio_de_qualidade_e_remocao_de_dias_ruins():
    idx = pd.bdate_range("2015-01-02", periods=800)
    rng = np.random.default_rng(0)
    F = pd.Series(rng.normal(0, 0.01, 800), index=idx)
    S = F + rng.normal(0, 0.0005, 800)
    S.iloc[300] += 0.06                                                    # falha de dados injetada
    df = pd.DataFrame({"S": S, "F": F})
    worst, resumo = hd.data_quality_report(df, top=3)
    assert worst.index[0] == idx[300] and resumo["dias com |z|>6"] >= 1 and resumo["corr(S,F)"] > 0.9
    df2, roll2, removidos = hd.drop_flagged_days(df, np.zeros(800, bool))
    assert idx[300] in removidos and len(df2) == len(roll2) == 800 - len(removidos)


def test_figuras_do_artigo():
    import os
    cfg = hd.Config(n_train=500, window_dcc=500, select_days=300, n_boot=100)
    d = hd.simulate_data(1400, kind="cross")
    with tempfile.TemporaryDirectory() as tmp, _mudo():
        res = hd.run_pipeline("sim_cross", d, cfg, hd.ind_roll_mask(d.index), outdir=tmp)
        figs = hd.paper_figures({"sim_cross": res}, os.path.join(tmp, "figs"))
        assert set(figs) == {"razoes_alvo", "fronteira", "custo_banda", "regimes"}
        assert all(os.path.getsize(p) > 5000 for p in figs.values())
        for base in ("MQO rolling", "MQO estático"):
            assert os.path.getsize(hd.fig_frontier({"sim_cross": res}, os.path.join(tmp, f"f_{base[:3]}.png"),
                                                   baseline=base)) > 5000
        caso = hd.load_case_from_csv(tmp, "sim_cross")          # recarga a partir dos CSV
        assert {"fronteira", "liquido", "regimes", "targets"} <= set(caso)


# ---------------------------------------------------------------- robustez
def _cfg_rob(**kw):
    base = dict(n_train=500, window_dcc=500, select_days=300, n_boot=100)
    base.update(kw)
    return hd.Config(**base)


def test_robustez_base_reproduz_o_pipeline():
    """O cenário 'Base' tem de dar os mesmos números do run_pipeline (mesmo benchmark, mesmo δ*)."""
    cfg = _cfg_rob()
    d = hd.simulate_data(1400, kind="cross")
    roll = hd.ind_roll_mask(d.index)
    with tempfile.TemporaryDirectory() as tmp, _mudo():
        res = hd.run_pipeline("s", d, cfg, roll, outdir=tmp)
    sm = hd.scenario_summary(d, cfg, roll)
    ev = res["avaliacao"]
    base = ev.loc["MQO rolling, δ=0", "Red. variância (%)"]
    for mdl in ("DCC-GARCH (t)",):
        linha = sm[(sm.modelo == mdl) & (sm.variante == "δ=0")].iloc[0]
        esperado = ev.loc[f"{mdl}, δ=0", "Red. variância (%)"] - base
        assert abs(linha["ΔVR vs MQO rolling (p.p.)"] - esperado) < 1e-8
    ew = ev.index[ev.index.str.startswith("EWMA") & ev.index.str.endswith("δ=0")][0]
    l2 = sm[(sm.modelo == "EWMA") & (sm.variante == "δ=0")].iloc[0]
    assert abs(l2["ΔVR vs MQO rolling (p.p.)"] - (ev.loc[ew, "Red. variância (%)"] - base)) < 1e-8
    assert abs(sm[sm.variante == "δ=0"]["δ* (σ)"]).max() == 0


def test_robustez_truncar_amostra_equivale_a_reestimar():
    """Truncar depois de estimar = reestimar com a amostra truncada (EWMA/MQO exatos; DCC com tolerância do backcast)."""
    cfg = _cfg_rob()
    d = hd.simulate_data(1500, kind="cross")
    roll = hd.ind_roll_mask(d.index)
    fim = d.index[1300]
    a = hd.scenario_summary(d, cfg, roll, data_end=fim)
    b = hd.scenario_summary(d[d.index <= fim], cfg, roll[: 1301])
    for mdl, tol in (("EWMA", 1e-9), ("DCC-GARCH (t)", 0.05)):
        for var in ("δ=0", "δ*"):
            x = a[(a.modelo == mdl) & (a.variante == var)]["ΔVR vs MQO rolling (p.p.)"].iloc[0]
            y = b[(b.modelo == mdl) & (b.variante == var)]["ΔVR vs MQO rolling (p.p.)"].iloc[0]
            assert abs(x - y) < tol, (mdl, var, x, y)


def test_run_robustness_e_figura():
    import os
    cfg = _cfg_rob()
    d = hd.simulate_data(1400, kind="cross")
    roll = hd.ind_roll_mask(d.index)
    cenarios = [("Base", "Base", {}, None, 1), ("Custos", "c = 5 bps", {"c": 0.0005}, None, 1),
                ("Frequência", "m = 5", {}, None, 5), ("Janelas", "curta demais", {"select_days": 5000}, None, 1)]
    with tempfile.TemporaryDirectory() as tmp, _mudo():
        out = hd.run_robustness({"sim_cross": (d, roll), "sim_cross2": (d, roll)}, cfg, cenarios, outdir=tmp)
        assert os.path.exists(os.path.join(tmp, "robustez.csv"))
        assert set(out["cenário"]) == {"Base", "c = 5 bps", "m = 5"}      # o cenário impossível é ignorado
        assert len(out) == 2 * 3 * 2 * 2                                  # casos x cenários x modelos x variantes
        for v in ("delta0", "delta_star"):
            assert os.path.getsize(hd.fig_robustez(out, os.path.join(tmp, f"r_{v}.png"), v)) > 5000
    # custos maiores não podem reduzir o custo do δ=0
    c0 = out[(out.caso == "sim_cross") & (out.cenário == "Base") & (out.variante == "δ=0")]["Custo anual (bps)"].values
    c5 = out[(out.caso == "sim_cross") & (out.cenário == "c = 5 bps") & (out.variante == "δ=0")]["Custo anual (bps)"].values
    assert (c5 > c0).all()


def test_cenarios_padrao():
    lento, rapido = hd.robustness_scenarios("2026-10-23", True), hd.robustness_scenarios("2026-10-23", False)
    assert len(lento) - len(rapido) == 4 and lento[0][1] == "Base"
    assert all(len(x) == 5 for x in lento)
    assert len(hd.robustness_scenarios(None, False)) == len(rapido) - 1



def test_download_remove_ticker_sem_dados(monkeypatch=None):
    """Ticker inexistente (coluna toda NaN) é removido em vez de zerar a cesta."""
    import sys, types
    idx = pd.bdate_range("2020-01-01", periods=50)
    raw = pd.concat({"Close": pd.DataFrame({"AAA.SA": np.linspace(10, 12, 50), "ZZZ.SA": np.nan}, index=idx)}, axis=1)
    fake = types.SimpleNamespace(download=lambda *a, **k: raw)
    antigo = sys.modules.get("yfinance")
    sys.modules["yfinance"] = fake
    try:
        with _mudo():
            px = hd.download_prices(["AAA.SA", "ZZZ.SA"])
    finally:
        if antigo is None:
            del sys.modules["yfinance"]
        else:
            sys.modules["yfinance"] = antigo
    assert list(px.columns) == ["AAA.SA"]
    assert len(hd.basket_returns(px)[0]) == 49


def _universo_sintetico(n=1500, k=12, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    ri = rng.standard_t(5, n) * 0.012
    px = {}
    for j in range(k):
        beta = 0.6 + 0.08 * j
        px[f"A{j:02d}.SA"] = 20 * np.exp(np.cumsum(beta * ri + rng.normal(0, 0.012, n)))
    return pd.DataFrame(px, index=idx), pd.Series(1e5 * np.exp(np.cumsum(ri)), index=idx)


def test_basket_study_resumo_e_figura():
    import os
    px, ipx = _universo_sintetico()
    cfg = hd.Config(n_train=500, window_dcc=500, select_days=300, n_boot=50)
    with tempfile.TemporaryDirectory() as tmp, _mudo():
        df = hd.basket_study(px, ipx, cfg, n_baskets=3, size=4, seed=0, outdir=tmp)
        assert os.path.exists(os.path.join(tmp, "cestas.csv"))
        assert len(df) == 3 * 3 and set(df["modelo"]) == {"Ingênuo (h = 1)", "MQO estático", "EWMA"}
        sm = hd.basket_summary(df)
        assert (sm["Cestas"] == 3).all()
        assert os.path.getsize(hd.fig_basket_study(df, os.path.join(tmp, "c.png"))) > 5000
    # a referência MQO rolling é a mesma dentro de cada cesta
    assert df.groupby("cesta")["Red. variância MQO rolling (%)"].nunique().eq(1).all()


def test_gjr_no_dcc_muda_so_o_dcc():
    cfg = _cfg_rob()
    d = hd.simulate_data(1300, kind="cross")
    roll = hd.ind_roll_mask(d.index)
    import dataclasses
    a = hd.scenario_summary(d, cfg, roll)
    b = hd.scenario_summary(d, dataclasses.replace(cfg, gjr=True), roll)
    ew = lambda x: x[x.modelo == "EWMA"]["ΔVR vs MQO rolling (p.p.)"].values
    assert np.allclose(ew(a), ew(b))
    dc = lambda x: x[x.modelo == "DCC-GARCH (t)"]["ΔVR vs MQO rolling (p.p.)"].values
    assert not np.allclose(dc(a), dc(b))


if __name__ == "__main__":
    testes = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    falhas = 0
    for nome, f in testes:
        try:
            f()
            print(f"OK    {nome}")
        except Exception as e:                                       # noqa: BLE001
            falhas += 1
            print(f"FALHA {nome}: {type(e).__name__}: {e}")
    print(f"\n{len(testes) - falhas}/{len(testes)} testes passaram")
    if falhas:                       # em notebook, sair com código 0 geraria um aviso inútil
        raise SystemExit(1)
