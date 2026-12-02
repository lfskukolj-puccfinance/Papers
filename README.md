# Hedge dinâmico vale o custo? Evidência do mercado acionário brasileiro

Código e notebook que reproduzem os resultados do artigo de mesmo título, de Luis Fernando Stange Kukolj.

O estudo compara cinco razões de hedge de mínima variância fora da amostra, com custos de transação e bandas de inércia:
ingênua (h = 1), MQO estático, MQO em janela móvel, EWMA e DCC-GARCH com inovações t.
Os casos são um hedge direto (BOVA11) e dois hedges cruzados (cestas de dez ações), todos contra o futuro mini de Ibovespa.

*English summary: code and Colab notebook for an out-of-sample comparison of naive, static OLS, rolling OLS, EWMA and DCC-GARCH hedge ratios on B3 data, net of transaction costs and with no-trade bands.*

## Conteúdo

| Arquivo | O que é |
|---|---|
| `hedge_dinamico.py` | Módulo com toda a metodologia: estimadores, rebalanceamento com banda, custos, seleção de δ\*, testes (Diebold-Mariano, bootstrap em blocos, Model Confidence Set), robustez, estudo com várias cestas e figuras. |
| `Hedge_Dinamico_Colab.ipynb` | Notebook para o Google Colab que baixa os dados, roda tudo e gera as tabelas e as figuras do artigo. |
| `test_hedge_dinamico.py` | 32 testes automatizados (`pytest`). |
| `requirements.txt` | Dependências. |

## Como reproduzir o artigo

1. Abra `Hedge_Dinamico_Colab.ipynb` no Google Colab e execute tudo (*Ambiente de execução → Executar tudo*).
2. Os padrões do notebook já reproduzem o artigo (`FONTE = "gratuito"`, `FUT_MODO = "continua"`).
3. Quando o notebook pedir, envie o CSV da série contínua do futuro (veja **Dados**).
4. Ao final, o notebook baixa `resultados.zip`, com todos os CSVs, as figuras e `versoes.txt`.

Na rodada usada no artigo, a execução completa, com os 30 cenários de robustez e as 40 cestas, levou cerca de 20 minutos no Colab, depois da coleta dos dados; o DCC-GARCH é a parte lenta.

## Dados

Todos os dados são gratuitos.

- **Ações, BOVA11 e índice Ibovespa:** baixados automaticamente do Yahoo Finance pela biblioteca `yfinance`, com preços ajustados por proventos.
- **Futuro mini de Ibovespa (série contínua):** baixe a página "Ibovespa Futuros", dados históricos, do Investing.com, de 01/01/2008 até a data desejada, em CSV diário. O site pode pedir um cadastro gratuito. Com a página em português, as datas vêm como dd/mm/aaaa (`DATA_DIA_PRIMEIRO = True`). Esse arquivo não é redistribuído aqui.

Os saltos de rolagem da série contínua são neutralizados de forma aproximada (Seção 3.3 do artigo). O módulo também aceita séries por contrato (`FONTE = "upload"` ou `"drive"`); o formato está descrito no notebook.

## Reprodutibilidade

- Os resultados do artigo usam dados obtidos em dezembro de 2026. O Yahoo Finance pode revisar preços depois, o que muda levemente os números.
- A estimação do DCC-GARCH é sensível ao ambiente de execução: em duas execuções com dados praticamente idênticos, a razão-alvo do DCC-GARCH diferiu em no máximo 0,009. Sem banda, o efeito nos resultados é desprezível; com a banda escolhida automaticamente, ele é relevante (Seção 6.2 do artigo). Para reproduzir os números exatos, use as versões registradas em `resultados/versoes.txt`.
- As demais partes (MQO, EWMA, bootstrap, MCS e sorteio das cestas) são determinísticas, com sementes fixas.

## Testes

```bash
pip install -r requirements.txt
pytest -q
```

## Citação

Kukolj, L. F. S. (2026). *Hedge dinâmico vale o custo? Evidência do mercado acionário brasileiro*. Documento de trabalho.

## Licença

MIT (veja `LICENSE`).
