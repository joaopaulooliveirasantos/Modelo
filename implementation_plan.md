# Analisador WINFUT (Mini Índice)

Este plano detalha a criação de um programa em Python focado na análise do mini-índice futuro (WINFUT). O programa englobará aquisição de dados via MetaTrader 5, análise técnica avançada (tendências, zonas de compra/venda, suportes/resistências) e previsão de preços usando Prophet.

## Decisões Arquiteturais
- **Fonte de Dados:** MetaTrader 5 (MT5) para dados intradiários reais.
- **Previsão de Preço:** Facebook Prophet para previsão de séries temporais.
- **Interface Gráfica:** Plotly para gráficos interativos (candlesticks e indicadores).

## Proposed Changes

Os arquivos serão criados no diretório do projeto: `c:\Users\prva66\Desenv\Modelo`

### Dependências Iniciais

Criaremos um arquivo `requirements.txt` com as bibliotecas necessárias.

#### [NEW] requirements.txt
- `pandas` e `numpy` para manipulação de dados.
- `MetaTrader5` para integração com o MT5 e busca de dados intradiários históricos e em tempo real.
- `pandas-ta` para os indicadores de análise técnica.
- `prophet` para previsão de preços de séries temporais.
- `plotly` para visualização interativa em HTML/Browser.

### Módulo Principal de Análise

Criaremos o script em Python que executará todas as etapas.

#### [NEW] winfut_analyzer.py
O script será dividido nas seguintes responsabilidades:
1. **Coleta de Dados:** Função para conectar no MT5 e baixar dados (OHLCV) intradiários do `WIN$N` ou `WINFUT` ou o contrato atual (ex: `WINM24`).
2. **Análise de Tendências:** Cálculo de Médias Móveis (SMA/EMA) e MACD.
3. **Suportes e Resistências:** Identificação de picos e fundos locais (Local Extrema) ou Pivot Points.
4. **Retorno à Média:** Cálculo de Bandas de Bollinger para identificar quando o preço se afasta muito da média.
5. **Zonas de Compra e Venda:** Uso do RSI (Índice de Força Relativa) e Estocástico para indicar sobrecompra (potencial venda) e sobrevenda (potencial compra).
6. **Previsão (Forecast):** Treinamento do modelo Prophet com os preços de fechamento para projetar o preço nos próximos períodos intradiários.
7. **Visualização/Relatório:** Função para plotar o gráfico completo com os indicadores usando `plotly`.

## Verification Plan

### Testes Manuais
- Instalar dependências usando `pip install -r requirements.txt`.
- Executar o script `winfut_analyzer.py` (requer que o MetaTrader 5 esteja aberto e logado na máquina).
- Verificar se o gráfico interativo é gerado corretamente no navegador com as linhas de tendência, previsão, suportes e resistências.
