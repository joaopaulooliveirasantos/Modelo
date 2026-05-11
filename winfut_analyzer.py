import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import pandas_ta as ta
from prophet import Prophet
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import datetime
from scipy.signal import find_peaks

def init_mt5():
    if not mt5.initialize():
        print(f"Falha ao inicializar o MT5. Erro: {mt5.last_error()}")
        return False
    print("MT5 inicializado com sucesso.")
    return True

def get_data(symbol="WIN$N", timeframe=mt5.TIMEFRAME_M5, num_candles=2000):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, num_candles)
    if rates is None:
        print(f"Falha ao obter dados para {symbol}. Erro: {mt5.last_error()}")
        return None
    
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True, drop=False)
    return df

def apply_technical_analysis(df):
    # RSI (Zonas de Compra/Venda)
    df['RSI_14'] = df.ta.rsi(length=14)
    
    # MACD (Tendências)
    macd = df.ta.macd(fast=12, slow=26, signal=9)
    df = pd.concat([df, macd], axis=1)
    
    # Bollinger Bands (Retorno à Média)
    bbands = df.ta.bbands(length=20, std=2)
    df = pd.concat([df, bbands], axis=1)
    
    # Médias Móveis (Tendência)
    df['SMA_20'] = df.ta.sma(length=20)
    df['SMA_50'] = df.ta.sma(length=50)
    
    # Suportes e Resistências usando picos (local extrema)
    # Encontra picos de resistência (máximas) e picos de suporte (mínimas invertidas)
    distance = 20 # Distância mínima entre picos
    prominence = 50 # Proeminência mínima em pontos (WIN)
    
    highs = df['high'].values
    lows = -df['low'].values # Inverte para achar mínimos
    
    peaks, _ = find_peaks(highs, distance=distance, prominence=prominence)
    troughs, _ = find_peaks(lows, distance=distance, prominence=prominence)
    
    df['Resistance'] = np.nan
    df['Support'] = np.nan
    
    df.iloc[peaks, df.columns.get_loc('Resistance')] = df.iloc[peaks]['high']
    df.iloc[troughs, df.columns.get_loc('Support')] = df.iloc[troughs]['low']
    
    return df

def run_prophet_forecast(df, periods=30, freq='5min'):
    # Prepara dados para o Prophet
    df_prophet = pd.DataFrame({
        'ds': df['time'],
        'y': df['close']
    }).reset_index(drop=True)
    
    # Treina o modelo (usando apenas as últimas observações para ser mais rápido e captar tendência recente)
    model = Prophet(daily_seasonality=True, weekly_seasonality=False, yearly_seasonality=False)
    model.fit(df_prophet.tail(1000)) 
    
    # Cria o dataframe futuro e prevê
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)
    
    return forecast

def plot_analysis(df, forecast, symbol):
    # Cria figura com subplots: Preço (com Bandas e Forecast), RSI e MACD
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, 
                        vertical_spacing=0.03, subplot_titles=(f'Análise de {symbol}', 'RSI', 'MACD'),
                        row_heights=[0.6, 0.2, 0.2])

    # 1. Gráfico de Candlestick
    fig.add_trace(go.Candlestick(x=df['time'],
                open=df['open'], high=df['high'],
                low=df['low'], close=df['close'], name='Preço'), row=1, col=1)
                
    # Bandas de Bollinger
    fig.add_trace(go.Scatter(x=df['time'], y=df['BBL_20_2.0'], 
                             line=dict(color='rgba(0, 0, 255, 0.3)', width=1), name='Banda Inferior (Compra)'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df['time'], y=df['BBU_20_2.0'], 
                             line=dict(color='rgba(255, 0, 0, 0.3)', width=1), name='Banda Superior (Venda)'), row=1, col=1)
                             
    # Previsão Prophet
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], 
                             line=dict(color='orange', width=2, dash='dot'), name='Previsão (Prophet)'), row=1, col=1)
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_upper'], 
                             line=dict(color='rgba(255, 165, 0, 0.2)', width=0), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_lower'], 
                             line=dict(color='rgba(255, 165, 0, 0.2)', width=0), fill='tonexty', name='Intervalo Previsão'), row=1, col=1)

    # Suportes e Resistências
    fig.add_trace(go.Scatter(x=df['time'], y=df['Resistance'], mode='markers', 
                             marker=dict(color='red', size=8, symbol='triangle-down'), name='Resistência'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df['time'], y=df['Support'], mode='markers', 
                             marker=dict(color='green', size=8, symbol='triangle-up'), name='Suporte'), row=1, col=1)

    # 2. RSI
    fig.add_trace(go.Scatter(x=df['time'], y=df['RSI_14'], line=dict(color='purple', width=1.5), name='RSI'), row=2, col=1)
    # Linhas de sobrecompra e sobrevenda
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
    
    # 3. MACD
    fig.add_trace(go.Bar(x=df['time'], y=df['MACDh_12_26_9'], name='Histograma MACD', marker_color='gray'), row=3, col=1)
    fig.add_trace(go.Scatter(x=df['time'], y=df['MACD_12_26_9'], line=dict(color='blue', width=1.5), name='MACD'), row=3, col=1)
    fig.add_trace(go.Scatter(x=df['time'], y=df['MACDs_12_26_9'], line=dict(color='orange', width=1.5), name='Sinal MACD'), row=3, col=1)

    fig.update_layout(height=900, title_text="Análise Completa e Previsão", showlegend=True,
                      xaxis_rangeslider_visible=False)
                      
    fig.show()

def main():
    # Símbolo do contrato futuro. 'WIN$N' é o padrão de rolagem contínua na XP/Rico/Clear no MT5. 
    # Caso use outra corretora, talvez seja necessário usar o contrato atual, ex: 'WINM24'.
    symbol = "WIN$N" 
    
    if not init_mt5():
        return
        
    print(f"Coletando dados para {symbol}...")
    df = get_data(symbol=symbol, timeframe=mt5.TIMEFRAME_M5, num_candles=1000)
    
    if df is not None and not df.empty:
        print("Aplicando análise técnica (RSI, Bollinger, MACD, Suportes/Resistências)...")
        df = apply_technical_analysis(df)
        
        print("Gerando previsão com Prophet...")
        # Ignorando avisos do prophet para simplificar a saída no terminal
        import logging
        logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
        forecast = run_prophet_forecast(df, periods=30, freq='5min')
        
        print("Montando o gráfico interativo...")
        plot_analysis(df, forecast, symbol)
    else:
        print("Nenhum dado retornado. Verifique o símbolo do ativo no MT5.")
        
    mt5.shutdown()

if __name__ == "__main__":
    main()
