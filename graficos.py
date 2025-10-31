# -------------------------------------------------------------------
# Dependências: pandas, numpy, matplotlib, scipy, scikit-learn
# -------------------------------------------------------------------

# --- Importação das Bibliotecas ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import norm, gamma
from sklearn.model_selection import train_test_split
import sys # Usado para sair do script se o arquivo não for encontrado

print("### Início do Script de Análise do Projeto ###")

# --- Parte 1: Carregar Dados ---
print("\n--- Parte 1: Carregando Dados ---")
file_path = 'ndt_tests_corrigido.csv'
try:
    df = pd.read_csv(file_path)
    print(f"Dados carregados com sucesso de {file_path}")
    print(f"Total de registros originais: {len(df)}")
except FileNotFoundError:
    print(f"ERRO: Arquivo {file_path} não encontrado.")
    print("Por favor, coloque o arquivo .csv na mesma pasta do script.")
    sys.exit() # Encerra o script

# --- Parte 2: Limpeza e Estatísticas Descritivas (Item 3.1) ---
print("\n--- Parte 2: Limpeza e Estatísticas Descritivas (Item 3.1) ---")

# Limpeza: Remover valores negativos.
# Valores negativos (ex: -1.0) são interpretados como códigos de erro
# de medição e não como dados válidos.
df_cleaned = df[
    (df['download_throughput_bps'] >= 0) &
    (df['upload_throughput_bps'] >= 0) &
    (df['rtt_download_sec'] >= 0) &
    (df['rtt_upload_sec'] >= 0) &
    (df['packet_loss_percent'] >= 0)
].copy()
print(f"Registros após limpeza (remoção de {len(df) - len(df_cleaned)} entradas): {len(df_cleaned)}")

# Normalização: Converter perda de percentual [0, 100] para fração [0, 1].
# Isso é um requisito matemático para o Modelo Beta-Binomial (Seção 4.2).
df_cleaned['loss_fraction'] = df_cleaned['packet_loss_percent'] / 100.0


# --- Cálculo das Estatísticas (para copiar para o LaTeX) ---
# O projeto pede estatísticas para cada variável, por cliente e servidor.
print("\n--- Estatísticas (Item 3.1) ---")
print("As tabelas a seguir devem ser copiadas para o relatório LaTeX.\n")

variables_of_interest = [
    'download_throughput_bps', 'upload_throughput_bps',
    'rtt_download_sec', 'rtt_upload_sec', 'loss_fraction'
]
quantiles = [0.90, 0.99]
aggregations = ['mean', 'median', 'var', 'std']

# Por Cliente
print("\n--- RTT (Download) por Cliente ---")
rtt_client_stats = df_cleaned.groupby('client')['rtt_download_sec'].agg(aggregations)
rtt_client_q = df_cleaned.groupby('client')['rtt_download_sec'].quantile(quantiles).unstack()
print(pd.concat([rtt_client_stats, rtt_client_q], axis=1))

print("\n--- Fração de Perda por Cliente ---")
loss_client_stats = df_cleaned.groupby('client')['loss_fraction'].agg(aggregations)
loss_client_q = df_cleaned.groupby('client')['loss_fraction'].quantile(quantiles).unstack()
print(pd.concat([loss_client_stats, loss_client_q], axis=1))

# Por Servidor
print("\n--- RTT (Download) por Servidor ---")
rtt_server_stats = df_cleaned.groupby('server')['rtt_download_sec'].agg(aggregations)
rtt_server_q = df_cleaned.groupby('server')['rtt_download_sec'].quantile(quantiles).unstack()
print(pd.concat([rtt_server_stats, rtt_server_q], axis=1))

print("\n--- Fração de Perda por Servidor ---")
loss_server_stats = df_cleaned.groupby('server')['loss_fraction'].agg(aggregations)
loss_server_q = df_cleaned.groupby('server')['loss_fraction'].quantile(quantiles).unstack()
print(pd.concat([loss_server_stats, loss_server_q], axis=1))
# (As estatísticas de Throughput também são calculadas, mas omitidas aqui para brevidade)


# --- Parte 3: Análise Gráfica (EDA) (Item 3.1) ---
print("\n--- Parte 3: Gerando Gráficos da EDA (Item 3.1) ---")

# Seleção dos clientes para análise
# client08: Alta perda, RTT alto e variável
# client13: Alta perda, RTT baixo e estável
client_A = 'client08'
client_B = 'client13'

df_A = df_cleaned[df_cleaned['client'] == client_A]
df_B = df_cleaned[df_cleaned['client'] == client_B]
df_AB = df_cleaned[df_cleaned['client'].isin([client_A, client_B])]

# 1. Histograma (RTT)
# Usamos bins=15 para "suavizar" a visualização e focar na forma geral,
# pois os dados da cauda são muito esparsos.
plt.figure(figsize=(10, 6))
plt.hist(df_A['rtt_download_sec'], bins=15, alpha=0.7, label=f'{client_A} RTT Download', density=True)
plt.hist(df_B['rtt_download_sec'], bins=15, alpha=0.7, label=f'{client_B} RTT Download', density=True)
plt.title('Histograma de RTT (Download) - Clientes A vs B (bins=15)')
plt.xlabel('RTT (Download) em segundos')
plt.ylabel('Densidade')
plt.legend()
plt.grid(True)
plt.savefig('eda_histogram_rtt.png')

# 2. Boxplot (Throughput)
# Usamos 'tick_labels' em vez de 'labels' para evitar MatplotlibDeprecationWarning.
plt.figure(figsize=(10, 6))
data_to_plot = [df_A['download_throughput_bps'], df_B['download_throughput_bps']]
plt.boxplot(data_to_plot, tick_labels=[client_A, client_B])
plt.title('Boxplot de Download Throughput - Clientes A vs B')
plt.ylabel('Download Throughput (bps)')
plt.xlabel('Cliente')
plt.grid(True)
plt.savefig('eda_boxplot_throughput.png')

# 3. Scatter Plot (RTT vs. Perda)
# Este gráfico é solicitado no item 3.1 e justifica a escolha dos clientes.
plt.figure(figsize=(10, 6))
colors = df_AB['client'].map({client_A: 'blue', client_B: 'red'})
plt.scatter(df_AB['rtt_download_sec'], df_AB['loss_fraction'], alpha=0.5, c=colors)
plt.scatter([], [], color='blue', label=client_A) # Label para a legenda
plt.scatter([], [], color='red', label=client_B)  # Label para a legenda
plt.title(f'Scatter Plot RTT vs. Perda ({client_A} e {client_B})')
plt.xlabel('RTT (Download) em segundos')
plt.ylabel('Fração de Perda')
plt.legend()
plt.grid(True)
plt.savefig('eda_scatterplot_rtt_loss.png')
print("Gráficos da EDA (eda_*.png) salvos.")

# --- Parte 4: Máxima Verossimilhança (MLE) (Item 3.2) ---
print(f"\n--- Parte 4: Máxima Verossimilhança (MLE) (Item 3.2) ---")
print(f"Focando no client {client_A} para modelagem (N={len(df_A)})...")

# Focar no client08 (df_A)
data_rtt = df_A['rtt_download_sec']
data_throughput = df_A['download_throughput_bps']
data_loss = df_A['loss_fraction']

# 1. MLE para RTT (Normal)
# scipy.stats.norm.fit() calcula a média e o desvio padrão (MLE)
mu_mle_rtt, sigma_mle_rtt = norm.fit(data_rtt)
var_mle_rtt = sigma_mle_rtt**2
print(f"MLE RTT (Normal): mu={mu_mle_rtt:.4f}, var={var_mle_rtt:.4f}")

# 2. MLE para Throughput (Gamma)
# Usamos floc=0 (fix location at 0) pois o throughput não pode ser negativo.
# 'scale' (escala) é o parâmetro theta, que é o inverso do rate (beta).
k_mle_thr, loc_mle_thr, scale_mle_thr = gamma.fit(data_throughput, floc=0)
beta_mle_thr = 1.0 / scale_mle_thr
print(f"MLE Throughput (Gamma): k={k_mle_thr:.4f}, beta={beta_mle_thr:.8f}")

# 3. MLE para Perda (Binomial)
# O estimador MLE para 'p' de uma Binomial é a média amostral.
p_mle_loss = data_loss.mean()
print(f"MLE Perda (Binomial): p={p_mle_loss:.4f}")

# Salva os parâmetros para os gráficos de diagnóstico
mle_params_total = {
    'rtt_mu': mu_mle_rtt, 'rtt_sigma': sigma_mle_rtt,
    'thr_k': k_mle_thr, 'thr_scale': scale_mle_thr
}

# --- Parte 5: Avaliação do Ajuste MLE (Item 3.2) ---
print("\n--- Parte 5: Gerando Gráficos de Ajuste MLE (Item 3.2) ---")

# 1. Histograma vs PDF (RTT) - BINS=15
plt.figure(figsize=(10, 6))
plt.hist(data_rtt, bins=15, density=True, alpha=0.7, label='Dados Reais (RTT client08)')
x_min, x_max = plt.xlim()
x = np.linspace(x_min, x_max, 100)
pdf = norm.pdf(x, loc=mle_params_total['rtt_mu'], scale=mle_params_total['rtt_sigma'])
plt.plot(x, pdf, 'r-', linewidth=2, label='PDF Normal Ajustada (MLE)')
plt.title('Avaliação do Ajuste MLE: Histograma vs PDF (RTT) (bins=15)')
plt.xlabel('RTT (segundos)')
plt.ylabel('Densidade')
plt.legend()
plt.grid(True)
plt.savefig('mle_hist_fit_rtt.png')

# 2. QQ Plot (RTT)
# Compara os quantis dos dados com os quantis teóricos da Normal.
# Se os pontos seguem a linha, o ajuste é bom.
plt.figure(figsize=(10, 6))
stats.probplot(data_rtt, dist=norm, sparams=(mle_params_total['rtt_mu'], mle_params_total['rtt_sigma']), plot=plt)
plt.title('Avaliação do Ajuste MLE: QQ Plot (RTT vs Normal)')
plt.grid(True)
plt.savefig('mle_qq_plot_rtt.png')

# 3. Histograma vs PDF (Throughput) - BINS=20
plt.figure(figsize=(10, 6))
plt.hist(data_throughput, bins=20, density=True, alpha=0.7, label='Dados Reais (Throughput client08)')
x_min_thr, x_max_thr = plt.xlim()
x_thr = np.linspace(x_min_thr, x_max_thr, 200)
pdf_thr = gamma.pdf(x_thr, a=mle_params_total['thr_k'], loc=0, scale=mle_params_total['thr_scale'])
plt.plot(x_thr, pdf_thr, 'r-', linewidth=2, label='PDF Gamma Ajustada (MLE)')
plt.title('Avaliação do Ajuste MLE: Histograma vs PDF (Throughput) (bins=20)')
plt.xlabel('Throughput (bps)')
plt.ylabel('Densidade')
plt.legend()
plt.grid(True)
plt.savefig('mle_hist_fit_throughput.png')

# 4. QQ Plot (Throughput)
# Compara os quantis dos dados com os quantis teóricos da Gamma.
plt.figure(figsize=(10, 6))
stats.probplot(data_throughput, dist=gamma, sparams=(mle_params_total['thr_k'], 0, mle_params_total['thr_scale']), plot=plt)
plt.title('Avaliação do Ajuste MLE: QQ Plot (Throughput vs Gamma)')
plt.grid(True)
plt.savefig('mle_qq_plot_throughput.png')


print("Gráficos de ajuste MLE (mle_*.png) salvos.")

# --- Parte 6: Inferência Bayesiana (Cálculo da Posterior) (Item 3.3) ---
print("\n--- Parte 6: Inferência Bayesiana (Cálculo da Posterior) (Item 3.3) ---")

# 1. Divisão Treino/Teste
# 70% para treino (calcular posterior), 30% para teste (validar predição)
train_df, test_df = train_test_split(df_A, test_size=0.3, random_state=42, shuffle=True)
print(f"Dados de Treino: {len(train_df)}, Dados de Teste: {len(test_df)}")

# 2. Modelo RTT (Normal-Normal)
print("\nCalculando posterior do RTT (Normal-Normal)...")
data_rtt_train = train_df['rtt_download_sec']
# Parâmetro "conhecido" (sigma^2) é o MLE dos dados de TREINO
# (Conforme Seção 4.1.1 do projeto)
mu_mle_train_rtt, sigma_mle_train_rtt = norm.fit(data_rtt_train)
sigma2_conhecida = sigma_mle_train_rtt**2
n_rtt = len(data_rtt_train)
r_bar = data_rtt_train.mean()

# Priores (Fracamente informativa)
mu_0 = 0.0
tau2_0 = 1.0 # Variância alta, baixa confiança na prior

# Cálculo da Posterior (Fórmulas 4 e 5 do projeto)
tau2_n = 1.0 / ( (1.0 / tau2_0) + (n_rtt / sigma2_conhecida) )
mu_n = tau2_n * ( (mu_0 / tau2_0) + (n_rtt * r_bar / sigma2_conhecida) )
print(f"Posterior: mu|r ~ N(mu_n={mu_n:.4f}, tau2_n={tau2_n:.6f})")

# 3. Modelo Perda (Beta-Binomial)
print("\nCalculando posterior da Perda (Beta-Binomial)...")
data_loss_train = train_df['loss_fraction']
# Assumir n_t = 1000 pacotes por observação (Seção 4.2.2)
n_t = 1000
n_obs_loss = len(data_loss_train)
n_tot = n_obs_loss * n_t
# x_tot = sum(f_i * n_t)
x_tot = data_loss_train.sum() * n_t

# Priores (Não informativa - Uniforme)
a_0 = 1.0
b_0 = 1.0 # Beta(1,1) é uma distribuição Uniforme(0,1)

# Cálculo da Posterior (Fórmulas 10 e 11 do projeto)
a_n = a_0 + x_tot
b_n = b_0 + (n_tot - x_tot)
print(f"Posterior: p|D ~ Beta(a_n={a_n:.2f}, b_n={b_n:.2f})")

# 4. Modelo Throughput (Gamma-Gamma)
print("\nCalculando posterior do Throughput (Gamma-Gamma)...")
data_thr_train = train_df['download_throughput_bps']
# Parâmetro "conhecido" (shape k) é o MLE dos dados de TREINO
# (Conforme Seção 4.3 do projeto)
k_mle_train_thr, _, scale_mle_train_thr = gamma.fit(data_thr_train, floc=0)
k_conhecido = k_mle_train_thr
n_thr = len(data_thr_train)
y_sum = data_thr_train.sum()

# Priores (Fracamente informativa para o rate beta)
a_0_g = 1.0
b_0_g = 1e-9 # b_0 pequeno = alta variância da prior do rate

# Cálculo da Posterior (Fórmulas 20 e 21 do projeto)
a_n_g = a_0_g + (n_thr * k_conhecido)
b_n_g = b_0_g + y_sum
print(f"Posterior: beta|y ~ Gamma(a_n={a_n_g:.2f}, b_n={b_n_g:.2e})")

# Salvar parâmetros da posterior para a próxima etapa
bayes_params = {
    'rtt_mu_n': mu_n, 'rtt_tau2_n': tau2_n, 'rtt_sigma2_conhecida': sigma2_conhecida,
    'loss_a_n': a_n, 'loss_b_n': b_n,
    'thr_a_n': a_n_g, 'thr_b_n': b_n_g, 'thr_k_conhecido': k_conhecido
}

# --- Parte 7: Cálculo Preditivo e Comparações Finais (Item 3.3) ---
print("\n--- Parte 7: Cálculo Preditivo e Comparações Finais (Item 3.3) ---")

# 1. Estatísticas Reais dos Dados de TESTE (30%)
# Estes são os valores "verdadeiros" que nossa predição tentará acertar.
print("\n### Estatísticas Reais (Dados de Teste - 30%) ###")
test_stats = {
    'rtt_mean_real': test_df['rtt_download_sec'].mean(),
    'rtt_var_real': test_df['rtt_download_sec'].var(),
    'loss_mean_real': test_df['loss_fraction'].mean(),
    'thr_mean_real': test_df['download_throughput_bps'].mean(),
    'thr_var_real': test_df['download_throughput_bps'].var(),
}
print(pd.Series(test_stats))

# 2. Estatísticas Preditivas Posteriores (Bayes)
# Calculadas usando os parâmetros da posterior (treino)
print("\n### Estatísticas Preditivas (Bayes) ###")
pred_stats = {}

# RTT (Fórmula 6 do projeto)
# E[R_novo|r] = mu_n
# Var[R_novo|r] = sigma^2_conhecida + tau^2_n
pred_stats['rtt_mean_pred'] = bayes_params['rtt_mu_n']
pred_stats['rtt_var_pred'] = bayes_params['rtt_sigma2_conhecida'] + bayes_params['rtt_tau2_n']

# Perda (Fórmula 15 do projeto)
# E[X_novo/n* | D] = a_n / (a_n + b_n) (Média preditiva da fração)
pred_stats['loss_mean_pred'] = bayes_params['loss_a_n'] / (bayes_params['loss_a_n'] + bayes_params['loss_b_n'])

# Throughput (Fórmulas 24 e 25 do projeto)
# E[Y_novo|y] = k * b_n / (a_n - 1)
pred_stats['thr_mean_pred'] = bayes_params['thr_k_conhecido'] * bayes_params['thr_b_n'] / (bayes_params['thr_a_n'] - 1)
pred_stats['thr_var_pred'] = (bayes_params['thr_k_conhecido'] * (bayes_params['thr_k_conhecido'] + bayes_params['thr_a_n'] - 1) * bayes_params['thr_b_n']**2) / \
                           ( (bayes_params['thr_a_n'] - 1)**2 * (bayes_params['thr_a_n'] - 2) )
print(pd.Series(pred_stats))


# 3. Comparação Estimativas Pontuais (MLE vs Média Posterior Bayes)
# Compara as estimativas de parâmetros calculadas APENAS nos dados de treino.
print("\n### Comparação Estimativas Pontuais (Treino) ###")
# Recalcular MLEs do *treino* para a comparação
p_mle_train_loss = train_df['loss_fraction'].mean()
_k, _loc, scale_mle_train_thr = gamma.fit(train_df['download_throughput_bps'], floc=0)
beta_mle_train_thr = 1.0 / scale_mle_train_thr
# Média da posterior Gamma (para o rate beta)
beta_bayes_mean = bayes_params['thr_a_n'] / bayes_params['thr_b_n']

compare_stats = {
    'RTT_mu_MLE_Treino': mu_mle_train_rtt,
    'RTT_mu_Bayes_E[mu|r]': bayes_params['rtt_mu_n'],
    'Loss_p_MLE_Treino': p_mle_train_loss,
    'Loss_p_Bayes_E[p|D]': pred_stats['loss_mean_pred'],
    'Thr_beta_MLE_Treino': beta_mle_train_thr,
    'Thr_beta_Bayes_E[beta|y]': beta_bayes_mean
}
print(pd.Series(compare_stats))

print("\n### Script Concluído ###")
