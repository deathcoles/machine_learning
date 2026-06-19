# ==========================================
# IMPORTAÇÃO DAS BIBLIOTECAS
# ==========================================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Modelos solicitados
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

# ==========================================
# ETAPA 1 e 2: COLETA E PRÉ-PROCESSAMENTO
# ==========================================
# Carregando os dados
df = pd.read_csv('Salary_dataset.csv')
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

# Transformando a regressão num problema de classificação binária
mediana = df['Salary'].median()
df['Salario_Alto'] = (df['Salary'] > mediana).astype(int)

X = df[['YearsExperience']]
y = df['Salario_Alto']

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Normalização (Exigida pela Regressão Logística, mas não pelos outros dois)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)


# ==========================================
# ESTILO 1: REGRESSÃO LOGÍSTICA
# ==========================================
print("=== 1. REGRESSÃO LOGÍSTICA ===")
modelo_lr = LogisticRegression(random_state=42)
modelo_lr.fit(X_train_sc, y_train)

# Coeficientes — feature com maior |coef| tem mais impacto
print("Coeficientes:", modelo_lr.coef_)
print("Intercepto:", modelo_lr.intercept_)

# Probabilidade de cada classe (não só 0 ou 1)
probas_lr = modelo_lr.predict_proba(X_test_sc)
print("\nP(Baixo) / P(Alto) [Primeiros 3]:\n", probas_lr[:3])

y_pred_lr = modelo_lr.predict(X_test_sc)

# Mudar o limiar de decisão (padrão é 0.5)
# Só classifica como Salário Alto (1) com 70% de confiança
y_pred_strict = (probas_lr[:, 1] >= 0.7).astype(int)
print("\nPrevisões Padrão (Limiar 0.5): ", y_pred_lr)
print("Previsões Estritas (Limiar 0.7):", y_pred_strict)
print("\n" + "="*40 + "\n")


# ==========================================
# ESTILO 2: ÁRVORE DE DECISÃO
# ==========================================
print("=== 2. ÁRVORE DE DECISÃO ===")
# Árvore NÃO precisa de normalização
modelo_dt = DecisionTreeClassifier(
    max_depth=4,          # profundidade máxima
    min_samples_leaf=10,  # mínimo de amostras por folha
    random_state=42
)
modelo_dt.fit(X_train, y_train)  # sem scaler!

# Visualizar as regras em texto — muito útil para explicar!
regras = export_text(modelo_dt, feature_names=list(X.columns))
print("Regras da Árvore:\n")
print(regras)

# Importância de cada feature
print("Importância de cada feature:")
for feat, imp in zip(X.columns, modelo_dt.feature_importances_):
    print(f"{feat}: {imp:.3f}")

y_pred_dt = modelo_dt.predict(X_test)
print("\n" + "="*40 + "\n")


# ==========================================
# ESTILO 3: NAIVE BAYES
# ==========================================
print("=== 3. NAIVE BAYES ===")
# Para features numéricas contínuas: GaussianNB
# Naive Bayes NÃO precisa de normalização
modelo_nb = GaussianNB()
modelo_nb.fit(X_train, y_train)

y_pred_nb = modelo_nb.predict(X_test)

# Probabilidades — ponto forte do Naive Bayes!
probas_nb = modelo_nb.predict_proba(X_test)
print("Probabilidades (GaussianNB) [Primeiros 3]:\n", probas_nb[:3])

print("\n--- Exemplo de Texto (MultinomialNB) ---")
# Exemplo com texto (classificação de e-mails), conforme o estilo enviado
textos = ["promoção grátis clique", "reunião amanhã às 9h", "clique e ganhe", "relatório financeiro mensal"]
labels = [1, 0, 1, 0]  # 1: Spam, 0: Não-Spam

vec = CountVectorizer()
X_vec = vec.fit_transform(textos)
modelo_texto = MultinomialNB()
modelo_texto.fit(X_vec, labels)
print("Modelo de texto treinado com sucesso! (Features extraídas:", vec.get_feature_names_out(), ")")