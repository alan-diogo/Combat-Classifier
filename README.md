# 🚀 Combat-Classifier
*Um Projeto de NLP para Classificar Discussões de Esportes de Combate no Reddit*

**Descrição:** Um modelo de Machine Learning para classificar discussões de esportes de combate no Reddit (UFC, MMA, Boxing e BJJ).

Este projeto utiliza Processamento de Linguagem Natural (NLP) e Aprendizagem Supervisionada para classificar automaticamente posts do Reddit em suas respectivas comunidades.

## 🎯 Objetivo do Projeto

O objetivo deste projeto é construir e avaliar um modelo capaz de **identificar o assunto principal discutido pelos usuários**, mesmo quando o termo principal (ex: "UFC") não é mencionado explicitamente.

O principal desafio é a **alta sobreposição de vocabulário** entre os tópicos. Palavras como "luta", "campeão", "round" e "treino" são comuns em todas as categorias, exigindo que o modelo aprenda as nuances sutis de cada vocabulário para fazer uma classificação correta.

## 🛠️ Tecnologias Utilizadas

* **Python 3**
* **Praw:** Para coleta de dados via API do Reddit.
* **Scikit-learn:** Para o pipeline completo de ML (TF-IDF, SVD, Modelos e Métricas).
* **Numpy:** Para manipulação de arrays.
* **Seaborn & Matplotlib:** Para visualização de dados (Matrizes de Confusão).
* **Regex (`re`):** Para limpeza e pré-processamento de texto.

## ⚙️ Metodologia (Pipeline de Machine Learning)

O projeto seguiu um pipeline de ciência de dados ponta-a-ponta:

1.  **Coleta de Dados:** Extração dos 1000 posts mais recentes de 4 subreddits (`r/ufc`, `r/mma`, `r/boxing`, `r/BJJ`) usando a API do Reddit.
2.  **Pré-Processamento:** Limpeza dos textos removendo URLs, números, caracteres especiais e *stop words* (palavras comuns em inglês).
3.  **Engenharia de Atributos:** O texto limpo foi transformado em uma matriz numérica usando `TfidfVectorizer`, que dá peso à importância das palavras.
4.  **Redução de Dimensionalidade:** A matriz TF-IDF foi reduzida para 1000 componentes principais usando `TruncatedSVD` para otimizar o treinamento.
5.  **Modelagem:** Três modelos de classificação supervisionada foram treinados e comparados:
    * K-Nearest Neighbors (KNN)
    * Random Forest
    * Logistic Regression (Regressão Logística)
6.  **Avaliação:** O desempenho de cada modelo foi medido pela Acurácia, Relatório de Classificação (Precision, Recall, F1-Score) e Matrizes de Confusão.

## 📊 Resultados e Análise

O modelo de **Regressão Logística (LogReg)** foi o grande vencedor, alcançando a **acurácia geral de 91%**. A comparação revelou uma grande diferença na capacidade de cada algoritmo em lidar com a ambiguidade do vocabulário.

### 1. Regressão Logística (Acurácia: 91%) - 🏆 Vencedor

Este modelo foi o mais equilibrado e eficaz. Ele superou os outros significativamente nas classes mais difíceis (`r/ufc` e `r/mma`) e teve o menor índice de confusão entre os tópicos.

* **Recall (r/ufc):** 73.53%
* **Recall (r/mma):** 82.35%

![Matriz de Confusão - Regressão Logística](matriz_confusao_logreg.png)

### 2. Random Forest (Acurácia: 88%)

Apresentou um resultado muito bom e robusto, sendo quase perfeito em `r/BJJ`. No entanto, teve mais dificuldade que o LogReg, confundindo mais os posts de `r/ufc` e `r/mma` com `r/boxing`.

* **Recall (r/ufc):** 64.71%
* **Recall (r/mma):** 67.65%

![Matriz de Confusão - RandomForest](matriz_confusao_rf.png)

### 3. KNN (Acurácia: 36%)

O modelo KNN falhou completamente nesta tarefa. Por ser um modelo mais simples, ele não conseguiu lidar com a sobreposição de vocabulário e classificou incorretamente a grande maioria dos posts como `r/boxing`.

![Matriz de Confusão - KNN](matriz_confusao_knn.png)

## 💡 Conclusão

O projeto foi bem-sucedido em criar um classificador de texto com alta acurácia (91%), provando que é possível diferenciar tópicos de nicho com vocabulário similar.

A Regressão Logística (combinada com TF-IDF e SVD) provou ser a abordagem mais eficaz para este problema. A falha do KNN também forneceu um *insight* valioso: modelos mais simples não são suficientes para tarefas de NLP com alta ambiguidade.
