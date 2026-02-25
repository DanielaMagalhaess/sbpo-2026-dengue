import plotly.express as px
import pandas as pd

import matplotlib.pyplot as plt
import plotly.graph_objects as go

from IPython.display import display
from itertools import combinations, combinations_with_replacement as cr
from urllib3.util import parse_url
from urllib.parse import urlparse
from scipy import stats
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import brier_score_loss

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
import random
import itertools
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV

#Funções de visualizações
##################################

def plot_bar_por_variavel(df, variavel, hospitaliz = 'HOSPITALIZ', replace=True, title=None):
    
    df_plot = (
        df
        .assign(variavel=lambda _df: _df[variavel].astype(str))
        .groupby([variavel, hospitaliz])[['TP_NOT']]
        .count()
        .reset_index()
    )

    if replace:
        df_plot = df_plot.replace({1.0: 'Sim', 0.0: 'Não'})

    df_plot = (
        df_plot
        .assign(percentual=lambda _df: _df['TP_NOT'] / _df['TP_NOT'].groupby(_df[hospitaliz]).transform('sum'))
        .rename(columns={'percentual': 'Média', hospitaliz: 'Hospitalização', 'TP_NOT': 'Volume'})
    )

    fig = px.bar(
        df_plot,
        x='Média', 
        y='Hospitalização', 
        title=f"{variavel} por {hospitaliz}" if title is None else title, 
        color=variavel,
        color_discrete_map={
            'Sim': 'green',
            'Não': 'red'
        },
        text=df_plot.apply(lambda row: f"{row['Média']*100:.2f}% ({row['Volume']})", axis=1)
    )

    fig.update_traces(textposition='outside')
    fig.add_vline(x=0.5, line_dash='dot', line_color='grey')
    fig.update_layout(xaxis={'categoryorder':'category ascending'})
    
    fig.show()


def plot_bar_por_variavel_inverso(df, lista, title, hospitaliz = 'HOSPITALIZ'):
  
    df_plot = (
        df
        .groupby([hospitaliz])[lista]
        .agg('sum')
        .reset_index()
        .melt(id_vars=hospitaliz, var_name="sintoma", value_name="total")
        .assign(percentual=lambda _df: (_df['total'] / _df['total'].groupby(_df['sintoma']).transform('sum')).round(4))
        .rename(columns={'percentual': 'Média', 'total': 'Volume'})
    )

    df_plot

    fig = px.bar(
        df_plot,
        x='Média', 
        y='sintoma', 
        title=title, 
        color=hospitaliz,
        color_discrete_map={
            'Sim, hospitalizou': 'orange',
            'Não hospitalizou': 'blue'
        },
        text=df_plot.apply(lambda row: f"{row['Média']*100:.2f}% ({row['Volume']})", axis=1)
    )

    fig.update_traces(textposition='outside')
    fig.add_vline(x=0.5, line_dash='dot', line_color='grey')
    fig.update_layout(xaxis={'categoryorder':'category ascending'})

    fig.show()


#Funções de modelagem
##################################


def encontrar_cutoff(modelo, X, y, random_state=42, test_size=0.3):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    
    modelo.fit(X_train, y_train)
    
    y_pred_proba = modelo.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    
    return round(optimal_threshold, 2)


def auc_ci_bootstrap(y_true, y_pred_proba, n_bootstraps=1000, ci=0.95, random_state=42):
    rng = np.random.RandomState(random_state)
    bootstrapped_scores = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = roc_auc_score(y_true[indices], y_pred_proba[indices])
        bootstrapped_scores.append(score)

    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()
    
    lower_percentile = ((1.0 - ci) / 2.0) * 100
    upper_percentile = (1.0 - (1.0 - ci) / 2.0) * 100
    lower = np.percentile(sorted_scores, lower_percentile)
    upper = np.percentile(sorted_scores, upper_percentile)
    mean_auc = np.mean(sorted_scores)
    return mean_auc, lower, upper

from sklearn.metrics import brier_score_loss
import numpy as np

def brier_ci_bootstrap(y_true, y_pred_proba, n_bootstraps=1000, ci=0.95, random_state=42):
    rng = np.random.RandomState(random_state)
    bootstrapped_scores = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue 
        score = brier_score_loss(y_true[indices], y_pred_proba[indices])
        bootstrapped_scores.append(score)

    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()

    lower_percentile = ((1.0 - ci) / 2.0) * 100
    upper_percentile = (1.0 - (1.0 - ci) / 2.0) * 100
    lower = np.percentile(sorted_scores, lower_percentile)
    upper = np.percentile(sorted_scores, upper_percentile)
    mean_brier = np.mean(sorted_scores)

    return mean_brier, lower, upper

def train_and_evaluate_model_cv(df, colunas, target_column='Resposta', cv_splits=5,
                                random_state=42, model_type='random_forest',
                                param_grid=None, search_method='grid', n_iter=5):

    # dividindo a base nas variável resposta (hospitaliza ou não), e nas colunas usadas para a modelagem
    X = df[colunas]
    y = df[target_column]

    model = model_type

    # não executa imediatamente a divisão do cross validation, apenas armazena a lógica
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    
    # vai pegar a media das metricas dos folds, e retornar a melhor combinação de hiperparametros. O grid faz todas as combinações, enquanto o randomized testa apenas algumas combinações
    if param_grid:
        if search_method == 'grid':
            search = GridSearchCV(model, param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
        else:
            search = RandomizedSearchCV(model, param_grid, cv=cv, n_iter=n_iter, scoring='roc_auc', n_jobs=-1, random_state=random_state)
        search.fit(X, y)
        best_model = search.best_estimator_
        best_params = search.best_params_
    else:
        best_model = model
        best_params = model.get_params()

    # pega o melhor modelo (melhor combinação de hiperparametros decidida acima), e calcula o melhor cutoff
    cutoff_otimo = encontrar_cutoff(best_model, X, y, random_state=random_state)

    y_pred_proba = cross_val_predict(
        best_model, X, y, cv=cv, method='predict_proba', n_jobs=-1
    )[:, 1]

    
    y_pred = (y_pred_proba >= cutoff_otimo).astype(int)
    
    cm = confusion_matrix(y, y_pred)
    cm_df = pd.DataFrame(cm, 
                         index=['Real 0', 'Real 1'], 
                         columns=['Predito 0', 'Predito 1'])

    print("\nMatriz de Confusão:")
    print(cm_df)
    print("\n")

    accuracy = accuracy_score(y, y_pred)
    precision_1 = precision_score(y, y_pred, pos_label=1)
    recall_1 = recall_score(y, y_pred, pos_label=1)
    f1_1 = f1_score(y, y_pred, pos_label=1)
    auc, auc_lower, auc_upper = auc_ci_bootstrap(y.values, y_pred_proba)
    brier, brier_lower, brier_upper = brier_ci_bootstrap(y.values, y_pred_proba)
    
    result_df = pd.DataFrame({
        'Modelo': model.__class__.__name__,
        'Colunas': [colunas],
        'Cutoff': cutoff_otimo,
        'Acuracia': [round(accuracy*100, 2)],
        '1 - F1 Score': [round(f1_1*100, 2)],
        '1 - Precisão': [round(precision_1*100, 2)],
        '1 - Recall': [round(recall_1*100, 2)],
        'AUC': [round(auc*100, 2)],
        'AUC IC95%': [f"[{round(auc_lower*100,2)} - {round(auc_upper*100,2)}]"],
        'Brier Score': [round(brier, 4)],
        'Brier IC95%': [f"[{round(brier_lower*100,2)} - {round(brier_upper*100,2)}]"],
        'Hiperparâmetros': [best_params]
    })
    
    return result_df, best_model

def train_and_evaluate_model(df_teste, model, colunas, target_column='Resposta', cutoff=0.5):

    X_test = df_teste[colunas]
    y_test = df_teste[target_column]

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    y_pred = (y_pred_proba >= cutoff).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, 
                         index=['Real 0', 'Real 1'], 
                         columns=['Predito 0', 'Predito 1'])

    print("\nMatriz de Confusão:")
    print(cm_df)
    print("\n")
    
    accuracy = accuracy_score(y_test, y_pred)
    precision_1 = precision_score(y_test, y_pred, pos_label=1)
    recall_1 = recall_score(y_test, y_pred, pos_label=1)
    f1_1 = f1_score(y_test, y_pred, pos_label=1)
    auc, auc_lower, auc_upper = auc_ci_bootstrap(y_test.values, y_pred_proba)
    brier, brier_lower, brier_upper = brier_ci_bootstrap(y_test.values, y_pred_proba)
    
    result_df = pd.DataFrame({
        'Modelo': model.__class__.__name__,
        'Colunas': [colunas],
        'Cutoff': cutoff,
        'Acuracia': [round(accuracy*100, 2)],
        '1 - F1 Score': [round(f1_1*100, 2)],
        '1 - Precisão': [round(precision_1*100, 2)],
        '1 - Recall': [round(recall_1*100, 2)],
        'AUC': [round(auc*100, 2)],
        'AUC IC95%': [f"[{round(auc_lower*100,2)} - {round(auc_upper*100,2)}]"],
        'Brier Score': [round(brier, 4)],
        'Brier IC95%': [f"[{round(brier_lower*100,2)} - {round(brier_upper*100,2)}]"],
    })
    
    return result_df

# def train_and_evaluate_model_cv(df, colunas, target_column='Resposta', cv_splits=4, random_state=42, cutoff=0.5, model_type='random_forest'):

#     X = df[colunas]
#     y = df[target_column]

#     model = model_type

#     cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

#     def calculate_metrics(model, X, y, cutoff):
#         y_pred_proba = model.predict_proba(X)[:, 1]
#         y_pred = (y_pred_proba >= cutoff).astype(int)
#         accuracy = accuracy_score(y, y_pred)
#         precision_1 = precision_score(y, y_pred, pos_label=1)
#         recall_1 = recall_score(y, y_pred, pos_label=1)
#         f1_1 = f1_score(y, y_pred, pos_label=1)
#         auc = roc_auc_score(y, y_pred_proba)
#         brier = brier_score_loss(y, y_pred_proba)
#         return accuracy, precision_1, recall_1, f1_1, auc, brier

#     accuracy_scores = []
#     precision_scores_1 = []
#     recall_scores_1 = []
#     f1_scores_1 = []
#     auc_scores = []
#     brier_scores = []

#     for train_index, test_index in cv.split(X, y):
#         X_train, X_test = X.iloc[train_index], X.iloc[test_index]
#         y_train, y_test = y.iloc[train_index], y.iloc[test_index]

#         model.fit(X_train, y_train)

#         accuracy, precision_1, recall_1, f1_1, auc, brier = calculate_metrics(model, X_test, y_test, cutoff)

#         accuracy_scores.append(accuracy)
#         precision_scores_1.append(precision_1)
#         recall_scores_1.append(recall_1)
#         f1_scores_1.append(f1_1)
#         auc_scores.append(auc)
#         brier_scores.append(brier)

#     result_df = pd.DataFrame({
#         'Modelo': model.__class__.__name__.capitalize(),
#         'Colunas': [colunas],
#         'Cutoff': cutoff,
#         'Acuracia': [round(np.mean(accuracy_scores)*100, 2)],
#         '1 - F1 Score': [round(np.mean(f1_scores_1)*100, 2)],
#         '1 - Precisão': [round(np.mean(precision_scores_1)*100, 2)],
#         '1 - Recall': [round(np.mean(recall_scores_1)*100, 2)],
#         'AUC': [round(np.mean(auc_scores)*100, 2)],
#         'Brier Score': [round(np.mean(brier_scores), 4)]
#     })

#     return result_df


def selecao_variaveis_logreg(base, colunas):
    X_all = base[colunas]
    target = base['hospital']

    X_train, X_test, y_train, y_test = train_test_split(X_all, target, stratify=target, random_state=42)

    model = LogisticRegression(random_state=0)
    model.fit(X_train, y_train)

    importances = np.abs(model.coef_[0])
    feature_names = [f"{X_all.columns[i]}" for i in range(X_all.shape[1])]

    feature_importances = pd.Series(importances, index=feature_names)
    feature_importances.sort_values(inplace=True, ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    feature_importances.plot.bar(ax=ax)
    ax.set_title("Importância das Características usando Coeficientes de Regressão Logística")
    ax.set_ylabel("Valores Absolutos dos Coeficientes")
    fig.tight_layout()

    plt.show()

    return feature_importances.index.tolist()


