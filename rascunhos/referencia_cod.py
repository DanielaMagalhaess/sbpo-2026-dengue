import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from IPython.display import display
from itertools import combinations, combinations_with_replacement as cr
from urllib3.util import parse_url
from urllib.parse import urlparse
from scipy import stats
import pandas as pd
import numpy as np

import nltk
from nltk.corpus import stopwords
from unidecode import unidecode

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import random
import itertools
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, auc
from sklearn.ensemble import RandomForestClassifier

#Função bar
def grafico_bar (df, eixox, eixoy, titulo, texto, limite = 100):

    fig = px.bar(df,
             y=eixoy,
             x=eixox,
             color= 'experiment_version',
             title=titulo,
             text=texto)
    fig.update_xaxes(categoryorder='category ascending')
    #fig.update_xaxes(tickangle=45, tickmode='array')
    fig.update_traces(textangle=0, textposition='inside')
    fig.update_layout(legend_title_text='Versão')
    fig.update_layout(xaxis_title="Produto", yaxis_title='%')
    fig.update_layout(yaxis=dict(range=[0, limite]))
    fig.show()



#Função tabela
def tabela (df, excluir = [], filtro = 'produto.notnull()'): 
        
        final = (
            df
            .dropna(subset = excluir)
            .query(filtro)
            .groupby(['produto', 'experiment_version'])
            .agg(Count=('experiment_version', 'count'))
            .reset_index()
            .assign(total=lambda df: df.groupby('produto')['Count'].transform('sum'))
            .assign(Porc=lambda df: ((df['Count'] / df['total']) * 100).round(2))
           )  

        return final  


#Função boxplot
def boxplot (df, eixoy, eixoy_titulo, titulo, limite):
      
    fig = px.box(df, 
                x='versao', 
                y=eixoy, 
                points=None,
                title=titulo
                )
    fig.update_xaxes(title_text='Produto-versão')
    fig.update_yaxes(title_text=eixoy_titulo)
    fig.update_layout(yaxis=dict(range=[0, limite]))

    fig.show()


sw = pd.Series(
    pd.Series(stopwords.words('portuguese') + ['porem', 'mas', 'porque', 'pq', 'para', 'pra'])
    .str.lower()
    .apply(unidecode)
    .loc[lambda s: ~s.isin(('nao', 'muito'))]
    .unique()
)


def get_sorted_exp_dims(data: pd.DataFrame) -> list:
    outra = 'De outra forma'
    tmp = (
        data
        .assign(e=data['experiencia.answer'].str.split('; '))
        .dropna(subset=['e', 'nps'])
        .explode('e')
        .query('e != @outra')
    )
    values = tmp['e'].unique().tolist()
    assert len(values) % 2 == 0, 'Número de dimensões inválido'
    counts = (
        tmp
        .query('nps >= 9')
        ['e'].value_counts()
    )

    pos = counts.nlargest(len(values) // 2).index.tolist()
    neg = counts.nsmallest(len(values) // 2).sort_values(ascending=False).index.tolist()

    return [*pos, *neg, outra]


def categorical_index(data: pd.DataFrame, categories: list = None, ordered: bool = True) -> pd.DataFrame:
    return (
        data
        .assign(idx=pd.Categorical(
            data.index,
            categories=categories,
            ordered=ordered))
        .set_index('idx')
    )

def normal_ic(
        vec: list,
        alpha: float = 0.05,
        fmt: str = '.2f') -> dict[str, str]:
    vec = list(filter(lambda x: not pd.isna(x), vec))
    q = stats.norm.ppf(1 - alpha / 2)
    m, s, n = np.mean(vec), np.std(vec), len(vec)
    margem = q * s / np.sqrt(n)
    m = m if fmt is None else f'{m:{fmt}}'
    margem = margem if fmt is None else f'{margem:{fmt}}'
    return {'média': m, 'M.O.E': margem}


def df_normal_ic(
        data: pd.DataFrame,
        metric: str,
        dim: str = None,
        alpha: float = 0.05,
        fmt: str = '.2f'):

    if isinstance(metric, list):
        tmp = (
            pd.concat(
                df_normal_ic(
                    data=data,
                    metric=_metric,
                    dim=dim,
                    fmt=fmt
                )
                .assign(dim=_metric)
                for _metric in metric
            )
            .set_index('dim', append=True)
            .unstack(0)
            .swaplevel(axis=1)
            .sort_index(kind='mergesort', axis=1, level=0, sort_remaining=False)
        )

        return (
            tmp
            .rename(columns=lambda c: str(c) + f' ({tmp[c].N.values[0]:,})', level=0)
            .pipe(categorical_index, categories=metric, ordered=True)
            .sort_index()
            .drop(columns='N', level=1)
            .rename_axis(None)
        )

    assert dim is None or (isinstance(dim, str) and dim in data or all(d in data for d in dim)), f'Não existe coluna {dim} em `data`'
    assert metric in data, f'Não existe coluna {metric} em `data`'
    assert pd.api.types.is_numeric_dtype(data[metric]), f'A coluna `{metric}` não é de tipo numérico'

    df = data.copy()
    if dim is None:
        dim = 'dim'
        df = df.assign(**{dim: metric})

    d = (
        df
        .assign(N=df[metric])
        .groupby(dim, observed=True)
        .agg({'N': 'count', metric: list})
        .assign(ic_data=lambda _df: _df[metric].apply(lambda x: normal_ic(vec=x, alpha=alpha, fmt=fmt)))
    )

    def _check_cat(column: str) -> bool:
        return isinstance(df[column].dtype, pd.CategoricalDtype)

    def _sort(dframe: pd.DataFrame) -> pd.DataFrame:
        if isinstance(dim, list):
            _any = False
            for _i, _dim in enumerate(dim):
                if _check_cat(_dim):
                    _any = True
                    dframe = dframe.sort_index(level=_i, sort_remaining=False)
            if not _any:
                dframe = dframe.sort_values(by=[*dim[:-1], 'N'], ascending=False)
        elif _check_cat(dim):
            dframe = dframe.sort_index()
        else:
            dframe = dframe.sort_values(by='N', ascending=False)
        return dframe


    d = (
        d
        .assign(**d.ic_data.apply(pd.Series))
        .drop(columns=[metric, 'ic_data'])
        .assign(N=d.N.astype('int32'))
        .pipe(_sort)
    )

    if not isinstance(dim, list):
        d = d.rename_axis(None)

    return d


def t_test(
        vec_a: list,
        vec_b: list,
        alpha: float = 0.05) -> tuple:

    vec_a = list(filter(lambda x: not pd.isna(x), vec_a))
    vec_b = list(filter(lambda x: not pd.isna(x), vec_b))

    ma, va, na = np.mean(vec_a), np.var(vec_a), len(vec_a)
    mb, vb, nb = np.mean(vec_b), np.var(vec_b), len(vec_b)

    mean_dif = (ma - mb)
    mean_std = np.sqrt(va / na + vb / nb)

    q = stats.norm.ppf(1 - alpha / 2)

    qi = mean_dif - q * mean_std
    qs = mean_dif + q * mean_std

    return qi, qs


def df_t_test(
        data: pd.DataFrame,
        dim: str,
        metric: str,
        alpha: float = 0.05,
        fmt: str = '.2f',
        return_df: bool = True,
        return_heatmap: bool = False):
    
    if isinstance(metric, list):
        _tbls = []
        for _metric in metric:
            tmp = df_t_test(
                    data=data,
                    dim=dim,
                    metric=_metric,
                    return_df=False,
                    return_heatmap=True,
                    fmt=fmt
                )
            tmp.columns.name = _metric
            _tbls.append(tmp)
        display(*_tbls)
        return

    assert dim in data, f'Não existe coluna `{dim}` em `data`'
    assert metric in data, f'Não existe coluna `{metric}` em `data`'
    assert pd.api.types.is_numeric_dtype(data[metric]), f'A coluna `{metric}` não é de um tipo numérico'
    assert not (return_df and return_heatmap)

    df = data.copy()

    df = (
        df
        .loc[df.groupby(dim, observed=True)[dim].transform('count') >= 30]
    )

    assert df[dim].dropna().nunique() >= 2, f'A coluna `{dim}` não possui 2 ou mais valores distintos'

    values = (
        df
        .assign(aux=df.groupby(dim, observed=True)[metric].transform('mean'))
        .sort_values(by='aux', ascending=False)
        .groupby(dim, observed=True)
        .agg({metric: list})
        .to_dict()
        [metric]
    )

    values = {k: v for k, v in values.items() if len(v) > 0}
    means = {k: np.nanmean(v) for k, v in values.items()}

    h0 = []
    h1 = []

    for pair in combinations(values.items(), 2):
        (k1, v1), (k2, v2) = pair
        q_inf, q_sup = t_test(v1, v2, alpha=alpha)
        result = {'pair': (k1, k2), 'interval': (q_inf, q_sup)}
        if q_inf <= 0 <= q_sup:
            h0.append(result)
        else:
            h1.append(result)

    if not return_df and not return_heatmap:
        return h0, h1

    elif return_df:
        return (
            pd.concat([
                pd.DataFrame(h1).assign(c='sim'),
                pd.DataFrame(h0).assign(c='não')
            ], ignore_index=True)
            .assign(
                a=lambda d: d.pair.apply(lambda x: f'{x[0]} x {x[1]}'),
                b=lambda d: d.interval.apply(lambda x: f'({x[0]:{fmt}}, {x[1]:{fmt}})')
            )
            .loc[:, ['a', 'b', 'c']]
            .rename(columns={'a': dim, 'b': 'intervalo diferença', 'c': 'há evidências de diferença?'})
            .set_index(dim)
        )

    else:
        vals = df[dim].sort_values().astype('string').unique()
        vals = [f'{v} ({means[v]:{fmt}})' for v in vals]
        d = pd.DataFrame('', index=vals, columns=vals)
        def _color(dt):
            dft = 'text-align: center; '
            c = pd.DataFrame(dft + 'background-color: #e0e0e0;', index=vals, columns=vals)
            for b, a  in combinations(vals, 2):
                c.loc[a, a] = c.loc[b, b] = c.loc[b, a] = dft + 'background-color: #595c5a;'
                _ab = set([' '.join(a.split()[:-1]), ' '.join(b.split()[:-1])])
                for k in h1:
                    if _ab == set(k['pair']):
                        qi, qs = k['interval']
                        d.loc[a, b] = f'({qi:{fmt}}, {qs:{fmt}})'
                        c.loc[a, b] = dft + 'background-color: #06aa48;'
                        break
            return c
        return (
            d.style
            .apply(_color, axis=None)
            .set_table_styles([
                {'selector': '', 'props': (border := [('border', '1px solid')])},
                {'selector': 'tbody td', 'props': border},
                {'selector': 'th', 'props': border}]
            )
        )


def df_t_test_by_dim(
        data: pd.DataFrame,
        dim: str,
        break_dim: str,
        metric: str,
        alpha: float = 0.05,
        fmt: str = '.2f',
        return_df: bool = False):

    assert data[break_dim].dropna().nunique() == 2

    h0 = []
    h1 = []
    for value in data[dim].dropna().unique():
        try:
            results = df_t_test(
            data.loc[data[dim] == value],
            metric=metric,
            dim=break_dim,
            alpha=alpha,
            fmt=fmt,
            return_df=False)
        except:
            continue

        _h0, _h1 = results
        if _h0:
            a, b = _h0[0]['interval']
            h0.append(f'{value}: ({a:{fmt}}, {b:{fmt}})')
        else:
            a, b = _h1[0]['interval']
            h1.append(f'{value}: ({a:{fmt}}, {b:{fmt}})')

    if return_df:
        sorter = lambda x: x
        if pd.api.types.is_categorical_dtype(data[dim]):
            sorter = lambda x: data[dim].cat.categories.get_indexer(x)
        return (
            pd.concat([
                pd.DataFrame(map(lambda x: x.split(': '), h0), columns=[dim, 'intervalo diferença']).assign(c='não'),
                pd.DataFrame(map(lambda x: x.split(': '), h1), columns=[dim, 'intervalo diferença']).assign(c='sim'),
            ], ignore_index=True)
            .rename(columns={'c': 'há evidências de diferença?'})
            .set_index(dim)
            .sort_index(key=sorter)
            .rename_axis(None)
        )

def metric_by(
        df1: pd.DataFrame,
        df0: pd.DataFrame,
        by: str,
        metric: str,
        dim: str,
        alpha: float = 0.05,
        fmt: str = '.2f'):

    atual = (
        df_normal_ic(
            df1,
            metric=metric,
            dim=dim,
            alpha=alpha,
            fmt=fmt
        )
        .pipe(lambda _df: _df.assign(**{'M.O.E': _df['M.O.E'].mask(_df['N'] < 30)}))
        .assign(**{by: df1[by].unique()[0]})
        .set_index(by, append=True)
        .stack().unstack([1, 2])
    )
    ant = (
        df_normal_ic(
            df0,
            metric=metric,
            dim=dim,
            alpha=alpha,
            fmt=fmt
        )
        .pipe(lambda _df: _df.assign(**{'M.O.E': _df['M.O.E'].mask(_df['N'] < 30)}))
        .assign(**{by: df0[by].unique()[0]})
        .set_index(by, append=True)
        .stack().unstack([1, 2])
    )

    d = pd.concat([atual, ant], axis=1)

    if isinstance(df1[dim].dtype, pd.CategoricalDtype):
        d = d.sort_index(key=lambda x: df1[dim].cat.categories.get_indexer(x))
    else:
        d = d.sort_values(by=d.columns[0], ascending=False)

    return (
        d
        .astype('object')
        .fillna('---')
    )

def metric_qoq(
        df0: pd.DataFrame,
        df1: pd.DataFrame,
        df2: pd.DataFrame,
        df3: pd.DataFrame,
        by: str,
        metric: str,
        dim: str,
        alpha: float = 0.05,
        fmt: str = '.2f'):

    atual = (
        df_normal_ic(
            df0,
            metric=metric,
            dim=dim,
            alpha=alpha,
            fmt=fmt
        )
        .pipe(lambda _df: _df.assign(**{'M.O.E': _df['M.O.E'].mask(_df['N'] < 30)}))
        .assign(**{by: df0[by].unique()[0]})
        .set_index(by, append=True)
        .stack().unstack([1, 2])
    )
    ant1 = (
        df_normal_ic(
            df1,
            metric=metric,
            dim=dim,
            alpha=alpha,
            fmt=fmt
        )
        .pipe(lambda _df: _df.assign(**{'M.O.E': _df['M.O.E'].mask(_df['N'] < 30)}))
        .assign(**{by: df1[by].unique()[0]})
        .set_index(by, append=True)
        .stack().unstack([1, 2])
    )
    ant2 = (
        df_normal_ic(
            df2,
            metric=metric,
            dim=dim,
            alpha=alpha,
            fmt=fmt
        )
        .pipe(lambda _df: _df.assign(**{'M.O.E': _df['M.O.E'].mask(_df['N'] < 30)}))
        .assign(**{by: df2[by].unique()[0]})
        .set_index(by, append=True)
        .stack().unstack([1, 2])
    )
    ant3 = (
        df_normal_ic(
            df3,
            metric=metric,
            dim=dim,
            alpha=alpha,
            fmt=fmt
        )
        .pipe(lambda _df: _df.assign(**{'M.O.E': _df['M.O.E'].mask(_df['N'] < 30)}))
        .assign(**{by: df3[by].unique()[0]})
        .set_index(by, append=True)
        .stack().unstack([1, 2])
    )

    d = pd.concat([atual, ant1, ant2, ant3], axis=1)

    if pd.api.types.is_categorical_dtype(df0[dim]):
        d = d.sort_index(key=lambda x: df0[dim].cat.categories.get_indexer(x))
    else:
        d = d.sort_values(by=d.columns[0], ascending=False)

    return (
        d
        .astype('object')
        .fillna('---')
    )

def df_t_test_qoq(
    data: pd.DataFrame,
    dim: str,
    break_dim: str,
    metric: str,
    alpha: float = 0.05,
    fmt: str = '.2f',
    return_df: bool = False):
    
    atual = df_t_test_by_dim(
        data
        .loc[(data['report_flag'] == 'Q2 2023') | (data['report_flag'] == 'Q1 2023')],
        dim=dim,
        break_dim=break_dim,
        metric=metric,
        return_df=True,
        fmt='.2%'
    )
    ant1 = df_t_test_by_dim(
        data
        .loc[(data['report_flag'] == 'Q1 2023') | (data['report_flag'] == 'Q4 2022')],
        dim=dim,
        break_dim=break_dim,
        metric=metric,
        return_df=True,
        fmt='.2%'
    )
    ant2 = df_t_test_by_dim(
        data
        .loc[(data['report_flag'] == 'Q4 2022') | (data['report_flag'] == 'Q3 2022')],
        dim=dim,
        break_dim=break_dim,
        metric=metric,
        return_df=True,
        fmt='.2%'
    )
    
    column_index = pd.MultiIndex.from_product([['Q2 x Q1', 'Q1 x Q4', 'Q4 x Q3'], atual.columns])
    result = pd.concat([atual, ant1, ant2], axis=1)
    result.columns = column_index
    
    return result

def _gen_pars(iterable, circular: bool = False):
    it1 = iter(iterable)
    it2 = iter(iterable)
    _ = next(it2)
    for a, b in zip(it1, it2):
        yield a, b
    if circular:
        yield b, _


def sequential_t_test(
        data: pd.DataFrame,
        col: str,
        metric: str,
        circular: bool = False,
        fmt: str = '.2f'):

    tests = []
    cat = (
        data[col]
        .value_counts()
        .loc[lambda x: x > 0]
        .index.sort_values()
        .tolist()
    )

    for pair in _gen_pars(cat, circular=circular):
        r = df_t_test(
            data.loc[data[col].isin(pair)],
            col,
            metric,
            return_df=False,
            return_heatmap=False
        )

        r = (r[0] if r[0] else r[1])[0]

        a, b = r['pair']
        qi, qs = r['interval']

        if a != pair[1]:
            a, b = b, a
            qi, qs = (-1) * qs, (-1) * qi

        tests.append({'pair': (a, b), 'metric': metric, 'interval': [qi, qs]})
    
    if pd.api.types.is_categorical_dtype(data[col]):
        sorter = lambda x: data[col].cat.categories.get_indexer(x.str.split(' x ', expand=True)[0])
    else:
        sorter = lambda x: x

    return (
        pd.DataFrame(tests)
        .assign(
            pair=lambda _df: _df.pair.apply(lambda p: f'{p[0]} x {p[1]}'),
            result=lambda _df: _df.interval.apply(lambda i: 'não' if i[0] <= 0 <= i[1] else 'sim'),
            interval=lambda _df: _df.interval.apply(lambda i: f'({i[0]:{fmt}}, {i[1]:{fmt}})')
        )
        .set_index(['pair', 'metric'])
        .rename(columns={'interval': 'intervalo diferença', 'result': 'há evidências de diferença?'})
        .sort_values(by='pair', key=sorter)
    )


def categorical_ic(
        data: pd.DataFrame,
        dim: str = None,
        alpha: float = 0.05,
        fmt: str = '.2%'
    ):

    q = stats.norm.ppf(1 - alpha / 2)

    tmp = (
        data
        [dim].value_counts()
        .rename('n')
        .reset_index()
        .assign(share=lambda d: d['n'] / d['n'].sum())
        .rename(columns={'index': dim})
        .assign(margem=lambda d: q * np.sqrt((p := d.share) * (1 - p) / d['n'].sum()))
        .assign(
            share=lambda d: d.share.apply(lambda x: f'{x:{fmt}}'),
            margem=lambda d: d.margem.apply(lambda x: f'{x:{fmt}}')
        )
        .set_index(dim)
    )

    if pd.api.types.is_categorical_dtype(data[dim]):
        tmp = tmp.sort_index(key=lambda x: data[dim].cat.categories.get_indexer(x))

    return pd.concat(
        [
            tmp,
            pd.DataFrame(
                data={'n': tmp.n.sum(), 'share': '100%', 'margem': '---'},
                index=['Total']
            )
        ]
        
    ).rename(columns={'n': 'N', 'share': 'Share', 'margem': 'M.O.E'})


def get_url_path(url):
    p = parse_url(url).path
    if p == '/':
        return 'Homepage'
    else:
        if p and p.endswith('/'):
            p = p[:-1]
        return p or url


def clean_empty_categories(data: pd.DataFrame) -> pd.DataFrame:
    return data.assign(**{
        col: (
            data[col]
            .cat.remove_categories(
                data[col]
                .value_counts()
                .loc[lambda s: s == 0]
                .index.tolist()
            )
        )
        for col in data.select_dtypes('category')
    })


def create_table(data, question, dim, style: bool = True):
    tmp = (
        data
        .value_counts([question, dim])
        .rename('N')
        .to_frame()
        .assign(**{
            '%': lambda _df: _df['N'] / _df.groupby(dim, observed=True)['N'].transform('sum')
        })
        .unstack(dim)
        .swaplevel(axis='columns')
        .sort_index(kind='mergesort', axis='columns', ascending=[True, False])
        .fillna(0)
    )

    tmp = (
        tmp
        .sort_values(by=tmp.columns[0], ascending=False)
        .rename_axis(None)
    )

    if style:
        return (
            tmp
            .style.format({
                i: '{:.2%}' if i[1] == '%'
                else '{:.0f}'
                for i in tmp.columns})
            )
    else:
        return tmp


def process_text(text: pd.Series, stopwords: list = None) -> pd.Series:
    if not isinstance(text, pd.Series):
        text = pd.Series(text)
    def _join(words):
        try:
            return ' '.join(words)
        except:
            return pd.NA
    if stopwords is None:
        stopwords = []
    return (
        text
        .mask(pd.isna, '')
        .astype('string')
        .str.lower()
        .apply(unidecode)
        .str.replace(r'((https?|www)\S+)', 'LINK', regex=True)
        .str.replace(r'[\.\w-]+\@([\w-]+\.)+[\w-]{2,4}', 'EMAIL', regex=True)
        .str.replace(r'[^a-zA-Z0-9]', ' ', regex=True)
        .str.split()
        .explode()
        .loc[lambda s: ~s.isin(stopwords)]
        .groupby(level=0).agg(_join)
        .str.strip()
        .mask(lambda s: (pd.isna(s)) | (s.str.len() == 0))
    )


def get_top_ngrams(
        data: pd.DataFrame,
        column: pd.Series,
        groupby: str = None,
        n: int = 1,
        top: int = None,
        stopwords: pd.Series = None
        ) -> pd.DataFrame:

    def _get_ngram(text: str):
        if pd.isna(text):
            return pd.NA
        tokens = nltk.word_tokenize(text, language='portuguese')
        return [' '.join(ng) for ng in nltk.ngrams(tokens, n)]

    groupby = groupby or 'Geral'
    stopwords = pd.Series(stopwords) if stopwords else pd.Series()

    if isinstance(groupby, str):
        groupby = [groupby]
    cols = [*groupby, column]
    
    dt = data.assign(Geral='Geral').dropna(subset=cols)
    counts = dt.groupby(groupby).response_id.nunique().rename('n')

    dt = (
        dt
        .assign(**{column: (
            process_text(dt[column], stopwords=pd.concat([sw, stopwords]).unique())
            .apply(_get_ngram)
        )})
        .explode(column, ignore_index=True)
        .dropna(subset=column)
        .value_counts(cols)
        .rename('N')
        .to_frame()
        .sort_values(by=[*groupby, 'N'], ascending=False)
    )

    if isinstance(top, int) and top > 0:
        dt = (
            dt
            .groupby(groupby)
            .N.nlargest(top)
            .droplevel(level=list(range(1, 1 + len(groupby))))
            .to_frame()
            .sort_index(level=groupby, ascending=True, sort_remaining=False)
        )

    dt.index = pd.MultiIndex.from_frame(
        dt.index.to_frame().reset_index(drop=True)
        .merge(counts, how='left', on=groupby)
        .assign(**{groupby[-1]: lambda d: d[groupby[-1]].astype('string') + ' (' + d.n.apply(lambda x: f'{x:,}') + ')'})
        .drop(columns='n')
    )

    return dt.rename_axis(index={column: 'Termo'})


def topics_by_dim(
        data: pd.DataFrame,
        dim: str,
        label_columns: list[str],
        split_dim: bool = False,
        top: int = None,
        style: bool = False
        ):

    dt = data.dropna(subset=[dim, 'comment.labels']).reset_index(drop=True).copy()
    if split_dim:
        dt = dt.assign(**{dim: dt[dim].str.split('; ')}).explode(dim, ignore_index=True)

    counts = dt[dim].value_counts().rename('n')
    counts.index.name = dim

    def _get_top_n(dframe):
        if not top:
            return dframe
        return dframe.groupby(level=0).head(top)
    
    dt = (
        dt
        .groupby(dim)
        [label_columns].agg([('N', lambda x: x.sum().astype('int32')), ('%', 'mean')])
        .stack(0)
        .get(['N', '%'])
        .loc[lambda s: s['N'] > 0]
        .sort_values(by=[dim, 'N'], ascending=False)
        .pipe(_get_top_n)
    )

    if not isinstance(data[dim].dtype, pd.CategoricalDtype):
        dt = dt.sort_index(
            level=0,
            sort_remaining=False,
            key=lambda i: counts.index.get_indexer_for(i.get_level_values(0))
        )

    dt.index = pd.MultiIndex.from_frame(
        dt.index.to_frame().reset_index(drop=True)
        .merge(counts, how='left', on=dim)
        .assign(**{str(dim): lambda d: d[dim].astype('string') + ' (' + d.n.apply(lambda x: f'{x:,}') + ')'})
        .drop(columns='n'),
        names=[dim, 'Assunto']
    )

    if style:
        dt = dt.style.format({'N': '{:,}', '%': '{:.2%}'})

    return dt


def int_map(
        data: pd.DataFrame,
        column: list[str],
        proportion: bool = True,
        order: list = None,
        summarise_columns: bool = False):
    
    lista = [
    value
    for value in (
        data[column]
        .dropna()  
        .str.split(',')
        .explode()
        .unique()
        .tolist()
    )
    if pd.notna(value) and value != 'nan'
        ]

    for col in lista:
        data[col] = data[column].apply(lambda x: 1 if x and col in x.split(',') else 0)
    
    dummies = data[lista]

    if order:
        dummies = dummies.loc[:, order]
    m = np.empty((n := dummies.shape[1], n))
    for (i, a), (j, b) in cr(enumerate(dummies), 2):
        m[i][j] = m[j][i] = len(dummies.query(f"`{a}` == 1 and `{b}` == 1"))
    m = m if not proportion else (m / m.max(axis=1)).T
    tmp = pd.DataFrame(m, index=(labels := dummies.columns), columns=labels, dtype='int32' if not proportion else 'float64')
    if summarise_columns:
        tmp.index = [f'{i}. {idx}' for i, idx in enumerate(tmp.index, 1)]
        tmp.columns = list(map(str, range(1, 1 + len(tmp))))
    return tmp


def share(data: pd.DataFrame, axis=1):
    return data.div(data.sum(axis=axis), axis=1-axis)

#############################################################

def diferenca(df, coluna, fmt):

    dim = 'versao'
    metric = coluna
    fmt = fmt

    produtos = ['CARTOLA', 'GLOBOPLAY', 'G1', 'GE', 'GSHOW', 'HOME']

    for elemento in produtos: 

        df_prod = df[df['produto'] == elemento]

        display(df_t_test(
                data=df_prod,
                dim=dim,
                metric=metric,
                return_df=False,
                return_heatmap=True,
                fmt=fmt
            ))
        

def plot_temporal_analysis(df, title, x_label, value_col, period='W', y_limit=10):

    df['date_ans'] = pd.to_datetime(df['date_ans'])
    df[value_col] = df[value_col].astype(float)

    df_first = (
        df
        .query('experiment_version == "nps-first"')
        .groupby(df['date_ans'].dt.to_period(period))
        .agg({value_col: 'mean'})
        .reset_index()
    )

    df_last = (
        df
        .query('experiment_version == "nps-last"')
        .groupby(df['date_ans'].dt.to_period(period))
        .agg({value_col: 'mean'})
        .reset_index()
    )

    df_first['date_ans'] = df_first['date_ans'].astype(str)
    df_last['date_ans'] = df_last['date_ans'].astype(str)

    plt.figure(figsize=(12, 6))

    plt.plot(df_first['date_ans'], df_first[value_col], marker='o', label='nps-first')

    plt.plot(df_last['date_ans'], df_last[value_col], marker='o', label='nps-last')

    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(f'Média de {value_col}')
    plt.ylim(0, y_limit)
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def logistic_regression_model_cv(df, colunas, target_column='Resposta', cv_splits=4, random_state=42, scaled=True, cutoff=0.5):

    X = df[colunas]
    y = df[target_column]

    if scaled:
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X))
        
    else:
        X_scaled = X

    model = LogisticRegression(random_state=random_state)

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    def calculate_metrics(model, X, y, cutoff):
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba >= cutoff).astype(int)

        accuracy = accuracy_score(y, y_pred)
        precision_0 = precision_score(y, y_pred, pos_label=0)
        precision_1 = precision_score(y, y_pred, pos_label=1)
        recall_0 = recall_score(y, y_pred, pos_label=0)
        recall_1 = recall_score(y, y_pred, pos_label=1)
        f1_0 = f1_score(y, y_pred, pos_label=0)
        f1_1 = f1_score(y, y_pred, pos_label=1)
        auc = roc_auc_score(y, y_pred_proba)
        return accuracy, precision_0, precision_1, recall_0, recall_1, f1_0, f1_1, auc

    accuracy_scores = []
    precision_scores_0 = []
    precision_scores_1 = []
    recall_scores_0 = []
    recall_scores_1 = []
    f1_scores_0 = []
    f1_scores_1 = []
    auc_scores = []

    for train_index, test_index in cv.split(X_scaled, y):
        X_train, X_test = X_scaled.iloc[train_index], X_scaled.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        model.fit(X_train, y_train)

        accuracy, precision_0, precision_1, recall_0, recall_1, f1_0, f1_1, auc = calculate_metrics(model, X_test, y_test, cutoff)

        accuracy_scores.append(accuracy)
        precision_scores_0.append(precision_0)
        precision_scores_1.append(precision_1)
        recall_scores_0.append(recall_0)
        recall_scores_1.append(recall_1)
        f1_scores_0.append(f1_0)
        f1_scores_1.append(f1_1)
        auc_scores.append(auc)

    result_df = pd.DataFrame({
        'Colunas': [colunas],
        'Acuracia': [round(np.mean(accuracy_scores)*100, 2)],
        'Ruim - F1 Score': [round(np.mean(f1_scores_0)*100, 2)],
        'Bom - F1 Score': [round(np.mean(f1_scores_1)*100, 2)],
        'Ruim - Precisão': [round(np.mean(precision_scores_0)*100, 2)],
        'Bom - Precisão': [round(np.mean(precision_scores_1)*100, 2)],
        'Ruim - Recall': [round(np.mean(recall_scores_0)*100, 2)],
        'Bom - Recall': [round(np.mean(recall_scores_1)*100, 2)],
        'AUC': [round(np.mean(auc_scores)*100, 2)],
        'Splits': cv_splits,
        'Scaled': scaled,
        'Cutoff': cutoff
    })

    return result_df


def selecao_variaveis_logreg(base, colunas):
    X_all = base[colunas]
    target = base['Resposta']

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


def train_and_evaluate_model(df, colunas, target_column='Resposta', test_size=0.3, random_state=42, scaled=True, cutoff=0.5, model_type='random_forest'):

    X = df[colunas]
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    if scaled: 
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train
        X_test_scaled = X_test

    if model_type == 'random_forest':
        model = RandomForestClassifier(random_state=random_state)
    elif model_type == 'decision_tree':
        model = DecisionTreeClassifier(random_state=random_state, max_depth= 6)
    elif model_type == 'logistic_regression':
        model = LogisticRegression(random_state=random_state)
    else:
        raise ValueError("As opções de modelo são 'random_forest', 'decision_tree', or 'logistic_regression'")

    model.fit(X_train_scaled, y_train)

    # Probabilidades previstas
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    # Aplicar o cutoff
    y_pred = (y_pred_proba >= cutoff).astype(int)

    accuracy = round(accuracy_score(y_test, y_pred) * 100, 2)
    f1_score_0 = round(f1_score(y_test, y_pred, pos_label=0) * 100, 2)
    f1_score_1 = round(f1_score(y_test, y_pred, pos_label=1) * 100, 2)
    precision_0 = round(precision_score(y_test, y_pred, pos_label=0) * 100, 2)
    precision_1 = round(precision_score(y_test, y_pred, pos_label=1) * 100, 2)
    recall_0 = round(recall_score(y_test, y_pred, pos_label=0) * 100, 2)
    recall_1 = round(recall_score(y_test, y_pred, pos_label=1) * 100, 2)
    auc = round(roc_auc_score(y_test, y_pred_proba) * 100, 2)

    conf_matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    predito_0, predito_1, real_0, real_1 = conf_matrix.ravel()

    result_df = pd.DataFrame({
        'Colunas': [colunas],
        'Acuracia': [accuracy],
        'Ruim - F1 Score': [f1_score_0],
        'Bom - F1 Score': [f1_score_1],
        'Ruim - Precisão': [precision_0],
        'Bom - Precisão': [precision_1],
        'Ruim - Recall': [recall_0],
        'Bom - Recall': [recall_1],
        'AUC': [auc],
        'Splits': 0,
        'Scaled': scaled,
        'Cutoff': cutoff,
        'Modelo': model_type.capitalize()
    })

    return result_df


def train_and_evaluate_model_base_especifica(df, colunas, target_column='Resposta', random_state=42, scaled=True, cutoff=0.5, model_type='random_forest', test_df=None):

    X = df[colunas]
    y = df[target_column]

    # Treinando o modelo com o conjunto de dados inteiro
    if scaled: 
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X

    if model_type == 'random_forest':
        model = RandomForestClassifier(random_state=random_state)
    elif model_type == 'decision_tree':
        model = DecisionTreeClassifier(random_state=random_state, max_depth= 6)
    elif model_type == 'logistic_regression':
        model = LogisticRegression(random_state=random_state)
    else:
        raise ValueError("As opções de modelo são 'random_forest', 'decision_tree', or 'logistic_regression'")

    model.fit(X_scaled, y)

    if test_df is not None:
        X_test = test_df[colunas]
        y_test = test_df[target_column]

        if scaled:
            X_test_scaled = scaler.transform(X_test)
        else:
            X_test_scaled = X_test

        # Probabilidades previstas
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

        # Aplicar o cutoff
        y_pred = (y_pred_proba >= cutoff).astype(int)

        accuracy = round(accuracy_score(y_test, y_pred) * 100, 2)
        f1_score_0 = round(f1_score(y_test, y_pred, pos_label=0) * 100, 2)
        f1_score_1 = round(f1_score(y_test, y_pred, pos_label=1) * 100, 2)
        precision_0 = round(precision_score(y_test, y_pred, pos_label=0) * 100, 2)
        precision_1 = round(precision_score(y_test, y_pred, pos_label=1) * 100, 2)
        recall_0 = round(recall_score(y_test, y_pred, pos_label=0) * 100, 2)
        recall_1 = round(recall_score(y_test, y_pred, pos_label=1) * 100, 2)
        auc = round(roc_auc_score(y_test, y_pred_proba) * 100, 2)

        conf_matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
        predito_0, predito_1, real_0, real_1 = conf_matrix.ravel()

        result_df = pd.DataFrame({
            'Colunas': [colunas],
            'Acuracia': [accuracy],
            'Ruim - F1 Score': [f1_score_0],
            'Bom - F1 Score': [f1_score_1],
            'Ruim - Precisão': [precision_0],
            'Bom - Precisão': [precision_1],
            'Ruim - Recall': [recall_0],
            'Bom - Recall': [recall_1],
            'AUC': [auc],
            'Splits': 0,
            'Scaled': scaled,
            'Cutoff': cutoff,
            'Modelo': model_type.capitalize()
        })

        return result_df
    else:
        raise ValueError("É necessário fornecer um conjunto de teste (test_df) para avaliação do modelo.")




def train_and_evaluate_model_cv(df, colunas, target_column='Resposta', cv_splits=4, random_state=42, scaled=True, cutoff=0.5, model_type='random_forest'):

    X = df[colunas]
    y = df[target_column]

    if scaled:
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X))
        
    else:
        X_scaled = X

    if model_type == 'random_forest':
        model = RandomForestClassifier(random_state=random_state)
    elif model_type == 'decision_tree':
        model = DecisionTreeClassifier(random_state=random_state, max_depth= 6)
    elif model_type == 'logistic_regression':
        model = LogisticRegression(random_state=random_state)
    else:
        raise ValueError("As opções de modelo são 'random_forest', 'decision_tree', or 'logistic_regression'")

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    def calculate_metrics(model, X, y, cutoff):
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba >= cutoff).astype(int)

        accuracy = accuracy_score(y, y_pred)
        precision_0 = precision_score(y, y_pred, pos_label=0)
        precision_1 = precision_score(y, y_pred, pos_label=1)
        recall_0 = recall_score(y, y_pred, pos_label=0)
        recall_1 = recall_score(y, y_pred, pos_label=1)
        f1_0 = f1_score(y, y_pred, pos_label=0)
        f1_1 = f1_score(y, y_pred, pos_label=1)
        auc = roc_auc_score(y, y_pred_proba)
        return accuracy, precision_0, precision_1, recall_0, recall_1, f1_0, f1_1, auc

    accuracy_scores = []
    precision_scores_0 = []
    precision_scores_1 = []
    recall_scores_0 = []
    recall_scores_1 = []
    f1_scores_0 = []
    f1_scores_1 = []
    auc_scores = []

    for train_index, test_index in cv.split(X_scaled, y):
        X_train, X_test = X_scaled.iloc[train_index], X_scaled.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        model.fit(X_train, y_train)

        accuracy, precision_0, precision_1, recall_0, recall_1, f1_0, f1_1, auc = calculate_metrics(model, X_test, y_test, cutoff)

        accuracy_scores.append(accuracy)
        precision_scores_0.append(precision_0)
        precision_scores_1.append(precision_1)
        recall_scores_0.append(recall_0)
        recall_scores_1.append(recall_1)
        f1_scores_0.append(f1_0)
        f1_scores_1.append(f1_1)
        auc_scores.append(auc)

    result_df = pd.DataFrame({
        'Colunas': [colunas],
        'Acuracia': [round(np.mean(accuracy_scores)*100, 2)],
        'Ruim - F1 Score': [round(np.mean(f1_scores_0)*100, 2)],
        'Bom - F1 Score': [round(np.mean(f1_scores_1)*100, 2)],
        'Ruim - Precisão': [round(np.mean(precision_scores_0)*100, 2)],
        'Bom - Precisão': [round(np.mean(precision_scores_1)*100, 2)],
        'Ruim - Recall': [round(np.mean(recall_scores_0)*100, 2)],
        'Bom - Recall': [round(np.mean(recall_scores_1)*100, 2)],
        'AUC': [round(np.mean(auc_scores)*100, 2)],
        'Splits': cv_splits,
        'Scaled': scaled,
        'Cutoff': cutoff,
        'Modelo': model_type.capitalize()
    })

    return result_df



def encontrar_cutoff(modelo, X, y, test_size=0.3, random_state=42, max_depth=None, dual=False):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    if modelo == LinearSVC:
        model = modelo(random_state=random_state, dual=dual)
    elif modelo == DecisionTreeClassifier:
        model = modelo(random_state=random_state, max_depth=max_depth)
    else:
        model = modelo(random_state=random_state)
    
    model.fit(X_train, y_train)

    y_pred_proba = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

    roc_auc = auc(fpr, tpr)

    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]

    return round(optimal_threshold, 2)


def encontrar_cutoff_base_especifica(modelo, X, y, X_test, y_test, random_state=42, max_depth=None, dual=False):
    X_train = X
    y_train = y

    X_test = X_test
    y_test = y_test

    if modelo == DecisionTreeClassifier:
        model = modelo(random_state=random_state, max_depth=max_depth)
    elif modelo == RandomForestClassifier:
        model = modelo(random_state=random_state)
    else:
        model = modelo(random_state=random_state)
    
    model.fit(X_train, y_train)

    if isinstance(model, (LinearSVC)):
        y_pred_proba = model.decision_function(X_test)
    elif isinstance(model, (RandomForestClassifier, DecisionTreeClassifier, LogisticRegression)):
        y_pred_proba = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

    roc_auc = auc(fpr, tpr)

    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]

    return round(optimal_threshold, 2)