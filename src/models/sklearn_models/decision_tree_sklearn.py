"""
DTL versi sklearn buat pembanding.
Dari spek: ID3 -> entropy, C4.5 -> entropy + ccp_alpha, CART -> gini. Kita pake CART jadi defaultnya 'cart'.
"""
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.preprocessing.pipeline import SEED


def dtl_sklearn(variant='cart', ccp_alpha=0.0, task='classification', **kw):
    if task == 'regression':
        return DecisionTreeRegressor(ccp_alpha=ccp_alpha, random_state=SEED, **kw)
    criterion = {'id3': 'entropy', 'c45': 'entropy', 'cart': 'gini'}[variant]
    return DecisionTreeClassifier(criterion=criterion, ccp_alpha=ccp_alpha, random_state=SEED, **kw)
