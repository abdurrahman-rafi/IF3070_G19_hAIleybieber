import numpy as np
from sklearn.linear_model import LogisticRegression


def make_sklearn_logreg(n_samples, penalty=None, alpha=0.0, l1_ratio=0.5, max_iter=1000,
                        tol=1e-6, fit_intercept=True, random_state=42):
    if penalty is None or alpha == 0:
        C, ratio = np.inf, 0.0
    else:
        C = 1.0 / (alpha * n_samples)
        ratio = {'l1': 1.0, 'l2': 0.0, 'elasticnet': l1_ratio}[penalty]

    return LogisticRegression(C=C, l1_ratio=ratio, solver='saga', max_iter=max_iter, tol=tol,
                              fit_intercept=fit_intercept, random_state=random_state)

#Bedanya sama versi scratch:
#Rumus logreg-nya nggak ditulis sendiri, langsung pake class LogisticRegression dari sklearn
#Kekuatan penalty pake C, bukan alpha. Arahnya kebalik: C makin kecil = penalty makin keras. Konversinya C = 1 / (alpha * n_samples), soalnya loss scratch pake rata-rata, sklearn pake total
#Tanpa penalty: scratch pake alpha = 0, sklearn pake C = tak hingga (np.inf)
#Jenis penalty dipilih lewat l1_ratio aja (0 = L2, 1 = L1, di antaranya = Elastic Net), soalnya parameter penalty udah deprecated di sklearn >= 1.8
#Optimasinya pake solver SAGA (varian SGD dari sklearn), bukan gradient descent buatan sendiri. SAGA dipilih karena satu-satunya solver yang bisa L1, L2, dan Elastic Net
#Fungsi ini cuma bikin modelnya (belum di-fit), fit-nya nanti di notebook. Yang sama: max_iter, tol, fit_intercept, random_state