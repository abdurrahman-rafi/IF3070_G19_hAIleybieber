#Problem utamanya tu kan nebak situs Phishing (1) atau bukan (0), based on si fiturnya
#Kalau logistik regression tu kan ngitung bobot per fiturnya, ditambahin, terus janlup si biasnya also
#z = w1*x1 + w2*x2 + ... + wn*xn + b (w nya bobot, b nya bias, x nya fiturnya)
#bistu z diubah jadi probabilitas pake sigmoid biar hasilnya jadi nilai antara 0-1
#Kenapa harus diubah padahal kan udah ada hasilnya tersendiri dari z?
#Karena hasil z tu bisa jadi dari +infinit until -infinit, meanwhile probabilitas harus antara 0-1. Makanya diubah pake sigmoid biar hasilnya probabilitas
#sigmoid(z) = 1 / (1 + e^-z)
# Imagine znya kecil, misal -10, maka e^-z = e^10 = 22026.46579, 1 + e^-z = 22027.46579, 1 / (1 + e^-z) = 0.00004539992, which is KUECIL BUANGET probabilitasnya
#Sekarang kalau znya 0, maka e^-z = e^0 = 1, 1 + e^-z = 2, 1 / (1 + e^-z) = 0.5 (probabilitasnya netral di tengah gitu)
#Kalau znya besar, misal 10, maka e^-z = e^-10 = 0.00004539992, 1 + e^-z = 1.00004539992, 1 / (1 + e^-z) = 0.99995460008, which is mendekati 1 probabilitasnya
#Logistik regression -> regresi linear yg dikasi fungsi sigmoid biar hasilnya jadi probability gitu
# I think kaggle ini maunya submit probabilitynya, and not si 1/0nya gitu
# Referensi:
# [15] M. L. Khodra, "Logistic Regression: What & Why," 2021.
# [16] M. L. Khodra, "Logistic Regression: Stochastic Gradient Ascent," 2021.
# [26] GeeksforGeeks, "Logistic Regression in Machine Learning."

import numpy as np


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))
#This one kenapa dibatasin nilainya dari -500 ampe 500? karna kalau znya kebesaran kadang suka terlalu besar buat laptop me jadi dibatesin aja wong -500 sama +500 juga tetep sama-sama mendekati 0 dan 1 kek misal -1000 ato +1000

class LogisticRegression: #as per saran dari spek tubes we bikin kelas, and as usual pake __init__
    def __init__(self, learning_rate=0.1, max_iter=1000, tol=1e-6, fit_intercept=True): #nilai default yess
        self.learning_rate = learning_rate #berapa besar perubahan bobotnya ntar
        self.max_iter = max_iter #max epoch bobotnya diupdate
        self.tol = tol #tolerance, kalau perubahannya udah kecil banget, stop ajaa trainingnya
        self.fit_intercept = fit_intercept #pake bias b atau ngga, kenapa harus ada? sebenernya ada kasus dia ga butuh which is kalau kolomnya dah ada angka 1 semua tp kek sklearn juga pake so kita pake juga for comparison purposes yess

    def fit(self, X, y):
        X = self._check_X(X) #nyeragamin data/fitur jadi array numpy 2D
        y = np.asarray(y, dtype=np.float64).ravel() #nyeragamin label jadi array numpy 1D
        if not np.isin(y, (0, 1)).all(): #Error handling label ajaa
            raise ValueError('Label harus biner 0 dan 1.')

        self.coef_ = np.zeros(X.shape[1]) #inisialisasi bobotnya jadi 0 semua, jumlahnya sebanyak jumlah fiturnya
        self.intercept_ = 0.0 #inisialisasi biasnya jadi 0 jugaa
        self.loss_history_ = [] #catetan loss tiap epoch
        prev_loss = np.inf #loss sebelumnya diinisialisasi jadi infinity biar bisa dibandingin sama loss epoch pertama yeshh

        for epoch in range(self.max_iter): #yak ulang epoch sampe max iter same stuff
            grad_w, grad_b = self._gradient(X, y)
            self.coef_ -= self.learning_rate * grad_w #bobot baru = bobot lama - learning rate * gradien bobotnya (gradien itu arah perubahan bobotnya, kalau gradiennya positif berarti bobotnya harus dikurangin, kalau gradiennya negatif berarti bobotnya harus ditambahin) soale gradiennya ke arah loss naik meanwhile mau turun jadi dikurang
            if self.fit_intercept:
                self.intercept_ -= self.learning_rate * grad_b #update bias sama kek bobot sih

            loss = self._loss(X, y)
            self.loss_history_.append(loss) #abis update itung loss baru and dicatet, ntar loss_history_ bisa diplot jadi grafik loss per epoch for laporann yes, grafiknya harus TURUN
            if abs(prev_loss - loss) < self.tol:  #kalau loss skrg ampir sama kaya loss epoch sebelumnya yaa lanjut juga gaada faedahnya jd keluar ajah, prev_loss sengaja infinit awalnya biar di epoch pertama dia pasti ga break
                break
            prev_loss = loss #simpen loss sekarang buat dibandingin di next epoch

        self.n_iter_ = epoch + 1 #catet berapa epoch yang dijalanin (+1 karna mulai dari 0)
        return self 

    def _gradient(self, X, y):
        error = sigmoid(X @ self.coef_ + self.intercept_) - y #ni selisih tebakannya cuz p - y
        grad_w = X.T @ error / len(y) #itung gradien bobotnya pake formula grad_w = 1/N * X^T * (p - y) biar tau arah perubahan bobot and kek tau juga kelebihan or kekurangan gitu
        grad_b = error.mean() #bias ga dikali fitur jd gradiennya rata-rata error ajah
        return grad_w, grad_b
    #turunan log-loss + sigmoid sebeenrnya ada di referensi and kek cuman (p-y)x gituh

    def _loss(self, X, y):
        p = np.clip(sigmoid(X @ self.coef_ + self.intercept_), 1e-15, 1 - 1e-15) #itung probabilitas tebakan model semua situs pake sigmoid, terus dibatesin biar ga sampe 0 atau 1 banget (biar ga error pas log) (log(0) error brok)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) #itung lossnya pake binary cross-entropy loss function, which is -1/N * sum(y*log(p) + (1-y)*log(1-p)) biar tau seberapa jauh tebakan model sama label aslinya :)
    #Jadi kaya misal label aslinya 1, tapi tebakan modelnya 0.0001, maka lossnya bakal gede banget, tapi kalau tebakan modelnya 0.9999, lossnya bakal kecil banget. Jadi lossnya bakal kecil kalau tebakan modelnya mendekati label aslinya, dan lossnya bakal gede kalau tebakan modelnya jauh dari label aslinya.
    #kan yg dimaksimalin itu log-likelihood klo dari materi, disini log-loss itu negatifnya jd maksimalin likelihood = minimalin lossnya, hoho gradient descent hoho

    def predict_proba(self, X): #yang dikirim ke kaggle, nebak probabilitas phishing data baru 
        p1 = sigmoid(self._check_X(X) @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p1, p1])

    def predict(self, X, threshold=0.5): #nebak label 0/1 buat ngitung akurasi yesh
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    @staticmethod
    def _check_X(X): #ngerapihin data
        X = np.asarray(X, dtype=np.float64)
        return X.reshape(-1, 1) if X.ndim == 1 else X
