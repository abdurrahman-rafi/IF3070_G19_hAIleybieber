import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch


def feature_class_mutual_info(model):
    # mutual information fitur-kelas dihitung langsung dari tabel P(a | kelas) dan prior milik model, satuannya nat
    prior = np.exp(model.log_prior_)
    mi = []
    for tabel in model.log_likelihood_:
        p_a_c = np.exp(tabel)                       
        p_a = prior @ p_a_c                         
        mi.append(float(np.sum(prior[:, None] * p_a_c * (tabel - np.log(p_a)[None, :]))))
    return np.array(mi)


def feature_direction(model):
    # positif kalo nilai fitur yang tinggi lebih condong ke kelas 1, negatif kalo ke kelas 0 (buat warna simpul)
    arah = []
    for tabel in model.log_likelihood_:
        p = np.exp(tabel[:, :-1])
        p = p / p.sum(axis=1, keepdims=True)
        idx = np.arange(p.shape[1])
        arah.append(float((p[-1] * idx).sum() - (p[0] * idx).sum()))
    return np.array(arah)


def plot_naive_bayes_graph(model, feature_names, top_n=15, X=None, corr_threshold=0.5,
                           class_label='target\n(phishing?)', path=None, title=None):
    """Gambar graf kelas -> top_n fitur paling informatif. X (data latih) hanya dipakai untuk garis korelasi."""
    feature_names = list(feature_names)
    if len(feature_names) != model.n_features_in_:
        raise ValueError('Jumlah feature_names harus sama dengan jumlah fitur model.')
    mi = feature_class_mutual_info(model)
    arah = feature_direction(model)
    top = np.argsort(-mi)[:min(top_n, len(mi))]

    n = len(top)
    sudut = np.pi / 2 - 2 * np.pi * np.arange(n) / n  
    pos = {i: (np.cos(a), np.sin(a)) for i, a in zip(top, sudut)}

    fig, ax = plt.subplots(figsize=(12, 9.5))
    ax.set_aspect('equal')
    ax.axis('off')
    r_kelas, r_fitur = 0.17, 0.085

    n_korelasi = 0
    if X is not None:
        Xt = np.asarray(X, dtype=float)[:, top]
        Xt = np.where(np.isnan(Xt), np.nanmedian(Xt, axis=0), Xt)
        with np.errstate(invalid='ignore', divide='ignore'):
            corr = np.nan_to_num(np.corrcoef(Xt, rowvar=False))
        for a in range(n):
            for b in range(a + 1, n):
                if abs(corr[a, b]) >= corr_threshold:
                    (x1, y1), (x2, y2) = pos[top[a]], pos[top[b]]
                    ax.plot([x1, x2], [y1, y2], ls='--', color='gray', alpha=0.45, lw=1, zorder=1)
                    n_korelasi += 1

    lebar = 1 + 7 * mi[top] / mi[top].max()
    for i, w in zip(top, lebar):
        x, y = pos[i]   
        ax.add_patch(FancyArrowPatch((r_kelas * x, r_kelas * y), ((1 - r_fitur) * x, (1 - r_fitur) * y),
                                     arrowstyle='-|>', mutation_scale=14, lw=w, color='#555555',
                                     alpha=0.75, shrinkA=0, shrinkB=0, zorder=2))

    ax.add_patch(Circle((0, 0), r_kelas, color='#f2c14e', ec='black', lw=1.5, zorder=3))
    ax.text(0, 0, class_label, ha='center', va='center', fontsize=11, fontweight='bold', zorder=4)

    for i in top:
        x, y = pos[i]
        warna = '#d1495b' if arah[i] > 0 else '#2e86ab'
        ax.add_patch(Circle((x, y), r_fitur, color=warna, ec='black', lw=1, zorder=3))
        ax.text(x, y, f'{mi[i]:.3f}', ha='center', va='center', fontsize=8, color='white',
                fontweight='bold', zorder=4)
        ha = 'left' if x > 0.15 else 'right' if x < -0.15 else 'center'
        va = 'bottom' if y > 0.9 else 'top' if y < -0.9 else 'center'
        ax.text((1 + r_fitur + 0.03) * x, (1 + r_fitur + 0.03) * y, feature_names[i], ha=ha, va=va,
                fontsize=9, zorder=4)

    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.35, 1.25)
    ax.plot([], [], color='#d1495b', marker='o', ls='', ms=10, label='nilai tinggi condong phishing (1)')
    ax.plot([], [], color='#2e86ab', marker='o', ls='', ms=10, label='nilai tinggi condong aman (0)')
    ax.plot([], [], color='#555555', lw=3, label='kelas -> fitur (tebal = mutual information)')
    if X is not None:
        ax.plot([], [], color='gray', ls='--', label=f'korelasi antarfitur |r| >= {corr_threshold} ({n_korelasi} pasang)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.04), ncol=2, fontsize=9, frameon=False)
    ax.set_title(title or f'Graf Naive Bayes: kelas dan {n} fitur paling informatif\n'
                          '(angka di simpul = mutual information dengan kelas, dalam nat)', fontsize=12)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches='tight')
    return fig
