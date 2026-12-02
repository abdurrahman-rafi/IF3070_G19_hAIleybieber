"""
Bonus DTL: gambar percabangan pohon ke file (PNG/SVG/PDF, ikut ekstensinya).

top_n = berapa split yang mau digambar. Mulai dari akar, terus tiap langkah buka split yang
gain-nya paling gede dari node yang udah keliatan. Jadi yang muncul N split paling penting
dan gambarnya tetep nyambung. Cabang yang ga dibuka jadi kotak abu-abu "...".
"""
import heapq
from pathlib import Path

import matplotlib.pyplot as plt


def select_top_splits(tree, top_n):
    # ambil top_n split, selalu buka yang gain-nya paling gede duluan (pake heap)
    dipilih = set()
    antrian = [(-tree.root_.gain, 0, tree.root_)]
    nomor = 1
    while antrian and len(dipilih) < top_n:
        _, _, node = heapq.heappop(antrian)
        if node.is_leaf:
            continue
        dipilih.add(id(node))
        for anak in (node.left, node.right):
            heapq.heappush(antrian, (-anak.gain, nomor, anak))
            nomor += 1
    return dipilih


def plot_tree(tree, top_n=7, path=None, figsize=None, fontsize=8):
    dipilih = select_top_splits(tree, top_n)
    posisi, kotak = {}, []
    hitung = [0]

    def susun(node, depth):
        # x dari urutan daun kiri ke kanan, y dari kedalaman
        if id(node) not in dipilih:
            x = hitung[0]
            hitung[0] += 1
            posisi[id(node)] = (x, -depth)
            kotak.append((node, False))
            return x
        xl = susun(node.left, depth + 1)
        xr = susun(node.right, depth + 1)
        x = (xl + xr) / 2
        posisi[id(node)] = (x, -depth)
        kotak.append((node, True))
        return x

    susun(tree.root_, 0)
    lebar = max(hitung[0], 2)
    tinggi = max(-y for _, y in posisi.values()) + 1
    fig, ax = plt.subplots(figsize=figsize or (max(8, lebar * 1.9), max(4, tinggi * 1.6)))

    def garis(node):
        if id(node) not in dipilih:
            return
        x0, y0 = posisi[id(node)]
        for anak, label in ((node.left, 'ya'), (node.right, 'tidak')):
            x1, y1 = posisi[id(anak)]
            ax.plot([x0, x1], [y0, y1], color='#888', lw=1, zorder=1)
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, label, fontsize=fontsize - 1, ha='center',
                    color='#555', backgroundcolor='white', zorder=2)
            garis(anak)

    garis(tree.root_)
    for node, split in kotak:
        x, y = posisi[id(node)]
        if split:
            teks = f'{tree.describe_split(node)}\nn={node.n}, {tree.criterion_}={node.impurity:.3f}'
            warna = '#dbe9f6'
        elif node.is_leaf:
            teks = f'{tree.describe_leaf(node)}\nn={node.n}'
            warna = '#e3f2d9'
        else:
            teks = f'... (cabang lanjutan)\n{tree.describe_leaf(node)}\nn={node.n}'
            warna = '#eeeeee'
        ax.text(x, y, teks, ha='center', va='center', fontsize=fontsize, zorder=3,
                bbox=dict(boxstyle='round,pad=0.4', fc=warna, ec='#666'))
    ax.set_xlim(-0.8, lebar - 0.2)
    ax.set_ylim(-tinggi + 0.4, 0.6)
    ax.axis('off')
    ax.set_title(f'Decision Tree (CART), {len(dipilih)} percabangan teratas dari '
                 f'{tree.get_n_leaves() - 1} percabangan')
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches='tight')
    return fig
