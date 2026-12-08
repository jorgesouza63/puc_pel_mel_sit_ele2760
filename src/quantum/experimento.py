"""Experimento do SVM por patch: atributos reduzidos, pseudo-rótulo por patch e dobras por poço.

Fluxo de uma dobra (leave-one-well-out, um poço de teste):
1. Sorteia N patches de treino nos outros 4 poços (metade de cada classe do pseudo-rótulo),
   sem sobreposição com os patches anotados.
2. Reduz cada patch a médias em blocos e, depois, a n_qubits componentes por PCA (análise de
   componentes principais, ajustada só no treino), padronizadas e multiplicadas por 0,8.
3. Calcula o kernel (clássico RBF ou quântico, em cada modo de execução) e treina um SVM.
4. Dá um escore (função de decisão do SVM) a cada patch anotado do poço de teste.
"""
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import hinge_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.quantum.kernel import (concentracao, criar_kernel, estados_ruidosos, kernel_rbf,
                                kernel_ruido, matriz_kernel)

BLOCO = (32, 18)       # linhas × colunas de cada bloco: 256 × 180 vira 8 × 10 = 80 valores
ESCALA_ANGULO = 0.8    # mesma escala angular do exercício de kernels da Aula 05


def atributos_patches(npy_dir, tabela, altura=256, bloco=BLOCO):
    """Médias em blocos de cada patch (uma linha por patch de `tabela`, com poco e linha_ini)."""
    saida = np.zeros((len(tabela), (altura // bloco[0]) * (180 // bloco[1])), dtype=np.float32)
    for poco, g in tabela.groupby("poco"):
        img = np.load(f"{npy_dir}/{poco}_norm.npy", mmap_mode="r")
        for k, ini in zip(g.index, g.linha_ini.values):
            p = np.asarray(img[ini:ini + altura], dtype=np.float32)
            saida[k] = p.reshape(altura // bloco[0], bloco[0], 180 // bloco[1], bloco[1]).mean(axis=(1, 3)).ravel()
    return saida


def excluir_sobrepostos(indice, anot, altura=256):
    """Tira do índice os patches que se sobrepõem a algum patch anotado (inclusive dúvida)."""
    manter = np.ones(len(indice), dtype=bool)
    ini = indice.linha_ini.values
    for poco, g in anot.groupby("poco"):
        m = (indice.poco == poco).values
        for a in g.linha_ini.values:
            manter &= ~(m & (np.abs(ini - a) < altura))
    return indice[manter].reset_index(drop=True)


def sortear_treino(pool, n, semente):
    """Sorteia n patches do pool, metade com pseudo-rótulo 1 e metade com 0."""
    rng = np.random.default_rng(semente)
    partes = [pool[pool.y_pseudo == c] for c in (0, 1)]
    idx = [rng.choice(p.index.values, n // 2, replace=False) for p in partes]
    return pool.loc[np.concatenate(idx)]


def reduzir(A_treino, A_teste, n_qubits, escala=ESCALA_ANGULO):
    """PCA com n_qubits componentes e padronização, ajustadas só no treino; escala angular."""
    pca = PCA(n_components=n_qubits, random_state=0).fit(A_treino)
    esc = StandardScaler().fit(pca.transform(A_treino))
    f = lambda A: esc.transform(pca.transform(A)) * escala
    return f(A_treino), f(A_teste), float(pca.explained_variance_ratio_.sum())


def rodar_dobra(poco_teste, semente, pool, A_pool, teste, A_teste, n_treino, n_qubits, modos,
                shots=1000, p1=0.001, p2=0.01, C=1.0, escala=ESCALA_ANGULO, fator_gamma=1.0):
    """Roda uma dobra. Devolve (escores, custos): uma linha por patch de teste e por kernel.

    Com `modos` vazio, roda só o RBF. `escala` multiplica os ângulos do kernel quântico, e
    `fator_gamma` multiplica o gamma "scale" do RBF (conferências da largura do kernel).
    """
    tr = sortear_treino(pool[pool.poco != poco_teste], n_treino, semente)
    te = teste[teste.poco == poco_teste]
    Xtr, Xte, var = reduzir(A_pool[tr.index.values], A_teste[te.index.values], n_qubits, escala)
    ytr = tr.y_pseudo.values
    kernels = {"rbf": None, **{f"quantico_{m}": m for m in modos}}
    escores, custos, R = [], [], None
    for nome, modo in kernels.items():
        sim = 0
        if modo is None:
            t0 = time.time()
            g = fator_gamma / (Xtr.shape[1] * Xtr.var())
            Ktr, Kte, nc = kernel_rbf(Xtr, gamma=g), kernel_rbf(Xte, Xtr, gamma=g), 0
            seg = time.time() - t0
        elif modo in ("ideal", "shots"):
            f = criar_kernel(n_qubits, modo, shots, semente)
            Ktr, nc1, s1 = matriz_kernel(f, Xtr)
            Kte, nc2, s2 = matriz_kernel(f, Xte, Xtr)
            nc, seg, sim = nc1 + nc2, s1 + s2, nc1 + nc2
        else:
            if R is None:
                (Rtr, s1), (Rte, s2) = (estados_ruidosos(Xtr, n_qubits, p1, p2),
                                        estados_ruidosos(Xte, n_qubits, p1, p2))
                R = (Rtr, Rte, s1 + s2)
            Rtr, Rte, seg = R
            n_sh = shots if modo == "ruido_shots" else None
            Ktr, nc1 = kernel_ruido(Rtr, shots=n_sh, semente=semente)
            Kte, nc2 = kernel_ruido(Rte, Rtr, shots=n_sh, semente=semente + 1)
            nc, sim = nc1 + nc2, len(Rtr) + len(Rte)
        svm = SVC(kernel="precomputed", C=C).fit(Ktr, ytr)
        s = svm.decision_function(Kte)
        s_tr = svm.decision_function(Ktr)
        escores.append(pd.DataFrame({"poco": te.poco.values, "linha_ini": te.linha_ini.values,
                                     "y": te.y.values, "modelo": nome, "semente": semente, "score": s}))
        media, desvio = concentracao(Ktr)
        custos.append({"poco_teste": poco_teste, "semente": semente, "modelo": nome, "n_treino": len(tr),
                       "n_teste": len(te), "circuitos_hardware": nc, "circuitos_simulados": sim,
                       "segundos": round(seg, 4), "p2": p2 if modo and modo.startswith("ruido") else 0.0,
                       "k_media": media, "k_desvio": desvio, "var_pca": var,
                       "acuracia_treino": float((svm.predict(Ktr) == ytr).mean()), "C": C,
                       "auc_treino": float(roc_auc_score(ytr, s_tr)),
                       "perda_treino": float(hinge_loss(2 * ytr - 1, s_tr)),
                       "perda_teste": float(hinge_loss(2 * te.y.values - 1, s, labels=[-1, 1])),
                       "vetores_suporte": int(svm.n_support_.sum())})
    return pd.concat(escores), pd.DataFrame(custos)


def preparar(npy_dir, anot_dir, carac_dir, pocos):
    """Monta o pool de treino (com pseudo-rótulo por patch), o teste anotado e os atributos.

    Pseudo-rótulo do patch: 1 quando a fração de pixels abaixo do limiar de Otsu do poço
    (arquivo patches_fracao_escura.csv do projeto base) passa da mediana dessa fração nos
    5 poços; 0 nos demais. A mediana deixa as duas classes do mesmo tamanho.
    """
    anot = pd.read_csv(f"{anot_dir}/anotacoes.csv")
    frac = pd.read_csv(f"{anot_dir}/patches_fracao_escura.csv")
    indice = pd.read_csv(f"{carac_dir}/patches_indice.csv")
    pool = excluir_sobrepostos(indice.merge(frac[["poco", "linha_ini", "frac_escura"]],
                                            on=["poco", "linha_ini"]), anot)
    pool = pool[pool.poco.isin(pocos)].reset_index(drop=True)
    pool["y_pseudo"] = (pool.frac_escura > pool.frac_escura.median()).astype(int)
    teste = anot[anot.decisao.isin(["feicao_clara", "sem_feicao"])].copy()
    teste["y"] = (teste.decisao == "feicao_clara").astype(int)
    teste = teste.reset_index(drop=True)
    return pool, atributos_patches(npy_dir, pool), teste, atributos_patches(npy_dir, teste)


def rodar_experimento(pool, A_pool, teste, A_teste, pocos, sementes, n_treino, n_qubits, modos,
                      shots=1000, p1=0.001, p2=0.01, C=1.0, escala=ESCALA_ANGULO, fator_gamma=1.0,
                      progresso=print):
    """Roda todas as dobras (um poço de teste por vez) e sementes. Devolve (escores, custos)."""
    escores, custos = [], []
    for s in sementes:
        for p in pocos:
            e, c = rodar_dobra(p, s, pool, A_pool, teste, A_teste, n_treino, n_qubits, modos,
                               shots, p1, p2, C, escala, fator_gamma)
            escores.append(e)
            custos.append(c)
            progresso(f"semente {s}, poço de teste {p}: {c.segundos.sum():.0f} s")
    return pd.concat(escores, ignore_index=True), pd.concat(custos, ignore_index=True)
