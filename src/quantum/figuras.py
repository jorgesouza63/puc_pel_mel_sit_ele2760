"""Figura do artigo: AUC por patch e concentração do kernel em função do ruído."""
import matplotlib.pyplot as plt
import numpy as np

AZUL = "#2a6fdb"
CINZA = "#6b6b6b"


def figura_ruido(tab_auc, tab_conc, referencias, caminho=None):
    """Dois painéis: (a) AUC média ± desvio por nível de p2; (b) desvio do kernel fora da diagonal.

    tab_auc    : DataFrame com índice p2 e colunas media, desvio (AUC entre sementes)
    tab_conc   : Series com índice p2 e o desvio médio dos valores fora da diagonal
    referencias: dict rótulo -> AUC (linhas horizontais, ex.: Otsu, U-Net, RBF)
    """
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = tab_auc.index.values
    a.errorbar(x, tab_auc.media, yerr=tab_auc.desvio, fmt="o-", color=AZUL, ms=5, lw=1.5, capsize=3)
    for rot, v in referencias.items():
        a.axhline(v, color=CINZA, ls="--", lw=0.8)
        a.text(x.min(), v - 0.008, rot, ha="left", va="top", fontsize=7, color=CINZA)
    a.set_xscale("symlog", linthresh=0.003)
    a.set_xticks(x, [f"{v:g}".replace(".", ",") for v in x], fontsize=7)
    a.set_xlabel("$p_2$ (despolarização após CNOT)", fontsize=8)
    a.set_ylabel("AUC por patch", fontsize=8)
    a.set_title("(a) kernel quântico, 8 qubits", fontsize=8)
    a.set_ylim(0.5, 1.0)
    b.plot(tab_conc.index.values, tab_conc.values, "o-", color=AZUL, ms=5, lw=1.5)
    b.set_xscale("symlog", linthresh=0.003)
    b.set_xticks(x, [f"{v:g}".replace(".", ",") for v in x], fontsize=7)
    b.set_xlabel("$p_2$ (despolarização após CNOT)", fontsize=8)
    b.set_ylabel("desvio de $k$ fora da diagonal", fontsize=8)
    b.set_title("(b) concentração do kernel", fontsize=8)
    b.set_ylim(0, None)
    for ax in (a, b):
        ax.tick_params(labelsize=7)
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
        ax.set_xlim(-0.0008, 0.13)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    fig.tight_layout()
    if caminho:
        fig.savefig(caminho, dpi=300, bbox_inches="tight")
    return fig


def figura_curvas(tab, eixo_x, rotulo_x, titulo, caminho=None, log_x=True):
    """Dois painéis por kernel (quântico em azul, RBF em cinza): (a) AUC de treino (tracejada,
    contra o pseudo-rótulo) e de teste (contínua, contra as anotações); (b) perda hinge de treino
    e de teste. `tab` tem as colunas modelo, eixo_x, auc_teste, auc_teste_desvio, auc_treino,
    perda_treino e perda_teste (médias entre sementes e dobras).
    """
    cores = {"quantico_ideal": ("kernel quântico", AZUL), "rbf": ("kernel RBF", CINZA)}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for m, (rot, cor) in cores.items():
        d = tab[tab.modelo == m].sort_values(eixo_x)
        x = d[eixo_x].values
        a.errorbar(x, d.auc_teste, yerr=d.auc_teste_desvio, fmt="o-", color=cor, ms=4, lw=1.5,
                   capsize=2, label=f"{rot}, teste")
        a.plot(x, d.auc_treino, "s--", color=cor, ms=3, lw=1, label=f"{rot}, treino")
        b.plot(x, d.perda_teste, "o-", color=cor, ms=4, lw=1.5, label=f"{rot}, teste")
        b.plot(x, d.perda_treino, "s--", color=cor, ms=3, lw=1, label=f"{rot}, treino")
    a.set_ylabel("AUC", fontsize=8)
    a.set_ylim(0.5, 1.02)
    b.set_ylabel("perda hinge média", fontsize=8)
    b.set_ylim(0, None)
    for ax, t in ((a, "(a) AUC"), (b, "(b) perda hinge")):
        if log_x:
            ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(x, [f"{v:g}".replace(".", ",") for v in x], fontsize=7)
        ax.set_xlabel(rotulo_x, fontsize=8)
        ax.set_title(f"{t} – {titulo}", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    h, r = b.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, r, fontsize=7, frameon=False, loc="lower center", ncol=4)
    if caminho:
        fig.savefig(caminho, dpi=300, bbox_inches="tight")
    return fig


def tabela_curva(escores, custos, eixo_x):
    """Junta a AUC de teste (média e desvio entre sementes) e as médias de treino por modelo e eixo_x."""
    from src.eval.patches import avaliar_modelos
    e = escores.assign(modelo=escores.modelo + "|" + escores[eixo_x].astype(str))
    ps = avaliar_modelos(e, coluna="score")[0]
    ps[["modelo", eixo_x]] = ps.modelo.str.split("|", expand=True)
    ps[eixo_x] = ps[eixo_x].astype(float)
    t = ps.groupby(["modelo", eixo_x]).auc.agg(auc_teste="mean", auc_teste_desvio="std").reset_index()
    c = custos.groupby(["modelo", eixo_x])[["auc_treino", "perda_treino", "perda_teste"]].mean().reset_index()
    c[eixo_x] = c[eixo_x].astype(float)
    return t.merge(c, on=["modelo", eixo_x])
