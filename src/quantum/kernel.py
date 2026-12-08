"""Kernel quântico de fidelidade (PennyLane) e kernel clássico RBF, para um SVM por patch.

Kernel quântico: cada patch reduzido x vira um estado |phi(x)> por um mapa de características
(feature map). O valor do kernel é a fidelidade k(x, y) = |<phi(y)|phi(x)>|^2. O circuito de
fidelidade prepara phi(x), desfaz phi(y) e mede a probabilidade de voltar a |0...0>
(mesmo esquema do exercício de kernels quânticos da Aula 05 da disciplina).

Modos de execução:
- "ideal"      : circuito de inversão em `default.qubit`, probabilidade exata (sem shots);
- "shots"      : circuito de inversão em `default.qubit`, com amostragem finita (1.000 shots);
- "ruido"      : estado ruidoso rho(x) de cada patch em `default.mixed` (despolarização após
                 cada porta) e kernel k(x, y) = Tr(rho(x) rho(y)), a grandeza que o swap test
                 mede (Aula 06). Simula 1 circuito por patch, em vez de 1 por par: o circuito de
                 inversão com ruído custa cerca de 0,44 s por par no `default.mixed` (8 qubits);
- "ruido_shots": o mesmo kernel, estimado pelo resultado do swap test com 1.000 shots
                 (P(0) = (1 + Tr(rho(x) rho(y))) / 2, amostrado por binomial).

As funções do circuito de inversão usam *broadcasting* de parâmetros do PennyLane: um só QNode
avalia um lote de pares (x, y) de uma vez.
"""
import time

import numpy as np
import pennylane as qml
from sklearn.metrics.pairwise import rbf_kernel

MODOS = ["ideal", "shots", "ruido", "ruido_shots"]


def mapa_caracteristicas(x, n_qubits, p1=0.0, p2=0.0):
    """Mapa de características: RY(x_i) em cada qubit, cadeia de CNOT e RZ(0,5 x_i x_{i+1}).

    É a generalização para n qubits do mapa de dois qubits da Aula 05. A CNOT faz as
    características vizinhas interagirem (emaranhamento). Com p1 ou p2 > 0, aplica um canal
    de despolarização depois de cada porta de 1 qubit (p1) e de cada CNOT (p2).
    x tem forma (n_qubits,) ou (lote, n_qubits).
    """
    for i in range(n_qubits):
        qml.RY(x[..., i], wires=i)
        if p1:
            qml.DepolarizingChannel(p1, wires=i)
    for i in range(n_qubits - 1):
        qml.CNOT(wires=[i, i + 1])
        if p2:
            qml.DepolarizingChannel(p2, wires=i)
            qml.DepolarizingChannel(p2, wires=i + 1)
        qml.RZ(0.5 * x[..., i] * x[..., i + 1], wires=i + 1)
        if p1:
            qml.DepolarizingChannel(p1, wires=i + 1)


def mapa_inverso(x, n_qubits, p1=0.0, p2=0.0):
    """Inversa do mapa (portas na ordem inversa, ângulos com sinal trocado), com o mesmo ruído."""
    for i in reversed(range(n_qubits - 1)):
        qml.RZ(-0.5 * x[..., i] * x[..., i + 1], wires=i + 1)
        if p1:
            qml.DepolarizingChannel(p1, wires=i + 1)
        qml.CNOT(wires=[i, i + 1])
        if p2:
            qml.DepolarizingChannel(p2, wires=i)
            qml.DepolarizingChannel(p2, wires=i + 1)
    for i in reversed(range(n_qubits)):
        qml.RY(-x[..., i], wires=i)
        if p1:
            qml.DepolarizingChannel(p1, wires=i)


def criar_kernel(n_qubits, modo="ideal", shots=1000, semente=0, p1=0.0, p2=0.0):
    """QNode do circuito de inversão (modos "ideal" e "shots"). Devolve f(X, Y) -> P(|0...0>).

    X e Y têm forma (lote, n_qubits): cada linha é um par a avaliar. Com p1 ou p2 > 0, roda em
    `default.mixed` (lento; usado só para conferir o modo "ruido" em poucos pares).
    """
    n_shots = shots if modo == "shots" else None
    nome = "default.mixed" if (p1 or p2) else "default.qubit"
    dev = qml.device(nome, wires=n_qubits, shots=n_shots, seed=semente)

    @qml.qnode(dev)
    def fidelidade(x, y):
        mapa_caracteristicas(x, n_qubits, p1, p2)
        mapa_inverso(y, n_qubits, p1, p2)
        return qml.probs(wires=range(n_qubits))

    def f(X, Y):
        return np.asarray(fidelidade(X, Y))[..., 0]

    return f


def matriz_kernel(f, A, B=None, lote=512):
    """Matriz de kernel K[i, j] = f(A[i], B[j]).

    Sem B (matriz de treino), calcula só os pares i < j, copia para o outro lado e põe 1 na
    diagonal: k(x, x) = 1 por definição, e só os pares fora da diagonal pedem um circuito.
    Devolve (K, n_circuitos, segundos).
    """
    t0 = time.time()
    simetrica = B is None
    if simetrica:
        ii, jj = np.triu_indices(len(A), k=1)
        B = A
    else:
        ii, jj = np.meshgrid(np.arange(len(A)), np.arange(len(B)), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
    vals = np.empty(len(ii))
    for a in range(0, len(ii), lote):
        vals[a:a + lote] = f(A[ii[a:a + lote]], B[jj[a:a + lote]])
    K = np.zeros((len(A), len(B)))
    K[ii, jj] = vals
    if simetrica:
        K = K + K.T + np.eye(len(A))
    return K, len(ii), time.time() - t0


def estados_ruidosos(X, n_qubits, p1=0.001, p2=0.01):
    """Matriz densidade rho(x) de cada linha de X, com o mapa ruidoso (`default.mixed`).

    Devolve (array (n, 2^n, 2^n) complex64, segundos). Um circuito simulado por linha.
    """
    t0 = time.time()
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev)
    def rho(x):
        mapa_caracteristicas(x, n_qubits, p1, p2)
        return qml.density_matrix(wires=range(n_qubits))

    R = np.stack([np.asarray(rho(x)) for x in X]).astype(np.complex64)
    return R, time.time() - t0


def kernel_ruido(RA, RB=None, shots=None, semente=0):
    """k(x, y) = Tr(rho(x) rho(y)) = soma_ij rho(x)_ij conj(rho(y)_ij), para matrizes hermitianas.

    Com `shots`, estima cada valor como no swap test: P(0) = (1 + k) / 2, contagem binomial de
    `shots` medições e k_estimado = 2 P0_estimado - 1. Devolve (K, n_circuitos_swap_test).
    Na matriz de treino (RB ausente), o número de circuitos conta os pares i <= j, porque no
    swap test a diagonal (pureza do estado ruidoso) também precisa ser medida.
    """
    simetrica = RB is None
    RB = RA if simetrica else RB
    a = RA.reshape(len(RA), -1)
    b = RB.reshape(len(RB), -1)
    K = np.real(a @ np.conj(b).T).astype(np.float64)
    if shots:
        rng = np.random.default_rng(semente)
        p0 = np.clip((1 + K) / 2, 0, 1)
        K = 2 * rng.binomial(shots, p0) / shots - 1
        if simetrica:
            K = np.triu(K) + np.triu(K, 1).T
    n = len(RA) * (len(RA) + 1) // 2 if simetrica else K.size
    return K, n


def kernel_rbf(A, B=None, gamma="scale", X_ref=None):
    """Kernel clássico RBF, k(x, y) = exp(-gamma ||x - y||^2), com o gamma "scale" do scikit-learn.

    O gamma "scale" vale 1 / (n_caracteristicas × variância de X_ref); X_ref é o treino.
    """
    X_ref = A if X_ref is None else X_ref
    g = 1.0 / (X_ref.shape[1] * X_ref.var()) if gamma == "scale" else gamma
    return rbf_kernel(A, A if B is None else B, gamma=g)


def concentracao(K):
    """Média e desvio-padrão dos valores fora da diagonal (concentração do kernel).

    Desvio muito pequeno indica kernel concentrado: todos os pares parecem iguais, e o SVM
    perde informação (efeito que cresce com o número de qubits).
    """
    fora = K[~np.eye(len(K), dtype=bool)]
    return float(fora.mean()), float(fora.std())


def recursos_circuito(n_qubits):
    """Contagem de portas e profundidade do circuito de fidelidade (sem ruído)."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circ(x, y):
        mapa_caracteristicas(x, n_qubits)
        mapa_inverso(y, n_qubits)
        return qml.probs(wires=range(n_qubits))

    x = np.full(n_qubits, 0.1)
    r = qml.specs(circ)(x, x)["resources"]
    return {"qubits": n_qubits, "portas": r.num_gates, "profundidade": r.depth,
            "cnot": r.gate_types.get("CNOT", 0)}
