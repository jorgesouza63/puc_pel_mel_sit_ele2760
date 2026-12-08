"""Execução do kernel de fidelidade em um computador quântico IBM (teste de concordância).

O circuito de inversão é montado no PennyLane (mesmo mapa de `kernel.py`), exportado em
OpenQASM 2.0 e lido pelo Qiskit, que o transpila para o processador e o executa com o
Sampler (SamplerV2) do qiskit-ibm-runtime, todos os circuitos em um só job.
k(x, y) no hardware = frequência de |0...0> nas medições.

O teste usa poucos pares de patches de uma dobra (padrão: 60 pares, 1.000 shots), para
caber no plano gratuito da IBM Quantum Platform (10 min de QPU por mês).
"""
import numpy as np
import pennylane as qml
from qiskit import QuantumCircuit

from src.quantum.kernel import mapa_caracteristicas, mapa_inverso


def circuito_qiskit(x, y, n_qubits):
    """Circuito de inversão U(x) U†(y) do PennyLane, convertido para Qiskit, com medida final."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def fid(a, b):
        mapa_caracteristicas(a, n_qubits)
        mapa_inverso(b, n_qubits)
        return qml.probs(wires=range(n_qubits))

    return QuantumCircuit.from_qasm_str(qml.to_openqasm(fid, measure_all=True)(x, y))


def selecionar_pares(K, n_pares, semente=0, faixas=6):
    """Escolhe pares (i < j) espalhados pelos valores do kernel ideal K (mesmo número por faixa)."""
    rng = np.random.default_rng(semente)
    ii, jj = np.triu_indices(len(K), k=1)
    v = K[ii, jj]
    limites = np.quantile(v, np.linspace(0, 1, faixas + 1))
    escolhidos = []
    for a, b in zip(limites[:-1], limites[1:]):
        dentro = np.where((v >= a) & (v <= b))[0]
        escolhidos += list(rng.choice(dentro, n_pares // faixas, replace=False))
    escolhidos = np.array(escolhidos)
    return ii[escolhidos], jj[escolhidos]


def prob_zero(resultado_pub, n_qubits):
    """Frequência do resultado 0...0 em um resultado de PUB do SamplerV2."""
    contagens = resultado_pub.data.meas.get_counts() if hasattr(resultado_pub.data, "meas") \
        else next(iter(resultado_pub.data.values())).get_counts()
    total = sum(contagens.values())
    return contagens.get("0" * n_qubits, 0) / total


def executar(circuitos, sampler, shots=1000):
    """Executa os circuitos já transpilados em um só job. Devolve (k por circuito, job)."""
    job = sampler.run(circuitos, shots=shots)
    res = job.result()
    n = circuitos[0].num_clbits
    return np.array([prob_zero(r, n) for r in res]), job


def resumo_concordancia(tab):
    """Erro absoluto médio e correlação de cada coluna de kernel contra o kernel ideal."""
    linhas = []
    for col in [c for c in tab.columns if c.startswith("k_") and c != "k_ideal"]:
        d = tab[col] - tab.k_ideal
        linhas.append({"kernel": col, "erro_medio": float(d.mean()), "erro_abs_medio": float(d.abs().mean()),
                       "correlacao": float(np.corrcoef(tab[col], tab.k_ideal)[0, 1])})
    return linhas
