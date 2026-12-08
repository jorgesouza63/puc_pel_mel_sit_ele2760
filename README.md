# Kernel Quântico para Imagens Acústicas de Poço (WAID)

> Trabalho final da disciplina **ELE2760 – Machine Learning Quântico** · Mestrado em Engenharia Elétrica (Sistemas Inteligentes) · PUC-Rio · 2026.2

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jorgesouza63/puc_pel_mel_sit_ele2760/blob/main/notebooks/08_kernel_quantico.ipynb)
![Licença](https://img.shields.io/badge/licen%C3%A7a-Apache%202.0-blue)
![Status](https://img.shields.io/badge/status-artigo%20finalizado-green)

## Resumo

Este projeto adapta para aprendizado de máquina quântico o trabalho de Deep Learning `puc_pel_mel_sit_ele2346` (chamado aqui de **projeto base**). O projeto base segmenta feições escuras (fraturas, cavidades e *breakouts*) em imagens acústicas de poço do dataset público [WAID](https://github.com/petrobras/waid), da PETROBRAS, sem máscaras de referência.

A adaptação troca a CNN do projeto base por um **SVM com kernel quântico** e compara quatro modos de execução do circuito quântico no simulador: ideal, com amostragem finita (*shots*), com ruído e com ruído e *shots*. A avaliação é a mesma do projeto base: AUC e F1 por *patch* nos 71 patches anotados, com dobras por poço.

O trabalho não busca vantagem quântica. Ele mede, com o protocolo do projeto base, o que muda quando o modelo é um kernel quântico e quando o circuito sofre ruído e amostragem finita.

## Relação com o projeto base

O projeto base não sofre nenhuma alteração. Este repositório traz dele só o necessário:

| Origem (projeto base) | Uso aqui |
|---|---|
| `src/config.py`, `src/data/` (carga oficial do WAID) | caminhos e carga dos dados (em `config.py`, só os caminhos mudaram: pasta do projeto e pasta dos dados no Drive) |
| `src/labels/limiares.py` | limiar de Otsu por poço |
| `src/eval/patches.py` | AUC, F1 com corte por poço e comparação pareada |
| `data/annotations/` (80 patches anotados, fração escura por patch) | teste e pseudo-rótulo |
| `results/base/` (escores do Otsu, da CNN rasa e da U-Net) | referências da comparação |
| `notebooks/00_setup_colab.ipynb` | preparação do Colab (reescrita: só lê; não cria pastas no Drive) |
| Decisões D1 a D4 (exclusão de artefatos, reamostragem, normalização por poço, patches de 256 × 180) | dados de entrada, sem mudança |
| Modelo SBC do artigo, licenças Apache 2.0 e CC BY 4.0 | mesmos padrões |

Os dados processados (`*_norm.npy`, `*_excluir_rs.npy` e `patches_indice.csv`) saem do notebook 01 do projeto base e ficam no Google Drive (`MyDrive/waid/`). Os notebooks deste projeto continuam a numeração do projeto base: **08** (kernel quântico no simulador) e **09** (kernel quântico em hardware IBM).

## O problema da escala

O projeto base classifica cada pixel de um patch de 256 × 180 (46.080 pixels). Um circuito quântico simulável trabalha com poucos *qubits*. O *qubit* é a unidade de informação quântica, e o custo de simular n qubits cresce como 2ⁿ. Por isso, a adaptação muda a tarefa de **segmentação** (pintar pixels) para **classificação por patch** ("feição clara" ou "sem feição"). Essa é a mesma pergunta que o conjunto anotado do projeto base responde. Assim, a métrica fica igual.

## Abordagem

```
patch normalizado 256 × 180 (D1–D4, projeto base)
        │  médias em blocos de 32 × 18 pixels → 80 valores
        ▼
PCA (ajustada só no treino) → 8 componentes → padronização × 0,8
        │
        ├──► kernel clássico RBF ─────────────────────┐
        │                                             ▼
        └──► kernel quântico de fidelidade (8 qubits) ──► SVM ──► escore do patch
               modos: ideal | shots | ruído | ruído + shots          │
                                                                     ▼
                          AUC e F1 por patch (71 anotados), 5 dobras por poço, 3 sementes
                          comparação pareada com Otsu (0,93), U-Net (0,81) e RBF
```

Conceitos usados:

- **PCA (análise de componentes principais):** reduz muitos valores a poucos eixos que guardam a maior parte da variação dos dados.
- **SVM (máquina de vetores de suporte):** classificador que traça a fronteira de maior margem entre duas classes. Ele só precisa de uma tabela de semelhanças entre pares de exemplos (o kernel).
- **Kernel RBF:** semelhança clássica que cai com a distância entre dois pontos, k(x, y) = exp(−γ‖x − y‖²).
- **Kernel quântico de fidelidade:** cada patch reduzido vira um estado quântico |φ(x)⟩. A semelhança é k(x, y) = |⟨φ(y)|φ(x)⟩|², a probabilidade de o circuito que prepara φ(x) e desfaz φ(y) voltar a |0…0⟩ (circuito de inversão, Aula 05).
- **Mapa de características:** RY(xᵢ) em cada qubit, cadeia de CNOT e RZ(0,5 xᵢ xᵢ₊₁). É a generalização para 8 qubits do mapa de 2 qubits da Aula 05. A CNOT faz características vizinhas interagirem (emaranhamento).
- **Shots:** número de medições de um circuito. Com 1.000 shots, cada valor do kernel é uma estimativa com erro de amostragem.
- **Ruído de despolarização:** com probabilidade p, o estado de um qubit vira ruído aleatório após uma porta. Simula o erro das portas de um equipamento real.
- **Concentração do kernel:** com mais qubits ou mais ruído, os valores do kernel ficam todos parecidos, e o SVM perde informação (Thanasilp et al., 2024).

## Decisões do autor

**Q1 (24/11/2026). Kernel quântico + SVM, e não um classificador variacional (VQC).** Ficaram em análise as duas abordagens. O VQC é um circuito com parâmetros treinados como os pesos de uma rede. O kernel quântico usa o circuito só para medir semelhanças, e um SVM clássico decide. O critério de escolha foi o número de circuitos:

- *Kernel:* um circuito por par de patches, calculado uma vez. A conta inicial supunha treino nos 71 patches anotados: 71 × 70 / 2 ≈ 2.500 circuitos. Com a regra do projeto base (patches anotados só no teste) e N = 200 patches de treino, cada dobra pede 200 × 199 / 2 = 19.900 circuitos de treino e 200 × n_teste (≈ 3.000) de teste.
- *VQC:* cada época roda (2 × nº de parâmetros) circuitos por patch, por causa do gradiente por *parameter shift*. Com cerca de 24 parâmetros, 200 patches e 50 épocas, são cerca de 480.000 circuitos por dobra.
- O kernel também tem treino convexo (o SVM sempre acha o ótimo), o que tira o risco de *barren plateaus* (gradientes que somem no treino de circuitos).

**Q2 (30/11/2026). PennyLane como biblioteca.** Ficaram em análise Qiskit e PennyLane. A ementa da disciplina cita as duas. O material de kernels quânticos da disciplina (Aula 05, `exercicios_kernels_quanticos_pennylane.ipynb`) usa PennyLane com o mesmo fluxo deste trabalho: circuito de fidelidade, matrizes `K_train` e `K_test` e `SVC(kernel="precomputed")`. O SVM vem do scikit-learn, e não do PyTorch: o PyTorch serve para treinar por gradiente, e o SVM resolve o treino de uma só vez (problema convexo). Por isso, o PyTorch do projeto base não entra neste trabalho.

**Q3 (30/11/2026; revista em 06/12/2026). Simulador como execução principal e teste de concordância em hardware IBM.** A ementa trata a execução em hardware como opcional. Todo o experimento de classificação roda em simulador. Para comparar com um processador real, o notebook 09 executou o mesmo circuito de fidelidade em 60 pares de patches de uma dobra (antilope25 no teste, semente 0), com 1.000 shots, no processador `ibm_kingston` (IBM Heron r2, 156 qubits; IBM Quantum Platform, plano gratuito). O mesmo notebook simulou esses pares com o modelo de ruído calibrado do Heron `ibm_fez` (`FakeFez`, do qiskit-ibm-runtime). A classificação completa em hardware não cabe nos 10 minutos mensais de QPU: cada dobra pede cerca de 23 mil circuitos.

**Q4 (30/11/2026; confirmada em 06/12/2026). Treino com pseudo-rótulos, N = 200 por dobra; os 71 patches anotados ficam só no teste.**

- *Por que não treinar com os anotados:* no projeto base, os patches anotados são o único conjunto independente de avaliação. Usá-los no treino exigiria validação cruzada dentro de 71 patches (16 sem feição), e a avaliação deixaria de ser comparável com a do projeto base (Otsu, CNN rasa e U-Net).
- *Pseudo-rótulo:* o patch recebe 1 quando a fração de pixels abaixo do limiar de Otsu do poço passa da mediana dessa fração nos 5 poços; 0 nos demais. A mediana deixa as duas classes do mesmo tamanho.
- *Sorteio:* em cada dobra, 100 patches de cada classe nos 4 poços de treino, sem sobreposição com os anotados (inclusive os marcados como dúvida). As 3 sementes mudam esse sorteio.
- *Por que 200:* com N patches, o kernel de treino pede N × (N − 1) / 2 circuitos. Com 200, são 19.900 por dobra, viável no simulador com ruído. A curva de aprendizado (N = 50 a 800) mostrou que mais patches não melhoram o teste.
- *Limite declarado:* o pseudo-rótulo usa o mesmo sinal ("escuro") que o critério de anotação (circularidade U9 do projeto base).

**Q5 (30/11/2026). 8 qubits, médias em blocos de 32 × 18 e PCA.** A PCA é ajustada só nos patches de treino de cada dobra. A escala angular 0,8 após a padronização é a do exercício da Aula 05. A varredura com 4 e 12 qubits mede o efeito dessa escolha.

**Q6 (30/11/2026). Modelo de ruído e modos de execução.**

- *Ideal e shots:* circuito de inversão em `default.qubit`, sem shots e com 1.000 shots.
- *Ruído:* canal de despolarização com P1 = 0,001 após cada porta de 1 qubit e P2 = 0,01 em cada qubit após cada CNOT. Referência: os processadores IBM Heron têm erro mediano de porta de 2 qubits de cerca de 0,003 e de 1 qubit de cerca de 0,0003 (ref. Q4); os processadores Eagle, cerca de 0,02 (ref. Q5). O valor 0,01 fica entre os dois. A varredura usa P2 = 0,003, 0,03 e 0,1.
- *Cálculo do modo com ruído:* o circuito de inversão com ruído no `default.mixed` custa cerca de 0,44 s por par (8 qubits), cerca de 3 h por dobra. Por isso, o modo com ruído simula o estado ruidoso ρ(x) de cada patch uma vez e usa k(x, y) = Tr(ρ(x) ρ(y)). Essa é a grandeza medida pelo *swap test* (Aula 06), um circuito que compara dois estados com 2n + 1 qubits. Conferência em 5 pares: os dois cálculos diferem em menos de 0,003 (0,0439 × 0,0449; 0,2530 × 0,2555; 0,1566 × 0,1565; 0,6223 × 0,6251; 0,1900 × 0,1913).
- *Ruído com shots:* cada valor vem do resultado do swap test com 1.000 shots, P(0) = (1 + k) / 2, amostrado por binomial.

**Q7 (30/11/2026). Mesmo protocolo de avaliação do projeto base.** Dobras por poço (*leave-one-well-out*), 3 sementes, AUC com intervalo de 95% por *bootstrap*, F1 com corte escolhido nos outros poços e comparação pareada. Isso segue também o item 8 da ementa (*baselines* clássicos pareados, controle de shots e sementes, ablações). O SVM clássico com kernel RBF usa as mesmas entradas, os mesmos patches e o mesmo C = 1.

**Q8 (30/11/2026; revista em 06/12/2026). Carga única no GitHub, sem versionamento.** A pasta `Meu Drive/puc_pel_mel_sit/mlq` é a fonte do projeto. Os notebooks rodam no Colab a partir dela e gravam os resultados nela. Ao final, o conteúdo dessa pasta vai para o GitHub de uma só vez.

## Estrutura do repositório

```
puc_pel_mel_sit_ele2760/
├── src/
│   ├── config.py        # caminhos e constantes (projeto base)
│   ├── data/            # carga oficial do WAID (projeto base)
│   ├── labels/          # limiares por poço (projeto base)
│   ├── eval/            # avaliação por patch (projeto base)
│   └── quantum/         # kernel (kernel.py), experimento (experimento.py), hardware (hardware.py) e figuras (figuras.py)
├── notebooks/           # 00_setup_colab, 08_kernel_quantico, 09_hardware_ibm
├── data/annotations/    # anotações e fração escura por patch (CC BY 4.0)
├── results/
│   ├── base/            # escores do projeto base (Otsu, CNN rasa, U-Net)
│   ├── kernel/          # resultados deste trabalho (simulador)
│   └── hardware/        # teste de concordância em hardware IBM e FakeFez
├── artigo/              # artigo SBC (LaTeX)
├── docs/figuras/        # diagramas do circuito e exemplo de patches
└── scripts/             # download do WAID
```

## Como executar (Google Colab)

1. Os dados processados (`*_norm.npy`, `*_excluir_rs.npy`, `patches_indice.csv`) saem do notebook 01 do projeto base. O `src/config.py` procura esses dados em `MyDrive/puc_pel_mel_sit/waid` e, se não achar, em `MyDrive/waid`.
2. Coloque este projeto em `MyDrive/puc_pel_mel_sit/mlq` (os notebooks leem o código dessa pasta e gravam nela os resultados).
3. **Notebook 08** (ambiente de CPU): executa o experimento completo em cerca de 2 a 2,5 h. O dicionário `EXECUTAR` (seção 8.2) liga ou desliga cada parte; uma parte desligada usa os CSVs já gravados em `results/kernel/`.
4. **Notebook 09** (ambiente de CPU): grave a chave de API da IBM Quantum Platform no segredo `IBM_QUANTUM_TOKEN` do Colab (e, se houver, o CRN da instância em `IBM_QUANTUM_INSTANCE`). A chave nunca fica no notebook. As simulações levam cerca de 4 min; o job no hardware tem 60 circuitos × 1.000 shots, mais o tempo de fila. Com `EXECUTAR_HARDWARE = False`, o notebook roda só as simulações.

## Resultados

Resultados oficiais: execução no Colab em 06/12/2026 (notebooks 08 e 09, CPU). A execução fora do Colab em 30/11/2026, com os dados reproduzidos a partir do WAID, deu os mesmos valores até a 3ª casa, exceto nos modos com shots sorteados a partir do kernel com ruído (ver o registro de execução). Tabelas em `results/kernel/`. AUC (área sob a curva ROC: chance de um patch com feição ter escore maior que um patch sem feição) e F1 com corte escolhido nos outros poços; 71 patches, 5 dobras, 3 sementes.

### Modos de execução (8 qubits)

| Modelo | AUC (média ± desvio) | F1 | Δ AUC pareada contra Otsu [IC 95%] | Δ AUC pareada contra RBF [IC 95%] |
|---|---:|---:|---|---|
| SVM, kernel RBF | 0,660 ± 0,011 | 0,844 | −0,27 [−0,40; −0,15] | — |
| Quântico, ideal | 0,682 ± 0,021 | 0,859 | −0,24 [−0,37; −0,12] | +0,033 [0,012; 0,057] |
| Quântico, shots | 0,681 ± 0,021 | 0,850 | −0,25 [−0,37; −0,13] | +0,024 [−0,001; 0,053] |
| Quântico, ruído (p2 = 0,01) | 0,684 ± 0,023 | 0,853 | −0,24 [−0,36; −0,12] | +0,035 [0,011; 0,065] |
| Quântico, ruído e shots | 0,687 ± 0,034 | 0,847 | −0,24 [−0,37; −0,12] | +0,030 [−0,006; 0,068] |
| Otsu / CNN rasa / U-Net (projeto base) | 0,93 / 0,80 / 0,81 | — | — | — |

- **Quântico × RBF:** diferença de +0,010 a +0,030 nas 3 sementes (média 0,022; desvio 0,010). Pela regra de leitura do projeto base (diferença maior que 1 desvio e mesmo sinal em 4 de 5 poços), **sem efeito detectável**: o coala88 tem sinal contrário (0,455 × 0,500), e o tatu22 não tem patch "sem feição".
- **Modos:** não foi detectada diferença entre ideal, shots, ruído e ruído com shots.
- **Contra o projeto base:** todos os SVMs ficaram abaixo do Otsu e da U-Net (diferença pareada contra a U-Net de −0,12, IC de −0,24 a −0,01).

### Nível de ruído (8 qubits, modo com ruído)

| p2 | AUC | Desvio do kernel fora da diagonal | Acurácia de treino |
|---:|---:|---:|---:|
| 0 (ideal) | 0,682 ± 0,021 | 0,265 | 0,94 |
| 0,003 | 0,682 ± 0,023 | 0,247 | 0,94 |
| 0,01 | 0,684 ± 0,023 | 0,209 | 0,93 |
| 0,03 | 0,703 ± 0,028 | 0,133 | 0,92 |
| 0,1 | 0,835 ± 0,011 | 0,031 | 0,81 |

Com p2 = 0,1, o kernel se concentra e a AUC sobe. Conferências no modo ideal: C menor (0,3 a 0,01) deu AUC de 0,684 a 0,707; escala angular menor (0,4 a 0,1) deu 0,585 a 0,540; gamma do RBF menor (×0,3 a ×0,03) deu 0,584 a 0,544. Nenhuma das duas hipóteses (mais regularização; kernel mais largo) explica o ganho. Por poço, o ganho foi menor: antilope25 0,80 → 0,91; antilope37 0,90 → 0,93; coala88 0,46 → 0,59; botorosa47 0,92 → 0,78. Com 1.000 shots, a AUC caiu para **0,710 ± 0,047**. No swap test, o erro de amostragem de cada valor do kernel é 2·√(P0 (1 − P0) / 1.000) ≈ 0,032 (P0 ≈ 0,52), do mesmo tamanho do desvio do kernel concentrado (0,031). O ganho não resiste à medição finita, como prevê a concentração exponencial (ref. Q3).

### Número de qubits (modo ideal)

| Qubits | AUC quântico | AUC RBF | Kernel quântico: média / desvio fora da diagonal | Tempo por dobra |
|---:|---:|---:|---|---:|
| 4 | 0,604 ± 0,038 | 0,630 ± 0,047 | 0,48 / 0,30 | 0,6 s |
| 8 | 0,682 ± 0,021 | 0,660 ± 0,011 | 0,29 / 0,27 | 4,5 s |
| 12 | 0,726 ± 0,025 | 0,674 ± 0,032 | 0,19 / 0,23 | 145,9 s |

### Custo por dobra (8 qubits)

| Modo | Circuitos simulados | Circuitos que um hardware rodaria | Tempo (2 CPUs) |
|---|---:|---:|---:|
| Ideal | 22.740 | 22.740 (inversão, 8 qubits) | 4,5 s |
| Shots (1.000) | 22.740 | 22.740 × 1.000 medições | 11,6 s |
| Ruído | 214 estados | 22.940 (swap test, 17 qubits) | 109,5 s |

### Execução em hardware IBM (notebook 09)

60 pares de patches da dobra antilope25 (semente 0), escolhidos em 6 faixas do kernel ideal; 1.000 shots; um só job no `ibm_kingston` (IBM Heron r2, 156 qubits), em 06/12/2026. Circuito transpilado: 14 portas de 2 qubits e profundidade 53. Tempo total do job com a fila: 18 min (job `dcasu1a47qes73blm5pg`). Arquivos em `results/hardware/`.

| Execução (mesmos 60 pares) | Erro médio × ideal | Erro absoluto médio | Correlação | Inclinação da reta (medido × ideal) |
|---|---:|---:|---:|---:|
| Simulador, 1.000 shots | −0,001 | 0,008 | 0,999 | — |
| Despolarização p2 = 0,003 | −0,018 | 0,018 | 1,000 | 0,93 |
| Modelo calibrado do Heron (`FakeFez`) | −0,023 | 0,024 | 0,999 | 0,91 |
| **Hardware IBM (`ibm_kingston`)** | **−0,045** | **0,047** | **0,996** | **0,83** |
| Despolarização p2 = 0,01 | −0,054 | 0,055 | 0,999 | 0,80 |

- O hardware encolheu o kernel (inclinação 0,83), mas manteve a ordem dos pares (correlação 0,996).
- O processador real ficou mais ruidoso que o modelo calibrado (0,91) e perto da despolarização com p2 = 0,01, nível do experimento principal, em que a AUC não mudou (decisão Q6).
- O modelo calibrado não inclui todos os efeitos de um processador real (por exemplo, *crosstalk* e variação da calibração ao longo do dia); ele foi calibrado para o `ibm_fez`, e o job rodou no `ibm_kingston`, ambos Heron r2.

### Tempos de execução (por dobra, Colab em CPU, sem GPU)

| Execução | Tempo | Circuitos |
|---|---:|---:|
| Kernel RBF (clássico) | 4 ms | — |
| Quântico ideal, 8 qubits | 4,5 s | 22.740 |
| Quântico com 1.000 shots | 11,6 s | 22.740 |
| Quântico com ruído (estados ρ, Tr(ρρ)) | 109,5 s | 214 estados |
| Ruído pelo circuito de inversão (0,44 s por par fora do Colab) | ≈ 2,8 h fora do Colab; ≈ 6 h no Colab (estimado) | 22.940 |
| Quântico ideal, 12 qubits | 145,9 s | 22.740 |
| Quântico ideal, N = 800 patches de treino | 68,6 s | 330.960 |

O kernel quântico simulado custa cerca de 1.000 vezes o RBF no modo ideal e cerca de 27.000 vezes com ruído.

### Treino: épocas, perda e curvas

O SVM não treina por épocas: resolve um problema de otimização convexo uma vez, sem taxa de aprendizado. Por isso, não há curva de perda por época (ela existiria em um VQC). As curvas equivalentes estão em `results/kernel/fig_curva_aprendizado.png` e `fig_curva_validacao.png`. A perda é a perda *hinge*, que o SVM minimiza. "Treino" é medido contra o pseudo-rótulo; "teste", contra as anotações.

- **Curva de aprendizado (N = 50 a 800):** AUC de treino perto de 0,98; AUC de teste entre 0,63 e 0,68, sem melhora com N; perda de teste sobe de 1,0 para 1,2. O modelo aprende o pseudo-rótulo, mas isso não transfere para as anotações.
- **Curva de validação (C = 0,01 a 30):** perda de treino cai com C; perda de teste mínima perto de C = 0,1 (sobreajuste acima disso); AUC de teste entre 0,68 e 0,72. A curva usa o teste só como diagnóstico: C = 1 foi fixado antes (padrão da Aula 05).

### Diagrama do circuito parametrizado

`docs/figuras/circuito_fidelidade_8q.png` (8 qubits: 44 portas, 14 CNOT, profundidade 30) e `circuito_fidelidade_2q.png`. Os parâmetros do circuito são os dados de entrada (ângulos), não pesos treinados.

## O que o trabalho demonstra

1. A adaptação do projeto base para kernel quântico é reprodutível e usa o mesmo protocolo de avaliação.
2. Com 8 qubits, o kernel quântico empata com um kernel clássico RBF de mesma entrada (0,68 × 0,66; sem efeito pela regra de leitura).
3. Shots (1.000) e ruído até p2 = 0,01 não mudam o resultado: o desvio do kernel (0,21 a 0,27) fica bem acima do erro de 1.000 shots (≤ 0,016).
4. Com ruído forte (p2 = 0,1), o kernel se concentra (desvio 0,031), e o ganho do kernel exato some com shots (0,835 → 0,710): a concentração exponencial aparece na prática.
5. O custo foi medido: cerca de 1.000 vezes o RBF no modo ideal e 27.000 vezes com ruído.
6. O limite de desempenho vem da entrada reduzida: os dois kernels ficam abaixo do Otsu e da U-Net.

## O que o trabalho não afirma

- Vantagem quântica: um kernel clássico com a mesma entrada empatou.
- Que o ruído ajuda: o ganho do kernel exato com p2 = 0,1 não tem explicação e some com shots.
- Classificação em hardware real: no processador IBM rodaram só 60 pares de uma dobra; a classificação completa rodou em simulador.
- Verdade geológica: anotações de uma só pessoa, sem especialista; avaliação parcialmente circular.
- Segmentação: o modelo classifica patches, não pixels.
- Generalização ampla: 5 poços; tatu22 sem patch negativo; coala88 com 2.

## Próximos passos (trabalho futuro)

1. Classificação completa em hardware IBM, com mitigação de erro de leitura, e comparação com a simulação ruidosa.
2. Entradas mais próximas do sinal anotado (quantis, fração escura), em vez da PCA de médias.
3. Kernels menos sujeitos à concentração: kernel quântico projetado, largura ajustada, alinhamento de kernel.
4. VQC ou QCNN no mesmo protocolo, com custo por época e curvas de perda.
5. Validação aninhada para escolher C e escala sem usar o teste.
6. Investigar o ganho de p2 = 0,1 no kernel exato (escala dos escores entre dobras, ordem dos qubits na cadeia).
7. Mais anotações, negativos no tatu22 e revisão por especialista.

## Apresentação

Apresentação em PowerPoint (`docs/ELE2760_apresentacao.pptx`), no modelo das apresentações da disciplina: slides para 10 minutos e um apêndice de slides de apoio, com texto de fala e tempo nas notas de cada slide. Como no projeto base, o arquivo fica fora do Git (regra no `.gitignore`), porque a capa tem dados pessoais.

## Registro de incertezas

Mesmos graus do projeto base: **alta** (medido e conferido), **média** (medido, com limites), **baixa** (escolha do autor, hipótese ou amostra pequena) e **não explicada**.

| Nº | Afirmação | Evidência | Confiança | Estado |
|---|---|---|---|---|
| UQ1 | O modo com ruído Tr(ρ(x) ρ(y)) representa o circuito de inversão com ruído | Diferença menor que 0,003 em 5 pares | média (amostra pequena) | aberto |
| UQ2 | Kernel quântico e RBF não se separam com 8 qubits | Diferença de +0,022 nas 3 sementes, IC pareado sem o zero, mas fora da regra de leitura | média | declarado |
| UQ3 | Shots e ruído até p2 = 0,01 não mudam o resultado | 4 modos entre 0,681 e 0,684; desvio do kernel (0,21 a 0,27) muito maior que o erro de 1.000 shots (≤ 0,016) | média | declarado |
| UQ4 | O ruído forte (p2 = 0,1) melhora a classificação | AUC 0,835 com o kernel exato; duas hipóteses descartadas; ganho por poço menor e com sinal misto; com 1.000 shots, 0,710 | não explicada (kernel exato); o ganho some com shots | aberto |
| UQ5 | O limite vem da entrada reduzida, e não do kernel | Os dois kernels melhoram com mais componentes e ficam abaixo do Otsu | média | aberto |
| UQ6 | O modelo de ruído representa um processador real | Despolarização simples, sem erro de leitura, crosstalk nem compilação; no hardware IBM, 60 pares encolheram como a despolarização com p2 ≈ 0,01 (inclinação 0,83 × 0,80) | média (60 pares, uma dobra) | declarado |
| UQ7 | O pseudo-rótulo por mediana da fração escura é um bom alvo | Herda a circularidade U9 do projeto base | baixa | declarado |

## Referências especializadas

Referências do projeto base: ver o README de `puc_pel_mel_sit_ele2346`.

- **Q1.** HAVLÍČEK, V. et al. *Supervised learning with quantum-enhanced feature spaces*. Nature, v. 567, p. 209–212, 2019. Kernel quântico e SVM.
- **Q2.** SCHULD, M.; KILLORAN, N. *Quantum machine learning in feature Hilbert spaces*. Physical Review Letters, v. 122, 040504, 2019. Estados quânticos como mapa de características.
- **Q3.** THANASILP, S. et al. *Exponential concentration in quantum kernel methods*. Nature Communications, v. 15, 5200, 2024. <https://doi.org/10.1038/s41467-024-49287-w>. Concentração do kernel por expressividade, emaranhamento, medição global e ruído.
- **Q4.** Medianas do processador IBM Heron r2 `ibm_fez` (erro de porta de 2 qubits ≈ 2,7 × 10⁻³; de 1 qubit ≈ 2,7 × 10⁻⁴), em HASSAN, M. R.; KAABOUCH, N., arXiv:2602.21253, 2026. <https://arxiv.org/abs/2602.21253>.
- **Q5.** Erro mediano de porta de 2 qubits de cerca de 2% nos processadores IBM Eagle e de cerca de 0,35% nos Heron, em HARPER, R. et al., arXiv:2504.07258, 2025. <https://arxiv.org/abs/2504.07258>.
- **Q6.** Material da disciplina ELE2760: ementa; Aula 05 (*Kernels Quânticos, QSVMs e Modelos Variacionais* e `exercicios_kernels_quanticos_pennylane.ipynb`); Aula 06 (`swap_test.ipynb`).
- **Q7.** BERGHOLM, V. et al. *PennyLane: automatic differentiation of hybrid quantum-classical computations*. arXiv:1811.04968, 2018.

## Uso de ferramentas de IA

Assistente de IA usado para apoio ao código e à revisão do texto. Decisões, experimentos e conclusões são do autor.

## Licenças e atribuição

- Código deste repositório: [Apache License 2.0](LICENSE). Avisos em [NOTICE](NOTICE).
- Anotações (`data/annotations/`): [CC BY 4.0](data/annotations/LICENCA.md).
- Dados: WAID/PETROBRAS, licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Os dados originais pertencem à PETROBRAS e devem ser citados conforme o repositório oficial.

## Registro de execução

### 30/11/2026

1. Repositório montado a partir do projeto base, sem alteração no projeto base.
2. Pré-processamento do projeto base (D1 a D4) reproduzido fora do Colab a partir do WAID: 3.465 patches válidos. A fração escura de Otsu por patch ficou igual à de `patches_fracao_escura.csv` (diferença máxima de 4,3 × 10⁻⁵, por linhas trocadas nas fronteiras entre subarquivos).
3. Tempo medido fora do Colab (2 CPUs), dobra com 200 patches de treino e 15 de teste: ideal 2,4 s; shots 5,8 s; estados ruidosos 47 s (215 circuitos no `default.mixed`).
4. Circuito de inversão com ruído no `default.mixed`: 0,44 s por par (8 qubits). Motivo da decisão Q6 (kernel por Tr(ρ(x) ρ(y))).
5. Experimento principal executado (3 sementes × 5 poços; RBF e 4 modos): `kernel_escores.csv`, `kernel_custos.csv`, `kernel_patches.csv`.
6. Varreduras executadas: ruído (p2 = 0,003, 0,03 e 0,1) e qubits (4 e 12): `ruido_*.csv` e `qubits_*.csv`.
7. Conferências do ruído forte executadas: C (`C_escores.csv`), largura do kernel (`largura_escores.csv`) e p2 = 0,1 com shots (`ruido01_shots_*.csv`).
8. Estrutura do artigo montada no modelo SBC (6 páginas).

### 01/12/2026

1. Perda *hinge* e AUC de treino passaram a ser registradas em cada dobra (`experimento.py`).
2. Curva de aprendizado (N = 50 a 800) e curva de validação (C = 0,01 a 30) executadas no modo ideal, 3 sementes × 5 poços: `curva_*.csv`, `validacao_*.csv` e figuras.
3. Tempo do RBF + SVM medido à parte: 0,9 ms do kernel e 1,6 ms do SVM por dobra.
4. Diagramas do circuito de fidelidade (2 e 8 qubits) gerados em `docs/figuras/`.
5. Apresentação montada, com slides apresentados, apêndice de referência e texto de fala.

### 06/12/2026

1. Pasta `Meu Drive/puc_pel_mel_sit/mlq` definida como fonte do projeto (decisão Q8 revista). `src/config.py` passou a apontar para ela e para os dados do projeto base em `puc_pel_mel_sit/waid`.
2. Notebook 08 ajustado para rodar a partir do Drive, com o dicionário `EXECUTAR` por parte.
3. Notebook 09 e `src/quantum/hardware.py` criados: o circuito do PennyLane é exportado em OpenQASM 2.0 e executado pelo Qiskit (SamplerV2). Conferência: em 5 pares, a probabilidade do circuito convertido é igual à do PennyLane até a 6ª casa decimal.
4. Teste do notebook 09 no Colab, sem hardware (60 pares, 1.000 shots): erro médio contra o kernel ideal de −0,001 com shots, −0,018 com despolarização p2 = 0,003, −0,054 com p2 = 0,01 e −0,026 com o modelo calibrado do IBM Heron (`FakeFez`); correlação de pelo menos 0,998 em todos. Circuito transpilado para o `ibm_fez`: 14 portas CZ e profundidade 54.
5. Decisões Q3, Q4 e Q8 revistas e registradas; PyTorch fora do trabalho (SVM do scikit-learn).
6. Notebook 00 reescrito: a versão herdada do projeto base criava pastas em `MyDrive/waid` (caminho antigo). A versão nova só lê e confere o ambiente e os dados. Notebook 00 executado no Colab: Python 3.13.18, PennyLane 0.45.1, Qiskit 2.6.3; dados completos.
7. Notebook 08 em execução no Colab (CPU). Seção 8.5 concluída: AUC igual à execução local até a 3ª casa em RBF, ideal, shots e ruído; no modo ruído e shots, 0,687 ± 0,034 (local: 0,684 ± 0,031), porque o sorteio das medições parte de valores do kernel que diferem na 4ª casa. Tempo por dobra no Colab: 4 ms (RBF), 4,5 s (ideal), 11,6 s (shots), 109,5 s (ruído).
8. Notebook 09 executado no Colab. O job rodou no `ibm_kingston` pela conta do autor na IBM Quantum Platform. Resultados na seção "Execução em hardware IBM".
9. Artigo atualizado com o teste em hardware (Método, Resultados, Discussão, Limitações, Conclusão e resumos): a Tabela 2 (número de qubits) virou uma frase com os mesmos números. Apresentação atualizada (slide 9 e conclusões).
10. Notebook 08 concluído no Colab às 20h52 (cerca de 4 h 30 min em sequência).
11. Números finais definidos pelas execuções no Colab (README, artigo e apresentação), inclusive os tempos: 4 ms (RBF), 4,5 s (ideal), 11,6 s (shots), 109,5 s (ruído), 145,9 s (12 qubits) e 68,6 s (N = 800) por dobra. Curva de validação ampliada no Colab para C de 0,01 a 30: perda de teste mínima em C = 0,1.

## Autor

**Jorge Alberto Avelino de Souza** – Mestrado em Engenharia Elétrica, PUC-Rio
Disciplina: ELE2760 – Machine Learning Quântico
Professor: Prof. Dr. Leonardo Forero Mendoza
Orientador: Prof. Dr. Marco Aurélio Cavalcanti Pacheco
