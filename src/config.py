"""Caminhos e constantes compartilhados pelos notebooks (evita repetir definições)."""

import os

# Pasta deste projeto no Drive (fonte da carga final no GitHub); os resultados são gravados nela
RAIZ_PROJETO = "/content/drive/MyDrive/puc_pel_mel_sit/mlq"

# Pasta dos dados processados pelo projeto base (a primeira que tiver data/processed/npy)
_CANDIDATAS = ["/content/drive/MyDrive/puc_pel_mel_sit/waid", "/content/drive/MyDrive/waid"]
RAIZ = next((c for c in _CANDIDATAS if os.path.isdir(f"{c}/data/processed/npy")), _CANDIDATAS[0])

POCOS = ["antilope25", "antilope37", "botorosa47", "coala88", "tatu22"]

IMG_DIR = f"{RAIZ}/data/raw/img"
BSC_DIR = f"{RAIZ}/data/raw/bsc"
PNG_DIR = f"{RAIZ}/data/processed/png"
NPY_DIR = f"{RAIZ}/data/processed/npy"
CARAC_DIR = f"{RAIZ}/data/processed/caracterizacao"
ANOT_DIR = f"{RAIZ}/data/annotations"
RES_DIR = f"{RAIZ_PROJETO}/results"

# Decisão D4: patches de 256 linhas, com as 180 colunas
ALTURA_PATCH = 256
