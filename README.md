# Avaliação de Métodos de Visão Computacional para Análise de Viabilidade em Sementes: Estudo em Feijão Comum

### *Deterministic Classical Digital Image Processing for Common Bean (Phaseolus vulgaris L.) Tetrazolium Seed Viability & Vigor Analysis*

[![Python 3](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.11%2B-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Open Dataset](https://img.shields.io/badge/Open%20Dataset-N%20%3D%20325%20Seeds-2E7D32)](data/README.md)
[![CPU Only](https://img.shields.io/badge/CPU--Only-~11.85%20ms%2Fseed-F57C00)](src/run_benchmark.py)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Dataset License: CC BY 4.0](https://img.shields.io/badge/Dataset%20License-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

Repositório oficial de reprodutibilidade aberta do capítulo de livro submetido à **Jornada Científica 2026 (XVIII Semana de Ciência e Tecnologia — IFMG Campus Bambuí, Trabalho nº 56)**.

---

## Vitrine Visual e Resumo Executivo

A avaliação manual do **teste bioquímico de tetrazólio (TTC)** em sementes demanda tempo elevado e está sujeita à variabilidade entre analistas, enquanto classificadores baseados em *Deep Learning* exigem grandes bases rotuladas, GPUs dedicadas e operam como caixas-pretas difíceis de auditar frente às normas oficiais (Embrapa Documentos 406 / MAPA RAS).

Este projeto demonstra que um fluxo **100% determinístico em Processamento Digital de Imagens (PDI) clássico** — rodando exclusivamente em CPU convencional sobre fotografias reais capturadas por smartphone em bancada A4 — alcança **99,08% de acurácia em viabilidade (AUC = 0,9790; κ = 0,9624)**, **98,46% em vigor (κ = 0,9404)** e **100% de repetibilidade** sob variação de iluminação, em **~0,96 s por folha (~11,85 ms/semente)**.

![Figura 1 — Mapas de veredito semáforo gerados pelo PDI Clássico v3](results/figures/figura_1_vereditos_semaforo.jpg)

---

## Arquitetura Matemática (5 Estágios Determinísticos)

```mermaid
flowchart LR
    A["1. Isolamento A4<br/>(CIELAB/HSV + Abertura 9x9<br/>+ minAreaRect + Erosão Seletiva)"]
    B["2. Fotometria sRGB Linear<br/>(Bilateral + IEC 61966-2-1<br/>+ Flat-Fielding Multiplicativo)"]
    C["3. Segmentação & Morfologia<br/>(ΔC/Z_C CIELAB + White Top-Hat 9x9<br/>+ Black-Hat Focal 5x5)"]
    D["4. Pares & Grade Retificada<br/>(Watershed Restrito EDT/BH<br/>+ Emparelhamento 1-NN + 8 Fileiras)"]
    E["5. Árvore Histológica v3<br/>(Solidez Green + Y_det por Folha<br/>+ Classes Embrapa 1 a 8)"]
    A --> B --> C --> D --> E
```

---

## Dataset Aberto (`data/raw/` & `data/processed/`)

As **4 fotografias reais de laboratório** (capturadas por smartphone sobre folha A4 sem caixa de luz controlada) e o **gabarito histológico completo auditado por especialista (`N = 325` sementes)** estão disponibilizados publicamente sob licença **CC BY 4.0**. Consulte [`data/README.md`](data/README.md) para detalhes do protocolo.

| Arquivo em `data/raw/` | Partição Experimental | Resolução (px) | Iluminação ($L^*_{\text{papel}}$) | Sementes (Isol. / Pares) | Tempo CPU (ms/img) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Foto_1_Lote_A.jpg` | Validação em Escala de Lote Auditada | `1024 × 576` | Ambiente padrão | 130 (109 / 21) | 1.331,5 |
| `Foto_2_Piloto_L194.jpg` | Piloto de Calibração e Repetibilidade | `576 × 1024` | `194` | 31 (31 / 0) | 584,0 |
| `Foto_3_Lote_B.jpg` | Validação em Escala de Lote Auditada | `1024 × 576` | Ambiente padrão | 133 (115 / 18) | 1.343,5 |
| `Foto_4_Piloto_L216.jpg` | Piloto de Calibração e Repetibilidade | `576 × 1024` | `216` | 31 (31 / 0) | 591,4 |
| **Total / Média** | **4 fotografias (32 fileiras)** | — | — | **325 (286 / 39)** | **962,6 (11,85 ms/sem.)** |

---

## Resultados Principais

### Viabilidade (Classes 1–5 vs. 6–8) e Vigor (Classes 1–3 vs. 4–8)

| Desfecho / Partição | VP / VN / FP / FN | Acurácia | Sensibilidade | Especificidade | F1-Score | AUC | Kappa ($\kappa$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Viabilidade — Piloto ($n = 62$) | 12 / 50 / 0 / 0 | 100,00% | 100,00% | 100,00% | 1,0000 | 1,0000 | 1,0000 |
| Viabilidade — Lote Auditado ($n = 263$) | 33 / 227 / 1 / 2 | 98,86% | 94,29% | 99,56% | 0,9565 | 0,9716 | 0,9500 |
| **Viabilidade — Global ($N = 325$)** | **45 / 277 / 1 / 2** | **99,08%** | **95,74%** | **99,64%** | **0,9677** | **0,9790** | **0,9624** |
| Vigor — Piloto ($n = 62$) | 12 / 50 / 0 / 0 | 100,00% | 100,00% | 100,00% | 1,0000 | 1,0000 | 1,0000 |
| Vigor — Lote Auditado ($n = 263$) | 35 / 223 / 2 / 3 | 98,10% | 92,11% | 99,11% | 0,9333 | 0,9532 | 0,9222 |
| **Vigor — Global ($N = 325$)** | **47 / 273 / 2 / 3** | **98,46%** | **94,00%** | **99,27%** | **0,9495** | **0,9645** | **0,9404** |

- **Diagnóstico em Escala de Lote (Humano vs. PDI v3):** desvio de **0,0 p.p.** no Lote A (`88,5%` vs. `88,5%`) e **+0,7 p.p.** no Lote B (`85,0%` vs. `85,7%`), muito abaixo das tolerâncias oficiais da Embrapa Documentos 406 (p. 80).
- **Repetibilidade Fotométrica (Foto 2 vs. Foto 4):** 100% de concordância em contagem e viabilidade ($\kappa = 1,0000$), com $r = 0,9926$ para fração de tecido morto.

![Gráfico 1 — Diagnóstico comparativo por lote e Curvas ROC](results/figures/grafico_1_diagnostico_roc.png)

---

## Reprodutibilidade em 3 Comandos (Quickstart)

```bash
# 1. Clone o repositório
git clone RxSaturn/Trabalho_PDI_Tetrazolio.git && cd Trabalho_PDI_Tetrazolio

# 2. Instale as dependências enxutas (somente CPU)
pip install -r requirements.txt

# 3. Execute o benchmark completo sobre as 325 sementes (< 4 segundos)
python src/run_benchmark.py
```

O comando `src/run_benchmark.py` processa as 4 imagens originais em `data/raw/`, valida contra `data/processed/ground_truth_feijao_completo_325.csv`, recria as figuras em `results/figures/` e imprime no terminal as **Tabelas 1, 2, 3 e 4** idênticas às do capítulo.

---

## Estrutura do Repositório

```text
├── src/
│   ├── pdi_tetrazolio_v3.py         # Núcleo modular do pipeline PDI Clássico v3
│   └── run_benchmark.py             # Ponto de entrada único (reproduz Tabelas 1–4 e figuras)
├── data/
│   ├── README.md                    # Documentação do dataset e protocolo fotográfico
│   ├── raw/                         # 4 fotografias laboratoriais reais (CC BY 4.0)
│   └── processed/                   # Gabarito auditado (325 sementes) + planilha .xlsx
├── results/
│   └── figures/                     # Figura 1 (300 DPI), Gráfico 1 e social_preview.png
├── docs/
│   └── manuscript/                  # Capítulo final submetido (56_Fernandes.pdf)
├── legacy_v1_poster/                # Fase 1 histórica (Pôster XVIII Semana de C&T)
├── CITATION.cff                     # Metadados nativos de citação no GitHub
├── LICENSE                          # Licença MIT (código-fonte)
├── DATA_LICENSE.md                  # Licença CC BY 4.0 (imagens e dados)
└── requirements.txt                 # Dependências Python
```

---

## Duplo Licenciamento

- **Código-fonte (`src/`):** licenciado sob **[MIT License](LICENSE)** — uso, modificação e redistribuição livres com atribuição.
- **Imagens laboratoriais e gabarito (`data/`):** licenciados sob **[Creative Commons Attribution 4.0 International (CC BY 4.0)](DATA_LICENSE.md)** — reutilização livre desde que os autores sejam citados.

---

## Citação Acadêmica (BibTeX)

Você também pode usar o botão nativo **"Cite this repository"** na barra lateral do GitHub (`CITATION.cff`).

```bibtex
@incollection{fernandes2026tetrazolio,
  author    = {Fernandes, Henrique Augusto Gon{\c{c}}alves and Lima, Jo{\~a}o Pedro Rodrigues de and Pimentel, Henrique Evangelista and Dias, Gustavo Silveira and Oliveira, Bruno Alberto Soares},
  title     = {Avalia{\c{c}}{\~a}o de M{\'e}todos de Vis{\~a}o Computacional para An{\'a}lise de Viabilidade em Sementes: Estudo em Feij{\~a}o Comum},
  booktitle = {Jornada Cient{\'i}fica 2026 -- XVIII Semana de Ci{\^e}ncia e Tecnologia do IFMG -- Campus Bambu{\'i}},
  publisher = {Instituto Federal de Educa{\c{c}}{\~a}o, Ci{\^e}ncia e Tecnologia de Minas Gerais (IFMG) -- Campus Bambu{\'i}},
  address   = {Bambu{\'i}, MG},
  year      = {2026}
}
```
