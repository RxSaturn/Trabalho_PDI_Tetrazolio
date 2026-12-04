# Open Laboratory Dataset — *Phaseolus vulgaris* L. Tetrazolium Test (`N = 325`)

Este diretório contém o conjunto público de fotografias laboratoriais reais (`data/raw/`) e o gabarito histológico auditado por especialista (`data/processed/`) utilizado no capítulo de livro submetido à **Jornada Científica 2026 — IFMG Campus Bambuí**.

## Protocolo de Preparo e Captura
- **Espécie:** Feijão comum (*Phaseolus vulgaris* L.).
- **Coloração bioquímica:** Cloreto de 2,3,5-trifenil-tetrazólio (TTC), conforme Bhering *et al.* (1999) e critérios histológicos de França-Neto e Krzyzanowski (2018, Embrapa Documentos 406).
- **Aquisição óptica:** Smartphone comercial em bancada de madeira sobre folha branca A4 sob iluminação ambiente de laboratório (sem caixa de luz controlada ou calibrador colorimétrico dedicado).
- **Licença dos dados e imagens:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — consulte `DATA_LICENSE.md` na raiz do repositório.

## Inventário das Imagens (`data/raw/`)

| Arquivo Público | Arquivo Original | Partição | Resolução (px) | Luminância do Papel ($L^*_{\text{papel}}$) | Sementes (Isoladas / Pares) | Fileiras |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `Foto_1_Lote_A.jpg` | `20261119_213400.jpg` | Validação em Escala de Lote Auditada | `1024 × 576` | Ambiente padrão | 130 (109 / 21) | 8 |
| `Foto_2_Piloto_L194.jpg` | `20261120_133708.jpg` | Piloto de Calibração e Repetibilidade | `576 × 1024` | `194` (escala 0–255) | 31 (31 / 0) | 8 |
| `Foto_3_Lote_B.jpg` | `20261120_180719.jpg` | Validação em Escala de Lote Auditada | `1024 × 576` | Ambiente padrão | 133 (115 / 18) | 8 |
| `Foto_4_Piloto_L216.jpg` | `20261120_180833.jpg` | Piloto de Calibração e Repetibilidade | `576 × 1024` | `216` (escala 0–255) | 31 (31 / 0) | 8 |

## Arquivos Processados (`data/processed/`)
- `ground_truth_feijao_completo_325.csv`: Tabela com todas as 325 sementes indexadas em grade retificada (`S001..S133`), descritores geométricos e fotométricos extraídos pelo PDI Clássico v3 e gabarito histológico auditado (`classe_tz`, `viavel`, `vigor`, `dano_DM`, `dano_DU`, `dano_DP`, `dano_determinante_6_8`).
- `56_Fernandes_GRAFICO_1.xlsx`: Planilha editável com as abas `Diagnostico_Lotes`, `Curva_ROC` (com cálculo trapezoidal nativo por `SUMPRODUCT`) e `Matrizes_Confusao`, sincronizada às Tabelas 2 e 3 do capítulo.
