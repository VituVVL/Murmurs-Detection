# Murmurs Detection

Projeto de Machine Learning II (FCUP, 2026/2027): deteção de sopros cardíacos (*Present* / *Unknown* / *Absent*)
no dataset [CirCor DigiScope](https://physionet.org/content/circor-heart-sound/1.0.3/).

**Grupo:** Victor Vargas, Rodrigo, Marvin

O que foi feito, as decisões tomadas, as limitações e o trabalho futuro estão em [`PROGRESSO.md`](PROGRESSO.md).

## Estrutura

```
Arquivos/    guião do projeto e anotações da aula
data/        dataset CirCor em data/circor/ (não vai para o git) e split.csv (vai)
notebooks/   01 exploração, 02 pré-processamento, 03 CNN, 04 RNN, 05 seeds e agregação, 06 variantes,
             07 robustez e tentativas de melhoria
src/         código partilhado (dados, features, modelos, treino, métrica) e os scripts finais
results/     figuras, tabelas e matrizes de confusão
runs/        pesos/probabilidades das corridas (gerado pelos scripts, não vai para o git)
```

## Notebooks

Contam o percurso por ordem; cada um termina com um link para o seguinte. O código está escondido por defeito
(clicar na célula para o ver).

| Notebook | Pergunta | Conclusão |
|---|---|---|
| [01 Exploração](notebooks/01_exploracao_dados.ipynb) | Como são os dados? | 74% *Absent*, 19% *Present*, 7% *Unknown*; prever sempre *Present* dá WA 0.499 (o mínimo a bater); o *Unknown* parece ser gravação de má qualidade; gravações de 5 a 64 s. |
| [02 Pré-processamento](notebooks/02_preprocessamento.ipynb) | Que entradas dar às redes? | Janelas de 5 s; log-mel 64×313 para a CNN e MFCC 313×13 para a RNN, normalizados com as estatísticas do treino. |
| [03 CNN](notebooks/03_cnn.ipynb) | Uma CNN passa a referência? | Sim (0.759 numa seed), mas a WA da validação salta entre 0.34 e 0.76 de época para época: com uma seed não dá para comparar variantes. |
| [04 RNN](notebooks/04_rnn.ipynb) | E uma RNN? | GRU bidirecional: 0.693 numa seed; o erro principal é dar *Unknown* a *Absent*, por causa da regra de agregação. |
| [05 Seeds e agregação](notebooks/05_seeds_agregacao.ipynb) | Como comparar com justiça? | 5 seeds; escolher a época e medir nos mesmos pacientes inflaciona a WA 0.03–0.05; pesos 5/3/1 são a maior melhoria; regra `mean`, época pela menor loss. CNN 0.744, RNN 0.760. |
| [06 Variantes](notebooks/06_variantes.ipynb) | Alguma variante é melhor? | Nenhuma das 7 (SpecAugment, LSTM, deltas, log-mel na RNN...). Configuração final fixada: RNN. |
| [07 Robustez e melhorias](notebooks/07_robustez_e_melhorias.ipynb) | Quanto vale e dá para melhorar? | **Resultado final por validação cruzada: RNN 0.768 ± 0.023, CNN 0.742 ± 0.022** (secção 0, com as matrizes); ao nível do PhysioNet 2022; nenhuma das tentativas de melhoria passou a regra fixada antes. |

## Reproduzir os resultados finais

Precisa do dataset em `data/circor/` e, para o bónus, dos dados sem rótulo em `data/CirCor_test_students/test_data/`.
Corre em CPU, mas é muito mais rápido com uma GPU NVIDIA (`uv sync` instala o torch com CUDA). Tempos numa RTX 5060.
As features são calculadas na primeira corrida e guardadas em `data/cache/`.

```bash
uv sync
# 1. Configurações candidatas, 5 seeds na divisão 70/15/15 (análise nos notebooks 05 e 06)
uv run python -m src.run_seeds --exp cnn_wmetric rnn_wmetric --seeds 42 1 2 3 4
# 2. Regra de agregação por paciente com a mesma época (só validação) -> results/regras_agregacao.csv
uv run python -m src.compare_rules
# 3. Avaliação final: validação cruzada 5 folds nos 942 pacientes, CNN e RNN, 3 seeds (~45 min)
#    -> results/cv_resultados.csv, cv_por_fold.csv, cv_matriz_<modelo>.csv
uv run python -m src.run_cv
# 4. Bónus: ensemble de 15 RNN (5 folds x 3 seeds) -> PL2_G05_test_results.csv (~12 min)
uv run python -m src.run_bonus
```

Robustez e tentativas de melhoria (notebook 07; nenhuma mudou a configuração final):

```bash
uv run python -m src.run_cv --seeds 42 1 2 3 4   # 5 seeds; sobrescreve results/cv_*.csv (cv5seeds_* é uma cópia)
uv run python -m src.run_cv --cv-dir runs/cv2 --bonus --exp rnn_wmetric rnn_lr3e4 rnn_drop5 rnn_wd1e3 rnn_l3 \
    rnn_fmax2k rnn_w10 rnn_frac25 rnn_frac50 rnn_frac75 rnn_none rnn_os rnn_cwos --seeds 42 1 2
uv run python -m src.run_cv --cv-dir runs/cv2 --exp cnn_none cnn_cwos --seeds 42 1 2   # e cnn_os --seeds 42
uv run python -m src.stacking --seeds 42 1 2 3 4                    # modelo de segundo nível por paciente
uv run python -m src.classic_baseline                                # modelo clássico, sem redes
```

Configuração final: RNN (GRU bidirecional sobre MFCC de janelas de 5 s), pesos de classe 5/3/1 (os da métrica),
época pela menor loss da validação, previsão por paciente pela média das probabilidades das suas gravações (`mean`).
Os scripts saltam os treinos que já existem em `runs/`; `--report` (em `run_cv`) e `--predict-only` (em `run_bonus`)
só refazem as tabelas/o CSV.

## Ambiente

O ambiente é gerido com o [uv](https://docs.astral.sh/uv/getting-started/installation/).
As bibliotecas estão no `pyproject.toml` e as versões exatas no `uv.lock`.

```bash
uv sync                 # cria/atualiza a .venv; correr depois de cada git pull
uv add <biblioteca>     # adicionar uma biblioteca (fazer commit do pyproject.toml e uv.lock)
uv run python script.py # correr um script com o ambiente do projeto
```

No PyCharm, escolher `.venv` como interpretador (normalmente é detetado sozinho).

## Dados

Colocar o dataset em `data/circor/` (a pasta com `training_data/` e `training_data.csv`).
A divisão treino/validação/teste por paciente já está em `data/split.csv`. **Não a gerar de novo.**

Nos notebooks, para usar o código de `src/`:

```python
import sys; sys.path.append("..")
from src.data import load_recordings, load_split, load_audio
from src.metrics import weighted_accuracy, confusion_matrix
from src.features import build_features, fit_standardizer, standardize   # pré-processamento (notebook 02)
from src.training import fit, predict_proba, patient_predictions, log_experiment   # treino e registo (notebook 03)
```
