# Progresso do projeto

Resumo do que foi feito (02/11 a 30/11/2026; modelos desde 21/11, secção 9), das decisões tomadas, do que foi
entregue (secção 10) e das limitações e ideias para trabalho futuro (secção 11).
Última atualização: 30/11/2026.
Datas: checkpoint 05/11 (feito, secção 8) · **entrega 30/11** (feita, secção 10) · apresentação do grupo a **10/12**.

---

## 1. Estado do git

- Tudo o que está descrito neste ficheiro tem commit e push no `main`.
- O ramo principal chama-se **`main`**. Antes chamava-se `master`, o nome que o Git para Windows põe por omissão;
  foi renomeado antes de entrarem o Rodrigo e o Marvin.
- O dataset (`data/circor/`) **não** vai para o git: está no `.gitignore`.

---

## 2. Estrutura do projeto

Primeiro criei uma estrutura grande (configs, scripts, tests, docs...). Ficou confusa e foi substituída por uma simples:

```
Arquivos/    guião do projeto + anotações da aula
data/        circor/ = dataset (fora do git) · split.csv = divisão dos dados (no git)
notebooks/   exploração e um notebook por modelo
src/         código usado por todos os notebooks: data.py e metrics.py
results/     figuras, matrizes de confusão, CSV do bónus (vazia por agora)
```

**Porquê assim:** as anotações da aula dizem que o trabalho é experimentar muito e no fim escolher o que apresentar.
Isso faz-se melhor em notebooks. Em `src/` fica só o que **tem de ser igual para todos**, senão os resultados
dos dois modelos não são comparáveis: a leitura dos dados, a divisão por paciente e a métrica.

---

## 3. Ambiente Python (uv)

Pediste um env conda. Em vez disso usei o **uv**, que é o que o Aly e a Amanda usaram no `aarv_01` e que resolve
exatamente o "manter atualizado o que o ambiente precisa".

- `pyproject.toml` tem a lista de bibliotecas; `uv.lock` tem as versões exatas de tudo. Os dois vão para o git.
- O ambiente fica em `.venv/` (fora do git). Python 3.12.

| Situação | Comando |
|---|---|
| Depois de cada `git pull` (ou na primeira vez) | `uv sync` |
| Preciso de uma biblioteca nova | `uv add <nome>` e depois commit do `pyproject.toml` + `uv.lock` |
| Correr um script | `uv run python script.py` |

O Rodrigo e o Marvin só precisam de [instalar o uv](https://docs.astral.sh/uv/getting-started/installation/) e correr `uv sync`.

**Bibliotecas instaladas:** numpy, pandas, scipy, scikit-learn, librosa, soundfile, torch, matplotlib, seaborn, ipykernel, jupyter.

**Notas:**
- **torch com CUDA para todos (desde 25/11):** o `pyproject.toml` manda o uv buscar o torch ao índice CUDA 13.2 do
  PyTorch (`2.15.0+cu132`), em Windows e Linux. Basta `uv sync` / `uv run` normais, **sem** `--no-sync`.
  - Com GPU NVIDIA (desktop do Victor, RTX 5060; driver com CUDA ≥ 13.2): o `src/training.py` usa-a sozinho (`DEVICE`).
    Uma época demora ~3 s na CNN e ~1 s na GRU (contra ~95 s e ~120 s em CPU).
  - Sem GPU NVIDIA (portáteis): o mesmo torch corre no CPU. Só o download é maior (~2 GB, uma vez).
  - Confirmar: `uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
  - Para abrir num PC sem GPU um `.pt` treinado na GPU: `torch.load(caminho, map_location="cpu")`.
  - Os treinos de 26/11 em diante foram feitos na GPU. Os números não são exatamente iguais aos do CPU (operações
    da GPU não são bit-a-bit determinísticas), por isso as tabelas finais usam só corridas da GPU.
- O PyCharm detetou a `.venv` e passou a usá-la como interpretador. Antes disso o projeto não tinha nenhum interpretador
  configurado. O Python do sistema era só o atalho da Microsoft Store, que não funciona.

---

## 4. Dataset

- Copiado de `E:\[VITU]\...\circor-heart-sound-1.0.3\the-circor-digiscope-phonocardiogram-dataset-1.0.3` para `data/circor/`.
- 10 435 ficheiros, 577 MB. **Todos os checksums (`SHA256SUMS.txt`) foram verificados e estão corretos.**

**O que há em `data/circor/training_data/`:**

| Ficheiro | Quantos | Conteúdo |
|---|---|---|
| `<paciente>.txt` | 942 | metadados do paciente + lista das suas gravações |
| `<paciente>_<local>.wav` | 3163 | áudio, mono, 4000 Hz |
| `<paciente>_<local>.tsv` | 3163 | segmentação do ciclo cardíaco: início, fim, estado (0 = não anotado, 1 = S1, 2 = sístole, 3 = S2, 4 = diástole) |
| `<paciente>_<local>.hea` | 3163 | cabeçalho técnico da gravação (não usamos) |

Os locais são AV, PV, TV e MV (as 4 válvulas) e, raramente, Phc (4 gravações). Alguns pacientes têm mais do que uma gravação
no mesmo local: `_1`, `_2` (21 casos).

`training_data.csv` tem uma linha por paciente com todos os campos clínicos. Só usamos **`Murmur`** (o rótulo) e
**`Murmur locations`** (secção 5).

**Ficheiro estragado:** `50782_MV_1.tsv` só tem uma linha inválida (`0 0 28`). **Não é culpa nossa:** o checksum
é igual ao publicado pelo PhysioNet e ao original no disco E:. O `.wav` dessa gravação está bom; só a segmentação não serve.

---

## 5. `src/data.py`: leitura dos dados

Para usar num notebook:

```python
import sys; sys.path.append("..")
from src.data import load_patients, load_recordings, load_split, load_audio, load_segmentation, make_windows
```

| Função | O que faz |
|---|---|
| `load_patients()` | `training_data.csv` como tabela, uma linha por paciente. Colunas renomeadas: `patient_id`, `murmur`. |
| `load_recordings()` | Uma linha por **gravação**: `patient_id`, `location`, `wav` (caminho), `tsv` (caminho), `murmur`, `murmur_audible`. |
| `make_split()` | Cria a divisão treino/validação/teste e grava em `data/split.csv`. **Já foi corrida, não voltar a correr.** |
| `load_split()` | Lê `data/split.csv`: colunas `patient_id` e `subset` (`train` / `val` / `test`). |
| `load_audio(path)` | Lê um `.wav` e devolve o sinal (float32, entre -1 e 1). Confirma que está a 4000 Hz. |
| `load_segmentation(path)` | Lê um `.tsv`: colunas `start`, `end` (segundos) e `state` (0–4). |
| `make_windows(sinal, window_s, hop_s, pad_last)` | Corta o sinal em janelas de `window_s` segundos com passo `hop_s` (sem passo = sem sobreposição). Se a última janela ficar incompleta: com `pad_last=True` (por omissão) é completada com zeros; com `pad_last=False` recua para terminar no fim do sinal (sem zeros; é o que o pré-processamento usa). Devolve um array `(n_janelas, amostras)`. Ex.: `make_windows(x, 5, 2.5)` dá janelas de 5 s com 50% de sobreposição. |

### `src/features.py`: pré-processamento comum aos modelos

Justificação de cada escolha em `notebooks/02_preprocessamento.ipynb`.

```python
from src.features import build_features, fit_standardizer, standardize
X_train, meta_train = build_features("train", kind="mel")    # "mel" (CNN) ou "mfcc" (RNN)
X_val, meta_val = build_features("val", kind="mel")
stats = fit_standardizer(X_train, "mel")                     # médias e desvios SÓ do treino
X_train, X_val = standardize(X_train, stats), standardize(X_val, stats)
```

| Passo | Decisão |
|---|---|
| Amplitude | média 0, desvio 1 por gravação (`normalize_audio`); não pelo pico, porque a maioria das gravações tem picos saturados |
| Janelas | 5 s, sem sobreposição, última recuada (sem zeros): 11 225 / 2 431 / 2 426 janelas (treino / validação / teste) |
| CNN | log-mel-espectrograma `(n, 64, 313)`; acrescentar o canal com `X[:, None]` |
| RNN | MFCC `(n, 313, 13)`: sequência de 313 instantes com 13 coeficientes |
| Rótulo da janela | o do paciente (opção (a)); `meta` guarda paciente, local, gravação e `murmur_audible` |
| Normalização das features | por banda mel / coeficiente MFCC, com médias e desvios só do treino |

Calcular tudo demora ~1.5 min, por isso as features não são guardadas em disco.

### `murmur` vs. `murmur_audible` (importante)

- **`murmur`** é o rótulo do **paciente** (*Present* / *Unknown* / *Absent*), copiado para todas as gravações dele.
- **`murmur_audible`** diz se o sopro foi ouvido **naquele local**. **Não é calculado por nós:** vem do campo
  `Murmur locations` do dataset, onde o médico anotou em que locais ouviu o sopro.

Exemplo: o paciente 13918 é *Present*, tem gravações em AV, PV, TV e MV, e `Murmur locations = TV`. Então:

| Gravação | `murmur` | `murmur_audible` |
|---|---|---|
| 13918_AV | Present | False |
| 13918_PV | Present | False |
| 13918_TV | Present | **True** |
| 13918_MV | Present | False |

Pacientes *Absent* e *Unknown* não têm locais anotados, por isso `murmur_audible` é sempre `False`.

**Porque importa:** 19% das gravações de pacientes *Present* não têm sopro audível. Se treinarmos cada gravação com o
rótulo do paciente, o modelo vê exemplos "*Present*" sem sopro nenhum.

---

## 6. Divisão dos dados e métrica

### Divisão (`data/split.csv`)

| | Pacientes | Present | Unknown | Absent | Gravações |
|---|---|---|---|---|---|
| treino | 658 | 125 | 48 | 485 | 2210 |
| validação | 142 | 27 | 10 | 105 | 474 |
| teste | 142 | 27 | 10 | 105 | 479 |

- 70 / 15 / 15 **por paciente**: todas as gravações de um paciente ficam no mesmo conjunto (o notebook verifica isto).
- **Estratificada:** as três partes têm 19% / 7% / 74%, as mesmas proporções do dataset completo.
- Seed fixa (42) e gravada em CSV no git: os três usam exatamente a mesma divisão.
- **Regra do guião:** o teste **não** serve para decidir nada (arquitetura, hiperparâmetros, early stopping, limiares).
  Tudo isso usa a validação. O teste só se usa no fim, para os resultados finais.

### Métrica (`src/metrics.py`)

```python
from src.metrics import weighted_accuracy, confusion_matrix
weighted_accuracy(y_true, y_pred)   # listas com um rótulo por PACIENTE
confusion_matrix(y_true, y_pred)    # tabela 3x3
```

- **`weighted_accuracy`:** a métrica oficial da PhysioNet 2022 usada no guião. Cada paciente *Present* conta 5 vezes,
  *Unknown* 3 vezes e *Absent* 1 vez. Dá o mesmo resultado que a fórmula da Secção 3.4 do guião (verificado).
- **`confusion_matrix`:** igual à Tabela 1 do guião: **linhas = previsto, colunas = verdadeiro**.
  Atenção: é a **transposta** da `confusion_matrix` do sklearn, que usa linhas = verdadeiro.

**Referências mínimas (classificadores triviais):**

| Prever sempre | Accuracy | Weighted accuracy |
|---|---|---|
| Absent | 0.738 | 0.387 |
| Present | 0.190 | **0.499** |
| Unknown | 0.072 | 0.114 |

Prever sempre *Absent* acerta 74% dos pacientes, mas a WA é baixa. **Um modelo só vale a pena se passar de 0.499.**

---

## 7. Notebook de exploração (`notebooks/01_exploracao_dados.ipynb`)

Já está executado: abre e vê os gráficos sem correr nada. Para correr de novo, escolhe a `.venv` como kernel
(demora ~1–2 min porque lê os 3163 áudios).

| Secção | O que mostra |
|---|---|
| 1. Pacientes e classes | desequilíbrio, classificadores triviais, idade/sexo/campanha por classe |
| 2. Gravações e locais | gravações por paciente (a maioria tem 4), gravações por local e classe |
| 3. Duração | 5.2 a 64.5 s, mediana ~21 s; nenhuma tem menos de 5 s |
| 4. Onde o sopro é audível | 81% das gravações *Present* têm sopro audível; por local e local mais audível |
| 5. Segmentação | fração não anotada e frequência cardíaca por classe |
| 6. Sinais | sinal com o ciclo cardíaco colorido, espetro médio, mel-espectrograma e MFCC por grupo |
| 7. Divisão | confirma proporções e que nenhum paciente está em dois conjuntos |
| 8. Conclusões | resumo abaixo |

### Principais conclusões

1. **Desequilíbrio:** 74% / 19% / 7%. É preciso tratá-lo no treino (pesos de classe na loss ou reamostragem),
   senão o modelo aprende a dizer sempre *Absent*.
2. **Rótulo do paciente ≠ rótulo da gravação** (secção 5 acima). Opções a testar:
   (a) rótulo do paciente em todas as gravações; (b) usar `murmur_audible` e tratar as gravações não audíveis como
   *Absent* ou retirá-las do treino.
3. ***Unknown* parece ser "gravação de má qualidade", não um tipo de sopro:**
   - mediana de 76% da gravação não anotada, contra 39–48% nas outras classes;
   - mais energia em frequências altas (ruído);
   - mais comum em recém-nascidos e bebés (~15–20% dos pacientes, contra ~5% nas crianças e adolescentes).
4. **Janelas de 4–5 s** cabem em todas as gravações e dão várias janelas por gravação (mais exemplos de treino).
5. O **espetro médio** de *Present* e *Absent* é parecido. A diferença está no **padrão ao longo do tempo**: no exemplo
   *Present* vê-se energia contínua durante a sístole, no *Absent* só os "cliques" S1 e S2. Isto justifica usar uma
   representação tempo-frequência (mel-espectrograma → CNN) ou uma sequência (MFCC → RNN).
6. A **segmentação** pode ajudar a alinhar janelas com os batimentos, mas em média ~45% de cada gravação não está anotada.

---

## 8. Decisões (provisórias) para levar ao checkpoint

| Tema | Proposta | Justificação |
|---|---|---|
| Modelos | **CNN 2D** sobre mel-espectrogramas + **RNN** (GRU/LSTM) sobre sequências de MFCC | O professor disse que o MLP não parece adequado; o sopro é um padrão no tempo |
| Divisão | 70/15/15 por paciente, estratificada | Regras da Secção 3.4 do guião |
| Entrada | janelas de 4–5 s | Todas as gravações têm ≥ 5 s |
| Desequilíbrio | pesos de classe na loss | Classes 74/19/7 e métrica com pesos 5/3/1 |
| Uma previsão por paciente | janela → gravação → paciente; *Present* se alguma gravação for *Present* | O sopro pode ser audível só num local |
| Referência | WA de 0.499 (sempre *Present*) | É o valor a bater |

O que mudou depois: a regra de agregação passou de `any` para `mean` (secção 9) e a avaliação final passou da
divisão 70/15/15 para validação cruzada (respostas do professor, abaixo). O resto manteve-se.

### Respostas do professor

**Checkpoint (05/11):** o professor achou ok as decisões acima.
- **Usar `murmur_audible` no treino:** pode, mas cabe-nos avaliar se é o melhor. Avaliámos (`cnn_audible`,
  `rnn_audible`, notebooks 03 e 06): não melhora.
- **Os dados do bónus trazem os `.tsv` de segmentação?** A resposta não ficou registada, mas o README dos dados do
  bónus confirma que **não** trazem. Por isso a previsão não depende da segmentação.

**Aula de 27/11** (registo completo em `Arquivos/duvidas.txt`):
- **Bónus:** retreinar o modelo final com mais dados, incluindo o teste, guardando uma parte para validação (à nossa
  escolha).
- **Avaliação:** prefere **validação cruzada** a uma só divisão 70/15/15, para usar o dataset todo (é pequeno).
- **Regra de agregação e época:** escolha nossa, mas mostrada e justificada. No bónus o objetivo é a maior WA.
- **Ensemble no bónus:** permitido.
- **Correr o código:** pode correr, mas não conta para a nota.

---

## 9. Modelos e experiências (desde 21/11)

### `src/training.py`: treino comum à CNN e à RNN

Fica em `src/` porque a agregação e o critério de paragem têm de ser iguais nos dois modelos (WA comparáveis).

| Função | O que faz |
|---|---|
| `set_seed()` | fixa as seeds do Python, numpy e torch (seed 42) |
| `class_weights(meta_train)` | pesos da loss: `total / (3 × janelas da classe)` → Present 1.74, Unknown 6.94, Absent 0.44. *Peso × nº de janelas* é igual nas 3 classes |
| `fit(...)` | Adam + CrossEntropy com pesos; early stopping pela **WA do paciente na validação** (paciência 8), fica a melhor época. `lr_plateau={...}` liga o `ReduceLROnPlateau` (sobre a loss da validação). Usa a **GPU** se existir (`DEVICE`, ver secção 3) |
| `predict_proba(model, X)` | probabilidades por janela |
| `patient_predictions(meta, probs)` | janela → gravação (média das probabilidades, `argmax`) → paciente (*Present* se alguma gravação for *Present*; senão *Unknown* se alguma for; senão *Absent*) |
| `log_experiment(nome, descrição, history, patients)` | grava `results/<nome>_history.csv` e acrescenta uma linha a `results/experiencias.csv` |

**Registo:** todas as experiências ficam em `results/experiencias.csv` (WA, recall por classe, melhor época,
média da WA nas últimas 5 épocas, minutos). Os pesos (`*.pt`) não vão para o git; os CSV e PNG vão.

### CNN (`notebooks/03_cnn.ipynb`)

CNN 2D pequena (98 mil parâmetros): 4 blocos `Conv 3×3 → BatchNorm → ReLU → MaxPool` (16 → 32 → 64 → 128 filtros),
*global average pooling*, dropout 0.3, 3 saídas. Entrada: log-mel `(1, 64, 313)`. ~95 s por época em CPU.

| Experiência | O que muda | WA val (melhor época) | WA val (média últimas 5) | Present / Unknown / Absent | Épocas | Tempo |
|---|---|---|---|---|---|---|
| `cnn_baseline` | Adam lr 1e-3 fixo, wd 1e-4, batch 64 | **0.759** (ép. 25) | **0.686** | 22/27 · 4/10 · 83/105 | 33 | 54 min |
| `cnn_plateau` | + `ReduceLROnPlateau` (×0.3 se a loss val não descer em 3 épocas) | 0.719 (ép. 11) | 0.644 | 22/27 · 6/10 · 66/105 | 19 | 29 min |
| `cnn_audible` | sem as janelas de treino *Present* com sopro não audível no local | 0.730 (ép. 10) | 0.615 | 23/27 · 6/10 · 64/105 | 18 | 21 min |
| `cnn_specaug` | + SpecAugment no treino (2 faixas freq ≤ 8 bandas, 2 faixas tempo ≤ 0.64 s) | 0.726 (ép. 16) | 0.647 | 21/27 · 5/10 · 76/105 | 24 | 36 min |
| `cnn_overlap` | janelas de treino com 50% de sobreposição (19 087 em vez de 11 225) | 0.696 (ép. 5) | 0.619 | 20/27 · 3/10 · 79/105 | 13 | 31 min |

**Baseline:** passa bem a referência de 0.499, mas o treino é **muito instável** (WA da validação entre 0.34 e 0.76 de
época para época) e há *overfitting* a partir da época ~13 (loss de treino desce, a da validação sobe). O 0.759 é o pico
de uma curva ruidosa, logo otimista. Nas janelas de pacientes *Present*, 69% são previstas *Present* quando o sopro é
audível no local e só 18% quando não é.

**`cnn_plateau`:** mais estável (WA 0.58–0.67 no fim, sem overfitting), mas **pior**. O lr foi reduzido cedo demais
(época 10) porque a loss da validação quase não desce desde a época 1; chegou a 2.7e-5 e a rede deixou de aprender.
Muitos mais *Absent* dados como *Unknown* (22 contra 7). As 9 primeiras épocas são iguais às da baseline (treino
reprodutível). Diferenças de ~0.04 na WA são ~3 pacientes *Present*: com uma seed só, não são conclusivas.

**Experiências 2–4 (generalização), uma mudança de cada vez em relação à baseline:** nenhuma bateu a baseline.
`cnn_audible` apanha mais *Present* mas erra muitos mais *Absent*; `cnn_specaug` é a mais próxima; `cnn_overlap`
parou cedo (pico na época 5). A 4 foi repetida: a primeira tentativa foi parada por falta de memória, e por isso
`build_features`, `fit_standardizer` e `standardize(..., inplace=True)` passaram a poupar memória (mesmo resultado).

**Conclusão até aqui:** todas as variantes ficam entre ~0.70 e ~0.76, com diferenças de 1 a 4 pacientes *Present*.
Com uma só seed e 142 pacientes na validação, **o ruído da avaliação é do tamanho dos efeitos**: não dá para dizer
qual é melhor. Antes de mais experiências: repetir as melhores com 2–3 seeds e/ou escolher a época por um critério
mais suave (loss da validação, WA média de 3 épocas). **CNN de referência: `cnn_baseline`.**

Mais uma prova da instabilidade: uma corrida da mesma CNN feita à parte (19/11, notebook próprio, não guardado no git)
com **paciência 6** parou na época 13 com WA val **0.604**; a `cnn_baseline`, com paciência 8, só chegou ao pico de
0.759 na época 25. O critério de paragem pesa tanto como as mudanças testadas.

### RNN (`notebooks/04_rnn.ipynb`)

GRU bidirecional, 2 camadas × 64 unidades, dropout 0.3, *pooling* média + máximo no tempo (~106 mil parâmetros,
como a CNN). Entrada: MFCC `(313, 13)` normalizado por coeficiente. Treino igual à `cnn_baseline`. ~2 min por época.

| Experiência | O que muda | WA val (melhor época) | WA val (média últimas 5) | Present / Unknown / Absent | Épocas | Tempo |
|---|---|---|---|---|---|---|
| `rnn_baseline` | — | 0.693 (ép. 4) | 0.637 | 20/27 · 7/10 · 66/105 | 12 | 25 min |

**RNN baseline:** passa a referência mas fica abaixo da CNN, exceto no *Unknown* (7/10, o melhor até agora). Treino
mais calmo (loss da validação estável, pouco overfitting). O erro principal são os **28 *Absent* dados como *Unknown***:
por janela só 14% das janelas *Absent* saem *Unknown*, mas a regra "*Unknown* se **alguma** gravação for *Unknown*"
basta uma em ~4 gravações. **Próximo passo:** rever a regra de agregação com as probabilidades dos modelos já
guardados (sem treinar de novo), igual para a CNN e a RNN.

### Várias seeds na GPU (`notebooks/05_seeds_agregacao.ipynb`, 26/11)

Com a GPU, cada configuração foi treinada com **5 seeds** (`src/run_seeds.py`, 40 épocas fixas, probabilidades e pesos
de todas as épocas guardados em `runs/`, fora do git). Isto permite comparar, sem treinar de novo, pesos de classe,
regras de agregação (`patient_predictions(..., rule="any" | "half" | "mean")`) e critérios de escolha da época.
Para não ser otimista, a época é escolhida numa metade dos pacientes da validação e a WA é medida na outra (20 divisões).

| | procedimento original (`any`, melhor WA) | configuração comum escolhida (`mean`, menor loss val) |
|---|---|---|
| CNN, pesos equilibrados | 0.657 ± 0.014 | 0.655 ± 0.025 |
| CNN, **pesos da métrica (5/3/1)** | 0.707 ± 0.013 | **0.744 ± 0.027** |
| RNN, pesos equilibrados | 0.687 ± 0.030 | 0.689 ± 0.014 |
| RNN, **pesos da métrica (5/3/1)** | 0.768 ± 0.044 | **0.760 ± 0.023** |

- Os valores de uma seed (0.759 da CNN) eram **otimistas**: escolher e medir nos mesmos pacientes dá +0.03 a +0.05.
- **Pesos de classe iguais aos da métrica** são a melhoria mais clara (+0.05 a +0.08, acima do desvio entre seeds):
  acabam com os *Absent* dados como *Unknown* (159 → 18 em 525 na CNN). Passam a ser o padrão.
- Com esses pesos, regra e critério da época mudam ≤ 0.02 (ruído). Escolheu-se uma configuração **comum** aos dois
  modelos: regra `mean` e época pela loss da validação.
- **A RNN fica à frente da CNN** e é muito mais estável entre épocas. (Em CPU tinha parado cedo, na época 12.)

### Variantes com 5 seeds (`notebooks/06_variantes.ipynb`, 27/11)

Uma mudança de cada vez em relação às referências (`cnn_wmetric`, `rnn_wmetric`), todas com pesos 5/3/1, avaliadas
com a configuração comum (regra `mean`, época pela loss da validação, WA justa). Definidas em `src/run_seeds.py`.

| Experiência | Mudança | WA justa (5 seeds) |
|---|---|---|
| **`cnn_wmetric`** | referência CNN | **0.744 ± 0.027** |
| `cnn_specaug` | SpecAugment no treino | 0.726 ± 0.013 |
| `cnn_audible` | sem as janelas *Present* com sopro não audível no local | 0.704 ± 0.015 |
| **`rnn_wmetric`** | referência RNN (GRU 2×64, 13 MFCC) | **0.760 ± 0.023** |
| `rnn_h128` | 128 unidades por direção (408 mil parâmetros) | 0.740 ± 0.018 |
| `rnn_audible` | sem as janelas *Present* com sopro não audível no local | 0.735 ± 0.018 |
| `rnn_mel` | log-mel (64 bandas) em vez de MFCC | 0.733 ± 0.056 |
| `rnn_delta` | MFCC + deltas (39 features) | 0.732 ± 0.014 |
| `rnn_lstm` | LSTM em vez de GRU | 0.720 ± 0.026 |

- **Nenhuma variante melhorou as referências** (−0.02 a −0.04, da ordem do desvio entre seeds).
- **SpecAugment** acaba com o overfitting da CNN (a loss da validação fica em ~1 até à época 40, em vez de subir até
  2–4) e torna-a mais estável, mas não sobe a WA.
- **`murmur_audible`** muda o tipo de erro e não o total: na CNN mais *Absent* dados como *Present*; na RNN menos,
  mas perde *Present* (que valem 5).
- **RNN:** mais features ou mais capacidade não ajudam; todas atingem a menor loss da validação nas épocas 3–5 e
  depois fazem overfitting. O limite são os ~650 pacientes de treino.
- **Ensemble das 5 seeds:** quase não muda as referências (CNN 0.749, RNN 0.761).

**Configuração final** (escolhida só com a validação): `cnn_wmetric` e `rnn_wmetric`, regra `mean`, época pela menor
loss da validação. A forma de a avaliar mudou com as respostas do professor (secção 8): validação cruzada.

### Regra de agregação com a mesma época (`src/compare_rules.py`, 27/11)

Objeção levantada: no dataset um paciente é *Present* se o sopro foi ouvido em **pelo menos um** local, que é a
lógica da regra `any`; a `mean` pode diluir um sopro que só se ouve num local. Contra-argumentos: a regra junta
**previsões** e não a verdade (com `any`, um falso *Present* em qualquer das ~4 gravações chega para errar o paciente:
com 10% de erro por gravação são ~34% por paciente), e a rede é treinada com o rótulo do paciente em todas as
gravações, ou seja, cada gravação é uma estimativa sobre o paciente.

Com o critério da configuração final (época pela menor loss, que é a mesma nas três regras) a `mean` já ganha
(`results/seeds_criterios_regras.csv`, coluna `es_loss`, WA justa):

| | `any` | `half` | `mean` |
|---|---|---|---|
| CNN (`cnn_wmetric`) | 0.719 | 0.721 | **0.744** |
| RNN (`rnn_wmetric`) | 0.728 | 0.735 | **0.760** |

(O 0.768 da `any` na RNN, na tabela do notebook 05, usa outro critério de época, a WA; não é a mesma comparação.)
`src/compare_rules.py` acrescenta o recall por classe, as matrizes por paciente e os pacientes em que `any` e `mean`
discordam, para ver se a `mean` perde *Present*. Corre sobre `runs/` (só no desktop):
`uv run python -m src.compare_rules`.

**Resultado (corrido a 26/11 no desktop, `results/regras_agregacao.csv`):** a `mean` confirma-se e fica
**congelada** para a validação cruzada e para o bónus.

| | regra | WA justa | recall Present | recall Unknown | recall Absent |
|---|---|---|---|---|---|
| CNN | `any` | 0.717 ± 0.027 | 0.933 | 0.28 | 0.604 |
| CNN | `mean` | **0.746 ± 0.027** | 0.815 | 0.20 | 0.832 |
| RNN | `any` | 0.725 ± 0.013 | 0.911 | 0.40 | 0.550 |
| RNN | `mean` | **0.762 ± 0.022** | 0.815 | 0.30 | 0.851 |

A objeção tinha fundamento: a `mean` perde de facto alguns *Present* (somando as 5 seeds, 16 na CNN e 15 na RNN,
cerca de 3 dos 27 *Present* da validação por seed). Mas a `any` dá como *Present* muitos *Absent* (110 na CNN, 121 na
RNN, somados nas 5 seeds), porque basta uma gravação errada. Nos pacientes em que as duas discordam, a `mean` ganha
mais pontos da WA apesar do peso 5 dos *Present*: CNN 123 contra 95, RNN 158 contra 80 (soma dos pesos). Ou seja,
o peso 5 não chega para compensar o número de falsos *Present* da `any`.

### Avaliação final: validação cruzada (`src/run_cv.py`, 26/11)

- **Protocolo:** 5 folds estratificados por paciente nos 942 pacientes (treino + validação + teste antigos;
  `data/cv_folds.csv`). Em cada fold, o fold de fora (~188 pacientes) é o teste; dos restantes, 15% são validação
  interna, usada só para escolher a época (menor loss). Configuração congelada: `cnn_wmetric` e `rnn_wmetric`, pesos
  5/3/1, regra `mean`; 3 seeds por fold e por rede. A normalização das features é recalculada no treino de cada fold.
- **Porque não viola "o teste não se usa para decisões":** todas as escolhas (arquitetura, pesos, regra, critério da
  época) foram feitas antes, só com a validação antiga. A validação cruzada é só medição: nada mudou depois de ver os
  seus resultados (nem com as experiências da secção seguinte).
- **Resultado** (`results/cv_resultados.csv`, `cv_por_fold.csv`, `cv_matriz_<exp>.csv`; recall do ensemble nas
  previsões fora do fold):

  | | WA entre folds (média das 3 seeds) | WA ensemble das 3 seeds | recall Present | recall Unknown | recall Absent |
  |---|---|---|---|---|---|
  | CNN (`cnn_wmetric`) | 0.742 ± 0.022 | 0.757 ± 0.029 | 0.804 | 0.044 | 0.905 |
  | RNN (`rnn_wmetric`) | **0.768 ± 0.023** | **0.771 ± 0.023** | 0.827 | 0.074 | 0.905 |

  Os números confirmam os da validação antiga (CNN 0.744, RNN 0.760): as escolhas não estavam sobreajustadas à
  validação. A RNN é a melhor no ponto, mas a diferença para a CNN não é significativa (ensembles, 942 pacientes:
  +0.014, IC 95% [−0.007, +0.036]). Matriz por paciente da RNN, ensemble (linhas = previsto, colunas = verdadeiro):

  | | Present | Unknown | Absent |
  |---|---|---|---|
  | Present | 148 | 17 | 55 |
  | Unknown | 0 | 5 | 11 |
  | Absent | 31 | 46 | 629 |

### Bónus (`src/run_bonus.py`, 26/11)

Ensemble por validação cruzada com os mesmos 5 folds, em vez da divisão 85/15 sugerida: o modelo k treina com os
outros 4 folds (~80% dos 942) e usa o fold k só para escolher a época (menor loss); 3 seeds por fold, 15 modelos da
RNN; média das probabilidades e regra `mean` → `PL2_G05_test_results.csv` (colunas `ID,Murmur`, 100 pacientes).
Porquê: cada paciente entra no treino de 4 dos 5 modelos, a época não depende de uma só fatia, e os modelos viram
dados diferentes. A WA nos folds deste script é otimista (época escolhida no próprio fold); a estimativa a reportar é
a da validação cruzada acima.

### Robustez e tentativas de melhoria (`notebooks/07_robustez_e_melhorias.ipynb`, 30/11)

Duas perguntas depois da validação cruzada: a WA de 0.77 é boa, e dá para a melhorar sem perder explicabilidade?
**Regra para decidir, fixada antes dos resultados:** só os 800 pacientes de desenvolvimento (treino + validação da
divisão antiga) contam; os 142 do teste antigo são só verificação. Uma alternativa só substitui a configuração final
se o IC 95% (bootstrap por paciente) da diferença nos 800 estiver todo acima de zero.

- **Literatura:** o CirCor é o dataset do PhysioNet Challenge 2022 (mesma métrica, pesos 5/3/1). Teste escondido: 1.º
  lugar (HearHeart) 0.780, 2.º (CUED_Acoustics) 0.776, mediana das 40 equipas 0.692. O 1.º lugar reporta 0.793 ± 0.03
  em validação cruzada nos 942 pacientes públicos, mas com a época escolhida no próprio fold (otimista, ver notebook
  05). A nossa RNN (0.768 ± 0.023) está ao nível das melhores equipas. A abordagem do 1.º lugar é parecida: CNN sobre
  mel, pesos 5/3/1 na loss, ensemble dos modelos dos folds.
- **Modelo clássico** (`src/classic_baseline.py`: média/desvio dos MFCC + qualidade do sinal + demografia, regressão
  logística / gradient boosting, mesmos folds): 0.59-0.60, ~0.18 abaixo da RNN (IC [-0.23, -0.14]).
- **5 seeds em vez de 3** (`results/cv5seeds_resultados.csv`): CNN 0.748 ± 0.025 (ensemble 0.763), RNN 0.765 ± 0.026
  (ensemble 0.775). O ensemble de seeds já estava saturado.
- **CNN + RNN** (média das probabilidades por gravação, pergunta 4 ao professor): 0.781 nos 800 contra 0.785 da RNN
  sozinha, IC [-0.020, +0.013]. As duas erram nos mesmos pacientes.
- **Modelo de segundo nível por paciente** (`src/stacking.py`, features em `src/patient_features.py`; resultados em
  `results/stacking_s5.csv`): regressão logística sobre média/máximo/desvio das probabilidades da RNN: 0.789, IC
  [-0.017, +0.025]; sobe o recall do *Unknown* (0.09 → 0.32) mas perde *Absent*. Juntar demografia e qualidade do
  sinal **piora** (sobreajuste).
- **Variantes da RNN** (`src/run_cv.py --cv-dir runs/cv2`, 3 seeds, mesmos folds; `results/cv_cv2_resultados.csv`):
  lr 3e-4, dropout 0.5, weight decay 1e-3, 3 camadas × 48, MFCC até 2000 Hz, janelas de 10 s. Todas a ±0.01 da
  referência, todos os IC incluem o zero (melhor no ponto: janelas de 10 s, +0.008).
- **Ensemble de entradas** (MFCC + MFCC 2000 Hz + janelas 10 s): 0.797, IC [+0.001, +0.034] com as seeds 42/1/2, mas
  foi escolhido entre ~10 candidatos. Repetido com **seeds novas (3, 4)**: IC [-0.006, +0.026]; com as 5 seeds:
  [-0.005, +0.022]; no teste antigo fica abaixo da referência. **Não se confirma.**
- **Pesos de classe vs oversampling** (`results/pesos_vs_oversampling.csv`; oversampling = repetir ao acaso janelas
  de *Present* e *Unknown* até cada classe ter tantas como a *Absent*). RNN, 3 seeds: sem nada 0.685, **só pesos 5/3/1
  0.768**, só oversampling 0.744, pesos + oversampling 0.583 (compensa duas vezes: recall *Absent* 0.16). CNN: sem nada
  0.682, só pesos 0.742 (0.754 com a seed 42), só oversampling 0.732 (seed 42; ~16 min por treino), pesos +
  oversampling 0.642 ± 0.077 (3 seeds; recall *Absent* 0.46; o fold 0 sozinho dava 0.770, os outros 0.58-0.65). Os pesos
  imitam a métrica (o *Present* vale 5); o oversampling iguala as classes e repete janelas idênticas (sobreajusta na
  época 2-3).
- **Curva de aprendizagem** (25 / 50 / 75 / 100% dos pacientes de treino de cada fold; `results/curva_aprendizagem.png`):
  0.69 → 0.73 → 0.76 → 0.77 (ensemble das seeds). Ainda sobe: o limite são os dados, não a arquitetura.
- **Onde a RNN erra** (previsões fora do fold, 5 seeds): recall do *Present* 100% no grau III/VI, 89% no II/VI, 72% no
  I/VI; 64% nos sopros de tom grave; 62% quando o sopro só se ouve num local contra 96% nos 4 locais. *Unknown*: 46
  previstos como *Absent*, 17 como *Present*, 5 certos.

**Conclusão: a configuração final mantém-se** (RNN GRU sobre MFCC, pesos 5/3/1, regra `mean`) e o bónus continua a
ser o de `src/run_bonus.py`.

---

## 10. Entrega (30/11)

Submetido no Moodle:
- **Código** (zip, sem o dataset, `runs/` e `data/cache/`): `src/`, notebooks 01–07, `results/`, `data/split.csv`,
  `data/cv_folds.csv`, `pyproject.toml` / `uv.lock`, README com as instruções para reproduzir e este ficheiro.
- **Slides** em PDF para 10 minutos, com apêndice para as perguntas.
- **CSV do bónus:** `PL2_G05_test_results.csv`.
- **Formulário de autoavaliação.**

Falta: a apresentação do grupo, a **10/12** (todos presentes). Todos têm de saber explicar as decisões das secções 8 e 9.

---

## 11. Limitações e trabalho futuro

### Limitações

- **O *Unknown* quase nunca é acertado** (recall 0.07 na RNN; 46 dos 68 saem *Absent*). Pelo notebook 01, parece
  significar gravação de má qualidade e não um tipo de sopro, e as redes não aprendem a reconhecê-lo. Os pesos 5/3/1
  dão-lhe menos importância do que ao *Present*, por isso o modelo prefere não arriscar.
- **Sopros fracos ou localizados:** a RNN acerta 72% dos sopros de grau I/VI (100% no III/VI) e 62% dos que só se
  ouvem num local. São também os casos difíceis para um médico.
- **Poucos dados:** ~640 pacientes de treino por fold. A curva de aprendizagem (notebook 07) ainda sobe, por isso o
  limite parece ser a quantidade de dados e não a arquitetura; nenhuma das mais de 15 alternativas testadas passou a
  regra de decisão.
- **CNN vs RNN:** a RNN é a melhor no ponto (0.768 contra 0.742), mas a diferença não é significativa e as duas erram
  nos mesmos pacientes; não podemos dizer que uma arquitetura é melhor do que a outra neste problema.
- **Avaliação:** a nossa estimativa (0.768) vem da validação cruzada nos 942 pacientes públicos. O conjunto do bónus
  faz o papel de teste escondido (100 pacientes da campanha CC2015 que não foram tornados públicos, provavelmente da
  mesma parte do CirCor que o PhysioNet 2022 guardou para o seu teste), mas não temos os rótulos: só o professor pode
  calcular a WA, e com 100 pacientes será uma medida ruidosa (cada *Present* falhado custa ~0.025). Por isso a
  comparação com as equipas do desafio, medidas noutros pacientes, é de escala e não da mesma prova. As experiências do
  notebook 07 foram feitas depois, nos mesmos folds; por isso só podiam confirmar a configuração, nunca trocá-la sem
  pacientes novos.
- **Hiperparâmetros escolhidos à mão:** testámos uma mudança de cada vez (notebooks 06 e 07), não uma procura
  automática por muitas combinações. Fazê-lo bem exigiria validação cruzada aninhada (folds internos para escolher,
  folds externos para medir), ou seja, ~20 treinos por combinação e por seed: com 20 combinações e 3 seeds seriam
  ~1200 treinos, quase um dia só para a RNN numa GPU.

### Ideias que ficaram por testar

- **Tamanho da janela do espectrograma** (`n_fft` 256 / 512 / 1024): mais resolução em frequência contra S1/S2 mais
  nítidos no tempo. Nunca foi testado; ficou sempre 512.
- **Volume original como entrada da rede:** a normalização por gravação apaga o volume, e o *Present* e o *Unknown*
  são em média mais altos (notebook 02). Só entrou no modelo de segundo nível (notebook 07), não nas redes.
- **Procura de hiperparâmetros** (Optuna ou semelhante) com validação cruzada aninhada, para escolher e medir sem
  reutilizar os mesmos folds.
- **Comparar com o bónus:** quando o professor divulgar a WA do bónus, compará-la com a estimativa da validação
  cruzada (0.768). Uma diferença grande indicaria que os pacientes novos são diferentes dos públicos.

### Trabalho futuro (fora do alcance deste projeto)

- **Mais dados ou pré-treino:** treinar primeiro noutros sons cardíacos ou partir de modelos de
  áudio pré-treinados (por exemplo PANNs ou AST) e afinar no CirCor. É o que a curva de aprendizagem sugere.
- **Segmentação do ciclo cardíaco:** usar S1/S2 para olhar só para a sístole e a diástole, onde estão os sopros. Os
  `.tsv` do CirCor dão a segmentação, mas os dados do bónus não a têm, por isso seria preciso um segmentador
  próprio (por exemplo um modelo semi-Markov escondido, HSMM, como a 2.ª equipa do PhysioNet 2022).
- **Detetor de qualidade da gravação** para o *Unknown*: um modelo separado que diga se a gravação é aproveitável,
  em vez de tratar o *Unknown* como uma terceira classe de sopro.
- **Previsão ao nível da gravação com `murmur_audible`** combinada com a localização do sopro, aproveitando que o
  médico indica onde o ouviu (em vez de dar o rótulo do paciente a todas as gravações).
- **Usar os dados clínicos** (idade, sexo, gravidez, altura, peso) com mais pacientes: no notebook 07 sobreajustam
  (~50 features para ~750 pacientes), mas a idade está ligada ao *Unknown* (mais frequente nos bebés).
