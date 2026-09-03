# EEGAlzheimerAnalyze

## Spis treści

1. [Opis](#opis)
2. [Wymagania wstępne](#wymagania-wstępne)
3. [Pobieranie bibliotek](#pobieranie-bibliotek)
4. [Pobieranie danych do folderu `data/`](#pobranie-danych-do-folderu-data)
5. [Precomputing danych wejściowych oraz preprocessing](#precomputing-danych-wejściowych-oraz-preprocessing)
6. [Trenowanie modelu](#trenowanie-modelu)
7. [Generowanie wykresów danych](#generowanie-wykresów-danych)
8. [Dodawanie modeli AI](#dodawanie-modeli-ai)

## Opis
To repozytorium skupia się na trenowaniu modeli AI na uprzednio pobranych ogólnodostępnych danych. Do treningu wykorzystano zbiory:

- [**ds004504**](https://github.com/OpenNeuroDatasets/ds004504), który zawiera dane dotyczące osób chorych na Chorobę Alzheimera, Otępienie czołowo-skroniowe (FTD) oraz grupę kontrolną,
- [**ds003490**](https://openneuro.org/datasets/ds003490/versions/1.1.0), który zawiera dane dotyczące osób chorych na Chorobę Parkinsona oraz grupę kontrolną.
## Wymagania wstępne
- Python >= 3.12 < 3.14
- [uv](https://docs.astral.sh/uv/getting-started/installation/)


## Pobieranie bibliotek
Do obsługi projektu zalecany jest manager uv. Aby pobrać wymagane biblioteki, używamy komendy:
```bash
uv sync
```

## Pobranie danych do folderu 'data/':
### Zbiór **ds004504**:

Pobieramy zbiór do folderu `data` ze źródła, ale bez głównej zawartości:

```bash
git clone https://github.com/OpenNeuroDatasets/ds004504.git data/ds004504
```

Powinien utworzyć się folder `data` oraz podfolder `ds004504`. W podfolderze `data/ds004504/derivatives` zapisywane będą dane przetworzone przez autorów zbioru, natomiast surowe będą bezpośrednio w folderze `data/ds004504`. Kolejne podfoldery `sub-xxx` oznaczają osobę *xxx*. Metadane powinny być zapisane w plikach z rozszerzeniami *.json* oraz *.tsv*. 

Oprócz metadanych powinny pobrać się dane dotyczące sygnału EEG w formie symbolicznego linku z rozszerzeniem `.set`. Aby pobrać te dane należy użyć dedykowanego narzędzia, przykładowo `git-annex`.

Najpierw dodajemy narzędzie do listy:
```bash
uv tool install git-annex
```

Następnie pobieramy brakujące dane:
```bash
cd data/ds004504
git-annex get
```

### Zbiór **ds003490**:
Pobieramy zbiór do folderu `data` ze źródła, ale bez głównej zawartości:
```bash
git clone https://github.com/OpenNeuroDatasets/ds003490.git data/ds003490
```

Analogicznie:
```bash
cd data/ds003490
git-annex get
```

## Precomputing danych wejściowych oraz preprocessing
W projekcie dane wejściowe do modelu tworzone są przed treningiem i zapisywane w folderze `preprocessed_data_{groups}` bądź do folderu `preprocessed_data_derived_{groups}`. Celem takiego podejścia była głównie oszczędność pamięci RAM.

Preprocessing danych polega na filtrowaniu częstotliwościowym (tutaj: 1.0 - 40.0 Hz), odrzuceniu artefaktów dla pewnych ustalonych progów, filtrowaniu przestrzennym oraz normalizacji. Dane są też dzielone na okna 10-sekundowe z 50% powieleniem.

W projekcie używana była metoda kroswalidacyjna Stratified Group K-Fold, która dzieli zbiór na kilka (standardowo: 5) podzbiorów, a następnie generuje zbiory testowe składające się z 4 z nich oraz zbiór testowy składający się z pozostałego, pojedynczego zbioru. 

Aby wykonać precomputing oraz preprocessing danych surowych dla grup **A** (Alzheimer), **F** (Otępienie czołowo-skroniowe, FTD), **C** (Grupa kontrolna), nalezy zastosować komendę:

```bash
uv run src/preprocess.py --groups AFC
```

By wykonać precomputing innych grup, należy wybrać litery odpowiadające odpowiednim grupom oraz połączyć w dowolny set (kolejność nie ma znaczenia), przykładowo:
- **AF**
- **FC**
- **AC**
- **AFCP**

*uwaga: klasa **P** (Parkinson) nie jest zaimplementowana w innym przypadku niż klasyfikacja czwórklasowa (AFCP)*

### Dodatkowe opcje przy precomputingu (flagi)
- **--dervied** -> wykorzystanie danych przerobionych przez autora datasetu,
- **--n-folds {x}** -> podział na `x` podzbiorów kroswalidacyjnych.

## Trenowanie modelu
### Model trójklasowy / czwórklasowy
Do treningu modelu trójklasowego / czwórklasowego należy użyć skryptu `train.py` *\*uwaga: należy pamiętać o przygotowaniu danych wejściowych przed uruchomieniem skryptu!\**.

```
uv run src/train.py
```

#### Dodatkowe opcje do treningu trójklasowego / czwórklasowego

- **`--model-arch`** {ai_model} → wybranie modelu do treningu (lista dostępnych modeli w `src/models/__init__.py`, np. enhanced) *\*uwaga: należy wybrać odpowiedni model, gdyż nie każdy nadaje się do tego typu treningu, bądź zmienić strukturę modelu do odpowiedniego poziomu klas\**

- **`--groups`** {groups} → wybieranie grup, na których chcemy przeprowadzić trening (np. AFC)

- **`--run-name`** {name} → unikalna nazwa folderu, do którego będą się zapisywać dane dot. treningu (np. test-001)

- **`--epochs`** {num} → liczba przeprowadzanych epok w treningu (np. 40)

- **`--derived`** → użycie danych przetworzonych przez autora

- **`--n-folds`** {num} → liczba foldów wykorzystywanych podczas walidacji krzyżowej K-Fold. Należy wpisać odpowiadającą liczbę podziałów zastosowaną wcześniej w skrypcie `preprocess.py` (domyślnie 5)

- **`--batch-size`** {num} → wielkość batcha

- **`--lr`** {value} → szybkość uczenia (np. 1e-4)

- **`--weight-decay`** {value} → współczynnik regularyzacji weight decay (domyślnie 0.0001). Pomaga ograniczyć nadmierne dopasowanie modelu do danych treningowych (overfitting).

- **`--d-model`** {num} → rozmiar transformera (domyślnie 64)

- **`--n-heads`** {num} → liczba głów mechanizmu self-attention w module Transformer (domyślnie 2)

- **`--label-smoothing`** {value} → wartość label smoothing stosowanego podczas obliczania funkcji straty (domyślnie 0.0, czyli wyłączone).

- **`--warmup-epochs`** {num} → liczba początkowych epok, podczas których stosowany jest LinearLR warmup, zanim harmonogram uczenia przejdzie do cosine annealing (domyślnie 10).

- **`--no-aug`** → wyłączenie augmentacji danych podczas treningu.

- **`--no-tta`** → wyłączenie Test-Time Augmentation (TTA).

- **`--no-class-weights`** → wyłączenie wag klas stosowanych w FocalLoss. Domyślnie wagi są wyznaczane na podstawie odwrotności częstości występowania klas, co pomaga w przypadku niezbalansowanego zbioru danych.

Przykładowe uruchomienie z flagami:
```
uv run src/train.py \
    --groups AFC \
    --model-arch enhanced \
    --run-name test-001 \
    --epochs 40 \
    --n-folds 5 \
    --batch-size 256 \
    --lr 1e-4
```

#### Zapisane dane po treningu trójklasowym / czwórklasowym
Po treningu powinny utworzyć się w odpowiednim folderze podfoldery:

`fold_x/checkpoints`: tutaj zapisywane będą wytrenowane modele AI związne z treningiem na foldzie nr *x*, \
`fold_x/plots`: tutaj zapisywane będą wykresy związane z treningiem na foldzie nr *x*

oraz pliki związane z treningiem, w tym metadane dotyczące treningu.

### Model binarny
Do treningu modelu binarnego należy użyć skryptu `train_2.py`.

#### Dodatkowe opcje do treningu binarnego
- **`--groups`** {groups} → wybieranie grup, na których chcemy przeprowadzić trening (np. AF)

- **`--model_arch, -m`** {ai_model} → wybranie modelu do treningu (lista dostępnych modeli w `src/models/__init__.py`, np. enhanced) *\*uwaga: należy wybrać odpowiedni model, gdyż nie każdy nadaje się do tego typu treningu, bądź zmienić strukturę modelu do odpowiedniego poziomu klas\**

- **`--epochs`** {num} → liczba przeprowadzanych epok w treningu (np. 40)

- **`--run-id`** {name} → unikalna nazwa folderu, do którego będą się zapisywać dane dot. treningu (np. test-001)

- **`--num-folds`** {num} → liczba foldów wykorzystywanych podczas walidacji krzyżowej K-Fold. Należy wpisać odpowiadającą liczbę podziałów zastosowaną wcześniej w skrypcie `preprocess.py` (domyślnie 5)

- **`--no-aug`** → wyłączenie augmentacji danych podczas treningu.

- **`--no-tta`** → wyłączenie Test-Time Augmentation (TTA).

- **`--derived`** → używanie danych przetworzonych przez autora

Przykładowe uruchomienie z flagami:
```bash
uv run src/train_2.py \
    --groups AC \
    -m aft \
    --run-id test-bin-001 \
    --epochs 5 \
    --num-folds 5
```

#### Zapisane dane po treningu binarnym
Modele po treningu zapisywane będą w formie `best_model_fold_x.pt`, gdzie *x* jest numerem folda, na którym trenowano model.

Wykresy związane z foldem *x* będą zapisywane w formie `fold_x_{plot_name}.png`

Pozostałe metadane będą zapisywane w plikach `metadata.json, scientific_summary.txt, summary_epoch_metrics.png oraz summary_subject_metrics.png`.

## Generowanie wykresów danych
Folder `src/data_analyze` zawiera skrypty analizujące zbiory danych i zawiera następujące skrypty:

`check_classification_types.py`: analiza danych i metadanych zbioru *ds004504*,

`analyze_ds003490.py`: analiza danych *ds003490*,

`analyze_combined.py`: analiza połączonych danych *ds004504* i *ds003490*,

`tar_with_bci.py`: analiza danych zebranych ręcznie ze zbiorem *ds004504*

## Dodawanie modeli AI

Modele AI umiejscowione są w folderze `src/models`. 

Aby udostępnić model w module, należy zaimportować go w pliku `src/models/__init__.py` oraz umieścić w rejestrze `MODEL_REGISTRY` z unikalną nazwą.
