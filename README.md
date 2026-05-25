# EEG Alzheimer's Analysis

## Źródło danych: 
https://github.com/OpenNeuroDatasets/ds004504

## Pobranie danych do folderu data/
```bash
git clone https://github.com/OpenNeuroDatasets/ds004504.git data/ds004504
```

## Pobieranie bibliotek (przez uv, python=3.12)
```bash
uv sync
```

## Preprocessing
preprocesing surowych danych (bez derived flaga):
```bash
uv run src/preprocess.py
```

preprocesing derived danych (tą wersję używam, chociaż efekty dużo się nie różnią szczerze mówiąc):
```bash
uv run src/preprocess.py --derived
```

## Trenowanie modelu
przykład:
```
uv run src/train.py --model_arch transformer_enhanced --epochs 50 --batch_size 32 --learning_rate 1e-4 --weight_decay 0.01 --dropout 0.3 --run_name test_run --derived
```

## Rezultaty
Rezultaty w results/

Ostatni model w test_f1_loss2 z:
- "best_val_acc": 59.18,
- "test_acc": 66.18,
