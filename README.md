# AI Basketball Analysis System

System analizy wideo meczów koszykówki wykorzystujący Computer Vision i uczenie maszynowe.

## Funkcjonalności

### Analiza wideo
- ✅ Detekcja i śledzenie zawodników (YOLOv8 + ByteTrack)
- ✅ Detekcja i śledzenie piłki z interpolacją
- ✅ Przydzielanie drużyn na podstawie kolorów koszulek (K-Means)
- ✅ Wykrywanie posiadania piłki (dwuprzebiegowe przetwarzanie offline)
- ✅ Detekcja podań i przechwytów
- ✅ Wizualizacja z trójkątem nad graczem z piłką
- ✅ Panel informacyjny ze statystykami posiadania
- ✅ Mini-mapa taktyczna w czasie rzeczywistym

### Analiza boiska i pomiary
- ✅ Detekcja punktów kluczowych boiska (z fallback heurystycznym)
- ✅ Transformacja perspektywy (2D tactical view)
- ✅ Statystyki prędkości i dystansu (km/h, metry)
- ✅ Pomiar rzeczywistych odległości

### Export i wizualizacja
- ✅ Export statystyk do CSV/JSON
- ✅ Generowanie wykresów i dashboardów (matplotlib)
- ✅ Batch processing (przetwarzanie wielu filmów)
- ✅ Kompleksowe raporty analityczne

## Struktura Projektu

```
basketball-analysis/
├── main.py                      # ✅ Główny punkt wejścia
├── requirements.txt             # ✅ Zależności
├── context.md                   # PRD projektu
├── models/                      # Modele YOLO (.pt files)
│   ├── yolov8x.pt              # Automatycznie pobierany
│   ├── best_ball.pt            # Opcjonalny (fine-tuned)
│   └── court_keypoints.pt      # Opcjonalny (fine-tuned)
├── trackers/                    # Moduły detekcji i śledzenia
│   ├── __init__.py
│   ├── player_tracker.py        # ✅ Detekcja i śledzenie graczy
│   └── ball_tracker.py          # ✅ Detekcja i śledzenie piłki
├── team_assigner/               # ✅ Przydzielanie drużyn
│   ├── __init__.py
│   └── team_assigner.py         # ✅ K-Means clustering kolorów
├── ball_acquisition/            # ✅ Analiza posiadania piłki
│   ├── __init__.py
│   └── ball_acquisition.py      # ✅ Posiadanie, podania, przechwycenia
├── court_detection/             # ✅ Detekcja boiska
│   ├── __init__.py
│   └── court_detector.py        # ✅ Wykrywanie punktów boiska
├── view_transformer/            # ✅ Transformacja perspektywy
│   ├── __init__.py
│   └── view_transformer.py      # ✅ Homografia i widok taktyczny
├── speed_and_distance/          # ✅ Statystyki ruchu
│   ├── __init__.py
│   └── speed_and_distance_estimator.py  # ✅ Prędkość i dystans
├── utils/                       # ✅ Narzędzia pomocnicze
│   ├── __init__.py
│   ├── bbox_utils.py            # ✅ Operacje na bounding boxach
│   └── video_utils.py           # ✅ Odczyt/zapis wideo
└── output/                      # Katalog wyjściowy
```

## Instalacja

### 1. Wymagania systemowe

- Python 3.9 lub nowszy
- CUDA (opcjonalnie, dla GPU acceleration)

### 2. Instalacja zależności

```bash
# Utwórz środowisko wirtualne (zalecane)
python -m venv venv

# Aktywuj środowisko
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Zainstaluj zależności
pip install -r requirements.txt
```

### 3. Pobranie modeli YOLO

Utwórz katalog `models/` i pobierz modele:

```bash
mkdir models
```

Podstawowy model (automatycznie pobierany przy pierwszym uruchomieniu):
- `yolov8x.pt` - model ogólny dla detekcji osób

Niestandardowe modele (do wytrenowania):
- `best_ball.pt` - fine-tuned model dla piłki do koszykówki
- `court_keypoints.pt` - model punktów kluczowych boiska

## Użycie

### ⚡ Dwuprzebiegowe przetwarzanie (Offline Video Processing)

System wykorzystuje **dwuprzebiegowe przetwarzanie** dla lepszej dokładności:

1. **Pass 1 - Zbieranie danych**:
   - Detekcja punktów boiska i kalibracja transformacji perspektywy
   - Detekcja i śledzenie wszystkich obiektów
   - Przydzielanie drużyn
   - Zbieranie surowych danych o posiadaniu piłki
   - Obliczanie prędkości i dystansów graczy

2. **Finalizacja**:
   - Interpolacja pozycji piłki (wypełnianie brakujących klatek)
   - Wygładzanie danych posiadania (usuwanie szumu)
   - Detekcja podań i przechwytów

3. **Pass 2 - Generowanie output**:
   - Tworzenie wideo z finalnymi, wygładzonymi danymi
   - Wszystkie statystyki są już dokładne i poprawione
   - Mini-mapa taktyczna z pozycjami graczy
   - Wyświetlanie prędkości przy graczach

**Dlaczego dwa przebiegi?** Ponieważ przetwarzamy nagranie (nie live stream), możemy:
- Patrzeć "do przodu" w czasie
- Wygładzać dane retroaktywnie
- Wykrywać wydarzenia z pełnym kontekstem
- Obliczać dokładne odległości i prędkości

### Podstawowe uruchomienie

```bash
python main.py --input wideo_meczu.mp4
```

### Zaawansowane opcje

```bash
# Własna ścieżka wyjściowa
python main.py --input game.mp4 --output analyzed_game.avi

# Przetwarzanie wybranego zakresu klatek
python main.py --input game.mp4 --start 0 --end 300

# Własny model i próg pewności
python main.py --input game.mp4 --player-model models/yolov8x.pt --confidence 0.4

# Katalog wyjściowy
python main.py --input game.mp4 --output-dir results

# Export statystyk do CSV/JSON
python main.py --input game.mp4 --export-stats
```

### Batch Processing

Przetwarzanie wielu filmów naraz:

```bash
# Podstawowe użycie
python batch_process.py --input-dir videos/

# Z exportem statystyk
python batch_process.py --input-dir videos/ --export-stats

# Pomijanie już przetworzonych filmów
python batch_process.py --input-dir videos/ --skip-existing

# Własny katalog wyjściowy
python batch_process.py --input-dir videos/ --output-dir results/
```

### Wszystkie parametry

```
--input            : Ścieżka do wideo wejściowego (wymagane)
--output           : Ścieżka do wideo wyjściowego (opcjonalne)
--player-model     : Ścieżka do modelu YOLO dla graczy (default: models/yolov8x.pt)
--ball-model       : Ścieżka do modelu YOLO dla piłki (default: models/yolov8x.pt)
--confidence       : Próg pewności detekcji graczy 0-1 (default: 0.3)
--ball-confidence  : Próg pewności detekcji piłki 0-1 (default: 0.15)
--output-dir       : Katalog na pliki wyjściowe (default: output)
--start            : Numer klatki startowej (default: 0)
--end              : Numer klatki końcowej (default: cały film)
```

## Testowanie modułów

```bash
# Test Player Tracker
python trackers/player_tracker.py

# Test Ball Tracker
python trackers/ball_tracker.py

# Test Team Assigner
python team_assigner/team_assigner.py

# Test Ball Acquisition
python ball_acquisition/ball_acquisition.py

# Test BBox utilities
python utils/bbox_utils.py

# Test Video utilities
python utils/video_utils.py

# Test Court Detector
python court_detection/court_detector.py

# Test View Transformer
python view_transformer/view_transformer.py

# Test Speed Estimator
python speed_and_distance/speed_and_distance_estimator.py
```

## Przykładowy output

Po przetworzeniu wideo, system wyświetla szczegółowe statystyki:

```
============================================================
FINAL STATISTICS
============================================================

Team Composition:
  Team 1: 5 players - [1, 3, 5, 7, 9]
  Team 2: 5 players - [2, 4, 6, 8, 10]

Ball Detection:
  Total frames: 300
  Detected frames: 285
  Detection rate: 95.0%

Ball Possession:
  Frames with possession: 280
  Possession rate: 93.3%
  Team 1 possession: 52.0%
  Team 2 possession: 48.0%

Events:
  Passes: 15
  Steals: 3

Speed and Distance:
  Players tracked: 10
  Average speed: 8.5 km/h
  Maximum speed: 24.3 km/h
  Total distance (all): 850.5 m
  Average distance per player: 85.0 m

  Top players by distance:
    1. Player 3 (T1): 112.5 m
    2. Player 7 (T2): 98.3 m
    3. Player 5 (T1): 95.1 m
```

## Status implementacji

| Moduł | Status | Plik |
|-------|--------|------|
| Player Tracker | ✅ Gotowy | `trackers/player_tracker.py` |
| Ball Tracker | ✅ Gotowy | `trackers/ball_tracker.py` |
| Team Assigner | ✅ Gotowy | `team_assigner/team_assigner.py` |
| Ball Acquisition | ✅ Gotowy | `ball_acquisition/ball_acquisition.py` |
| BBox Utils | ✅ Gotowy | `utils/bbox_utils.py` |
| Video Utils | ✅ Gotowy | `utils/video_utils.py` |
| Court Detector | ✅ Gotowy | `court_detection/court_detector.py` |
| View Transformer | ✅ Gotowy | `view_transformer/view_transformer.py` |
| Speed Estimator | ✅ Gotowy | `speed_and_distance/speed_and_distance_estimator.py` |

## Technologie

- **YOLOv8** (Ultralytics) - detekcja obiektów
- **ByteTrack** (Supervision) - śledzenie wieloobiektowe
- **OpenCV** - przetwarzanie wideo
- **NumPy/Pandas** - obliczenia numeryczne
- **scikit-learn** - clustering (K-Means dla drużyn)

## Rozwój

System jest w aktywnym rozwoju. Aktualnie zaimplementowane moduły:

### ✅ Gotowe moduły

- **PlayerTracker** (`trackers/player_tracker.py:27-157`):
  - Detekcja i śledzenie zawodników z użyciem YOLOv8 i ByteTrack
  - Utrzymywanie ID między klatkami
  - Historia pozycji graczy

- **BallTracker** (`trackers/ball_tracker.py:20-294`):
  - Detekcja piłki (sports ball class)
  - Interpolacja brakujących detekcji (do 10 klatek)
  - Statystyki detekcji

- **TeamAssigner** (`team_assigner/team_assigner.py:14-230`):
  - Przydzielanie graczy do drużyn na podstawie kolorów koszulek
  - K-Means clustering (3 klastry)
  - Cache przypisań graczy

- **BallAcquisition** (`ball_acquisition/ball_acquisition.py:16-320`):
  - **Dwuprzebiegowe przetwarzanie offline** (wykorzystuje cały kontekst wideo)
  - Wykrywanie posiadania piłki na podstawie bliskości i zawierania
  - Wygładzanie danych (usuwanie szumów, wypełnianie luk)
  - Automatyczna detekcja podań (ta sama drużyna)
  - Automatyczna detekcja przechwytów (zmiana drużyny)
  - Statystyki posiadania per gracz i per drużyna

- **Main Pipeline** (`main.py:117-316`):
  - **Pass 1**: Zbieranie wszystkich danych z wideo
  - **Finalizacja**: Interpolacja piłki, smoothing posiadania, detekcja eventów
  - **Pass 2**: Generowanie output video z finalnymi danymi
  - Wizualizacja z trójkątem nad graczem posiadającym piłkę

- **Utils** (`utils/`):
  - `bbox_utils.py`: Operacje na bounding boxach (IoU, odległości, center)
  - `video_utils.py`: VideoReader/Writer, ekstrakcja klatek, resize

- **CourtDetector** (`court_detection/court_detector.py:17-430`):
  - Wykrywanie punktów kluczowych boiska przy użyciu YOLO Pose
  - Fallback heurystyczny (Canny edges + Hough lines)
  - Cache wykrytych punktów
  - Wizualizacja punktów boiska

- **ViewTransformer** (`view_transformer/view_transformer.py:13-426`):
  - Transformacja perspektywy (homografia)
  - Konwersja współrzędnych pikseli na metry
  - Obliczanie rzeczywistych odległości i prędkości
  - Generowanie widoku taktycznego 2D
  - Rysowanie mini-mapy z graczami i piłką

- **SpeedAndDistanceEstimator** (`speed_and_distance/speed_and_distance_estimator.py:14-354`):
  - Obliczanie prędkości graczy (km/h)
  - Pomiar całkowitego dystansu (metry)
  - Wygładzanie danych (moving average)
  - Filtrowanie nierealistycznych prędkości
  - Statystyki per gracz i ogólne

### ✅ System kompletny!

Wszystkie planowane moduły zostały zaimplementowane. System oferuje pełną analizę meczów koszykówki z:
- Detekcją i śledzeniem graczy i piłki
- Przydziałem drużyn
- Analizą posiadania i eventów (podania, przechwycenia)
- Transformacją perspektywy i pomiarami w metrach
- Statystykami prędkości i dystansu
- Wizualizacją taktyczną w czasie rzeczywistym

## Licencja

Projekt edukacyjny / eksperymentalny.
