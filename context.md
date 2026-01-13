Product Requirements Document (PRD): AI Basketball Analysis System
1. Cel Projektu
Stworzenie zaawansowanego systemu analizy wideo meczów koszykówki wykorzystującego uczenie maszynowe (Computer Vision). System ma przetwarzać surowy materiał wideo z meczu i generować wideo wyjściowe z nałożonymi statystykami oraz wizualizacjami taktycznymi.

2. Stos Technologiczny (Tech Stack)
Język: Python 3.9+

Modele AI:

YOLOv8 / YOLOv5 (via Ultralytics): Do detekcji obiektów (zawodnicy, piłka) oraz detekcji punktów kluczowych boiska (pose estimation).

Transformers (Hugging Face): Do klasyfikacji zero-shot (określanie kolorów koszulek/drużyn), np. model CLIP (opcjonalnie, lub klasyczna analiza kolorów).

Biblioteki kluczowe:

opencv-python (cv2): Przetwarzanie wideo, rysowanie, transformacje perspektywy.

supervision: Obsługa annotacji, bounding boxów i śledzenia (tracking).

numpy, pandas: Obliczenia matematyczne, obsługa danych, interpolacja brakujących ramek.

scikit-learn (opcjonalnie): Do klastrowania kolorów (K-Means) przy przydziale drużyn.

3. Architektura i Moduły Systemu
Projekt powinien być podzielony na modularne komponenty (katalogi/pakiety):

A. Moduł Detekcji i Śledzenia (trackers/)
Player Tracker: Wykrywanie zawodników i sędziów. Użycie modelu YOLO wytrenowanego na ludziach.

Ball Tracker: Wykrywanie piłki do koszykówki. Musi radzić sobie z małymi obiektami i rozmyciem w ruchu (motion blur).

Tracking Algorithm: Implementacja algorytmu ByteTrack (dostępnego w bibliotece supervision lub ultralytics), aby utrzymywać ID zawodników pomiędzy klatkami (Re-ID).

Interpolacja: Obsługa brakujących detekcji piłki (jeśli piłka zniknie na kilka klatek, system ma interpolować jej pozycję).

B. Moduł Przydziału Drużyn (team_assigner/)
Cel: Przypisanie każdego wykrytego gracza do Drużyny A lub Drużyny B na podstawie koloru koszulki.

Metoda: Pobranie wycinka obrazu (crop) z bounding boxa gracza -> Analiza koloru (np. K-Means clustering na pikselach lub model CLIP) -> Przypisanie ID drużyny.

Logika: Moduł musi być wywoływany raz na kilka klatek dla każdego ID gracza, aby zoptymalizować wydajność (zakładamy, że gracz nie zmienia drużyny w trakcie meczu).

C. Moduł Posiadania Piłki (ball_acquisition/)
Logika: Określanie, który gracz aktualnie posiada piłkę.

Kryteria:

Bliskość (Distance): Odległość między bounding boxem gracza a piłką.

Przecięcie (IoU/Containment): Czy bounding box piłki znajduje się wewnątrz bounding boxa gracza.

Zdarzenia: Wykrywanie podań (zmiana posiadania między graczami tej samej drużyny) i przechwytów (zmiana między przeciwnymi drużynami).

D. Moduł Analizy Boiska i Perspektywy (court_detection/ & view_transformer/)
Keypoint Detection: Wykrywanie kluczowych punktów boiska (narożniki, linie rzutów wolnych, linia za 3 punkty) przy użyciu wytrenowanego modelu YOLO Pose.

Homografia (Perspective Transformation): Przekształcenie współrzędnych 2D z kamery (piksele) na współrzędne 2D widoku taktycznego (metry/widok z góry 2D).

Zastosowanie: Umożliwienie pomiaru rzeczywistej odległości i prędkości.

E. Moduł Statystyk (speed_and_distance/)
Obliczenia:

Całkowity dystans przebyty przez zawodnika (w metrach).

Aktualna prędkość zawodnika (km/h).

Wymagania: Wymaga poprawnie działającego modułu transformacji perspektywy. Należy uwzględnić "wygładzanie" danych, aby uniknąć skoków prędkości wynikających z błędów detekcji (jitter).

F. Moduł Wizualizacji (drawers/ lub utils/)
Rysowanie elips pod zawodnikami w kolorach drużyn.

Rysowanie trójkąta/znacznika nad zawodnikiem posiadającym piłkę.

Nakładanie "radaru" (mini-mapy 2D) w rogu ekranu z pozycjami graczy.

Wyświetlanie statystyk (posiadanie piłki w %, liczba podań).

4. Wymagania Funkcjonalne (User Flow)
Input: Użytkownik podaje ścieżkę do pliku wideo (np. input.mp4).

Inicjalizacja: System ładuje modele (YOLO weights) dla graczy, piłki i punktów boiska.

Przetwarzanie (Frame by Frame):

Pobranie klatki.

Detekcja obiektów (Gracze, Piłka).

Śledzenie obiektów (nadanie ID).

Klasyfikacja drużyn (dla nowych ID).

Detekcja punktów boiska (co n-klatek dla optymalizacji, lub per klatka przy ruchomej kamerze).

Transformacja pozycji graczy na mapę 2D.

Aktualizacja statystyk (prędkość, dystans, posiadanie).

Rysowanie (Annotation): Nałożenie warstw graficznych na klatkę.

Output: Zapisanie przetworzonej klatki do nowego pliku wideo (np. output.avi).

5. Struktura Projektu (Sugerowana)
Plaintext

basketball-analysis/
├── main.py                   # Główny punkt wejścia
├── requirements.txt          # Zależności (ultralytics, opencv-python, supervision, etc.)
├── models/                   # Folder na wagi modeli (.pt)
│   ├── yolov8x.pt            # Model ogólny
│   ├── best_ball.pt          # Fine-tuned model piłki
│   └── court_keypoints.pt    # Fine-tuned model boiska
├── trackers/
│   ├── player_tracker.py
│   └── ball_tracker.py
├── team_assigner/
│   └── team_assigner.py
├── ball_acquisition/
│   └── ball_acquisition.py
├── court_detection/
│   └── court_detector.py
├── view_transformer/
│   └── view_transformer.py
├── speed_and_distance/
│   └── speed_and_distance_estimator.py
└── utils/
    ├── video_utils.py        # Odczyt/Zapis wideo
    └── bbox_utils.py         # Operacje na bounding boxach (środek, szerokość)
6. Instrukcje dla Claude Code (Prompt Context)
Zadanie: Jesteś ekspertem inżynierii oprogramowania AI. Twoim zadaniem jest wygenerowanie kodu dla systemu analizy koszykówki opisanego powyżej.

Wymagania Implementacyjne:

Użyj programowania obiektowego (klasy dla każdego modułu).

Pamiętaj o obsłudze błędów (np. brak wykrycia piłki w klatce).

Zastosuj "Stub/Mock" logic, jeśli nie masz dostępu do konkretnych wytrenowanych modeli .pt (np. zasymuluj detekcję, używając standardowego modelu YOLOv8n i filtrując klasę 'person' oraz 'sports ball').

Kod musi być gotowy do uruchomienia (z if __name__ == "__main__": w main.py).

Użyj biblioteki supervision do łatwego rysowania annotacji (BoundingBoxAnnotator, LabelAnnotator).