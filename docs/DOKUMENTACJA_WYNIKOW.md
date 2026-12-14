# Analiza wydajności inferencji dużych modeli językowych w kontekście dostępnych zasobów GPU
## Dokumentacja wyników

Kacper Multan · Andrzej Tokajuk

## 1 Definicja problemu

### 1.1 Kontekst i motywacja
Praca z dużymi modelami językowymi (LLM) składa się z dwóch etapów: treningu oraz inferencji. Inferencją nazywamy generowanie odpowiedzi przez już wytrenowany model. Wydajność i możliwości modelu w dużej mierze zależą od GPU, na którym jest uruchomiony, a w szczególności od ilości pamięci VRAM [1]. W tym projekcie chcemy przeanalizować, jak wydajność inferencji LLM zależy od dostępnych zasobów GPU.

### 1.2 Jak działa inferencja LLM
Model (Transformer [2]) generuje odpowiedź token po tokenie, w dwóch fazach [1], [3]:
- **Prefill** - model przetwarza cały prompt naraz. Obliczeń jest dużo i można je wykonać równolegle, więc o szybkości decyduje głównie moc obliczeniowa GPU.
- **Decode** - model generuje kolejne tokeny, po jednym w każdym kroku. Dla każdego tokenu trzeba odczytać z pamięci wszystkie wagi modelu, a obliczeń jest niewiele, więc o szybkości decyduje głównie przepustowość pamięci GPU.

Aby nie liczyć wszystkiego od nowa przy każdym tokenie, model przechowuje pośrednie wyniki dla poprzednich tokenów w tzw. **KV-cache**. KV-cache rośnie wraz z długością kontekstu i liczbą zapytań przetwarzanych jednocześnie (batch). Na GPU muszą się zmieścić zarówno wagi modelu, jak i KV-cache - to właśnie ilość VRAM ogranicza, jak duży model, jak długi kontekst i jak duży batch można uruchomić. Nowsze modele, np. Qwen2.5 [4], zmniejszają KV-cache dzięki *grouped-query attention* [5].

### 1.3 Cel projektu
Celem projektu jest zmierzenie, jak wydajność inferencji i możliwy do wykorzystania kontekst zależą od GPU i rozmiaru modelu. Chcemy odpowiedzieć na pytania:
1. Jak szybkość generacji zależy od GPU i rozmiaru modelu?
2. Jak długi kontekst da się wykorzystać na danym GPU?
3. Jak rośnie przepustowość, gdy model obsługuje wiele zapytań naraz?

Nie badamy jakości odpowiedzi modeli, treningu ani różnic między silnikami inferencji.

## 2 Studia literaturowe

### 2.1 Wydajność inferencji
Czas generacji wynika z czasu odczytu wag i KV-cache z pamięci oraz z czasu obliczeń. Przy pojedynczym zapytaniu większość czasu zajmuje odczyt wag, dlatego większy batch zwiększa przepustowość - te same wagi są odczytywane raz dla wielu zapytań [1]. Według modelu roofline [6] faza prefill jest ograniczona mocą obliczeniową GPU, a faza decode przepustowością pamięci [3]. Wynika z tego prosta górna granica szybkości dekodowania: liczba tokenów na sekundę nie przekroczy przepustowości pamięci podzielonej przez rozmiar wag. W praktyce osiąga się ok. 55–60% tej granicy [7].

### 2.2 Silniki inferencji
Model można uruchomić bezpośrednio w bibliotece HF Transformers [8], ale wyspecjalizowane silniki inferencji są znacznie szybsze dzięki technikom takim jak:
- **continuous batching** [9] - nowe zapytania dołączają do batcha na bieżąco, zamiast czekać, aż skończą się wszystkie poprzednie;
- **PagedAttention** [10] - KV-cache jest przechowywany w małych blokach przydzielanych na bieżąco (jak strony pamięci w systemie operacyjnym), dzięki czemu prawie nie marnuje się pamięci;
- **FlashAttention** [11] - szybsze i oszczędniejsze pamięciowo liczenie mechanizmu uwagi.

Tabela 1: Wybrane silniki inferencji.

| Silnik | Cechy |
|---|---|
| HF Transformers | prosty i uniwersalny, bez specjalnych optymalizacji inferencji |
| vLLM [10] | PagedAttention, continuous batching, proste API w Pythonie |
| SGLang, TGI, TensorRT-LLM | serwery z podobnymi optymalizacjami; TensorRT-LLM wymaga budowania modelu pod konkretne GPU |
| llama.cpp | lekki silnik w C/C++, nastawiony na modele skwantyzowane i słabszy sprzęt |

### 2.3 Pomiar wydajności inferencji
Wydajność inferencji opisuje się zwykle trzema metrykami przedstawionymi w tabeli 2 [7], [12].

Tabela 2: Podstawowe metryki wydajności inferencji.

| Metryka | Co oznacza |
|---|---|
| TTFT (time to first token) | czas do wygenerowania pierwszego tokenu (głównie faza prefill) |
| TPOT (time per output token) | średni czas wygenerowania każdego kolejnego tokenu (faza decode) |
| Przepustowość [tok/s] | liczba tokenów generowanych na sekundę, także przy wielu zapytaniach naraz |

Metryki mierzy się, zmieniając rozmiar batcha i długość wejścia [12], [13]. Pomiary wykonuje się po rozgrzewce, ze stałą długością wejścia i wyjścia oraz z kilkoma powtórzeniami. Wybrane wyniki pomiarów z literatury przedstawia tabela 3.

Tabela 3: Wybrane wyniki z literatury.

| Źródło | GPU | Model (silnik) | Warunki | Wynik |
|---|---|---|---|---|
| [13] | A100 80 GB | Qwen2.5-7B (vLLM / HF) | 1 zapytanie, 2048 tokenów wyjścia | 84,3 / 40,4 tok/s |
| [13] | A100 80 GB | Qwen2.5-7B (vLLM) | 1 zapytanie, wejście 30 720 tokenów | 70,3 tok/s |
| [13] | A100 80 GB | Qwen2.5-32B (vLLM) | 1 zapytanie, 2048 tokenów wyjścia | 22,1 tok/s |
| [12] | A100 40 GB / H100 80 GB | Llama-3-8B (vLLM) | 1 zapytanie, wejście i wyjście po 128 tokenów | czas generacji 1,83 / 0,99 s |
| [12] | A100 40 GB | Llama-3-8B (vLLM) | batch 1 → 64 | przepustowość ×26,6 |
| [7] | A100 40 GB | MPT-7B | prompt 512 tokenów | TTFT 46 ms |

## 3 Opis rozwiązania

### 3.1 Model teoretyczny
Na podstawie zależności opisanych w p. 2.1 przed pomiarami policzymy dla każdego modelu i GPU wartości teoretyczne, z którymi porównamy wyniki pomiarów:
- pamięć wag *W* = liczba parametrów × 2 B (format BF16),
- KV-cache na token *k* = 2 ⋅ *L* ⋅ *n<sub>kv</sub>* ⋅ *d<sub>h</sub>* ⋅ 2 B, gdzie *L* - liczba warstw, *n<sub>kv</sub>* - liczba głów KV, *d<sub>h</sub>* - wymiar głowy,
- maksymalny kontekst ≈ (dostępna VRAM − *W*) / *k*,
- maksymalna szybkość dekodowania ≈ przepustowość pamięci GPU / *W*.

Tabela 4: Rozmiary wag i KV-cache wybranych modeli (BF16), policzone z ich konfiguracji.

| Model | Parametry [mld] | Wagi [GiB] | KV-cache na token [KiB] | KV-cache dla 32 768 tokenów [GiB] |
|---|---|---|---|---|
| Qwen2.5-1.5B | 1,54 | 2,9 | 28 | 0,88 |
| Qwen2.5-7B | 7,62 | 14,2 | 56 | 1,75 |
| Qwen2.5-14B | 14,77 | 27,5 | 192 | 6,00 |
| Qwen2.5-32B | 32,76 | 61,0 | 256 | 8,00 |

Przykładowo na karcie 24 GB model 7B zajmuje ok. 14 GiB, a w pozostałej pamięci mieści się KV-cache dla ok. 130 tys. tokenów. Qwen2.5 natywnie obsługuje jednak tylko 32 768 tokenów, więc na większych kartach kontekst ograniczałby model, a nie pamięć. Dlatego przy badaniu kontekstu włączymy rozszerzenie YaRN, które zwiększa ten limit do 131 072 tokenów [4], aby wykorzystać całą dostępną pamięć.

### 3.2 Sprzęt
W zależności od dostępności testy zostaną przeprowadzone na kartach od 8 GB do ok. 96 GB VRAM:
- komputery z kartami 8 GB i 24 GB,
- superkomputery PLGrid (możliwe karty A100 - 40/80 GB i H100 - 80/94 GB),
- klaster obliczeniowy Instytutu Informatyki PW (karty 96 GB)

Dokładny zestaw kart okaże się w trakcie projektu. Każdy test uruchamiamy na jednej karcie.

### 3.3 Przebieg badań
Do pomiarów używamy własnego narzędzia llmbench (p. 4). Na każdej maszynie uruchamiamy jedno polecenie (lokalnie lub jako zadanie w systemie kolejkowym SLURM na klastrze), które:
1. wykrywa GPU i wybiera modele Qwen2.5-Instruct (od 0,5B do 32B parametrów), które zmieszczą się w pamięci,
2. dla każdego modelu wykonuje trzy testy:
   - opóźnienie - jedno zapytanie z krótkim promptem: TTFT i TPOT,
   - skalowanie batcha - od 1 do 64 zapytań naraz: przepustowość,
   - skalowanie kontekstu - coraz dłuższy prompt (od 512 do 131 072 tokenów) aż do braku pamięci: maksymalny kontekst,
3. zapisuje wyniki, raport i wykresy.

Mierzymy metryki opisane w p. 2.3 (TTFT, TPOT, przepustowość), a dodatkowo maksymalny kontekst (najdłuższy prompt, który da się przetworzyć bez braku pamięci) i zużycie pamięci przez wagi i KV-cache. Pomiary wykonujemy po rozgrzewce, ze stałą długością wejścia i wyjścia oraz z kilkoma powtórzeniami. Wyniki z różnych GPU zostaną zestawione razem, a w końcowej dokumentacji zostaną porównane z modelem teoretycznym (p. 3.1) oraz z wynikami z literatury (tabela 3).

## 4 Implementacja (planowane technologie)
Do pomiarów wybieramy silnik vLLM, ponieważ pozwala skonfigurować potrzebne parametry: maksymalną długość kontekstu, część pamięci GPU przeznaczoną dla modelu, maksymalny rozmiar batcha, precyzję obliczeń oraz rozszerzenie kontekstu YaRN. Dodatkowo wykorzystuje techniki opisane w p. 2.2 i generuje tekst ok. 2 razy szybciej niż HF Transformers [13].

Tabela 5: Planowane technologie.

| Technologia | Zastosowanie |
|---|---|
| Python | język projektu |
| vLLM | silnik inferencji |
| PyTorch | obliczenia na GPU (wykorzystywany przez vLLM) |
| HF Transformers | odczyt konfiguracji modeli |
| Qwen2.5-Instruct (Hugging Face Hub) | otwarte modele w wielu rozmiarach (0,5B–32B) |
| nvidia-ml-py | wykrywanie GPU i odczyt zużycia pamięci |
| PyYAML | plik konfiguracyjny z parametrami testów |
| matplotlib | wykresy |

Pierwsza wersja narzędzia llmbench jest już gotowa. Składa się z modułów do wykrywania GPU (gpu.py), uruchamiania modelu w silniku inferencji (backends.py), wykonywania testów (bench.py), tworzenia raportów i wykresów (report.py) oraz interfejsu wiersza poleceń (cli.py). Wszystkie parametry testów (modele, długości promptów, rozmiary batcha, liczba powtórzeń) są w pliku configs/default.yaml i można je nadpisać flagami wiersza poleceń.

## 5 Zastosowane rozwiązania


| Problem | Rozwiązanie |
|---|---|
| Różne karty i liczby GPU | automatyczne wykrywanie; wybór modeli, których wagi zajmują do 80% łącznej pamięci VRAM |
| Stan vLLM pozostający po modelu, zwłaszcza przy wielu GPU | każda para (model, liczba GPU) działa w osobnym procesie z własnym logiem |
| Awaria lub brak pamięci w trakcie długiego zadania | zapis wyników po każdym teście i przebiegu; brak pamięci raportowany jako granica, pozostałe przebiegi są kontynuowane |
| Jednorazowe narzuty pierwszego wywołania | rozgrzewka przed każdym punktem pomiaru |
| Pomijanie fazy prefill dzięki pamięci podręcznej prefiksów | wyłączone `enable_prefix_caching` |
| Zmienna długość wejścia i wyjścia | losowe tokeny o dokładnej długości, generacja greedy ze stałą liczbą tokenów i ignorowanym EOS |
| Natywny limit 32 768 tokenów | rozszerzenie YaRN ×4; vLLM sam dobiera największy kontekst mieszczący się w KV-cache |
| Numeracja kart w zadaniach SLURM | mapowanie indeksów NVML według `CUDA_VISIBLE_DEVICES` |
| Ograniczone miejsce w katalogu domowym klastra | `slurm/env.sh` przenosi środowisko, cache i wagi modeli na duży dysk |

Tabela 6: Problemy techniczne i zastosowane rozwiązania.

## 6 Warunki pomiarów

Pomiary wykonano 12.12.2026 na superkomputerze Lem, na kartach **NVIDIA H100 94 GB** (93,6 GiB widoczne) w konfiguracjach 1, 2 i 4 GPU (tensor parallelism). Ustawienia: BF16, vLLM 0.35.0, PyTorch 2.14.0, sterownik 595.112.07, `gpu_memory_utilization` 0,9. Główny zestaw modeli to Qwen3 (0,6B–32B); Qwen2.5-7B i Llama-3-8B posłużyły do porównania z literaturą.



| Test | Wejście / wyjście [tokeny] | Zmienna | Powtórzenia |
|---|---|---|---|
| Opóźnienie | 128 / 128 | - | 3 (mediana) |
| Batch | 128 / 64 | batch 1–64 | 2 |
| Kontekst | 512–131 040 / 32 | długość wejścia | 1 |

Tabela 7: Parametry testów.


## 7 Wyniki

### 7.1 Jedna karta


| Model | TTFT [ms] | Decode, batch 1 [tok/s] | Wykorzystanie granicy | Przepustowość, batch 64 [tok/s] | Zysk z batcha | Maks. kontekst [tokeny] |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 6 | 592,0 | 27% | 20 180 | 35× | 131 040 |
| Qwen3-1.7B | 6 | 367,3 | 45% | 13 972 | 39× | 131 040 |
| Qwen3-4B | 8 | 192,3 | 46% | 7 727 | 41× | 131 040 |
| Qwen3-8B | 12 | 118,7 | 58% | 5 001 | 42× | 131 040 |
| Qwen3-14B | 18 | 69,9 | 62% | 2 987 | 43× | 131 040 |
| Qwen3-32B | 38 | 32,1 | 63% | 1 350 | 42× | 66 976 |

Tabela 8: Wyniki dla jednej karty H100.

- Modele 8B–32B osiągają 58–63% granicy z przepustowości pamięci. Dla mniejszych modeli wykorzystanie jest niższe, co sugeruje większy udział stałych narzutów w czasie kroku.
- Batch 64 zwiększa przepustowość 35–43 razy.
- Do 14B włącznie kontekst ogranicza model (131 072 tokenów z YaRN), a dla 32B pamięć karty.

Wykorzystanie granicy obliczono dla przepustowości pamięci 3350 GB/s (H100 SXM5). Dla wariantu 94 GB brak karty katalogowej, więc jest to założenie.

![Przepustowość Qwen3-8B w funkcji batcha](../results/lem_comparison/cmp_Qwen3-8B_tp1.png)

### 7.2 Wpływ długości kontekstu



| Model | TTFT: 512 | TTFT: 32 768 | TTFT: maks. | Decode: 512 | Decode: 32 768 | Decode: maks. |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0,006 s | 0,28 s | 3,5 s | 578 | 278 | 117 |
| Qwen3-1.7B | 0,006 s | 0,38 s | 4,0 s | 361 | 204 | 107 |
| Qwen3-4B | 0,011 s | 0,92 s | 9,7 s | 190 | 138 | 75 |
| Qwen3-8B | 0,015 s | 1,23 s | 11,0 s | 118 | 96 | 60 |
| Qwen3-14B | 0,025 s | 2,05 s | 16,9 s | 70 | 60 | 42 |
| Qwen3-32B | 0,057 s | 4,89 s | 13,9 s | 32 | 28 | 26 |

Tabela 9: TTFT i szybkość dekodowania [tok/s] w zależności od długości wejścia (batch 1).

Maksymalna długość to 131 040 tokenów, a dla Qwen3-32B 66 976.

- TTFT rośnie szybciej niż liniowo. Dla Qwen3-8B wydłużenie wejścia z 65 tys. do 131 tys. tokenów zwiększa TTFT 3,2 razy.
- Długi kontekst spowalnia generację. Dla Qwen3-8B przy 131 tys. tokenów spada ona o połowę względem 512 tokenów.

![TTFT w funkcji długości kontekstu](../results/lem/h100-94gb_vllm_20261212-230619_6579673/context_ttft.png)

### 7.3 Pojemność KV-cache



| Model | KV na token [KiB] | Teoria [tys. tokenów] | vLLM [tys. tokenów] | Różnica |
|---|---|---|---|---|
| Qwen3-0.6B | 112 | 775 | 742 | −4% |
| Qwen3-1.7B | 112 | 753 | 721 | −4% |
| Qwen3-4B | 144 | 559 | 528 | −6% |
| Qwen3-8B | 144 | 502 | 472 | −6% |
| Qwen3-14B | 160 | 372 | 339 | −9% |
| Qwen3-32B | 256 | 95 | 67 | −29% |

Tabela 10: Pojemność KV-cache według modelu teoretycznego i vLLM.

Model teoretyczny pomija pamięć aktywacji i narzut CUDA, dlatego zawyża pojemność. Dla modeli do 14B błąd nie przekracza 9%. Przyczyna większej rozbieżności dla 32B nie została ustalona.


### 7.4 Wiele kart (tensor parallelism)



| Model | Decode, batch 1: 1 / 2 / 4 GPU [tok/s] | Przepustowość, batch 64: 1 / 2 / 4 GPU [tok/s] | Przyspieszenie przy batchu 1 |
|---|---|---|---|
| Qwen3-4B | 192 / 285 / - | 7 727 / 10 443 / - | 1,48× (2 GPU) |
| Qwen3-8B | 119 / 191 / 282 | 5 001 / 7 277 / 10 615 | 2,37× (4 GPU) |
| Qwen3-14B | 70 / 119 / - | 2 987 / 4 682 / - | 1,71× (2 GPU) |
| Qwen3-32B | 32 / 58 / 97 | 1 350 / 2 262 / 3 852 | 3,02× (4 GPU) |

Tabela 11: Skalowanie na 1, 2 i 4 kartach.

Skalowanie jest podliniowe i lepsze dla większych modeli. Dla Qwen3-32B już druga karta usuwa ograniczenie pamięci: maksymalny kontekst rośnie z 67 tys. do 131 tys. tokenów.

![Qwen3-32B na 4 kartach](../results/lem_comparison/cmp_Qwen3-32B_tp4.png)

## 8 Porównanie z literaturą

Wartość 1,00 oznacza wynik identyczny z opublikowanym.



| Protokół | Sprzęt odniesienia | Nasz wynik / literatura |
|---|---|---|
| Qwen2.5-7B, batch 1, wejście 1–30 720 [13] | A100 80 GB, przeskalowane przepustowością pamięci | 0,94–0,98 |
| Llama-3-8B, 1 GPU, batch 1 [12] | H100 80 GB | 0,96–0,98 |
| Llama-3-8B, 1 GPU, batch 1 [12] | A100 40 GB, przeskalowane przepustowością pamięci | 0,82–0,84 |
| Llama-3-8B, 1 GPU, batch 16–64 [12] | H100 80 GB | 1,03–1,18 |
| Llama-3-8B, 2 GPU [12] | H100 80 GB | 1,31–1,63 |
| Llama-3-8B, 4 GPU [12] | H100 80 GB | 1,64–2,18 |

Tabela 12: Stosunek naszych wyników do wyników z literatury.

Zgodność z H100 przy jednej karcie i batchu 1 potwierdza poprawność metody w tej konfiguracji. Przy wielu kartach uzyskujemy wyraźnie wyższe wyniki; możliwe przyczyny to nowsza wersja vLLM i inne połączenie między kartami, czego nie weryfikowaliśmy. 


**Dalsze prace**
- Pomiary na kartach 8 GB, 24 GB i A100 oraz analiza zależności od przepustowości pamięci.
- Wyjaśnienie rozbieżności pojemności KV-cache dla modelu 32B i wyników dla wielu kart.
- Batch większy niż 64 i powtórzenia w teście kontekstu.

## 9 Odtworzenie wyników
```bash
python -m llmbench run                                        # pełny benchmark
python -m llmbench run --config configs/anchor_qwen25.yaml    # protokół kontrolny [13]
python -m llmbench run --config configs/anchor_llama3.yaml    # protokół kontrolny [12]
python -m llmbench compare results/lem/* --out results/lem_comparison
```
Zadania SLURM uruchamia `slurm/run.sh`. Surowe dane: `results/lem/*/results.json`, wraz z plikami `config.yaml`.
