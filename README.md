# RTVSlo Napovedovanje Komentarjev

Ta projekt omogoča napovedovanje števila komentarjev na člankih RTVSlo z uporabo modelov strojnega učenja. Koda je implementirana v Pythonu in uporablja knjižnico PyTorch za učenje in evalvacijo.

## Predpogoji

Pred zagonom kode poskrbite, da imate nameščeno naslednje:

1. **Python 3.8 ali novejši**
2. **Potrebne Python knjižnice**:
   - `numpy`
   - `pandas`
   - `scipy`
   - `matplotlib`
   - `torch`
   - `scikit-learn`
   - `shap`

Knjižnice lahko namestite z naslednjim ukazom:

```bash
pip install numpy pandas scipy matplotlib torch scikit-learn shap
```

3. **Podpora za GPU (opcijsko)**:
   - Če imate GPU, združljiv s CUDA, bo koda samodejno uporabljala GPU za hitrejše učenje in napovedovanje.

## Priprava okolja

1. Klonirajte repozitorij ali prenesite datoteke kode.
2. Prepričajte se, da so v delovni mapi prisotne naslednje datoteke:
   - `final.py` (glavna datoteka kode)
   - `rtvslo_train.json.gz` (podatki za učenje)
   - `rtvslo_test.json.gz` (podatki za testiranje)

3. Ustvarite mapo za shranjevanje modelov:

   ```bash
   mkdir models_test
   ```

## Zagon kode

1. **Učenje modelov**:
   Koda bo samodejno izvedla učenje modelov, če ti še niso shranjeni v mapi `models_test`. Za začetek učenja zaženite:

   ```bash
   python final.py
   ```

2. **Napovedovanje z naučenimi modeli**:
   Po učenju bo koda uporabila shranjene modele za napovedovanje števila komentarjev na testnih podatkih. Napovedi bodo shranjene v datoteko `predictions_t_test.txt`.

3. **Izhod**:
   - Napovedi bodo shranjene v datoteko `predictions_t_test.txt` v delovni mapi.
   - Če so modeli že naučeni, bo koda preskočila fazo učenja in neposredno izvedla napovedovanje.

## Struktura kode

- **`RTVSlo_Maker`**: Razred za ustvarjanje in učenje posameznih regresijskih modelov.
- **`RTVSlo`**: Razred za upravljanje več modelov, njihovo učenje in združevanje napovedi.
- **`torch_fit`**: Funkcija za učenje PyTorch modelov z zgodnjim ustavljanjem.
- **`extract`**: Funkcija za predobdelavo in ekstrakcijo značilk iz podatkov.
- **`find_avg_authors` / `find_avg_topics`**: Funkciji za izračun povprečnega števila komentarjev za avtorje in teme.
- **`shap_explain`**: Funkcija za razlago napovedi modelov z uporabo SHAP vrednosti.

## Prilagoditve

- **Vrste modelov**:
  Izbirate lahko med različnimi arhitekturami modelov, kot so `linear`, `deep`, `better`, `even_better` in `simple_attention`. Spremenite slovar `model_classes` v razdelku `__main__`, da dodate ali odstranite modele.

- **Predobdelava podatkov**:
  Funkcija `extract` obravnava predobdelavo podatkov. Lahko jo prilagodite za vključitev dodatnih značilk ali spremembo obstoječih.

- **Hiperparametri**:
  Prilagodite hiperparametre, kot so hitrost učenja, velikost serije in število epoh, z urejanjem inicializacije razredov `RTVSlo` ali `RTVSlo_Maker`.

## Primer izhoda

Po zagonu kode boste videli dnevnike, ki prikazujejo napredek učenja in validacijsko izgubo. Ko so napovedi zaključene, se bo prikazalo naslednje sporočilo:

```
Predictions saved to predictions_t_test.txt
```

## Odpravljanje težav

- **Manjkajoči podatki**:
  Prepričajte se, da sta datoteki `rtvslo_train.json.gz` in `rtvslo_test.json.gz` prisotni v delovni mapi.

- **Napake CUDA**:
  Če naletite na napake, povezane s CUDA, preverite, ali so vaši GPU gonilniki posodobljeni in ali je PyTorch nameščen s podporo za GPU. Alternativno lahko kodo prisilite, da se izvaja na CPU, tako da spremenite spremenljivko `device` v kodi:

  ```python
  device = torch.device("cpu")
  ```

- **Težave s knjižnicami**:
  Če naletite na napake, povezane z manjkajočimi knjižnicami, poskrbite, da so vse potrebne knjižnice nameščene z ukazom `pip install`, kot je navedeno zgoraj.

## Avtor

Razvil Vid za projekt napovedovanja komentarjev RTVSlo.
