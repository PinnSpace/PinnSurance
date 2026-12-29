# Kjøreliste (`RUN_QUEUE.md`)

Status for tunge **PinnSurance**-kjøringer på **NVIDIA GeForce RTX 2080 (8 GB VRAM)**. Alle kjøringer i fase 3 er fullført og kontrollert. Åpent arbeid står i del 2.

Tallene er hentet fra `results/*.json` og `results_exp_*/`. Metode og forbehold står i [docs/methodology.md](docs/methodology.md). Kontroller tallene med `python scripts/verify_docs_consistency.py`.

> **Les intervallene riktig.** Alle primal–dual-intervaller her er numeriske og dekker bare utvalgsfeil (Monte Carlo). De dekker ikke tidssteg, tilstandsgitter eller endelig antall handlinger.

---

## 1. Fullført ✅

### Faseoversikt

| Status | Fase | Innhold |
|:---:|---|---|
| ✅ | Fase 0 | Grunnkjøringer med tre frø og 60 PINO-kontrakter |
| ✅ | Fase 1 | Matematisk diagnose og Astra runde 1 (14 store innvendinger, ikke godkjent) |
| ✅ | Fase 2 | Kodefikser fra runde 1 |
| ✅ | Fase 3 | Nye GPU-kjøringer med fiksene, se under |
| ✅ | Fase 5 | Teknisk rapport ([PDF](docs/pinnsurance_report.pdf), [LaTeX](docs/pinnsurance_report.tex)) og synkronisering av README, metode og kjøreliste mot JSON-filene |
| ⏳ | Fase 6 | Astra runde 2 og videre arbeid, se del 2 |

### Fase 3-kjøringer (CUDA)

| Status | Jobb | Målt tid | Nøkkelresultat |
|:---:|---|---:|---|
| ✅ | Alle enhetstester | **146,7 s** | **398/398** bestått (konsollresultat, ikke lagret i JSON) |
| ✅ | Ratchet: gamle nett, eksakt verdi ved `w = 0` | **176,5 s** | Parvis gevinst for policyen: **+45.35 ± 0.33 / +38.93 ± 0.42 / +41.31 ± 0.59 bps** på 300 000 stier per frø |
| ✅ | `ratchet4d`: trent på nytt, frø 2026–2028 | **1 095,7 s** | 2D-feil mot FD: 36.6 → **10.6 bps**. Egen policy mot 2D-FD-policy: −29.7 → **+12.7 bps**. PINN − egen policy: +84.7 → **+30.7 bps**. Prisen ligger i intervallet for **3/3 frø** |
| ✅ | Pilot med sterkere formstraff (`results_exp_plain/`) | 778,8 s | Verste Γ-brudd 11–17× mindre, men medianfeilen i 2D gikk fra 5.79 til 14.28 bps. **Ikke tatt i bruk** |
| ✅ | Dual-gap med høyt budsjett (`run_gap_tightening.py`) | **758,3 s** | 95 %-bredde: **14.93 / 14.21 / 20.02 bps**, alle tre priser innenfor |
| ✅ | `dual_fl` med ny straff | **163,2 s** | 95 %-bredde: **17.2 / 17.1 / 20.2 bps**, alle tre priser for frø 2026 innenfor |
| ✅ | PINO v4: 60/60 sertifikater | **1 441,5 s** | Snitt UB − LB +19.1 bps, 95 %-bredde 30.4 bps. Bare **65 %** av prisene ligger innenfor |
| ✅ | `run_v3_modules.py --sr-points 4096` | **478,3 s** | Se egen tabell under |
| ✅ | Figur 8 og dashboard | få sekunder | Oppdatert med de nye tallene |

### Plain QVI-PINN og PINO v4 (fase 0, fortsatt gjeldende)

| Status | Steg | Målt tid (tre frø) | Pris, snitt ± std | Policyverdi (OOS), snitt ± std |
|:---:|---|---:|---:|---:|
| ✅ | `pinn2d` | 364,9 s | 1.02198 ± 0.00045 | 1.02201 ± 0.00018 |
| ✅ | `pinn4d` | 449,3 s | 1.02682 ± 0.00090 | 1.02610 ± 0.00038 |
| ✅ | `pinn5d` | 444,8 s | 1.02362 ± 0.00170 | 1.02343 ± 0.00020 |

- **2D, frø 2026:** 0.498 bps fra FD ved start. Medianfeilen på flaten er 5.795 bps og maksfeilen 36.147 bps. PDE-avviket er 13.9 % høyere enn for Adam.
- **Frø 2028 ligger utenfor intervallet i alle tre dimensjoner:** 0.9 bps (2D), 2.3 bps (4D) og 13.1 bps (5D).
- **PINO v4 på 60 usette kontrakter:** RMSE 32.8 bps. Mot v2: −5.8 ± 2.5 bps, som ikke består Bonferroni (`p ≈ 0.023` mot `0.0167`). Mot v3: −1.6 ± 3.1 bps, ikke signifikant. 15/60 priser ligger mer enn 2 SE under verdien av egen policy.

### Utvidede moduler (`v3_modules_metrics.json`)

| Status | Modul | Nøkkelresultat |
|:---:|---|---|
| ✅ | H1-HW-paritet, 5 regimer × 35 priser | RMSE 6.3–23.2 bps mot 31.5–98.5 bps for ren Heston |
| ✅ | `TimeDependentHW1F` | Frittstående demonstrasjon av kurvetilpasning. Brukes ikke av løserne |
| ✅ | SR 26-2 (avløste SR 11-7 den 17. april 2026) | 9 sjekkpunkter × 118 snitt × 4 096 punkter. **PDE-kravet: 9/9 bestått** (RMS høyst 3.49e-3). **Formkravet: 0/9 bestått**, 107–118 av 118 snitt feiler |
| ✅ | IFRS 17 | Ikke-finansiell RA: $90.69 (bestand) og $110.08 (nysalg). Nysalget er lønnsomt også uten påslag. Markedsbasert RA ($3,860.46 og $6,961.09) er bare en illustrasjon |
| ✅ | Solvency II, ett år frem | 99,5 % VaR **$26,501** med 50 000 scenarier. Dobbel aldring er rettet |
| ✅ | Solvency II, QMC + IS | **$24,205 ± $71** med 32 replikater. FP32 avviker høyst 0.0237 bps i pris |
| ✅ | FD-konvergens, fem nivåer | Standardgitteret avviker −0.173 bps fra Richardson og høyst 0.780 bps fra fineste gitter. Dette er en sensitivitet, ikke en feilgrense |
| ✅ | Gammahedge, 50 000 stier | Uten kostnader: 85.8→33.1, 90.1→38.8 og 83.0→31.7 bps. Med 10 bps på fire ben **snur resultatet**: 104.2→142.7, 104.9→141.7 og 97.3→132.4 bps |
| ✅ | Rettferdig gebyr | 12/12 røtter. MC-kontroll: prisavvik høyst 17.3 bps, gebyravvik høyst 5.87 bp |
| ✅ | Fri rand for gjenkjøp | 9/9 punkter ved `k=1`, `w*` = 2.0992 i basispunktet. Ingen rand ved `k=5`, som forventet |
| ✅ | Arkitektur- og løserablasjon | `rwf_mlp` best med medianfeil 9.68 bps (ett frø, 25 steg) |

57 ikke-endelige verdier er lagret som `null` i denne filen: 22 gjelder diagnosefeltet `var_995_raw_cdf`, og 35 gjelder randen ved `k=5` som ikke finnes.

### Tidligere grunnkjøringer (Adam, v1/v2)

| Status | Steg | Målt tid | Nøkkelresultat |
|:---:|---|---:|---|
| ✅ | `run_all_experiments.py --stages 1` | **61,8 s** | 2D Adam-PINN: 9,70 bps fra FD |
| ✅ | `--stages 2a` | **126,1 s** | 4D Adam-PINN: OOS 1.02489 |
| ✅ | `--stages 2b` | **118,0 s** | 5D Adam-PINN: OOS 1.02041 |
| ✅ | `--stages 3` (kun v2-trening) | **229,9 s** | FiLM-PINO v2, grunnlaget for v3 og sammenligningen med v4 |
| ✅ | `run_upgrades.py --stages dual solvency2` | **102,7 s** | 500 mill. prisinger på 68,0 s. SCR $242,242 ± $3,278. Tallet for ett år frem fra denne kjøringen er **erstattet** |

---

## 2. Åpent arbeid

### Fase 6

| # | Jobb | Hvorfor |
|---:|---|---|
| 1 | **Astra runde 2** | Ny kritisk gjennomgang etter fase 3 og dokumentasjonen. Runde 1 ble ikke godkjent |
| 2 | **Rett `standard`-oppsettet for plain 2D/4D/5D** | Oppsettet i `run_fltorch_benchmarks.py` inneholder fortsatt pilotens innstillinger, ikke dem som ga tallene i `results/`. Se 2.1 |
| 3 | **10 treningsfrø** for plain-modellene og ratcheten | Tre frø er for få til å beskrive spredningen, særlig i 5D |
| 4 | **Nettverk som er monotont og konvekst ved konstruksjon** | Formstraffen hjelper ikke nok: 0/9 sjekkpunkter består. Gjelder bare plain-kontrakten, fordi en ratchet med tak ikke trenger å være konveks |
| 5 | Ratchet som alltid er verdt minst like mye som plain | 93 / 48 / 127 av 2 196 gitterpunkter bryter dette, verst −69.6 bps |
| 6 | Ny kjøring av `dvr`-hedgene fra v1/v2 og `pinn4d` | De ble kjørt før varianseswappen ble sentrert riktig |

### Valgfritt

| # | Jobb | Hvorfor |
|---:|---|---|
| 7 | Ablasjon av `hw_gompertz` med flere rader | Lagre et resultat som i dag bare er en utviklingsobservasjon |
| 8 | Flere treningsfrø for PINO v4 | Alle 60 kontrakter bruker samme trente modell |
| 9 | Ett år frem med 10 000 kontrakter | Gi et tall som kan sammenlignes med den store porteføljen |
| 10 | Kalibrering mot ekte markedsdata | Alle tilpasninger bruker til nå syntetiske data |
| 11 | Trening av 4D GLWB | Løseren finnes, men ingen ferdig trent pris |

> **Bruk alltid en egen `--out-dir`** når du trener på nytt. Da blir ikke de kontrollerte filene i `results/` overskrevet.

Kjør dette først i hver økt:

```powershell
cd C:\Users\garde\Desktop\PinnSurance
$env:PYTHONPATH = "src;tests"
```

### 2.1 Flere frø for plain QVI-PINN

Rett først oppsettet i `FLTORCH_PRESETS["standard"]` for `pinn2d`, `pinn4d` og `pinn5d` til verdiene bak tallene i `results/`:

- `n_no_arb=1024`, `no_arb_weights=(1.0, 0.5, 6.0)`, `no_arb_margin=0.0`
- `n_rad_passes=2`, `inception_fraction=0.10`

Tre av disse kan også settes med flagg, men vektene og marginen kan bare endres i koden:

```powershell
python scripts/run_fltorch_benchmarks.py --mode standard --stages pinn2d pinn4d pinn5d --device cuda --pinn-seeds 2026 2027 2028 --pinn-n-no-arb 1024 --pinn-n-rad-passes 2 --pinn-inception-frac 0.10 --out-dir results_seeds
```

Resultatet blir ikke helt likt det gamle, fordi punktutvalget for formstraffen og valget av beste iterasjon er endret siden. Regn med rundt 2,5 minutter per frø i 4D og 5D og 2 minutter i 2D.

### 2.2 Flere frø for ratcheten

```powershell
python scripts/run_fltorch_benchmarks.py --mode standard --stages ratchet4d --device cuda --ratchet-seeds 2026 2027 2028 2029 2030 --out-dir results_ratchet_seeds
```

Ett frø tar rundt 6 minutter. Kopier `results/fltorch_metrics.json` og `results/checkpoints/` til den nye mappen først hvis de tre ferdige frøene skal gjenbrukes.

### 2.3 Gjenta kjøringene fra fase 3

```powershell
python scripts/run_fltorch_benchmarks.py --mode standard --stages dual_fl
python scripts/run_gap_tightening.py
python scripts/run_fltorch_benchmarks.py --mode standard --stages pino_v4 --pino-eval-only --pino-refresh-certs
python scripts/run_v3_modules.py --sr-points 4096
```

`--mode quick` og `--ablation-mode quick` skriver til `results_quick/` og nekter å skrive til `results/` uten `--force-overwrite`. `run_all_experiments.py` og `run_upgrades.py` har ingen slik sperre.

### 2.4 Ablasjon av `hw_gompertz`

På 2D-testen med fem perioder reduserer baselinen avviket mot FD med 12,04×. I 10D-modellen med ti perioder tapte den likevel mot `linear` under utviklingen. Tren begge med samme, større radbudsjett:

- `48 × 3` har `p` = 5 426. `n_pde=8192, n_term=6656, n_bc=384` gir 16 384 rader og holder seg under grensen `rows * p <= 10^8`.
- Endre `baseline_mode`, nettverk og radantall for `pino_v4` i `FLTORCH_PRESETS["standard"]`, og kjør én gang for hver baseline med hver sin `--out-dir`.
- De 60 kontraktene bestemmes av frøet. Behold derfor `--seed 2026` i begge kjøringene.

### 2.5 Ekte markedsdata

Krever volatilitetsflate, rentekurve og caplet-priser fra samme dato. Bruk `calibrate_heston_hw_market` og `calibrate_hw1f_to_curve_and_caplets`, og rapporter feilen på instrumenter som ikke var med i tilpasningen. QVI-løserne bruker fortsatt konstant `theta_r`.

### 2.6 4D GLWB

Bruk `FLRatchetQVIPINN(dim=4, enable_ratchet=False, glwb_mode=True)`. Valider først i 2D mot FD-referansen 1.43953. Det finnes ikke noe ferdig steg for dette i skriptene.

---

## 3. Hurtigsjekk etter nye kjøringer

```powershell
$env:PYTHONPATH = "src;tests"
python -m unittest discover -s tests -v        # forventet: 398 tester, OK
python scripts/verify_docs_consistency.py      # forventet: 0 mismatches
```
