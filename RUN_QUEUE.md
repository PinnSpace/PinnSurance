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
| ✅ | Fase 6a (`shape_convex` v2) | Strukturell konveks/monoton `FLShapePeriodNet` v2 i 2D/4D/5D: **`9/9` SR 26-2 PASS (`0/118`)**, **`9/9` frø i `CI95`**, justert `standard`-preset (`0` avvik / 12 frø), $V_{wa} \le 0$ kill-test + `BaseGridFD`-kontroll, frittstående metodeartikkel ([PDF](docs/shape_preserving_fl_qvi_paper.pdf), [LaTeX](docs/shape_preserving_fl_qvi_paper.tex)) |
| ✅ | Fase 6a, revisjon | Fempunkts revisjon av metodeartikkelen (`results_exp_paper/`): felles formel i 2D/4D/5D, rettet 5D-hale over `w_max` (`B -> E`), ablasjon, forfinede intervaller, 5 frø og 2 regimer. **`436/436`** CUDA-tester |
| ⏳ | Fase 6b | Videre arbeid (ratchet residual-dominans med flere LM-steg, PINO, 10 frø, ny gjennomgang), se del 2 |

### `shape_convex` v2-kjøringer (CUDA, gjeldende `results/`)

| Status | Jobb | Målt tid | Nøkkelresultat |
|:---:|---|---:|---|
| ✅ | Alle enhetstester | **170,6 s** | **436/436** bestått (konsollresultat, ikke lagret i JSON) |
| ✅ | `pinn2d` (`shape_convex`, 3 frø) | **162,1 s** | `1.02218 ± 0.00004` (`OOS 1.02225 ± 0.00019`). Frø 2026: **0.779 bps** fra FD, median **0.681 bps**, maks **15.683 bps**, PDE **1.87e-16** |
| ✅ | `pinn4d` (`shape_convex`, 3 frø) | **437,1 s** | `1.02649 ± 0.00008` (`OOS 1.02671 ± 0.00007`), PDE `6.80e-04` |
| ✅ | `pinn5d` (`shape_convex`, 3 frø) | **851,3 s** | `1.02423 ± 0.00016` (`OOS 1.02379 ± 0.00036`), PDE `1.80e-03`. Trent på nytt med rettet hale, prisene er uendret |
| ✅ | `dual_fl` (frø 2026) | **303,0 s** | 95 %-bredde: **8.7 / 12.4 / 11.2 bps** (med to desimaler `8.73 / 12.45 / 11.20`). **`9/9` frø ligger innenfor** (`+0.0 bps` utenfor) |
| ✅ | `run_v3_modules.py --sr-points 4096` | **664,3 s** | **SR 26-2: `9/9` PASS (`0/118` feilede snitt, `0/0/0` Δ/Γ/$V_a$-brudd)**! Se egen tabell under |
| ✅ | Submodularitet kill-test ($V_{wa} \le 0$, CPU) | **~58 s** | `interior tau>0` maks `rect`: `0.1485 → 0.0714 → 0.0170 bps` (`641×201×160`); hotspot-feil `-0.046 bps` (`tau>0`), `+0.254 bps` (`tau=0`), `+0.617 bps` ved `t=0` og median `0.654 bps`. `BaseGridFD` + lukket-form $k=9$-kontroll gir `< 1e-9 bps` (kubisk interpolasjonsartefakt i `FD2DSolver`; antakelsen er fortsatt ubevist) |
| ✅ | Figur 8 og dashboard | få sekunder | Oppdatert med `shape_convex` v2 og `9/9` SR 26-2 PASS (`5.2e+12x lower` i panel (b)) |
| ✅ | Metodeartikkel (`shape_preserving_fl_qvi_paper.pdf`) | — | Tidsskriftklar versjon med appendiks. Tall kontrolleres med `build_shape_paper_tables.py --check` |

### Revisjonskjøringer (`results_exp_paper/`, CUDA)

Alle er kjørt med `scripts/run_paper_revision_experiments.py` på samme maskin (RTX 2080, i7-9700K).

| Status | Steg | Målt tid | Nøkkelresultat |
|:---:|---|---:|---|
| ✅ | `hardware_rwf` + `ablation4d` | **2 378,0 s** | Likt 4D-budsjett: `shape_s8_a10` mot `rwf_47x3_nopen` gir PDE `6.87e-04` mot `2.62e-03`, OOS `1.02670` mot `1.02612` og `0/118` mot `118/118` feilede snitt, men tar `144.0 s` mot `68.9 s`. Alle fem basisvarianter består `0/118`; fire strikes er for lite |
| ✅ | `dual_refine` (600 000 / 512 stier) | **8 189,5 s** | 95 %-bredde på `shape_convex`: **3.12 / 7.08 / 9.75 bps** (gitter 161×81 / 161×81 / 101×51). Fra 161×81 til 201×101 endres øvre grense bare `0.01–0.05 bps` |
| ✅ | `seeds5` (frø 2026–2030) | **1 142,7 s** | **`15/15`** består formkravet, **`15/15`** i standardintervallet, **`14/15`** i det forfinede. 4D-frø 2030 ligger 0.9 bps under |
| ✅ | `regimes4d` (A og B) | **2 201,4 s** | **`3/3`** frø innenfor i begge regimer (bredde 14.85 og 5.43 bps). Strengt formkrav: `0/118` mot `118/118` feilede snitt for `rwf_mlp` (112 og 114 med 99 %-kravet). Gevinst mot statisk policy: `+205.9 bps` i A, `+0.02 bps` i B |

### Fase 3-kjøringer (CUDA, ratchet & historiske referanser)

| Status | Jobb | Målt tid | Nøkkelresultat |
|:---:|---|---:|---|
| ✅ | Ratchet: gamle nett, eksakt verdi ved `w = 0` | **176,5 s** | Parvis gevinst for policyen: **+45.35 ± 0.33 / +38.93 ± 0.42 / +41.31 ± 0.59 bps** på 300 000 stier per frø |
| ✅ | `ratchet4d`: trent på nytt, frø 2026–2028 | **1 095,7 s** | 2D-feil mot FD: 36.6 → **10.6 bps**. Egen policy mot 2D-FD-policy: −29.7 → **+12.7 bps**. PINN − egen policy: +84.7 → **+30.7 bps**. Prisen ligger i intervallet for **3/3 frø**. Dominansbrudd på 2 196-gitteret: `93 / 48 / 127` (verst `-69.6 bps`) |
| ✅ | Pilot med sterkere formstraff (`results_exp_plain/`) | 778,8 s | Verste Γ-brudd 11–17× mindre, men medianfeilen i 2D gikk fra 5.79 til 14.28 bps. **Ikke tatt i bruk** |
| ✅ | Dual-gap med høyt budsjett (`run_gap_tightening.py`, `rwf_mlp`) | **758,3 s** | 95 %-bredde: **14.93 / 14.21 / 20.02 bps**, alle tre `rwf_mlp`-priser innenfor |
| ✅ | PINO v4: 60/60 sertifikater | **1 441,5 s** | Snitt UB − LB +19.1 bps, 95 %-bredde 30.4 bps. Bare **65 %** av prisene ligger innenfor |

- **PINO v4 på 60 usette kontrakter:** RMSE 32.8 bps. Mot v2: −5.8 ± 2.5 bps, som ikke består Bonferroni (`p ≈ 0.023` mot `0.0167`). Mot v3: −1.6 ± 3.1 bps, ikke signifikant. 15/60 priser ligger mer enn 2 SE under verdien av egen policy.
- **Ratchet residual-dominans (`results_exp_ratchet_dom/`):** `0/2 196` dominansbrudd på alle tre frø og strammere gap (`56.7 / 50.1 / 41.2 bps`), men kun `1/3` i `CI95` ved `48/24` LM-steg. **Ikke tatt i bruk ennå.**

### Utvidede moduler (`v3_modules_metrics.json`)

| Status | Modul | Nøkkelresultat |
|:---:|---|---|
| ✅ | H1-HW-paritet, 5 regimer × 35 priser | RMSE 6.3–23.2 bps mot 31.5–98.5 bps for ren Heston |
| ✅ | `TimeDependentHW1F` | Frittstående demonstrasjon av kurvetilpasning. Brukes ikke av løserne |
| ✅ | SR 26-2 (avløste SR 11-7 den 17. april 2026) | 9 `shape_convex`-sjekkpunkter × 118 snitt × 4 096 punkter. **PDE-kravet: 9/9 bestått** (RMS høyst 3.77e-3). **Formkravet: 9/9 bestått**, **0/118** snitt feiler, `0/0/0` brudd! (Gammel `rwf_mlp`: `0/9`, 107–118/118 feilet) |
| ✅ | IFRS 17 | Ikke-finansiell RA: $90.69 (bestand) og $110.08 (nysalg). Nysalget er lønnsomt også uten påslag. Markedsbasert RA ($3,860.46 og $6,961.09) er bare en illustrasjon |
| ✅ | Solvency II, ett år frem | 99,5 % VaR **$26,501** med 50 000 scenarier. Dobbel aldring er rettet |
| ✅ | Solvency II, QMC + IS | **$24,205 ± $71** med 32 replikater. FP32 avviker høyst 0.0237 bps i pris |
| ✅ | FD-konvergens, fem nivåer | Standardgitteret avviker −0.173 bps fra Richardson og høyst 0.780 bps fra fineste gitter. Dette er en sensitivitet, ikke en feilgrense |
| ✅ | Gammahedge, 50 000 stier | Uten kostnader: 83.6→26.0, 80.7→26.6 og 83.0→31.7 bps. Med 10 bps på fire ben **snur resultatet**: 108.0→153.7, 102.0→142.9 og 97.3→132.4 bps |
| ✅ | Rettferdig gebyr | 12/12 røtter. MC-kontroll: prisavvik høyst 17.3 bps, gebyravvik høyst 5.87 bp |
| ✅ | Fri rand for gjenkjøp | 9/9 punkter ved `k=1`, `w*` = 2.1163 i basispunktet. Ingen rand ved `k=5`, som forventet |
| ✅ | Arkitektur- og løserablasjon | `rwf_mlp` best med medianfeil 9.68 bps (ett frø, 25 steg) |

`json_nonfinite_conversions` er nå `0` (22 unådde `var_995_raw_cdf`-verdier og 35 fraværende `k=5`-randpunkter normaliseres eksplisitt til `null` før lagring).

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
| 1 | **Ratchet residual-dominans med flere LM-steg** | `0/2 196` brudd allerede nådd (`results_exp_ratchet_dom/`), men `1/3` i `CI95` ved `48/24` steg |
| 2 | **10 treningsfrø** for plain-modellene og ratcheten | Plain har nå fem frø og ratcheten tre. Det er fortsatt få til å beskrive spredningen i full detalj |
| 3 | **Astra runde 2** | Ny kritisk gjennomgang etter revisjonen av metodeartikkelen |
| 4 | Ny kjøring av `dvr`-hedgene fra v1/v2 og `pinn4d` | De ble kjørt før varianseswappen ble sentrert riktig |

### Valgfritt

| # | Jobb | Hvorfor |
|---:|---|---|
| 5 | Ablasjon av `hw_gompertz` med flere rader | Lagre et resultat som i dag bare er en utviklingsobservasjon |
| 6 | Flere treningsfrø for PINO v4 | Alle 60 kontrakter bruker samme trente modell |
| 7 | Ett år frem med 10 000 kontrakter | Gi et tall som kan sammenlignes med den store porteføljen |
| 8 | Kalibrering mot ekte markedsdata | Alle tilpasninger bruker til nå syntetiske data |
| 9 | Trening av 4D GLWB | Løseren finnes, men ingen ferdig trent pris |

> **Bruk alltid en egen `--out-dir`** når du trener på nytt. Da blir ikke de kontrollerte filene i `results/` overskrevet.

Kjør dette først i hver økt:

```powershell
cd C:\Users\garde\Desktop\PinnSurance
$env:PYTHONPATH = "src;tests"
```

### 2.1 Flere frø for plain `shape_convex` QVI-PINN

`FLTORCH_PRESETS["standard"]` matcher nå alle 12 publiserte plain- og ratchet-frø uten avvik (kontrollert av `test_standard_presets`):

```powershell
python scripts/run_fltorch_benchmarks.py --mode standard --stages pinn2d pinn4d pinn5d --device cuda --pinn-seeds 2026 2027 2028 --out-dir results_seeds
```

Regn med ca. 54 s per frø i 2D, 146 s i 4D og 284 s i 5D. Frø 2029 og 2030 finnes allerede i `results_exp_paper/checkpoints/`.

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
python -m unittest discover -s tests -v        # forventet: 436 tester, OK
python scripts/verify_docs_consistency.py      # forventet: 0 mismatches
```
