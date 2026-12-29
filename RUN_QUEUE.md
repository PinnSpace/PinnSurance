# Kjøreliste (`RUN_QUEUE.md`)

Status for tunge **PinnSurance**-kjøringer. Alle v4-kjøringer på **NVIDIA GeForce RTX 2080 (8 GB VRAM)** er fullført. Det som står igjen, er valgfritt.

Tallene er hentet fra `results/*.json`. Metode og forbehold står i [docs/methodology.md](docs/methodology.md).

---

## 1. Fullført ✅

### v4-kjøringer (`run_fltorch_benchmarks.py --mode standard`, CUDA)

| Status | Steg | Målt tid | Nøkkelresultat |
|:---:|---|---:|---|
| ✅ | Alle enhetstester på CUDA | **124,4 s** | **308/308** bestått (konsollresultat, ikke lagret i JSON) |
| ✅ | `pinn2d`: FP64 LM | **88,7 s** | Pris 1.02205, OOS 1.02216 ± 0.00025. Medianfeil på flaten mot FD: 2,15 bps |
| ✅ | `pinn4d`: FP64 LM | **122,6 s** | Pris 1.02577, OOS 1.02642 ± 0.00032. `pinn_dvr`: 93,5 % lavere std enn fondet |
| ✅ | `pinn5d`: FP64 LM | **123,6 s** | Pris 1.02129, OOS 1.02386 ± 0.00031. Prisen er 25,7 bps lavere enn verdien av egen policy |
| ✅ | `dual_fl`: Itô-dual for 2D/4D/5D | **149,6 s** | 95 %-bredde: 15,1 / 20,8 / 20,1 bps. PINN-prisen ligger innenfor i 2D, men utenfor i 4D (0,2 bps) og 5D (19,7 bps) |
| ✅ | `pino_v3`: CG-polering av v2 | **370,6 s** | Ikke målbart bedre enn v2: −0,4 ± 7,1 bps |
| ✅ | `pino_v4`: LM, polering, sertifikater og Solvency II | **400,3 s** | RMSE 28,5 bps og median 24,7 bps på 20 usette kontrakter. −9,5 ± 3,8 bps mot v3 og −10,0 ± 5,1 bps mot v2, 14/20 seire mot begge |
| ✅ | `ratchet4d`: tre frø (2026–2028) | **652,1 s** | Opsjonsverdi med 2D-FD-policy: **+1029,6 ± 4,0 bps**. PINN-prisen er fortsatt for høy: +84,7 ± 45,2 bps over egen policy |

Detaljer fra `pino_v4`:

- LM-tilpasningen tok 180,1 s og poleringen 80,5 s. Poleringen ble godtatt i 10 av 10 perioder.
- Sertifikatene for tre kontrakter har en snittbredde på 32,9 bps. Kontrakt 1 ligger utenfor intervallet sitt.
- `fast_fp32` ga **46,22 mill. prisinger per sekund**.
- QMC med importance sampling ga en SCR på $241,291 ± $1,639. Standardfeilen er 5,06× lavere for VaR og 9,04× lavere for ES enn estimert for vanlig MC med samme budsjett.

### Utvidede moduler (`run_v3_modules.py`, CUDA, **55,5 s** totalt)

| Status | Modul | Nøkkelresultat |
|:---:|---|---|
| ✅ | Hybrid H1-HW-kalibrering (C4) | IV-RMSE 1,653 bps med 2 bps støy. Renteeffekten stemmer med MC innenfor 1,3 SE |
| ✅ | Tidsavhengig HW1F | Eksakt kurvetilpasning og caplet-RMSE 0,0694 bps. Projeksjon til konstant `theta_r` gir opptil 57,5 bps rentefeil |
| ✅ | SR 11-7 (C6) | **FAIL** i 2D, 4D og 5D. Dette er reelle lokale brudd og rapporteres som de er |
| ✅ | IFRS 17 (C5) | Bestand: CSM 401,47 og tapskomponent 322,02. Nysalg med 5 % påslag: CSM 1 555,10. Uten påslag er alle seks grupper tapsbringende |
| ✅ | Handelsbånd (Whalley–Wilmott) | 2D-kostnad ned fra 105,19 til 52,53 bps. 4D-kostnad ned fra 100,29 til 86,39 bps |
| ✅ | Andreordens hedge (`dvr+gamma`) | RMSE ned fra 88,82 til 28,17 bps uten kostnader, og fra 100,12 til 58,55 bps med 10 bps kostnad på aksjebenet |
| ✅ | Rettferdig gebyr (Newton + IFT) | 12 av 12 røtter konvergerte på høyst 5 iterasjoner |
| ✅ | Fri rand for gjenkjøp | Funnet i alle 9 punkter ved `k=1` (`w*` = 2.1347 i basispunktet). Ingen rand ved `k=5`, som forventet |
| ✅ | Arkitektur- og løserablasjon | `rwf_mlp` best med medianfeil 9,68 bps (ett frø, 25 steg) |

### Tidligere grunnkjøringer (Adam, v1/v2)

| Status | Steg | Målt tid | Nøkkelresultat |
|:---:|---|---:|---|
| ✅ | `run_all_experiments.py --stages 1` | **61,8 s** | 2D Adam-PINN: 9,70 bps fra FD |
| ✅ | `--stages 2a` | **126,1 s** | 4D Adam-PINN: OOS 1.02489 |
| ✅ | `--stages 2b` | **118,0 s** | 5D Adam-PINN: OOS 1.02041 |
| ✅ | `--stages 3` (kun v2-trening) | **229,9 s** | FiLM-PINO v2, grunnlaget for v3 og sammenligningen med v4 |
| ✅ | `run_upgrades.py --stages dual solvency2` | **102,7 s** | 500 mill. prisinger på 68,0 s. SCR $242,242 ± $3,278 |

---

## 2. Valgfrie kjøringer senere

Ingen av disse er nødvendige for resultatene over. «Anslag» er skalert fra målte tider og er ikke testet.

| # | Jobb | Anslag (RTX 2080) | Hvorfor |
|---:|---|---:|---|
| 1 | 4D-ratchet med høyere oppløsning eller glattet knekk | Ikke målt | Fjerne avviket der prisen for frø 2026 ligger **25,5 bps over dual øvre grense** |
| 2 | Flere frø for vanlig 2D/4D/5D QVI-PINN | ~8 min per frø | Gi `mean ± std`, og avklare om 5D-prisen er systematisk for lav |
| 3 | Full ablasjon av `hw_gompertz` med flere rader | Ikke målt | Lagre resultatet som i dag bare er en utviklingsobservasjon |
| 4 | 50 000 scenarier i Solvency II med `pino_4d_v4.pt` | Under 1 min prising | Erstatte v2-tallet i 500M-kjøringen |
| 5 | Kalibrering mot ekte markedsdata | Sekunder per tilpasning | Alle tilpasninger bruker til nå syntetiske data |
| 6 | Trening av 4D GLWB | Ikke målt | Løseren finnes, men ingen ferdig trent pris |

> **Bruk alltid en egen `--out-dir`.** Da blir ikke de verifiserte filene i `results/` overskrevet.

Kjør dette først i hver økt:

```powershell
cd C:\Users\garde\Desktop\PinnSurance
$env:PYTHONPATH = "src"
```

### 2.1 4D-ratchet med høyere oppløsning

Dette er den viktigste gjenstående jobben. Alle tre frøene gir en PINN-pris over begge policyverdiene, og 2D-FD-policyen slår den lærte policyen med 29,7 bps.

- **Nettverk:** Den direkte løseren krever `rows * p <= 10^8` og flere rader enn parametere. Med `64 × 3` er `p` = 8 962. `n_pde=5376, n_term=5376, n_bc=512` gir da 11 136 rader, som er like under grensen. Større nettverk går over til CG med mindre grensen i `_lm_solver` heves.
- **Knekk:** Prøv også tettere punkter eller en glattet baseline rundt `w = a` og `w = a_cap`.
- **Mål:** PINN-prisen skal ligge innenfor dual-intervallet for alle frø.

Endre `ratchet4d` i `FLTORCH_PRESETS["standard"]` og kjør:

```powershell
python scripts/run_fltorch_benchmarks.py --mode standard --stages ratchet4d --device cuda --ratchet-seeds 2026 2027 2028 --out-dir results_ratchet_hires
```

### 2.2 Flere frø for vanlig QVI-PINN

```powershell
foreach ($s in 2027, 2028) {
    python scripts/run_fltorch_benchmarks.py --mode standard --stages pinn2d pinn4d pinn5d dual_fl --device cuda --seed $s --out-dir "results_seed_$s"
}
```

### 2.3 Ablasjon av `hw_gompertz`

På 2D-testen med fem perioder reduserer baselinen avviket mot FD med 12,04×. I 10D-modellen med ti perioder tapte den likevel mot `linear` under utviklingen. Tren begge med samme, større radbudsjett:

- `48 × 3` har `p` = 5 426. `n_pde=8192, n_term=6656, n_bc=384` gir 16 384 rader og holder seg under grensen.
- Endre `baseline_mode`, nettverk og radantall for `pino_v4` i `FLTORCH_PRESETS["standard"]`, og kjør én gang for hver baseline med hver sin `--out-dir`.
- De 20 kontraktene bestemmes av frøet. Behold derfor `--seed 2026` i begge kjøringene.

```powershell
python scripts/run_fltorch_benchmarks.py --mode standard --stages pino_v4 --device cuda --seed 2026 --out-dir results_abl_hwg
```

### 2.4 Solvency II med 50 000 scenarier og PINO v4

Med målt hastighet tar selve prisingen rundt 11 s. Kommandoen skriver bare til skjermen.

```powershell
@'
from pinnsurance.models.pino_v4 import FLParametricPINO
from pinnsurance.benchmarks.solvency2 import run_solvency2_streaming

model = FLParametricPINO.load("results/checkpoints/pino_4d_v4.pt", device="cuda")
r = run_solvency2_streaming(model, n_policies=10_000, n_scenarios=50_000, fast_fp32=True, device="cuda")
s = r["scr_metrics"]
print(s["var_995"], s["bootstrap_var_995_se"], r["throughput_val_per_sec"])
'@ | python -
```

### 2.5 Ekte markedsdata

Krever volatilitetsflate, rentekurve og caplet-priser fra samme dato. Bruk `calibrate_heston_hw_market` og `calibrate_hw1f_to_curve_and_caplets`, og rapporter feilen på instrumenter som ikke var med i tilpasningen. QVI-løserne bruker fortsatt konstant `theta_r`.

### 2.6 4D GLWB

Bruk `FLRatchetQVIPINN(dim=4, enable_ratchet=False, glwb_mode=True)`. Valider først i 2D mot FD-referansen 1.43953. Det finnes ikke noe ferdig steg for dette i skriptene.

---

## 3. Hurtigsjekk etter nye kjøringer

```powershell
python -m unittest discover -s tests -p "test_*.py"   # forventet: 308 tester, OK
```
