# Phase 4 Evaluation & Error Analysis Report (n = 226)

## 1. Quantitative Comparison (Unseen Test Split)

| Model | BLEU (higher is better) | chrF++ (higher is better) | TER (lower is better) | Eval Time |
| :--- | :---: | :---: | :---: | :---: |
| **Base NLLB-200-600M (Zero-Shot)** | 12.73 | 38.52 | 77.81 | 31.39s |
| **Fine-Tuned LoRA Adapter** | **46.07** | **66.51** | **32.24** | 25.36s |
| **Net Improvement** | **+33.34** | **+27.99** | **-45.57** | — |

## 2. Top 5 Largest Translation Improvements (by chrF++ Gain)
- **[TG-PDN-0851]** (+77.17 chrF++)
  - **Southern Bikol:** Maugma ako ta naayos na nato ang dai nato napagkasabutan.
  - **Reference:** Masaya ako dahil naayos na natin ang hindi natin pagkakaunawaan.
  - **Base:** I'll see you tomorrow. I'll see you tomorrow. I'll see you tomorrow. I'll see you tomorrow. I'll see you tomorrow. I'll see you tomorrow.
  - **Fine-Tuned:** Masaya ako dahil naayos na natin ang hindi natin napagkasundo.
- **[TG-PDN-0533]** (+73.29 chrF++)
  - **Southern Bikol:** Ihanda mo na ang uniporme buda bag mo ngunyan na banggi tanganing dai ka mag-apura sa aga.
  - **Reference:** Ihanda mo na ang uniporme at bag mo ngayong gabi para hindi ka magmadali bukas.
  - **Base:** Maghanda ka ng uniform ng buda at huwag kang magmadali sa umaga.
  - **Fine-Tuned:** Ihanda mo na ang uniporme at bag mo ngayong gabi para hindi ka magmadali bukas.
- **[TG-PDN-0049]** (+67.03 chrF++)
  - **Southern Bikol:** Nagbakal si Nanay ning bagong walis tambo at pandakot sa banwa.
  - **Reference:** Bumili si Nanay ng bagong walis tambo at pandakot sa bayan.
  - **Base:** Si Nanay ay nakikipaglaban sa bagong tali at takot sa damo.
  - **Fine-Tuned:** Bumili si Nanay ng bagong walis tambo at pandakot sa bayan.
- **[TG-PDN-0778]** (+65.57 chrF++)
  - **Southern Bikol:** Magsul-ot ka ning jacket bag-o ka magluwas ning halong.
  - **Reference:** Magsuot ka ng jacket bago ka lumabas ng bahay.
  - **Base:** Isusuot mo ang jacket na ito bago ka mag-save ng damit na ito.
  - **Fine-Tuned:** Magsuot ka ng jacket bago ka lumabas ng bahay.
- **[TG-PDN-0913]** (+62.32 chrF++)
  - **Southern Bikol:** Magkakaigwa daa ning libreng anti-rabies vacination para sa mga ayam buda kuting sa plasa sa aga.
  - **Reference:** Magkakaroon daw ng libreng anti-rabies vaccination para sa mga aso at pusa sa plasa bukas.
  - **Base:** Ang libreng bakunahan laban sa rabies na ito ay magiging kapaki-pakinabang para sa mga baboy sa plaza sa umaga.
  - **Fine-Tuned:** Magkakaroon daw ng libreng anti-rabies vacination para sa mga aso at pusa sa plasa bukas.

## 3. Top 5 Lowest-Scoring Test Predictions (for Error Categorization)
- **[TG-PDN-0614]** (chrF++: 34.62)
  - **Southern Bikol:** Nanaginip ako ning kalain kabanggi kaya nagimata akong amay.
  - **Reference:** Nanaginip ako nang masama kagabi kaya maaga akong nagising.
  - **Fine-Tuned:** Nangarap ako ng kalain kagabi kaya nagmata ang aking tatay.
- **[TG-PDN-0057]** (chrF++: 36.16)
  - **Southern Bikol:** Gaistoryahan ang magtulugang hanngang matanga sa balkonahe.
  - **Reference:** Nagkuwentuhan ang magkakapatid hanggang hatinggabi sa balkonahe.
  - **Fine-Tuned:** Nag-uusap ang magtulugan ng tanga sa balkonahe.
- **[TG-PDN-0984]** (chrF++: 37.36)
  - **Southern Bikol:** Kahinalan ning siling labuyo na tinumok ko, gaininit na ugod mga kamot ko!
  - **Reference:** Ang anghang ng siling labuyo na nadurog ko, nag-iinit tuloy ang mga daliri ko!
  - **Fine-Tuned:** Ang ganda ng siling labasan na tinimok ko, nakakainis na ugod ang mga kamay ko!
- **[TG-PDN-0718]** (chrF++: 39.73)
  - **Southern Bikol:** Ngata ta kalinibok sa kaibong?
  - **Reference:** Bakit ang ingay ng kabila?
  - **Fine-Tuned:** Bakit ang kalinibok sa bahay?
- **[TG-PDN-0815]** (chrF++: 40.2)
  - **Southern Bikol:** Ngata ta kainapurado mong mauyam ning dai mo pa naiinyog ang yapasabot ko?
  - **Reference:** Bakit ba ang bilis mong magalit nang hindi mo muna pinapakinggan ang paliwanag ko?
  - **Fine-Tuned:** Bakit ang sarap mong magsalita nang hindi mo pa naiintindihan ang sinasabi ko?
