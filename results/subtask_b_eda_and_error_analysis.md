# Subtask B (Hate Speech Classification) — Cross-Lingual EDA & Error Analysis

## 1. Class Distribution Across Languages

| Language | Split | Total | `no` | `yes_implicit` | `yes_explicit` | Implicit % |
|---|---|---:|---:|---:|---:|---:|
| **EN** | train | 2989 | 1407 (47.1%) | 772 (25.8%) | 810 (27.1%) | 25.8% |
| **IT** | train | 2400 | 1160 (48.3%) | 581 (24.2%) | 659 (27.5%) | 24.2% |
| **NL** | train | 2238 | 1127 (50.4%) | 487 (21.8%) | 624 (27.9%) | 21.8% |
| **FA** | dev | 100 | 53 (53.0%) | 17 (17.0%) | 30 (30.0%) | 17.0% |

## 2. Field Completeness & Character/Word Lengths

| Language | Missing Desc | Dup Comments | Mean Title Words | Mean Desc Words | Mean Comment Words | P95 Comment Words |
|---|---:|---:|---:|---:|---:|---:|
| **EN** | 0 | 0 | 9.6 | 64.8 | 29.2 | 96 |
| **IT** | 0 | 1 | 14.1 | 132.3 | 24.7 | 78 |
| **NL** | 0 | 0 | 8.8 | 86.7 | 25.2 | 80 |
| **FA** | 0 | 0 | 11.2 | 119.6 | 24.1 | 70 |

## 3. Subtask A (`stereotype`) vs. Subtask B (`hate_speech`) Overlap

### FA

| `hate_speech` \ `stereotype` | `no` | `yes` |
|---|---:|---:|
| `no` | 49 | 4 |
| `yes_implicit` | 13 | 4 |
| `yes_explicit` | 15 | 15 |

### EN

| `hate_speech` \ `stereotype` | `no` | `yes` |
|---|---:|---:|
| `no` | 1147 | 260 |
| `yes_implicit` | 356 | 416 |
| `yes_explicit` | 160 | 650 |

## 4. Persian (`FA`) 5-Fold OOF Error Analysis (Macro-F1 = **0.4678**)

### Confusion Matrix (Rows = Gold, Cols = Predicted)

| Gold \ Pred | `no` | `yes_implicit` | `yes_explicit` |
|---|---:|---:|---:|
| `no` | 38 | 8 | 7 |
| `yes_implicit` | 11 | 4 | 2 |
| `yes_explicit` | 13 | 4 | 13 |

### Per-Class Precision / Recall / F1

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `no` | 0.6129 | 0.7170 | 0.6609 | 53 |
| `yes_implicit` | 0.2500 | 0.2353 | 0.2424 | 17 |
| `yes_explicit` | 0.5909 | 0.4333 | 0.5000 | 30 |

### Sample Misclassified Persian Comments (45/100 errors)

- **development_FA_0001**: Gold `yes_explicit` → Pred `no` — میگن همه تو غربت ک. و. ن. ی شدن
- **development_FA_0003**: Gold `yes_explicit` → Pred `yes_implicit` — تازه سعید طوسی مشتری پر و پا قرص آواره های غربتی شده. میگه اینا قدر می دونن 😂😂😂😂😂
- **development_FA_0004**: Gold `yes_implicit` → Pred `no` — پرچم رنگین کمان که دست شما غربتی هاست 😂😂😂😂😂
- **development_FA_0005**: Gold `no` → Pred `yes_explicit` — بزودی ایرانیها باید در صف اول باشند
- **development_FA_0008**: Gold `no` → Pred `yes_implicit` — مردم فهیم افغان به این جانوران طالب اعتماد نکنید.. آنها وقت می خرند تا کاملا جای پای خودرا محکم کنند.. آنها به جان و مال و ناموس شما رحم نخواهند کرد..
- **development_FA_0010**: Gold `no` → Pred `yes_explicit` — دلش میخواد توضیح بده به شما چه اگه بدت میاد بکش بیرون اصن کلیپا باز نکن خییلیم خوب کاری میکنه بلکه یکم جامعه عقب افتاده بیان جلو تو اروپا امریکا این همه تراجنسیتی وجود داره مردمش ب
- **development_FA_0015**: Gold `no` → Pred `yes_explicit` — دمش گرم خدایی ای کاش همه جا علنی بشه همجنس بازی
- **development_FA_0016**: Gold `yes_explicit` → Pred `no` — تصور کن یه روز بری خونه کلید بندازی ببینی پدرت لب رو لب یه مرد گذاشته دارن لب میگیرن از هم. زشت نیست؟؟؟؟ افتضاح نیست؟؟؟؟ خجالت آور نیست؟؟؟؟ تورو خدا پررو بازی نکنین. آبرو رو بوسیدی
- **development_FA_0017**: Gold `no` → Pred `yes_implicit` — درود بر این دو نفر. امیدوارم بزودی مشکل شان حلی شود. به امید برابری حقوق بشر.
- **development_FA_0018**: Gold `yes_explicit` → Pred `no` — کار شبکه من وتو همینه ترویج همجنسگرایی. یه روز میان میگن این مجری مردمون هم جنس گرا هستش وامروز هم اینو انداختن جلو. که این مسائل رو برای مردم ساده جلوه بدن درحالی که این امر مخالف
- **development_FA_0019**: Gold `yes_explicit` → Pred `no` — من خودم یه گربه داشتم از بچه اش هم حامله شد الان چون گربه ی من اینکارو کرد پس طبیعیه، راستی کی میخوان حقوق بچه بازها رو به رسمیت بشناسن، به تفاوت ها احترام بذارین پدوفیل ها هم انسا
- **development_FA_0021**: Gold `yes_explicit` → Pred `no` — شکنجه و اعدام حقشونه!
