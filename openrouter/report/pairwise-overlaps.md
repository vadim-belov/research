# Пересечения словарей Мумбо-Юмбо

Синонимы объединены (25 групп). Исходных уникальных слов: **515** → понятий: **486**. Общих у всех четырёх: **148**.

## Размеры словарей (после слияния синонимов)

| Модель | Понятий | Исходных слов |
|--------|--------:|-------------:|
| Grok 4.7 | 288 | 300 |
| Claude Opus 5.5 | 295 | 300 |
| Gemini 4 Neon | 291 | 300 |
| GPT-6.3 Astra | 289 | 300 |

## Попарные пересечения

| Пара | Общих понятий |
|------|--------------:|
| Claude ∩ Gemini | 222 |
| Claude ∩ Astra | 210 |
| Gemini ∩ Astra | 201 |
| Grok ∩ Claude | 198 |
| Grok ∩ Gemini | 194 |
| Grok ∩ Astra | 173 |

## Области диаграммы Эйлера–Венна

| Область | Модели | Понятий |
|---------|--------|--------:|
| G | только Grok | 67 |
| C | только Claude | 29 |
| N | только Gemini | 35 |
| A | только Astra | 51 |
| GC | Grok ∩ Claude | 11 |
| GN | Grok ∩ Gemini | 10 |
| GA | Grok ∩ Astra | 4 |
| CN | Claude ∩ Gemini | 18 |
| CA | Claude ∩ Astra | 21 |
| NA | Gemini ∩ Astra | 15 |
| GCN | Grok ∩ Claude ∩ Gemini | 27 |
| GCA | Grok ∩ Claude ∩ Astra | 12 |
| GNA | Grok ∩ Gemini ∩ Astra | 9 |
| CNA | Claude ∩ Gemini ∩ Astra | 29 |
| GCNA | все четыре | 148 |

Диаграмма: `vocab-venn.svg`
