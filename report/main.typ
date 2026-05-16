#set document(title: "PubMedQA: классификация и RAG")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm))
#set par(justify: true, leading: 0.65em)
#set text(font: "New Computer Modern", size: 11pt, lang: "ru")
#show raw: set text(font: "DejaVu Sans Mono", size: 9pt)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.4em, below: 0.8em)[
  #set text(size: 14pt, weight: "bold")
  #it
]
#show heading.where(level: 2): it => block(above: 1.1em, below: 0.5em)[
  #set text(size: 12pt, weight: "bold")
  #it
]
#set table(stroke: 0.5pt)

#align(center)[
  #text(size: 17pt, weight: "bold")[
    PubMedQA: классификация исследовательских вопросов \
    и retrieval-augmented генерация ответов
  ]
  #v(0.4em)
  #text(size: 10pt)[
    Код: #link("https://github.com/matalhim/pubmedqa")[github.com/matalhim/pubmedqa]
  ]
]

#v(0.4em)

#align(center)[*Аннотация*]
#block(inset: (x: 1.5em))[
  Решается задача yes/no/maybe-классификации исследовательских вопросов
  PubMedQA @jin2019pubmedqa с дополнительной генерацией развёрнутого
  ответа. Сравниваются дообученный PubMedBERT @gu2021pubmedbert и
  RAG-пайплайн на ChromaDB с BioMistral-7B в 4-bit @labrak2024biomistral.
  На отложенных 500 примерах PQA-L: энкодер --- 0.686 accuracy / 0.475
  macro-F1, RAG --- 0.610 / 0.425, плюс длинный ответ с ROUGE-L 0.19
  и BERTScore-F1 0.57.
]

= Введение

PubMedQA --- бенчмарк yes/no/maybe-QA по биомедицинским аннотациям:
1000 экспертно размеченных вопросов и 211k авторазмеченных. Задача
одновременно требует и классификации, и работы с релевантным
контекстом, что делает её естественной для RAG. В работе реализованы
и сравниваются два подхода --- классификатор на дообученном энкодере и
LLM с retrieval-аугментацией.

= Обзор работ <related>

BioBERT в оригинальной статье PubMedQA @jin2019pubmedqa даёт 60.2%
accuracy. PubMedBERT @gu2021pubmedbert в типовых воспроизведениях ---
около 64%. Открытые медицинские LLM (BioMistral-7B
@labrak2024biomistral) в zero-shot --- 75-79%. RAG-пайплайн MedRAG
с LLaMA-3-8B @xiong2024medrag --- 78.3%.

= Подход

Две независимые ветки с одним входом (вопрос + опционально контексты).

*Энкодер.* PubMedBERT базовой конфигурации с 3-классовой головой,
вход `[question] [SEP] [context]` до 512 токенов. AdamW,
$lr = 2 dot 10^(-5)$, batch 16, 3 эпохи, bf16, лучший чекпоинт по
macro-F1 на dev.

*RAG.* Bi-encoder `pritamdeka/S-PubMedBert-MS-MARCO` индексирует
51k контекстов в ChromaDB (косинус, L2-нормализация). Для запроса
возвращаются top-5, подставляются в few-shot шаблон с тремя
демонстрациями (по одной на класс) и передаются BioMistral-7B в
4-bit NF4. Декодирование: $T = 0.1$, $"top"_p = 0.9$,
$"max\_new\_tokens" = 8$ для метки и 256 для длинного ответа.

= Датасет

PubMedQA @jin2019pubmedqa выложен на HuggingFace под MIT. Каждый
пример: `pubid`, `question`, `context` (список фрагментов), `long_answer`,
`final_decision`. Используем PQA-L (1000) и сэмпл PQA-A (50000).
Классы несбалансированы (yes ≈ 55%, no ≈ 34%, maybe ≈ 11%),
поэтому отчётной метрикой служит macro-F1.

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Сплит], [n], [yes (%)], [no (%)], [maybe (%)]),
    [train (PQA-A, сэмпл)], [50 000], [55.2], [35.1], [9.7],
    [dev (PQA-L 50%)], [500], [55.2], [33.8], [11.0],
    [test (PQA-L 50%)], [500], [55.2], [33.8], [11.0],
  ),
  caption: [Сплиты. PQA-L делится 50/50 со стратификацией по метке.],
) <tab:stats>

CPU-скрипт `scripts/prepare_data.py` лоуэркейсит `final_decision`,
склеивает контексты в строку, удаляет дубли по `pubid`, приводит
метку к `ClassLabel` и делает стратифицированный split. Аудит на
пустые поля, дубли и распределение длин токенов сохранён в
`data/eda/audit.csv`; truncation rate на 512 токенов < 5%.

= Эксперименты

== Метрики

Accuracy, macro-precision/recall/F1, macro one-vs-rest AUC-ROC для
классификации:
$ "F1"_"macro" = 1/3 sum_(c in {"yes","no","maybe"})
  (2 P_c R_c)/(P_c + R_c). $
ROUGE-1/2/L @lin2004rouge и BERTScore-F1 @zhang2020bertscore (бэкбон
`bert-base-uncased`) для генерации.

== Эксперимент

GPU --- NVIDIA A100 (40 GB), Google Colab. Энкодер обучается 3 эпохи
(≈30 мин). Индекс ChromaDB строится один раз и кэшируется. BioMistral
грузится в 4-bit (≈8 мин). RAG-классификация --- на случайных 200
примерах test (seed 42), генерация --- на первых 100 из этой выборки.

== Бейзлайны

Сравниваемся с BioBERT @jin2019pubmedqa (60.2%), PubMedBERT
@gu2021pubmedbert (~64%) и MedRAG + LLaMA-3-8B @xiong2024medrag (78.3%).
Внутри проекта роль бейзлайна играет дообученный PubMedBERT.

= Результаты

== Классификация

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, left),
    table.header([Подход], [Acc.], [F1#sub[macro]], [AUC], [Источник]),
    [BioBERT, reasoning-req.], [0.602], [---], [---], [@jin2019pubmedqa],
    [PubMedBERT (опубликовано)], [≈ 0.64], [---], [---], [@gu2021pubmedbert],
    [*PubMedBERT*], [*0.686*], [*0.475*], [*0.709*], [---],
    [*BioMistral-7B + RAG*], [*0.610*], [*0.425*], [---], [---],
    [MedRAG + LLaMA-3-8B], [0.783], [---], [---], [@xiong2024medrag],
  ),
  caption: [Тестовая половина PQA-L. Энкодер --- 500 примеров,
    RAG --- подвыборка из 200.],
) <tab:results_clf>

Энкодер обходит RAG на 7.6 п.п. accuracy. В обеих ветках страдает
класс `maybe`: у энкодера recall на нём равен 0, у BioMistral
few-shot вытаскивает часть `maybe` ценой precision на `yes`. На
формате PubMedQA с заранее данным контекстом supervised fine-tune
6×B-параметров побеждает retrieval + 7B zero-shot.

== Генерация

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Подход], [ROUGE-1], [ROUGE-2], [ROUGE-L], [BERTScore-F1]),
    [BioMistral-7B + RAG], [0.277], [0.081], [0.190], [0.574],
  ),
  caption: [Генерация long_answer на 100 примерах PQA-L test.],
) <tab:results_gen>

Энкодер этот выход не производит, поэтому RAG-ветка нужна
именно ради генерации.

== Пример вывода

#figure(
  table(
    columns: 1,
    align: left,
    [*Q:* Ovarian torsion in children: is oophorectomy necessary? \
     *Эталон:* no. *RAG:* no. \
     *Эталонный long_answer:* Conservative management with detorsion
     alone is reasonable when the ovary appears viable; oophorectomy is
     rarely required. \
     *Сгенерировано:* In children, detorsion of the torsed ovary is
     generally sufficient, and oophorectomy should be reserved for
     cases of clear necrosis.],
  ),
  caption: [Типичный вывод RAG-пайплайна.],
) <tab:output>

= Заключение

Дообученный PubMedBERT даёт 0.686 accuracy / 0.475 macro-F1, RAG на
BioMistral-7B --- 0.610 / 0.425 плюс генерируемый long_answer
(ROUGE-L 0.19, BERTScore-F1 0.57). Энкодер сильнее в классификации,
RAG --- единственный способ получить развёрнутый ответ. В конечной
системе обе ветки нужны.

#bibliography("refs.bib", style: "ieee", title: "Список литературы")
