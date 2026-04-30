#!/usr/bin/env python3
"""Evaluate ensemble on a diverse corpus of human + AI texts.

Two modes:
  1. Hand-curated CORPUS (default) — ~50 hand-picked texts with ground truth
     genre labels. Fast (~60s), smoke test with targeted coverage of known
     weak spots (formal RU news, promo AI, technical human, etc.).

  2. `--from-cal-test PATH` — read from a JSONL (lang, label, text) and
     compute REAL AUROC / Brier per (lang, detector) on n=750+ stratified
     samples. Slower (~15 min) but gives statistical-grade numbers vs the
     24-text smoke test which was too noisy to act on.

Run against any ml-services-hwai instance:

  # Set endpoint + API key via env:
  export ML_SERVICES_URL=http://your-ml-host:3300
  export ML_SERVICES_API_KEY=cqa_yourkey

  # Smoke mode (hand-curated 44-text corpus, ~60 seconds):
  python3 scripts/eval_ensemble_corpus.py

  # Full AUROC mode (your own labeled JSONL):
  python3 scripts/eval_ensemble_corpus.py \\
    --from-cal-test corpus/your_labeled.jsonl --parallel 4

Outputs:
  - text table to stdout
  - CSV to /tmp/eval_ensemble_<UTC>.csv (streaming — partial-tolerant)
  - JSON summary to /tmp/eval_ensemble_<UTC>.json (per-lang-detector
    AUROC + Brier when --from-cal-test)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict

URL = os.environ.get("ML_SERVICES_URL", "http://127.0.0.1:3300") + "/analyze/ai-detect-ensemble"
APIKEY = os.environ.get("ML_SERVICES_API_KEY", "")
if not APIKEY:
    raise SystemExit(
        "ERROR: set ML_SERVICES_API_KEY env var. "
        "See README.md for setup instructions."
    )

# --- Corpus ----------------------------------------------------------------
# Human texts cover: casual social, news, technical blog, business email,
# personal essay, creative fiction, customer review, academic abstract.
# AI texts cover: GPT-4-style verbose, Claude-style structured, generic
# "AI-content-mill" promo, GPT-3.5-translated RU, ChatGPT explainer.

CORPUS = [
    # ─── EN human ───────────────────────────────────────────────────────
    ("EN human reddit", "en", "human", "casual",
     "So I finally got around to fixing my bike chain after putting it off for like three weeks. Turns out the master link was just rusted shut. Quick spray of WD-40 and a few minutes wrestling with pliers and we're back in business. My partner thinks I should just buy a new chain but where's the fun in that. Plus the old one still has plenty of life left in it as long as I keep it greased."),
    ("EN human chat", "en", "human", "casual",
     "Yeah I got the email but honestly forgot to reply. Sorry man. Did you get the keys back from Sarah? She said she'd drop them off Tuesday but I haven't seen her since the party. Let me know if you need me to swing by and grab them. I'm headed downtown anyway tomorrow morning."),
    ("EN human news", "en", "human", "formal",
     "Federal regulators on Tuesday opened an investigation into the bank's lending practices, citing concerns about underwriting standards in the consumer auto loan portfolio. The probe follows a routine examination earlier this year that flagged irregularities in how risk was assessed for borrowers with subprime credit scores."),
    ("EN human blog tech", "en", "human", "technical",
     "We migrated from Postgres 12 to 16 last weekend. Mostly went fine — the logical replication caught up in about 4 hours, which was longer than the docs suggested but not unreasonable for our 800GB dataset. The one nasty surprise was that a few of our older partial indexes silently stopped being used by the planner; had to rerun ANALYZE on the affected tables before pg_stat_user_indexes showed any activity."),
    ("EN human email", "en", "human", "business",
     "Hi James, thanks for the quick turnaround on the contracts. I noticed clause 7.2 references the old delivery schedule — can you update that to match what we agreed on the call? Also, accounting flagged that the discount line is showing pre-tax instead of post-tax; could be a template issue. No rush on either, just want to get them right before signing. Best, Maria."),
    ("EN human review", "en", "human", "casual",
     "Bought this kettle last month and it's already started leaking from the base. Not where the spout meets the lid — actually from the bottom, which seems weird. Customer service was responsive but they want me to ship it back at my own cost which feels excessive for a $40 product. Two stars because at least it boiled water reliably for the first three weeks."),
    ("EN human essay", "en", "human", "creative",
     "Grandfather kept his pipe collection in a glass cabinet behind the dining table. As a child I thought they were beautiful and slightly menacing — the briarwood ones especially, with their dark grain and gold bands. He never let any of us touch them, though once when I was nine he took out the meerschaum and let me hold it in both hands, watching me carefully like I might shatter it just by breathing wrong."),
    ("EN human abstract", "en", "human", "academic",
     "We present a longitudinal study of 1,247 patients with type-2 diabetes over a five-year follow-up period. Subjects were randomized into three intervention arms: standard care, intensive glycemic control, and combined intensive glycemic plus lipid management. Primary endpoint was time-to-first cardiovascular event. Results show a hazard ratio of 0.78 (95% CI 0.64-0.94) for the combined intervention vs. standard care, statistically significant at p=0.011."),

    # ─── EN AI ──────────────────────────────────────────────────────────
    ("EN AI ChatGPT generic", "en", "ai", "promo",
     "In today's rapidly evolving digital landscape, leveraging artificial intelligence has become paramount for organizations seeking to maintain a competitive edge. By harnessing the transformative power of machine learning algorithms, businesses can unlock unprecedented opportunities for growth, optimize operational efficiencies, and deliver enhanced customer experiences across multiple touchpoints. Furthermore, the integration of AI-driven insights enables data-informed decision-making at every level of the organization."),
    ("EN AI Claude structured", "en", "ai", "explainer",
     "When considering the architectural patterns suitable for distributed systems, several factors warrant careful evaluation. First, scalability requirements determine whether horizontal or vertical scaling approaches are appropriate. Second, consistency guarantees—whether strong, eventual, or causal—shape data layer choices. Third, fault tolerance mechanisms must align with the failure modes anticipated in the deployment environment. Each of these dimensions interacts with the others in non-trivial ways."),
    ("EN AI GPT-4 verbose", "en", "ai", "explainer",
     "The phenomenon of climate change represents one of the most pressing challenges facing humanity in the twenty-first century. Comprehensive scientific consensus indicates that anthropogenic greenhouse gas emissions, particularly carbon dioxide and methane, have contributed substantively to global temperature increases observed over the past several decades. Mitigation strategies must therefore encompass multiple sectors including energy production, transportation, agriculture, and industrial processes, while adaptation measures address impacts already underway."),
    ("EN AI promo mill", "en", "ai", "promo",
     "Discover the ultimate solution to all your productivity needs! Our cutting-edge platform combines state-of-the-art artificial intelligence with intuitive user-friendly design to deliver an unparalleled experience that will revolutionize the way you work. Whether you're a seasoned professional or just starting out, our comprehensive suite of features empowers you to achieve more in less time, all while maintaining the highest standards of quality and excellence."),
    ("EN AI explainer", "en", "ai", "explainer",
     "Photosynthesis is a fundamental biological process that occurs in plants, algae, and certain bacteria. During photosynthesis, light energy is converted into chemical energy stored in the bonds of glucose molecules. This process takes place primarily in the chloroplasts of plant cells, where chlorophyll absorbs light from the visible spectrum. The overall reaction can be summarized as carbon dioxide and water combining in the presence of sunlight to produce glucose and oxygen."),
    ("EN AI listicle", "en", "ai", "promo",
     "Here are five essential strategies for boosting your team's productivity in 2026. First, embrace asynchronous communication to reduce meeting fatigue and allow deep work. Second, invest in quality collaboration tools that integrate seamlessly with your existing workflow. Third, establish clear goals and key performance indicators that align with broader organizational objectives. Fourth, prioritize employee well-being through flexible scheduling and mental health resources. Fifth, foster a culture of continuous learning and innovation."),

    # ─── RU human ───────────────────────────────────────────────────────
    ("RU human casual", "ru", "human", "casual",
     "Короче, вчера полдня провозился с краном на кухне. Прокладка потекла, замучился её менять, потому что старая совсем приржавела. В итоге пришлось ехать в Леруа за ключом нужного размера. Жена смеётся что я бы сантехника вызвал в три раза быстрее. Но тут принципиально, я же типа мастер на все руки."),
    ("RU human chat", "ru", "human", "casual",
     "слушай ну ты как? я вчера вечером заехать не успел, на работе завал был. может в выходные пересечемся? у меня кстати твоя книжка лежит, давно вернуть хочу. кофе попьём, заодно про ремонт расскажешь, фотки видел в инсте — мощно получилось"),
    ("RU human news", "ru", "human", "formal",
     "Министерство экономического развития сообщило о росте промышленного производства на 2,1 процента по итогам первого квартала. Основной вклад в рост внесли обрабатывающие отрасли, при этом добывающий сектор показал умеренное сокращение объёмов. Аналитики отмечают, что динамика производства в значительной степени зависит от внешнеэкономической конъюнктуры и доступности импортного оборудования."),
    ("RU human review", "ru", "human", "casual",
     "Заказали этот пылесос две недели назад. По сборке вопросов нет, всё чётко в инструкции. Но мощность всасывания на ковре оставляет желать лучшего — крупный мусор берёт, а пыль и шерсть кота приходится буквально вычёсывать насадкой. Контейнер удобный, легко чистится. За свои деньги нормально, но за такие же деньги видел вариант получше у конкурентов."),
    ("RU human blog", "ru", "human", "technical",
     "Перевели прод на Postgres 16 в выходные. В целом нормально, репликация догнала за 4 часа что чуть дольше чем в доке но для нашего датасета на 800 гигов нормально. Единственный неприятный момент — несколько partial индексов которые делали год назад планер тихо перестал использовать, пришлось ANALYZE гонять чтобы pg_stat_user_indexes увидел активность."),
    ("RU human story", "ru", "human", "creative",
     "Дед держал коллекцию трубок в стеклянном шкафу за обеденным столом. В детстве я считал их красивыми и слегка зловещими — особенно бриаровые, с тёмным узором и золотыми ободками. Он никому из нас не разрешал их трогать, хотя однажды, когда мне было девять, достал пенковую и дал подержать в обеих руках, наблюдая за мной так, будто я могу её разбить одним дыханием."),

    # ─── RU AI ──────────────────────────────────────────────────────────
    ("RU AI ChatGPT generic", "ru", "ai", "promo",
     "В современных условиях стремительного развития цифровых технологий внедрение искусственного интеллекта становится ключевым фактором повышения конкурентоспособности организаций. Использование возможностей машинного обучения позволяет компаниям раскрывать беспрецедентные возможности для роста и оптимизации операционных процессов. Кроме того, интеграция интеллектуальных решений способствует принятию обоснованных решений на всех уровнях управления."),
    ("RU AI explainer", "ru", "ai", "explainer",
     "Фотосинтез представляет собой фундаментальный биологический процесс, происходящий в растениях, водорослях и некоторых бактериях. В ходе фотосинтеза световая энергия преобразуется в химическую энергию, которая сохраняется в связях молекул глюкозы. Этот процесс протекает преимущественно в хлоропластах растительных клеток, где хлорофилл поглощает свет видимого спектра."),
    ("RU AI promo mill", "ru", "ai", "promo",
     "Откройте для себя инновационное решение всех ваших задач! Наша передовая платформа объединяет современные технологии искусственного интеллекта с интуитивно понятным интерфейсом, обеспечивая непревзойдённый пользовательский опыт. Независимо от вашего уровня подготовки, наш комплексный набор инструментов позволит вам достигать большего за меньшее время, сохраняя при этом высочайшие стандарты качества и эффективности."),
    ("RU AI listicle", "ru", "ai", "promo",
     "Вот пять основных стратегий повышения продуктивности вашей команды в 2026 году. Во-первых, переходите на асинхронные коммуникации, чтобы сократить количество встреч и обеспечить возможность глубокой работы. Во-вторых, инвестируйте в качественные инструменты совместной работы. В-третьих, устанавливайте чёткие цели и ключевые показатели эффективности. В-четвёртых, заботьтесь о благополучии сотрудников. В-пятых, формируйте культуру непрерывного обучения."),

    # ─── 2026-04-23 expansion: weak-spot coverage (v17 UNC rate 67% was too high) ──
    # RU human formal (biggest FP risk per Yuri Phase 2 Delta Report)
    ("RU human press release", "ru", "human", "formal",
     "Компания объявляет о завершении сделки по приобретению 100-процентного пакета акций производителя упаковочных материалов. Общая стоимость сделки составила 12,4 миллиарда рублей, финансирование осуществлено за счёт собственных средств и открытой кредитной линии Сбербанка. Закрытие сделки состоялось 18 апреля после получения разрешения Федеральной антимонопольной службы."),
    ("RU human court ruling", "ru", "human", "legal",
     "Суд, рассмотрев материалы дела, установил, что истцом не представлено достаточных доказательств нарушения ответчиком условий договора поставки от 12 марта. Экспертиза, проведённая по ходатайству сторон, не выявила производственных дефектов в поставленной партии оборудования. Исковые требования о взыскании неустойки и упущенной выгоды подлежат отклонению в полном объёме."),
    ("RU human academic paper", "ru", "human", "academic",
     "Настоящая работа посвящена исследованию кинетических параметров реакции восстановления тетрахлорометана водородом на никелевых катализаторах. Эксперимент проводили в проточном реакторе при температурах 150-250 °C и объёмной скорости газа 3600 ч⁻¹. Установлено, что энергия активации для катализатора Ni/Al₂O₃ составляет 84±3 кДж/моль, что согласуется с литературными данными для аналогичных систем."),
    ("RU human interview transcript", "ru", "human", "formal",
     "Корреспондент: Как вы оцениваете перспективы отрасли в текущем году? — Иванов: Знаете, я бы не стал строить иллюзий. Спрос восстанавливается, но точечно, в отдельных сегментах. Сырьё подорожало, логистика до сих пор лихорадит. Те производители, кто успел модернизировать линии в 2022-23 годах, сейчас в выигрыше. Остальные будут догонять как минимум два-три года."),
    ("RU human personal email", "ru", "human", "business",
     "Добрый день, Сергей Петрович. Получил ваш договор, пробежался глазами. В целом нормально, но есть пара моментов — пункт 4.3 про сроки приёмки у нас в практике никогда не срабатывает в 5 дней, обычно неделя минимум. Можем заменить на «в разумные сроки, но не более 10 рабочих дней»? И по оплате — вы указали предоплату 50%, мы обычно работаем по 30/70, это возможно?"),
    ("RU human forum technical", "ru", "human", "technical",
     "Кто сталкивался с тормозами VACUUM FULL на таблице 300Gb при включённом logical replication? У меня подписчик отваливается каждые минут 40, я так понимаю из-за того что VACUUM переписывает весь файл и wal растёт нелинейно. Думаю в сторону pg_repack, но у нас 9.6 и pg_repack вроде как не супер стабилен на таких версиях. Кто что посоветует?"),
    ("RU human parent note", "ru", "human", "casual",
     "Маш, сына сегодня из сада забрать не смогу, совещание до шести. Сможешь заехать? Ключи от квартиры у бабушки, если что. И не забудь что у него завтра утренник, нужен костюм ёжика, висит на двери в детской. Если найдёшь не гладкий — не страшно, они всё равно потеряются между собой пока раздеваются."),
    ("RU human product manual", "ru", "human", "technical",
     "Перед включением прибора убедитесь, что напряжение сети соответствует указанному на заводской табличке. Заземление обязательно. При подключении соблюдайте полярность кабелей: коричневый — фаза, синий — ноль, жёлто-зелёный — земля. Не допускается использование удлинителей без заземляющего контакта. Гарантия не распространяется на повреждения, вызванные нарушением условий подключения."),

    # RU AI modern (hand-crafted in Gemini/Claude 2026 style — less formulaic than ChatGPT-2022)
    ("RU AI modern essay", "ru", "ai", "creative",
     "Парадокс современного внимания заключается в том, что мы располагаем беспрецедентным доступом к информации, но всё труднее удерживаем концентрацию на одном источнике дольше нескольких минут. Этот феномен нельзя сводить исключительно к «деградации» — он отражает адаптацию когнитивных стратегий к среде, в которой параллельная обработка потоков стала нормой. Вопрос в том, какие компетенции мы при этом утрачиваем."),
    ("RU AI tech explainer 2026", "ru", "ai", "technical",
     "Векторные базы данных работают принципиально иначе, чем реляционные. Вместо точного поиска по ключу они вычисляют близость между эмбеддингами — числовыми представлениями смысла. Это позволяет находить не «точное совпадение», а «похожее по значению». На практике это означает, что запрос «как приготовить суп» может вернуть документ про рецепт борща, даже если слово «суп» в нём не встречается."),
    ("RU AI business analysis", "ru", "ai", "formal",
     "Анализ рынка электромобилей в России показывает неоднозначную картину. С одной стороны, продажи выросли на 37% год к году, что выглядит впечатляюще на фоне общего падения автомобильного сегмента. С другой стороны, база сравнения остаётся крайне низкой — доля EV в общем парке не превышает 1,2%. Инфраструктурные ограничения, прежде всего нехватка зарядных станций за пределами Москвы и Петербурга, остаются основным сдерживающим фактором."),

    # EN human formal (FP target)
    ("EN human press release", "en", "human", "formal",
     "The company today announced the completion of its acquisition of a leading packaging materials manufacturer for approximately $1.2 billion, financed through a combination of available cash on hand and committed bank facilities. The transaction closed on April 18 following receipt of regulatory approvals, and the acquired business will operate as a wholly-owned subsidiary under its existing brand."),
    ("EN human court filing", "en", "human", "legal",
     "Plaintiff has failed to establish by a preponderance of the evidence that the alleged breach occurred as pleaded in paragraphs 14 through 21 of the Complaint. The expert testimony presented at trial, when weighed against the documentary record and the course of dealing between the parties from 2019 through 2023, does not support the conclusion that Defendant acted with the requisite intent. Accordingly, the Court finds in favor of Defendant on Count II."),
    ("EN human interview excerpt", "en", "human", "formal",
     "Reporter: How do you see the industry outlook for this year? — Chen: Honestly, I wouldn't get carried away. Demand is recovering but unevenly — some segments faster than others. Raw material costs are still volatile, and shipping hasn't fully normalized. Producers who invested in line modernization during 2022-23 are in a much better position now. Everyone else is going to be playing catch-up for two or three years."),
    ("EN human technical forum", "en", "human", "technical",
     "Anyone hit weird VACUUM FULL slowness on a 300GB table with logical replication on? My subscriber keeps dropping every 40 minutes or so, I'm pretty sure because VACUUM is rewriting the whole heap and WAL volume spikes nonlinearly. Considering pg_repack but we're on 9.6 and I recall it being kinda unstable on old majors. Anyone got recent experience one way or the other?"),
    ("EN human product manual", "en", "human", "technical",
     "Before powering on the device, ensure mains voltage matches the rating plate. Grounding is mandatory. When connecting, observe cable polarity: brown is live, blue is neutral, yellow/green is earth. Do not use extension cords that lack a grounding pin. Damage resulting from improper connection is not covered under warranty. If you are not certain about your building's wiring, consult a licensed electrician."),
    ("EN human casual parenting", "en", "human", "casual",
     "Hey love, can't pick up Miles from daycare today, meeting ran over. Can you grab him by six? Keys are with grandma if you need them. Also he's got the school concert tomorrow, his shepherd costume is hanging on the back of the closet door in his room. If it's wrinkled don't stress, they lose track of who's wearing what the moment they're all on stage together."),

    # EN AI modern
    ("EN AI modern essay", "en", "ai", "creative",
     "The paradox of modern attention is that we have unprecedented access to information yet find it increasingly difficult to sustain focus on any single source for more than a few minutes. This phenomenon should not be reduced to mere cognitive decline — it reflects an adaptation of our mental strategies to an environment where parallel processing of multiple streams has become the norm. The real question is which capacities we are losing in the exchange."),
    ("EN AI analysis 2026", "en", "ai", "formal",
     "The European EV market presents a mixed picture entering 2026. Unit sales are up 29% year-over-year, which looks strong against a broader automotive downturn. However, the comparison base remains low — BEVs still account for less than 12% of new registrations across the EU-27. Charging infrastructure gaps persist, particularly in rural corridors connecting major metropolitan areas. Policy support remains the dominant demand driver, which creates political risk if subsidies are scaled back."),
    ("EN AI claude-4-style", "en", "ai", "explainer",
     "Vector databases operate on a fundamentally different principle than their relational counterparts. Rather than performing exact-match lookups against keyed indices, they compute similarity between high-dimensional embeddings — numerical representations of semantic meaning. In practice, this means a query about 'how to make soup' might return a document about borscht recipes, even when the word 'soup' never appears in the text. The trade-off is interpretability: you lose the audit trail of a JOIN."),
]


def evaluate(text, lang, retries=2):
    body = json.dumps({"text": text, "lang": lang}).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(URL, data=body, headers={
            "Content-Type": "application/json",
            "X-API-Key": APIKEY,
        })
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < retries:
                time.sleep(15)
                continue
            return {"error": f"HTTPError {e.code}"}
        except Exception as e:
            return {"error": str(e)}


def load_corpus_from_jsonl(path: Path, limit: int | None = None) -> list:
    """Load (label, lang, expected, genre, text) tuples from cal_*.jsonl."""
    out = []
    with path.open(encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = r.get("text", "")
            if len(text) < 50:
                continue
            label = r.get("label")
            lang = r.get("lang", "en")
            expected = "ai" if label == 1 else "human"
            genre = r.get("source", "?")
            out.append((f"{genre}#{line_idx}", lang, expected, genre, text))
            if limit and len(out) >= limit:
                break
    return out


def compute_auroc(scores_labels: list[tuple[float, int]]) -> float | None:
    """AUROC via sort-and-count (no sklearn dep). Returns None if degenerate."""
    if not scores_labels:
        return None
    pos = [s for s, y in scores_labels if y == 1]
    neg = [s for s, y in scores_labels if y == 0]
    if not pos or not neg:
        return None
    n_correct = 0.5 * sum(1 for p in pos for n in neg if p == n)  # ties = 0.5
    n_correct += sum(1 for p in pos for n in neg if p > n)
    return n_correct / (len(pos) * len(neg))


def brier_score(scores_labels: list[tuple[float, int]]) -> float | None:
    if not scores_labels:
        return None
    return sum((s - y) ** 2 for s, y in scores_labels) / len(scores_labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from-cal-test", type=str,
                    help="Path to cal_test.jsonl for statistical-grade AUROC")
    p.add_argument("--parallel", type=int, default=1,
                    help="Parallel eval worker count (default 1)")
    p.add_argument("--limit", type=int, default=None,
                    help="Cap samples loaded from cal_test (debug)")
    args = p.parse_args()

    if args.from_cal_test:
        path = Path(args.from_cal_test)
        if not path.is_file():
            print(f"ERROR: {path} not found")
            return
        corpus = load_corpus_from_jsonl(path, limit=args.limit)
        print(f"[mode] --from-cal-test {path} — statistical AUROC mode")
    else:
        corpus = CORPUS
        print(f"[mode] hand-curated CORPUS — smoke test mode")

    ts = datetime.utcnow().strftime("%Y-%m-%dT%H%M%SZ")
    csv_out = Path(f"/tmp/eval_ensemble_{ts}.csv")
    json_out = Path(f"/tmp/eval_ensemble_{ts}.json")

    print(f"corpus: {len(corpus)} texts")
    print(f"endpoint: {URL}")
    print(f"parallel: {args.parallel}")
    print(f"output: {csv_out}, {json_out}")
    print()
    if not args.from_cal_test:
        print(f"{'sample':24s} {'lang':4s} {'expect':6s} {'genre':10s} {'cons':14s} {'ens':>6s}  {'A':>5s} {'R':>5s} {'B':>5s} {'D':>5s}")
        print("-" * 110)

    # 2026-04-28: streaming CSV — write header up-front + each row inline
    # so partial runs (timeout, ctrl-C) leave usable data.
    _stream_csv_fh = csv_out.open("w", buffering=1)   # line-buffered
    _stream_csv = csv.writer(_stream_csv_fh)
    _stream_csv.writerow([
        "label", "lang", "expected", "genre", "consensus", "ensemble_score", "verdict",
        "ai_detect_score", "radar_score", "binoculars_score", "desklib_score",
        "ai_detect_raw", "radar_raw", "binoculars_raw", "desklib_raw",
    ])

    results = []
    correct = Counter()
    by_genre = {}
    by_lang = {}

    def _eval_one(item):
        label, lang, expected, genre, text = item
        res = evaluate(text, lang)
        return (item, res)

    # 2026-04-28: use as_completed (not map) so each finished sample yields
    # immediately. With map(), yield order = input order, so a slow leading
    # sample blocks all completed downstream samples from being written to
    # the streaming CSV. Output order doesn't matter for AUROC compute.
    if args.parallel > 1:
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel)
        futures = [ex.submit(_eval_one, item) for item in corpus]
        def _yield_completed():
            for fut in concurrent.futures.as_completed(futures):
                yield fut.result()
        iterator = _yield_completed()
    else:
        ex = None
        iterator = (_eval_one(i) for i in corpus)

    for item, res in iterator:
        label, lang, expected, genre, text = item
        if "error" in res:
            print(f"{label:24s} {lang:4s} {expected:6s} {genre:10s} ERROR: {res['error']}")
            continue
        cons = res.get("consensus", "?")
        ens = res.get("ensemble_score", "?")
        ens_s = f"{ens:.3f}" if isinstance(ens, (int, float)) else str(ens)
        dets = res.get("detectors", {})

        def detsc(name):
            d = dets.get(name)
            if not d:
                return "—"
            sc = d.get("score")
            return f"{sc:.2f}" if isinstance(sc, (int, float)) else "?"

        # Verdict correctness
        if (expected == "ai" and cons == "likely_ai") or (expected == "human" and cons == "likely_human"):
            verdict = "OK"
            correct["correct"] += 1
        elif cons == "uncertain":
            verdict = "UNC"
            correct["uncertain"] += 1
        else:
            verdict = "WRONG"
            correct["wrong"] += 1

        bgkey = f"{lang}_{genre}_{expected}"
        by_genre.setdefault(bgkey, {"OK": 0, "UNC": 0, "WRONG": 0})
        by_genre[bgkey][verdict] += 1
        bglkey = f"{lang}_{expected}"
        by_lang.setdefault(bglkey, {"OK": 0, "UNC": 0, "WRONG": 0})
        by_lang[bglkey][verdict] += 1

        if not args.from_cal_test:
            print(f"{label:24s} {lang:4s} {expected:6s} {genre:10s} {cons:14s} {ens_s:>6s}  {detsc('ai_detect'):>5s} {detsc('radar'):>5s} {detsc('binoculars'):>5s} {detsc('desklib'):>5s}  [{verdict}]")
        elif len(results) % 50 == 0:
            # progress line every 50 samples in cal_test mode
            print(f"  [{len(results):>4d}/{len(corpus)}]  last: {lang} {expected} → {cons}", flush=True)
        results.append({
            "label": label, "lang": lang, "expected": expected, "genre": genre,
            "consensus": cons, "ensemble_score": ens, "verdict": verdict,
            "detectors": {k: {"score": v.get("score"), "raw_score": v.get("raw_score"), "calibrated": v.get("calibrated")} for k, v in dets.items()},
            "weights": res.get("weights"),
            "mode": res.get("mode"),
        })
        # streaming CSV row write (2026-04-28 hang-survival fix)
        def _sc(name):
            d = dets.get(name) or {}
            return d.get("score", "")
        def _sr(name):
            d = dets.get(name) or {}
            return d.get("raw_score", "")
        ens_val = ens if isinstance(ens, (int, float)) else ""
        _stream_csv.writerow([
            label, lang, expected, genre, cons,
            f"{ens_val:.4f}" if isinstance(ens_val, (int, float)) else "",
            verdict,
            _sc("ai_detect"), _sc("radar"), _sc("binoculars"), _sc("desklib"),
            _sr("ai_detect"), _sr("radar"), _sr("binoculars"), _sr("desklib"),
        ])

    _stream_csv_fh.close()
    if ex is not None:
        ex.shutdown(wait=False)
    print()
    print("=" * 110)
    total = sum(correct.values())
    print(f"Total: {total} | OK={correct['correct']} | uncertain={correct['uncertain']} | WRONG={correct['wrong']}")
    if total:
        accuracy = correct['correct'] / total
        useful = (correct['correct'] + correct['uncertain']) / total
        wrong_rate = correct['wrong'] / total
        print(f"Accuracy: {accuracy:.1%}  |  Useful (OK+UNC): {useful:.1%}  |  Wrong rate: {wrong_rate:.1%}")
    print()
    print("By language × expected:")
    for k, v in sorted(by_lang.items()):
        n = sum(v.values())
        print(f"  {k:12s}  n={n:2d}  OK={v['OK']:2d}  UNC={v['UNC']:2d}  WRONG={v['WRONG']:2d}")
    print()
    print("By genre × expected:")
    for k, v in sorted(by_genre.items()):
        n = sum(v.values())
        print(f"  {k:24s}  n={n:2d}  OK={v['OK']:2d}  UNC={v['UNC']:2d}  WRONG={v['WRONG']:2d}")

    # --- Statistical AUROC / Brier per lang × detector (cal_test mode's main value)
    auroc_table = {}
    if len(results) >= 20:  # only compute if we have enough data
        print()
        print("=" * 110)
        print(f"{'lang':<6} {'detector':<12} {'n':>5} {'AUROC':>8} {'Brier':>8}  quality")
        print("-" * 60)
        # ensemble + each detector
        score_fields = [("ensemble", lambda r: r.get("ensemble_score"))]
        for dname in ("ai_detect", "radar", "binoculars", "desklib"):
            score_fields.append((dname, lambda r, d=dname: (r["detectors"].get(d) or {}).get("score")))

        # bucket by lang
        by_lang_results = defaultdict(list)
        for r in results:
            by_lang_results[r["lang"]].append(r)
        for lang in sorted(by_lang_results.keys()):
            rows = by_lang_results[lang]
            auroc_table[lang] = {}
            for dname, getter in score_fields:
                pairs = []
                for r in rows:
                    s = getter(r)
                    if isinstance(s, (int, float)):
                        y = 1 if r["expected"] == "ai" else 0
                        pairs.append((float(s), y))
                auroc = compute_auroc(pairs)
                brier = brier_score(pairs)
                auroc_table[lang][dname] = {"n": len(pairs), "auroc": auroc, "brier": brier}
                if auroc is None:
                    continue
                q = "✅" if auroc >= 0.85 else "🟡" if auroc >= 0.75 else "⚠" if auroc >= 0.65 else "❌"
                print(f"{lang:<6} {dname:<12} {len(pairs):>5} {auroc:>8.3f} {brier:>8.3f}  {q}")

    # Write CSV
    with csv_out.open("w") as f:
        w = csv.writer(f)
        w.writerow(["label", "lang", "expected", "genre", "consensus", "ensemble_score", "verdict",
                    "ai_detect_score", "radar_score", "binoculars_score", "desklib_score",
                    "ai_detect_raw", "radar_raw", "binoculars_raw", "desklib_raw"])
        for r in results:
            d = r["detectors"]
            w.writerow([
                r["label"], r["lang"], r["expected"], r["genre"], r["consensus"],
                r["ensemble_score"], r["verdict"],
                (d.get("ai_detect") or {}).get("score"),
                (d.get("radar") or {}).get("score"),
                (d.get("binoculars") or {}).get("score"),
                (d.get("desklib") or {}).get("score"),
                (d.get("ai_detect") or {}).get("raw_score"),
                (d.get("radar") or {}).get("raw_score"),
                (d.get("binoculars") or {}).get("raw_score"),
                (d.get("desklib") or {}).get("raw_score"),
            ])
    json_out.write_text(json.dumps({
        "ts": ts,
        "mode": "cal_test" if args.from_cal_test else "hand_curated",
        "corpus_size": len(corpus),
        "weights_observed": results[0]["weights"] if results else None,
        "summary": {"total": total, "correct": correct['correct'], "uncertain": correct['uncertain'], "wrong": correct['wrong']},
        "auroc_table": auroc_table,
        "by_lang": by_lang, "by_genre": by_genre,
        "results": results,
    }, indent=2, ensure_ascii=False))

    print(f"\nCSV:  {csv_out}")
    print(f"JSON: {json_out}")


if __name__ == "__main__":
    main()
