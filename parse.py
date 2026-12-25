"""
Сбор материалов о «Честном знаке»: Коммерсант, РБК, Контур, Клерк, vc.ru.

pip install requests beautifulsoup4 trafilatura htmldate protego rich
python chz_all_v4.py --days 180 --limit 1000
python chz_all_v4.py --days 180 --limit 1000 --skip-search   # только докачать отложенное

pending.txt        отложенные ссылки
errors.log         ошибки последнего запуска
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
import time
from collections import Counter, defaultdict, deque
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from urllib.parse import quote_plus, urldefrag, urljoin, urlsplit, urlunsplit

import requests
import trafilatura
from bs4 import BeautifulSoup
from htmldate import find_date
from protego import Protego
from rich.console import Group
from rich.live import Live
from rich.table import Table

COLUMNS = ["id", "date", "source", "source_type", "signal_type", "author_hash", "text",
           "url", "source_week_total",
           "is_relevant", "subtopic", "author_type", "anxiety", "impact",
           "rule_ref", "duplicate_group"]

QUERIES = ["честный знак", "маркировка товаров", "ЦРПТ", "разрешительный режим"]


def searches(template):
    return [template.format(quote_plus(q)) for q in QUERIES]


# lists: страницы со списками; starts: стартовые статьи; sitemap: карта сайта
SOURCES = {
    "Контур": {
        "type": "service",
        "article": r"//kontur\.ru/(markirovka|market)/(spravka|news)/\d+",
        "lists": ["https://kontur.ru/markirovka/spravka/news",
                  "https://kontur.ru/markirovka/spravka",
                  "https://kontur.ru/markirovka/news",
                  "https://kontur.ru/markirovka/spravka/volny-markirovki"],
        "sitemap": "https://kontur.ru",
    },
    "Клерк": {
        "type": "media",
        "article": r"//(www\.)?klerk\.ru/(buh/(news|articles)/\d+|blogs/[\w-]+/\d+"
                   r"|user/\d+/\d+|razbory/[\w-]+)",
        "lists": ["https://www.klerk.ru/rubricator/markirovka-tovarov/"],
        "sitemap": "https://www.klerk.ru",
    },
    "Коммерсант": {
        "type": "media",
        "article": r"//(www\.)?kommersant\.ru/doc/\d+",
        "lists": searches("https://www.kommersant.ru/search/results?search_query={}"),
        "starts": ["https://www.kommersant.ru/doc/9206216",
                   "https://www.kommersant.ru/doc/9194943",
                   "https://www.kommersant.ru/doc/8625093"],
        "sitemap": "https://www.kommersant.ru",
    },
    "РБК": {
        "type": "media",
        "article": r"//(?!companies\.)([\w-]+\.)?rbc\.ru/"
                   r"((\w+/){0,2}\d{2}/\d{2}/\d{4}/\w+|rbcfreenews/\w+)",
        "lists": searches("https://www.rbc.ru/tags/?tag={}")
                 + searches("https://www.rbc.ru/search/?query={}"),
        "sitemap": "https://www.rbc.ru",
    },
    "vc.ru": {
        "type": "social",
        "article": r"//vc\.ru/(?:[\w-]+/){0,3}\d+-[\w-]+",
        "lists": ["https://vc.ru/tag/" + quote_plus(t)
                  for t in ("честныйзнак", "маркировка", "црпт")],
        "sitemap": "https://vc.ru",
    },
}

# ---------- тема ----------

# Однозначные признаки темы
STRONG = re.compile(r"""
    честн\w*\s+знак\w*
  | честныйзнак | chestn\w*[\s_-]*znak | честныйзнак\.рф
  | \bцрпт\b | \bcrpt\b
  | центр\w*\s+развития\s+перспективных\s+технологий
  | \bгис\s*[«"]?\s*мт\b
  | \bтс[\s-]*пиот\b
  | \bdata\s*-?\s*matrix\b | \bдата\s*-?\s*матрикс\w*
  | \bкод\w*\s+(?:маркировки|идентификации)
  | \bкиз(?:ы|а|ов|ам|ами|у|ом)?\b
  | (?:обязательн\w+|цифров\w+)\s+маркировк\w*
  | маркировк\w*\s+(?:товар|продукц|остатк|лекарств|обув|одежд|вод[ыа]|пив|молоч
        |табак|космет|бакале|консерв|корм|игруш|бад|шин|духов|парфюм|икр|велосипед
        |антисепт|медиздел|медицинск|безалког|напитк|масл|сладост|электро|радиоэл)\w*
  | (?:не)?маркированн\w+\s+(?:товар|продукц|вод|пив|молоч|табак|обув|одежд|остатк|лекарств)\w*
  | средств\w*\s+идентификации\s+товар\w*
  | по\s?экземплярн\w*\s+(?:уч[её]т|прослеживаемост)\w*
  | (?:эмисси|агрегаци|нанесени)\w*\s+код\w*
""", re.I | re.X)

# Признаки, которые сами по себе встречаются и в других темах
WEAK = re.compile(r"""
    маркиров\w* | (?:не)?маркированн\w*
  | разрешительн\w*\s+режим\w*
  | об[ъь][её]мно-?\s*сортов\w*
  | (?:вывод|выбыти|ввод)\w*\s+(?:\w+\s+)?(?:из|в)\s+оборот\w*
  | национальн\w*\s+каталог\w*
  | прослеживаемост\w*
  | средств\w*\s+идентификации
  | \bупд\b | частичн\w*\s+выбыти\w*
""", re.I | re.X)

ADS = re.compile(r"маркиров\w*\s+(?:интернет-?\s*)?реклам\w*"
                 r"|маркированн\w*\s+реклам\w*|реклам\w*\s+маркиров\w*", re.I)
SLUG = re.compile(r"markirov(?!\w*[-_](?:internet[-_])?reklam)|chestn\w*[-_]*znak|crpt"
                  r"|data[-_]?matri|gis[-_]mt|ts[-_]piot|razreshiteln\w*[-_]rezhim"
                  r"|po[-_]?eh?kzemplyarn|kod\w*[-_]identifikac", re.I)


def link_on_topic(text):
    text = ADS.sub(" ", text)
    return bool(STRONG.search(text) or re.search(r"маркиров|разрешительн\w*\s+режим", text, re.I))


def article_on_topic(title, text):
    if link_on_topic(title):
        return True
    text = ADS.sub(" ", text)
    strong = len(STRONG.findall(text))
    return strong >= 2 or (strong == 1 and len(WEAK.findall(text)) >= 2)


# ---------- настройки ----------

PAGINATION = re.compile(r"(?:[?&]page=|/page/?|PAGEN_\d+=)(\d+)", re.I)
UA = "Mozilla/5.0 (compatible; PainResearchBot/0.3)"
DELAY = 3             # пауза между запросами к одному сайту, секунды
MAX_DELAY = 30
MAX_FAILS = 5         # столько ответов 429/5xx подряд, и сайт откладывается
MAX_NET_FAILS = 3     # то же для ошибок соединения
MAX_PAUSE = 900
TIMEOUT = (20, 40)
MAX_TEXT = 30000
MAX_LIST_PAGES = 30   # глубина листания списков
SITEMAP_FILES = 40    # максимум файлов карты на сайт
CHECKED = Path("checked_v3.tsv")

session = requests.Session()
session.headers.update({"User-Agent": UA, "Accept-Language": "ru,en;q=0.5"})


def log_error(url, error):
    with open("errors.log", "a", encoding="utf-8") as f:
        f.write(f"{url}\t{error}\n")

# ---------- загрузка ----------

class Host:
    def __init__(self):
        self.delay = DELAY
        self.next_at = 0
        self.fails = 0
        self.denied = 0
        self.closed = None
        self.robots = None


hosts = defaultdict(Host)


def root_of(url):
    p = urlsplit(url)
    return f"{p.scheme}://{p.netloc}"


def pause_after(r, host):
    value = r.headers.get("Retry-After", "").strip()
    if value.isdigit():
        return int(value) + 1
    if value:
        try:
            return max(1, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError):
            pass
    return 30 * 2 ** host.fails


def postpone(host, reason, seconds, max_fails=MAX_FAILS):
    host.fails += 1
    host.next_at = time.time() + seconds
    if host.fails >= max_fails or seconds > MAX_PAUSE:
        host.closed = f"сайт отложен: {reason}"
    return None, reason, True


def fetch(url):
    """Возвращает (ответ, ошибка, стоит ли повторить)."""
    root = root_of(url)
    host = hosts[root]
    if host.closed:
        return None, host.closed, True
    time.sleep(max(0, host.next_at - time.time()))
    try:
        if host.robots is None:
            r = session.get(root + "/robots.txt", timeout=TIMEOUT)
            if r.status_code == 429 or r.status_code >= 500:
                return postpone(host, f"robots.txt: HTTP {r.status_code}", pause_after(r, host))
            host.robots = Protego.parse(r.text if r.ok else "")
            host.delay = max(host.delay, float(host.robots.crawl_delay(UA) or 0))
            time.sleep(host.delay)
        if not host.robots.can_fetch(url, UA):
            return None, "запрещено robots.txt", False
        r = session.get(url, timeout=TIMEOUT)
    except requests.RequestException as e:
        return postpone(host, type(e).__name__, 15 * 2 ** host.fails, MAX_NET_FAILS)

    if r.status_code in (429, 503):
        host.delay = max(host.delay, min(host.delay * 2, MAX_DELAY))
        return postpone(host, f"HTTP {r.status_code}", pause_after(r, host))

    host.next_at = time.time() + host.delay
    host.fails = 0
    if r.status_code in (401, 403):
        host.denied += 1
        if host.denied >= 3:
            host.closed = f"сайт закрыл доступ: HTTP {r.status_code}"
        return None, f"HTTP {r.status_code}", False
    if not r.ok:
        return None, f"HTTP {r.status_code}", False
    host.denied = 0
    return r, None, False


def fetch_wait(url, tick):
    """Загрузка с повторами; во время пауз обновляет таблицу."""
    host = hosts[root_of(url)]
    while True:
        while not host.closed and host.next_at > time.time():
            tick(f"пауза {host.next_at - time.time():.0f} с")
            time.sleep(min(0.5, max(0, host.next_at - time.time())))
        tick("загрузка")
        r, error, retry = fetch(url)
        if r is not None or not retry or host.closed:
            return r, error


def html_of(r):
    if "charset" not in r.headers.get("content-type", "").lower():
        r.encoding = r.apparent_encoding
    return r.text


# ---------- разбор статьи ----------

def clean_url(url):
    p = urlsplit(url.strip())
    return urlunsplit((p.scheme, p.netloc, p.path, "", ""))


def source_of(url):
    for name, cfg in SOURCES.items():
        if re.search(cfg["article"], url):
            return name
    return None


def json_ld(soup):
    found = {}
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            stack = [json.loads(tag.string or "")]
        except json.JSONDecodeError:
            continue
        while stack:
            node = stack.pop()
            if isinstance(node, list):
                stack.extend(node)
            elif isinstance(node, dict):
                if node.get("@graph"):
                    stack.append(node["@graph"])
                if node.get("datePublished"):
                    found.setdefault("date", str(node["datePublished"])[:10])
                    author = node.get("author")
                    if isinstance(author, list) and author:
                        author = author[0]
                    if isinstance(author, dict):
                        author = author.get("name")
                    if author:
                        found.setdefault("author", str(author))
    return found


def mask(text):
    text = re.sub(r"[\w.+-]+@[\w-]+\.\w+", "[email]", text)
    return re.sub(r"(?<!\d)(\+7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)",
                  "[телефон]", text)


def valid_date(value):
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)) and value <= date.today().isoformat()


def parse_article(html, soup):
    text = trafilatura.extract(html, include_comments=False, include_tables=True) or ""
    meta = json_ld(soup)
    published = meta.get("date", "")
    if not valid_date(published):
        published = find_date(html, original_date=True) or ""
        if not valid_date(published):
            published = ""
    author = meta.get("author")
    if not author:
        tag = soup.find("meta", attrs={"name": "author"})
        author = tag.get("content") if tag else None
    title = soup.title.get_text(strip=True) if soup.title else ""
    return title, mask(text).strip(), published, author


# ---------- датасет ----------

class Dataset:
    def __init__(self, path, since):
        self.path, self.since = Path(path), since
        self.rows = []
        if self.path.exists():
            with open(self.path, encoding="utf-8-sig", newline="") as f:
                self.rows = list(csv.DictReader(f))
        self.urls = {r["url"] for r in self.rows}
        self.next_id = max((int(r["id"]) for r in self.rows), default=0) + 1
        self.checked = {}  # адрес -> дата; пустая дата значит «не по теме»
        if CHECKED.exists():
            for line in CHECKED.read_text(encoding="utf-8").splitlines():
                url, _, day = line.partition("\t")
                self.checked[url] = day

    def known(self, url):
        return url in self.urls or (url in self.checked and self.checked[url] < self.since)

    def add(self, name, url, html, soup):
        if url in self.urls:
            return False
        title, text, published, author = parse_article(html, soup)
        on_topic = article_on_topic(title, text)
        if len(text) < 200 or not on_topic or not published or published < self.since:
            if len(text) >= 200 and (not on_topic or published):
                day = published if on_topic else ""
                self.checked[url] = day
                with open(CHECKED, "a", encoding="utf-8") as f:
                    f.write(f"{url}\t{day}\n")
            return False

        user_post = "klerk.ru/user/" in url or name == "vc.ru"
        row = dict.fromkeys(COLUMNS, "")
        row.update({
            "id": self.next_id,
            "date": published,
            "source": name,
            "source_type": "social" if user_post else SOURCES[name]["type"],
            "signal_type": "post" if user_post else "article",
            "author_hash": hashlib.sha256(author.lower().encode()).hexdigest()[:16] if author else "",
            "text": f"{title}\n{text}"[:MAX_TEXT],
            "url": url,
        })
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        with open(self.path, "a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        self.rows.append(row)
        self.urls.add(url)
        self.next_id += 1
        return True


# ---------- поиск ссылок ----------

class SearchBoard:
    """Таблица прогресса поиска."""
    def __init__(self, names, live):
        self.live = live
        self.rows = {n: {"stage": "", "done": 0, "left": 0, "found": 0,
                         "errors": 0, "state": "ждёт очереди"} for n in names}
        self.current = ""
        self.draw()

    def draw(self):
        finished = sum(r["state"].startswith("готово") for r in self.rows.values())
        table = Table(title=f"Поиск ссылок: сайтов готово {finished} из {len(self.rows)}")
        for col in ["Источник", "Этап", "Проверено", "Осталось", "Прогресс",
                    "Найдено ссылок", "Ошибки", "Состояние"]:
            table.add_column(col)
        for name, r in self.rows.items():
            total = r["done"] + r["left"]
            share = r["done"] / total if total else 0
            bar = "█" * int(share * 10) + "░" * (10 - int(share * 10))
            table.add_row(name, r["stage"], str(r["done"]), str(r["left"]),
                          f"{bar} {share:.0%}", str(r["found"]), str(r["errors"]), r["state"])
        self.live.update(Group(table, self.current))


def read_sitemap(r):
    data = r.content
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    for kind, body in re.findall(r"<(url|sitemap)>(.*?)</\1>",
                                 data.decode("utf-8", "replace"), re.S):
        loc = re.search(r"<loc>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</loc>", body, re.S)
        mod = re.search(r"<lastmod>\s*(\d{4}-\d{2}-\d{2})", body)
        title = re.search(r"<news:title>(.*?)</news:title>", body, re.S)
        if loc:
            yield (kind, unescape(loc.group(1).strip()), mod.group(1) if mod else "",
                   unescape(title.group(1)) if title else "")


def search_site(name, cfg, since, board, links):
    row = board.rows[name]
    found = set()

    def tick(state):
        row["state"] = state
        board.draw()

    def load(url):
        board.current = f"Проверяю: {url}"
        r, error = fetch_wait(url, tick)
        row["done"] += 1
        if error:
            row["errors"] += 1
            log_error(url, f"поиск: {error}")
        return r

    def collect(url):
        if source_of(url) == name:
            url = clean_url(url)
            found.add(url)
            links.add(url)
            row["found"] = len(found)

    # 1. Разделы, теги и поиск самого сайта
    row["stage"] = "списки"
    todo = deque(cfg.get("lists", []))
    visited = set(todo)
    while todo:
        row["left"] = len(todo)
        url = todo.popleft()
        r = load(url)
        row["left"] = len(todo)
        if r is None:
            continue
        before, pages = len(found), []
        base = PAGINATION.sub("", urlsplit(url).path).rstrip("/")
        for a in BeautifulSoup(html_of(r), "html.parser").find_all("a", href=True):
            try:
                full = urldefrag(urljoin(url, a["href"]))[0]
                page = PAGINATION.search(full)
                if page:
                    if (root_of(full) == root_of(url) and urlsplit(full).path.startswith(base)
                            and int(page.group(1)) <= MAX_LIST_PAGES):
                        pages.append(full)
                else:
                    collect(full)
            except ValueError:
                continue
        if len(found) > before:  # листаем, пока появляются новые статьи
            for page_url in pages:
                if page_url not in visited:
                    visited.add(page_url)
                    todo.append(page_url)

    # 2. Карта сайта
    root = cfg["sitemap"]
    host = hosts[root]
    row["stage"] = "карта сайта"
    if host.robots is None and not host.closed:
        load(root + "/robots.txt")
    if host.robots is not None and not host.closed:
        todo = list(host.robots.sitemaps) or [root + "/sitemap.xml"]
        visited = set()
        while todo and len(visited) < SITEMAP_FILES:
            url = todo.pop(0)
            if url in visited:
                continue
            row["left"] = min(len(todo) + 1, SITEMAP_FILES - len(visited))
            visited.add(url)
            r = load(url)
            children = []
            if r is not None:
                try:
                    for kind, loc, mod, title in read_sitemap(r):
                        if mod and mod < since:
                            continue
                        if kind == "sitemap":
                            children.append((mod, [int(x) for x in re.findall(r"\d+", loc)], loc))
                        elif SLUG.search(loc) or link_on_topic(title):
                            collect(loc)
                except (OSError, EOFError, ValueError) as e:
                    row["errors"] += 1
                    log_error(url, f"карта сайта: {e}")
            children.sort(reverse=True)  # сначала свежие
            todo = [c[2] for c in children] + todo
            row["left"] = min(len(todo), SITEMAP_FILES - len(visited))
    row["left"] = 0
    tick(f"готово, {host.closed}" if host.closed else "готово")


def search_all(since, links):
    active = {n: c for n, c in SOURCES.items()}
    with Live(refresh_per_second=4) as live:
        board = SearchBoard(active, live)
        try:
            for name, cfg in active.items():
                search_site(name, cfg, since, board, links)
            board.current = "Поиск завершён"
        except KeyboardInterrupt:
            board.current = "Поиск остановлен, перехожу к загрузке найденного"
        board.draw()


# ---------- загрузка статей ----------

def dashboard(queues, stats, data, status):
    table = Table(title=f"Загрузка статей, в датасете {len(data.rows)} строк")
    for col in ["Источник", "Загружено", "В очереди", "Сохранено", "Не подошло",
                "Ошибки", "Состояние"]:
        table.add_column(col)
    for name, queue in queues.items():
        s, state = stats[name], "готово"
        if queue:
            wait = hosts[root_of(queue[0])].next_at - time.time()
            state = f"пауза {wait:.0f} с" if wait > 1 else "в работе"
        elif s["postponed"]:
            state = f"отложено: {s['postponed']}"
        table.add_row(name, str(s["done"]), str(len(queue)), str(s["saved"]),
                      str(s["skipped"]), str(s["errors"]), state)
    latest = Table(title="Последние строки")
    for col in ["id", "date", "source", "text"]:
        latest.add_column(col, no_wrap=True, overflow="ellipsis", max_width=70)
    for r in data.rows[-5:]:
        latest.add_row(str(r["id"]), r["date"], r["source"], r["text"][:120].replace("\n", " "))
    return Group(table, latest, status)


def crawl(data, links, limit):
    active = [n for n, c in SOURCES.items()]
    queues = {n: deque() for n in active}
    stats = {n: Counter() for n in active}
    seen, pending = set(), set()

    def enqueue(url, force=False):
        url = clean_url(url)
        name = source_of(url)
        if not name or url in seen or (data.known(url) and not force):
            return
        seen.add(url)
        if stats[name]["done"] + len(queues[name]) >= limit:
            pending.add(url)
        else:
            queues[name].append(url)

    for name in active:
        for url in SOURCES[name].get("starts", []):
            enqueue(url, force=True)
    for url in sorted(links):
        enqueue(url)

    with Live(refresh_per_second=2) as live:
        try:
            while any(queues.values()):
                worked = False
                for name, queue in queues.items():
                    if not queue:
                        continue
                    url = queue[0]
                    host = hosts[root_of(url)]
                    if not host.closed and host.next_at > time.time():
                        continue
                    worked = True
                    live.update(dashboard(queues, stats, data, f"Загружаю: {url}"))
                    r, error, retry = fetch(url)
                    queue.popleft()
                    if error:
                        if retry and not host.closed:
                            queue.append(url)
                            continue
                        if retry:
                            stats[name]["postponed"] += 1
                            pending.add(url)
                        stats[name]["errors"] += 1
                        log_error(url, error)
                        continue
                    stats[name]["done"] += 1
                    try:
                        html = html_of(r)
                        soup = BeautifulSoup(html, "html.parser")
                        for a in soup.find_all("a", href=True):
                            if link_on_topic(a.get_text(" ", strip=True)):
                                try:
                                    enqueue(urljoin(url, a["href"]))
                                except ValueError:
                                    continue
                        saved = data.add(name, url, html, soup)
                        stats[name]["saved" if saved else "skipped"] += 1
                    except Exception as e:  # одна кривая страница не останавливает сбор
                        stats[name]["errors"] += 1
                        log_error(url, f"разбор: {type(e).__name__}: {e}")
                if not worked:
                    live.update(dashboard(queues, stats, data, "Жду, пока закончатся паузы"))
                    time.sleep(0.5)
            live.update(dashboard(queues, stats, data, "Готово"))
        except KeyboardInterrupt:
            live.update(dashboard(queues, stats, data, "Остановлено, собранное сохранено"))
        finally:
            for queue in queues.values():
                pending.update(queue)
            pending -= data.urls
            Path("pending.txt").write_text("\n".join(sorted(pending)), encoding="utf-8")
    print(f"Отложено до следующего запуска: {len(pending)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90, help="глубина сбора в днях")
    ap.add_argument("--limit", type=int, default=500, help="максимум страниц на источник")
    ap.add_argument("--out", default="signals_v3.csv")
    ap.add_argument("--skip-search", action="store_true", help="не искать новые ссылки")
    args = ap.parse_args()
    csv.field_size_limit(10 ** 7)
    Path("errors.log").write_text("", encoding="utf-8")
    since = (date.today() - timedelta(days=args.days)).isoformat()
    data = Dataset(args.out, since)
    before = len(data.rows)

    print("Версия 4. Этап 1 из 2: поиск ссылок")
    links = set()
    for name in ("pending.txt",):
        if Path(name).exists():
            lines = Path(name).read_text(encoding="utf-8-sig").splitlines()
            links |= {x.strip() for x in lines if x.strip().startswith("http")}
    if Path("signals.csv").exists():  # старые статьи перепроверяем заново
        with open("signals.csv", encoding="utf-8-sig", newline="") as f:
            links |= {r["url"] for r in csv.DictReader(f) if r.get("url")}
    links = {u for u in links if source_of(u)}
    if not args.skip_search:
        search_all(since, links)
    print(f"  Всего ссылок: {len(links)}")

    print("Этап 2 из 2: загрузка статей")
    crawl(data, links, args.limit)

    print(f"Новых строк: {len(data.rows) - before}, всего: {len(data.rows)}")
    for source, n in Counter(r["source"] for r in data.rows).most_common():
        print(f"  {source}: {n}")


if __name__ == "__main__":
    main()
