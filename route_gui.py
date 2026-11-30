"""
GUI для пошагового поиска маршрута "по ходу движения".

Запуск:   python3 route_gui.py
Затем открой в браузере http://127.0.0.1:8765  (сервер работает только на твоём
компьютере; браузер можно открыть и из Windows, если скрипт запущен в WSL).

Как пользоваться
  1. Введи, сколько уже проехал по текущей дороге (метры). Пока не доехали до
     перекрёстка, длину можно менять: список показывает все варианты НЕ КОРОЧЕ
     этой длины (с учётом допуска), максимума нет.
  2. Доехал до перекрёстка - введи, сколько там дорог, и нажми "Доехали до
     перекрёстка". Варианты длиннее введённой длины (+ допуск) отсекаются,
     остаются перекрёстки с нужным числом дорог, результат сохраняется в CSV.
  3. Дальше вводи длину следующей дороги, и так далее.

Работа через CSV
  Состояние поиска хранится в CSV, а не в памяти: каждый шаг читает CSV прошлого
  шага (поле "Текущий CSV") и пишет новый файл step_NN.csv в рабочую папку.
  Начинаем заново только по кнопке "Начать заново" (старые файлы уходят в
  архивную подпапку). Путь к CSV можно задать вручную, например чтобы
  продолжить с файла, который ты отредактировал в Excel (удалил лишние
  строки), - главное, чтобы остались столбцы arcs и pending.

Первая дорога: если ты начал движение посреди дороги, её полная длина
неизвестна, поэтому у неё нет максимума (галочка на первом шаге). Если начал
ровно с перекрёстка - сними галочку, и максимум тоже будет применяться.
"""

import argparse
import json
import os
import shutil
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import find_route_3 as fr

# ============================================================
# НАСТРОЙКИ
# ============================================================

HOST = "127.0.0.1"
PORT = 8765
WORK_DIR = "gui_session"       # сюда пишутся step_01.csv, step_02.csv, ... и session.json
SHOW_ROWS = 200                # сколько вариантов показывать в таблице
MAX_SAVE_ROWS = 3_000_000      # больше строк в CSV не пишем (слишком долго и тяжело)

# ============================================================
# СОСТОЯНИЕ
# ============================================================

G = None                       # граф (загружается при старте)
LOCK = threading.Lock()
_csv_cache = {"key": None, "cand": None, "pending": True}


class UserError(Exception):
    """Ошибка, понятная пользователю (показывается в интерфейсе)."""


def load_candidates(path):
    """Варианты из CSV (с кешем по времени изменения файла).
    Пустой путь - начало с нуля: возвращает (None, True)."""
    path = (path or "").strip()
    if not path:
        return None, True

    if not os.path.isfile(path):
        raise UserError(f"Файл не найден: {path}")

    stat = os.stat(path)
    key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)

    if _csv_cache["key"] != key:
        try:
            cand, pending = fr.read_candidates_csv(path)
        except ValueError as error:
            raise UserError(str(error))

        problem = fr.validate_candidates(G, cand)
        if problem:
            raise UserError(f"{path}: {problem}")

        _csv_cache.update(key=key, cand=cand, pending=pending)

    return _csv_cache["cand"], _csv_cache["pending"]


# ---------- сессия на диске ----------

def session_file(work_dir):
    return os.path.join(work_dir, "session.json")


def read_session(work_dir):
    try:
        with open(session_file(work_dir), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"steps": []}


def write_session(work_dir, session):
    os.makedirs(work_dir, exist_ok=True)
    with open(session_file(work_dir), "w", encoding="utf-8") as f:
        json.dump(session, f, ensure_ascii=False, indent=1)


def state(work_dir):
    steps = read_session(work_dir)["steps"]
    return {
        "work_dir": work_dir,
        "steps": steps,
        "current_csv": steps[-1]["csv"] if steps else "",
        "tolerance": fr.TOLERANCE,
        "segments": int(len(G["seg_len"])),
        "cache": fr.CACHE_DIR,
        "show_rows": SHOW_ROWS,
    }


# ============================================================
# ТАБЛИЦА ВАРИАНТОВ
# ============================================================

def make_rows(cand):
    """Строки для таблицы: начало и конец маршрута с координатами."""
    tail = fr.arc_tail(G, cand[:, 0])
    head = fr.arc_head(G, cand[:, -1])
    legs = np.round(fr.arc_length(G, cand), 0)

    start_lat = (G["node_lat"][tail] / 1e7).round(6).tolist()
    start_lon = (G["node_lon"][tail] / 1e7).round(6).tolist()
    end_lat = (G["node_lat"][head] / 1e7).round(6).tolist()
    end_lon = (G["node_lon"][head] / 1e7).round(6).tolist()
    start_osm = G["node_osm"][tail].tolist()
    end_osm = G["node_osm"][head].tolist()
    end_name = [G["node_names"][i] for i in G["node_name"][head].tolist()]
    degree = G["deg"][head].tolist()

    rows = []
    for i in range(len(cand)):
        last = int(cand[i, -1])
        rows.append({
            "start": [start_lat[i], start_lon[i]],
            "end": [end_lat[i], end_lon[i]],
            "start_node": start_osm[i],
            "end_node": end_osm[i],
            "end_name": end_name[i],
            "end_degree": degree[i],
            "legs": legs[i].astype(int).tolist(),
            "names": fr.arc_road_names(G, last),
        })
    return rows


def parse_number(body, key, label, minimum=None):
    try:
        value = float(str(body.get(key, "")).replace(",", "."))
    except ValueError:
        raise UserError(f"{label}: нужно число")
    if minimum is not None and value < minimum:
        raise UserError(f"{label}: не меньше {minimum:g}")
    return value


# ============================================================
# API
# ============================================================

def api_state(body):
    return state(body.get("work_dir") or WORK_DIR)


def api_preview(body):
    """Варианты для дороги, по которой едем сейчас (минимум без максимума)."""
    tol = parse_number(body, "tol", "Допуск, %", 0) / 100
    limit = int(body.get("limit") or SHOW_ROWS)

    cand, pending = load_candidates(body.get("csv"))
    first = cand is None

    raw_length = str(body.get("length", "")).strip()
    length = parse_number(body, "length", "Длина", 0) if raw_length else 0.0

    if pending and length <= 0:  # длину ещё не ввели - это не ошибка
        return {"need_length": True, "count": 0, "rows": [], "pending": True, "first": first}

    view = fr.preview_candidates(G, cand, pending, length, tol)
    lengths = fr.arc_length(G, view[:, -1]) if len(view) else np.zeros(0)
    order = np.argsort(lengths, kind="stable")[:limit]

    return {
        "count": int(len(view)),
        "total": int(len(G["out_arcs"]) if first else len(cand)),
        "rows": make_rows(view[order]) if len(order) else [],
        "pending": bool(pending),
        "first": first,
        "roads_in_route": int(view.shape[1]) if len(view) else 0,
        "min_len": length * (1 - tol) if pending else None,
    }


def api_step(body):
    """Доехали до перекрёстка: подтверждаем дорогу, фильтруем перекрёстки, пишем CSV."""
    work_dir = (body.get("work_dir") or WORK_DIR).strip()
    length = parse_number(body, "length", "Длина", 0)
    tol = parse_number(body, "tol", "Допуск, %", 0) / 100
    roads = int(parse_number(body, "roads", "Дорог на перекрёстке", 1))
    first_mid = bool(body.get("first_mid", True))

    cand, pending = load_candidates(body.get("csv"))
    if pending and length <= 0:
        raise UserError("Введи пройденную длину дороги (метры).")

    session = read_session(work_dir)
    number = len(session["steps"]) + 1

    try:
        new, after_road = fr.advance(G, cand, pending, length, roads, tol, first_mid)
    except MemoryError as error:
        raise UserError(str(error))

    if after_road == 0:
        return {"ok": False, "message": "Ни одна дорога не подходит по длине. "
                "Проверь длину и допуск; шаг не сохранён."}
    if len(new) == 0:
        return {"ok": False, "message": f"После этой дороги нет перекрёстков на {roads} "
                f"дорог (дорог подходящей длины: {after_road}). Шаг не сохранён."}
    if len(new) > MAX_SAVE_ROWS:
        raise UserError(f"Слишком много вариантов ({len(new)}) для сохранения в CSV. "
                        "Введи длину побольше или уточни число дорог.")

    os.makedirs(work_dir, exist_ok=True)
    path = os.path.join(work_dir, f"step_{number:02d}.csv")
    fr.save_csv(G, new, path, pending=True)

    session["steps"].append({
        "step": number, "length": length, "tol": tol, "roads": roads,
        "first_mid": first_mid if cand is None else None,
        "source": (body.get("csv") or "").strip(), "csv": path,
        "after_road": int(after_road), "count": int(len(new)),
        "time": time.strftime("%H:%M:%S"),
    })
    write_session(work_dir, session)

    return {"ok": True, "csv": path, "after_road": int(after_road),
            "count": int(len(new)), **state(work_dir)}


def api_undo(body):
    work_dir = (body.get("work_dir") or WORK_DIR).strip()
    session = read_session(work_dir)

    if not session["steps"]:
        raise UserError("Отменять нечего.")

    step = session["steps"].pop()
    if os.path.isfile(step["csv"]):
        os.replace(step["csv"], step["csv"] + ".undone")  # файл не теряем
    write_session(work_dir, session)

    result = state(work_dir)
    result["current_csv"] = step.get("source", "")  # возвращаемся к источнику этого шага
    return {"ok": True, **result}


def api_reset(body):
    """Начать заново: файлы сессии уходят в подпапку archive_*."""
    work_dir = (body.get("work_dir") or WORK_DIR).strip()

    if os.path.isdir(work_dir):
        names = [n for n in os.listdir(work_dir)
                 if n == "session.json" or n.startswith(("step_", "preview_"))]
        if names:
            archive = os.path.join(work_dir, "archive_" + time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(archive)
            for name in names:
                shutil.move(os.path.join(work_dir, name), os.path.join(archive, name))

    _csv_cache["key"] = None
    return {"ok": True, **state(work_dir)}


def api_save_preview(body):
    """Сохраняет текущий список (с фильтром по длине) в CSV для просмотра в Excel."""
    work_dir = (body.get("work_dir") or WORK_DIR).strip()
    length = parse_number(body, "length", "Длина", 0)
    tol = parse_number(body, "tol", "Допуск, %", 0) / 100

    cand, pending = load_candidates(body.get("csv"))
    view = fr.preview_candidates(G, cand, pending, length, tol)

    if len(view) == 0:
        raise UserError("Список пуст, сохранять нечего.")
    if len(view) > MAX_SAVE_ROWS:
        raise UserError(f"Слишком много вариантов ({len(view)}). Введи длину побольше.")

    os.makedirs(work_dir, exist_ok=True)
    path = os.path.join(work_dir, "preview_current.csv")
    fr.save_csv(G, view, path, pending=True)
    return {"ok": True, "csv": path, "count": int(len(view))}


ROUTES = {
    "/api/state": api_state,
    "/api/preview": api_preview,
    "/api/step": api_step,
    "/api/undo": api_undo,
    "/api/reset": api_reset,
    "/api/save_preview": api_save_preview,
}

# ============================================================
# СТРАНИЦА
# ============================================================

PAGE = r"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>Поиск маршрута по шагам</title>
<style>
  :root { --line:#d9d9d9; --accent:#1e6fd9; --bad:#b3261e; --ok:#1b7f3b; }
  * { box-sizing: border-box; }
  body { font: 14px/1.45 system-ui, sans-serif; margin: 0; padding: 16px 20px 40px; color:#222; background:#fafafa; }
  h1 { font-size: 20px; margin: 0 0 12px; }
  section { background:#fff; border:1px solid var(--line); border-radius:8px; padding:12px 14px; margin-bottom:12px; }
  label { display:inline-block; margin-right:10px; }
  input[type=text], input[type=number] { padding:5px 7px; border:1px solid #bbb; border-radius:5px; font:inherit; }
  input.path { width: min(620px, 80vw); font-family: ui-monospace, Consolas, monospace; font-size:13px; }
  .row { margin: 6px 0; display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center; }
  button { padding:6px 12px; border:1px solid #999; border-radius:6px; background:#f3f3f3; font:inherit; cursor:pointer; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
  button:disabled { opacity:.5; cursor:default; }
  #length { width: 130px; font-size:18px; }
  #roads { width: 70px; font-size:18px; }
  #tol { width: 70px; }
  .hint { color:#666; font-size:13px; }
  #status { margin: 8px 0; min-height: 20px; font-weight:600; }
  #status.err { color: var(--bad); } #status.ok { color: var(--ok); }
  table { border-collapse: collapse; width:100%; background:#fff; }
  th, td { border:1px solid var(--line); padding:4px 7px; text-align:left; vertical-align:top; }
  th { background:#f0f0f0; position:sticky; top:0; }
  td.num { text-align:right; white-space:nowrap; }
  td.coord { white-space:nowrap; font-family: ui-monospace, Consolas, monospace; font-size:13px; }
  .wrap { max-height: 60vh; overflow:auto; border:1px solid var(--line); border-radius:8px; }
  #history div { padding: 2px 0; }
  a { color: var(--accent); }
</style></head>
<body>
<h1>Поиск маршрута по шагам</h1>

<section>
  <div class="row"><label>Рабочая папка (сюда пишутся step_NN.csv):
    <input type="text" class="path" id="workdir"></label></div>
  <div class="row"><label>Текущий CSV (откуда берём варианты):
    <input type="text" class="path" id="csv" placeholder="пусто = начинаем с нуля: все дороги графа"></label></div>
  <div class="hint" id="graphinfo"></div>
</section>

<section>
  <div class="row"><b id="stepTitle">Шаг 1</b>
    <label id="firstWrap"><input type="checkbox" id="firstMid" checked>
      первую дорогу начали посреди неё (максимума длины нет)</label></div>
  <div class="row">
    <label>Пройдено по дороге, м: <input type="number" id="length" min="0" step="10" autofocus></label>
    <label>Допуск, %: <input type="number" id="tol" min="0" step="1"></label>
    <span class="hint">пока не доехали до перекрёстка, длину можно менять: показываются варианты не короче этой длины</span>
  </div>
  <div class="row">
    <label>Дорог на перекрёстке: <input type="number" id="roads" min="1" max="9" value="3"></label>
    <button class="primary" id="reach">Доехали до перекрёстка</button>
    <button id="undo">Отменить последний шаг</button>
    <button id="reset">Начать заново</button>
    <button id="savePreview">Сохранить список в CSV</button>
  </div>
</section>

<div id="status"></div>
<div class="wrap"><table>
  <thead><tr>
    <th>#</th><th>Начало маршрута (широта, долгота)</th><th>Конец текущей дороги (широта, долгота)</th>
    <th>Текущая дорога, м</th><th>Все дороги, м</th><th>Название дороги</th><th>Конечный узел</th>
  </tr></thead>
  <tbody id="rows"></tbody>
</table></div>

<section style="margin-top:12px"><b>Пройденные шаги</b><div id="history" class="hint">пока нет</div></section>

<script>
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let timer = null, seq = 0;

async function api(path, body) {
  const r = await fetch(path, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {}) });
  const data = await r.json();
  if (!r.ok) { throw new Error(data.error || ('Ошибка ' + r.status)); }
  return data;
}

function fields() {
  return { work_dir: $('workdir').value.trim(), csv: $('csv').value.trim(), length: $('length').value,
           tol: $('tol').value, roads: $('roads').value, first_mid: $('firstMid').checked };
}

function setStatus(text, kind) { const s = $('status'); s.textContent = text; s.className = kind || ''; }

function link(lat, lon) {
  const t = lat.toFixed(5) + ', ' + lon.toFixed(5);
  return '<a target="_blank" rel="noopener" href="https://www.openstreetmap.org/?mlat=' + lat + '&mlon=' + lon +
         '#map=16/' + lat + '/' + lon + '">' + t + '</a>';
}

function renderRows(rows) {
  $('rows').innerHTML = rows.map((r, i) => {
    const last = r.legs[r.legs.length - 1];
    const names = r.names.length ? esc(r.names.join(', ')) : '<span class="hint">без названия</span>';
    const end = (r.end_name ? '<b>' + esc(r.end_name) + '</b><br>' : '') +
                '<span class="hint">OSM ' + r.end_node + ', дорог: ' + r.end_degree + '</span>';
    return '<tr><td class="num">' + (i + 1) + '</td><td class="coord">' + link(r.start[0], r.start[1]) +
      '</td><td class="coord">' + link(r.end[0], r.end[1]) + '</td><td class="num">' + last +
      '</td><td class="num">' + r.legs.join(' → ') + '</td><td>' + names + '</td><td>' + end + '</td></tr>';
  }).join('');
}

function renderState(st) {
  $('workdir').value = st.work_dir;
  $('csv').value = st.current_csv;
  if (!$('tol').value) { $('tol').value = Math.round(st.tolerance * 100); }
  $('graphinfo').textContent = 'Граф: ' + st.segments.toLocaleString('ru') + ' участков (кеш: ' + st.cache + ')';
  const n = st.steps.length;
  $('stepTitle').textContent = 'Шаг ' + (n + 1);
  $('firstWrap').style.display = (st.current_csv === '') ? '' : 'none';
  $('history').innerHTML = n ? st.steps.map(s =>
      '<div>Шаг ' + s.step + ': ' + Math.round(s.length) + ' м, перекрёсток на ' + s.roads + ' дороги → ' +
      s.count.toLocaleString('ru') + ' вариантов (дорог подошло: ' + s.after_road.toLocaleString('ru') +
      ') <code>' + esc(s.csv) + '</code></div>').join('') : 'пока нет';
}

async function refreshState() {
  try { renderState(await api('/api/state', { work_dir: $('workdir').value.trim() })); }
  catch (e) { setStatus(e.message, 'err'); }
}

async function preview() {
  const my = ++seq;
  try {
    const d = await api('/api/preview', fields());
    if (my !== seq) { return; }
    if (d.need_length) { $('rows').innerHTML = ''; setStatus('Введи пройденную длину дороги.', ''); return; }
    renderRows(d.rows);
    let text = 'Вариантов: ' + d.count.toLocaleString('ru') + ' из ' + d.total.toLocaleString('ru');
    if (d.min_len !== null) { text += ' (текущая дорога не короче ' + Math.round(d.min_len) + ' м, максимума нет)'; }
    else { text += ' (дорога в этом файле уже подтверждена)'; }
    if (d.count > d.rows.length) { text += '; показаны первые ' + d.rows.length + ' по возрастанию длины'; }
    setStatus(text, d.count ? 'ok' : 'err');
  } catch (e) { if (my === seq) { $('rows').innerHTML = ''; setStatus(e.message, 'err'); } }
}

function schedulePreview() { clearTimeout(timer); timer = setTimeout(preview, 250); }

async function reach() {
  $('reach').disabled = true;
  try {
    const d = await api('/api/step', fields());
    if (!d.ok) { setStatus(d.message, 'err'); return; }
    renderState(d);
    $('length').value = '';
    $('rows').innerHTML = '';
    setStatus('Шаг сохранён: ' + d.csv + ' (дорог подошло: ' + d.after_road.toLocaleString('ru') +
              ', вариантов с продолжением: ' + d.count.toLocaleString('ru') + '). Введи длину следующей дороги.', 'ok');
    $('length').focus();
  } catch (e) { setStatus(e.message, 'err'); }
  finally { $('reach').disabled = false; }
}

async function simple(path, okText) {
  try {
    const d = await api(path, fields());
    if (d.steps) { renderState(d); $('rows').innerHTML = ''; $('length').value = ''; }
    setStatus(okText(d), 'ok');
  } catch (e) { setStatus(e.message, 'err'); }
}

$('length').addEventListener('input', schedulePreview);
$('tol').addEventListener('input', schedulePreview);
$('csv').addEventListener('change', schedulePreview);
$('firstMid').addEventListener('change', schedulePreview);
$('workdir').addEventListener('change', refreshState);
$('reach').addEventListener('click', reach);
$('undo').addEventListener('click', () => simple('/api/undo', () => 'Последний шаг отменён (его CSV переименован в .undone).'));
$('reset').addEventListener('click', () => {
  if (confirm('Начать заново? Файлы сессии уйдут в архивную подпапку.')) {
    simple('/api/reset', () => 'Начали заново. Текущий CSV пуст: поиск идёт по всему графу.');
  }
});
$('savePreview').addEventListener('click', () => simple('/api/save_preview',
  d => 'Список сохранён: ' + d.csv + ' (' + d.count.toLocaleString('ru') + ' вариантов)'));
$('roads').addEventListener('keydown', e => { if (e.key === 'Enter') { reach(); } });

refreshState();
</script></body></html>
"""

# ============================================================
# СЕРВЕР
# ============================================================


class Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):  # без шума в консоли
        pass

    def send_json(self, data, status=200):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            payload = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_json({"error": "не найдено"}, 404)

    def do_POST(self):
        handler = ROUTES.get(self.path.split("?")[0])
        if handler is None:
            self.send_json({"error": "не найдено"}, 404)
            return

        try:
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(size) or b"{}")
            with LOCK:
                result = handler(body)
            self.send_json(result)
        except UserError as error:
            self.send_json({"error": str(error)}, 400)
        except Exception as error:  # непредвиденное: покажем и в консоли
            traceback.print_exc()
            self.send_json({"error": f"Внутренняя ошибка: {error}"}, 500)


def main(argv=None):
    global G, WORK_DIR

    parser = argparse.ArgumentParser(description="GUI пошагового поиска маршрута")
    parser.add_argument("--work-dir", default=WORK_DIR, help="папка для step_NN.csv")
    parser.add_argument("--cache", help="папка кеша графа (по умолчанию из find_route.py)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    WORK_DIR = args.work_dir
    if args.cache:
        fr.CACHE_DIR = args.cache

    print("Загружаем граф...")
    G = fr.load_graph()
    print("Участков:", len(G["seg_len"]))

    server = ThreadingHTTPServer((HOST, args.port), Handler)
    url = f"http://{HOST}:{args.port}"
    print(f"\nGUI запущен: {url}\nОстановить: Ctrl+C")

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
