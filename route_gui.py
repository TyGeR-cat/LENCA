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
     остаются перекрёстки с нужным числом дорог, в журнал добавляется шаг.
  3. Дальше вводи длину следующей дороги, и так далее.

Сохранение прогона
  Все подтверждённые шаги записываются в steps.csv в рабочей папке.
  Варианты для продолжения поиска сохраняются в служебных файлах NumPy.
  Можно также загрузить прежний CSV с вариантами со столбцами arcs и pending.
  Кнопка "Начать заново" переносит файлы предыдущего прогона в архив.

Первая дорога: если ты начал движение посреди дороги, её полная длина
неизвестна, поэтому у неё нет максимума (галочка на первом шаге). Если начал
ровно с перекрёстка - сними галочку, и максимум тоже будет применяться.
"""

import argparse
import csv
import io
import json
import math
import os
import shutil
import sys
import threading
import tempfile
import time
import traceback
import webbrowser
from contextlib import contextmanager
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import find_route_3 as fr
from route_map import map_route, overview, segments_in_bounds

# ============================================================
# НАСТРОЙКИ
# ============================================================

HOST = "127.0.0.1"
PORT = 8765
WORK_DIR = "gui_session"
JOURNAL_FILE = "steps.csv"
DEFAULT_DEAD_ZONE = 0.05
SHOW_ROWS = 50                 # маршрутов на странице списка
VECTOR_LIMIT = 150             # при большом числе совпадений используем обзорный слой
MAX_SAVE_ROWS = 3_000_000      # больше строк в CSV не пишем (слишком долго и тяжело)
ROOT = Path(__file__).resolve().parent
REGIONAL_INPUT = ROOT / "data" / "northwestern-roadnet.osm.pbf"
REGIONAL_CACHE = ROOT / "graph_cache_northwestern"
REGIONAL_WORK = ROOT / "gui_session_northwestern"

# ============================================================
# СОСТОЯНИЕ
# ============================================================

G = None                       # граф (загружается при старте)
LOCK = threading.Lock()
_csv_cache = {"key": None, "cand": None, "pending": True}
_preview_cache = {}


class UserError(Exception):
    """Ошибка, понятная пользователю (показывается в интерфейсе)."""


def load_candidates(path):
    """Варианты из служебного снимка или импортированного CSV.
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
            if Path(path).suffix.lower() == ".npy":
                cand = np.load(path, allow_pickle=False)
                if cand.ndim != 2 or not cand.shape[1] or not np.issubdtype(cand.dtype, np.integer):
                    raise ValueError("Файл шага должен содержать таблицу дуг.")
                pending = True
            else:
                cand, pending = fr.read_candidates_csv(path)
        except (OSError, ValueError) as error:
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


@contextmanager
def atomic_file(path):
    path = Path(path)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".lenca-", delete=False)
    try:
        with temporary:
            yield temporary
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def write_session(work_dir, session):
    os.makedirs(work_dir, exist_ok=True)
    with atomic_file(session_file(work_dir)) as f:
        f.write(json.dumps(session, ensure_ascii=False, indent=1).encode("utf-8"))


def step_source(step):
    return step.get("snapshot") or step["csv"]  # поддержка сессий со старыми CSV


def sync_journal(work_dir, steps):
    path = Path(work_dir) / JOURNAL_FILE
    if not steps and not path.exists():
        return

    table = io.StringIO(newline="")
    writer = csv.writer(table, delimiter=fr.CSV_DELIMITER)
    writer.writerow(("step", "time", "length_m", "roads", "tolerance_percent", "after_road", "matches",
                     "dead_zone_percent"))
    for step in steps:
        length = str(step["length"]).replace(".", fr.CSV_DECIMAL)
        tolerance = format(step["tol"] * 100, ".12g").replace(".", fr.CSV_DECIMAL)
        dead_zone = format(step_dead_zone(step) * 100, ".12g").replace(".", fr.CSV_DECIMAL)
        writer.writerow((step["step"], step["time"], length, step["roads"], tolerance,
                         step["after_road"], step["count"], dead_zone))
    data = table.getvalue().encode(fr.CSV_ENCODING)
    if path.exists() and path.read_bytes() == data:
        return
    with atomic_file(path) as f:
        f.write(data)


def state(work_dir):
    steps = read_session(work_dir)["steps"]
    journal_error = ""
    try:
        sync_journal(work_dir, steps)
    except OSError:
        journal_error = "Не удалось обновить steps.csv. Закрой файл, если он открыт, и обнови страницу."
    return {
        "work_dir": work_dir,
        "steps": steps,
        "current_csv": step_source(steps[-1]) if steps else "",
        "journal_error": journal_error,
        "tolerance": fr.TOLERANCE,
        "dead_zone": DEFAULT_DEAD_ZONE,
        "segments": int(len(G["seg_len"])),
        "cache": fr.CACHE_DIR,
        "show_rows": SHOW_ROWS,
    }


# ============================================================
# ТАБЛИЦА ВАРИАНТОВ
# ============================================================

def make_rows(cand, pending, length, first_mid, scores):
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
    junction_degrees = G["deg"][fr.arc_head(G, cand[:, :-1])].tolist()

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
            "junction_degrees": junction_degrees[i],
            "match_percent": float(scores[i] * 100) if scores is not None else None,
            "names": fr.arc_road_names(G, last),
            "map": map_route(G, cand[i], pending, length, first_mid),
        })
    return rows


def parse_number(body, key, label, minimum=None):
    try:
        value = float(str(body.get(key, "")).replace(",", "."))
    except ValueError:
        raise UserError(f"{label}: нужно число")
    if not math.isfinite(value):
        raise UserError(f"{label}: нужно конечное число")
    if minimum is not None and value < minimum:
        raise UserError(f"{label}: не меньше {minimum:g}")
    return value


# ============================================================
# API
# ============================================================

def read_tolerances(body):
    outer = parse_number(body, "tol", "Внешний допуск, %", 0) / 100
    inner = (parse_number(body, "dead_zone", "Зона нечувствительности, %", 0) / 100
             if "dead_zone" in body else min(DEFAULT_DEAD_ZONE, outer))
    if inner > outer:
        raise UserError("Зона нечувствительности должна быть не шире внешнего допуска.")
    return inner, outer


def step_dead_zone(step):
    return step.get("dead_zone", min(DEFAULT_DEAD_ZONE, step["tol"]))


def previous_measurements(work_dir, source, columns):
    """Восстанавливаем замеры для участков из цепочки сохранённых шагов."""
    if not source or columns < 2:
        return ()
    steps = {
        os.path.normcase(os.path.abspath(step_source(step))): step
        for step in read_session(work_dir)["steps"]
    }
    measurements = []
    for column in range(columns - 2, -1, -1):
        step = steps.get(os.path.normcase(os.path.abspath(source)))
        if not step:
            break
        if step.get("measured", True) and step["length"] > 0:
            measurements.append((column, step["length"], step_dead_zone(step),
                                 step["tol"], bool(step.get("first_mid"))))
        source = step.get("source", "")
        if not source:
            break
    return tuple(reversed(measurements))


def distance_membership(lengths, measured, inner, outer, minimum_only):
    """Степень соответствия длины в диапазоне от 0 до 1."""
    delta = (measured - lengths.astype(np.float64)) / measured
    error = np.maximum(delta, 0) if minimum_only else np.abs(delta)
    if outer == inner:
        return (error <= np.nextafter(inner, np.inf)).astype(np.float64)
    scores = np.clip((outer - error) / (outer - inner), 0, 1)
    scores[error <= np.nextafter(inner, np.inf)] = 1
    scores[error >= np.nextafter(outer, -np.inf)] = 0
    return scores


def route_scores(view, measurements):
    if not measurements:
        return None
    scores = np.ones(len(view), dtype=np.float64)
    for column, measured, inner, outer, minimum_only in measurements:
        lengths = fr.arc_length(G, view[:, column])
        scores *= distance_membership(lengths, measured, inner, outer, minimum_only)
    return scores


def api_state(body):
    return state(body.get("work_dir") or WORK_DIR)


def api_preview(body):
    """Варианты для дороги, по которой едем сейчас (минимум без максимума)."""
    inner, tol = read_tolerances(body)
    offset = max(0, int(body.get("offset") or 0))

    source = (body.get("csv") or "").strip()
    cand, pending = load_candidates(source)
    first = cand is None

    raw_length = str(body.get("length", "")).strip()
    length = parse_number(body, "length", "Длина", 0) if raw_length else 0.0

    if first and length <= 0:
        return {"need_length": True, "count": 0, "rows": [], "pending": True, "first": first}

    first_mid = bool(body.get("first_mid", True)) if first else False
    columns = 1 if first else cand.shape[1]
    measurements = previous_measurements(body.get("work_dir") or WORK_DIR, source, columns)
    if pending and length > 0:
        measurements += ((columns - 1, length, inner, tol, True),)
    key = (None if first else _csv_cache["key"], length, tol, first_mid, measurements)
    if _preview_cache.get("key") != key:
        view = fr.preview_candidates(G, cand, pending, length, tol)
        lengths = fr.arc_length(G, view[:, -1])
        scores = route_scores(view, measurements)
        order = np.lexsort((lengths, -scores)) if scores is not None else np.argsort(lengths, kind="stable")
        layer = overview(G, view, pending, length, first_mid) if len(view) > VECTOR_LIMIT else None
        _preview_cache.update(key=key, view=view, order=order, layer=layer, scores=scores)
    view, order, layer, scores = (_preview_cache[key] for key in ("view", "order", "layer", "scores"))
    page = order[offset:offset + SHOW_ROWS]
    rows = make_rows(view[page], pending, length, first_mid,
                     scores[page] if scores is not None else None) if len(page) else []
    other = np.concatenate((order[:offset], order[offset + SHOW_ROWS:])) if len(view) <= VECTOR_LIMIT else []

    return {
        "count": int(len(view)),
        "total": int(len(G["out_arcs"]) if first else len(cand)),
        "rows": rows,
        "overview": layer,
        "map_routes": [row["map"] for row in rows] + [
            map_route(G, view[i], pending, length, first_mid) for i in other
        ] if layer is None else [],
        "page_size": SHOW_ROWS,
        "scored_legs": len(measurements),
        "pending": bool(pending),
        "first": first,
        "roads_in_route": int(view.shape[1]) if len(view) else 0,
        "min_len": length * (1 - tol) if pending else None,
    }


def demo_bounds(body):
    bounds = body.get("bounds")
    if bounds is None:
        return None
    if (not isinstance(bounds, list) or len(bounds) != 4
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in bounds)):
        raise UserError("Не удалось прочитать выделенную область.")
    south, west, north, east = bounds
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        raise UserError("Выдели прямоугольник в пределах карты.")
    return bounds


def choose_demo_arcs(bounds, node_count=4):
    """Ищем направленный маршрут с заданным числом различных узлов."""
    arcs = G["out_arcs"]
    allowed = segments_in_bounds(G, *bounds) if bounds is not None else None
    long_enough = G["seg_len"] >= 1
    allowed = long_enough if allowed is None else allowed & long_enough
    eligible = arcs[allowed[arcs >> 1]]
    lengths = fr.arc_length(G, eligible)
    order = np.argsort(lengths, kind="stable")

    @lru_cache(maxsize=4096)
    def continuation(node):
        start, end = G["out_indptr"][node:node + 2]
        next_arcs = arcs[start:end]
        next_arcs = next_arcs[allowed[next_arcs >> 1]]
        indices = np.argsort(fr.arc_length(G, next_arcs))[::-1]
        heads = fr.arc_head(G, next_arcs)
        return tuple(zip(next_arcs[indices].tolist(), heads[indices].tolist()))

    order = order[::-1]
    if bounds is None:
        preferred = (lengths[order] >= 3000) & (lengths[order] <= 18000)
        order = np.r_[order[preferred], order[~preferred]]

    first_arcs = eligible[order]
    tails = fr.arc_tail(G, first_arcs)
    heads = fr.arc_head(G, first_arcs)
    deadline = time.monotonic() + 5
    if len(first_arcs) >= node_count - 1 and len(np.union1d(tails, heads)) >= node_count:
        for first, tail, head in zip(first_arcs, tails, heads):
            if time.monotonic() >= deadline:
                break
            if tail == head:
                continue
            path, nodes = [int(first)], [int(tail), int(head)]
            visited = set(nodes)
            stack = [iter(continuation(nodes[-1]))]
            while stack:
                if len(nodes) == node_count:
                    return np.array(path, dtype=arcs.dtype)
                if time.monotonic() >= deadline:
                    break
                next_arc = next(stack[-1], None)
                if next_arc is None:
                    stack.pop()
                    visited.remove(nodes.pop())
                    path.pop()
                    continue
                arc, head = next_arc
                if head not in visited:
                    path.append(arc)
                    nodes.append(head)
                    visited.add(head)
                    stack.append(iter(continuation(head)))
    message = f"Не найден эталонный маршрут из {node_count} узлов."
    if time.monotonic() >= deadline:
        message = f"Не удалось подобрать маршрут из {node_count} узлов за отведённое время."
    if bounds is not None:
        message += " Выдели область побольше."
    raise UserError(message)


def api_demo(body):
    raw_count = str(body.get("node_count", 4)).strip()
    if not raw_count.isdecimal() or len(raw_count) > 9 or int(raw_count) < 2:
        raise UserError("Количество узлов должно быть целым числом от 2.")
    arcs = choose_demo_arcs(demo_bounds(body), int(raw_count))
    lengths = np.round(fr.arc_length(G, arcs), 2).tolist()
    junctions = fr.arc_head(G, arcs[:-1])
    first = arcs[0]
    reference = []
    for arc in arcs:
        coordinates = np.asarray(fr.arc_coordinates(G, arc))
        lon, lat = coordinates.T
        edges = fr.compute_edge_lengths(lon[:-1], lat[:-1], lon[1:], lat[1:])
        reference.append({"points": coordinates[:, ::-1].tolist(),
                          "meters": np.r_[0, np.cumsum(edges)].tolist()})
    base = Path(WORK_DIR) / "demo"
    base.mkdir(parents=True, exist_ok=True)
    return {"work_dir": tempfile.mkdtemp(prefix="run_", dir=base),
            "lengths": lengths, "roads": G["deg"][junctions].tolist(), "reference": reference,
            "original_road": {
                "names": fr.arc_road_names(G, first),
                "length": lengths[0],
                "points": reference[0]["points"],
            }}


def api_step(body):
    """Подтверждаем перекрёсток и сохраняем состояние поиска."""
    work_dir = (body.get("work_dir") or WORK_DIR).strip()
    length = parse_number(body, "length", "Длина", 0)
    inner, tol = read_tolerances(body)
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
        raise UserError(f"Слишком много вариантов ({len(new)}) для сохранения шага. "
                        "Введи длину побольше или уточни число дорог.")

    os.makedirs(work_dir, exist_ok=True)
    path = os.path.join(work_dir, f"step_{number:02d}.npy")
    with atomic_file(path) as f:
        np.save(f, new, allow_pickle=False)

    session["steps"].append({
        "step": number, "length": length, "tol": tol, "dead_zone": inner, "roads": roads,
        "measured": bool(pending),
        "first_mid": first_mid if cand is None else None,
        "source": (body.get("csv") or "").strip(), "snapshot": path,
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
    path = step_source(step)
    write_session(work_dir, session)
    try:
        os.replace(path, path + ".undone")
    except OSError:
        pass  # закрытый шаг отменён, даже если снимок открыт другой программой

    result = state(work_dir)
    result["current_csv"] = step.get("source", "")  # возвращаемся к источнику этого шага
    return {"ok": True, **result}


def api_reset(body):
    """Начать заново: файлы сессии уходят в подпапку archive_*."""
    work_dir = (body.get("work_dir") or WORK_DIR).strip()

    if os.path.isdir(work_dir):
        names = [n for n in os.listdir(work_dir)
                 if n in ("session.json", JOURNAL_FILE) or n.startswith(("step_", "preview_"))]
        if names:
            if JOURNAL_FILE in names:
                names.remove(JOURNAL_FILE)
                names.insert(0, JOURNAL_FILE)
            archive = tempfile.mkdtemp(prefix=time.strftime("archive_%Y%m%d_%H%M%S_"), dir=work_dir)
            for name in names:
                shutil.move(os.path.join(work_dir, name), os.path.join(archive, name))

    _csv_cache["key"] = None
    return {"ok": True, **state(work_dir)}


def api_save_preview(body):
    """Сохраняет текущий список (с фильтром по длине) в CSV для просмотра в Excel."""
    work_dir = (body.get("work_dir") or WORK_DIR).strip()
    length = parse_number(body, "length", "Длина", 0)
    _, tol = read_tolerances(body)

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
    "/api/demo": api_demo,
}

# ============================================================
# СТРАНИЦА
# ============================================================

PAGE = r"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Поиск маршрута по шагам</title>
<link rel="stylesheet" href="/static/leaflet/leaflet.css">
<style>
  :root {
    color-scheme:light;
    --bg:#fafafa; --panel:#fff; --text:#222; --muted:#666; --line:#d9d9d9;
    --accent:#1e6fd9; --action:#1e6fd9; --bad:#b3261e; --ok:#1b7f3b;
    --button:#f3f3f3; --button-line:#999; --field-line:#bbb; --selected:#edf5ff; --map-bg:#e9eef2;
  }
  :root[data-theme=dark] {
    color-scheme:dark;
    --bg:#11161d; --panel:#1a222d; --text:#ecf0f6; --muted:#aebac9; --line:#364455;
    --accent:#8ab7ff; --action:#2669c4; --bad:#ff9b93; --ok:#85dba3;
    --button:#243141; --button-line:#506078; --field-line:#54627a; --selected:#203b58; --map-bg:#202a37;
  }
  * { box-sizing: border-box; }
  body { font: 14px/1.45 system-ui, sans-serif; margin: 0; padding: 16px 20px 40px; color:var(--text); background:var(--bg); }
  header { display:flex; justify-content:space-between; gap:12px; align-items:center; margin-bottom:12px; }
  h1 { font-size:20px; margin:0; }
  section { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px 14px; margin-bottom:12px; }
  label { display:inline-block; margin-right:10px; }
  input[type=text], input[type=number] { padding:5px 7px; border:1px solid var(--field-line); border-radius:5px; font:inherit; }
  input.path { width: min(620px, 80vw); font-family: ui-monospace, Consolas, monospace; font-size:13px; }
  .row { margin: 6px 0; display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center; }
  button { padding:6px 12px; border:1px solid var(--button-line); border-radius:6px; background:var(--button); color:var(--text); font:inherit; cursor:pointer; }
  button.primary { background:var(--action); border-color:var(--action); color:#fff; font-weight:600; }
  button:disabled { opacity:.5; cursor:default; }
  #length { width: 130px; font-size:18px; }
  #roads { width: 70px; font-size:18px; }
  #tol, #deadZone { width: 70px; }
  .route-score { color:var(--accent); font-weight:600; }
  #demoNodes { width:64px; }
  .hint { color:var(--muted); font-size:13px; }
  #status { margin: 8px 0; min-height: 20px; font-weight:600; }
  #status.err { color: var(--bad); } #status.ok { color: var(--ok); }
  .workspace { display:grid; grid-template-columns:minmax(0,1fr) minmax(300px,350px); gap:12px; }
  .map-panel { padding:0; overflow:hidden; margin:0; }
  #map { height:clamp(360px, 60vh, 700px); background:var(--map-bg); }
  :root[data-theme=dark] .leaflet-tile-pane { filter:invert(1) hue-rotate(180deg) brightness(.88) saturate(.72); }
  :root[data-theme=dark] :is(.leaflet-bar a, .leaflet-control-attribution, .leaflet-control-scale-line, .leaflet-tooltip) {
    color:var(--text); background:var(--panel); border-color:var(--line);
  }
  :root[data-theme=dark] .leaflet-control-attribution a { color:var(--accent); }
  #map.selecting-area { cursor:crosshair; touch-action:none; }
  #selectArea[aria-pressed=true] { border-color:var(--accent); background:var(--selected); }
  .map-toolbar { display:flex; flex-wrap:wrap; gap:8px 14px; align-items:center; padding:9px 12px; }
  .legend { display:inline-block; width:22px; border-top:3px solid #2154c5; vertical-align:middle; }
  .legend.pending { border-top:3px dashed #088990; }
  .legend.reference { border-top:3px dashed #3578ff; }
  .legend.location { width:9px; height:9px; border:0; border-radius:50%; background:#ea5536; }
  .sidebar { display:flex; flex-direction:column; align-self:start; min-height:0; margin:0; }
  .sidebar h2 { font-size:16px; margin:0 0 6px; }
  #rows { display:grid; align-content:start; gap:6px; height:clamp(290px, calc(60vh - 42px), 650px); overflow:auto; }
  .route { text-align:left; display:grid; gap:3px; background:var(--panel); border-color:var(--line); }
  .route:hover { border-color:var(--accent); }
  .route[aria-pressed=true] { border-color:var(--accent); background:var(--selected); }
  .route .hint { overflow-wrap:anywhere; }
  .route-chain { display:flex; align-items:end; flex-wrap:wrap; gap:3px 6px; }
  .route-leg { display:inline-flex; align-items:end; gap:6px; white-space:nowrap; }
  .junction { display:inline-grid; text-align:center; color:var(--muted); line-height:1; }
  .junction small { font-size:10px; font-weight:600; }
  .pager { display:flex; align-items:center; justify-content:space-between; gap:5px; margin-top:10px; }
  .step-nav { border-top:1px solid var(--line); padding-top:10px; }
  .map-details { padding:12px 14px; border-top:1px solid var(--line); }
  .map-details h2 { font-size:16px; margin:0 0 4px; }
  #history div { padding:5px 0; overflow-wrap:anywhere; }
  #history div + div { border-top:1px solid var(--line); }
  @media (max-width:760px) {
    .workspace { grid-template-columns:minmax(0,1fr); }
    #rows { height:250px; }
  }
  a { color: var(--accent); }
</style></head>
<body>
<header>
  <h1>Поиск маршрута по шагам</h1>
  <button id="theme" aria-pressed="false">Тёмная тема</button>
</header>

<section>
  <div class="row"><label>Рабочая папка прогона:
    <input type="text" class="path" id="workdir"></label></div>
  <div class="row"><label>Источник вариантов (снимок шага или CSV):
    <input type="text" class="path" id="csv" placeholder="пусто = начинаем с нуля: все дороги графа"></label></div>
  <div class="hint" id="graphinfo"></div>
</section>

<section>
  <div class="row"><b id="stepTitle">Шаг 1</b>
    <label id="firstWrap"><input type="checkbox" id="firstMid" checked>
      первую дорогу начали посреди неё (максимума длины нет)</label></div>
  <div class="row">
    <label>Пройдено по дороге, м: <input type="number" id="length" min="0" step="10" autofocus></label>
    <label>Зона нечувствительности, ±%
      <input type="number" id="deadZone" min="0" step="any" title="Внутри зоны соответствие равно 100%"></label>
    <label>Внешний допуск, ±%
      <input type="number" id="tol" min="0" step="any" title="На границе допуска оценка снижается до 0%"></label>
    <span class="hint">До подтверждения перекрёстка оценка снижается только для слишком коротких дорог.</span>
  </div>
  <div class="row">
    <label>Дорог на перекрёстке: <input type="number" id="roads" min="1" max="9" value="3"></label>
    <button class="primary" id="reach">Доехали до перекрёстка</button>
    <button id="undo">Отменить последний шаг</button>
    <button id="reset">Начать заново</button>
    <button id="savePreview">Сохранить список в CSV</button>
    <label>Узлов эталона <input id="demoNodes" type="number" min="2" step="1" value="4" required
      title="Считая начало и конец маршрута" aria-label="Узлов эталона с началом и концом"></label>
    <button id="demo">Демо-режим</button>
    <button id="demoPause" hidden>Пауза</button>
    <span class="hint" id="demoStatus" role="status"></span>
  </div>
</section>

<div id="status" role="status"></div>
<div class="workspace">
  <section class="map-panel" aria-label="Карта маршрутов">
    <div class="map-toolbar">
      <button id="fitAll" disabled>Все маршруты</button>
      <button id="selectArea" aria-pressed="false">Выделить область для демо</button>
      <button id="clearArea" hidden>Снять выделение</button>
      <span class="hint"><i class="legend"></i> Подтверждённые участки</span>
      <span class="hint"><i class="legend pending"></i> Текущая дорога</span>
      <span class="hint"><i class="legend location"></i> Возможное положение</span>
      <span class="hint" id="referenceLegend" hidden><i class="legend reference"></i> Пройденный путь эталона</span>
      <span class="hint" id="tileStatus"></span>
      <span class="hint" id="areaStatus" role="status"></span>
    </div>
    <div id="map"></div>
    <div class="map-details">
      <h2>Исходная дорога</h2>
      <div id="originalRoad" class="hint"></div>
      <button id="showOriginal" hidden style="margin-top:8px">Показать эталонный маршрут</button>
    </div>
    <div class="map-details">
      <h2>Журнал шагов · <span id="stepCount">0</span></h2>
      <div id="history" class="hint">Пока нет подтверждённых перекрёстков.</div>
      <div id="journalStatus" class="hint" role="status" hidden></div>
    </div>
  </section>
  <section class="sidebar">
    <h2>Возможные маршруты</h2>
    <div id="rows"></div>
    <div class="pager">
      <button id="prevPage" disabled>Предыдущая страница</button>
      <span class="hint" id="pageInfo"></span>
      <button id="nextPage" disabled>Следующая страница</button>
    </div>
    <div class="pager step-nav">
      <button id="prevStep" disabled aria-label="На шаг назад">←</button>
      <span class="hint" id="routeStepInfo">Текущий поиск</span>
      <button id="nextStep" disabled aria-label="На шаг вперёд">→</button>
    </div>
  </section>
</div>

<script src="/static/leaflet/leaflet.js"></script>
<script src="/static/map.js"></script>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let timer = null, seq = 0, offset = 0, pageSize = 50, demo = null;
let lastResults = {rows: [], count: 0};
let steps = [];
let reviewStep = null, reviewSeq = 0, livePreview = null;

function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  $('theme').setAttribute('aria-pressed', String(dark));
}

let savedTheme;
try { savedTheme = localStorage.getItem('lenca-theme'); } catch {}
setTheme(savedTheme ? savedTheme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches);
$('theme').addEventListener('click', () => {
  const dark = document.documentElement.dataset.theme !== 'dark';
  setTheme(dark);
  try { localStorage.setItem('lenca-theme', dark ? 'dark' : 'light'); } catch {}
});

async function api(path, body) {
  const r = await fetch(path, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {}) });
  const data = await r.json();
  if (!r.ok) { throw new Error(data.error || ('Ошибка ' + r.status)); }
  return data;
}

function fields() {
  return { work_dir: $('workdir').value.trim(), csv: $('csv').value.trim(), length: $('length').value,
           tol: $('tol').value, dead_zone: $('deadZone').value, roads: $('roads').value, first_mid: $('firstMid').checked };
}

function setStatus(text, kind) { const s = $('status'); s.textContent = text; s.className = kind || ''; }

function updatePager() {
  const locked = demo?.running && reviewStep === null;
  $('prevPage').disabled = !!locked || offset === 0;
  $('nextPage').disabled = !!locked || offset + lastResults.rows.length >= lastResults.count;
}

function updateStepNav() {
  const index = reviewStep ?? steps.length;
  $('prevStep').disabled = index === 0;
  $('nextStep').disabled = reviewStep === null;
  $('routeStepInfo').textContent = reviewStep === null ? 'Текущий поиск' : 'Шаг ' + steps[index].step;
}

function renderOriginalRoad() {
  const road = demo?.road;
  $('showOriginal').hidden = !road;
  if (road) {
    $('originalRoad').textContent = (road.names.join(', ') || 'Дорога без названия') +
      ' · ' + road.length.toLocaleString('ru') + ' м · исходный участок демо · узлов в эталоне ' + demo.nodeCount;
    return;
  }
  const distance = steps[0]?.length ?? (!$('csv').value.trim() ? Number($('length').value) : 0);
  $('originalRoad').textContent = distance > 0
    ? 'Первый замер · ' + distance.toLocaleString('ru') + ' м. Дорогу определяем по совпадениям на карте.'
    : 'Первый замер появится здесь после ввода длины.';
}

function renderResults(d = {rows: [], count: 0}) {
  lastResults = d;
  const rows = $('rows');
  rows.replaceChildren();
  rows.scrollTop = 0;
  pageSize = d.page_size || pageSize;
  if (!d.rows.length) {
    rows.innerHTML = '<span class="hint">Маршрутов пока нет</span>';
  }
  d.rows.forEach((r, i) => {
    const button = document.createElement('button');
    const title = r.names.join(', ') || 'Дорога без названия';
    const [lat, lon] = (r.map.position || r.end).map(n => n.toFixed(5));
    const detail = (r.end_name && !d.pending ? r.end_name + ' · ' : '') +
      (r.map.position ? 'Положение' : 'Конец текущей дороги') + ' ' + lat + ', ' + lon;
    button.className = 'route';
    button.setAttribute('aria-pressed', 'false');
    const chain = r.legs.map((meters, i) => {
      const count = r.junction_degrees[i - 1];
      const arrow = i ? '<span class="junction" aria-label="Дорог на перекрёстке ' + count +
        '"><small>' + count + '</small><span aria-hidden="true">→</span></span>' : '';
      return '<span class="route-leg">' + arrow + '<span>' +
        meters.toLocaleString('ru') + (i === r.legs.length - 1 ? ' м' : '') + '</span></span>';
    }).join('');
    const percent = r.match_percent;
    const score = percent === null ? 'Нет замеров для оценки' : 'Соответствие ' +
      (percent > 0 && percent < .01 ? '<0,01' : percent.toLocaleString('ru', {maximumFractionDigits: 2})) + '%';
    button.innerHTML = '<strong>' + (offset + i + 1) + '. ' + esc(title) + '</strong>' +
      '<span class="route-score" title="Оценка по доступным замерам">' + esc(score) + '</span>' +
      '<span class="route-chain">' + chain + '</span>' +
      '<span class="hint">' + esc(detail) + '</span>';
    button.addEventListener('click', () => {
      rows.querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed', 'false');
      button.setAttribute('aria-pressed', 'true');
      routeMap.select(r.map);
    });
    rows.append(button);
  });
  updatePager();
  $('pageInfo').textContent = d.rows.length ?
    (offset + 1).toLocaleString('ru') + '–' + (offset + d.rows.length).toLocaleString('ru') +
    ' из ' + d.count.toLocaleString('ru') : '';
  routeMap.show(d);
}

function renderState(st) {
  const previous = reviewStep === null ? null : steps[reviewStep];
  $('workdir').value = st.work_dir;
  $('csv').value = st.current_csv;
  if (!$('tol').value) { $('tol').value = Math.round(st.tolerance * 100); }
  if (!$('deadZone').value) { $('deadZone').value = st.dead_zone * 100; }
  $('graphinfo').textContent = 'Граф: ' + st.segments.toLocaleString('ru') + ' участков (кеш: ' + st.cache + ')';
  steps = st.steps;
  if (previous && (previous.snapshot || previous.csv) !==
      (steps[reviewStep]?.snapshot || steps[reviewStep]?.csv)) {
    resetStepView();
  }
  const n = steps.length;
  $('stepTitle').textContent = 'Шаг ' + (n + 1);
  $('stepCount').textContent = n.toLocaleString('ru');
  $('firstWrap').style.display = (st.current_csv === '') ? '' : 'none';
  $('history').innerHTML = n ? steps.map(s =>
      '<div><strong>Шаг ' + s.step + '</strong> · ' + s.length.toLocaleString('ru') +
      ' м · дорог на перекрёстке ' + s.roads + ' · совпадений ' + s.count.toLocaleString('ru') +
      '</div>').join('') : 'Пока нет подтверждённых перекрёстков.';
  $('journalStatus').textContent = st.journal_error || '';
  $('journalStatus').hidden = !st.journal_error;
  updateStepNav();
  renderOriginalRoad();
}

function resetStepView() {
  reviewStep = null;
  ++reviewSeq;
  offset = 0;
  livePreview = null;
  routeMap.setReviewMode(false);
}

async function reviewPreview() {
  const current = ++reviewSeq;
  const step = steps[reviewStep];
  $('prevPage').disabled = $('nextPage').disabled = true;
  setStatus('Загружаем результаты шага…', '');
  try {
    const d = await api('/api/preview', {
      work_dir: $('workdir').value.trim(),
      csv: step.snapshot || step.csv, length: '', tol: step.tol * 100, offset,
    });
    if (current !== reviewSeq) { return; }
    renderResults(d);
    routeMap.fitAll();
    setStatus('Шаг ' + step.step + ' · вариантов ' + d.count.toLocaleString('ru'), 'ok');
  } catch (e) {
    if (current === reviewSeq) { renderResults(); setStatus(e.message, 'err'); }
  }
}

function showLivePreview(view) {
  offset = view.offset;
  renderResults(view.data);
  setStatus(view.text, view.kind);
}

function moveStep(direction) {
  const index = (reviewStep ?? steps.length) + direction;
  if (index < 0 || index > steps.length) { return; }
  ++reviewSeq;
  reviewStep = index === steps.length ? null : index;
  offset = 0;
  routeMap.setReviewMode(reviewStep !== null);
  updateStepNav();
  if (reviewStep !== null) { reviewPreview(); }
  else if (livePreview) { showLivePreview(livePreview); routeMap.fitAll(); }
  else {
    renderResults();
    if (!demo?.running) { preview(); }
  }
}

async function refreshState() {
  try {
    resetStepView();
    cancelPreview();
    renderState(await api('/api/state', { work_dir: $('workdir').value.trim() }));
    await preview();
  }
  catch (e) { setStatus(e.message, 'err'); }
}

async function preview() {
  const my = ++seq;
  const run = demo?.running ? demo : null;
  const requestOffset = reviewStep === null ? offset : 0;
  renderOriginalRoad();
  if (reviewStep === null) { setStatus('Обновляем карту…', ''); }
  try {
    const d = await api('/api/preview', {...fields(), offset: requestOffset});
    if (my !== seq) { return; }
    if (run && !await waitDemo(run)) { return; }
    if (my !== seq) { return; }
    let text = d.need_length ? 'Введи пройденную длину дороги.' : 'Вариантов: ' + d.count.toLocaleString('ru');
    if (!d.need_length && d.pending && !$('length').value) { text += ' · положение на последнем перекрёстке'; }
    else if (!d.need_length && d.min_len !== null) { text += ' · текущая дорога от ' + Math.round(d.min_len) + ' м'; }
    livePreview = {data: d, text, kind: d.need_length ? '' : d.count ? 'ok' : 'err', offset: requestOffset};
    if (reviewStep === null) { showLivePreview(livePreview); }
    return d.need_length || !!d.count;
  } catch (e) {
    if (my === seq && reviewStep === null) { renderResults(); setStatus(e.message, 'err'); }
  }
}

function cancelPreview() { clearTimeout(timer); ++seq; if (reviewStep === null) { offset = 0; } }
function schedulePreview() { cancelPreview(); timer = setTimeout(preview, 250); }

async function reach() {
  const run = demo?.running ? demo : null;
  cancelPreview();
  $('reach').disabled = true;
  try {
    const d = await api('/api/step', fields());
    if (run && !await waitDemo(run)) { return; }
    if (!d.ok) { setStatus(d.message, 'err'); return; }
    renderState(d);
    $('length').value = '';
    await preview();
    if (!demo) { $('length').focus(); }
    return true;
  } catch (e) { setStatus(e.message, 'err'); }
  finally { $('reach').disabled = !!demo; }
}

async function simple(path, okText) {
  try {
    const d = await api(path, fields());
    if (d.steps) { resetStepView(); cancelPreview(); renderState(d); $('length').value = ''; await preview(); }
    setStatus(okText(d), 'ok');
  } catch (e) { setStatus(e.message, 'err'); }
}

const inputIds = ['workdir', 'csv', 'length', 'tol', 'deadZone', 'roads', 'firstMid'];
const demoControls = [...inputIds, 'reach', 'undo', 'reset', 'savePreview', 'demoNodes'];

function setDemoMessage(run, message) {
  run.message = message;
  $('demoStatus').textContent = run.paused ? 'Демо на паузе · ' + message : message;
}

async function waitDemo(run, remaining = 0) {
  while (!run.stop && (run.paused || remaining > 0)) {
    const running = !run.paused;
    const start = performance.now();
    await new Promise(resolve => {
      const timeout = running ? setTimeout(resolve, remaining) : null;
      run.wake = () => { clearTimeout(timeout); resolve(); };
    });
    run.wake = null;
    if (running) { remaining -= performance.now() - start; }
  }
  return !run.stop;
}

async function startDemo() {
  if (demo) {
    if (demo.running) {
      demo.stop = true;
      demo.wake?.();
      $('demo').disabled = true;
      $('demoPause').disabled = true;
      return;
    }
    const saved = demo.saved;
    demo = null;
    resetStepView();
    routeMap.setReference([]);
    demoControls.forEach(id => { $(id).disabled = false; });
    renderResults();
    routeMap.fitAll();
    await refreshStateFor(saved.workdir);
    inputIds.forEach(id => { $(id).value = saved[id]; });
    $('firstMid').checked = saved.checked;
    $('firstWrap').style.display = saved.csv ? 'none' : '';
    $('demo').textContent = 'Демо-режим';
    $('demoStatus').textContent = '';
    await preview();
    return;
  }

  if (!$('demoNodes').reportValidity()) { return; }
  const nodeCount = $('demoNodes').valueAsNumber;
  cancelPreview();
  const saved = Object.fromEntries(inputIds.map(id => [id, $(id).value]));
  saved.checked = $('firstMid').checked;
  const run = demo = {saved, nodeCount, stop: false, running: true, paused: false};
  const bounds = routeMap.getDemoBounds();
  routeMap.setAreaEnabled(false);
  demoControls.forEach(id => { $(id).disabled = true; });
  $('prevPage').disabled = $('nextPage').disabled = true;
  $('demo').textContent = 'Остановить демо';
  $('demoPause').textContent = 'Пауза';
  $('demoPause').hidden = false;
  $('demoPause').disabled = false;
  setDemoMessage(run, bounds ? 'Подбираем маршрут в выделенной области…' : 'Подбираем маршрут на карте…');
  try {
    const plan = await api('/api/demo', {bounds, node_count: nodeCount});
    const st = await api('/api/state', {work_dir: plan.work_dir});
    if (!await waitDemo(run)) { return; }
    run.road = plan.original_road;
    resetStepView();
    routeMap.setReference(plan.reference);
    renderState(st);
    $('tol').value = 3;
    $('deadZone').value = 1;
    $('firstMid').checked = false;
    $('length').value = '';
    renderResults();
    for (const [i, length] of plan.lengths.entries()) {
      for (const fraction of [0.4, 0.7, 1]) {
        if (!await waitDemo(run)) { break; }
        $('length').value = Math.max(0.01, Math.round(length * fraction * 100) / 100);
        routeMap.showProgress(i, fraction);
        setDemoMessage(run, 'Дорога ' + (i + 1) + ': ' + $('length').value + ' м');
        cancelPreview();
        if (!await preview()) { throw new Error('Нет совпадений на шаге демо.'); }
        await waitDemo(run, 1300);
      }
      if (run.stop || i >= plan.roads.length) { break; }
      $('roads').value = plan.roads[i];
      setDemoMessage(run, 'Перекрёсток · дорог: ' + plan.roads[i]);
      if (!await waitDemo(run, 1100)) { break; }
      if (!await reach()) { throw new Error('Не удалось подтвердить перекрёсток.'); }
      await waitDemo(run, 1700);
    }
    $('demoStatus').textContent = 'Демо завершено';
  } catch (e) { $('demoStatus').textContent = e.message; }
  finally {
    run.running = false;
    if (run.stop) { $('demoStatus').textContent = 'Демо остановлено'; }
    $('demo').disabled = false;
    $('demoPause').hidden = true;
    routeMap.setAreaEnabled(true);
    if (!run.road && !run.stop) {
      demo = null;
      demoControls.forEach(id => { $(id).disabled = false; });
      $('demo').textContent = 'Демо-режим';
    } else {
      $('demo').textContent = 'Выйти из демо';
    }
    updatePager();
  }
}

async function refreshStateFor(workDir) {
  cancelPreview();
  try { renderState(await api('/api/state', {work_dir: workDir})); }
  catch (e) { setStatus(e.message, 'err'); }
}

$('length').addEventListener('input', schedulePreview);
$('tol').addEventListener('input', schedulePreview);
$('deadZone').addEventListener('input', schedulePreview);
$('csv').addEventListener('change', schedulePreview);
$('firstMid').addEventListener('change', schedulePreview);
$('workdir').addEventListener('change', refreshState);
$('reach').addEventListener('click', reach);
$('undo').addEventListener('click', () => simple('/api/undo', () => 'Последний шаг отменён.'));
$('reset').addEventListener('click', () => {
  if (confirm('Начать заново? Файлы сессии уйдут в архивную подпапку.')) {
    simple('/api/reset', () => 'Начали заново. Текущий CSV пуст: поиск идёт по всему графу.');
  }
});
$('savePreview').addEventListener('click', () => simple('/api/save_preview',
  d => 'Список сохранён: ' + d.csv + ' (' + d.count.toLocaleString('ru') + ' вариантов)'));
$('fitAll').addEventListener('click', () => {
  $('rows').querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed', 'false');
  routeMap.fitAll();
});
$('prevStep').addEventListener('click', () => moveStep(-1));
$('nextStep').addEventListener('click', () => moveStep(1));
$('prevPage').addEventListener('click', () => { offset -= pageSize; reviewStep === null ? preview() : reviewPreview(); });
$('nextPage').addEventListener('click', () => { offset += pageSize; reviewStep === null ? preview() : reviewPreview(); });
$('demo').addEventListener('click', startDemo);
$('demoPause').addEventListener('click', () => {
  if (!demo?.running || demo.stop) { return; }
  demo.paused = !demo.paused;
  $('demoPause').textContent = demo.paused ? 'Продолжить демо' : 'Пауза';
  setDemoMessage(demo, demo.message);
  demo.wake?.();
});
$('showOriginal').addEventListener('click', () => {
  if (demo?.road) {
    $('rows').querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed', 'false');
    routeMap.showOriginal();
    $('map').scrollIntoView({block: 'nearest'});
  }
});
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
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        except ConnectionError:
            pass

    def do_GET(self):
        path = self.path.split("?")[0]
        assets = {
            "/static/leaflet/leaflet.js": "text/javascript",
            "/static/leaflet/leaflet.css": "text/css",
            "/static/map.js": "text/javascript",
        }
        if path in ("/", "/index.html"):
            payload = PAGE.encode("utf-8")
            mime = "text/html"
        elif path in assets:
            payload = (ROOT / path.lstrip("/")).read_bytes()
            mime = assets[path]
        else:
            self.send_json({"error": "не найдено"}, 404)
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except ConnectionError:
            pass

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
        except ConnectionError:
            pass
        except Exception as error:  # непредвиденное: покажем и в консоли
            traceback.print_exc()
            self.send_json({"error": f"Внутренняя ошибка: {error}"}, 500)


def main(argv=None):
    global G, WORK_DIR

    parser = argparse.ArgumentParser(description="GUI пошагового поиска маршрута")
    parser.add_argument("--work-dir", help="папка для журнала steps.csv и снимков поиска")
    parser.add_argument("--cache", help="папка кеша графа")
    parser.add_argument("--input", help="другой файл .osm.pbf")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    regional = not args.input and not args.cache
    WORK_DIR = args.work_dir or str(REGIONAL_WORK if regional else WORK_DIR)
    if regional:
        fr.INPUT_FILE = str(REGIONAL_INPUT)
        fr.CACHE_DIR = str(REGIONAL_CACHE)
        if not REGIONAL_INPUT.exists() and not (REGIONAL_CACHE / "meta.json").exists():
            parser.error("Карта СЗФО ещё не подготовлена. Запусти python prepare_osm.py.")
    if args.input:
        fr.INPUT_FILE = args.input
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
