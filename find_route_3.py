"""
Поиск маршрута по карте: дорога -> перекрёсток -> дорога -> перекрёсток -> ...

Маршрут задаётся списком ROUTE (см. ниже). Скрипт:
  1. один раз читает .osm.pbf и строит компактный граф участков между
     перекрёстками (сохраняется в папку graph_cache);
  2. идёт по шагам маршрута, на каждом шаге оставляя только подходящие варианты;
  3. после каждого шага сохраняет CSV, в конце - итоговый CSV и GeoJSON.

Память: граф хранится в массивах numpy (десятки МБ), геометрия и названия
читаются с диска только для найденных маршрутов. Кеш можно собрать на мощной
машине и скопировать на слабую: для поиска нужен только numpy
(osmium и pyproj нужны лишь при сборке кеша).

Пошаговый режим "по ходу движения" с интерфейсом - route_gui.py (он продолжает поиск
прямо из CSV этого скрипта: столбцы arcs и pending).

Если после перекрёстка подходящих дорог несколько - сохраняются ВСЕ варианты.
Длина предыдущего пути на проверку следующей дороги не влияет.
"""

import csv
import json
import os
import time
from array import array

import numpy as np

# ============================================================
# НАСТРОЙКИ
# ============================================================

INPUT_FILE = "northwestern-fed-district-261031_roadnet.osm.pbf"
CACHE_DIR = "graph_cache"
OUTPUT_PREFIX = "route"  # route_step_01_road.csv, route_final.csv, ...


def road(length_m):
    """Дорога длиной length_m метров (допуск +-TOLERANCE).
    Первая дорога маршрута проверяется только по минимуму."""
    return ("road", length_m)


def turn(roads):
    """Перекрёсток, на котором сходятся `roads` дорог.
    В какую из них поедем дальше - не важно, важна только её длина."""
    return ("turn", roads)


# ------------------------------------------------------------
# ЗДЕСЬ ЗАДАЁТСЯ МАРШРУТ. Дорога всегда первая.
# ------------------------------------------------------------
ROUTE = [
    road(100000),
    turn(3),
    road(550),
    turn(4),
    road(310),
    
]

TOLERANCE = 0.20            # погрешность длины дорог (0.10 = +-10%)
RESPECT_ONEWAY = True       # учитывать односторонние дороги
MAX_CANDIDATES = 20_000_000  # защита от переполнения памяти (вариантов на шаге)
GEOJSON_LIMIT = 20_000      # сколько маршрутов максимум писать в GeoJSON
SAVE_STEP_FILES = True      # сохранять CSV после каждого шага
PRINT_LIMIT = 50            # сколько финальных точек печатать в консоль
PRINT_DETAILS = False       # печатать ещё и каждый маршрут целиком (дороги, перекрёстки)

# Настройки CSV под русский Excel: разделитель ";", кодировка UTF-8 с BOM,
# десятичная запятая. Для pandas/других программ: ",", "utf-8", ".".
CSV_DELIMITER = ";"
CSV_ENCODING = "utf-8-sig"
CSV_DECIMAL = ","

# Примыкающие дороги, по которым автомобиль не поедет (частные, лесные, с запретом
# проезда), физически остаются перекрёстком. С COUNT_SIDE_ROADS они учитываются
# при подсчёте дорог в узле и режут участки, но ехать по ним нельзя.
COUNT_SIDE_ROADS = True
# Пешеходные тропы и велодорожки тоже считать перекрёстком? Обычно нет: переходы
# и тротуары дали бы "перекрёсток" на каждом пешеходном переходе.
COUNT_PATHS_AT_JUNCTIONS = False

CACHE_VERSION = 4

# ============================================================
# ФИЛЬТР АВТОМОБИЛЬНЫХ ДОРОГ (как в find_road_segments.py)
# ============================================================

ALLOWED_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "unclassified", "residential",
    "living_street", "service", "track", "road",
}

DENIED_ACCESS = {"no", "private", "agricultural", "forestry"}

PATH_HIGHWAYS = {"footway", "path", "cycleway", "pedestrian", "bridleway", "steps"}


def is_car_road(way):
    tags = way.tags
    if tags.get("highway") not in ALLOWED_HIGHWAYS:
        return False
    if tags.get("area") == "yes":
        return False
    for key in ("motorcar", "motor_vehicle", "vehicle", "access"):
        value = tags.get(key)
        if value is not None:
            if value in DENIED_ACCESS:
                return False
            break
    return True


def is_side_road(way):
    """Дорога не для автомобиля, но физически примыкающая (учитываем в перекрёстках)."""
    if not COUNT_SIDE_ROADS:
        return False

    tags = way.tags
    if tags.get("area") == "yes":
        return False

    highway = tags.get("highway")
    if highway in ALLOWED_HIGHWAYS:  # сюда попадают только дороги с запретом проезда
        return True

    return COUNT_PATHS_AT_JUNCTIONS and highway in PATH_HIGHWAYS


def parse_oneway(tags):
    """0 - в обе стороны, 1 - только по порядку узлов way, -1 - против порядка.
    (2 - проезд закрыт: ставится отдельно для боковых дорог не для автомобиля.)"""
    if not RESPECT_ONEWAY:
        return 0
    value = tags.get("oneway")
    if value in ("yes", "true", "1"):
        return 1
    if value in ("-1", "reverse"):
        return -1
    if value in ("no", "false", "0"):
        return 0
    if tags.get("junction") in ("roundabout", "circular"):
        return 1
    if tags.get("highway") in ("motorway", "motorway_link"):
        return 1
    return 0


# ============================================================
# ЧТЕНИЕ КАРТЫ (нужно только при сборке кеша)
# ============================================================

def read_osm():
    """Читает pbf в плоские массивы. Никаких словарей на узел/ребро."""
    import osmium  # импорт здесь, чтобы для поиска по готовому кешу он не требовался

    class WayHandler(osmium.SimpleHandler):

        def __init__(self):
            super().__init__()
            self.refs = array("q")            # узлы всех ways подряд
            self.way_off = array("q", [0])    # границы ways в refs
            self.way_id = array("q")
            self.way_oneway = array("b")
            self.way_name = array("i")        # номер имени в таблице names
            self.names = {"": 0}
            self.side_ways = 0                # дорог только для учёта перекрёстков

        def way(self, w):
            passable = is_car_road(w)
            if not passable and not is_side_road(w):
                return

            refs = [n.ref for n in w.nodes]
            if len(refs) < 2:
                return

            tags = w.tags
            name = tags.get("name") or tags.get("ref") or ""
            name_idx = self.names.get(name)
            if name_idx is None:
                name_idx = len(self.names)
                self.names[name] = name_idx

            self.refs.extend(refs)
            self.way_off.append(len(self.refs))
            self.way_id.append(w.id)
            self.way_oneway.append(parse_oneway(tags) if passable else 2)
            self.way_name.append(name_idx)
            if not passable:
                self.side_ways += 1

    class NodeHandler(osmium.SimpleHandler):

        def __init__(self):
            super().__init__()
            self.ids = array("q")
            self.lon = array("d")
            self.lat = array("d")
            self.named_ids = array("q")   # узлы, у которых есть название
            self.named_idx = array("i")   # номер названия в таблице names
            self.names = {"": 0}

        def node(self, n):
            loc = n.location
            if not loc.valid():
                return
            self.ids.append(n.id)
            self.lon.append(loc.lon)
            self.lat.append(loc.lat)

            tags = n.tags
            name = tags.get("name") or tags.get("name:ru")
            if name:
                name_idx = self.names.get(name)
                if name_idx is None:
                    name_idx = len(self.names)
                    self.names[name] = name_idx
                self.named_ids.append(n.id)
                self.named_idx.append(name_idx)

    print("  Читаем дороги...")
    ways = WayHandler()
    ways.apply_file(INPUT_FILE)
    print("  Дорог всего:", len(ways.way_id))
    print("  Из них не для автомобиля (учтены только как перекрёстки):", ways.side_ways)

    print("  Читаем координаты...")
    nodes = NodeHandler()
    nodes.apply_file(INPUT_FILE)
    print("  Узлов в файле:", len(nodes.ids))
    print("  Из них с названием:", len(nodes.named_ids))

    names = [""] * len(ways.names)
    for name, idx in ways.names.items():
        names[idx] = name

    node_names = [""] * len(nodes.names)
    for name, idx in nodes.names.items():
        node_names[idx] = name

    named_ids = np.array(nodes.named_ids, dtype=np.int64)
    named_idx = np.array(nodes.named_idx, dtype=np.int32)
    order = np.argsort(named_ids, kind="stable")
    named_ids, named_idx = named_ids[order], named_idx[order]

    node_ids = np.array(nodes.ids, dtype=np.int64)
    node_lon = np.array(nodes.lon, dtype=np.float64)
    node_lat = np.array(nodes.lat, dtype=np.float64)

    # в pbf узлы обычно уже отсортированы по id, но проверим
    if len(node_ids) > 1 and not np.all(node_ids[1:] > node_ids[:-1]):
        order = np.argsort(node_ids, kind="stable")
        node_ids, node_lon, node_lat = node_ids[order], node_lon[order], node_lat[order]

    return {
        "refs": np.array(ways.refs, dtype=np.int64),
        "way_off": np.array(ways.way_off, dtype=np.int64),
        "way_id": np.array(ways.way_id, dtype=np.int64),
        "way_oneway": np.array(ways.way_oneway, dtype=np.int8),
        "way_name": np.array(ways.way_name, dtype=np.int32),
        "names": names,
        "node_names": node_names,
        "named_ids": named_ids,
        "named_idx": named_idx,
        "node_ids": node_ids,
        "node_lon": node_lon,
        "node_lat": node_lat,
    }


def compute_edge_lengths(lon1, lat1, lon2, lat2):
    """Длины рёбер на эллипсоиде WGS84 (как geod.line_length в старых скриптах)."""
    import pyproj

    geod = pyproj.Geod(ellps="WGS84")
    out = np.empty(len(lon1), dtype=np.float64)
    chunk = 1_000_000

    for i in range(0, len(lon1), chunk):
        _, _, dist = geod.inv(
            lon1[i:i + chunk], lat1[i:i + chunk],
            lon2[i:i + chunk], lat2[i:i + chunk],
        )
        out[i:i + chunk] = np.abs(dist)

    return out


# ============================================================
# ПОСТРОЕНИЕ КОМПАКТНОГО ГРАФА
# ============================================================
#
# Участок (segment) - дорога между двумя перекрёстками.
# "Дуга" (arc) - участок, пройденный в одном направлении:
#   arc = номер_участка * 2       -> от start к end
#   arc = номер_участка * 2 + 1   -> от end к start
# Обратная дуга: arc ^ 1.

def compress_graph(u, v, e_len, e_oneway, e_way, e_name, n_nodes):
    """Склеивает рёбра в участки между узлами, где число дорог != 2."""

    n_edges = len(u)
    if n_edges == 0:
        raise RuntimeError("В карте не найдено ни одной подходящей дороги")

    deg = np.bincount(u, minlength=n_nodes) + np.bincount(v, minlength=n_nodes)

    # CSR-список рёбер у каждого узла
    order = np.argsort(np.concatenate([u, v]), kind="stable")
    adj = np.ascontiguousarray((order % n_edges).astype(np.int32))
    del order
    indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(deg, out=indptr[1:])

    u_m = memoryview(np.ascontiguousarray(u))
    v_m = memoryview(np.ascontiguousarray(v))
    ow_m = memoryview(np.ascontiguousarray(e_oneway))
    len_m = memoryview(np.ascontiguousarray(e_len))
    way_m = memoryview(np.ascontiguousarray(e_way))
    name_m = memoryview(np.ascontiguousarray(e_name))
    deg_m = memoryview(np.ascontiguousarray(deg))
    ptr_m = memoryview(indptr)
    adj_m = memoryview(adj)

    visited = bytearray(n_edges)

    seg_start = array("i")
    seg_end = array("i")
    seg_len = array("d")
    seg_flags = array("B")
    geom_off = array("q", [0])
    geom_nodes = array("i")
    way_off = array("q", [0])
    way_flat = array("q")
    name_off = array("q", [0])
    name_flat = array("i")

    def trace(start, edge_id):
        cur = start
        geom_nodes.append(cur)
        length = 0.0
        fwd = True
        bwd = True
        ways = set()
        names = set()

        while True:
            visited[edge_id] = 1

            a = u_m[edge_id]
            one_way = ow_m[edge_id]
            if a == cur:
                nxt = v_m[edge_id]
                direction = one_way
            else:
                nxt = a
                direction = -one_way

            # direction относительно обхода: 1 - только вперёд, -1 - только назад;
            # one_way == 2 - для автомобиля закрыто в обе стороны
            if one_way == 2:
                fwd = False
                bwd = False
            elif direction == 1:
                bwd = False
            elif direction == -1:
                fwd = False

            length += len_m[edge_id]
            ways.add(way_m[edge_id])
            name = name_m[edge_id]
            if name:
                names.add(name)

            geom_nodes.append(nxt)
            cur = nxt

            if deg_m[cur] != 2:
                break

            p = ptr_m[cur]
            e1 = adj_m[p]
            e2 = adj_m[p + 1]
            if not visited[e1]:
                edge_id = e1
            elif not visited[e2]:
                edge_id = e2
            else:
                break

        seg_start.append(start)
        seg_end.append(cur)
        seg_len.append(length)
        seg_flags.append((1 if fwd else 0) | (2 if bwd else 0))
        geom_off.append(len(geom_nodes))
        way_flat.extend(sorted(ways))
        way_off.append(len(way_flat))
        name_flat.extend(sorted(names))
        name_off.append(len(name_flat))

    # 1) участки, начинающиеся в узлах с числом дорог != 2
    for node in np.flatnonzero(deg != 2).tolist():
        for k in range(ptr_m[node], ptr_m[node + 1]):
            edge_id = adj_m[k]
            if not visited[edge_id]:
                trace(node, edge_id)

    # 2) замкнутые дороги, где у всех узлов ровно две дороги
    rest = np.flatnonzero(np.frombuffer(visited, dtype=np.uint8) == 0).tolist()
    for edge_id in rest:
        if not visited[edge_id]:
            trace(u_m[edge_id], edge_id)

    n_seg = len(seg_start)
    start = np.array(seg_start, dtype=np.int32)
    end = np.array(seg_end, dtype=np.int32)
    flags = np.array(seg_flags, dtype=np.uint8)

    # доступные дуги и список дуг, выходящих из каждого узла
    arcs = np.arange(2 * n_seg, dtype=np.int32)
    ok = np.empty(2 * n_seg, dtype=bool)
    ok[0::2] = (flags & 1) != 0
    ok[1::2] = (flags & 2) != 0
    tail = np.empty(2 * n_seg, dtype=np.int32)
    tail[0::2] = start
    tail[1::2] = end
    arcs, tail = arcs[ok], tail[ok]

    order = np.argsort(tail, kind="stable")
    out_arcs = arcs[order]
    out_indptr = np.zeros(n_nodes + 1, dtype=np.int32)
    np.cumsum(np.bincount(tail, minlength=n_nodes), out=out_indptr[1:])

    return {
        "seg_start": start,
        "seg_end": end,
        "seg_len": np.array(seg_len, dtype=np.float64),
        "seg_flags": flags,
        "deg": np.minimum(deg, 255).astype(np.uint8),
        "out_indptr": out_indptr,
        "out_arcs": out_arcs,
        "geom_off": np.array(geom_off, dtype=np.int64),
        "geom_nodes": np.array(geom_nodes, dtype=np.int32),
        "way_off": np.array(way_off, dtype=np.int64),
        "way_flat": np.array(way_flat, dtype=np.int64),
        "name_off": np.array(name_off, dtype=np.int64),
        "name_flat": np.array(name_flat, dtype=np.int32),
    }


def lookup_nodes(node_ids, refs):
    """Индексы узлов в таблице координат и маска найденных."""
    if len(node_ids) == 0:
        return np.zeros(len(refs), dtype=np.int64), np.zeros(len(refs), dtype=bool)
    idx = np.searchsorted(node_ids, refs)
    idx = np.minimum(idx, len(node_ids) - 1)
    return idx, node_ids[idx] == refs


def build_graph_arrays(osm):
    """Из плоских массивов карты - готовый компактный граф."""

    refs = osm["refs"]
    way_off = osm["way_off"]
    n_ways = len(osm["way_id"])

    way_of = np.repeat(np.arange(n_ways, dtype=np.int32), np.diff(way_off))
    same_way = way_of[:-1] == way_of[1:]

    u_ref = refs[:-1][same_way]
    v_ref = refs[1:][same_way]
    e_way = way_of[:-1][same_way]
    del way_of, same_way

    keep = u_ref != v_ref
    u_ref, v_ref, e_way = u_ref[keep], v_ref[keep], e_way[keep]

    node_ids = osm["node_ids"]
    iu, ok_u = lookup_nodes(node_ids, u_ref)
    iv, ok_v = lookup_nodes(node_ids, v_ref)
    keep = ok_u & ok_v  # рёбра без координат пропускаем, как раньше
    iu, iv, e_way = iu[keep], iv[keep], e_way[keep]
    del u_ref, v_ref, ok_u, ok_v, keep

    n_edges = len(iu)
    print("  Рёбер графа:", n_edges)

    node_lon, node_lat = osm["node_lon"], osm["node_lat"]
    print("  Считаем длины рёбер...")
    e_len = compute_edge_lengths(
        node_lon[iu], node_lat[iu], node_lon[iv], node_lat[iv],
    )

    # плотная нумерация узлов, реально встречающихся в рёбрах
    uniq, inverse = np.unique(np.concatenate([iu, iv]), return_inverse=True)
    inverse = inverse.reshape(-1)
    u = inverse[:n_edges].astype(np.int32)
    v = inverse[n_edges:].astype(np.int32)
    del inverse, iu, iv
    n_nodes = len(uniq)
    print("  Узлов графа:", n_nodes)

    node_osm = node_ids[uniq]  # отсортирован, т.к. uniq возрастает

    node_name = np.zeros(n_nodes, dtype=np.int32)
    if len(osm["named_ids"]):
        pos = np.minimum(np.searchsorted(node_osm, osm["named_ids"]), n_nodes - 1)
        found = node_osm[pos] == osm["named_ids"]
        node_name[pos[found]] = osm["named_idx"][found]
    print("  Узлов графа с названием:", int((node_name > 0).sum()))

    graph = {
        "node_osm": node_osm,
        "node_name": node_name,
        "node_lon": np.rint(node_lon[uniq] * 1e7).astype(np.int32),
        "node_lat": np.rint(node_lat[uniq] * 1e7).astype(np.int32),
    }

    print("  Склеиваем рёбра в участки...")
    graph.update(compress_graph(
        u, v, e_len,
        osm["way_oneway"][e_way],
        osm["way_id"][e_way],
        osm["way_name"][e_way],
        n_nodes,
    ))

    return graph


# ============================================================
# КЕШ
# ============================================================

# Эти массивы нужны для поиска и грузятся в память целиком (малы).
EAGER_ARRAYS = ["seg_start", "seg_end", "seg_len", "seg_flags",
                "deg", "out_indptr", "out_arcs"]
# Эти нужны только для вывода результатов: читаются с диска по мере надобности.
LAZY_ARRAYS = ["geom_off", "geom_nodes", "way_off", "way_flat",
               "name_off", "name_flat", "node_osm", "node_name", "node_lon", "node_lat"]


def meta_path():
    return os.path.join(CACHE_DIR, "meta.json")


def settings_stamp():
    return {
        "oneway": RESPECT_ONEWAY,
        "side": COUNT_SIDE_ROADS,
        "paths": COUNT_PATHS_AT_JUNCTIONS,
    }


def current_stamp():
    return {
        "version": CACHE_VERSION,
        "size": os.path.getsize(INPUT_FILE),
        "mtime": int(os.path.getmtime(INPUT_FILE)),
        **settings_stamp(),
    }


def read_meta():
    try:
        with open(meta_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_cache(graph, names, node_names, stamp):
    os.makedirs(CACHE_DIR, exist_ok=True)

    if os.path.exists(meta_path()):
        os.remove(meta_path())  # пока кеш неполный, meta нет

    for key in EAGER_ARRAYS + LAZY_ARRAYS:
        np.save(os.path.join(CACHE_DIR, key + ".npy"), graph[key])

    with open(os.path.join(CACHE_DIR, "names.json"), "w", encoding="utf-8") as f:
        json.dump(names, f, ensure_ascii=False)

    with open(os.path.join(CACHE_DIR, "node_names.json"), "w", encoding="utf-8") as f:
        json.dump(node_names, f, ensure_ascii=False)

    with open(meta_path(), "w", encoding="utf-8") as f:
        json.dump(stamp, f)


def load_cache():
    g = {}

    for key in EAGER_ARRAYS:
        g[key] = np.load(os.path.join(CACHE_DIR, key + ".npy"))

    for key in LAZY_ARRAYS:
        g[key] = np.load(os.path.join(CACHE_DIR, key + ".npy"), mmap_mode="r")

    with open(os.path.join(CACHE_DIR, "names.json"), encoding="utf-8") as f:
        g["names"] = json.load(f)

    with open(os.path.join(CACHE_DIR, "node_names.json"), encoding="utf-8") as f:
        g["node_names"] = json.load(f)

    return g


def load_graph():
    meta = read_meta()
    have_input = os.path.exists(INPUT_FILE)

    if meta and meta.get("version") == CACHE_VERSION:
        if not have_input:
            if any(meta.get(k) != v for k, v in settings_stamp().items()):
                raise RuntimeError(
                    "Кеш собран с другими настройками (RESPECT_ONEWAY, "
                    "COUNT_SIDE_ROADS, COUNT_PATHS_AT_JUNCTIONS), а файла карты нет."
                )
            print("Файла карты рядом нет, используем готовый кеш:", CACHE_DIR)
            return load_cache()

        if meta == current_stamp():
            print("Граф загружен из кеша:", CACHE_DIR)
            return load_cache()

        print("Кеш устарел (изменилась карта или настройки), пересобираем.")

    if not have_input:
        raise FileNotFoundError(f"Не найден исходный файл: {INPUT_FILE}")

    started = time.time()
    osm = read_osm()
    names, node_names = osm["names"], osm["node_names"]
    graph = build_graph_arrays(osm)
    del osm

    save_cache(graph, names, node_names, current_stamp())
    print(f"Граф собран за {time.time() - started:.0f} с и сохранён в {CACHE_DIR}")

    return load_cache()


# ============================================================
# ДУГИ
# ============================================================

def arc_head(g, arcs):
    """Конечный узел дуги (работает с числом и с массивом)."""
    seg = arcs >> 1
    return np.where(arcs & 1, g["seg_start"][seg], g["seg_end"][seg])


def arc_tail(g, arcs):
    """Начальный узел дуги."""
    seg = arcs >> 1
    return np.where(arcs & 1, g["seg_end"][seg], g["seg_start"][seg])


def arc_length(g, arcs):
    return g["seg_len"][arcs >> 1]


# ============================================================
# ШАГИ ПОИСКА
# ============================================================
#
# Варианты хранятся матрицей int32: строка - вариант, столбцы - дуги по порядку.

def validate_route(route):
    steps = list(route)

    if not steps or steps[0][0] != "road":
        raise ValueError("Маршрут должен начинаться с дороги: road(...)")

    for step in steps:
        if step[0] == "road" and step[1] is not None and step[1] <= 0:
            raise ValueError("Длина дороги должна быть положительной")

    for prev, cur in zip(steps, steps[1:]):
        if prev[0] == cur[0]:
            raise ValueError("Дороги и повороты должны чередоваться")

    # Если маршрут заканчивается поворотом - после него дорога любой длины.
    if steps[-1][0] == "turn":
        steps.append(("road", None))

    return steps


def check_limit(count):
    if count > MAX_CANDIDATES:
        raise MemoryError(
            f"Слишком много вариантов ({count} > {MAX_CANDIDATES}). "
            "Увеличь длину первой дороги или уточни повороты."
        )


def step_first_road(g, length):
    low = length * (1 - TOLERANCE)  # максимума у первой дороги нет
    arcs = g["out_arcs"]
    selected = arcs[arc_length(g, arcs) >= low]
    check_limit(len(selected))
    return selected.reshape(-1, 1)


def step_road(g, cand, length):
    if length is None:
        return cand

    low = length * (1 - TOLERANCE)
    high = length * (1 + TOLERANCE)
    lengths = arc_length(g, cand[:, -1])

    return cand[(lengths >= low) & (lengths <= high)]


def step_turn(g, cand, roads):
    """Оставляем варианты, у которых на конце перекрёсток с нужным числом дорог,
    и ветвим каждый вариант по всем дорогам, ведущим дальше."""

    head = arc_head(g, cand[:, -1])
    keep = np.flatnonzero(g["deg"][head] == roads)
    cand, head = cand[keep], head[keep]

    indptr = g["out_indptr"]
    first = indptr[head].astype(np.int64)
    counts = indptr[head + 1].astype(np.int64) - first
    total = int(counts.sum())
    check_limit(total)

    rows = np.repeat(np.arange(len(cand)), counts)
    group_start = np.repeat(np.cumsum(counts) - counts, counts)
    position = np.repeat(first, counts) + (np.arange(total) - group_start)
    next_arc = g["out_arcs"][position]

    # разворот назад по той же дороге не считаем
    not_uturn = next_arc != (cand[rows, -1] ^ 1)

    return np.hstack([cand[rows][not_uturn], next_arc[not_uturn, None]])


# ============================================================
# СОХРАНЕНИЕ
# ============================================================

STEP_FIELDS = [
    "id", "start_node", "end_node",
    "start_lat", "start_lon", "end_lat", "end_lon",
    "total_length_m", "leg_lengths_m", "junction_degrees",
    "arcs",     # дуги графа через пробел: по ним GUI продолжает поиск из этого CSV
    "pending",  # 1 - длина последней дороги ещё не проверена (после шага "перекрёсток")
]
FINAL_FIELDS = (STEP_FIELDS[:1] + ["roads_count"] + STEP_FIELDS[1:]
                + ["way_ids", "names", "node_names", "end_name"])


def save_csv(g, cand, path, full=False, pending=False):
    n, k = cand.shape
    fields = FINAL_FIELDS if full else STEP_FIELDS

    def num(value):
        return str(value).replace(".", CSV_DECIMAL) if CSV_DECIMAL != "." else value

    with open(path, "w", newline="", encoding=CSV_ENCODING) as f:
        writer = csv.writer(f, delimiter=CSV_DELIMITER)
        writer.writerow(fields)

        if n == 0:
            return

        legs = np.round(arc_length(g, cand), 1)
        totals = legs.sum(axis=1).round(1).tolist()
        legs = legs.tolist()

        tail = arc_tail(g, cand[:, 0])
        head = arc_head(g, cand[:, -1])
        start_osm = g["node_osm"][tail].tolist()
        end_osm = g["node_osm"][head].tolist()
        start_lat = (g["node_lat"][tail] / 1e7).round(6).tolist()
        start_lon = (g["node_lon"][tail] / 1e7).round(6).tolist()
        end_lat = (g["node_lat"][head] / 1e7).round(6).tolist()
        end_lon = (g["node_lon"][head] / 1e7).round(6).tolist()

        if k > 1:
            degrees = g["deg"][arc_head(g, cand[:, :-1])].tolist()
        else:
            degrees = [[] for _ in range(n)]

        if full:
            # узлы вдоль маршрута: старт, все перекрёстки, финиш
            chain = np.column_stack([tail, arc_head(g, cand)])
            chain_names = [
                [g["node_names"][j] for j in row]
                for row in g["node_name"][chain].tolist()
            ]

        arcs_text = [" ".join(map(str, r)) for r in cand.tolist()]

        for i in range(n):
            row = [
                i + 1, start_osm[i], end_osm[i],
                num(start_lat[i]), num(start_lon[i]), num(end_lat[i]), num(end_lon[i]),
                num(totals[i]), json.dumps(legs[i]), json.dumps(degrees[i]),
                arcs_text[i], int(pending),
            ]

            if full:
                segs = (cand[i] >> 1).tolist()
                way_ids = [
                    g["way_flat"][g["way_off"][s]:g["way_off"][s + 1]].tolist()
                    for s in segs
                ]
                names = [
                    [g["names"][j] for j in
                     g["name_flat"][g["name_off"][s]:g["name_off"][s + 1]].tolist()]
                    for s in segs
                ]
                row.insert(1, k)
                row += [json.dumps(way_ids),
                        json.dumps(names, ensure_ascii=False),
                        json.dumps(chain_names[i], ensure_ascii=False),
                        chain_names[i][-1]]

            writer.writerow(row)


def arc_coordinates(g, arc):
    seg = arc >> 1
    nodes = g["geom_nodes"][g["geom_off"][seg]:g["geom_off"][seg + 1]]
    if arc & 1:
        nodes = nodes[::-1]
    lon = (g["node_lon"][nodes] / 1e7).tolist()
    lat = (g["node_lat"][nodes] / 1e7).tolist()
    return list(zip(lon, lat))


def arc_road_names(g, arc):
    seg = int(arc) >> 1
    ids = g["name_flat"][g["name_off"][seg]:g["name_off"][seg + 1]].tolist()
    return [g["names"][j] for j in ids]


def save_geojson(g, cand, path):
    features = []

    for i, row in enumerate(cand[:GEOJSON_LIMIT].tolist(), 1):
        line = []
        for arc in row:
            points = arc_coordinates(g, arc)
            line.extend(points if not line else points[1:])

        arcs = np.array(row)
        heads = arc_head(g, arcs)
        end = int(heads[-1])
        legs = [round(float(x), 1) for x in arc_length(g, arcs)]

        features.append({
            "type": "Feature",
            "properties": {
                "id": i,
                "total_length_m": round(sum(legs), 1),
                "leg_lengths_m": legs,
                "road_names": [arc_road_names(g, arc) for arc in row],
                "junction_degrees": g["deg"][heads[:-1]].tolist(),
                "end_node": int(g["node_osm"][end]),
                "end_name": g["node_names"][int(g["node_name"][end])],
            },
            "geometry": {
                "type": "LineString",
                "coordinates": [list(p) for p in line],
            },
        })

    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features},
                  f, ensure_ascii=False)

    return len(features)


# ============================================================
# ПОШАГОВАЯ РАБОТА ЧЕРЕЗ CSV (используется GUI: route_gui.py)
# ============================================================
#
# Состояние поиска целиком лежит в CSV: столбец arcs - цепочка дуг варианта,
# pending=1 - последняя дорога варианта ещё "в пути" (длина не подтверждена).

def initial_candidates(g):
    """Старт с нуля: любая дуга графа может оказаться первой дорогой."""
    return g["out_arcs"].reshape(-1, 1)


def filter_road(g, cand, length, tol=None, use_max=True):
    """Оставляет варианты, у которых последняя дорога подходит по длине.
    Минимум - всегда; максимум - только при use_max."""
    tol = TOLERANCE if tol is None else tol
    lengths = arc_length(g, cand[:, -1])
    mask = lengths >= length * (1 - tol)
    if use_max:
        mask &= lengths <= length * (1 + tol)
    return cand[mask]


def preview_candidates(g, cand, pending, length, tol=None):
    """Дорога, по которой едем сейчас: все варианты не короче length*(1-tol),
    максимума нет (пока не доехали до перекрёстка)."""
    if cand is None:
        cand, pending = initial_candidates(g), True
    if not pending:
        return cand
    return filter_road(g, cand, length, tol, use_max=False)


def advance(g, cand, pending, length, roads, tol=None, first_mid=True):
    """Шаг "доехали до перекрёстка": подтверждаем длину дороги (отсекаем длиннее
    length*(1+tol)), оставляем перекрёстки на `roads` дорог и ветвим по дорогам дальше.

    cand=None - начало с нуля. first_mid - первую дорогу начали посреди неё,
    поэтому максимума у неё нет. Возвращает (новые варианты, вариантов после дороги)."""
    first = cand is None
    if first:
        cand, pending = initial_candidates(g), True

    if pending:
        cand = filter_road(g, cand, length, tol, use_max=not (first and first_mid))

    return step_turn(g, cand, roads), len(cand)


def read_candidates_csv(path):
    """Читает CSV с вариантами. Возвращает (матрица дуг int32, pending)."""
    last_error = None
    for encoding in ("utf-8-sig", "cp1251"):  # Excel мог пересохранить в cp1251
        try:
            return _read_candidates(path, encoding)
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError(f"Не удалось прочитать кодировку файла: {last_error}")


def _read_candidates(path, encoding):
    with open(path, encoding=encoding, newline="") as f:
        head = f.readline()
        f.seek(0)
        delimiter = ";" if head.count(";") >= head.count(",") else ","
        reader = csv.reader(f, delimiter=delimiter)

        header = [h.strip().lower() for h in next(reader, [])]
        if "arcs" not in header:
            raise ValueError(
                "В CSV нет столбца arcs. Нужен файл, созданный этой версией "
                "find_route.py или GUI (старые CSV без этого столбца не подходят)."
            )

        arcs_col = header.index("arcs")
        pending_col = header.index("pending") if "pending" in header else None

        rows = []
        pending = True
        for row in reader:
            if len(row) <= arcs_col or not row[arcs_col].strip():
                continue
            rows.append([int(x) for x in row[arcs_col].split()])
            if pending_col is not None and len(row) > pending_col and len(rows) == 1:
                pending = row[pending_col].strip().lower() in ("1", "true", "да")

    if not rows:
        return np.zeros((0, 1), dtype=np.int32), pending

    if len({len(r) for r in rows}) != 1:
        raise ValueError("В столбце arcs у строк разное число дуг: файл повреждён.")

    return np.array(rows, dtype=np.int32), pending


def validate_candidates(g, cand):
    """None, если матрица дуг подходит к текущему графу, иначе текст ошибки."""
    if cand.size == 0:
        return None

    if cand.min() < 0 or cand.max() >= 2 * len(g["seg_len"]):
        return "номера дуг не подходят к этому графу"

    if cand.shape[1] > 1:
        joined = arc_head(g, cand[:, :-1]) == arc_tail(g, cand[:, 1:])
        if not joined.all():
            return (f"{int((~joined).sum())} строк не стыкуются по перекрёсткам "
                    "(CSV построен по другому графу или повреждён)")

    return None


# ============================================================
# MAIN
# ============================================================

def describe_step(step):
    if step[0] == "road":
        return "дорога " + ("любой длины" if step[1] is None else f"{step[1]} м")
    return f"перекрёсток на {step[1]} дороги"


def node_text(g, node):
    name = g["node_names"][int(g["node_name"][node])]
    coords = f'{g["node_lat"][node] / 1e7:.5f}, {g["node_lon"][node] / 1e7:.5f}'
    return f"«{name}» ({coords})" if name else f"({coords})"


def leg_text(g, arc):
    seg = int(arc) >> 1
    ids = g["name_flat"][g["name_off"][seg]:g["name_off"][seg + 1]].tolist()
    names = ", ".join(f"«{g['names'][i]}»" for i in ids) or "без названия"
    return f"{names}, {g['seg_len'][seg]:.0f} м"


def print_variants(g, cand, limit):
    """Подробно печатает найденные варианты: названия дорог и узлов."""

    named_nodes = int((g["node_name"] > 0).sum())
    if named_nodes == 0:
        print("(В карте у узлов нет названий - возможно, теги узлов удалены "
              "при очистке. Названия дорог показаны.)\n")

    for i in range(min(limit, len(cand))):
        arcs = cand[i]
        total = float(arc_length(g, arcs).sum())
        start = int(arc_tail(g, arcs[:1])[0])
        heads = arc_head(g, arcs).tolist()

        print(f"Вариант {i + 1} из {len(cand)}, всего {total:.0f} м")
        print(f"  Старт: {node_text(g, start)}")

        for leg, (arc, head) in enumerate(zip(arcs.tolist(), heads), 1):
            print(f"  Дорога {leg}: {leg_text(g, arc)}")
            if leg < len(arcs):
                print(f"  Перекрёсток на {int(g['deg'][head])}: {node_text(g, head)}")
            else:
                print(f"  Финиш: {node_text(g, head)}")
        print()

    if len(cand) > limit:
        print(f"... и ещё {len(cand) - limit} (все - в CSV). "
              f"Сколько печатать - настройка PRINT_LIMIT.")


def finalize(cand, ends_with_turn):
    """Если маршрут кончается поворотом, финиш - сам перекрёсток.
    Убираем добавленную для проверки дорогу и склеиваем одинаковые маршруты."""
    if ends_with_turn:
        cand = np.unique(cand[:, :-1], axis=0)
    return cand


def print_end_points(g, cand, limit):
    """Где мы в итоге оказались: финальные точки с названиями."""
    heads = arc_head(g, cand[:, -1])
    nodes, counts = np.unique(heads, return_counts=True)
    has_name = g["node_name"][nodes] > 0

    # сначала точки с названием, внутри - по числу маршрутов
    order = np.lexsort((-counts, -has_name.astype(np.int8)))
    nodes, counts, has_name = nodes[order], counts[order], has_name[order]

    print(f"Финальных точек: {len(nodes)}, из них с названием: {int(has_name.sum())}")
    print()

    for i in range(min(limit, len(nodes))):
        node = int(nodes[i])
        name = g["node_names"][int(g["node_name"][node])]
        coords = f'{g["node_lat"][node] / 1e7:.5f}, {g["node_lon"][node] / 1e7:.5f}'
        print(f"  {i + 1}. {'«' + name + '»' if name else 'без названия'} "
              f"({coords}) - маршрутов: {int(counts[i])}")

    if len(nodes) > limit:
        print(f"  ... и ещё {len(nodes) - limit} точек (все - в CSV). "
              f"Сколько печатать - настройка PRINT_LIMIT.")

    if not has_name.any():
        print("\n(У финальных узлов нет названий: в карте они есть не у всех узлов. "
              "Координаты можно посмотреть на карте.)")


def peak_memory_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:
        return None


def run(g, route):
    """Выполняет маршрут, возвращает матрицу вариантов (None, если вариантов нет)."""
    steps = validate_route(route)
    cand = None

    for number, step in enumerate(steps, 1):
        if step[0] == "road":
            if cand is None:
                cand = step_first_road(g, step[1])
            else:
                cand = step_road(g, cand, step[1])
        else:
            cand = step_turn(g, cand, step[1])

        print(f"Шаг {number} ({describe_step(step)}): вариантов {len(cand)}")

        if SAVE_STEP_FILES:
            save_csv(g, cand, f"{OUTPUT_PREFIX}_step_{number:02d}_{step[0]}.csv",
                     pending=(step[0] == "turn"))

        if len(cand) == 0:
            return None

    return cand


def main():
    steps = validate_route(ROUTE)

    print("=" * 60)
    print("МАРШРУТ")
    print("=" * 60)
    for number, step in enumerate(steps, 1):
        print(f"{number}. {describe_step(step)}")

    print()
    print("=" * 60)
    print("ГРАФ")
    print("=" * 60)
    g = load_graph()
    print("Участков:", len(g["seg_len"]))

    print()
    print("=" * 60)
    print("ПОИСК")
    print("=" * 60)

    cand = run(g, ROUTE)

    if cand is None:
        print("\nВарианты закончились. Попробуй ослабить условия.")
    else:
        print()
        print("=" * 60)
        print("РЕЗУЛЬТАТ")
        print("=" * 60)

        final_csv = f"{OUTPUT_PREFIX}_final.csv"
        final_geojson = f"{OUTPUT_PREFIX}_final.geojson"

        cand = finalize(cand, ROUTE[-1][0] == "turn")

        save_csv(g, cand, final_csv, full=True)
        written = save_geojson(g, cand, final_geojson)

        print("Найдено маршрутов:", len(cand))
        print("CSV:", final_csv)
        print("GeoJSON:", final_geojson, f"({written} маршрутов)")
        print()
        print_end_points(g, cand, PRINT_LIMIT)
        if PRINT_DETAILS:
            print()
            print_variants(g, cand, PRINT_LIMIT)

    memory = peak_memory_mb()
    if memory:
        print(f"\nПик памяти процесса: {memory:.0f} МБ")


if __name__ == "__main__":
    main()
