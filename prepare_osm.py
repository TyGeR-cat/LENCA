"""Prepare the regional OSM road extract and build LENCA's existing graph cache."""
from pathlib import Path
from urllib.request import urlopen
import json
import shutil

import osmium

import find_route_3 as fr

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "northwestern-fed-district.osm.pbf"
ROADNET = ROOT / "data" / "northwestern-roadnet.osm.pbf"
CACHE = ROOT / "graph_cache_northwestern"
URL = "https://download.geofabrik.de/russia/northwestern-fed-district-latest.osm.pbf"


def extract_roads(source, output):
    tracker = osmium.IdTracker()

    class Roads(osmium.SimpleHandler):
        def way(self, way):
            if len(way.nodes) >= 2 and (fr.is_car_road(way) or fr.is_side_road(way)):
                tracker.add_way(way.id)
                tracker.add_references(way)

    print("Отбираем дороги и их узлы…", flush=True)
    Roads().apply_file(source)
    partial = output.with_suffix(".partial.pbf")
    with osmium.SimpleWriter(partial, overwrite=True) as writer:
        objects = osmium.FileProcessor(source, osmium.osm.NODE | osmium.osm.WAY)
        for obj in objects.with_filter(tracker.id_filter()):
            writer.add(obj)
    partial.replace(output)


def main():
    SOURCE.parent.mkdir(exist_ok=True)
    if not SOURCE.is_file():
        print("Скачиваем карту СЗФО из Geofabrik…", flush=True)
        partial = SOURCE.with_suffix(".download")
        with urlopen(URL, timeout=60) as response, partial.open("wb") as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        partial.replace(SOURCE)
    filter_stamp = {"source_mtime_ns": SOURCE.stat().st_mtime_ns,
                    "source_size": SOURCE.stat().st_size, **fr.settings_stamp()}
    stamp_file = ROADNET.with_suffix(".json")
    try:
        current = json.loads(stamp_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        current = None
    if not ROADNET.is_file() or current != filter_stamp:
        extract_roads(SOURCE, ROADNET)
        stamp_file.write_text(json.dumps(filter_stamp), encoding="utf-8")

    fr.INPUT_FILE = str(ROADNET)
    fr.CACHE_DIR = str(CACHE)
    graph = fr.load_graph()
    print(f"Карта готова. Дорожных участков: {len(graph['seg_len']):,}", flush=True)


if __name__ == "__main__":
    main()
