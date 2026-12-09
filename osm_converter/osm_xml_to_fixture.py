import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
dst.parent.mkdir(parents=True, exist_ok=True)

counts = {"node": 0, "way": 0, "relation": 0,
          "highway_ways": 0, "building_ways": 0}

with src.open("rb") as source, dst.open("w", encoding="utf-8") as output:
    output.write('{"elements":[')
    first = True
    iterator = ET.iterparse(source, events=("start", "end"))
    _, root = next(iterator)

    for event, el in iterator:
        if event != "end":
            continue

        if el.tag == "node":
            item = {
                "type": "node",
                "id": int(el.attrib["id"]),
                "lat": float(el.attrib["lat"]),
                "lon": float(el.attrib["lon"]),
            }
        elif el.tag == "way":
            item = {
                "type": "way",
                "id": int(el.attrib["id"]),
                "nodes": [int(nd.attrib["ref"]) for nd in el.findall("nd")],
            }
        elif el.tag == "relation":
            item = {
                "type": "relation",
                "id": int(el.attrib["id"]),
                "members": [
                    {
                        "type": m.attrib["type"],
                        "ref": int(m.attrib["ref"]),
                        "role": m.attrib.get("role", ""),
                    }
                    for m in el.findall("member")
                ],
            }
        else:
            continue

        tags = {
            tag.attrib["k"]: tag.attrib["v"]
            for tag in el.findall("tag")
        }
        item["tags"] = tags

        counts[item["type"]] += 1
        if item["type"] == "way":
            counts["highway_ways"] += "highway" in tags
            counts["building_ways"] += "building" in tags

        if not first:
            output.write(",")
        json.dump(item, output, ensure_ascii=True, separators=(",", ":"))
        first = False

        # Не держим разобранные XML-элементы в памяти.
        root.clear()

    output.write("]}")

print(f"Готово: {dst}")
print(counts)