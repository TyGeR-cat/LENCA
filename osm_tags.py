
import osmium
from collections import Counter
import csv
import time
import os

INPUT = "/mnt/f/vf3/own/work/osmium-tool/build/northwestern-fed-district-261031_step2.osm.pbf"

# Как часто показывать прогресс
REPORT_EVERY = 100000

stats = {
    "node": Counter(),
    "way": Counter(),
    "relation": Counter()
}

object_counts = Counter()
unique_keys = {
    "node": set(),
    "way": set(),
    "relation": set()
}

start_time = time.time()
last_report = start_time


def report_progress():
    global last_report

    now = time.time()
    elapsed = now - start_time

    print(
        f"\n[PROGRESS] "
        f"Nodes: {object_counts['node']:,} | "
        f"Ways: {object_counts['way']:,} | "
        f"Relations: {object_counts['relation']:,} | "
        f"Time: {elapsed:.1f}s",
        flush=True
    )

    last_report = now


class TagAnalyzer(osmium.SimpleHandler):

    def process_tags(self, obj, obj_type):
        for tag in obj.tags:
            key_value = (tag.k, tag.v)

            if key_value not in unique_keys[obj_type]:
                unique_keys[obj_type].add(key_value)

                print(
                    f"[NEW TAG] {obj_type.upper()}: "
                    f"{tag.k}={tag.v}",
                    flush=True
                )

            stats[obj_type][key_value] += 1

    def node(self, obj):
        object_counts["node"] += 1
        self.process_tags(obj, "node")

        if object_counts["node"] % REPORT_EVERY == 0:
            report_progress()

    def way(self, obj):
        object_counts["way"] += 1
        self.process_tags(obj, "way")

        if object_counts["way"] % REPORT_EVERY == 0:
            report_progress()

    def relation(self, obj):
        object_counts["relation"] += 1
        self.process_tags(obj, "relation")

        if object_counts["relation"] % REPORT_EVERY == 0:
            report_progress()


print("=" * 60)
print("OSM TAG ANALYZER")
print("=" * 60)
print(f"Input: {INPUT}")
print(f"File size: {os.path.getsize(INPUT) / (1024**3):.2f} GB")
print("Starting analysis...\n", flush=True)

handler = TagAnalyzer()
handler.apply_file(INPUT)

print("\n" + "=" * 60)
print("ANALYSIS COMPLETED")
print("=" * 60)

for obj_type, counter in stats.items():

    filename = f"{obj_type}_tags.csv"

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value", "count"])

        for (key, value), count in sorted(counter.items()):
            writer.writerow([key, value, count])

    print(f"\n{obj_type.upper()}")
    print(f"Objects processed: {object_counts[obj_type]:,}")
    print(f"Unique key-value combinations: {len(counter):,}")
    print(f"CSV saved: {filename}")

    print("\nTop 20 tags:")

    for (key, value), count in counter.most_common(20):
        print(f"  {key}={value}: {count:,}")

elapsed = time.time() - start_time

print("\n" + "=" * 60)
print(f"Total processing time: {elapsed:.2f} seconds")
print("=" * 60)
