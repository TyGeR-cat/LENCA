import osmium

ORIGINAL = "northwestern-fed-district-261031.osm.pbf"
STEP1 = "northwestern-fed-district-261031_roadnet.osm.pbf"
STEP2 = "northwestern-fed-district-261031_step2.osm.pbf"

class HighwayScanner(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.objects = {}

    def save(self, obj, obj_type):
        if "highway" in obj.tags:
            self.objects[(obj_type, obj.id)] = dict(obj.tags)

    def node(self, obj):
        self.save(obj, "node")

    def way(self, obj):
        self.save(obj, "way")

    def relation(self, obj):
        self.save(obj, "relation")


def scan(path):
    handler = HighwayScanner()
    handler.apply_file(path)
    return handler.objects


print("Scanning original...")
original = scan(ORIGINAL)

print("Scanning step1...")
step1 = scan(STEP1)

#print("Scanning step2...")
#step2 = scan(STEP2)

missing_step1 = original.keys() - step1.keys()
#missing_step2 = step1.keys() - step2.keys()

print("\n========== LOST AT STEP 1 ==========")

for obj in sorted(missing_step1):
    print(obj, original[obj])

#print("\n========== LOST AT STEP 2 ==========")

#for obj in sorted(missing_step2):
#    print(obj, original[obj])

print("\n========== SUMMARY ==========")
print("Lost at step1:", len(missing_step1))
#print("Lost at step2:", len(missing_step2))