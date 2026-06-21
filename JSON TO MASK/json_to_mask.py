import os
import json
import numpy as np
from PIL import Image, ImageDraw

# === Konfigurasi path ===
JSON_DIR = r"C:\Users\Fajar\OneDrive\Documents\kuliah\semester 7 baru\fiks dataset\defect\json"   # Folder JSON asli dari LabelMe
OUTPUT_MASK_DIR = r"C:\Users\Fajar\OneDrive\Documents\kuliah\semester 7 baru\fiks dataset\defect\masks"  # Output mask PNG
LABEL_MAP = {
    "open circuit": 1,
    "short": 2,
    "spur": 3,
    "spooring copper": 4,
    "missing hole": 5,
    "mouse bite": 6
}

IMG_SIZE = (256, 256)  # Atur ke ukuran asli gambar jika tahu

os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)

# === Proses tiap file JSON ===
for filename in os.listdir(JSON_DIR):
    if not filename.endswith('.json'):
        continue

    json_path = os.path.join(JSON_DIR, filename)
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Buat mask kosong
    mask = Image.new('L', IMG_SIZE, 0)
    draw = ImageDraw.Draw(mask)

    for shape in data['shapes']:
        label = shape['label']
        points = shape['points']
        polygon = [(x, y) for x, y in points]

        class_id = LABEL_MAP.get(label, 0)  # default ke 0 jika label tak dikenali
        draw.polygon(polygon, fill=class_id)

    output_filename = filename.replace('.json', '.png')
    mask_path = os.path.join(OUTPUT_MASK_DIR, output_filename)
    mask.save(mask_path)

    print(f"✅ Mask saved: {mask_path}")
