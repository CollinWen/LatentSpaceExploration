import pandas as pd
import requests
from PIL import Image
import io
import base64
import json

with open('config.json', 'r') as f:
    config = json.load(f)

df = pd.read_csv(config['filename'])
img_col = config['img_column']
image_size = 100

# Function to generate a black image placeholder
def generate_black_image(size=(image_size, image_size)):
    img = Image.new('RGB', size, color='black')
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG", quality=85)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffered.getvalue()).decode()

image_cache = {}
black_image = generate_black_image()

for idx, url in df[img_col].items():
    if pd.isna(url):
        image_cache[idx] = black_image
        continue

    try:
        response = requests.get(url)
        response.raise_for_status()
        img = Image.open(io.BytesIO(response.content)).convert('RGB')
        img.thumbnail((image_size, image_size))  # Resize to save memory
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        image_cache[idx] = f'data:image/jpeg;base64,{img_str}'
    except Exception as e:
        print(f"Error loading image {url}: {e}")
        image_cache[idx] = black_image

with open('image_cache.json', 'w') as f:
    json.dump(image_cache, f)
