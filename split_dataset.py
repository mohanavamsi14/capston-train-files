
import random
import shutil
from pathlib import Path

# Original dataset location
SOURCE = Path("APTOS_2019")

# Output dataset location
DEST = Path("APTOS_Binary_Split")

# Dataset split
TRAIN = 0.70
VALIDATION = 0.15
TEST = 0.15

SEED = 42
random.seed(SEED)

CLASSES = ["DR", "No DR"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

for class_name in CLASSES:

    images = [
        p for p in (SOURCE / class_name).rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN)
    val_end = train_end + int(total * VALIDATION)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in splits.items():

        output = DEST / split / class_name.replace(" ", "_")
        output.mkdir(parents=True, exist_ok=True)

        for image in files:
            shutil.copy2(image, output / image.name)

        print(f"{split} - {class_name}: {len(files)} images")

print("\nDataset splitting completed!")
