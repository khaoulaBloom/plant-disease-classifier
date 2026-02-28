import os
import shutil
import random

SOURCE_DIR = "../PlantVillage/color"
BASE_DIR = "../data"

TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")


for folder in [
    TRAIN_DIR + "/healthy",
    TRAIN_DIR + "/diseased",
    TEST_DIR + "/healthy",
    TEST_DIR + "/diseased"
]:
    os.makedirs(folder, exist_ok=True)

TRAIN_SPLIT = 0.8

for class_folder in os.listdir(SOURCE_DIR):

    class_path = os.path.join(SOURCE_DIR, class_folder)

    if not os.path.isdir(class_path):
        continue

  
    if "healthy" in class_folder.lower():
        category = "healthy"
    else:
        category = "diseased"

    images = []

    for file in os.listdir(class_path):
        file_path = os.path.join(class_path, file)

        if os.path.isfile(file_path):
            images.append(file)

    random.shuffle(images)

    split_index = int(len(images) * TRAIN_SPLIT)

    train_images = images[:split_index]
    test_images = images[split_index:]

    for img in train_images:
        shutil.copy2(
            os.path.join(class_path, img),
            os.path.join(TRAIN_DIR, category, img)
        )

    for img in test_images:
        shutil.copy2(
            os.path.join(class_path, img),
            os.path.join(TEST_DIR, category, img)
        )

print(" Dataset ready!")

