
import easyocr
from pathlib import Path

# Initialize OCR
reader = easyocr.Reader(["en"], gpu=False)

# Find all images in the uploads folder
project_folder = Path(__file__).resolve().parent
image_folder = project_folder / "uploads"

extensions = {".jpg", ".jpeg", ".png", ".webp"}

if not image_folder.exists():
    print("Uploads folder does not exist.")
else:
    images = [
        path for path in image_folder.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    ]

    if not images:
        print("No vehicle images found in uploads folder.")
    else:
        for image_path in images:
            print(f"\nImage: {image_path.name}")

            results = reader.readtext(
                str(image_path),
                detail=1,
                paragraph=False,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                decoder="beamsearch"
            )

            detected = [
                (text, confidence)
                for _, text, confidence in results
            ]

            if detected:
                for text, confidence in detected:
                    print(
                        f"Detected: {text} | "
                        f"Confidence: {confidence:.2f}"
                    )
            else:
                print("No text detected.")
