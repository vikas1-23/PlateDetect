
from pathlib import Path
from uuid import uuid4
from difflib import SequenceMatcher
import re

import cv2
import easyocr

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    send_from_directory,
)
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy


# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)
app.secret_key = "change-this-to-a-random-secret"

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Keep using your existing Flask-SQLAlchemy database.
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///platedetect.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Load OCR once when the application starts.
reader = easyocr.Reader(["en"], gpu=False)


# --------------------------------------------------
# DATABASE MODEL
# --------------------------------------------------

class Vehicle(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    plate_number = db.Column(
        db.String(20), unique=True, nullable=False
    )
    owner_name = db.Column(db.String(100))
    status = db.Column(
        db.String(30), default="Authorized"
    )


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def normalize_plate(text):
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def plate_chars_match(ocr_plate, db_plate):
    """Compare same-length plates allowing common OCR confusions."""

    ocr_plate = normalize_plate(ocr_plate)
    db_plate = normalize_plate(db_plate)

    if not ocr_plate or len(ocr_plate) != len(db_plate):
        return False

    confusing_pairs = {
        ("I", "1"), ("1", "I"),
        ("O", "0"), ("0", "O"),
        ("S", "5"), ("5", "S"),
        ("B", "8"), ("8", "B"),
        ("Z", "2"), ("2", "Z"),
    }

    for ocr_char, db_char in zip(ocr_plate, db_plate):
        if (
            ocr_char != db_char
            and (ocr_char, db_char) not in confusing_pairs
        ):
            return False

    return True


def plate_matches_with_one_missing_char(ocr_plate, db_plate):
    """Check whether OCR may have missed one character."""

    ocr_plate = normalize_plate(ocr_plate)
    db_plate = normalize_plate(db_plate)

    if not ocr_plate or not db_plate:
        return False

    if len(db_plate) != len(ocr_plate) + 1:
        return False

    for index in range(len(db_plate)):
        shortened = db_plate[:index] + db_plate[index + 1:]

        if plate_chars_match(ocr_plate, shortened):
            return True

    return False


def preprocess_images(image_path):
    """Create enhanced versions of the uploaded image."""

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("The uploaded image could not be read.")

    height, width = image.shape[:2]

    scale = min(3.0, max(1.0, 1600 / max(width, height)))

    if scale > 1:
        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    equalized = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8),
    ).apply(gray)

    blurred = cv2.GaussianBlur(equalized, (0, 0), 1.0)

    sharpened = cv2.addWeighted(
        equalized, 1.8, blurred, -0.8, 0
    )

    thresholded = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    inverted = cv2.bitwise_not(thresholded)

    return [
        image,
        gray,
        equalized,
        sharpened,
        thresholded,
        inverted,
    ]


def read_plate_candidates(image_path):
    """Read and rank possible number-plate text candidates."""

    candidates = []
    versions = preprocess_images(image_path)

    for version in versions:
        results = reader.readtext(
            version,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            decoder="beamsearch",
            min_size=3,
            text_threshold=0.5,
            low_text=0.2,
            link_threshold=0.3,
        )

        for item in results:
            text = normalize_plate(item[1])
            confidence = float(item[2])

            if 5 <= len(text) <= 12 and confidence >= 0.20:
                candidates.append({
                    "text": text,
                    "confidence": confidence,
                })

    best = {}

    for candidate in candidates:
        text = candidate["text"]

        if (
            text not in best
            or candidate["confidence"] > best[text]["confidence"]
        ):
            best[text] = candidate

    return sorted(
        best.values(),
        key=lambda item: item["confidence"],
        reverse=True,
    )


# --------------------------------------------------
# VEHICLE MATCHING
# --------------------------------------------------

def find_vehicle_match(candidates, vehicles):
    """Return exact matches separately from suggestions."""

    normalized_records = {
        normalize_plate(vehicle.plate_number): vehicle
        for vehicle in vehicles
        if normalize_plate(vehicle.plate_number)
    }

    clean_candidates = []

    for candidate in candidates:
        text = normalize_plate(candidate.get("text", ""))

        if text:
            clean_candidates.append({
                "text": text,
                "confidence": float(
                    candidate.get("confidence", 0.0)
                ),
            })

    # 1. Exact match always takes priority.
    for candidate in clean_candidates:
        text = candidate["text"]

        if text in normalized_records:
            return normalized_records[text], text, "exact"

    # 2. Common OCR character confusion or one missing character.
    possible_matches = {}

    for candidate in clean_candidates:
        text = candidate["text"]

        for stored_plate, vehicle in normalized_records.items():
            same_length_match = (
                len(text) == len(stored_plate)
                and plate_chars_match(text, stored_plate)
            )

            missing_character_match = (
                len(text) >= 5
                and plate_matches_with_one_missing_char(
                    text, stored_plate
                )
            )

            if same_length_match or missing_character_match:
                previous = possible_matches.get(stored_plate)

                if (
                    previous is None
                    or candidate["confidence"] > previous[2]
                ):
                    possible_matches[stored_plate] = (
                        vehicle,
                        text,
                        candidate["confidence"],
                    )

    if len(possible_matches) == 1:
        vehicle, detected_text, _ = next(
            iter(possible_matches.values())
        )
        return vehicle, detected_text, "possible"

    if len(possible_matches) > 1:
        detected = (
            clean_candidates[0]["text"] if clean_candidates else ""
        )
        return None, detected, "ambiguous"

    # 3. Fuzzy matching fallback.
    suggestions = []

    for candidate in clean_candidates:
        text = candidate["text"]

        for stored_plate, vehicle in normalized_records.items():
            if abs(len(text) - len(stored_plate)) > 2:
                continue

            similarity = SequenceMatcher(
                None, text, stored_plate
            ).ratio()

            if similarity >= 0.80 and len(text) >= 6:
                suggestions.append((
                    similarity,
                    candidate["confidence"],
                    vehicle,
                    text,
                    stored_plate,
                ))

    suggestions.sort(
        key=lambda item: (item[0], item[1]),
        reverse=True,
    )

    if suggestions:
        best = suggestions[0]

        for other in suggestions[1:]:
            if (
                other[2].id != best[2].id
                and best[0] - other[0] < 0.05
            ):
                detected = (
                    clean_candidates[0]["text"]
                    if clean_candidates else ""
                )
                return None, detected, "ambiguous"

        return best[2], best[3], "possible"

    if clean_candidates:
        return None, clean_candidates[0]["text"], "unmatched"

    return None, "", "not_detected"


# --------------------------------------------------
# WEBSITE PAGES
# --------------------------------------------------

@app.route("/")
@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        if email and password:
            # Demo placeholder, not real authentication.
            return redirect(url_for("main"))

        flash("Please enter your email and password.")

    return render_template("login.html")


@app.route("/main")
def main():
    return render_template("main.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/services")
def services():
    return render_template("services.html")


@app.route("/features")
def features():
    return render_template("features.html")


@app.route("/gallery")
def gallery():
    return render_template("gallery.html")


@app.route("/history")
def history():
    return render_template("history.html")


# --------------------------------------------------
# ADD VEHICLE TO DATABASE
# --------------------------------------------------

@app.route("/add-vehicle", methods=["GET", "POST"])
def add_vehicle():
    if request.method == "POST":
        plate = normalize_plate(
            request.form.get("plate_number", "")
        )

        owner = request.form.get(
            "owner_name", ""
        ).strip()

        status = request.form.get(
            "status", "Authorized"
        ).strip()

        if not plate:
            flash("Please enter a vehicle number.")
            return redirect(url_for("add_vehicle"))

        existing = db.session.execute(
            db.select(Vehicle).filter_by(plate_number=plate)
        ).scalar_one_or_none()

        if existing:
            flash("This vehicle number is already registered.")
            return redirect(url_for("add_vehicle"))

        vehicle = Vehicle(
            plate_number=plate,
            owner_name=owner,
            status=status,
        )

        db.session.add(vehicle)
        db.session.commit()

        flash("Vehicle details saved successfully!")
        return redirect(url_for("add_vehicle"))

    return render_template("add_vehicle.html")


# --------------------------------------------------
# UPLOAD IMAGE, RUN OCR, AND MATCH DATABASE
# --------------------------------------------------

@app.route("/upload", methods=["POST"])
def upload():
    image = request.files.get("vehicle_image")

    if image is None or image.filename == "":
        flash("Please select a vehicle image.")
        return redirect(url_for("main"))

    if not allowed_file(image.filename):
        flash("Upload a JPG, JPEG, PNG, or WEBP image.")
        return redirect(url_for("main"))

    safe_name = secure_filename(image.filename)

    if not safe_name:
        flash("Invalid image filename.")
        return redirect(url_for("main"))

    extension = Path(safe_name).suffix.lower()
    saved_name = f"{uuid4().hex}{extension}"
    image_path = UPLOAD_FOLDER / saved_name

    try:
        image.save(image_path)

        candidates = read_plate_candidates(image_path)

        print("\n========== OCR CANDIDATES ==========")
        for candidate in candidates:
            print(
                candidate["text"],
                "confidence:",
                round(candidate["confidence"], 3),
            )
        print("====================================")

        vehicles = db.session.execute(
            db.select(Vehicle)
        ).scalars().all()

        matched_vehicle, detected_plate, match_type = (
            find_vehicle_match(candidates, vehicles)
        )

        if match_type == "exact" and matched_vehicle:
            result = {
                "plate_number": matched_vehicle.plate_number,
                "owner_name": (
                    matched_vehicle.owner_name or "Not provided"
                ),
                "status": (
                    matched_vehicle.status or "Needs Verification"
                ),
                "message": (
                    "An exact plate-number match was found in the "
                    "database. This does not independently prove "
                    "plate authenticity."
                ),
            }

        elif match_type == "possible" and matched_vehicle:
            # FIX: Show the actual saved owner and status.
            # Keep a warning because the OCR match is not exact.
            result = {
                "plate_number": matched_vehicle.plate_number,
                "owner_name": (
                    matched_vehicle.owner_name or "Not provided"
                ),
                "status": (
                    matched_vehicle.status or "Needs Verification"
                ),
                "message": (
                    f"OCR detected: {detected_plate}. "
                    f"Suggested registered plate: "
                    f"{matched_vehicle.plate_number}. "
                    "This is a possible match, not an exact match. "
                    "Verify the image and registration details manually."
                ),
            }

        elif match_type == "ambiguous":
            result = {
                "plate_number": detected_plate or "Uncertain",
                "owner_name": "Not confirmed",
                "status": "Needs Verification",
                "message": (
                    "More than one registered plate may resemble the "
                    "OCR text. Check the image and database manually."
                ),
            }

        elif match_type == "unmatched":
            result = {
                "plate_number": detected_plate,
                "owner_name": "Not found",
                "status": "Needs Verification",
                "message": (
                    "No reliable matching record was found. Check the "
                    "OCR text and registered vehicle records."
                ),
            }

        else:
            result = {
                "plate_number": "Not detected",
                "owner_name": "Not available",
                "status": "Needs Verification",
                "message": (
                    "No suitable number-plate text was detected. "
                    "Try a clear, well-lit image with the plate visible."
                ),
            }

        return render_template(
            "main.html",
            result=result,
            uploaded_image=saved_name,
        )

    except Exception:
        db.session.rollback()
        app.logger.exception("Vehicle image processing failed")
        flash(
            "Image processing failed. Check the terminal for details."
        )
        return redirect(url_for("main"))


# --------------------------------------------------
# DISPLAY UPLOADED IMAGE
# --------------------------------------------------

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename,
    )


# --------------------------------------------------
# START APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    with app.app_context():
        db.create_all()

    print("REGISTERED ROUTES:")
    print(app.url_map)

    app.run(debug=True, use_reloader=False)
