
from app import app, db, Vehicle

with app.app_context():
    vehicles = db.session.execute(
        db.select(Vehicle)
    ).scalars().all()

    print("\n--- REGISTERED VEHICLES ---")

    if not vehicles:
        print("No vehicle records found.")

    for vehicle in vehicles:
        print("Plate:", vehicle.plate_number)
        print("Owner:", vehicle.owner_name)
        print("Status:", vehicle.status)
        print("----------------------")
