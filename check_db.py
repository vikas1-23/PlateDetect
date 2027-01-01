
from pathlib import Path
from app import app, db, Vehicle

print("Checking PlateDetect database...")

with app.app_context():
    try:
        # Check database connection and vehicle table
        vehicles = db.session.execute(
            db.select(Vehicle)
        ).scalars().all()

        print("SQLAlchemy module: OK")
        print("Database connection: OK")
        print("Vehicle table exists: True")
        print("Vehicle columns:", list(Vehicle.__table__.columns.keys()))
        print("Total vehicles:", len(vehicles))

        print("\nStored vehicle records:")
        for vehicle in vehicles:
            print(
                vehicle.id,
                vehicle.plate_number,
                vehicle.owner_name,
                vehicle.status
            )

        print("\nDatabase test completed successfully!")

    except Exception as e:
        print("Database test failed:", e)
        db.session.rollback()
