from app_new import app, db  # import your Flask app and SQLAlchemy db

# Create tables inside application context
with app.app_context():
    db.create_all()
    print("Database initialized successfully!")
