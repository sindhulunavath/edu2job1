# check_db.py
from app import db, User, Profile, app

# Use the app's context directly
with app.app_context():
    # List all users
    users = User.query.all()
    print("Users:")
    for user in users:
        print(user.id, user.username)

    # List all profiles
    profiles = Profile.query.all()
    print("\nProfiles:")
    for profile in profiles:
        print(profile.id, profile.user_id, profile.qualification)
