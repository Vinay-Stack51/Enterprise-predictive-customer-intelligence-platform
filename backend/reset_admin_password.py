from getpass import getpass

from app.db.session import SessionLocal
from app.models.user import User
from app.core.constants import UserRole
from app.core.security import hash_password

db = SessionLocal()

try:
    admins = db.query(User).filter(
        User.role == UserRole.ADMIN
    ).all()

    if not admins:
        print("No admin accounts found.")
        raise SystemExit(1)

    print("Existing admin accounts:")
    for admin in admins:
        print(admin.email)

    email = input("Enter admin email to reset: ").strip().lower()

    user = db.query(User).filter(
        User.email == email,
        User.role == UserRole.ADMIN
    ).first()

    if not user:
        print("Admin account not found.")
        raise SystemExit(1)

    password = getpass("Enter new password: ")
    confirm = getpass("Confirm new password: ")

    if password != confirm:
        print("Passwords do not match.")
        raise SystemExit(1)

    if len(password) < 12:
        print("Use a password of at least 12 characters.")
        raise SystemExit(1)

    user.hashed_password = hash_password(password)
    db.commit()

    print("Admin password updated successfully!")

finally:
    db.close()
