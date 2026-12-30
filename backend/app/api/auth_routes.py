"""Authentication endpoints (register, login, profile)."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.database.session import get_db
from backend.app.models.entities import Role, User
from backend.app.schemas.api_schemas import LoginRequest, RegisterRequest, TokenResponse, UserResponse
from backend.app.security.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from backend.app.services.bootstrap_service import write_audit_log

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _to_user_resp(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role.name if user.role else "analyst",
        is_active=user.is_active,
    )


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> TokenResponse:
    email_norm = payload.email.strip().lower()
    if db.query(User).filter(User.email == email_norm).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )

    analyst_role = db.query(Role).filter(Role.name == "analyst").first()
    if not analyst_role:
        analyst_role = Role(name="analyst", description="Standard analyst role.")
        db.add(analyst_role)
        db.flush()

    user = User(
        email=email_norm,
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role_id=analyst_role.id,
        is_active=True,
        last_login_at=datetime.now(timezone.utc),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token, expires_in = create_access_token(user.id, user.email, analyst_role.name)
    write_audit_log(db, "USER_REGISTER", f"user:{user.email}", user=user)
    return TokenResponse(access_token=token, expires_in=expires_in, user=_to_user_resp(user))


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    email_norm = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email_norm).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated.",
        )

    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(user)

    role_name = user.role.name if user.role else "analyst"
    token, expires_in = create_access_token(user.id, user.email, role_name)
    write_audit_log(db, "USER_LOGIN", f"user:{user.email}", user=user)
    return TokenResponse(access_token=token, expires_in=expires_in, user=_to_user_resp(user))


@router.get("/me", response_model=UserResponse)
def me(user: User = Depends(get_current_user)) -> UserResponse:
    return _to_user_resp(user)
