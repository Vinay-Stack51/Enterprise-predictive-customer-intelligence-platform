"""
FastAPI application entrypoint.

Wires together CORS, the v1 API router, global exception handling, and
a startup hook that seeds a default admin user via `init_db`.
"""

from contextlib import asynccontextmanager
import os

from app.core.security import hash_password
from app.core.constants import UserRole
from app.models.user import User
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.core.config import settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.db.init_db import init_db
from app.db.session import SessionLocal

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up application", extra={"environment": settings.ENVIRONMENT})

    db = SessionLocal()
    try:
        init_db(db)

        reset_email = os.getenv("ADMIN_RESET_EMAIL", "").strip().lower()
        reset_password = os.getenv("ADMIN_RESET_PASSWORD", "")

        if reset_email and reset_password:
            if len(reset_password) < 12:
                raise RuntimeError("Admin reset password must be at least 12 characters.")

            admin = db.query(User).filter(
                User.email == reset_email,
                User.role == UserRole.ADMIN
            ).first()

            if admin is None:
                raise RuntimeError("Admin account not found for password reset.")

            admin.hashed_password = hash_password(reset_password)
            db.commit()

            logger.info("Admin password reset completed.")

    finally:
        db.close()

    yield
    logger.info("Shutting down application")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    debug=settings.DEBUG,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(AppException)
async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    """Translate domain-level exceptions into consistent JSON error responses."""
    logger.warning(
        "Application exception",
        extra={"path": request.url.path, "detail": exc.detail, "status_code": exc.status_code},
    )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Avoid leaking stack traces or internal secrets in unhandled errors."""
    logger.error(
        "Unhandled server exception",
        extra={"path": request.url.path, "error_type": type(exc).__name__},
        exc_info=True,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected internal error occurred. Please try again later."},
    )


@app.get("/health", tags=["health"])
def health_check() -> dict[str, object]:
    """Liveness and database readiness probe."""
    from app.db.session import check_db_connection

    db_status = check_db_connection()
    return {
        "status": "ok" if db_status["connected"] else "degraded",
        "environment": settings.ENVIRONMENT,
        "database": db_status,
    }


app.include_router(api_router, prefix=settings.API_V1_PREFIX)
