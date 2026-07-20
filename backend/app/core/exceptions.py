"""
Custom exception hierarchy for the application.

Services and repositories raise these instead of generic exceptions,
letting FastAPI exception handlers (registered in `app/main.py`) map
them to consistent HTTP responses.
"""


class AppException(Exception):
    """Base class for all application-level exceptions."""

    status_code: int = 500
    detail: str = "Internal server error"

    def __init__(self, detail: str | None = None) -> None:
        if detail is not None:
            self.detail = detail
        super().__init__(self.detail)


class NotFoundError(AppException):
    status_code = 404
    detail = "Resource not found"


class AlreadyExistsError(AppException):
    status_code = 409
    detail = "Resource already exists"


class InvalidCredentialsError(AppException):
    status_code = 401
    detail = "Invalid credentials"


class InactiveUserError(AppException):
    status_code = 403
    detail = "User account is inactive"


class PermissionDeniedError(AppException):
    status_code = 403
    detail = "You do not have permission to perform this action"


class ValidationError(AppException):
    status_code = 422
    detail = "Validation failed"


class MLInferenceError(AppException):
    status_code = 500
    detail = "Model inference failed"
