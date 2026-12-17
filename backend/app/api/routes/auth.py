"""Authentication API routes."""

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError
from app.core.security import (
    clear_refresh_cookie,
    set_refresh_cookie,
    validate_csrf_origin,
)
from app.database.dependencies import get_db
from app.dependencies.auth import get_current_active_user
from app.models.user import User
from app.schemas.auth import (
    AuthResponse,
    LoginRequest,
    LogoutResponse,
    RegisterRequest,
    TokenResponse,
)
from app.schemas.user import UserResponse
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
async def register(
    payload: RegisterRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> UserResponse:
    """Create a new user account."""
    service = AuthService(db, settings)
    return service.register(payload)


@router.post(
    "/login",
    response_model=AuthResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate user and issue tokens",
)
async def login(
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthResponse:
    """Authenticate credentials, return access token, and set HttpOnly refresh cookie."""
    service = AuthService(db, settings)
    auth_response, raw_refresh_token = service.login(payload)
    set_refresh_cookie(response, raw_refresh_token, settings)
    return auth_response


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Get current authenticated user",
)
async def get_me(
    current_user: User = Depends(get_current_active_user),
) -> UserResponse:
    """Return profile information for the currently authenticated active user."""
    return UserResponse.model_validate(current_user)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Rotate refresh token and issue a new access token",
)
async def refresh_session(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse | JSONResponse:
    """Validate refresh cookie, rotate token atomically, and detect token reuse."""
    validate_csrf_origin(request, settings)
    raw_refresh_token = request.cookies.get(settings.AUTH_COOKIE_NAME)
    service = AuthService(db, settings)

    try:
        token_response, new_raw_refresh_token = service.refresh_session(raw_refresh_token)
    except AuthenticationError as exc:
        error_response = JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.error_code, "message": exc.message}},
            headers=exc.headers,
        )
        clear_refresh_cookie(error_response, settings)
        return error_response

    set_refresh_cookie(response, new_raw_refresh_token, settings)
    return token_response


@router.post(
    "/logout",
    response_model=LogoutResponse,
    status_code=status.HTTP_200_OK,
    summary="Revoke current refresh session and clear cookie",
)
async def logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> LogoutResponse:
    """Idempotently revoke the current refresh token session and clear its cookie."""
    validate_csrf_origin(request, settings)
    raw_refresh_token = request.cookies.get(settings.AUTH_COOKIE_NAME)
    service = AuthService(db, settings)
    service.logout(raw_refresh_token)
    clear_refresh_cookie(response, settings)
    return LogoutResponse()
