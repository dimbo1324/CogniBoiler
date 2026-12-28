"""
OPC UA users: who opened a session and who calls a method.

A username session is activated only after the gateway has signed its user in; a wrong
password, or a gateway that does not answer, refuses the activation with
BadUserAccessDenied. Browsing and reading need no sign-in: an anonymous session does.

asyncua does not tell a method callback which session called it. The server's session
factory is replaced with a subclass whose `call` puts the session's user into a context
variable for the duration of the call; the callbacks read it from there. When a session
closes, or a new activation replaces its user, the gateway session of that user is
signed out, once.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TypeIs

from asyncua import ua
from asyncua.common.utils import ServiceError
from asyncua.crypto.permission_rules import User, UserRole
from asyncua.server.internal_session import InternalSession, SessionState
from asyncua.server.server import Server
from asyncua.server.server_diagnostics import SessionCloseReason
from asyncua.server.user_managers import UserManager

from opcua_server.gateway import GatewayClient, GatewaySession
from opcua_server.ua_types import StatusCodes

logger = logging.getLogger(__name__)

CURRENT_USER: ContextVar[User | None] = ContextVar("opcua_user", default=None)


@dataclass
class _Activation:
    """One run of activate_session, as the user manager sees it.

    asyncua hands the user manager no session, so the peer travels to `get_user` here, and
    the user it signed in travels back: if asyncua then refuses the activation for another
    reason, that sign-in must not stay open at the gateway.
    """

    peer: str | None = None
    signed_in: User | None = None


_ACTIVATION: ContextVar[_Activation | None] = ContextVar(
    "opcua_activation", default=None
)


def peer_address(name: object) -> str | None:
    """The IP address in asyncua's session name (the socket's peername), if any."""
    if not isinstance(name, tuple) or not name or not isinstance(name[0], str):
        return None
    try:
        return str(ipaddress.ip_address(name[0]))
    except ValueError:
        return None


@dataclass
class GatewayUser(User):
    """A username session whose identity the gateway verified.

    Two sign-ins of one person are the same user: that is what asyncua asks when a client
    moves its session to a new SecureChannel.
    """

    session: GatewaySession | None = field(default=None, compare=False)


class GatewayUserManager(UserManager):
    def __init__(self, gateway: GatewayClient) -> None:
        self._gateway = gateway

    async def get_user(
        self,
        iserver: Any,
        username: str | None = None,
        password: str | None = None,
        certificate: Any = None,
    ) -> User | None:
        if username is None:
            return User(role=UserRole.User, name=None)
        if not username or not password:
            return None
        activation = _ACTIVATION.get() or _Activation()
        client_address = activation.peer
        login = asyncio.get_running_loop().create_task(
            self._gateway.login(username, password, client_address=client_address),
            name="opcua-login",
        )
        session = GatewaySession(self._gateway, login, client_address)
        tokens = await session.tokens()
        if tokens is None:
            return None
        user = GatewayUser(role=UserRole.User, name=tokens.username, session=session)
        activation.signed_in = user
        return user


def sends_password_in_clear(token: object, peer_certificate: bytes | None) -> bool:
    """
    A username token whose password is neither encrypted in the token nor on an encrypted
    channel. The server offers only `None` and `SignAndEncrypt` endpoints, so a channel
    with a client certificate is encrypted.
    """
    return (
        isinstance(token, ua.UserNameIdentityToken)
        and not token.EncryptionAlgorithm
        and not peer_certificate
    )


ACCEPTED_PASSWORD_ENCRYPTION = frozenset(
    {
        "http://www.w3.org/2001/04/xmlenc#rsa-oaep",
        "http://opcfoundation.org/UA/security/rsa-oaep-sha2-256",
    }
)


def uses_refused_password_encryption(
    token: object,
) -> TypeIs[ua.UserNameIdentityToken]:
    """
    A username token encrypted with anything but RSA-OAEP. asyncua would also decrypt
    PKCS#1 v1.5 (rsa-1_5), whose padding errors are the shape of a Bleichenbacher
    oracle; the advertised policy, Basic256Sha256, uses OAEP.
    """
    return (
        isinstance(token, ua.UserNameIdentityToken)
        and bool(token.EncryptionAlgorithm)
        and token.EncryptionAlgorithm not in ACCEPTED_PASSWORD_ENCRYPTION
    )


class _UserAwareSession(InternalSession):
    def __init__(
        self,
        internal_server: Any,
        aspace: Any,
        submgr: Any,
        name: str,
        user: User,
        external: bool = False,
    ) -> None:
        super().__init__(internal_server, aspace, submgr, name, user, external)
        self._channel_certificate: bytes | None = None

    async def activate_session(
        self,
        parameters: ua.ActivateSessionParameters,
        peer_certificate: bytes | None,
        require_same_user: bool = False,
        security_mode: ua.MessageSecurityMode = ua.MessageSecurityMode.None_,
    ) -> ua.ActivateSessionResult:
        token = parameters.UserIdentityToken
        if sends_password_in_clear(token, peer_certificate):
            logger.warning(
                "OPC UA sign-in refused: a password sent in clear on an open channel"
            )
            raise ServiceError(StatusCodes.BadIdentityTokenRejected)
        if uses_refused_password_encryption(token):
            logger.warning(
                "OPC UA sign-in refused: password encryption %r is not accepted",
                str(token.EncryptionAlgorithm)[:100],
            )
            raise ServiceError(StatusCodes.BadIdentityTokenRejected)
        # Part 4 §5.6.3: a later activation, possibly on a new SecureChannel, must come
        # with the certificate of the channel the session was first activated on.
        if self.is_activated() and peer_certificate != self._channel_certificate:
            logger.warning(
                "OPC UA session re-activation refused: another channel certificate"
            )
            raise ServiceError(StatusCodes.BadSecurityChecksFailed)
        first_activation = not self.is_activated()
        previous = self.user
        activation = _Activation(peer_address(self.name))
        running = _ACTIVATION.set(activation)
        try:
            result = await super().activate_session(
                parameters, peer_certificate, require_same_user, security_mode
            )
        except Exception:
            _schedule_sign_out(activation.signed_in)
            raise
        finally:
            _ACTIVATION.reset(running)
        # OPC UA lets a client activate a live session again, as another user or the
        # same one; asyncua then simply replaces the user, and the gateway session of
        # the one replaced would stay open until its refresh token expired.
        if first_activation:
            self._channel_certificate = peer_certificate
        if self.user is not previous:
            _schedule_sign_out(previous)
        return result

    async def call(self, params: Any) -> Any:
        token = CURRENT_USER.set(self.user)
        try:
            return await super().call(params)
        finally:
            CURRENT_USER.reset(token)

    async def close_session(
        self,
        delete_subs: bool = True,
        reason: SessionCloseReason = SessionCloseReason.NORMAL,
    ) -> None:
        # asyncua closes a session again when its transport goes away after a
        # CloseSession; only the first close ends the user's gateway session.
        was_open = self.state is not SessionState.Closed
        await super().close_session(delete_subs, reason)
        if was_open:
            _schedule_sign_out(self.user)


_CLOSING: set[asyncio.Task[None]] = set()


def _schedule_sign_out(user: User | None) -> None:
    if not isinstance(user, GatewayUser) or user.session is None:
        return
    closing = asyncio.get_running_loop().create_task(
        user.session.close(), name="opcua-sign-out"
    )
    _CLOSING.add(closing)
    closing.add_done_callback(_signed_out)


def _signed_out(task: asyncio.Task[None]) -> None:
    _CLOSING.discard(task)
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        logger.warning(
            "Gateway sign-out failed: %s", type(error).__name__, exc_info=error
        )


async def drain_sign_outs(timeout_s: float) -> None:
    """Wait at most `timeout_s` for the sign-outs already scheduled to finish."""
    pending = set(_CLOSING)
    if not pending:
        return
    _, unfinished = await asyncio.wait(pending, timeout=timeout_s)
    if unfinished:
        logger.warning("%d gateway sign-outs did not finish in time", len(unfinished))


def install_identity(server: Server, gateway: GatewayClient) -> None:
    """Username and anonymous tokens, gateway-verified users, user-aware sessions."""
    iserver = server.iserver
    iserver.set_user_manager(GatewayUserManager(gateway))

    def create_session(
        name: str, user: User | None = None, external: bool = False
    ) -> InternalSession:
        return _UserAwareSession(
            iserver,
            iserver.aspace,
            iserver.subscription_service,
            name,
            user=user or User(role=UserRole.Anonymous),
            external=external,
        )

    setattr(iserver, "create_session", create_session)  # noqa: B010
