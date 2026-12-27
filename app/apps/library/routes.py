"""USSO-authenticated library API: libraries, sources, changes, events."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response, status
from usso import UserData

from utils.auth import require_tenant_id, require_user_id, resolve_on_behalf_ids
from utils.tracing import get_trace_id
from utils.usso import get_usso

from . import ask, services, text
from .schemas import (
    CHANGES_DEFAULT_LIMIT,
    CHANGES_MAX_LIMIT,
    AskRequest,
    AskResponse,
    ChangesPage,
    ClientRef,
    EventCreate,
    EventView,
    LibraryCreate,
    LibraryPatch,
    LibraryView,
    MessagesPage,
    MessageUpsert,
    MessageView,
    SourceRename,
    SourceText,
    SourceUpsert,
    SourceView,
    ThreadChangesPage,
    ThreadUpsert,
    ThreadView,
)

router = APIRouter(prefix="/library", tags=["Library"])
auth = get_usso(raise_exception=True)


def _who(user: UserData) -> tuple[str, str]:
    return require_tenant_id(user), require_user_id(user)


@router.get("/libraries", response_model=list[LibraryView])
async def list_libraries(
    archived: bool = False, user: UserData = Depends(auth)
) -> list[LibraryView]:
    """List the caller's libraries; the main one is made on first use."""
    tenant_id, user_id = _who(user)
    rows = await services.list_libraries(tenant_id, user_id, include_archived=archived)
    return [services.library_view(row) for row in rows]


@router.post(
    "/libraries", response_model=LibraryView, status_code=status.HTTP_201_CREATED
)
async def create_library(
    data: LibraryCreate, user: UserData = Depends(auth)
) -> LibraryView:
    """Make another library."""
    tenant_id, user_id = _who(user)
    return services.library_view(
        await services.create_library(tenant_id, user_id, data.name)
    )


@router.patch("/libraries/{library_id}", response_model=LibraryView)
async def patch_library(
    library_id: str, data: LibraryPatch, user: UserData = Depends(auth)
) -> LibraryView:
    """Rename or archive a library."""
    tenant_id, user_id = _who(user)
    return services.library_view(
        await services.patch_library(
            tenant_id,
            user_id,
            library_id,
            name=data.name,
            archived=data.archived,
        )
    )


@router.put("/sources/by-ref/{client_ref}", response_model=SourceView)
async def upsert_source(
    client_ref: ClientRef,
    data: SourceUpsert,
    response: Response,
    user: UserData = Depends(auth),
) -> SourceView:
    """Make the source for the app's fixed id, or change it. Safe to repeat."""
    tenant_id, user_id = _who(user)
    source, created = await services.upsert_by_ref(
        tenant_id, user_id, client_ref, data, trace_id=get_trace_id()
    )
    response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
    return services.source_view(source)


@router.get("/sources/changes", response_model=ChangesPage)
async def source_changes(
    since: Annotated[str | None, Query(max_length=200)] = None,
    library_id: Annotated[str | None, Query(max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=CHANGES_MAX_LIMIT)] = CHANGES_DEFAULT_LIMIT,
    user: UserData = Depends(auth),
) -> ChangesPage:
    """Page of changes since the cursor (titles and states, no content)."""
    tenant_id, user_id = _who(user)
    return await services.changes(
        tenant_id, user_id, since=since, library_id=library_id, limit=limit
    )


@router.get("/sources/{source_id}", response_model=SourceView)
async def read_source(source_id: str, user: UserData = Depends(auth)) -> SourceView:
    """One source with the addresses of its audio and text."""
    tenant_id, user_id = _who(user)
    return services.source_view(
        await services.get_source(tenant_id, user_id, source_id)
    )


@router.get("/sources/{source_id}/text", response_model=SourceText)
async def read_source_text(
    source_id: str,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int | None, Query(ge=1)] = None,
    user: UserData = Depends(auth),
) -> SourceText:
    """Read one page of the source's text from the job that made it."""
    tenant_id, user_id = _who(user)
    return await text.read_text(
        tenant_id,
        user_id,
        source_id,
        offset=offset,
        limit=limit,
        trace_id=get_trace_id(),
    )


def _owner(request: Request, user: UserData, on_behalf_of: str | None) -> str:
    """Return the caller, or the user an AI-admin service key (the bot) names."""
    owner, _ = resolve_on_behalf_ids(
        request,
        require_user_id(user),
        None,
        user=user,
        override_user_id=on_behalf_of,
        override_workspace_id=None,
    )
    return owner


@router.patch("/sources/{source_id}", response_model=SourceView)
async def rename_source(
    source_id: str,
    data: SourceRename,
    request: Request,
    user_id: Annotated[str | None, Query(max_length=64)] = None,
    user: UserData = Depends(auth),
) -> SourceView:
    """Give a source another title."""
    source = await services.rename_source(
        require_tenant_id(user),
        _owner(request, user, user_id),
        source_id,
        data.title,
        trace_id=get_trace_id(),
    )
    return services.source_view(source)


@router.delete("/sources/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_source(
    source_id: str,
    request: Request,
    user_id: Annotated[str | None, Query(max_length=64)] = None,
    user: UserData = Depends(auth),
) -> Response:
    """Take a source out of the library. No file is deleted."""
    await services.delete_source(
        require_tenant_id(user),
        _owner(request, user, user_id),
        source_id,
        trace_id=get_trace_id(),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/sources/{source_id}/events",
    response_model=EventView,
    status_code=status.HTTP_201_CREATED,
)
async def add_source_event(
    source_id: str, data: EventCreate, user: UserData = Depends(auth)
) -> EventView:
    """Append an event the client reports about a source."""
    tenant_id, user_id = _who(user)
    event = await services.add_event(
        tenant_id, user_id, source_id, data, trace_id=get_trace_id()
    )
    return EventView(
        id=event.uid,
        source_id=event.source_id,
        type=event.type,
        channel=event.channel,
        result=event.result,
        reason=event.reason,
        at=event.at,
        trace_id=event.trace_id,
    )


@router.get("/sources/{source_id}/events", response_model=list[EventView])
async def read_source_events(
    source_id: str, user: UserData = Depends(auth)
) -> list[EventView]:
    """Read a source's story, oldest first."""
    tenant_id, user_id = _who(user)
    return await services.list_events(tenant_id, user_id, source_id)


@router.get("/ask/threads/changes", response_model=ThreadChangesPage)
async def ask_thread_changes(
    since: Annotated[str | None, Query(max_length=200)] = None,
    library_id: Annotated[str | None, Query(max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=CHANGES_MAX_LIMIT)] = CHANGES_DEFAULT_LIMIT,
    user: UserData = Depends(auth),
) -> ThreadChangesPage:
    """Page of saved ask thread changes, including soft deletions."""
    tenant_id, user_id = _who(user)
    return await services.thread_changes(
        tenant_id, user_id, since=since, library_id=library_id, limit=limit
    )


@router.put("/ask/threads/{client_ref}", response_model=ThreadView)
async def upsert_ask_thread(
    client_ref: ClientRef,
    data: ThreadUpsert,
    response: Response,
    user: UserData = Depends(auth),
) -> ThreadView:
    """Make or update a saved ask thread by the phone's stable id."""
    tenant_id, user_id = _who(user)
    thread, created = await services.upsert_thread(tenant_id, user_id, client_ref, data)
    response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
    return services.thread_view(thread)


@router.get(
    "/ask/threads/{client_ref}/messages",
    response_model=MessagesPage,
)
async def read_ask_thread_messages(
    client_ref: ClientRef,
    before: Annotated[str | None, Query(max_length=200)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    user: UserData = Depends(auth),
) -> MessagesPage:
    """Read a newest page of messages, ordered oldest-first within the page."""
    tenant_id, user_id = _who(user)
    return await services.thread_messages(
        tenant_id, user_id, client_ref, before=before, limit=limit
    )


@router.put(
    "/ask/threads/{thread_ref}/messages/{client_ref}",
    response_model=MessageView,
)
async def upsert_ask_thread_message(
    thread_ref: ClientRef,
    client_ref: ClientRef,
    data: MessageUpsert,
    response: Response,
    user: UserData = Depends(auth),
) -> MessageView:
    """Store one immutable message, creating its thread when needed."""
    tenant_id, user_id = _who(user)
    message, created = await services.upsert_thread_message(
        tenant_id, user_id, thread_ref, client_ref, data
    )
    response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
    return services.message_view(message)


@router.post("/ask", response_model=AskResponse)
async def ask_library(
    data: AskRequest, request: Request, user: UserData = Depends(auth)
) -> AskResponse:
    """
    Answer a question from one file or the whole library, citing file and moment.

    Charged from the account's credit only when the model is asked; a question
    with nothing to go on (no ready text, no matching passage) is free. A service
    key with AI admin may name the user it asks for (the bot), like /convert.
    """
    tenant_id, user_id = _who(user)
    workspace = getattr(user, "workspace_id", None)
    user_id, workspace = resolve_on_behalf_ids(
        request,
        user_id,
        workspace if isinstance(workspace, str) else None,
        user=user,
        override_user_id=data.user_id,
        override_workspace_id=data.workspace_id,
    )
    return await ask.run(
        data,
        tenant_id=tenant_id,
        user_id=user_id,
        workspace_id=workspace,
        trace_id=get_trace_id(),
    )
