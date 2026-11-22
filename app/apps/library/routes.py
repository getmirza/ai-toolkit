"""USSO-authenticated library API: libraries, sources, changes, events."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status
from usso import UserData

from utils.auth import require_tenant_id, require_user_id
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
    SourceText,
    SourceUpsert,
    SourceView,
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


@router.delete("/sources/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_source(source_id: str, user: UserData = Depends(auth)) -> Response:
    """Take a source out of the library. No file is deleted."""
    tenant_id, user_id = _who(user)
    await services.delete_source(tenant_id, user_id, source_id, trace_id=get_trace_id())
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


@router.post("/ask", response_model=AskResponse)
async def ask_library(data: AskRequest, user: UserData = Depends(auth)) -> AskResponse:
    """
    Answer a question from one file or the whole library, citing file and moment.

    Charged from the account's credit only when the model is asked; a question
    with nothing to go on (no ready text, no matching passage) is free.
    """
    tenant_id, user_id = _who(user)
    workspace = getattr(user, "workspace_id", None)
    return await ask.run(
        data,
        tenant_id=tenant_id,
        user_id=user_id,
        workspace_id=workspace if isinstance(workspace, str) else None,
        trace_id=get_trace_id(),
    )
