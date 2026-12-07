"""The face-group pages (design §13, §13.1): the leaf `/faces/{id}` under the People grid,
its actions, and the face crops; and the faces layer of the photo page `/photo/{id}/faces`.

Every action is a `fetch` POST that answers the page part it was taken on (faces.js swaps
the group leaf's #face-group, photo-faces.js the photo's #photo-faces and #photo-people in
place) or a JSON `{"detail": …}` error; none pushes history. Every lookup is scoped to the
owner: another owner's photo, group or face is 404.
"""

import io
from collections.abc import Callable

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from i18n import UserMessage
from ingest.people import (
    FaceGroup,
    PersonError,
    assign_face,
    assign_group,
    create_person_for_face,
    create_person_for_group,
    dismiss_face,
    get_person,
    group_detail,
    link_face,
    list_people,
    people_in_photos,
    photo_faces,
    release_face,
    unassign_group,
)
from ingest.thumbs import thumb_key
from web.accounts_api import current_owner
from web.deps import AppContext
from web.people_api import refuse_person

GROUP_NOT_FOUND = UserMessage("This face group does not exist.")
FACE_NOT_FOUND = UserMessage("This face does not exist.")
PERSON_NOT_FOUND = UserMessage("This person does not exist.")
PHOTO_NOT_FOUND = UserMessage("This photo does not exist.")
# The crop shows a little of the head around the detected box, a share of its side.
CROP_MARGIN = 0.2
CROP_QUALITY = 85


def _crop(detail: bytes, box: tuple[float, float, float, float]) -> bytes:
    """The face `box` (x, y, w, h in 0..1 of the image) cut from a JPEG, with a margin."""
    with Image.open(io.BytesIO(detail)) as image:
        width, height = image.size
        x, y, w, h = box
        left = max(0, round((x - w * CROP_MARGIN) * width))
        top = max(0, round((y - h * CROP_MARGIN) * height))
        right = min(width, max(left + 1, round((x + w * (1 + CROP_MARGIN)) * width)))
        bottom = min(height, max(top + 1, round((y + h * (1 + CROP_MARGIN)) * height)))
        out = io.BytesIO()
        image.crop((left, top, right, bottom)).convert("RGB").save(
            out, format="JPEG", quality=CROP_QUALITY
        )
    return out.getvalue()


def register(
    app: FastAPI,
    context: Callable[[], AppContext],
    templates: Jinja2Templates,
) -> None:
    def _leaf(request: Request, ctx: AppContext, group: FaceGroup) -> HTMLResponse:
        people = list_people(ctx.conn, current_owner())
        return templates.TemplateResponse(
            request, "face_group.html", {"group": group, "people": people}
        )

    @app.get("/faces/crop/{face_id}")
    def face_crop(face_id: int) -> Response:
        ctx = context()
        row = ctx.conn.execute(
            "SELECT f.box_x, f.box_y, f.box_w, f.box_h, p.content_hash, p.thumb_key"
            " FROM faces f JOIN photos p ON p.id = f.photo_id"
            " WHERE f.id = ? AND p.owner_id = ?",
            (face_id, current_owner()),
        ).fetchone()
        if row is None or row["thumb_key"] is None:
            raise HTTPException(status_code=404, detail=FACE_NOT_FOUND)
        key = thumb_key(row["content_hash"], ctx.settings.thumb_detail_px)
        if not ctx.derived.exists(key):
            raise HTTPException(status_code=404, detail=FACE_NOT_FOUND)
        box = (row["box_x"], row["box_y"], row["box_w"], row["box_h"])
        try:
            crop = _crop(ctx.derived.read(key), box)
        except UnidentifiedImageError as error:
            raise HTTPException(status_code=404, detail=FACE_NOT_FOUND) from error
        return Response(crop, media_type="image/jpeg")

    @app.get("/faces/{group_id}", response_class=HTMLResponse)
    def face_group_page(request: Request, group_id: int) -> HTMLResponse:
        ctx = context()
        group = group_detail(ctx.conn, current_owner(), group_id)
        if group is None:
            raise HTTPException(status_code=404, detail=GROUP_NOT_FOUND)
        return _leaf(request, ctx, group)

    @app.post("/faces/{group_id}/assign", response_class=HTMLResponse)
    def face_group_assign(
        request: Request, group_id: int, person_id: int = Form(default=0)
    ) -> HTMLResponse:
        ctx = context()
        owner_id = current_owner()
        if group_detail(ctx.conn, owner_id, group_id) is None:
            raise HTTPException(status_code=404, detail=GROUP_NOT_FOUND)
        group = assign_group(ctx.conn, owner_id, group_id, person_id)
        if group is None:
            raise HTTPException(status_code=404, detail=PERSON_NOT_FOUND)
        return _leaf(request, ctx, group)

    @app.post("/faces/{group_id}/person", response_class=HTMLResponse)
    def face_group_new_person(
        request: Request, group_id: int, name: str = Form(default="")
    ) -> HTMLResponse:
        ctx = context()
        try:
            group = create_person_for_group(ctx.conn, current_owner(), group_id, name)
        except PersonError as error:
            raise refuse_person(error) from error
        if group is None:
            raise HTTPException(status_code=404, detail=GROUP_NOT_FOUND)
        return _leaf(request, ctx, group)

    @app.post("/faces/face/{face_id}/release", response_class=HTMLResponse)
    def face_release(request: Request, face_id: int) -> HTMLResponse:
        """Answers the group the face left, or its new group when the old one is gone."""
        ctx = context()
        owner_id = current_owner()
        before = ctx.conn.execute(
            "SELECT f.group_id FROM faces f JOIN photos p ON p.id = f.photo_id"
            " WHERE f.id = ? AND p.owner_id = ?",
            (face_id, owner_id),
        ).fetchone()
        if before is None:
            raise HTTPException(status_code=404, detail=FACE_NOT_FOUND)
        released = release_face(ctx.conn, owner_id, face_id)
        if released is None:
            raise HTTPException(status_code=404, detail=FACE_NOT_FOUND)
        left = (
            group_detail(ctx.conn, owner_id, before["group_id"])
            if before["group_id"] is not None
            else None
        )
        return _leaf(request, ctx, left if left is not None else released)

    def _layer(request: Request, ctx: AppContext, photo_id: int) -> HTMLResponse:
        owner_id = current_owner()
        return templates.TemplateResponse(
            request,
            "_photo_faces.html",
            {
                "faces": photo_faces(ctx.conn, owner_id, photo_id),
                "people": list_people(ctx.conn, owner_id),
                "photo_id": photo_id,
                "names": people_in_photos(ctx.conn, owner_id, [photo_id]).get(photo_id, []),
            },
        )

    def _check_face(ctx: AppContext, photo_id: int, face_id: int) -> None:
        faces = photo_faces(ctx.conn, current_owner(), photo_id)
        if all(face.id != face_id for face in faces):
            raise HTTPException(status_code=404, detail=FACE_NOT_FOUND)

    @app.get("/photo/{photo_id}/faces", response_class=HTMLResponse)
    def photo_faces_layer(request: Request, photo_id: int) -> HTMLResponse:
        """The faces layer of the photo page: the show/hide button, one box per face, and
        the People line."""
        ctx = context()
        photo = ctx.conn.execute(
            "SELECT 1 FROM photos WHERE id = ? AND owner_id = ?",
            (photo_id, current_owner()),
        ).fetchone()
        if photo is None:
            raise HTTPException(status_code=404, detail=PHOTO_NOT_FOUND)
        return _layer(request, ctx, photo_id)

    @app.post("/photo/{photo_id}/faces/{face_id}/assign", response_class=HTMLResponse)
    def photo_face_assign(
        request: Request, photo_id: int, face_id: int, person_id: int = Form(default=0)
    ) -> HTMLResponse:
        """Attach the face's group to the owner's person; answers the faces layer."""
        ctx = context()
        _check_face(ctx, photo_id, face_id)
        if assign_face(ctx.conn, current_owner(), photo_id, face_id, person_id) is None:
            raise HTTPException(status_code=404, detail=PERSON_NOT_FOUND)
        return _layer(request, ctx, photo_id)

    @app.post("/photo/{photo_id}/faces/{face_id}/person", response_class=HTMLResponse)
    def photo_face_new_person(
        request: Request, photo_id: int, face_id: int, name: str = Form(default="")
    ) -> HTMLResponse:
        """Create a person for the face's group; answers the faces layer."""
        ctx = context()
        _check_face(ctx, photo_id, face_id)
        try:
            named = create_person_for_face(ctx.conn, current_owner(), photo_id, face_id, name)
        except PersonError as error:
            raise refuse_person(error) from error
        if named is None:
            raise HTTPException(status_code=404, detail=FACE_NOT_FOUND)
        return _layer(request, ctx, photo_id)

    @app.post("/faces/face/{face_id}/link")
    def face_link(face_id: int, person_id: int = Form(default=0)) -> Response:
        """Move this one face to the owner's person (the face viewer's Link)."""
        ctx = context()
        owner_id = current_owner()
        if get_person(ctx.conn, owner_id, person_id) is None:
            raise HTTPException(status_code=404, detail=PERSON_NOT_FOUND)
        if link_face(ctx.conn, owner_id, face_id, person_id) is None:
            raise HTTPException(status_code=404, detail=FACE_NOT_FOUND)
        return Response(status_code=204)

    @app.post("/faces/face/{face_id}/delete")
    def face_delete(face_id: int) -> Response:
        """Delete face: hide the face for good (the face viewer's Delete face)."""
        if not dismiss_face(context().conn, current_owner(), face_id):
            raise HTTPException(status_code=404, detail=FACE_NOT_FOUND)
        return Response(status_code=204)

    @app.post("/faces/{group_id}/unassign", response_class=HTMLResponse)
    def face_group_unassign(request: Request, group_id: int) -> HTMLResponse:
        ctx = context()
        group = unassign_group(ctx.conn, current_owner(), group_id)
        if group is None:
            raise HTTPException(status_code=404, detail=GROUP_NOT_FOUND)
        return _leaf(request, ctx, group)
