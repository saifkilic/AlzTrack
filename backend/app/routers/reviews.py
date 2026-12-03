from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Prediction, Review, User, Visit, VisitStatus
from ..db.session import get_session
from ..schemas.reviews import ReviewCreate
from ..schemas.visits import ReviewOut
from .auth import get_current_user

router = APIRouter(tags=["reviews"])

# The prediction stays provisional until review; the decision is what makes it final.
REVIEW_TO_STATUS = {"agree": "approved", "disagree": "changed", "uncertain": "flagged"}


def _ready_visit(session: Session, visit_id: int) -> Visit:
    visit = session.get(Visit, visit_id)
    if visit is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "visit not found")
    if visit.status != VisitStatus.ready.value:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"visit is {visit.status}; only a scored visit can be reviewed")
    return visit


@router.post("/visits/{visit_id}/review", response_model=ReviewOut, status_code=status.HTTP_201_CREATED)
def create_review(visit_id: int, payload: ReviewCreate, session: Session = Depends(get_session),
                  user: User = Depends(get_current_user)) -> Review:
    visit = _ready_visit(session, visit_id)
    review = Review(visit_id=visit_id, clinician_id=user.id, decision=payload.decision, notes=payload.notes)
    session.add(review)
    prediction = session.scalars(select(Prediction).where(Prediction.visit_id == visit_id)).first()
    if prediction is not None:
        prediction.review_status = REVIEW_TO_STATUS[payload.decision]
    session.commit()
    session.refresh(review)
    return review


@router.get("/visits/{visit_id}/reviews", response_model=list[ReviewOut])
def list_reviews(visit_id: int, session: Session = Depends(get_session),
                 _: User = Depends(get_current_user)) -> list[Review]:
    if session.get(Visit, visit_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "visit not found")
    return list(session.scalars(select(Review).where(Review.visit_id == visit_id).order_by(Review.created_at)).all())
