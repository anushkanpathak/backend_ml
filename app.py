from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests



app = FastAPI()

COMPLAINT_API = "https://complaint-ml-fastapi.onrender.com/predict-complaint"
ATTENDANCE_API = "https://attendance-ml-api-4.onrender.com/predict-attendance"
PLACEMENT_API = "https://placement-ml-model.onrender.com/predict-placement"

# -------------------------
# INPUT SCHEMAS
# -------------------------
class ComplaintRequest(BaseModel):
    complaint_text: str


class AttendanceRequest(BaseModel):
    overall_att: float
    last7: float
    last30: float
    streak: int
    trend: float


class PlacementRequest(BaseModel):
    cgpa: float
    backlogs: int
    attendance: int
    technical_skills: dict
    profile_strength: dict


# -------------------------
# COMPLAINT ENDPOINT
# -------------------------

@app.get("/")
def health():
    return {"status": "Backend running"}



@app.post("/api/complaint")
def complaint_predict(data: ComplaintRequest):
    try:
        response = requests.post(
            COMPLAINT_API,
             json={"complaint_text": data.complaint_text},
            timeout=20
        )
        print("STATUS:", response.status_code)
        print("TEXT:", response.text)

        return response.json()

    except Exception as e:
        print("ERROR:", e)
        raise HTTPException(
            status_code=500,
            detail="Complaint ML service unavailable"
        )

# -------------------------
# ATTENDANCE ENDPOINT
# -------------------------
@app.post("/api/attendance")
def attendance_predict(data: AttendanceRequest):
    try:
        response = requests.post(ATTENDANCE_API, json=data.dict())
        return response.json()
    except Exception:
        raise HTTPException(status_code=500, detail="Attendance ML service unavailable")


# -------------------------
# PLACEMENT ENDPOINT
# -------------------------


@app.post("/api/placement")
def placement_predict(data: PlacementRequest):
    try:
        response = requests.post(
            PLACEMENT_API,
            json=data.dict(),
            timeout=20
        )

        if response.status_code != 200:
            raise HTTPException(
                status_code=500,
                detail="Placement ML service error"
            )

        return response.json()

    except Exception as e:
        print("PLACEMENT ERROR:", e)
        raise HTTPException(
            status_code=500,
            detail="Placement ML service unavailable"
        )
