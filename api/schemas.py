"""
Pydantic schemas for request and response validation
"""
from pydantic import BaseModel, Field
from typing import List
from enum import Enum


# Enums untuk validasi kategori
class JobType(str, Enum):
    admin = "admin"
    blue_collar = "blue-collar"
    entrepreneur = "entrepreneur"
    housemaid = "housemaid"
    management = "management"
    retired = "retired"
    self_employed = "self-employed"
    services = "services"
    student = "student"
    technician = "technician"
    unemployed = "unemployed"
    unknown = "unknown"


class MaritalStatus(str, Enum):
    divorced = "divorced"
    married = "married"
    single = "single"
    unknown = "unknown"


class Education(str, Enum):
    basic_4y = "basic.4y"
    basic_6y = "basic.6y"
    basic_9y = "basic.9y"
    high_school = "high.school"
    illiterate = "illiterate"
    professional_course = "professional.course"
    university_degree = "university.degree"
    unknown = "unknown"


class DefaultStatus(str, Enum):
    no = "no"
    yes = "yes"
    unknown = "unknown"


class ContactType(str, Enum):
    cellular = "cellular"
    telephone = "telephone"


class Month(str, Enum):
    mar = "mar"
    apr = "apr"
    may = "may"
    jun = "jun"
    jul = "jul"
    aug = "aug"
    sep = "sep"
    oct = "oct"
    nov = "nov"
    dec = "dec"


class DayOfWeek(str, Enum):
    mon = "mon"
    tue = "tue"
    wed = "wed"
    thu = "thu"
    fri = "fri"


class POutcome(str, Enum):
    failure = "failure"
    nonexistent = "nonexistent"
    success = "success"


# Request schema untuk single prediction
class CustomerData(BaseModel):
    """Data nasabah untuk prediksi lead scoring"""
    
    # Demographic information
    age: int = Field(..., ge=18, le=100, description="Usia nasabah (18-100)")
    job: JobType = Field(..., description="Jenis pekerjaan")
    marital: MaritalStatus = Field(..., description="Status pernikahan")
    education: Education = Field(..., description="Tingkat pendidikan")
    
    # Financial information
    default: DefaultStatus = Field(..., description="Apakah pernah kredit macet?")
    housing: str = Field(..., pattern="^(yes|no)$", description="Apakah punya pinjaman rumah?")
    loan: str = Field(..., pattern="^(yes|no)$", description="Apakah punya pinjaman pribadi?")
    
    # Campaign information
    contact: ContactType = Field(..., description="Tipe kontak komunikasi")
    month: Month = Field(..., description="Bulan terakhir kontak")
    day_of_week: DayOfWeek = Field(..., description="Hari terakhir kontak")
    duration: int = Field(..., ge=0, description="Durasi kontak terakhir (detik)")
    campaign: int = Field(..., ge=1, description="Jumlah kontak selama campaign ini")
    pdays: int = Field(..., ge=0, description="Hari sejak kontak terakhir dari campaign sebelumnya")
    previous: int = Field(..., ge=0, description="Jumlah kontak sebelum campaign ini")
    poutcome: POutcome = Field(..., description="Hasil campaign sebelumnya")
    
    # Social and economic context attributes
    emp_var_rate: float = Field(..., alias="emp.var.rate", description="Employment variation rate")
    cons_price_idx: float = Field(..., alias="cons.price.idx", description="Consumer price index")
    cons_conf_idx: float = Field(..., alias="cons.conf.idx", description="Consumer confidence index")
    euribor3m: float = Field(..., description="Euribor 3 month rate")
    nr_employed: float = Field(..., alias="nr.employed", description="Number of employees")
    
    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "age": 56,
                "job": "housemaid",
                "marital": "married",
                "education": "basic.4y",
                "default": "no",
                "housing": "no",
                "loan": "no",
                "contact": "telephone",
                "month": "may",
                "day_of_week": "mon",
                "duration": 261,
                "campaign": 1,
                "pdays": 999,
                "previous": 0,
                "poutcome": "nonexistent",
                "emp.var.rate": 1.1,
                "cons.price.idx": 93.994,
                "cons.conf.idx": -36.4,
                "euribor3m": 4.857,
                "nr.employed": 5191.0
            }
        }


# Request schema untuk batch prediction
class BatchCustomerData(BaseModel):
    """Batch data nasabah untuk prediksi massal"""
    customers: List[CustomerData] = Field(..., min_length=1, max_length=1000)
    
    class Config:
        json_schema_extra = {
            "example": {
                "customers": [
                    {
                        "age": 56,
                        "job": "housemaid",
                        "marital": "married",
                        "education": "basic.4y",
                        "default": "no",
                        "housing": "no",
                        "loan": "no",
                        "contact": "telephone",
                        "month": "may",
                        "day_of_week": "mon",
                        "duration": 261,
                        "campaign": 1,
                        "pdays": 999,
                        "previous": 0,
                        "poutcome": "nonexistent",
                        "emp.var.rate": 1.1,
                        "cons.price.idx": 93.994,
                        "cons.conf.idx": -36.4,
                        "euribor3m": 4.857,
                        "nr.employed": 5191.0
                    }
                ]
            }
        }


# Response schema untuk single prediction
class PredictionResponse(BaseModel):
    """Response untuk single prediction"""
    lead_score: float = Field(..., ge=0.0, le=1.0, description="Probabilitas deposit (0-1)")
    prediction: int = Field(..., description="Prediksi kelas (0=No Deposit, 1=Deposit)")
    confidence: str = Field(..., description="Tingkat kepercayaan (Low/Medium/High)")
    recommendation: str = Field(..., description="Rekomendasi untuk sales")
    
    class Config:
        json_schema_extra = {
            "example": {
                "lead_score": 0.8524,
                "prediction": 1,
                "confidence": "High",
                "recommendation": "High priority - Contact immediately"
            }
        }


# Response schema untuk batch prediction
class BatchPredictionResponse(BaseModel):
    """Response untuk batch prediction"""
    predictions: List[PredictionResponse]
    total_customers: int
    high_priority_count: int = Field(..., description="Jumlah leads dengan confidence High")
    average_score: float = Field(..., description="Rata-rata lead score")
    
    class Config:
        json_schema_extra = {
            "example": {
                "predictions": [
                    {
                        "lead_score": 0.8524,
                        "prediction": 1,
                        "confidence": "High",
                        "recommendation": "High priority - Contact immediately"
                    }
                ],
                "total_customers": 1,
                "high_priority_count": 1,
                "average_score": 0.8524
            }
        }


# Health check response
class HealthResponse(BaseModel):
    """Response untuk health check"""
    status: str
    model_loaded: bool
    preprocessor_loaded: bool
    model_type: str
    n_features: int
