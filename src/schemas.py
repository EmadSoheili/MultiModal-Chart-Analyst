# Here I have defined the schema for the data that will be extracted from the images and the overall analysis results.
# This schema will be used to validate and structure the data before it is sent to the analyst for review.


from typing import List, Optional, Literal          # To define types for the schema
from pydantic import BaseModel, Field               # To define the schema models using Pydantic


# Define the structure for a single data item extracted from the image
class MetricPoint(BaseModel):
    label: str = Field(description="Name or label of the extracted data point.")
    value: str = Field(description="Raw string value as shown in the image.")
    numeric_value: Optional[float] = Field(None, description="Parsed number if available.")
    unit: Optional[str] = Field(None, description="Unit sich as %, USD, ms, or count.")


# Define the structure for the overall image extraction result
class ImageExtraction(BaseModel):
    image_index: int = Field(description="Index of the image in the upload batch.")
    filename: str = Field(description="Original uploaded filename of the image.")
    image_title: str = Field(description="Title or main topic of the image.")
    image_type: str = Field(description="Type of image, e.g., line chart, bar chart, dashboard, table, etc")
    metrics: List[MetricPoint] = Field(default_factory=list, description="Extracted metrics from this image.")
    observed_trends: List[str] = Field(default_factory=list, description="Notable trends or pattern seen.")
    extraction_confidence: float = Field(description="Confidence score from 0.0 to 1.0")
    ambiguities: List[str] = Field(default_factory=list, description="Unclear labels, cutoffs, or reading issues.")


# Define the structure for an anomaly flag detected in the image
class AnomalyFlag(BaseModel):
    source_image: str = Field(description="Filename where the annomaly appeared.")
    metric_label: str = Field(description="Metric showing unusual behavior.")
    issue_description: str = Field(description="Why this looks anomalous.")
    severity: Literal["low", "medium", "high"] = Field(description="Annomaly severity level.")


# Define the structure for the overall analyst output after processing all images
class AnalystOutput(BaseModel):
    cross_image_comparisons: List[str] = Field(description="Comparisons across the uploaded images.")
    calculated_deltas: List[str] = Field(description="Differences or percentage changes across images.")
    anomalies: List[AnomalyFlag] = Field(default_factory=list, description="Flagged anomalies across images.")
    requires_human_review: bool = Field(description="True if human review is needed before final report.")
    review_reasons: Optional[str] = Field(None, description="Reasons for trigerring human review.")


# Define the structure for the executive summary of the analysis
class ExecutiveSummary(BaseModel):
    headline: str = Field(description="Main summary headline")
    key_takeaways: List[str] = Field(description="Primary findings")
    risks_and_anomalies: List[str] = Field(description="Key risks or flagged anomalies")
    recommended_actions: List[str] = Field(description="Suggested next steps")