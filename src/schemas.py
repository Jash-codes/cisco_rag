from typing import List, Optional

from pydantic import BaseModel, Field


class FiscalHighlight(BaseModel):
    """Structured financial and strategic summary for a single fiscal year."""

    fiscal_year: int = Field(
        description="The fiscal year of the report (2021, 2022, 2023, 2024, or 2025)."
    )

    total_revenue_musd: Optional[float] = Field(
        default=None,
        description="Total revenue in millions of USD (e.g., 56998.0 for $56,998 million).",
    )

    product_revenue_musd: Optional[float] = Field(
        default=None,
        description="Product revenue in millions of USD.",
    )

    services_revenue_musd: Optional[float] = Field(
        default=None,
        description="Services revenue in millions of USD.",
    )

    operating_income_musd: Optional[float] = Field(
        default=None,
        description="GAAP operating income in millions of USD.",
    )

    net_income_musd: Optional[float] = Field(
        default=None,
        description="GAAP net income in millions of USD.",
    )

    key_growth_driver: str = Field(
        description="Primary business, segment, or acquisition driving performance."
    )

    ai_or_cloud_strategy: str = Field(
        description="Concise 1-2 sentence summary of AI, software, or cloud strategy."
    )

    major_event_or_acquisition: Optional[str] = Field(
        default=None,
        description="Notable acquisition, supply-chain event, or restructuring mentioned.",
    )


class RiskItem(BaseModel):
    """A single structured business or operational risk extracted from Item 1A."""

    risk_category: str = Field(
        description="Category such as Cybersecurity, Supply Chain, AI/Competition, Macroeconomic, or Integration."
    )

    risk_title: str = Field(
        description="Short 4-8 word title summarizing the risk."
    )

    impact_summary: str = Field(
        description="1-2 sentence explanation of how this risk impacts Cisco's business or financials."
    )

    cited_year_and_page: str = Field(
        description="Fiscal year and page number(s) from the source context (e.g., 'FY2025, Page 18')."
    )


class RiskRegister(BaseModel):
    """Container holding a list of extracted RiskItem objects."""

    risks: List[RiskItem] = Field(
        description="List of top structured business risks extracted from the retrieved context."
    )