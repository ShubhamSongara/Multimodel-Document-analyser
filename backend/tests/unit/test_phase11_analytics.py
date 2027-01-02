"""Unit tests for Phase 11 Data Loading, Classification, Pandas Engine, Safety, and Charts."""

import uuid
from pathlib import Path

import pytest
from openpyxl import Workbook
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.analytics import (
    AggregationFunction,
    AggregationSpec,
    AnalyticalOperationType,
    AnalyticalPlan,
    AnalyticsValidationError,
    ChartSpecGenerator,
    ChartType,
    DateGranularity,
    FilterCondition,
    FilterOperator,
    PandasAnalyticalEngine,
    QueryClassifier,
    QueryRouteType,
    SortDirection,
    SortSpec,
    SpreadsheetDataLoader,
    WorkspaceDocInfo,
)
from app.core.config import get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import ResourceNotFoundError
from app.database.base import Base
from app.models import Document, User, Workspace
from app.services.storage_service import StorageService


@pytest.fixture
def loader_env(tmp_path: Path):
    db_file = tmp_path / "p11_unit.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    settings = get_settings().model_copy(update={"STORAGE_ROOT": tmp_path / "storage"})
    storage = StorageService(settings=settings)
    (tmp_path / "storage" / "documents").mkdir(parents=True, exist_ok=True)
    try:
        yield SessionLocal, settings, storage, tmp_path
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


def _seed_user_ws(db: Session) -> tuple[User, User, Workspace]:
    u1 = User(
        id=uuid.uuid4(),
        email="u1@example.com",
        full_name="User One",
        hashed_password="h1",
        is_active=True,
    )
    u2 = User(
        id=uuid.uuid4(),
        email="u2@example.com",
        full_name="User Two",
        hashed_password="h2",
        is_active=True,
    )
    db.add_all([u1, u2])
    db.flush()
    ws = Workspace(id=uuid.uuid4(), user_id=u1.id, name="Analytics WS")
    db.add(ws)
    db.flush()
    return u1, u2, ws


def _save_doc(
    db: Session,
    storage: StorageService,
    user: User,
    ws: Workspace,
    src_path: Path,
    orig_name: str,
    ext: str,
    mime: str,
) -> Document:
    size = src_path.stat().st_size
    stored = storage.store_staged_file(src_path, ext)
    doc = Document(
        id=uuid.uuid4(),
        workspace_id=ws.id,
        user_id=user.id,
        original_filename=orig_name,
        stored_filename=stored.stored_filename,
        file_extension=ext,
        mime_type=mime,
        file_size_bytes=size,
        storage_path=stored.storage_key,
        status=DocumentStatus.COMPLETED,
    )
    db.add(doc)
    db.commit()
    return doc


def test_xlsx_loader_multiple_sheets_source_rows_and_duplicates(loader_env) -> None:
    SessionLocal, settings, storage, tmp_path = loader_env
    xlsx_file = tmp_path / "sales.xlsx"
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Quarterly Sales"
    # Blank row 1 -> header at row 2 -> blank row 3 -> data at rows 4, 5, 6
    ws1.append([])
    ws1.append(["Region", "Revenue", "Revenue", "SaleDate", "Active"])
    ws1.append([])
    ws1.append(["West", "₹52,000", 10, "2026-01-15", "yes"])
    ws1.append(["East", "40000", 20, "2026-02-10", "no"])
    ws1.append(["West", None, 30, "2026-02-20", "yes"])

    ws2 = wb.create_sheet("EmptySheet")
    assert ws2.title == "EmptySheet"
    wb.save(xlsx_file)

    with SessionLocal() as db:
        u1, u2, ws = _seed_user_ws(db)
        doc = _save_doc(
            db,
            storage,
            u1,
            ws,
            xlsx_file,
            "sales.xlsx",
            ".xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        loader = SpreadsheetDataLoader(db, storage_service=storage, settings=settings)

        loaded = loader.load_document(
            user_id=u1.id, workspace_id=ws.id, document_id=doc.id, sheet_name="Quarterly Sales"
        )
        assert loaded.schema.total_rows == 3
        assert loaded.schema.sheet_name == "Quarterly Sales"
        assert loaded.schema.available_sheets == ["Quarterly Sales", "EmptySheet"]
        assert "Revenue" in loaded.schema.numeric_columns
        assert "Revenue (2)" in loaded.schema.numeric_columns
        assert "SaleDate" in loaded.schema.datetime_columns
        assert "Active" in loaded.schema.boolean_columns
        assert loaded.df["__source_row__"].tolist() == [4, 5, 6]
        assert loaded.schema.columns[1].missing_count == 1

        # Empty sheet error
        with pytest.raises(AnalyticsValidationError, match="empty"):
            loader.load_document(
                user_id=u1.id, workspace_id=ws.id, document_id=doc.id, sheet_name="EmptySheet"
            )

        # Cross-user access blocked
        with pytest.raises(ResourceNotFoundError):
            loader.load_document(user_id=u2.id, workspace_id=ws.id, document_id=doc.id)


def test_csv_loader_encoding_delimiters_and_empty_handling(loader_env) -> None:
    SessionLocal, settings, storage, tmp_path = loader_env
    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text(
        "region;amount;date\nNorth;100.5;2026-01-01\nSouth;250.0;2026-02-01\n", encoding="utf-8"
    )

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")

    with SessionLocal() as db:
        u1, _, ws = _seed_user_ws(db)
        doc = _save_doc(db, storage, u1, ws, csv_file, "metrics.csv", ".csv", "text/csv")
        empty_doc = _save_doc(db, storage, u1, ws, empty_csv, "empty.csv", ".csv", "text/csv")
        loader = SpreadsheetDataLoader(db, storage_service=storage, settings=settings)

        loaded = loader.load_document(user_id=u1.id, workspace_id=ws.id, document_id=doc.id)
        assert loaded.schema.delimiter == ";"
        assert loaded.schema.total_rows == 2
        assert loaded.df["__source_row__"].tolist() == [1, 2]

        with pytest.raises(AnalyticsValidationError, match="empty"):
            loader.load_document(user_id=u1.id, workspace_id=ws.id, document_id=empty_doc.id)


def test_query_classifier_routes_all_four_categories() -> None:
    clf = QueryClassifier()
    docs = [
        WorkspaceDocInfo(id=uuid.uuid4(), original_filename="sales.xlsx", file_extension=".xlsx"),
        WorkspaceDocInfo(id=uuid.uuid4(), original_filename="budget.csv", file_extension=".csv"),
        WorkspaceDocInfo(
            id=uuid.uuid4(), original_filename="annual_report.pdf", file_extension=".pdf"
        ),
    ]

    r_doc = clf.classify(
        question="What does this report say about revenue?", workspace_documents=docs
    )
    assert r_doc.route == QueryRouteType.DOCUMENT_QUERY

    r_ana = clf.classify(
        question="What is the total revenue in sales.xlsx?", workspace_documents=docs
    )
    assert r_ana.route == QueryRouteType.DATA_ANALYSIS_QUERY
    assert r_ana.target_document_ids == [docs[0].id]

    r_mix = clf.classify(
        question="Compare the revenue in sales.xlsx with the annual report.",
        workspace_documents=docs,
    )
    assert r_mix.route == QueryRouteType.MIXED_QUERY

    r_amb = clf.classify(question="What is the total revenue?", workspace_documents=docs)
    assert r_amb.route == QueryRouteType.AMBIGUOUS_QUERY
    assert r_amb.clarification_prompt is not None


def test_pandas_engine_all_operations_safety_and_charts(loader_env) -> None:
    SessionLocal, settings, storage, tmp_path = loader_env
    csv_file = tmp_path / "orders.csv"
    csv_file.write_text(
        "region,category,revenue,order_date\n"
        "West,Software,1000,2026-01-10\n"
        "West,Hardware,500,2026-01-20\n"
        "East,Software,2000,2026-02-05\n"
        "North,Services,,2026-02-15\n",
        encoding="utf-8",
    )

    with SessionLocal() as db:
        u1, _, ws = _seed_user_ws(db)
        doc = _save_doc(db, storage, u1, ws, csv_file, "orders.csv", ".csv", "text/csv")
        loader = SpreadsheetDataLoader(db, storage_service=storage, settings=settings)
        loaded = loader.load_document(user_id=u1.id, workspace_id=ws.id, document_id=doc.id)
        engine = PandasAnalyticalEngine(settings=settings)
        charts = ChartSpecGenerator(settings=settings)

        # 1. Group aggregate (sum + mean) + chart
        grp_res = engine.execute(
            dataset=loaded,
            question="Total and average revenue by region",
            plan=AnalyticalPlan(
                operation=AnalyticalOperationType.GROUP_AGGREGATE,
                group_by=["region"],
                aggregations=[
                    AggregationSpec(
                        column="revenue", function=AggregationFunction.SUM, alias="sum_rev"
                    ),
                    AggregationSpec(
                        column="revenue", function=AggregationFunction.MEAN, alias="mean_rev"
                    ),
                ],
                sort_by=[SortSpec(column="sum_rev", direction=SortDirection.DESC)],
            ),
        )
        assert grp_res.rows[0]["region"] == "East"
        assert grp_res.rows[0]["sum_rev"] == 2000.0
        assert grp_res.explanation.records_considered == 4
        bar_chart = charts.generate(result=grp_res, question="bar chart of revenue by region")
        assert bar_chart is not None
        assert bar_chart.chart_type == ChartType.BAR

        # 2. Percentage of total + pie chart
        pct_res = engine.execute(
            dataset=loaded,
            question="Percentage of total revenue by region",
            plan=AnalyticalPlan(
                operation=AnalyticalOperationType.PERCENTAGE_OF_TOTAL,
                group_by=["region"],
                value_column="revenue",
            ),
        )
        assert round(sum(r["percentage_of_total"] for r in pct_res.rows), 2) == 100.0
        pie_chart = charts.generate(result=pct_res, question="pie chart of revenue share")
        assert pie_chart is not None
        assert pie_chart.chart_type == ChartType.PIE

        # 3. Date analysis (monthly) + line chart
        date_res = engine.execute(
            dataset=loaded,
            question="Monthly revenue trend",
            plan=AnalyticalPlan(
                operation=AnalyticalOperationType.DATE_ANALYSIS,
                date_column="order_date",
                date_granularity=DateGranularity.MONTH,
                aggregations=[AggregationSpec(column="revenue", function=AggregationFunction.SUM)],
            ),
        )
        assert [r["period"] for r in date_res.rows] == ["2026-01", "2026-02"]
        line_chart = charts.generate(result=date_res, question="line chart monthly trend")
        assert line_chart is not None
        assert line_chart.chart_type == ChartType.LINE

        # 4. Descriptive stats
        stats_res = engine.execute(
            dataset=loaded,
            question="Descriptive statistics for revenue",
            plan=AnalyticalPlan(
                operation=AnalyticalOperationType.DESCRIPTIVE_STATS,
                value_column="revenue",
            ),
        )
        assert stats_res.rows[0]["count"] == 3
        assert stats_res.rows[0]["missing"] == 1
        assert stats_res.rows[0]["median"] == 1000.0

        # 5. Filter + source row preservation
        flt_res = engine.execute(
            dataset=loaded,
            question="Filter West region",
            plan=AnalyticalPlan(
                operation=AnalyticalOperationType.FILTER,
                filters=[
                    FilterCondition(column="region", operator=FilterOperator.EQ, value="West")
                ],
            ),
        )
        assert flt_res.source_references.row_numbers == [1, 2]

        # 6. Safety: unknown column & invalid type rejected
        with pytest.raises(AnalyticsValidationError, match="does not exist"):
            engine.execute(
                dataset=loaded,
                question="Sum nonexistent",
                plan=AnalyticalPlan(
                    operation=AnalyticalOperationType.AGGREGATE,
                    aggregations=[
                        AggregationSpec(column="nonexistent", function=AggregationFunction.SUM)
                    ],
                ),
            )
        with pytest.raises(AnalyticsValidationError, match="requires a numeric column"):
            engine.execute(
                dataset=loaded,
                question="Sum region",
                plan=AnalyticalPlan(
                    operation=AnalyticalOperationType.AGGREGATE,
                    aggregations=[
                        AggregationSpec(column="region", function=AggregationFunction.SUM)
                    ],
                ),
            )
