"""Tests for Phase D (Digital Twin) and Phase E (AI Maintenance Copilot)."""

from __future__ import annotations

from pathlib import Path

from src.copilot import MaintenanceCopilotService
from src.db import init_db
from src.db.database import SessionLocal
from src.simulation import DigitalTwinSimulator
from src.tickets import create_ticket


def test_copilot_rag_retrieval_and_offline_fallback(tmp_path: Path) -> None:
    db_path = tmp_path / "test_copilot.db"
    init_db(f"sqlite:///{db_path.as_posix()}")
    db = SessionLocal()
    try:
        create_ticket(
            db=db,
            engine_id=31,
            title="Inspect Engine 31 LPT outlet",
            description="High risk detected at cycle 190.",
            requires_approval=True,
        )
        copilot = MaintenanceCopilotService()
        res = copilot.chat(
            db=db,
            message="Why is Engine 31 flagged and what is the difference between failure probability and RUL?",
            session_id="test-sess",
        )
        assert res["engine_id"] == 31
        assert res["provider"] == "local_rag_fallback"
        assert "Engine 31" in res["answer"]
        assert "decision support only" in res["safety_notice"].lower()
        assert len(res["citations"]) >= 1
    finally:
        db.close()


def test_digital_twin_simulation_lifecycle(tmp_path: Path) -> None:
    raw_dir = Path("data/raw")
    if not (raw_dir / "test_FD001.txt").exists():
        return  # Skip gracefully if raw data was not downloaded yet

    db_path = tmp_path / "test_twin.db"
    init_db(f"sqlite:///{db_path.as_posix()}")
    db = SessionLocal()
    try:
        sim = DigitalTwinSimulator(raw_dir=raw_dir)
        engines = sim.list_available_engines()
        assert 31 in engines

        started = sim.start_session(db=db, engine_id=31, scenario_name="historical_replay")
        sid = started["session_id"]
        assert started["engine_id"] == 31
        assert started["current_cycle"] >= 1

        stepped = sim.step_session(db=db, session_id=sid, step_size=5)
        assert stepped["current_cycle"] > started["current_cycle"]
        assert len(stepped["timeline"]) == 2

        paused = sim.set_status(db=db, session_id=sid, status="PAUSED")
        assert paused["status"] == "PAUSED"
        resumed = sim.set_status(db=db, session_id=sid, status="RUNNING")
        assert resumed["status"] == "RUNNING"

        reset = sim.reset_session(db=db, session_id=sid)
        assert reset["status"] == "RESET"
    finally:
        db.close()


def test_digital_twin_persists_predictions_and_logs(tmp_path: Path) -> None:
    raw_dir = Path("data/raw")
    model_dir = Path("models")
    if not (raw_dir / "test_FD001.txt").exists() or not (model_dir / "champion_bundle.joblib").exists():
        return

    from src.anomaly import AnomalyDetectionService
    from src.db import AnomalyEventRecord, EngineRecord, PredictionRecord, RULPredictionRecord
    from src.inference import PredictiveMaintenanceService
    from src.monitoring import PredictionLogger
    from src.rul import RULPredictionService

    db_path = tmp_path / "test_twin_persist.db"
    log_path = tmp_path / "predictions.jsonl"
    init_db(f"sqlite:///{db_path.as_posix()}")

    pred_svc = PredictiveMaintenanceService(model_dir=model_dir)
    rul_svc = RULPredictionService(model_dir=model_dir)
    anom_svc = AnomalyDetectionService(model_dir=model_dir)
    pred_svc.load()
    rul_svc.load()
    anom_svc.load()
    logger = PredictionLogger(log_path=log_path)

    db = SessionLocal()
    try:
        sim = DigitalTwinSimulator(
            raw_dir=raw_dir,
            predictor=pred_svc,
            rul_service=rul_svc,
            anomaly_service=anom_svc,
            pred_logger=logger,
        )
        started = sim.start_session(db=db, engine_id=31, scenario_name="historical_replay")
        sim.step_session(db=db, session_id=started["session_id"], step_size=5)

        assert db.query(EngineRecord).filter(EngineRecord.unit_id == 31).first() is not None
        preds = db.query(PredictionRecord).filter(PredictionRecord.unit_id == 31).all()
        assert len(preds) == 2
        assert all(p.source == "digital_twin" and p.session_id == started["session_id"] for p in preds)
        ruls = db.query(RULPredictionRecord).filter(RULPredictionRecord.engine_id == 31).all()
        assert len(ruls) == 2
        assert all(r.source == "digital_twin" and r.session_id == started["session_id"] for r in ruls)
        anoms = db.query(AnomalyEventRecord).filter(AnomalyEventRecord.engine_id == 31).all()
        assert len(anoms) == 2
        assert all(a.source == "digital_twin" and a.session_id == started["session_id"] for a in anoms)
        logged = logger.read_all()
        assert len(logged) == 2
        assert all(r["unit_id"] == 31 for r in logged)
    finally:
        db.close()
