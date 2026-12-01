from glucoloop.db import DB


def make(tmp_path):
    db = DB(f"sqlite:///{tmp_path}/t.db")
    db.init()
    return db


def test_init_is_repeatable_and_insert_returns_ids(tmp_path):
    db = make(tmp_path); db.init()
    row = dict(ts="t", run_name="r", model="m", dataset="d", config="{}")
    assert db.insert("eval_runs", row) == 1
    assert db.insert("eval_runs", row) == 2


def test_readings_upsert_ignores_duplicates(tmp_path):
    db = make(tmp_path)
    sql = ("INSERT INTO glucose_readings (patient_id, ts, glucose_mgdl) VALUES (?, ?, ?) "
           "ON CONFLICT (patient_id, ts) DO NOTHING")
    db.executemany(sql, [("p01", "a", 100.0), ("p01", "a", 100.0), ("p01", "b", None)])
    assert db.query("SELECT COUNT(*) FROM glucose_readings")[0][0] == 2
