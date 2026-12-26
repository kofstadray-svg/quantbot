"""Best-effort append-only worker telemetry; never changes trading decisions."""
import datetime, json, os, sys
from pathlib import Path

def event(worker, kind, **fields):
    try:
        now=datetime.datetime.now(datetime.timezone.utc)
        folder=Path(__file__).resolve().parents[1]/"logs"/worker
        folder.mkdir(parents=True, exist_ok=True)
        record=dict(at=now.isoformat(),worker=worker,event=kind,pid=os.getpid(),**fields)
        with (folder/(now.date().isoformat()+".jsonl")).open("a",encoding="utf-8") as f:
            f.write(json.dumps(record,default=str)+"\n")
    except Exception:
        if sys.stderr is not None:
            print("Worker telemetry write failed",file=sys.stderr)

def run(worker, main):
    event(worker,"START")
    try:
        result=main()
    except BaseException as exc:
        event(worker,"EXCEPTION",error_type=type(exc).__name__)
        raise
    event(worker,"EXIT",return_code=result)
    return result
