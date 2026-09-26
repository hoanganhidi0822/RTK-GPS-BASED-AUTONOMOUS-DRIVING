"""Model adapters (torch / ultralytics / transformers are imported lazily).

Each adapter loads its weights once, runs on an explicitly selected device, supports
warm-up and reports :class:`~rtkad.msgs.perception.ModelDiagnostics`. The prototype loaded
all models at *import time*, parsed ``sys.argv`` inside the perception module, forced
``map_location='cuda'`` and ``autocast('cuda')`` (crashing on CPU-only machines)."""
