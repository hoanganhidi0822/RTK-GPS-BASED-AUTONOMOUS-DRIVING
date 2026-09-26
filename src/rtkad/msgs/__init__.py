"""Typed, immutable messages exchanged between modules.

Rules:

* Messages are frozen dataclasses. Numpy arrays inside messages are made read-only with
  :func:`rtkad.msgs.base.frozen_array`, so a message can be shared between threads without
  copying or locking.
* Every message that refers to a point in time has a :class:`~rtkad.msgs.base.Header`
  with the *monotonic* stamp of the underlying measurement and the frame of its geometry.
* Units are SI (m, s, rad, m/s) unless the field name carries an explicit unit suffix
  (``_deg``, ``_kmh``, ``_px``) — those only appear at hardware boundaries.
"""
