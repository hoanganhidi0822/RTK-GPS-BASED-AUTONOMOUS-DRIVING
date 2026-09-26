"""Camera perception.

Layers (downstream modules only ever see :class:`~rtkad.msgs.perception.PerceptionResult`):

* adapters (:mod:`.adapters`) own model lifecycle (lazy import, load, device, warm-up,
  diagnostics) and convert network outputs into *raw model outputs*
  (:mod:`.interfaces`: ``Detections2D``, ``DepthMap``, ``SegmentationMask``);
* post-processing (:mod:`.postprocess`, :mod:`.road_following`) is pure numpy and turns raw
  outputs into metric objects in ``BASE_LINK`` and a road-following measurement;
* :mod:`.scheduler` decides which model runs on which frame;
* :mod:`.pipeline` combines them; :mod:`.service` runs the pipeline in its own thread.
"""
