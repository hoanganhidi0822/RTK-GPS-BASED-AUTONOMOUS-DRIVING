"""Hardware drivers. The only package that touches serial ports and cameras.

Protocol logic (NMEA parsing, STM32 framing) is pure and unit tested; the I/O loops are
:class:`~rtkad.runtime.module.Service` s running in their own threads with reconnection
and exponential back-off, so a blocking read can never stall the control loop."""
