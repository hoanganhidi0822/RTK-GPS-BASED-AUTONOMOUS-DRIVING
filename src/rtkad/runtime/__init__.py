"""Runtime: message passing (:mod:`.bus`), module lifecycle (:mod:`.module`) and executors
(:mod:`.executor`). Modules never share mutable state; they exchange immutable messages
through the bus, and the executor decides which thread runs them."""
