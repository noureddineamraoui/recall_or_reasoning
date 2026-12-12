# Sensor tables

One file per home, `<home>_sensors.csv`, columns `sensor,type,room,item`, one row per sensor that produces ON/OFF
events. `scripts/build_casas.py` writes a template with the sensors found in the data; fill `room` and `item`
**from the CASAS floor plan of that home** (in the dataset download) and commit the file here.

- `room`: the room the floor plan puts the sensor in (e.g. `kitchen`, `master bedroom`).
- `item`: what the sensor watches: the furniture or area for a motion sensor (`bed`, `couch`, `kitchen area`,
  `hallway`), the door or cabinet for a door sensor (`front door`, `garage door`).

E-ADLLM's prompt shows these words to the model, so they decide what the model can know. Keep them plain and close to
the floor plan's own labels. `<home>_sensor_hints.csv` (in the build folder) lists the activities during which each
sensor fires most: use it only to catch a typo, never to choose a room, which would put label information into a
zero-shot prompt. Phase 2 replaces these words (rung L3), so record any doubt in a `notes` column.
