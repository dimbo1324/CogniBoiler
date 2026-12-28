# Early fault diagnosis

A unit usually breaks slowly. The alarms of the PLC speak when a reading leaves its limits, and by
then a leaking pipe or a worn pump has been at work for minutes or days. The `insight` service
watches how the readings fit **each other**, and says early what looks wrong, why it thinks so and
what to check first.

It only advises. It reads one MQTT topic and publishes one, has no client for the PLC or the plant,
and nothing in the platform waits for it: stop it, and everything else works as before.

## How it works

1. **Signals.** A minute of telemetry becomes thirteen comparisons that physics gives: the flow
   through each valve against its position, each valve against its command, water into the drum
   against steam out of it, the temperature of boiling water against its pressure, the fuel, the
   power, the furnace and the spray against the load.
2. **The healthy baseline.** Load, pressure, steam temperature and vacuum are the operator's choice
   or the weather's, and no fault by themselves. For every such operating point, and for how fast
   the unit is moving, the model knows what each comparison is in a healthy unit: a second-order
   polynomial fitted by least squares. What is left is measured in healthy standard deviations.
3. **Signatures.** A softmax over those deviations says how much each speaks for each of sixteen
   faults. That is the whole model: a hundred lines of numbers in
   `apps/insight/src/insight/model.json`, and every finding comes with the deviations that led to it.
4. **The watch.** Every ten seconds of plant time the last minute is judged. Three suspicious
   judgements in a row raise a finding, three calm ones drop it. After a start the watch waits until
   the steam is up to temperature; it stands by where the model has never been; and when an
   instrument has failed it calls itself blind, because a frozen reading agrees with nothing.

A gradient-boosted ensemble was tried on the same numbers for comparison. It found 162 of the 164
test faults and named 156 of them right: three more found, one fewer named than below. That is not
worth a model nobody can read, so the simple one stayed.

## How well it works

<!-- results: written by train-diagnosis, do not edit -->

Model `2026-12-28-4dc194cd`, fitted on 568 episodes, its caution set on 213 others, tested on 284 it had never seen.

- **159 of 164 faults found**, half of them within 86 s of plant time.
- **150 of 159 named right** half a minute after the finding came up, **157** five minutes after it.
- **0 false alarms in 80.5 hours** of healthy running: starts, load changes, new targets and work by hand included.
- In 134 of 164 episodes the finding came before the first alarm of the PLC, or the PLC raised none at all.
- After a repair the finding was gone in 67 s (median).

| Fault | Found | Median delay | Named right at first | Five minutes later | PLC alarm | Its median delay |
| - | - | - | - | - | - | - |
| Burner fouling | 19 of 20 | 201 s | 17 of 19 | 19 of 19 | 0 of 20 | — |
| Steam leak | 18 of 20 | 98 s | 11 of 18 | 17 of 18 | 0 of 20 | — |
| Feedwater pump is losing capacity | 20 of 20 | 60 s | 20 of 20 | 20 of 20 | 6 of 20 | 487 s |
| Fuel valve is stuck | 8 of 8 | 61 s | 8 of 8 | 8 of 8 | 8 of 8 | 392 s |
| Feedwater valve is stuck | 8 of 8 | 82 s | 8 of 8 | 8 of 8 | 7 of 8 | 523 s |
| Turbine valve is stuck | 8 of 8 | 76 s | 8 of 8 | 8 of 8 | 0 of 8 | — |
| Spray valve is stuck | 8 of 8 | 88 s | 8 of 8 | 8 of 8 | 3 of 8 | 757 s |
| Drum pressure reading drifts | 8 of 8 | 70 s | 8 of 8 | 8 of 8 | 8 of 8 | 111 s |
| Drum level reading drifts | 7 of 8 | 56 s | 7 of 7 | 6 of 7 | 8 of 8 | 70 s |
| Drum water temperature reading drifts | 8 of 8 | 64 s | 8 of 8 | 8 of 8 | 8 of 8 | 103 s |
| Furnace gas temperature reading drifts | 8 of 8 | 161 s | 8 of 8 | 8 of 8 | 8 of 8 | 112 s |
| Main steam temperature reading drifts | 7 of 8 | 106 s | 7 of 7 | 7 of 7 | 8 of 8 | 113 s |
| Steam flow reading drifts | 8 of 8 | 96 s | 8 of 8 | 8 of 8 | 8 of 8 | 114 s |
| Feedwater flow reading drifts | 8 of 8 | 82 s | 8 of 8 | 8 of 8 | 8 of 8 | 115 s |
| Fuel flow reading drifts | 8 of 8 | 90 s | 8 of 8 | 8 of 8 | 8 of 8 | 102 s |
| Electrical power reading drifts | 8 of 8 | 116 s | 8 of 8 | 8 of 8 | 8 of 8 | 108 s |

Taken for something else at first: burner fouling for furnace gas temperature reading drifts; steam leak for drum level reading drifts.

<!-- end of results -->

## How it was tested

The episodes come from the plant model under the real PLC logic, with instruments that scatter like
real ones and a crew that goes on working: new loads, new targets for pressure, level and steam
temperature, valves by hand, trips and restarts. Each episode draws its own cooling water and
lateness of commands, then one fault of random size at a random moment, from hardly visible to
serious, and in some episodes its repair. The three sets share no episode, and the test plays every
episode reading by reading through the same code that runs in the service. The service receives no fault label and no true value of the simulation, and a test proves
that changing them changes nothing.

`python dev_tools_scripts_runner.py train-diagnosis` repeats all of it in about ten minutes.

## What it cannot do

- It has seen one simulated unit. On a real one it would have to learn that unit's baseline first.
- One fault at a time: two at once get the name of the louder one.
- In its first minutes a steam leak looks like a drum level instrument that drifts: both show as
  water that enters the drum and does not leave as steam. The finding lists both, and the extra fuel
  tells them apart a few minutes later.
- A stuck valve shows only when it should move, and the smallest faults not at all.
