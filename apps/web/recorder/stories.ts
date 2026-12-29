// The incidents of the recorded demo: what is done to the plant, who does it, and what a visitor
// is told about it. A story waits for the plant and never for a number of seconds, except where
// the visitor needs time to look.

import { expect } from "@playwright/test";

import { type Api, WATTS_PER_MEGAWATT } from "../e2e/gateway";
import type { Moment } from "../src/recorded/recording";
import type { Listener } from "./listener";

/** Ten times real speed: a minute of the plant takes six seconds. */
export const SPEED = 10;
/** Quiet running before the showing: the charts begin with it. */
export const PAST_MS = 90_000;
/** Time to look around before anything happens. */
const OPENING_MS = 8_000;
/** Long enough to read two sentences and find what they speak of. */
const LOOK_MS = 7_000;
const LONG_LOOK_MS = 14_000;
const PLANT_PATIENCE_MS = 240_000;
const LOOK_EVERY_MS = 100;

const TARGET_MW = 300;
/** Most of the way to the target: the last megawatts creep. */
const REACHED_MW = 292;
const BACK_ON_LOAD_MW = 200;

const PUMP_FAILURE = { kind: "feedwater_pump_failure", target: "", severity: 1, ramp_s: 0 };
const FOULING = { kind: "burner_fouling", target: "", severity: 0.1, ramp_s: 60 };
/** One per cent of its span of eight metres in a minute: slow enough for nobody to see it move. */
const DRIFT = { kind: "sensor_drift", target: "drum_level", severity: 0.01, ramp_s: 0 };

/** What a story works with: the people who act and what they see. */
export class Scene {
  readonly moments: Moment[] = [];
  readonly operator: Api;
  readonly engineer: Api;
  private readonly listener: Listener;

  constructor(listener: Listener, operator: Api, engineer: Api) {
    this.listener = listener;
    this.operator = operator;
    this.engineer = engineer;
  }

  /** Something happens now; the visitor reads it when the recording comes to this moment. */
  tell(title: string, text: string, look: string): void {
    this.moments.push({ atMs: this.listener.nowMs, title, text, look });
  }

  look(ms = LOOK_MS): Promise<void> {
    return new Promise((resolve) => {
      setTimeout(resolve, ms);
    });
  }

  async until(what: string, holds: () => boolean): Promise<void> {
    await expect
      .poll(holds, { message: what, timeout: PLANT_PATIENCE_MS, intervals: [LOOK_EVERY_MS] })
      .toBe(true);
  }

  get outputMw(): number {
    const plant = this.listener.newest("telemetry", "state");
    return (plant?.turbine.electrical_power_w ?? 0) / WATTS_PER_MEGAWATT;
  }

  get plc() {
    return this.listener.newest("plc", "status");
  }

  /** What the early diagnosis names, or null while nothing is under suspicion. */
  get suspected(): string | null {
    const diagnosis = this.listener.newest("insights", "state")?.diagnosis;
    return diagnosis?.state === "suspected" ? diagnosis.label : null;
  }

  /** An alarm has been raised, or has changed, since the showing began. */
  get alarmed(): boolean {
    const beganMs = this.moments[0]?.atMs ?? 0;
    return this.listener.since(beganMs, "alarms", "change").length > 0;
  }

  get healthy(): boolean {
    return this.listener.newest("insights", "state")?.diagnosis?.state === "healthy";
  }
}

export interface Story {
  id: string;
  title: string;
  summary: string;
  play: (scene: Scene) => Promise<void>;
}

const pumpFailure: Story = {
  id: "pump-failure",
  title: "The feedwater pump fails",
  summary:
    "A load change, then the pump stops. The drum empties, the PLC trips the unit, the alarms are acknowledged, the pump is repaired and the unit comes back.",
  play: async (scene) => {
    scene.tell(
      "The unit stands at 250 MW.",
      "Fuel and feedwater go in, steam turns the turbine, power goes out. The PLC holds load, pressure, drum level and steam temperature by itself.",
      "/",
    );
    await scene.look(OPENING_MS);
    await scene.operator.post("/api/v1/commands/load", { load_w: TARGET_MW * WATTS_PER_MEGAWATT });
    scene.tell(
      "The operator asks for 300 MW.",
      "The unit follows at 30 MW a minute; the recording runs ten times faster than the plant.",
      "/control",
    );
    await scene.until("300 MW", () => scene.outputMw > REACHED_MW);
    scene.tell(
      "The load is there.",
      "More fuel, more steam, and the drum level never left its place: the PLC feeds water by the steam that leaves, before the level can move.",
      "/trends",
    );
    await scene.look();
    await scene.engineer.post("/api/v1/simulation/faults", PUMP_FAILURE);
    scene.tell(
      "The feedwater pump fails.",
      "No water reaches the drum, and the turbine goes on drawing steam from it. Watch the drum level.",
      "/",
    );
    await scene.until("the trip", () => scene.plc?.emergency_stop_active === true);
    scene.tell(
      "The PLC trips the unit.",
      "At 0.5 m the interlock shuts the fuel off and latches the trip. No setting and no command can switch it off.",
      "/",
    );
    await scene.look(LONG_LOOK_MS);
    scene.tell(
      "Every alarm waits for a person.",
      "Critical ones first. They flash until somebody has seen them.",
      "/alarms",
    );
    await scene.look();
    await scene.operator.post("/api/v1/alarms/ack-all");
    scene.tell(
      "The operator acknowledges them.",
      "The flashing stops, the alarms stay as long as their cause does. Who saw them, and when, is kept.",
      "/alarms",
    );
    await scene.look();
    await scene.engineer.remove("/api/v1/simulation/faults");
    scene.tell(
      "The pump is repaired.",
      "The drum fills again. The PLC says what a reset still waits for: the level above 2 m.",
      "/control",
    );
    await scene.until("the reset is permitted", () => scene.plc?.reset_permitted === true);
    await scene.look();
    await scene.engineer.post("/api/v1/commands/reset");
    scene.tell(
      "The engineer resets the trip.",
      "An operator may not. The PLC goes back to AUTO and brings the unit up to its load without help.",
      "/",
    );
    await scene.until("back on load", () => scene.outputMw > BACK_ON_LOAD_MW);
    scene.tell(
      "Back on load.",
      "Who did what is in the audit log, to the second. The database itself refuses to change a line of it.",
      "/access",
    );
    await scene.look(LONG_LOOK_MS);
  },
};

const burnerFouling: Story = {
  id: "burner-fouling",
  title: "A burner fouls, quietly",
  summary:
    "A loss too small for any alarm. The early diagnosis finds it from the balance of the readings, names it and says why.",
  play: async (scene) => {
    scene.tell(
      "The unit stands at 250 MW.",
      "Every reading is within its limits, and they fit each other as in a healthy unit.",
      "/diagnosis",
    );
    await scene.look(OPENING_MS);
    await scene.engineer.post("/api/v1/simulation/faults", FOULING);
    scene.tell(
      "A burner begins to foul.",
      "Within a minute it wastes a tenth of the fuel. The PLC burns a little more and holds the load: nothing to see here.",
      "/trends",
    );
    await scene.until("the finding", () => scene.suspected === FOULING.kind);
    scene.tell(
      "The early diagnosis names it.",
      "The furnace is colder and the fuel flow higher than this load needs. It says how sure it is, why, and what to look at first.",
      "/diagnosis",
    );
    await scene.look(LONG_LOOK_MS);
    scene.tell(
      "There is still not one alarm.",
      "No limit was crossed, so an alarm system has nothing to say. That is the gap the diagnosis fills.",
      "/alarms",
    );
    await scene.look();
    await scene.engineer.remove("/api/v1/simulation/faults");
    scene.tell(
      "The burner is cleaned.",
      "The suspicion goes as the readings come back to each other. It only ever advised: nothing in the platform acts on it.",
      "/diagnosis",
    );
    await scene.until("healthy again", () => scene.healthy);
    await scene.look(LONG_LOOK_MS);
  },
};

const lyingInstrument: Story = {
  id: "lying-instrument",
  title: "An instrument lies",
  summary:
    "The drum level reading drifts. The PLC believes it and lets the water fall, while the number on the panel stands still. The balance of the flows gives it away.",
  play: async (scene) => {
    scene.tell(
      "The unit stands at 250 MW.",
      "The PLC holds the water in the drum where it was asked to. It knows that level from one instrument.",
      "/",
    );
    await scene.look(OPENING_MS);
    await scene.engineer.post("/api/v1/simulation/faults", DRIFT);
    scene.tell(
      "The drum level reading begins to drift.",
      "Upwards, eight centimetres a minute. The PLC takes it at its word and feeds less water, so the number on the panel hardly moves while the drum empties.",
      "/trends",
    );
    await scene.until("the finding", () => scene.suspected === `${DRIFT.kind}:${DRIFT.target}`);
    scene.tell(
      "The early diagnosis does not believe it.",
      "Less water goes into the drum than leaves it as steam, and yet the level stands. It names the instrument.",
      "/diagnosis",
    );
    await scene.until("the first alarm", () => scene.alarmed);
    scene.tell(
      "The first alarm comes later.",
      "The instruments are checked for plausibility too, but that check waits for a deviation of 16 cm.",
      "/alarms",
    );
    await scene.look();
    await scene.engineer.remove("/api/v1/simulation/faults");
    scene.tell(
      "The instrument is repaired.",
      "The reading drops to where the water really is, and the PLC brings the level back.",
      "/trends",
    );
    await scene.look(LONG_LOOK_MS);
  },
};

export const STORIES: readonly Story[] = [pumpFailure, burnerFouling, lyingInstrument];
