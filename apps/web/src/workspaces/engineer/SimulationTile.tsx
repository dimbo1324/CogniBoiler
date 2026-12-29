// The pace of the simulated plant.

import { useState } from "react";

import {
  pauseSimulation,
  resumeSimulation,
  setSimulationSpeed,
  stepSimulation,
} from "@/api/endpoints";
import { GATEWAY_LIMITS } from "@/api/limits";
import type { SimulationStatus } from "@/api/types";
import { Button } from "@/ui/Button";
import { Facts } from "@/ui/Facts";
import { NumberField } from "@/ui/Field";
import { PauseIcon, RunIcon } from "@/ui/icons";
import { Segments } from "@/ui/Segments";
import { formatDuration, formatReading } from "@/units";
import { scenarioName } from "@/words/instruments";
import { readInRange } from "../control/limits";

const SPEEDS = ["1", "2", "5", "10", "20", "50"] as const;
type Speed = (typeof SPEEDS)[number];

/** How plant time runs: at what speed, whether at all, and step by step while it stands. */
export function SimulationTile({
  status,
  run,
}: {
  status: SimulationStatus;
  run: (title: string, action: () => Promise<unknown>) => void;
}) {
  const [steps, setSteps] = useState("10");
  const paused = status.run_state === "paused";
  const count = readInRange(steps, GATEWAY_LIMITS.steps);
  const speed = String(status.speed_factor);
  return (
    <div className="flex flex-col gap-3">
      <Facts
        facts={[
          { name: "Scenario", value: scenarioName(status.scenario), testId: "scenario" },
          {
            name: "State",
            value: `${paused ? "paused" : "running"} at ${formatReading(status.speed_factor, 0)}×`,
            testId: "simulation-state",
          },
          { name: "Plant time", value: formatDuration(status.simulation_time_s) },
        ]}
      />
      <Segments<Speed>
        name="Speed"
        value={SPEEDS.find((value) => value === speed) ?? null}
        options={SPEEDS.map((value) => ({ value, label: `${value}×` }))}
        onChoose={(next) => {
          run(`Speed ${next}×`, () => setSimulationSpeed(Number(next)));
        }}
      />
      <div className="flex items-end gap-2">
        <Button
          glyph={paused ? RunIcon : PauseIcon}
          onClick={() => {
            run(
              paused ? "Resume the plant" : "Pause the plant",
              paused ? resumeSimulation : pauseSimulation,
            );
          }}
        >
          {paused ? "Resume" : "Pause"}
        </Button>
        <div className="w-28">
          <NumberField
            label="Steps"
            value={steps}
            valid={count !== null}
            range={GATEWAY_LIMITS.steps}
            step={1}
            onChange={setSteps}
          />
        </div>
        <Button
          disabled={!paused || count === null}
          title={paused ? undefined : "Pause the plant first"}
          onClick={() => {
            if (count !== null) {
              run(`Step ${steps}`, () => stepSimulation(count));
            }
          }}
        >
          Step
        </Button>
      </div>
    </div>
  );
}
